"""Sionna RT -> BGT60TR13C raw ADC cube -> the live DSP chain -> data/<class>/gen clip.

Per radar frame: pose the walker, set per-segment velocities, trace paths
(specular + diffuse, no LOS), then synthesise the real-valued IF signal of all
32 chirps x 64 samples x 3 RX with per-path Doppler phase progression:

  x[k,m,n] = sum_i A_i cos(2pi S tau_i t_n + 2pi f0 tau_i - 2pi fD_i (m Tc + t_n) - phi_i) + noise

and feed it through radar_utils.process_raw_frame (same MTI, FFTs,
normalisation, 32x32 resize and range gate as live capture).
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[2]              # repository root: --scene / --out / --motion are relative to it
sys.path.insert(0, str(HERE))

import mitsuba as mi
import drjit as dr
_BACKEND = sys.argv[sys.argv.index("--backend") + 1] if "--backend" in sys.argv else "auto"     # before sionna.rt picks a variant
if _BACKEND in ("cuda", "llvm"): mi.set_variant(f"{_BACKEND}_ad_mono_polarized")
from sionna.rt import load_scene, PlanarArray, Transmitter, Receiver, PathSolver
import torch

from discosim.avatar.walker import Walker, Body, BackAndForth
from discosim.sensors.radar.bgt_dsp import DopplerAlgo, process_raw_frame

K_B, T0 = 1.380649e-23, 290.0


def to_np(x):
    return np.array(x)


def setup_scene(scene_dir: Path, rig: dict):
    scene = load_scene(str(scene_dir / "scene.xml"), merge_shapes=False)
    scene.frequency = rig["fc_hz"]
    scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="tr38901", polarization="V")
    scene.rx_array = PlanarArray(num_rows=2, num_cols=2, vertical_spacing=0.5, horizontal_spacing=0.5,
                                 pattern="tr38901", polarization="V")
    names = list(rig["radars"])
    for r in names:
        cfg = rig["radars"][r]
        p = [float(v) for v in cfg["position"]]
        la = [float(v) for v in cfg["look_at"]]
        scene.add(Transmitter(f"tx_{r}", position=mi.Point3f(*p), look_at=mi.Point3f(*la), power_dbm=0))
        scene.add(Receiver(f"rx_{r}", position=mi.Point3f(p[0], p[1] + 0.005, p[2]), look_at=mi.Point3f(*la)))
    segs = {}
    parts_npz = scene_dir / "human_parts.npz"
    pidx = np.load(parts_npz) if parts_npz.exists() else None
    for s in rig["segments"]:
        obj = scene.objects[f"human_{s}"]
        if pidx is not None:
            segs[s] = (obj, pidx[f"vidx_{s}"])           # skinned character: global vertex indices
        else:
            V = to_np(dr.unravel(mi.Point3f, scene.mi_scene_params[obj.mi_mesh.id() + ".vertex_positions"]))  # (3,N)
            segs[s] = (obj, V - V.mean(axis=1, keepdims=True))
    return scene, names, segs


def _set_obj(obj, W, v):
    Wp = mi.Point3f(mi.Float(W[0].astype(np.float32)), mi.Float(W[1].astype(np.float32)), mi.Float(W[2].astype(np.float32)))
    obj._transform_vertices(lambda _v, Wp=Wp: Wp)
    obj.velocity = mi.Vector3f(*[float(x) for x in v])


def pose_mesh(segs, motion, t):
    """Skinned character: absolute vertices at time t, per-part mean velocity."""
    k = int(np.argmin(np.abs(motion["times"] - t)))
    if abs(motion["times"][k] - t) > 1e-4:
        raise ValueError(f"motion file has no sample at t={t:.4f}s")
    V, Vel = motion["verts"][k], motion["vel"][k]
    for s, (obj, idx) in segs.items():
        _set_obj(obj, V[idx].T, Vel[idx].mean(0))


def pose_human(segs, T, V):
    for s, (obj, Vloc) in segs.items():
        M = T[s]
        W = M[:3, :3] @ Vloc + M[:3, 3:4]
        Wp = mi.Point3f(mi.Float(W[0].astype(np.float32)), mi.Float(W[1].astype(np.float32)), mi.Float(W[2].astype(np.float32)))
        obj._transform_vertices(lambda _v, Wp=Wp: Wp)
        obj.velocity = mi.Vector3f(*[float(v) for v in V[s]])


def _cis(x):
    return torch.complex(torch.cos(x), torch.sin(x))


def synth_if(a, tau, fd, ch, rng, dev, pt_w, noise_w, leak_amp=0.0, leak_tau=0.0, snr_cap_db=None, rx_sel=(0, 1, 2)):
    """a: complex [num_rx_ant, P]; tau, fd: [P] -> real IF cube (3, chirps, samples).

    cos(2pi S tau t_n + 2pi f0 tau - 2pi fD (t_m + t_n) - phi) is separable in (m, n):
    X = Re{ (c * v_m)^T u_n } with u = exp(j2pi (S tau - fD) t_n), v = exp(-j2pi fD t_m),
    c = A exp(j(2pi f0 tau - phi)) -> one complex GEMM per RX.
    """
    S = (ch["f1_hz"] - ch["f0_hz"]) / (ch["num_samples"] / ch["sample_rate_hz"])
    tn = np.arange(ch["num_samples"]) / ch["sample_rate_hz"]
    tm = np.arange(ch["num_chirps"]) * ch["chirp_rep_s"]
    if leak_amp > 0:   # TX->RX coupling: static, near-zero range
        a = np.concatenate([a, np.full((a.shape[0], 1), leak_amp, a.dtype)], 1)
        tau = np.append(tau, leak_tau); fd = np.append(fd, 0.0)
    carrier = np.mod(2 * np.pi * ch["f0_hz"] * tau, 2 * np.pi)                     # float64 wrap
    tn_t = torch.as_tensor(tn, dtype=torch.float32, device=dev)
    tm_t = torch.as_tensor(tm, dtype=torch.float32, device=dev)
    acc = torch.zeros((len(rx_sel), ch["num_chirps"], ch["num_samples"]), dtype=torch.complex64, device=dev)
    dyn = torch.zeros_like(acc)
    moving = np.abs(fd) > 0.5
    for c0 in range(0, len(tau), 200_000):
        sl = slice(c0, c0 + 200_000)
        fb = torch.as_tensor(S * tau[sl] - fd[sl], dtype=torch.float32, device=dev)
        fdt = torch.as_tensor(fd[sl], dtype=torch.float32, device=dev)
        U = _cis(2 * np.pi * fb[:, None] * tn_t[None, :])     # (P, N)
        Vm = _cis(-2 * np.pi * fdt[:, None] * tm_t[None, :])  # (P, M)
        for j, k in enumerate(rx_sel):
            c = np.sqrt(2 * pt_w) * np.abs(a[k, sl]) * np.exp(1j * (carrier[sl] - np.angle(a[k, sl])))
            C = torch.as_tensor(c, dtype=torch.complex64, device=dev)
            acc[j] += (Vm * C[:, None]).T @ U
            mv = torch.as_tensor(moving[sl], device=dev)
            if bool(mv.any()):
                dyn[j] += (Vm[mv] * C[mv][:, None]).T @ U[mv]
    out = acc.real.cpu().numpy()
    if snr_cap_db is not None:   # signal-proportional floor (phase noise, MTI residue, ADC): caps per-sample SNR
        p_sig = float(torch.mean(dyn.real ** 2).cpu())   # moving-target power only
        noise_w = noise_w + p_sig * 10 ** (-snr_cap_db / 10)
    out += rng.normal(0, np.sqrt(noise_w), out.shape).astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="scenes/lab_walk")
    ap.add_argument("--out", default="../data/walking_sim/gen")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", type=float, default=1.1)
    ap.add_argument("--near", type=float, default=0.9)
    ap.add_argument("--far", type=float, default=4.3)
    ap.add_argument("--lateral", type=float, default=0.15)
    ap.add_argument("--rays", type=float, default=3e5)
    ap.add_argument("--max-depth", type=int, default=2)
    ap.add_argument("--tx-dbm", type=float, default=5.0)
    ap.add_argument("--nf-db", type=float, default=28.0, help="effective NF, fitted to real walking clips")
    ap.add_argument("--snr-cap-db", type=float, default=10.0, help="signal-proportional noise floor (dB below signal)")
    ap.add_argument("--leak-db", type=float, default=-45.0, help="TX->RX coupling gain (dB)")
    ap.add_argument("--radars-json", default=None, help="per-radar chirp/noise settings from the app")
    ap.add_argument("--props", default=None, help="json list [{name, pos, yaw, seat_h}] placing scene props")
    ap.add_argument("--rig-json", default=None, help="json file overriding rig radars (from the Blender GUI)")
    ap.add_argument("--label", default="gen")
    ap.add_argument("--scenario", default=None, help="scenario json file (stored in meta)")
    ap.add_argument("--motion", default=None, help="skinned-character motion npz (rig_character.export_motion)")
    ap.add_argument("--radar2-offset-s", type=float, default=0.0, help="radar2 clock offset (own clock)")
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "llvm"], help="Dr.Jit backend (core/devices.py)")
    a = ap.parse_args()

    scene_dir = (HERE / a.scene).resolve()
    rig = json.loads((scene_dir / "rig.json").read_text())
    if a.rig_json:
        rig["radars"] = json.loads(Path(a.rig_json).read_text())["radars"]
    ch = rig["chirp"]
    rng = np.random.default_rng(a.seed)
    dev = "cuda" if (torch.cuda.is_available() and a.backend != "llvm") else "cpu"

    walker = Walker(Body(**rig["body"]), BackAndForth(near=a.near, far=a.far, lateral=a.lateral, speed=a.speed))
    scene, names, segs = setup_scene(scene_dir, rig)
    motion = dict(np.load((HERE / a.motion).resolve())) if a.motion else None
    props = json.loads(Path(a.props).read_text()) if a.props else []
    for p in props:
        if f"prop_{p['name']}" in scene.objects:
            tpl = scene_dir / "props" / f"{p['name']}.npz"
            if tpl.exists():
                V = np.load(tpl)["V"].astype(float)            # environment prop template (origin, facing +x)
            else:
                from discosim.sionna.scene_build import chair_mesh
                V, _ = chair_mesh(p.get("seat_h", 0.45))
            c, s_ = np.cos(p["yaw"]), np.sin(p["yaw"])
            W = (np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]) @ V.T) + np.array([p["pos"][0], p["pos"][1], 0.0])[:, None]
            _set_obj(scene.objects[f"prop_{p['name']}"], W, (0, 0, 0))
    if rig.get("human") == "character" and motion is None:
        raise SystemExit("scene uses the skinned character: pass --motion")
    solver = PathSolver()
    # per-radar settings (app: --radars-json {name: {chirp..., tx_power_dbm, nf_db, snr_cap_db, leak_db}})
    rcfg = json.loads(Path(a.radars_json).read_text()) if a.radars_json else {}
    chs, pt_ws, noise_ws, caps, leaks = {}, {}, {}, {}, {}
    for r in names:
        c_ = dict(ch); c_.update({k: v for k, v in rcfg.get(r, {}).items() if k in ch or k == "num_rx"})
        chs[r] = c_
        pt_ws[r] = 10 ** (rcfg.get(r, {}).get("tx_power_dbm", a.tx_dbm) / 10) * 1e-3
        noise_ws[r] = K_B * T0 * (c_["sample_rate_hz"] / 2) * 10 ** (rcfg.get(r, {}).get("nf_db", a.nf_db) / 10)
        caps[r] = rcfg.get(r, {}).get("snr_cap_db", a.snr_cap_db); leaks[r] = rcfg.get(r, {}).get("leak_db", a.leak_db)
    duration = a.frames / chs[names[0]]["frame_rate_hz"]
    nfr = {r: int(np.floor(duration * chs[r]["frame_rate_hz"] + 1e-9)) for r in names}
    if abs(chs[names[0]]["f0_hz"] + chs[names[0]]["f1_hz"] - 2 * rig["fc_hz"]) > 1e6:
        scene.frequency = 0.5 * (chs[names[0]]["f0_hz"] + chs[names[0]]["f1_hz"])

    algos = {r: DopplerAlgo({"num_chirps_per_frame": chs[r]["num_chirps"], "num_samples_per_chirp": chs[r]["num_samples"]},
                            chs[r]["num_rx"]) for r in names}
    offs = {r: (a.radar2_offset_s if r == "radar2" else 0.0) for r in names}
    maps = {r: [] for r in names}; raws = {r: [] for r in names}; stamps = {r: [] for r in names}
    gt = []
    t_start = time.time()
    for f in range(max(nfr.values())):
        frame_paths = {}
        for r in names:
            if f >= nfr[r]:
                continue
            ch = chs[r]
            t = f / ch["frame_rate_hz"] + offs[r]
            T, V = walker.pose_and_velocity(t)
            if motion is not None:
                pose_mesh(segs, motion, t)
            else:
                pose_human(segs, T, V)
            paths = solver(scene, max_depth=a.max_depth, los=False, specular_reflection=True,
                           diffuse_reflection=True, refraction=False, synthetic_array=True,
                           samples_per_src=int(a.rays), max_num_paths_per_src=int(a.rays), seed=1)
            ar, ai = paths.a
            A = to_np(ar) + 1j * to_np(ai)          # [rx, rx_ant, tx, tx_ant, P]
            tau = to_np(paths.tau); fd = to_np(paths.doppler)
            i = names.index(r)
            a_i = A[i, :, i, 0, :]
            tau_i = tau[i, i, :] if tau.ndim == 3 else tau[i, 0, i, 0, :]
            fd_i = fd[i, i, :] if fd.ndim == 3 else fd[i, 0, i, 0, :]
            keep = (np.abs(a_i).sum(0) > 0) & (tau_i > 0)
            raw = synth_if(a_i[:, keep], tau_i[keep], fd_i[keep], ch, rng, dev, pt_ws[r], noise_ws[r],
                           leak_amp=10 ** (leaks[r] / 20), leak_tau=2 * 0.03 / 299_792_458.0, snr_cap_db=caps[r])
            raws[r].append(raw.astype(np.float32))
            tens = process_raw_frame(raw.astype(np.float64), algos[r], ch["num_rx"], radar_profile="safe",
                                     min_range_m=0.0, max_range_m=None)   # no gate (full range), any chirp config
            maps[r].append(tens.numpy()); stamps[r].append(t)
            frame_paths[r] = int(keep.sum())
            if r == names[0]:
                if motion is not None and "root" in motion:
                    k = int(np.argmin(np.abs(motion["times"] - t)))
                    gt.append({"t": t, "pelvis_xyz": motion["root"][k].tolist(),
                               "pelvis_v": motion["vel"][k][segs["pelvis"][1]].mean(0).tolist()})
                else:
                    gt.append({"t": t, "pelvis_xyz": T["pelvis"][:3, 3].tolist(), "pelvis_v": V["pelvis"].tolist(),
                               "heading": float(np.arctan2(T["pelvis"][1, 0], T["pelvis"][0, 0]))})
        print(f"frame {f+1}/{a.frames} paths={frame_paths} elapsed={time.time()-t_start:.1f}s", flush=True)

    out = (HERE / a.out).resolve()
    stem = f"{a.index:02d}"
    for sub in ("radar", "meta", "gt", *names, *(f"raw_{n}" for n in names)):     # every radar (was radar1 / radar2 only)
        (out / sub).mkdir(parents=True, exist_ok=True)
    M = {n: np.stack(maps[n]).astype(np.float32) for n in names}
    for n in names:
        np.save(out / n / f"{stem}.npy", M[n]); np.save(out / f"raw_{n}" / f"{stem}.npy", np.stack(raws[n]).astype(np.float16))
    m1 = M[names[0]]; m2 = M[names[1]] if len(names) > 1 else m1
    np.save(out / "radar" / f"{stem}.npy", m1)                                    # first radar = training layout "radar"
    (out / "gt" / f"{stem}.json").write_text(json.dumps(gt))
    meta = {"gesture": a.label, "index": a.index, "simulated": True, "simulator": "sionna-rt 2.2 + walker.py", "human": rig.get("human", "ellipsoids"),
            "radar_shape": list(m1.shape), "radar1_shape": list(m1.shape), "radar2_shape": list(m2.shape),
            "radars": names, "radar_shapes": {n: list(M[n].shape) for n in names},
            "radar_frame_rate_hz": chs[names[0]]["frame_rate_hz"], "radar_configs": chs, "radar_profile": "safe", "radar2_mirrored": False,
            "range_resolution_m": 0.15, "max_range_m": 4.8, "min_range_m": 0.0, "max_recognition_range_m": 4.8,
            "radar_timestamps_s": stamps, "rig": rig["radars"], "walk": vars(a), "props": props,
            "scenario": json.loads(Path(a.scenario).read_text()) if a.scenario else None}
    (out / "meta" / f"{stem}.json").write_text(json.dumps(meta, indent=1))
    print("saved", out, stem, f"total {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
