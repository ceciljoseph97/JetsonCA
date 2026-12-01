"""Gesture kinematics check, real vs simulated raw IF of the Infineon data set (numpy only; no training).

  python -m discosim.tools.ifx_kinematics real --raw <60ghzFMCW/fulldata> --out kin_real.json [--people u1,u3,u4,u5,u6 --rooms e1 --n 60]
  python -m discosim.tools.ifx_kinematics sim  --sim <set>/sim/sync --out kin_sim.json [--n 60]
  python -m discosim.tools.ifx_kinematics compare kin_real.json kin_sim.json

Per recording (static clutter removed: per-chirp DC and the slow-time mean per frame and RX), over the most active 20 % of
frames (energy weighted): range bin of the moving peak, Doppler bin early / late in the stroke, phase difference RX2-RX1
and RX3-RX1 at the peak (mean, and late - early = the swipe's angular sweep). compare prints real vs simulated per class,
a distance in units of the real recording-to-recording spread, and the fixed per-RX phase offset (rx_phase_rad) that
would align the simulated mean phases with the real ones. Calibrate on the training people only (default u1, u3-u6)."""
from __future__ import annotations
import argparse, glob, json, os
import numpy as np

CLASSES = ["Push", "SwipeLeft", "SwipeRight", "SwipeUp", "SwipeDown"]
KEYS = ["range_bin", "dop_early", "dop_late", "dph21", "dph31", "ph21", "ph31", "mov_db"]
LABEL = {"range_bin": "range bin", "dop_early": "Doppler early", "dop_late": "Doppler late", "dph21": "sweep RX2-RX1",
         "dph31": "sweep RX3-RX1", "ph21": "phase RX2-RX1", "ph31": "phase RX3-RX1", "mov_db": "moving share dB"}


def features(x):
    """x (frames, 3 RX, chirps, samples) real IF -> per-recording feature dict"""
    x = np.asarray(x, np.float32); x = x - x.mean(-1, keepdims=True); e_all = float((x ** 2).sum()) + 1e-12
    x = x - x.mean(-2, keepdims=True); mov_db = 10 * np.log10(float((x ** 2).sum()) / e_all + 1e-12)   # hand vs static (leakage, room)
    ns, nc = x.shape[-1], x.shape[-2]
    R = np.fft.rfft(x * np.hanning(ns), axis=-1)[..., 1:ns // 2]
    D = np.fft.fftshift(np.fft.fft(R * np.hanning(nc)[:, None], axis=-2), axes=-2)
    P = (np.abs(D) ** 2).sum(1); e = P.sum((1, 2)); F = []
    for k in range(len(x)):
        d, r = np.unravel_index(P[k].argmax(), P[k].shape); v = D[k, :, d, r]
        F.append([e[k], r, d - nc // 2, np.angle(v[1] * np.conj(v[0])), np.angle(v[2] * np.conj(v[0]))])
    F = np.array(F); idx = np.where(F[:, 0] >= np.quantile(F[:, 0], 0.8))[0]; h = max(1, len(idx) // 2)
    w = lambda ii, c: float(np.average(F[ii, c], weights=F[ii, 0]))
    cmean = lambda ii, c: float(np.angle(np.average(np.exp(1j * F[ii, c]), weights=F[ii, 0])))    # circular mean
    return {"range_bin": w(idx, 1), "dop_early": w(idx[:h], 2), "dop_late": w(idx[h:], 2),
            "dph21": float(np.angle(np.exp(1j * (cmean(idx[h:], 3) - cmean(idx[:h], 3))))),
            "dph31": float(np.angle(np.exp(1j * (cmean(idx[h:], 4) - cmean(idx[:h], 4))))),
            "ph21": cmean(idx, 3), "ph31": cmean(idx, 4), "mov_db": float(mov_db)}


def summarise(per_class):
    out = {}
    for c, rows in per_class.items():
        if not rows: continue
        A = {k: np.array([r[k] for r in rows]) for k in KEYS}
        out[c] = {"n": len(rows), **{k: float(np.angle(np.mean(np.exp(1j * A[k])))) if k.startswith("ph") else float(A[k].mean()) for k in KEYS},
                  "sd": {k: float(np.abs(1 - np.abs(np.mean(np.exp(1j * A[k]))))) if k.startswith("ph") else float(A[k].std()) for k in KEYS}}
    return out


def cmd_real(a):
    people = a.people.split(","); rooms = a.rooms.split(","); per = {}
    if not glob.glob(os.path.join(a.raw, "Push_*.npy")) and os.path.isdir(os.path.join(a.raw, "fulldata")): a.raw = os.path.join(a.raw, "fulldata")
    for c in CLASSES:
        fs = []
        for u in people:
            for e in rooms: fs += sorted(glob.glob(os.path.join(a.raw, f"{c}_{e}_{u}_s*.npy")))[: max(1, a.n // (len(people) * len(rooms)))]
        per[c] = [features(np.load(f)) for f in fs[: a.n]]
        print(f"{c}: {len(per[c])} real recordings", flush=True)
    json.dump({"source": "real", "people": people, "rooms": rooms, "classes": summarise(per)}, open(a.out, "w"), indent=1); print("->", a.out)


def cmd_sim(a):
    per = {}
    for c in CLASSES:
        fs = sorted(glob.glob(os.path.join(a.sim, c, "*.npz")))[: a.n]
        per[c] = [features(np.load(f)["raw"]) for f in fs]
        print(f"{c}: {len(per[c])} simulated takes", flush=True)
    json.dump({"source": "sim", "path": a.sim, "classes": summarise(per)}, open(a.out, "w"), indent=1); print("->", a.out)


def compare(real, sim, quiet=False):
    """-> (distance, rx_phase_rad suggestion). distance: mean |sim - real| / real spread over classes and the 5 motion keys"""
    R, S = real["classes"], sim["classes"]; ds = []; lines = []
    for c in CLASSES:
        if c not in R or c not in S: continue
        lines.append(f"{c:11s} " + " | ".join(f"{LABEL[k]} {R[c][k]:+6.2f} / {S[c][k]:+6.2f}" for k in KEYS))
        for k in KEYS[:5]:
            diff = S[c][k] - R[c][k]
            if k.startswith("dph"): diff = float(np.angle(np.exp(1j * diff)))
            ds.append(abs(diff) / max(R[c]["sd"][k], 0.25))
    off = [0.0] + [float(np.angle(np.mean([np.exp(1j * (R[c][k] - S[c][k])) for c in CLASSES if c in R and c in S])))
                   for k in ("ph21", "ph31")]
    if not quiet:
        print("real / simulated per class:"); print("\n".join(lines))
        print(f"distance (motion keys, units of real spread): {np.mean(ds):.2f}")
        print(f"phase offset that aligns the mean phases: rx_phase_rad = [0, {off[1]:+.2f}, {off[2]:+.2f}]  "
              "(add to the preset's current offsets)")
    return float(np.mean(ds)), off


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("real"); r.add_argument("--raw", required=True); r.add_argument("--out", required=True)
    r.add_argument("--people", default="u1,u3,u4,u5,u6"); r.add_argument("--rooms", default="e1"); r.add_argument("--n", type=int, default=60)
    s = sub.add_parser("sim"); s.add_argument("--sim", required=True); s.add_argument("--out", required=True); s.add_argument("--n", type=int, default=60)
    c = sub.add_parser("compare"); c.add_argument("real"); c.add_argument("sim")
    a = ap.parse_args(argv)
    if a.cmd == "real": cmd_real(a)
    elif a.cmd == "sim": cmd_sim(a)
    else: compare(json.load(open(a.real)), json.load(open(a.sim)))


if __name__ == "__main__":
    main()
