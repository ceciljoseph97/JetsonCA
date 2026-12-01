"""Render DiscoSim gesture takes as gestureEdge clips: one npz per take, radar1 / radar2 (window, 3, 32, 32), label,
radar2_miss - the format of gestureEdge collect_drive.py, in <Class>/<n>.npz folders (Push, Pull, Palm_Hold, Palm_Tilt,
Idle), so the gestureEdge loaders and simreal/eda.py read them unchanged; plus ground truth (joints, palm target, body /
hand boxes) and, with --modalities, the preset camera's RGB / depth / thermal frames at the radar frame times.

Radar: a registry profile (default bgt60tr13c_gesture = the real 5 Hz gesture profile, 256 chirps x 128 samples) at
the preset's radar poses; frames every 1 / frame rate from t = 0 (the MTI state runs through the whole scenario);
processing = the vendored live BGT DSP (MTI, windows, FFTs) + the live 32 x 32 min-max preprocessing.
Takes: the scenario's gestures step (classes / reps / seed overridable); each clip = `window` frames centred on the
stroke; Idle clips come from a hands-resting stretch appended after the takes.

  python -m discosim.tools.gesture_clips --config configs/presets/gesture_table_colocated.yaml \\
      --classes Push,Pull,Hold --reps 5 --idle 5 --seed 0 --out ../Crossattention/artifacts/simreal/sim_clips
Works without torch (numpy radar synthesis, slower)."""
from __future__ import annotations
import argparse, copy, json, time
from pathlib import Path
import numpy as np

GE_LABELS = {"Push": 0, "Pull": 1, "Palm_Hold": 2, "Palm_Tilt": 3, "Idle": 11}     # gestureEdge collect label ids
RENAME = {"Hold": "Palm_Hold"}


CHARACTERS = {"dad_bod": ("assets/dad_bod/dad_bod.glb", 1.75)}


def character_path(name):
    """registry name (core/characters.py) | rig / GLB path -> (path, default height in m)."""
    from discosim.avatar import characters
    try: return characters.resolve(name)
    except ValueError as ex: raise SystemExit(str(ex))


def build(config, profile, classes=None, reps=None, seed=None, idle=0, window=40, protocol="sweep", radar_over=None, body=None,
          character=None, height=None):
    from discosim.core.config import SimConfig
    from discosim.core import registry
    from discosim.engine import SimEngine
    cfg = SimConfig.load(config)
    if character:
        cfg.character_glb, h0 = character_path(character); cfg.character_height_m = float(height or h0)
    if profile:
        keep = ("name", "position", "look_at", "clutter_scale", "clutter_flicker", "multipath", "multipath_planes", "snr_cap_db", "nf_db", "leak_db")
        cfg.radars = [registry.make(profile, **{k: copy.deepcopy(getattr(r, k)) for k in keep if hasattr(r, k)}) for r in cfg.radars]
    for r in cfg.radars:
        for k, v in (radar_over or {}).items(): setattr(r, k, v)
    eng = SimEngine(cfg)
    sc = copy.deepcopy(cfg.scenario); steps = []
    rate = cfg.radars[0].frame_rate_hz
    for s in sc["steps"]:
        if s["action"] == "gestures":
            g = dict(s.get("gestures") or {})
            if classes: g["classes"] = classes
            if reps is not None: g["reps"] = reps
            if seed is not None: g["seed"] = seed
            if protocol: g["protocol"] = protocol
            if body: g["body_motion"] = {**(g.get("body_motion") or {}), **body}
            g["labels"] = {**RENAME, **(g.get("labels") or {})}
            steps.append({"action": "gestures", "target": None, "gestures": g})
            if idle:                                     # hands resting: a gestures step without takes
                steps.append({"action": "gestures", "target": None,
                              "gestures": {"classes": [], "reps": 0, "lead_s": idle * window / rate + 2.0, "seed": g.get("seed", 0),
                                           **({"body_motion": g["body_motion"]} if g.get("body_motion") else {})}})
        else:
            steps.append({"action": s["action"], "target": [s["x"], s["y"]], "face": s.get("face_deg"),
                          "from_s": s.get("from_s"), "play_s": s.get("play_s")})
    scn = eng.set_scenario({"start": sc["start"], "steps": steps, "pad_end_s": 0.6})
    return cfg, eng, scn


OPTICAL = ("rgb", "depth", "thermal")


def project_bbox(verts, cam_cfg):
    """2D box (x, y, w, h) in the pinhole camera + visible-vertex fraction (same as sensors/render.project_bbox; copied so
    radar-only runs need no pyvista)."""
    pos = np.array(cam_cfg.position, float); f = np.array(cam_cfg.look_at, float) - pos; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    K = cam_cfg.intrinsics(); d = verts - pos; z = d @ f; ok = z > 0.05
    if not ok.any(): return None, 0.0
    x = K["cx"] + K["fx"] * (d[ok] @ r) / z[ok]; y = K["cy"] - K["fy"] * (d[ok] @ u) / z[ok]
    inside = (x >= 0) & (x < cam_cfg.width) & (y >= 0) & (y < cam_cfg.height)
    if not inside.any(): return None, 0.0
    x0, x1 = np.clip([x.min(), x.max()], 0, cam_cfg.width - 1); y0, y1 = np.clip([y.min(), y.max()], 0, cam_cfg.height - 1)
    return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)], float(inside.mean() * ok.mean())


def hand_mask(av, side="Right"):
    """Vertices whose strongest bone is a bone of that hand (wrist, palm, fingers)."""
    strongest = av.J[np.arange(len(av.J)), av.Wt.argmax(1)]
    return np.array([av.base[j].startswith(side + "Hand") for j in strongest])


def cut(scn, ts, window=40, rate=5.0, protocol="sweep", seed=0):
    """-> [(class, start index, meta)]. stroke: a window centred on each stroke. sweep: like the real drive clips, the
    window starts as the hand starts to rise (0-2 frames before), so ~1 s of reaching the start comes first.
    Idle windows tile the resting stretch."""
    labs = scn.labels(); clips = []; rng = np.random.default_rng([seed, 99])
    for l in labs:
        if l.get("gesture"):
            if protocol == "sweep": i0 = int(round(l["t0"] * rate)) - int(rng.integers(0, 3))
            else: mid = 0.5 * (l["stroke"][0] + l["stroke"][1]); i0 = int(round(mid * rate)) - window // 2
            i0 = int(np.clip(i0, 0, len(ts) - window)); clips.append((l["label"], i0, l))
    idle = [s for s in scn.segs if s["kind"] == "hold" and not s["gest"].takes]
    for s in idle:
        a = int(np.ceil((s["t0"] + 1.5) * rate)); b = int(np.floor(s["t1"] * rate))
        for i0 in range(a, b - window + 1, window):
            clips.append(("Idle", i0, {"t0": round(i0 / rate, 3), "t1": round((i0 + window) / rate, 3), "label": "Idle"}))
    return sorted(clips, key=lambda c: c[1])


def render_and_save(cfg, eng, scn, ts, clips, out, mods=(), window=40, meta=None, progress=True):
    """Radar on every frame (the MTI state runs through the whole scenario); camera images and ground truth only on the
    frames inside a clip window; each clip is written as soon as its window is complete (bounded memory).
    Per clip npz: radar1 / radar2 (window, 3, 32, 32), label, radar2_miss, t; with modalities: rgb (window, H, W, 3)
    uint8, depth (window, H, W) uint16 mm, thermal (window, H, W) float16; ground truth (always): joints (window, J, 3),
    palm_target (window, 3, NaN outside gestures), body_bbox / hand_bbox (window, 4) xywh in camera pixels (NaN when not
    in view) + body_visible / hand_visible fractions."""
    from discosim.sensors.radar.bgt_dsp import DopplerAlgo, do_preprocessing
    names = [r.name for r in cfg.radars]; av = eng.avatar; hm = hand_mask(av)
    algos = {r.name: DopplerAlgo({"num_chirps_per_frame": r.num_chirps, "num_samples_per_chirp": r.num_samples}, len(r.rx_layout))
             for r in cfg.radars}
    rad = {n: np.zeros((len(ts), 3, 32, 32), np.float32) for n in names}
    need = sorted({k for _, i0, _ in clips for k in range(i0, i0 + window)}); needset = set(need)
    end_at = {}
    for c in clips: end_at.setdefault(c[1] + window - 1, []).append(c)
    frames = {}; counts = {}; t0 = time.time(); outp = Path(out)
    bb = lambda v: (project_bbox(v, cfg.camera) if len(v) else (None, 0.0))
    for k, t in enumerate(ts):
        t = float(t); v, dv = eng.body(t, True)
        for r in cfg.radars:
            raw, _ = eng.radars[r.name].frame(v, dv)
            maps = [algos[r.name].compute_doppler_map(raw[i].astype(np.float64), i) for i in range(raw.shape[0])]
            rad[r.name][k] = do_preprocessing(maps)[:3]
        if k in needset:
            f = {}
            for m in mods:
                img = np.asarray(eng.render_camera(verts=v, kind=m))
                f[m] = (img.astype(np.uint8) if m == "rgb" else np.clip(img * 1000, 0, 65535).astype(np.uint16) if m == "depth"
                        else img.astype(np.float16))
            R, p = av.pose_source(eng.source, t); f["joints"] = p.astype(np.float32)
            h = scn.hand(t) if hasattr(scn, "hand") else None
            f["palm_target"] = np.asarray(h["pos"], np.float32) if h is not None and h.get("pos") is not None else np.full(3, np.nan, np.float32)
            b, vis = bb(v); f["body_bbox"] = np.asarray(b if b else [np.nan] * 4, np.float32); f["body_visible"] = np.float32(vis)
            b, vis = bb(v[hm]); f["hand_bbox"] = np.asarray(b if b else [np.nan] * 4, np.float32); f["hand_visible"] = np.float32(vis)
            frames[k] = f
        for cls, i0, info in end_at.get(k, []):                            # a window is complete: write the clip
            d = outp / cls; d.mkdir(parents=True, exist_ok=True); n = counts.get(cls, len(list(d.glob("*.npz")))); counts[cls] = n + 1
            sl = slice(i0, i0 + window); F = [frames[j] for j in range(i0, i0 + window)]
            extra = {key: np.stack([fr[key] for fr in F]) for key in F[0]}
            np.savez_compressed(d / f"{n:04d}.npz", radar1=rad[names[0]][sl], radar2=rad[names[1]][sl],
                                label=np.int64(GE_LABELS.get(cls, -1)), radar2_miss=np.zeros(window, np.uint8),
                                t=ts[sl].astype(np.float32), **extra,
                                meta=json.dumps({**(meta or {}), "take": info, "joint_names": list(av.base), "modalities": list(mods)}, default=float))
        if frames:                                                          # drop frames no remaining clip needs
            lo = min([c[1] for c in clips if c[1] + window - 1 > k] or [k + 1])
            for j in [j for j in frames if j < lo]: del frames[j]
        if progress and (k % 20 == 0 or k == len(ts) - 1):
            print(f"  frame {k + 1}/{len(ts)}  t={t:.1f}s  {(time.time() - t0) / (k + 1):.2f} s/frame", flush=True)
    man = outp / "manifest.json"; mf = json.loads(man.read_text()) if man.exists() else {}
    for cls in counts: mf[cls] = len(list((outp / cls).glob("*.npz")))
    man.write_text(json.dumps(mf, indent=1)); return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description="DiscoSim gesture takes -> gestureEdge clips")
    ap.add_argument("--config", default="configs/presets/gesture_table_colocated.yaml")
    ap.add_argument("--profile", default="bgt60tr13c_gesture", help="radar registry id ('' = keep the preset's radars)")
    ap.add_argument("--classes", default="Push,Pull,Hold"); ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--idle", type=int, default=0, help="Idle clips to add")
    ap.add_argument("--window", type=int, default=40); ap.add_argument("--out", required=True)
    ap.add_argument("--protocol", default="sweep", choices=["sweep", "stroke"], help="sweep = the real drive clips (slow); stroke = quick strokes")
    ap.add_argument("--snr-cap", type=float, default=None, help="radar snr_cap_db override (near-field calibration)")
    ap.add_argument("--nf", type=float, default=None, help="radar nf_db override")
    ap.add_argument("--clutter", type=float, default=None, help="radar clutter_scale override")
    ap.add_argument("--flicker", type=float, default=None, help="radar clutter_flicker override (per-frame static-clutter change)")
    ap.add_argument("--modalities", default="", help="optical streams to render with each clip: rgb,depth,thermal or 'all' "
                    "(ground truth - joints, palm target, body / hand boxes - is always saved)")
    ap.add_argument("--character", default=None, help="character name (python -m discosim.core.characters lists them: dad_bod, rb_* ...) or a rig / GLB path "
                    "(default: the config's character)")
    ap.add_argument("--height", type=float, default=None, help="character height in m (default: the character's own)")
    ap.add_argument("--breath-deg", default=None, help="body breathing pitch range, e.g. 0.3,0.6 (deg)")
    ap.add_argument("--sway-deg", type=float, default=None, help="postural sway amplitude (deg)")
    a = ap.parse_args(argv)
    body = {}
    if a.breath_deg: body["breath_deg"] = [float(x) for x in a.breath_deg.split(",")]
    if a.sway_deg is not None: body["sway_deg"] = a.sway_deg
    over = {k: v for k, v in (("snr_cap_db", a.snr_cap), ("nf_db", a.nf), ("clutter_scale", a.clutter), ("clutter_flicker", a.flicker)) if v is not None}
    cfg, eng, scn = build(a.config, a.profile, [c for c in a.classes.split(",") if c], a.reps, a.seed, a.idle, a.window, a.protocol, over, body, a.character, a.height)
    r = cfg.radars[0]
    print(f"character {cfg.character_glb} ({cfg.character_height_m:.2f} m); scenario {scn.duration:.1f} s, radars {[x.name for x in cfg.radars]} ({r.sensor_id}: {r.num_chirps} chirps x {r.num_samples}, "
          f"{r.frame_rate_hz:g} Hz), takes {sum(1 for l in scn.labels() if l.get('gesture'))}", flush=True)
    mods = list(OPTICAL) if a.modalities == "all" else [m for m in a.modalities.split(",") if m]
    bad = [m for m in mods if m not in OPTICAL]
    if bad: raise SystemExit(f"unknown modality {bad} (have {OPTICAL})")
    ts = np.arange(0.0, scn.duration, 1.0 / r.frame_rate_hz)
    clips = cut(scn, ts, a.window, r.frame_rate_hz, a.protocol, a.seed)
    print(f"  {len(clips)} clips; modalities: radar" + "".join(f", {m}" for m in mods) + f" (camera {cfg.camera.width}x{cfg.camera.height})", flush=True)
    n = render_and_save(cfg, eng, scn, ts, clips, a.out, mods, a.window,
                        {"config": a.config, "character": cfg.character_glb, "character_height_m": cfg.character_height_m,
                         "profile": r.sensor_id, "seed": a.seed, "frame_rate_hz": r.frame_rate_hz, "protocol": a.protocol,
                         "camera": {"position": cfg.camera.position, "look_at": cfg.camera.look_at, "width": cfg.camera.width,
                                    "height": cfg.camera.height, "intrinsics": cfg.camera.intrinsics()},
                         "radar": {k: getattr(r, k) for k in ("snr_cap_db", "nf_db", "clutter_scale", "clutter_flicker", "leak_db")}})
    print(f"-> {a.out}: " + ", ".join(f"{k} {v}" for k, v in sorted(n.items())))


if __name__ == "__main__":
    main()
