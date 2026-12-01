"""Simulated takes of the Infineon 60 GHz radar gesture data set, with RGB / depth / thermal (resumable).

    python -m discosim.tools.ifx_clips --out <dir> --reps 5 --batch-size 36 --batch 0      # one small batch
    python -m discosim.tools.ifx_clips --out <dir> --reps 5 --batch-size 36 --list         # batch plan only
        [--classes Push,SwipeLeft,SwipeRight,SwipeUp,SwipeDown,Background] [--characters all|dad_bod,rb_...]
        [--modalities all] [--save-raw] [--shard 0/2]

Batches: the plan (reps x characters x classes) is cut into --batch-size takes in the order rep 0 first, characters
interleaved, all classes per character - so every batch is class-balanced and the first batches already cover many
characters. A batch can be stopped and re-run (finished takes are skipped); <out>/batches.csv logs every take.

One take = one person (character, seeded placement 0.6-1.0 m / -30..+30 deg, radar 0.95-1.35 m high, tempo, stroke
length, idle micro-motion) making one gesture in a 100-frame (3 s, 33.3 Hz) recording, radar preset
bgt60tr13c_ifx_gesture in the ifx_meeting_room scene. Per take and clock <out>/<sync|async>/<Class>/SIM_<Class>_<character>_<seed>.npz (same motion in both):
  radar1    (100, 3, 32, 32) float16 (--map-dtype)  gestureEdge range-Doppler tensors (vendored live BGT DSP, same as ifx_real)
  radar2    (100, 3, 32, 32) float32  second BGT60 (same preset) 0.35-0.6 m beside radar1, aimed at the hand;
            radar2_miss (100,) uint8 zeros (the real data set has one radar: there radar2 = zeros, radar2_miss = ones)
  label     int (Push 0, SwipeLeft 1, SwipeRight 2, SwipeUp 3, SwipeDown 4, Background 5), t (100,) s
  rgb       (100, H, W, 3) uint8, depth (100, H, W) uint16 mm, thermal (100, H, W) float16 deg C   (--modalities)
            from DiscoSim's own camera / depth / thermal sensors (pyvista + OpenGL), the camera on the radar
  joints    (100, J, 3) float16 m; stroke (2,) frame indices of the gesture stroke (-1 for Background)
  raw, raw2 (100, 3, 32, 64) float32 simulated IF of radar1 / radar2, the data set's layout: synced recording of the
            --raw-reps (default rep 0 = one take in five; 'all'), --raw-radars, --raw-dtype float16 (raw / rms + raw_scale),
            or every take and both recordings with --save-raw
  meta      JSON: take (all random choices), radar config, camera, character, environment, segments, data-set reference,
            motion_source ("procedural-calibrated") and the calibration file's hash / score (provenance)
Readable by Crossattention/explore_dataset.py (--data <out>)."""
from __future__ import annotations
import argparse, json, os, time, zlib
from pathlib import Path
import numpy as np

CLASSES = ["Push", "SwipeLeft", "SwipeRight", "SwipeUp", "SwipeDown", "Background"]


def seed_of(g, c, r, seed0=0):
    return seed0 + (zlib.crc32(f"{g}|{c}|{r}".encode()) & 0x7FFFFFFF) % 1_000_000


def plan(classes, chars, reps, seed0):
    """rep-major, then character, then class (batches stay class-balanced and spread over characters)"""
    return [(g, c, seed_of(g, c, r, seed0)) for r in range(reps) for c in chars for g in classes]


def provenance():
    """where the motion and the radar settings of a take come from (mixing data sources later stays traceable)"""
    import hashlib
    from pathlib import Path
    from discosim.ifx import takes
    f = Path(takes.__file__).with_name("calibration.json")
    if not f.exists(): return {"motion_source": "procedural-uncalibrated", "calibration": None}
    b = f.read_bytes(); cal = json.loads(b)
    import os
    from discosim.avatar import gesture as _g
    return {"motion_source": "procedural-calibrated",
            "calibration": {"file": "discosim/ifx/calibration.json", "sha1": hashlib.sha1(b).hexdigest()[:12], "written": cal.get("written"),
                            "score": cal.get("score"), "holdout": cal.get("holdout"),
                            "tempo_override": json.loads(os.environ["DISCOSIM_IFX_TEMPO"]) if os.environ.get("DISCOSIM_IFX_TEMPO") else None,
                            "stroke_shape": dict(_g.TARGET_SHAPE)}}


def make_engine(character):
    from discosim.core.config import SimConfig
    from discosim.core import registry
    from discosim.avatar import characters as chs
    from discosim.engine import SimEngine
    glb, h = chs.resolve(character)
    cfg = SimConfig(radars=[registry.make("bgt60tr13c_ifx_gesture", name="radar1"), registry.make("bgt60tr13c_ifx_gesture", name="radar2")],
                    environment="ifx_meeting_room",
                    character_glb=glb, character_height_m=h, foot_ik=False)
    return SimEngine(cfg)


def set_poses(eng, radar_poses, cam_pose):
    for r, (pos, la) in zip(eng.cfg.radars, radar_poses):
        r.position = [float(x) for x in pos]; r.look_at = [float(x) for x in la]
    eng.rebuild_radars()
    eng.cfg.camera.position = [float(x) for x in cam_pose[0]]; eng.cfg.camera.look_at = [float(x) for x in cam_pose[1]]
    # the RGB / depth / thermal renderers read the camera pose at every render (depth + thermal follow camera_rgb)


def close_renderers(eng):
    if eng._camera is not None: eng._camera.close(); eng._camera = None
    for k in list(eng._renderers): eng._renderers.pop(k).close()


# irregular clocking (the --clocks async variant): every sensor on its own clock as on the real bench, from core/timing.py
ASYNC_TIMING = {"profile": "realistic", "sensors": {
    "radar1": {"preset": "bgt60_usb"},                       # BGT60 over USB: own frame clock (random phase, drift), host jitter
    "radar2": {"preset": "bgt60_usb", "trigger": False},     # second board NOT locked to radar1: independent clock
    "camera_rgb": {"preset": "webcam_usb"},                  # webcam: own clock, latency, jitter, spikes, ~2 % drops
    "depth": {"trigger": True},                              # RGB-D rig: captured with the rgb frame, own transport
    "thermal": {"preset": "thermal_lepton"}}}                # LWIR core: own 8.7 Hz clock, flat-field freezes, drops
ASYNC_RATES = {"camera_rgb": 30.0, "depth": 30.0, "thermal": 8.7}


def _img(m, x):
    return x.astype(np.uint8) if m == "rgb" else np.clip(x * 1000, 0, 65535).astype(np.uint16) if m == "depth" else x.astype(np.float16)


def _take_setup(eng, gesture, character, seed):
    from discosim.ifx import takes
    tk = takes.sample(gesture, seed); tk["character"] = character
    src, r1pose, r2pose, cpose = takes.build(tk, eng.avatar)
    eng.source = src; eng.footlock = None; set_poses(eng, (r1pose, r2pose), cpose)
    return tk, src


def _meta(eng, tk, src, gesture, mods, stroke, clock, extra=None):
    from discosim.ifx.dataset import DOI
    rcfg = eng.cfg.radars[0]
    m = {"gesture": gesture, "simulated": True, "clock": clock, "frame_rate_hz": rcfg.frame_rate_hz, "take": {**tk, "label": gesture},
         "radar": rcfg.to_dict(), "radars": {r.name: {"position": r.position, "look_at": r.look_at, "preset": "bgt60tr13c_ifx_gesture"} for r in eng.cfg.radars},
         "radar2_note": "simulated only: second BGT60TR13C beside radar1 aimed at the gesture centre; real recordings have radar2 missing",
         "environment": eng.env.name, "character": eng.cfg.character_glb, "character_height_m": eng.cfg.character_height_m,
         "camera": {"position": eng.cfg.camera.position, "look_at": eng.cfg.camera.look_at, "width": eng.cfg.camera.width,
                    "height": eng.cfg.camera.height, "intrinsics": eng.cfg.camera.intrinsics()} if mods else None,
         "modalities": ["radar1", "radar2"] + list(mods), "stroke_frames": stroke.tolist(), "segments": src.labels()[:6],
         "joint_names": list(eng.avatar.base), "dataset": f"Infineon 60 GHz FMCW radar gesture data set, doi:{DOI}",
         **provenance()}
    m.update(extra or {}); return json.dumps(m, default=float)


def run_take(eng, gesture, character, seed, mods=(), save_raw=False, clocks=("sync",)):
    """save_raw: False | True (raw IF in both recordings) | "sync" (raw IF of the synced recording only)"""
    """-> {clock: npz dict}. The same take (same motion, same seed) recorded once per clock:
      sync   every sensor on one system clock: radar1, radar2, rgb, depth, thermal all at the same 100 instants k / 33.3 Hz
      async  every sensor on its own clock (ASYNC_TIMING): frames rendered at their true capture instants; each stream
             aligned to radar1 by host arrival (latest frame that had arrived = what a live reader loop holds) ->
             <sensor>_miss = 1 when no new frame arrived since the previous radar1 frame (or none yet); the true and
             host timestamps of every stream are kept (ts_<sensor>_capture / ts_<sensor>_host, idx_<sensor>); the radars
             also keep their native streams (radar2_stream: every frame that arrived, matching ts_radar2_*), so
             time-aware models and AdaptiveClock get the true frame sequence instead of the hold-aligned view."""
    from discosim.ifx import takes
    from discosim.ifx.dataset import RADAR, LABELS
    from discosim.ifx.process import Processor
    tk, src = _take_setup(eng, gesture, character, seed)
    rcfg = eng.cfg.radars[0]; names = [r.name for r in eng.cfg.radars]; n = RADAR["frames"]; f = rcfg.frame_rate_hz
    proc = lambda: Processor(rcfg.num_chirps, rcfg.num_samples, len(rcfg.rx_layout))
    si = takes.stroke_interval(tk); results = {}
    cache = {}
    def body(t):
        if t not in cache:
            if len(cache) > 4: cache.clear()
            cache[t] = eng.body(float(t), True)
        return cache[t]
    def joints_at(ts): return np.stack([eng.avatar.pose_source(src, float(t))[1].astype(np.float16) for t in ts])
    def stroke_at(tc):
        if not si: return np.array([-1, -1], np.int32)
        return np.array([int(np.searchsorted(tc, si[0])), min(int(np.searchsorted(tc, si[1])), len(tc) - 1)], np.int32)

    if "sync" in clocks:
        ts = np.arange(n) / f; P = {nm: proc() for nm in names}
        rd = {nm: np.zeros((n, 3, 32, 32), np.float32) for nm in names}; raws = {nm: [] for nm in names}; img = {m: [] for m in mods}
        for k, t in enumerate(ts):
            v, dv = body(t)
            for nm in names:
                raw, _ = eng.radars[nm].frame(v, dv); rd[nm][k] = P[nm].frame(raw)
                if save_raw: raws[nm].append(raw.astype(np.float32))
            for m in mods: img[m].append(_img(m, np.asarray(eng.render_camera(verts=v, kind=m))))
        stroke = stroke_at(ts)
        out = dict(radar1=rd["radar1"], radar2=rd["radar2"], radar2_miss=np.zeros(n, np.uint8), label=np.int64(LABELS[gesture]),
                   t=ts.astype(np.float32), joints=joints_at(ts), stroke=stroke,
                   meta=_meta(eng, tk, src, gesture, mods, stroke, "sync", {"timing": {"profile": "global_sync", "note": "all sensors on one clock, same instants"}}))
        for m in mods: out[m] = np.stack(img[m]); out[f"{m}_miss"] = np.zeros(n, np.uint8)
        if save_raw: out["raw"] = np.stack(raws["radar1"]); out["raw2"] = np.stack(raws["radar2"])
        results["sync"] = out

    if "async" in clocks:
        from discosim.core.timing import TimingModel
        tm = TimingModel({**ASYNC_TIMING, "seed": int(seed)})
        sens = [(nm, f) for nm in names] + [("camera_rgb" if m == "rgb" else m, ASYNC_RATES["camera_rgb" if m == "rgb" else m]) for m in mods]
        sched = tm.stack(sens, (n + 6) / f)
        key = lambda s: "rgb" if s == "camera_rgb" else s
        streams = {}
        for name, sc in sched.items():                                # frames that arrive, rendered at their true capture time
            ok = sc["kept"]; tc, th = sc["t_capture"][ok], sc["t_host"][ok]
            if name == "radar1": tc, th = tc[:n], th[:n]
            data, raws = [], []
            pr = proc() if name in names else None
            for t in tc:
                v, dv = body(t)
                if pr is not None:
                    raw, _ = eng.radars[name].frame(v, dv); data.append(pr.frame(raw))
                    if save_raw is True: raws.append(raw.astype(np.float32))
                else: data.append(_img(key(name), np.asarray(eng.render_camera(verts=v, kind=key(name)))))
            streams[name] = {"data": data, "tc": tc, "th": th, "raw": raws, "sc": sc}
        r1 = streams["radar1"]; th1 = r1["th"]; m1 = len(r1["data"])
        out = dict(radar1=np.stack(r1["data"]).astype(np.float32), label=np.int64(LABELS[gesture]), t=th1.astype(np.float32),
                   t_capture=r1["tc"].astype(np.float32), joints=joints_at(r1["tc"]), ts_radar1_capture=r1["tc"], ts_radar1_host=th1)
        timing = {"profile": "realistic (own clocks)", "spec": ASYNC_TIMING, "rates_hz": {nm: f for nm in names} | ASYNC_RATES, "sensors": {}}
        for name, st in streams.items():
            sc = st["sc"]
            timing["sensors"][name] = {"clock": sc["spec"].clock, "rate_hz": sc["rate_hz"], "drift_ppm": sc["drift_ppm"], "offset_s": sc["offset_s"],
                                       "frames_scheduled": int(len(sc["k"])), "frames_lost": int((~sc["kept"]).sum()), "preset": sc["spec"].preset}
            if name == "radar1": continue
            k = key(name)
            idx = np.searchsorted(st["th"], th1, side="right") - 1          # latest frame that had arrived at each radar1 frame
            new = np.r_[idx[0] >= 0, idx[1:] != idx[:-1]] & (idx >= 0)
            proto = st["data"][0] if st["data"] else (np.zeros((3, 32, 32), np.float32) if name in names else None)
            if proto is None: continue
            al = np.stack([st["data"][j] if j >= 0 else np.zeros_like(proto) for j in idx])
            out[k] = al.astype(np.float32) if name in names else al
            out[f"{k}_miss"] = (~new).astype(np.uint8); out[f"idx_{k}"] = idx.astype(np.int16)
            out[f"ts_{k}_capture"] = st["tc"]; out[f"ts_{k}_host"] = st["th"]
            if name in names: out[f"{k}_stream"] = np.stack(st["data"]).astype(np.float32)   # every frame that arrived (native clock)
            timing["sensors"][name]["new_frame_frac"] = float(new.mean())
        if save_raw is True:
            out["raw"] = np.stack(r1["raw"])
            if streams["radar2"]["raw"]: out["raw2_stream"] = np.stack(streams["radar2"]["raw"])
        stroke = stroke_at(r1["tc"]); out["stroke"] = stroke
        out["meta"] = _meta(eng, tk, src, gesture, mods, stroke, "async", {"timing": timing, "frames": m1,
                            "note": "arrays aligned to radar1 host arrival (sample-and-hold); *_miss = no new frame; ts_* = per-stream truth"})
        results["async"] = out
    return results


def main(argv=None):
    from discosim.avatar import characters as chs
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="outputs/ifx/sim"); ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--classes", default=",".join(CLASSES)); ap.add_argument("--characters", default="all")
    ap.add_argument("--modalities", default="all", help="rgb,depth,thermal | all | none (radar only; '' also works outside PowerShell)"); ap.add_argument("--save-raw", action="store_true")
    ap.add_argument("--raw-reps", default="0", help="reps that also store the raw IF ('0', '0,1', 'all'; 'none' or '' = none)")
    ap.add_argument("--raw-clocks", default="sync", help="recordings whose raw IF is kept for --raw-reps: 'sync' or 'sync,async'")
    ap.add_argument("--raw-radars", default="radar1,radar2", help="radars whose raw IF is kept (e.g. 'radar1')")
    ap.add_argument("--raw-dtype", default="float32", choices=["float32", "float16"],
                    help="float16 = raw / rms (scale-free, rms in <key>_scale); waveform models normalise per recording anyway")
    ap.add_argument("--map-dtype", default="float16", choices=["float16", "float32"], help="storage of the 32 x 32 maps (values 0-1)")
    ap.add_argument("--seed0", type=int, default=0); ap.add_argument("--shard", default="0/1"); ap.add_argument("--prefix", default="")
    ap.add_argument("--batch-size", type=int, default=0, help="takes per batch (0 = whole plan)"); ap.add_argument("--batch", default="",
                    help="batch index, range 0-3, or 'next' (first batch with missing takes)"); ap.add_argument("--list", action="store_true")
    ap.add_argument("--clocks", default="sync,async", help="sync (one clock) and/or async (own clocks): each take is recorded once per clock")
    a = ap.parse_args(argv); out = Path(a.out)
    mods = ["rgb", "depth", "thermal"] if a.modalities == "all" else [m for m in a.modalities.split(",") if m and m != "none"]
    chars = [c["name"] for c in chs.available()] if a.characters == "all" else a.characters.split(",")
    P = plan(a.classes.split(","), chars, a.reps, a.seed0)
    raw_reps = list(range(a.reps)) if a.raw_reps.strip() == "all" else [] if a.raw_reps.strip() in ("", "none") else [int(r) for r in a.raw_reps.split(",") if r.strip()]
    raw_seeds = {seed_of(g, c, r, a.seed0) for r in raw_reps if r < a.reps for g in a.classes.split(",") for c in chars}
    clocks = [c for c in a.clocks.split(",") if c]
    fpath = lambda x, ck: out / ck / f"{a.prefix}{x[0]}" / f"SIM_{x[0]}_{x[1]}_{x[2]}.npz"
    missing = lambda x: [ck for ck in clocks if not fpath(x, ck).exists()]
    done = lambda x: not missing(x)
    if a.batch_size:
        B = [P[k:k + a.batch_size] for k in range(0, len(P), a.batch_size)]
        if a.list or not a.batch:
            print(f"{len(P)} takes ({len(chars)} characters x {a.reps} reps x {len(a.classes.split(','))} classes) = {len(B)} batches of {a.batch_size}")
            for k, b in enumerate(B):
                nd = sum(map(done, b)); print(f"  batch {k:3d}: {len(b)} takes, {len(set(x[1] for x in b))} characters, done {nd}/{len(b)}")
            return
        if a.batch == "next":
            ks = [k for k, b in enumerate(B) if not all(map(done, b))][:1]
            if not ks: print("all batches done"); return
        elif "-" in a.batch: lo, hi = map(int, a.batch.split("-")); ks = list(range(lo, hi + 1))
        else: ks = [int(a.batch)]
        P = [x for k in ks for x in B[k]]; print(f"batch {', '.join(map(str, ks))} of {len(B) - 1}")
    i, n = map(int, a.shard.split("/")); P = P[i::n]
    todo = [x for x in P if not done(x)]
    from discosim.core import registry as _reg
    _r = _reg.make("bgt60tr13c_ifx_gesture")
    print(f"radar preset bgt60tr13c_ifx_gesture: rx_layout {_r.rx_layout}, hand_gain {_r.hand_gain}, leak {_r.leak_db} dB "
          f"(configs/sensors/bgt60tr13c_ifx_gesture.json)", flush=True)
    print(f"{len(P)} takes selected, {len(todo)} to do; sensors: radar1, radar2{''.join(', ' + m for m in mods)}; clocks: {', '.join(clocks)}", flush=True)
    out.mkdir(parents=True, exist_ok=True); log = out / "batches.csv"
    if not log.exists(): log.write_text("time,class,character,seed,seconds,file\n")
    eng = None; cur = None; t0 = time.time()
    for k, (g, c, sd) in enumerate(sorted(todo, key=lambda x: x[1])):
        if eng is None: eng = make_engine(c)
        elif c != cur: close_renderers(eng); eng.set_character(c, rescenario=False)
        cur = c
        t1 = time.time(); need = missing((g, c, sd))
        res = run_take(eng, g, c, sd, mods, True if a.save_raw else ((True if "async" in a.raw_clocks.split(",") else "sync") if sd in raw_seeds else False), need)
        for ck, r in res.items():
            if "raw2" in r and "radar2" not in a.raw_radars.split(","): r.pop("raw2")
            if "raw2_stream" in r and "radar2" not in a.raw_radars.split(","): r.pop("raw2_stream")
            if a.raw_dtype == "float16":                                     # scale-free: raw / rms (rms kept in <key>_scale)
                for key in ("raw", "raw2", "raw2_stream"):
                    if key in r:
                        sc = float(np.sqrt(np.mean(np.asarray(r[key], np.float64) ** 2))) or 1.0
                        r[key] = (np.asarray(r[key], np.float32) / sc).astype(np.float16); r[f"{key}_scale"] = np.float32(sc)
            for key in ("radar1", "radar2", "radar2_stream"):               # maps are 0-1: float16 halves the files
                if key in r: r[key] = r[key].astype(a.map_dtype)
            p = fpath((g, c, sd), ck); p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **r); os.replace(tmp, p)
        dt = time.time() - t1; left = (time.time() - t0) / (k + 1) * (len(todo) - k - 1)
        with open(log, "a") as fh: fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{g},{c},{sd},{dt:.1f},{'+'.join(need)}\n")
        print(f"{k + 1}/{len(todo)} {g} {c} seed {sd} [{'+'.join(need)}]: {dt:.1f} s (about {left / 60:.0f} min left)", flush=True)
    if eng is not None: close_renderers(eng)
    print("done ->", out)


if __name__ == "__main__":
    main()
