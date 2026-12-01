"""Small verification set for the Infineon gesture simulation: one simulated take per class and character (all sensors) next to
one real recording per class, then a check of every file, ready for Crossattention/explore_dataset.py.

    python -m discosim.tools.ifx_verify --real <...\\60ghzFMCW\\fulldata> [--out outputs/ifx/verify] [--characters rb_male_adult_08,rb_female_adult_02]
        [--modalities all] [--check-only]

  <out>/sync/<Class>/SIM_*.npz   simulated, all sensors on one clock (radar1, radar2, rgb, depth, thermal, joints, raw)
  <out>/async/<Class>/SIM_*.npz  the same takes, every sensor on its own clock (aligned to radar1 + per-stream timestamps)
  <out>/real/<Class>/*.npz       real (radar1 only), same radar processing
Then:  cd ..\\Crossattention  &&  python explore_dataset.py --data ..\\DiscoSim\\<out>"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np


def check(out):
    """-> list of problems (empty = fine); prints one line per file"""
    from discosim.ifx.dataset import LABELS, RADAR
    bad = []; files = sorted(p for p in Path(out).rglob("*.npz") if not p.name.endswith(".tmp.npz"))
    if not files: return [f"no npz files under {out}"]
    for f in files:
        z = np.load(f, allow_pickle=False); m = json.loads(str(z["meta"])); r = z["radar1"]; cls = f.parent.name; msg = []
        if r.dtype == np.float16: r = r.astype(np.float32)
        if r.shape != (100, 3, 32, 32) or r.dtype not in (np.float32, np.float16): msg.append(f"radar1 {r.shape} {r.dtype}")
        if not np.isfinite(r).all(): msg.append("radar1 not finite")
        if int(z["label"]) != LABELS.get(cls, -1): msg.append(f"label {int(z['label'])} != {cls}")
        if abs(float(m.get("frame_rate_hz", 0)) - RADAR["frame_rate_hz"]) > 0.1: msg.append(f"frame_rate {m.get('frame_rate_hz')}")
        act = float(np.abs(np.diff(r, axis=0)).mean())
        info = [f"radar1 ok, motion {act:.3f}"]
        if "radar2" not in z.files or "radar2_miss" not in z.files: msg.append("radar2 / radar2_miss missing")
        else:
            r2 = z["radar2"]; miss = float(z["radar2_miss"].mean())
            if r2.shape != r.shape: msg.append(f"radar2 {r2.shape}")
            elif m.get("simulated"):
                a2 = float(np.abs(np.diff(r2, axis=0)).mean())
                if miss >= 0.99 or a2 < 1e-4 or (m.get("clock") == "sync" and miss > 0): msg.append(f"radar2 empty (miss {miss:.2f})")
                else: info.append(f"radar2 ok, motion {a2:.3f}" + (f", no new frame {miss:.0%}" if miss else ""))
                if m.get("clock") == "async":
                    for k in ("ts_radar1_host", "ts_radar2_host"):
                        if k not in z.files: msg.append(f"{k} missing")
                    th = z["ts_radar1_host"]; dt = np.diff(th) * 1e3
                    info.append(f"async: radar1 frame gap {dt.min():.0f}-{dt.max():.0f} ms" + "".join(
                        f", {k} new {1 - float(z[k + '_miss'].mean()):.0%}" for k in ("rgb", "thermal") if k + "_miss" in z.files))
            else: info.append("radar2 n/a (real data set has one radar)")
        for k, shp, dt in (("rgb", 3, np.uint8), ("depth", 2, np.uint16), ("thermal", 2, np.float16)):
            if k not in z.files: continue
            x = z[k]
            if len(x) != 100 or x.ndim != shp + 1 or x.dtype != dt: msg.append(f"{k} {x.shape} {x.dtype}"); continue
            if k == "rgb": info.append(f"rgb {x.shape[1]}x{x.shape[2]} mean {x.mean():.0f}" + (" (BLANK)" if x.std() < 2 else ""))
            if k == "depth": nz = x[x > 0]; info.append(f"depth {nz.min() / 1e3:.2f}-{nz.max() / 1e3:.2f} m" if nz.size else "depth EMPTY")
            if k == "thermal": info.append(f"thermal {float(x.min()):.1f}-{float(x.max()):.1f} C")
            if (k == "rgb" and x.std() < 2) or (k == "depth" and not (x > 0).any()): msg.append(f"{k} empty")
        if m.get("simulated"):
            tk = m["take"]; info.append(f"d {tk['distance_m']:.2f} m, {tk['angle_deg']:+.0f} deg, radar {tk['radar_height_m']:.2f} m, stroke frames {m['stroke_frames']}")
        else: info.append(f"{m.get('person')} {m.get('room')}")
        print(f"{'FAIL' if msg else 'ok  '} {f.parent.parent.name}/{cls}/{f.name}: " + "; ".join(msg + info))
        bad += [f"{f}: {x}" for x in msg]
    return bad


def main(argv=None):
    from discosim.tools import ifx_clips, ifx_real
    ap = argparse.ArgumentParser(); ap.add_argument("--real", default=""); ap.add_argument("--out", default="outputs/ifx/verify")
    ap.add_argument("--characters", default="rb_male_adult_08,rb_female_adult_02",
                    help="comma list; one take per class per character"); ap.add_argument("--modalities", default="all"); ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--clocks", default="sync,async")
    a = ap.parse_args(argv); out = Path(a.out)
    if not a.check_only:
        ifx_clips.main(["--out", str(out), "--reps", "1", "--characters", a.characters, "--modalities", a.modalities, "--save-raw",
                        "--clocks", a.clocks])
        if a.real: ifx_real.main(["--data", a.real, "--out", str(out / "real"), "--per-class", "1", "--rooms", "e1", "--workers", "1"])
        else: print("no --real given: simulated takes only")
    bad = check(out)
    print("\nALL OK" if not bad else f"\n{len(bad)} problem(s):\n  " + "\n  ".join(bad))
    shown = str(out) if out.is_absolute() else "..\\DiscoSim\\" + str(out).replace("/", "\\")
    print(f"\nnext:  cd ..\\Crossattention  &&  python explore_dataset.py --data {shown}")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
