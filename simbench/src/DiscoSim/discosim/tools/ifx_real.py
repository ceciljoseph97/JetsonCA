"""Real recordings of the Infineon 60 GHz radar gesture data set in the layout of tools/ifx_clips.py (resumable).

    python -m discosim.tools.ifx_real --data <...\\60ghzFMCW\\fulldata> --out outputs/ifx/real [--rooms e1] [--persons u2,u3]
        [--per-class N] [--prefix real_] [--workers 4]

Per recording <out>/<prefix><Class>/<name>.npz: radar1 (100, 3, 32, 32) float32 from the same processing as the simulated
takes (ifx.process.convert_recording: ADC counts / 4095 -> vendored live BGT DSP -> 32 x 32 min-max); radar2 zeros + radar2_miss ones (one radar
in the data set; the simulated takes have a second one), label, t, meta (person, room, sample). No camera
in the data set."""
from __future__ import annotations
import argparse, json, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np


def one(rec, out, prefix, dtype="float32"):
    from discosim.ifx.process import convert_recording
    convert_recording(rec, Path(out) / f"{prefix}{rec['gesture']}" / f"{rec['name']}.npz", np.dtype(dtype)); return rec["name"]


def select(recs, rooms=None, persons=None, per_class=0):
    out, n = [], {}
    for r in recs:
        if (rooms and r["room"] not in rooms) or (persons and r["person"] not in persons) or r.get("anomaly"): continue
        if per_class and n.get(r["gesture"], 0) >= per_class: continue
        n[r["gesture"]] = n.get(r["gesture"], 0) + 1; out.append(r)
    return out


def main(argv=None):
    from discosim.ifx.dataset import index
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", default="outputs/ifx/real")
    ap.add_argument("--rooms", default=""); ap.add_argument("--persons", default=""); ap.add_argument("--per-class", type=int, default=0)
    ap.add_argument("--prefix", default=""); ap.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args(argv)
    recs = select(index(a.data), [x for x in a.rooms.split(",") if x], [x for x in a.persons.split(",") if x], a.per_class)
    print(f"{len(recs)} recordings -> {a.out}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for i, name in enumerate(ex.map(one, recs, [a.out] * len(recs), [a.prefix] * len(recs), [a.dtype] * len(recs), chunksize=8)):
            if (i + 1) % 200 == 0 or i + 1 == len(recs): print(f"{i + 1}/{len(recs)}", flush=True)
    print("done")


if __name__ == "__main__":
    main()
