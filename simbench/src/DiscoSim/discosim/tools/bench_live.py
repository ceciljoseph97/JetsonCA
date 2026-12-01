import sys, time; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from discosim.engine import SimEngine
from discosim.core.config import SimConfig, bgt60
cfg = SimConfig(); cfg.radars = [bgt60("radar1", "live_20hz"), bgt60("radar2", "live_20hz", position=[0.35, -1.9, 0.9], look_at=[2.6, 0.15, 1.0])]
e = SimEngine(cfg); e.set_scenario({"start": {"pos": [4.2, 0.2], "heading_deg": 180}, "steps": [{"action": "walk", "target": [1.5, 0.0]}]})
e.radar_frame("radar1", 0.0)   # warm-up (CUDA)
for mode in ("separate", "shared body"):
    t0 = time.time(); n = 0
    for k in range(40):
        t = k / 20
        if mode == "shared body":
            v, dv = e.body(t, True)
            for r in ("radar1", "radar2"): e.radar_frame(r, t, v, dv); n += 1
        else:
            for r in ("radar1", "radar2"): e.radar_frame(r, t); n += 1
    dt = time.time() - t0
    print(f"{mode}: {n} radar frames in {dt:.2f} s -> {n/dt:.1f} frames/s ({n/dt/2:.1f} Hz per radar)")
t0 = time.time(); [e.body(k / 20, True) for k in range(40)]; print(f"body+velocity: {(time.time()-t0)/40*1e3:.1f} ms")
import numpy as np
v, dv = e.body(1.0, True); t0 = time.time(); [e.radars["radar1"].frame(v, dv) for _ in range(20)]; print(f"fast radar synth: {(time.time()-t0)/20*1e3:.1f} ms")
raw, _ = e.radars["radar1"].frame(v, dv); t0 = time.time(); [e.dsp["radar1"].process(raw) for _ in range(20)]; print(f"dsp: {(time.time()-t0)/20*1e3:.1f} ms")
