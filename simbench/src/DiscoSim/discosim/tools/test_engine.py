"""Headless check: fast model on the same walk as data/walking_sim/gen/00 (Sionna), timing + stats."""
import sys, json, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from discosim.engine import SimEngine, SIM
from discosim import DATA
from discosim.avatar import walker
e = SimEngine()
m = json.loads((DATA / "walking_sim/gen/meta/00.json").read_text())["walk"]
e.source = walker.Walker(walker.Body(), walker.BackAndForth(near=m["near"], far=m["far"], lateral=m["lateral"], speed=m["speed"]))
t = time.time(); v, dv = e.body(2.0, True); tb = time.time() - t
t = time.time(); o = e.radar_frame("radar1", 2.0, v, dv); tr = time.time() - t
print(f"body+vel {tb*1e3:.1f} ms, radar frame {tr*1e3:.1f} ms, scatterers {o['n_scatterers']}, points {len(o['points'])}")
t = time.time()
out, stem = e.record(DATA / "fast_sim/walk", 0, duration=10.0, label="walk")
print(f"record 10 s (2 radars @3 Hz): {time.time()-t:.1f} s")
for i in (3, 9):
    o = e.radar_frame("radar1", i / 3.0)
    print("t", i/3, "top points (x,y,z,v,snr,R):", np.round(o["points"][:3], 2).tolist())
print("gt pelvis at t=1,3:", json.loads((out / "gt/00.json").read_text())[3]["pelvis_xyz"], json.loads((out / "gt/00.json").read_text())[9]["pelvis_xyz"])
