"""Foot sliding metric: mean horizontal speed of the ankle while it is near the floor, IK off vs on."""
import sys, time; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from discosim import SIM_DIR
from discosim.avatar.skinned import Avatar
from discosim.avatar import motion as mocap
av = Avatar(SIM_DIR / "assets/dad_bod/dad_bod.glb")
spec = {"start": {"pos": [4.2, 0.2], "heading_deg": 180}, "steps": [
    {"action": "wave", "target": [2.5, 0.5], "face": "radar"}, {"action": "sit_stand", "target": [3.5, -1.2], "face": "radar"},
    {"action": "jog", "target": [1.6, 0.9]}, {"action": "walk", "target": [3.0, 1.5]}], "pad_end_s": 0.5}
scn = mocap.Scenario(spec, av.hips_h); av.ground_scenario(scn)
def metric(ik):
    ts = np.arange(0, scn.duration, 1 / 60); P = {"l": [], "r": []}
    for t in ts:
        R, p = av.pose_source(scn, t, ik=ik)
        P["l"].append(p[av.index["LeftFoot"]]); P["r"].append(p[av.index["RightFoot"]])
    out = {}
    for s in P:
        A = np.array(P[s]); v = np.linalg.norm(np.diff(A[:, :2], axis=0), axis=1) * 60
        low = A[1:, 2] < np.percentile(A[:, 2], 5) + 0.03
        out[s] = (round(float(v[low].mean()), 3), round(float(np.percentile(v[low], 90)), 3), int(low.sum()))
    return out
lock = av.attach_footlock(scn); print("contacts", lock.stats())
def slide(ik):
    res = {}
    for side, iv in lock.intervals.items():
        sp = []; tot = 0.0
        for t0, t1, anc in iv:
            ts = np.arange(t0 + 0.07, t1 - 0.07, 1 / 120)
            if len(ts) < 2: continue
            A = np.array([av.pose_source(scn, t, ik=ik)[1][av.index["LeftFoot" if side == "l" else "RightFoot"]] for t in ts])
            v = np.linalg.norm(np.diff(A[:, :2], axis=0), axis=1) * 120; sp.append(v); tot += ts[-1] - ts[0]
        v = np.concatenate(sp)
        res[side] = {"contact_s": round(tot, 2), "mean_slide_m_s": round(float(v.mean()), 3), "p90": round(float(np.percentile(v, 90)), 3)}
    return res
print("inside foot contacts, IK off:", slide(False))
print("inside foot contacts, IK on :", slide(True))
t = time.time(); [av.surface(scn, 3.0) for _ in range(20)]; print(f"pose+skin with IK {(time.time()-t)/20*1e3:.1f} ms")
