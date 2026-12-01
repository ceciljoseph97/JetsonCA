import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from discosim import SIM_DIR
from discosim.avatar.skinned import Avatar
from discosim.avatar import motion as mocap
av = Avatar(SIM_DIR / "assets/dad_bod/dad_bod.glb")
print("rest ankle z", av.p_rest[av.index["LeftFoot"]][2].round(3), "rest toe z", av.p_rest[av.index["LeftToeBase"]][2].round(3))
spec = {"start": {"pos": [4.2, 0.2], "heading_deg": 180}, "steps": [{"action": "walk", "target": [1.0, 0.3]}], "pad_end_s": 0.5}
scn = mocap.Scenario(spec, av.hips_h); av.ground_scenario(scn); print("ground", scn.ground)
ts = np.arange(0.5, scn.duration - 0.5, 1 / 60)
A = np.array([av.pose_source(scn, t, ik=False)[1][[av.index["LeftFoot"], av.index["LeftToeBase"]]] for t in ts])
z = A[:, 0, 2]; zt = A[:, 1, 2]; v = np.r_[0, np.linalg.norm(np.diff(A[:, 0, :2], axis=0), axis=1) * 60]
print("ankle z pct 5/25/50/75:", np.percentile(z, [5, 25, 50, 75]).round(3), " toe z pct:", np.percentile(zt, [5, 25, 50]).round(3))
lo = z < np.percentile(z, 30)
print("speed when ankle in lowest 30%: pct 10/50/90", np.percentile(v[lo], [10, 50, 90]).round(2), " overall walking speed ~", round(float(np.linalg.norm(A[-1, 0, :2] - A[0, 0, :2]) / (ts[-1] - ts[0])), 2))
for i in range(0, 120, 6): print(f"t={ts[i]:.2f} z={z[i]:.3f} v={v[i]:.2f}")
