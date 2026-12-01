"""Side-view strip of a walk + turn with IK on/off (feet visible), for visual checking."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, pyvista as pv
from PIL import Image
from discosim import SIM_DIR, SCRATCH, INSPECT
from discosim.avatar.skinned import Avatar
from discosim.avatar import motion as mocap
from discosim.sensors.render import add_avatar
av = Avatar(SIM_DIR / "assets/dad_bod/dad_bod.glb")
spec = {"start": {"pos": [4.0, 0.0], "heading_deg": 180}, "steps": [{"action": "walk", "target": [2.0, 0.0]}, {"action": "walk", "target": [2.0, 1.5]}], "pad_end_s": 0.4}
scn = mocap.Scenario(spec, av.hips_h); av.ground_scenario(scn)
rows = []
for ik in (False, True):
    if ik: av.attach_footlock(scn)
    p = pv.Plotter(off_screen=True, window_size=(1600, 330)); p.set_background("white")
    p.add_mesh(pv.Plane(center=(3, 0.6, 0), direction=(0, 0, 1), i_size=6, j_size=4), color="#dddddd")
    for k, t in enumerate(np.linspace(0.3, scn.duration - 0.2, 9)):
        m = add_avatar(p, av, SCRATCH, name=f"a{k}"); m.points = av.surface(scn, float(t))
    for side in ("l", "r"):
        if ik:
            pts = np.array([a for _, _, a in av._locks[id(scn)].intervals[side]])
            if len(pts): p.add_points(pts, color="red" if side == "l" else "blue", point_size=10, render_points_as_spheres=True)
    p.camera_position = [(3.0, -6.5, 1.0), (3.0, 0.6, 0.6), (0, 0, 1)]; p.camera.parallel_projection = True; p.camera.parallel_scale = 1.3
    rows.append(p.screenshot(return_img=True)); p.close()
Image.fromarray(np.concatenate(rows, 0)).save(INSPECT / "ik_strip.png"); print("saved")
