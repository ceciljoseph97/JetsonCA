"""Render the environment: camera view (224 + 640 px) and an overview, to check models, textures, lighting."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, pyvista as pv
from PIL import Image
from discosim import SCRATCH, SIM_DIR, INSPECT
from discosim.env.environment import Environment
from discosim.avatar.skinned import Avatar
from discosim.avatar import walker
from discosim.core.config import CameraConfig
from discosim.sensors.render import CameraRenderer, add_environment, add_avatar, add_props
env = Environment.load("lab_room")
for o in [x for x in env.objects if x.bounds is not None]: print(f"{o.name:13s} {o.kind:5s} radio={o.radio_material:13s} bounds lo={np.round(o.bounds[0],2)} hi={np.round(o.bounds[1],2)} tris={len(o.radio_F)}")
C, N, A, K = env.radar_facets(); print("radar facets", len(C), "props", {k: np.round(v.bounds,2).tolist() for k, v in env.props.items()})
av = Avatar(SIM_DIR / "assets/dad_bod/dad_bod.glb"); w = walker.Walker(); v = av.surface(w, 1.5)
imgs = []
for size in (224, 640):
    cam = CameraConfig(width=size, height=size)
    r = CameraRenderer(env, av, cam, SCRATCH); r.set_props([{"name": "chair", "pos": [2.0, -1.0], "yaw": 2.5}])
    imgs.append(r.render(v)); r.close()
Image.fromarray(imgs[0]).save(INSPECT / "env_cam224.png"); Image.fromarray(imgs[1]).save(INSPECT / "env_cam640.png")
p = pv.Plotter(off_screen=True, window_size=(1400, 900), lighting="none"); p.set_background("#e9edf1", top="#ffffff")
add_environment(p, env, for_3d_view=True, cache_dir=SCRATCH); m = add_avatar(p, av, SCRATCH); m.points = v
add_props(p, env, [{"name": "chair", "pos": [2.0, -1.0], "yaw": 2.5}])
try: p.enable_ssao(radius=0.3)
except Exception: pass
p.camera_position = [(-2.6, -6.2, 6.2), (2.8, 0.0, 0.6), (0, 0, 1)]
p.screenshot(str(INSPECT / "env_overview.png")); print("saved")
