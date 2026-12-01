"""Depth camera check: rendered depth vs ray-cast ground truth (z along the optical axis) on a pixel grid.
python -m discosim.tools.check_depth  -> prints errors, writes outputs/inspect/depth_check.png"""
import sys, time
from pathlib import Path
import numpy as np
import pyvista as pv
import vtk

from discosim import INSPECT, CONFIGS
from discosim.core.config import SimConfig
from discosim.engine import SimEngine
from discosim.sensors.render import DepthRenderer, part_mesh, colorize, tri_faces

cfg = SimConfig.load(CONFIGS / "simulation_config.yaml"); eng = SimEngine(cfg)
eng.set_scenario({"start": {"pos": [2.6, 0.1], "heading_deg": 180.0}, "steps": [{"action": "walk", "target": [2.2, 0.1]}], "pad_end_s": 0.6})
verts, _ = eng.body(0.5)
dc = cfg.depth; cam = cfg.camera
pos = np.array(dc.position or cam.position, float); la = np.array(dc.look_at or cam.look_at, float)
f = la - pos; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f)
fx = (dc.width / 2) / np.tan(np.radians(dc.hfov_deg) / 2); cx, cy = dc.width / 2, dc.height / 2

# ground truth scene = what the depth renderer draws (non-emissive environment parts + props + avatar)
meshes = [part_mesh(p) for _, p in eng.env.visual_parts(False) if not p.emissive]
meshes.append(pv.PolyData(verts, tri_faces(eng.avatar.tris)))
scene = pv.merge([m.triangulate() for m in meshes])
obb = vtk.vtkOBBTree(); obb.SetDataSet(scene); obb.BuildLocator()

def gt(px, py, off=0.5):
    d = f + ((px + off - cx) / fx) * r - ((py + off - cy) / fx) * u
    pts = vtk.vtkPoints(); obb.IntersectWithLine(pos.tolist(), (pos + d * 50).tolist(), pts, None)
    if pts.GetNumberOfPoints() == 0: return np.nan
    hits = np.array([pts.GetPoint(i) for i in range(pts.GetNumberOfPoints())]); z = (hits - pos) @ f
    z = z[z > 0.05]; return z.min() if len(z) else np.nan

noise_k = dc.noise_k; dc.noise_k = 0.0                       # compare geometry without sensor noise
rd = DepthRenderer(eng.env, eng.avatar, dc, cam); rd.set_props(eng.props)
t0 = time.perf_counter(); img = rd.render(verts); ms = (time.perf_counter() - t0) * 1e3
ys, xs = np.meshgrid(np.linspace(8, dc.height - 9, 9).astype(int), np.linspace(8, dc.width - 9, 9).astype(int), indexing="ij")
G = np.array([[gt(x, y) for x in xs[0]] for y in ys[:, 0]])
R = img[ys, xs]
ok = np.isfinite(G) & (G <= dc.max_range_m) & (R > 0)
err = R[ok] - G[ok]
print(f"render {ms:.0f} ms, image {img.shape} {img.dtype}, valid {int((img > 0).sum())}/{img.size} px, "
      f"range {img[img > 0].min():.3f}..{img.max():.3f} m")
ae = np.abs(err)
# a rendered pixel integrates a footprint; on grazing surfaces (floor far away) depth changes ~15 cm per row, so compare
# against the ray-cast range over the pixel footprint (sample offsets 0 / 0.5 / 1 px) instead of one sample
GS = [G] + [np.array([[gt(x, y, off) for x in xs[0]] for y in ys[:, 0]]) for off in (0.0, 1.0)]
lo, hi = np.nanmin(GS, 0)[ok] - 0.01, np.nanmax(GS, 0)[ok] + 0.01
inside = float(((R[ok] >= lo) & (R[ok] <= hi)).mean())
print(f"vs ray cast ({ok.sum()} px): mean err {err.mean():+.4f} m, median |err| {np.median(ae):.4f} m, "
      f"inside the pixel-footprint range (+-1 cm): {100 * inside:.0f} %")
bottom = img[-12:]; print(f"bottom 12 rows: nearest {bottom[bottom > 0].min():.2f} m (sensor table must not fill the view)")
print("center px: render %.3f m, ray cast %.3f m" % (img[dc.height // 2, dc.width // 2], gt(dc.width // 2, dc.height // 2)))
disp = colorize(img, "depth", dc)
print(f"display: {len(np.unique(disp.reshape(-1, 3), axis=0))} colours, mean RGB {disp.reshape(-1, 3).mean(0).round(1).tolist()}")
from PIL import Image
Image.fromarray(np.concatenate([disp, np.repeat((np.clip(img / dc.max_range_m, 0, 1) * 255).astype(np.uint8)[:, :, None], 3, 2)], 1)).resize((896, 448)).save(INSPECT / "depth_check.png")
dc.noise_k = noise_k
sys.exit(0 if ok.sum() > 20 and np.median(ae) < 0.01 and inside >= 0.95 and abs(err.mean()) < 0.01 and bottom[bottom > 0].min() > 1.0 else 1)
