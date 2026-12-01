"""Pinhole projection helpers without rendering dependencies (no pyvista): usable headless, in CI and in recordings."""
from __future__ import annotations
import numpy as np


def project_bbox(verts, cam_cfg):
    """2D bounding box (x, y, w, h) of the avatar in a pinhole camera, plus the visible-vertex fraction."""
    pos = np.array(cam_cfg.position, float); f = np.array(cam_cfg.look_at, float) - pos; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    K = cam_cfg.intrinsics(); d = verts - pos; z = d @ f
    ok = z > 0.05
    if not ok.any(): return None, 0.0
    x = K["cx"] + K["fx"] * (d[ok] @ r) / z[ok]; y = K["cy"] - K["fy"] * (d[ok] @ u) / z[ok]
    inside = (x >= 0) & (x < cam_cfg.width) & (y >= 0) & (y < cam_cfg.height)
    if not inside.any(): return None, 0.0
    x0, x1 = np.clip([x.min(), x.max()], 0, cam_cfg.width - 1); y0, y1 = np.clip([y.min(), y.max()], 0, cam_cfg.height - 1)
    return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)], float(inside.mean() * ok.mean())
