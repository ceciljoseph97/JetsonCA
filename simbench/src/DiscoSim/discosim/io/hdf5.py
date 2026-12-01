"""HDF5 clip export: one file per clip with every stream, its timestamps, per-frame labels and metadata.

/radar/<name>/rd32 [T,3,32,32] f32, raw [T,rx,chirps,samples] f16, t [T]
/camera/rgb [N,H,W,3] u8, /camera/depth [N,H,W] u16 (mm), /camera/thermal [N,h,w] f16 (deg C), /camera/t [N]
/labels/radar_frame [T] str, /labels/camera_bbox [N,4] f32 (x,y,w,h; NaN = not visible), /labels/camera_action [N] str
/gt/pelvis_xyz [T,3];  attrs: meta (JSON)"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def write_clip(path, radar: dict, camera: dict | None, labels: dict, gt: dict, meta: dict):
    import h5py
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    comp = dict(compression="gzip", compression_opts=4)
    with h5py.File(path, "w") as h:
        h.attrs["meta"] = json.dumps(meta, default=float)
        for name, d in radar.items():
            g = h.create_group(f"radar/{name}")
            for k, v in d.items():
                if v is None: continue
                g.create_dataset(k, data=np.asarray(v), **(comp if np.asarray(v).ndim > 1 else {}))
        if camera:
            g = h.create_group("camera")
            for k, v in camera.items():
                if v is not None: g.create_dataset(k, data=np.asarray(v), **(comp if np.asarray(v).ndim > 1 else {}))
        g = h.create_group("labels")
        for k, v in labels.items():
            v = np.asarray(v)
            g.create_dataset(k, data=v.astype("S") if v.dtype.kind in "UO" else v)
        g = h.create_group("gt")
        for k, v in gt.items(): g.create_dataset(k, data=np.asarray(v))
    return path
