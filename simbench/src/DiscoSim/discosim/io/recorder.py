"""Clip writer (data/walking layout + HDF5 + bundle npz): what SimEngine.record() simulated, written to disk.

    out/radar/NN.npy            rd32 of the first radar (BGT HAR contract)        out/<radar>/NN.npy   rd32 per radar
    out/rd_<radar>/NN.npy       full range-Doppler (dB, float16) for radars without rd32 (TI / ATR24C presets)
    out/raw_<radar>/NN.npy      raw IF cube per frame (float16 real IF, complex64 complex IF)
    out/camera|depth|thermal/NN.npy, out/labels/NN.json (camera intrinsics, 2D boxes, visibility, action per frame)
    out/gt/NN.json              GT schema 1 per radar1 frame: t_capture, t_host, tracks [{track_id, class, label, pose, bbox3d,
                                bbox2d, visible}] (+ pelvis_xyz as before)
    out/meta/NN.json            clip meta (radar configs, products, timestamps, labels, scenario, timing)
    out/h5/clip_NN.h5           everything above in one HDF5 file (canonical); out/bundle/clip_NN.npz compact bundle
Product names: rd@<radar>, rd32@<radar>, raw@<radar>, rgb@camera_rgb, depth@depth, thermal@thermal, gt (docs/ARCHITECTURE.md)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def _sub(nm):
    return nm if nm in ("radar1", "radar2") else f"radar_{nm}"


def write_clip(out, stems, c, hdf5=True, bundle=True):
    out = Path(out); names, res, cam, extra, opt, own_opt = c["names"], c["res"], c["cam"], c["extra"], c["opt"], c["own_opt"]
    cam_t, cam_host, meta, gt, frame_labels = c["cam_t"], c["cam_host"], c["meta"], c["gt"], c["frame_labels"]
    has32 = {n: bool(res[n]["rd32"]) and res[n]["rd32"][0] is not None for n in names}
    for sub in ("radar", "meta", "gt") + (("bundle",) if bundle else ()):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for k, nm in enumerate(names):
        (out / _sub(nm)).mkdir(exist_ok=True); (out / f"raw_{nm}").mkdir(exist_ok=True)
        if has32[nm]:
            arr = np.stack(res[nm]["rd32"]).astype(np.float32)
            np.save(out / _sub(nm) / f"{stems}.npy", arr)
            if k == 0: np.save(out / "radar" / f"{stems}.npy", arr)
        elif res[nm]["rd"]:                                               # no BGT tensor: the full range-Doppler map
            (out / f"rd_{nm}").mkdir(exist_ok=True); np.save(out / f"rd_{nm}" / f"{stems}.npy", np.stack(res[nm]["rd"]))
        np.save(out / f"raw_{nm}" / f"{stems}.npy", np.stack(res[nm]["raw"]))
    if cam:
        cc = c["camera_cfg"]
        (out / "camera").mkdir(exist_ok=True); np.save(out / "camera" / f"{stems}.npy", np.stack(cam))
        if "depth" in extra:
            (out / "depth").mkdir(exist_ok=True)
            np.save(out / "depth" / f"{stems}.npy", np.clip(np.stack(extra["depth"]) * 1000, 0, 65535).astype(np.uint16))
        if "thermal" in extra:
            (out / "thermal").mkdir(exist_ok=True); np.save(out / "thermal" / f"{stems}.npy", np.stack(extra["thermal"]).astype(np.float16))
        (out / "labels").mkdir(exist_ok=True)
        (out / "labels" / f"{stems}.json").write_text(json.dumps({
            "camera_intrinsics": cc.intrinsics(), "image_size": [cc.width, cc.height],
            "frames": [{"t": float(t), "track_id": 0, "class": "human", "bbox_xywh": b, "visible_fraction": round(float(vv), 3), "action": a}
                       for t, b, vv, a in zip(cam_t, extra["bbox"], extra["vis"], extra["action"])]}, indent=1, default=float))
    (out / "gt" / f"{stems}.json").write_text(json.dumps(gt, default=float))
    (out / "meta" / f"{stems}.json").write_text(json.dumps(meta, indent=1, default=float))
    if hdf5:
        from discosim.io.hdf5 import write_clip as h5_write
        tr = [g["tracks"][0] for g in gt]
        nan4 = [np.nan] * 4
        h5_write(out / "h5" / f"clip_{stems}.h5",
                 {n: {"rd32": np.stack(res[n]["rd32"]) if has32[n] else None,
                      **({"rd": np.stack(res[n]["rd"])} if not has32[n] and res[n]["rd"] else {}),
                      "raw": np.stack(res[n]["raw"]), "t": np.array(res[n]["t_host"]), "t_capture": np.array(res[n]["t"]),
                      "frame_index": np.array(res[n]["k"])} for n in names},
                 ({"rgb": np.stack(cam), "t": np.array(cam_host), "t_capture": np.array(cam_t),
                   **{f"{k}_t": np.array(opt[k]["t_host"]) for k in own_opt}, **{f"{k}_t_capture": np.array(opt[k]["t"]) for k in own_opt},
                   "depth": np.clip(np.stack(extra["depth"]) * 1000, 0, 65535).astype(np.uint16) if "depth" in extra else None,
                   "thermal": np.stack(extra["thermal"]).astype(np.float16) if "thermal" in extra else None} if cam else None),
                 {"radar_frame": frame_labels, **({"camera_bbox": np.array(extra["bbox"], np.float32), "camera_action": extra["action"]} if cam else {})},
                 {"pelvis_xyz": np.array([g["pelvis_xyz"] for g in gt]),
                  "t_capture": np.array([g["t_capture"] for g in gt], float),
                  "track_id": np.zeros(len(gt), np.int32),
                  "yaw_rad": np.array([x["pose"]["yaw_rad"] for x in tr], float),
                  "bbox3d": np.array([x["bbox3d"] for x in tr], float).reshape(len(gt), 2, 3) if gt else np.zeros((0, 2, 3)),
                  "bbox2d": np.array([x["bbox2d"] or nan4 for x in tr], float).reshape(len(gt), 4) if gt else np.zeros((0, 4)),
                  "visible": np.array([x["visible"] for x in tr], float)}, meta)
    if not bundle: return out, stems
    np.savez_compressed(out / "bundle" / f"clip_{stems}.npz",
                        **{f"{n}_rd32": np.stack(res[n]["rd32"]) for n in names if has32[n]},
                        **{f"{n}_rd": np.stack(res[n]["rd"]) for n in names if not has32[n] and res[n]["rd"]},
                        **{f"{n}_t": np.array(res[n]["t_host"]) for n in names}, **{f"{n}_t_capture": np.array(res[n]["t"]) for n in names},
                        **({"camera": np.stack(cam), "camera_t": np.array(cam_host), "camera_t_capture": np.array(cam_t)} if cam else {}),
                        labels=np.array(frame_labels), meta=json.dumps(meta, default=float))
    return out, stems
