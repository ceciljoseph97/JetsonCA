"""Person boxes for the camera frames of the simulated (or real) HAR set from a pretrained COCO person detector
(torchvision Faster R-CNN MobileNetV3-large FPN or SSDlite), cached next to the clip so training reads them like the
ground-truth boxes. train_har_sim.py --crop detector crops RGB / depth / thermal around them; --crop gt uses the
simulator's boxes (labels/NN.json). On simulated data the script also reports how well the detector matches the ground
truth (mean IoU, recall at IoU 0.5), so the detector path is checked before real recordings.

    python person_boxes.py --data <har_sim> [--model frcnn|ssdlite] [--score 0.5] [--batch 32]

Writes <clip>/person_boxes/NN.npy: (camera frames, 5) float32 x, y, w, h (camera pixels), score; NaN where no person
above --score. Resumable (existing files are skipped unless --redo)."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np


def load_detector(kind, dev):
    import torchvision
    if kind == "ssdlite":
        from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights
        m = ssdlite320_mobilenet_v3_large(weights=SSDLite320_MobileNet_V3_Large_Weights.DEFAULT)
    else:
        from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn, FasterRCNN_MobileNet_V3_Large_FPN_Weights
        m = fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT)
    return m.eval().to(dev)


def detect(model, frames, dev, score, batch):
    """frames (N, H, W, 3) uint8 -> (N, 5) best person box per frame (COCO label 1)"""
    import torch
    out = np.full((len(frames), 5), np.nan, np.float32)
    with torch.no_grad():
        for i in range(0, len(frames), batch):
            x = torch.from_numpy(np.ascontiguousarray(frames[i:i + batch])).to(dev).permute(0, 3, 1, 2).float() / 255.0
            for k, r in enumerate(model(list(x))):
                keep = (r["labels"] == 1) & (r["scores"] >= score)
                if keep.any():
                    j = int(torch.argmax(r["scores"] * keep)); x0, y0, x1, y1 = r["boxes"][j].tolist()
                    out[i + k] = [x0, y0, x1 - x0, y1 - y0, float(r["scores"][j])]
    return out


def iou(a, b):
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax1, bx1) - max(a[0], b[0])); ih = max(0.0, min(ay1, by1) - max(a[1], b[1])); inter = iw * ih
    return inter / max(a[2] * a[3] + b[2] * b[3] - inter, 1e-9)


def main(argv=None):
    import torch
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--model", choices=["frcnn", "ssdlite"], default="frcnn")
    ap.add_argument("--score", type=float, default=0.5); ap.add_argument("--batch", type=int, default=32); ap.add_argument("--redo", action="store_true")
    a = ap.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); model = load_detector(a.model, dev)
    clips = sorted(p for p in a.data.rglob("camera/*.npy"))
    print(f"{len(clips)} clips with camera frames under {a.data}; detector {a.model} on {dev}, score >= {a.score}", flush=True)
    ious, hits, n_gt, t0 = [], 0, 0, time.time()
    for i, cam in enumerate(clips):
        d, st = cam.parent.parent, cam.stem; out = d / "person_boxes" / f"{st}.npy"
        if out.exists() and not a.redo: boxes = np.load(out)
        else:
            boxes = detect(model, np.load(cam, mmap_mode="r"), dev, a.score, a.batch)
            out.parent.mkdir(exist_ok=True); np.save(out, boxes)
        lab = d / "labels" / f"{st}.json"
        if lab.exists():                                                  # simulated: compare with the ground truth
            gt = [f.get("bbox_xywh") for f in json.loads(lab.read_text())["frames"]]
            for g, b in zip(gt, boxes):
                if g is None or not np.all(np.isfinite(g)) or g[2] * g[3] < 25: continue
                n_gt += 1
                if np.all(np.isfinite(b[:4])):
                    v = iou(g, b[:4]); ious.append(v); hits += v >= 0.5
        if (i + 1) % 50 == 0 or i + 1 == len(clips):
            msg = f"{i + 1}/{len(clips)} clips ({(time.time() - t0) / (i + 1):.1f} s each)"
            if n_gt: msg += f"; vs ground truth: recall@0.5 {hits / n_gt:.3f}, mean IoU {np.mean(ious) if ious else 0:.3f} ({n_gt} frames)"
            print(msg, flush=True)
    print("done")


if __name__ == "__main__":
    main()
