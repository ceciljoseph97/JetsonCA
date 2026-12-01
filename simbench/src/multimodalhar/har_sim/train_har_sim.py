"""Train the multimodal cross-attention HAR model on DiscoSim's simulated HAR set (discosim/tools/har_clips.py):
2 x radar (rd32) + RGB + depth + thermal, no audio. Person-disjoint splits by character (male / female balanced), sync and
async clocks, modality-dropout evaluation.

    python train_har_sim.py --data <har_sim> [--train-clocks sync] [--test-clocks sync,async] [--streams radar1,radar2,rgb,depth,thermal]
        [--seq-len 30] [--image-size 112] [--epochs 40] [--out artifacts/har_sim]
    python train_har_sim.py --data <har_sim> --smoke          # 1 epoch on a few clips: checks the data path end to end
    python train_har_sim.py --data <har_sim> --train-scenes raum241 --test-scenes lab_room   # unseen room
    python train_har_sim.py --data <har_sim> ... --real-data <Crossattention/data> --real-map walking=walk_slow,waving=wave --real-ft-n 4
        # then test on REAL recordings (collect_multimodal.py layout <label>/<session>/...; sensors they lack, e.g. depth /
        # thermal, are marked absent), zero-shot and after fine-tuning on --real-ft-n clips per class
    python train_har_sim.py --init artifacts/x/best_har_sim.pt --epochs 0 --data <har_sim> --real-data ...   # reuse a model

Data: <data>/<clock>/<activity>/<character>[@<scene>]/{radar1,radar2,camera,depth,thermal,meta}/NN.npy|json. Every stream is
aligned to radar1's host time stamps (the latest frame that had arrived = what a live reader holds; sync: same instants).
Window: seq_len radar1 frames (random start in training, centred for evaluation). Inputs: rd32 as recorded (min-max 0-1),
RGB -> [-1, 1], depth m / 6 -> [0, 1], thermal (deg C - 15) / 25 -> [0, 1], optical resized to image_size.
Report: macro-F1 per test clock and scene, per class, with each stream removed and with only one sensor type left (models
must survive a missing sensor; modality dropout 0.5 by default so every stream is learned, not only the strongest)."""
from __future__ import annotations
import argparse, json, math, random, time
from pathlib import Path
import numpy as np


def discover(root, clocks):
    items = []
    for ck in clocks:
        for m in sorted((Path(root) / ck).glob("*/*/meta/*.json")):
            d = m.parent.parent; ch, _, sc = d.name.partition("@")
            items.append({"dir": str(d), "stem": m.stem, "activity": d.parent.name, "character": ch, "scene": sc or "default", "clock": ck})
    return items


def discover_real(root, mapping):
    """real recordings (collect_multimodal.py): <root>/<label>/<session>/meta/NN.json; label -> simulated activity via mapping"""
    items = []
    for m in sorted(Path(root).glob("*/*/meta/*.json")):
        d = m.parent.parent; lab = d.parent.name
        if lab in mapping: items.append({"dir": str(d), "stem": m.stem, "activity": mapping[lab], "character": f"real:{d.name}", "scene": "real",
                                         "clock": "real", "real_label": lab})
    return items


def gender(name):
    n = name.lower(); return "female" if ("female" in n or "woman" in n or "women" in n) else "male"


def split_characters(chars, val_frac=0.15, test_frac=0.2, seed=0):
    """person-disjoint, male / female balanced: -> {character: train | val | test}"""
    rng = random.Random(seed); out = {}
    for g in ("female", "male"):
        cs = sorted(c for c in chars if gender(c) == g); rng.shuffle(cs)
        nt = max(1, round(len(cs) * test_frac)) if len(cs) >= 3 else 0; nv = max(1, round(len(cs) * val_frac)) if len(cs) >= 3 else 0
        for i, c in enumerate(cs): out[c] = "test" if i < nt else "val" if i < nt + nv else "train"
    return out


CAM_HFOV = {"rgb": 64.0, "depth": 64.0, "thermal": 57.0}          # registry: rgb_webcam_224, depth_rgbd_224, thermal_lwir_160 (same pose)


def fill_boxes(b):
    """(N, >=4) boxes with NaN rows -> forward / backward filled; None if no box at all"""
    b = np.asarray(b, np.float32)[:, :4].copy(); ok = np.all(np.isfinite(b), 1) & (b[:, 2] > 2) & (b[:, 3] > 2)
    if not ok.any(): return None
    idx = np.where(ok, np.arange(len(b)), -1); idx = np.maximum.accumulate(idx)
    first = int(np.argmax(ok)); idx[idx < 0] = first
    return b[idx]


def crop_box(box, kind, shape, cam_size=(224, 224), margin=1.25):
    """camera-pixel box (x, y, w, h) -> square crop (r0, r1, c0, c1) in the `kind` image (thermal: other FOV / size)"""
    H, W = shape[:2]; cw, ch = cam_size
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2; side = max(box[2], box[3]) * margin
    if kind == "thermal":                                                # pinhole re-projection, same optical centre
        f_c = (cw / 2) / np.tan(np.radians(CAM_HFOV["rgb"] / 2)); f_t = (W / 2) / np.tan(np.radians(CAM_HFOV["thermal"] / 2))
        cx = W / 2 + (cx - cw / 2) * f_t / f_c; cy = H / 2 + (cy - ch / 2) * f_t / f_c; side = side * f_t / f_c
    side = int(np.clip(side, 16, min(H, W))); c0 = int(np.clip(cx - side / 2, 0, W - side)); r0 = int(np.clip(cy - side / 2, 0, H - side))
    return r0, r0 + side, c0, c0 + side


class SimHarDataset:
    def __init__(self, items, classes, streams, seq_len=30, image_size=112, train=False, seed=0, crop="none", margin=1.25, rgb_mode="color"):
        self.items, self.classes, self.streams, self.T, self.S, self.train = items, classes, streams, seq_len, image_size, train
        self.rng = np.random.default_rng(seed); self.crop, self.margin, self.rgb_mode = crop, margin, rgb_mode

    def _boxes(self, d, st):
        """person box per camera frame: simulator ground truth (labels) or the cached detector (person_boxes)"""
        if self.crop == "gt":
            f = d / "labels" / f"{st}.json"
            if not f.exists(): return None
            fr = json.loads(f.read_text())["frames"]
            return fill_boxes([x.get("bbox_xywh") or [np.nan] * 4 for x in fr])
        f = d / "person_boxes" / f"{st}.npy"
        if not f.exists(): raise FileNotFoundError(f"{f}: run person_boxes.py --data <data> first (or --crop gt)")
        return fill_boxes(np.load(f))

    def __len__(self): return len(self.items)

    @staticmethod
    def _align(t_src, t_ref):
        idx = np.searchsorted(np.asarray(t_src, float), np.asarray(t_ref, float), side="right") - 1
        return np.clip(idx, 0, max(0, len(t_src) - 1))

    def _img(self, a, kind, boxes=None):
        import torch, torch.nn.functional as F
        if boxes is not None:                                            # person-centred: crop each frame, then resize
            crops = []
            for fr, b in zip(a, boxes):
                r0, r1, c0, c1 = crop_box(b, kind, np.shape(fr), margin=self.margin); crops.append(np.asarray(fr)[r0:r1, c0:c1])
            a = crops                                                    # square crops; sizes differ per frame until resized
            if kind == "rgb": a = np.stack([np.asarray(F.interpolate(torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].float(),
                                                                       size=(self.S, self.S), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)) for x in a])
            else: a = np.stack([np.asarray(F.interpolate(torch.from_numpy(np.ascontiguousarray(x, np.float32))[None, None], size=(self.S, self.S),
                                                         mode="bilinear", align_corners=False)[0, 0]) for x in a])
        x = torch.from_numpy(np.ascontiguousarray(a)).float()
        if kind == "rgb" and self.rgb_mode == "gray":                      # luminance only (colour / texture of renders is room-specific)
            x = (x[..., :1] * 0.299 + x[..., 1:2] * 0.587 + x[..., 2:3] * 0.114).expand(*x.shape[:-1], 3)
        if kind == "rgb": x = x.permute(0, 3, 1, 2) / 127.5 - 1.0
        elif kind == "depth": x = (x / 1000.0 / 6.0).clamp(0, 1)[:, None]
        else: x = ((x - 15.0) / 25.0).clamp(0, 1)[:, None]
        return F.interpolate(x, size=(self.S, self.S), mode="bilinear", align_corners=False)

    def __getitem__(self, i):
        import torch
        it = self.items[i]; d = Path(it["dir"]); st = it["stem"]; meta = json.loads((d / "meta" / f"{st}.json").read_text())
        ts = meta.get("radar_timestamps_s")
        if ts is None:                                                    # real recordings (collect_multimodal.py): frame grid
            rate = float(meta.get("radar_frame_rate_hz", 3.0)); n1 = int((meta.get("radar1_shape") or meta.get("radar_shape"))[0])
            n2 = int((meta.get("radar2_shape") or [n1])[0]); ts = {"radar1": list(np.arange(n1) / rate), "radar2": list(np.arange(n2) / rate)}
        t1 = np.asarray(ts["radar1"], float); n = len(t1)
        s0 = int(self.rng.integers(0, max(1, n - self.T + 1))) if self.train else max(0, (n - self.T) // 2)
        k = np.arange(s0, s0 + self.T); k = np.minimum(k, n - 1); tref = t1[k]
        x = {}; cam_box = self._boxes(d, st) if self.crop != "none" and any(not s.startswith("radar") for s in self.streams) else None
        cam_t = np.asarray(meta.get("camera_timestamps_s") or [], float)
        for s in self.streams:
            sub_ = s if s.startswith("radar") else {"rgb": "camera", "depth": "depth", "thermal": "thermal"}[s]
            copy2 = s == "radar2" and bool(meta.get("radar2_mirrored"))       # real rig with one radar: radar2 is a copy of radar1
            if copy2 or not (d / sub_ / f"{st}.npy").exists():           # sensor not recorded (real: no depth / thermal)
                x[s] = torch.zeros(self.T, 3, 32, 32) if s.startswith("radar") else torch.zeros(self.T, 3 if s == "rgb" else 1, self.S, self.S)
                x[f"age_{s}"] = torch.zeros(self.T); x[f"has_{s}"] = torch.tensor(False); continue
            x[f"has_{s}"] = torch.tensor(True)
            if s.startswith("radar"):
                a = np.load(d / s / f"{st}.npy", mmap_mode="r"); j = k if s == "radar1" else self._align(ts[s], tref)
                x[s] = torch.from_numpy(np.ascontiguousarray(a[j], np.float32))
                x[f"age_{s}"] = torch.from_numpy((tref - np.asarray(ts[s], float)[j]).astype(np.float32)) if s != "radar1" else torch.zeros(self.T)
            else:
                sub = {"rgb": "camera", "depth": "depth", "thermal": "thermal"}[s]
                a = np.load(d / sub / f"{st}.npy", mmap_mode="r")
                tt = meta.get(f"{s}_timestamps_s") or meta.get("camera_timestamps_s")
                j = self._align(tt, tref); bx = None
                if cam_box is not None and len(cam_t):                   # the camera frame closest in time to each frame used
                    ci = np.clip(np.searchsorted(cam_t, np.asarray(tt, float)[j]), 0, len(cam_box) - 1); bx = cam_box[ci]
                x[s] = self._img(a[j], s, bx)
                x[f"age_{s}"] = torch.from_numpy((tref - np.asarray(tt, float)[j]).astype(np.float32))
        if self.train and self.rng.random() < 0.3:                          # sensor noise augmentation
            for s in self.streams:
                if bool(x[f"has_{s}"]): x[s] = x[s] + 0.02 * torch.randn_like(x[s])
        return x, self.classes.index(it["activity"])


def collate(batch):
    import torch
    xs, ys = zip(*batch)
    return {s: torch.stack([x[s] for x in xs]) for s in xs[0]}, torch.tensor(ys)


def macro_f1(y, p, n):
    f = []
    for c in range(n):
        tp = int(((y == c) & (p == c)).sum()); fp = int(((y != c) & (p == c)).sum()); fn = int(((y == c) & (p != c)).sum())
        if tp + fp + fn: f.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f)) if f else 0.0, f


def evaluate(model, dl, dev, streams, drop=()):
    import torch
    model.eval(); Y, P = [], []
    with torch.no_grad():
        for x, y in dl:
            x = {k: v.to(dev) for k, v in x.items()}; B = y.shape[0]
            pres = {s: torch.full((B,), s not in drop, dtype=torch.bool, device=dev) & x.get(f"has_{s}", torch.ones(B, dtype=torch.bool, device=dev)).bool()
                    for s in streams}
            P.append(model(x, pres)["logits"].argmax(-1).cpu().numpy()); Y.append(y.numpy())
    return np.concatenate(Y), np.concatenate(P)


def real_eval(a, model, classes, streams, mk, dev, opt_lr):
    """test on real recordings: zero-shot, then (with --real-ft-n) fine-tuned on a few real clips per class"""
    import copy, torch
    mapping = dict(kv.split("=") for kv in a.real_map.split(",") if "=" in kv)
    bad = [v for v in mapping.values() if v not in classes]
    if bad: raise SystemExit(f"--real-map targets not simulated classes: {bad}; have {classes}")
    items = discover_real(a.real_data, mapping)
    if not items: print(f"real: no clips for {sorted(mapping)} under {a.real_data}"); return {}
    rng = random.Random(a.seed); by = {}
    for it in items: by.setdefault(it["activity"], []).append(it)
    ft, te = [], []
    for c, its in by.items():
        its = sorted(its, key=lambda x: (x["dir"], x["stem"])); rng.shuffle(its); k = min(a.real_ft_n, max(0, len(its) - 1))
        ft += its[:k]; te += its[k:]
    labs = sorted(by); out = {"labels": {c: len(v) for c, v in by.items()}, "test_clips": len(te), "ft_clips": len(ft)}
    def score(m, tag, drop=(), quiet=False):
        y, p = evaluate(m, mk(te, False), dev, streams, drop); acc = float((y == p).mean())
        idx = [classes.index(c) for c in labs]; f1 = float(np.mean([macro_f1((y == i).astype(int), (p == i).astype(int), 2)[1][-1]
                                                                    if ((y == i) | (p == i)).any() else 0.0 for i in idx]))
        conf = {classes[i]: {classes[j]: int(((y == i) & (p == j)).sum()) for j in range(len(classes)) if ((y == i) & (p == j)).any()} for i in idx}
        r = {"acc": acc, "macro_f1_real_classes": f1, "confusion": conf}
        if not quiet: print(f"real {tag}: acc {acc:.3f}, macro-F1 over {labs} {f1:.3f} ({len(te)} clips)  predictions: {conf}", flush=True)
        return r
    def ablate(m, tag):                                                   # which sensor carries (or breaks) the real result
        opt_s = tuple(x for x in streams if not x.startswith("radar")); rad = tuple(x for x in streams if x.startswith("radar"))
        sets = {"radar only": opt_s, "radar1 only": tuple(x for x in streams if x != "radar1"), "radar2 only": tuple(x for x in streams if x != "radar2"),
                "rgb only": tuple(x for x in streams if x != "rgb")}
        res = {k: score(m, k, d, quiet=True) for k, d in sets.items() if len(d) < len(streams)}
        print(f"    {tag} by sensor: " + "; ".join(f"{k} acc {v['acc']:.2f} {v['confusion']}" for k, v in res.items()), flush=True)
        return res
    print(f"real recordings: {out['labels']} (mapped {mapping}); streams present in them are used, the others marked absent", flush=True)
    out["zero_shot"] = score(model, "zero-shot"); out["zero_shot_by_sensor"] = ablate(model, "zero-shot")
    if ft:
        m = copy.deepcopy(model); o = torch.optim.AdamW(m.parameters(), lr=opt_lr * a.real_ft_lr_scale, weight_decay=1e-4)
        dl = mk(ft * max(1, 64 // max(1, len(ft))), True)
        for ep in range(a.real_ft_epochs):
            m.train()
            for x, y in dl:
                x = {k: v.to(dev) for k, v in x.items()}; y = y.to(dev)
                ob = m(x, {s: x[f"has_{s}"].bool() for s in streams if f"has_{s}" in x})
                loss = torch.nn.functional.cross_entropy(ob["logits"], y, label_smoothing=0.05)
                o.zero_grad(set_to_none=True); loss.backward(); o.step()
        out["fine_tuned"] = score(m, f"fine-tuned on {len(ft)} real clips"); out["fine_tuned_by_sensor"] = ablate(m, "fine-tuned")
        torch.save({"state_dict": m.state_dict()}, a.out / "real_finetuned.pt")
    return out


def main(argv=None):
    import torch
    from torch.utils.data import DataLoader
    from har_sim_model import MultiSensorCrossAttentionNet
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--out", type=Path, default=Path("artifacts/har_sim"))
    ap.add_argument("--train-clocks", default="sync"); ap.add_argument("--test-clocks", default="sync,async")
    ap.add_argument("--streams", default="radar1,radar2,rgb,depth,thermal"); ap.add_argument("--seq-len", type=int, default=30)
    ap.add_argument("--image-size", type=int, default=112); ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=8); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--train-scenes", default="", help="scenes to train / validate on (default all)")
    ap.add_argument("--test-scenes", default="", help="scenes to test on (default all; e.g. a room left out of training)")
    ap.add_argument("--modality-dropout", type=float, default=0.5); ap.add_argument("--alignment-weight", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=8); ap.add_argument("--workers", type=int, default=2); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--gate", choices=["pre", "post"], default="pre", help="fusion weights before / after cross-attention")
    ap.add_argument("--pool", choices=["mean", "attn"], default="mean", help="temporal pooling per stream")
    ap.add_argument("--radar-dropout", choices=["group", "each"], default="group", help="drop both radars together or each alone")
    ap.add_argument("--age-embed", action="store_true", help="add each frame's age (time since capture) to its token")
    ap.add_argument("--gate-entropy", type=float, default=None, help="reward spread fusion weights (against one-stream collapse)")
    ap.add_argument("--warmup", type=int, default=None, help="epochs of linear learning-rate warm-up")
    ap.add_argument("--ema", type=float, default=None, help="exponential moving average of the weights (e.g. 0.99); validated / saved")
    ap.add_argument("--rgb-mode", choices=["color", "gray"], default="color", help="RGB stream as colour or luminance only")
    ap.add_argument("--init", type=Path, default=None, help="start from this checkpoint (best_har_sim.pt); --epochs 0 = evaluate only")
    ap.add_argument("--real-data", type=Path, default=None, help="real recordings (collect_multimodal.py layout) to test on after training")
    ap.add_argument("--real-map", default="walking=walk_slow,waving=wave", help="real label=simulated activity pairs")
    ap.add_argument("--real-ft-n", type=int, default=0, help="fine-tune on this many real clips per class (rest = test); 0 = zero-shot only")
    ap.add_argument("--real-ft-epochs", type=int, default=15); ap.add_argument("--real-ft-lr-scale", type=float, default=0.3)
    ap.add_argument("--crop", choices=["none", "gt", "detector"], default="none",
                    help="person-centred camera input: crop RGB / depth / thermal around the person (simulator boxes, or person_boxes.py)")
    ap.add_argument("--crop-margin", type=float, default=1.25, help="crop side = margin x the larger box side")
    ap.add_argument("--optical-encoder", choices=["conv", "mobilenet"], default="conv",
                    help="rgb / depth / thermal encoder: light conv net (from scratch) or ImageNet-pretrained MobileNetV3-small")
    ap.add_argument("--no-optical-pretrained", dest="optical_pretrained", action="store_false", help="mobilenet without ImageNet weights")
    ap.add_argument("--optical-lr-scale", type=float, default=0.1, help="learning-rate factor for the pretrained optical backbones")
    ap.add_argument("--improved", action="store_true", help="= --gate post --pool attn --radar-dropout each --age-embed "
                    "--gate-entropy 0.02 --warmup 3 --ema 0.99")
    a = ap.parse_args(argv)
    if a.improved:
        a.gate, a.pool, a.radar_dropout, a.age_embed = "post", "attn", "each", True
        a.gate_entropy = 0.02 if a.gate_entropy is None else a.gate_entropy             # an explicit 0 stays 0
        a.warmup = 3 if a.warmup is None else a.warmup; a.ema = 0.99 if a.ema is None else a.ema
    a.gate_entropy = a.gate_entropy or 0.0; a.warmup = a.warmup or 0; a.ema = a.ema or 0.0
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); streams = a.streams.split(",")
    tr_ck, te_ck = a.train_clocks.split(","), a.test_clocks.split(",")
    items = discover(a.data, sorted(set(tr_ck + te_ck)))
    if not items: raise SystemExit(f"no clips under {a.data}/<clock>/<activity>/<character>/meta/")
    classes = sorted({it["activity"] for it in items}); chars = sorted({it["character"] for it in items})
    sp = split_characters(chars, seed=a.seed)
    if a.smoke: a.epochs = 1; items = [it for k, it in enumerate(items) if k % max(1, len(items) // 40) == 0]
    scenes = sorted({it["scene"] for it in items})
    tr_sc = a.train_scenes.split(",") if a.train_scenes else scenes; te_sc = a.test_scenes.split(",") if a.test_scenes else scenes
    part = lambda s, cks, scs: [it for it in items if sp[it["character"]] == s and it["clock"] in cks and it["scene"] in scs]
    tr, va = part("train", tr_ck, tr_sc), part("val", tr_ck, tr_sc)
    if a.smoke and (not tr or not va): tr = va = items
    print(f"device {dev}; classes {classes}; characters {len(chars)} (train {sum(v == 'train' for v in sp.values())}, val "
          f"{sum(v == 'val' for v in sp.values())}, test {sum(v == 'test' for v in sp.values())}); scenes train {tr_sc} test {te_sc}; clips train {len(tr)} val {len(va)}; "
          f"streams {streams}; modality dropout {a.modality_dropout}", flush=True)
    mk = lambda its, train: DataLoader(SimHarDataset(its, classes, streams, a.seq_len, a.image_size, train, a.seed, a.crop, a.crop_margin, a.rgb_mode),
                                       batch_size=a.batch_size,
                                       shuffle=train, num_workers=a.workers, collate_fn=collate)
    model = MultiSensorCrossAttentionNet(len(classes), streams=streams, modality_dropout=a.modality_dropout, max_len=max(64, a.seq_len),
                                         enable_human_head=False, gate=a.gate, pool=a.pool, radar_dropout=a.radar_dropout,
                                         age_embed=a.age_embed, optical_encoder=a.optical_encoder,
                                         optical_pretrained=a.optical_pretrained).to(dev)
    import copy
    ema = copy.deepcopy(model).eval() if a.ema > 0 else None
    print(f"model: camera input {'person crop (' + a.crop + ')' if a.crop != 'none' else 'full frame'}, optical encoder {a.optical_encoder}{' (ImageNet)' if a.optical_encoder == 'mobilenet' and a.optical_pretrained else ''}, gate {a.gate}, pool {a.pool}, radar dropout {a.radar_dropout}, age embedding {a.age_embed}, gate entropy {a.gate_entropy}, "
          f"warm-up {a.warmup}, EMA {a.ema}; {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters", flush=True)
    bb = [p for n_, p in model.named_parameters() if ".features." in n_]          # pretrained optical backbones: smaller steps
    rest = [p for n_, p in model.named_parameters() if ".features." not in n_]
    groups = [{"params": rest, "scale": 1.0}] + ([{"params": bb, "scale": a.optical_lr_scale}] if bb else [])
    opt = torch.optim.AdamW([{"params": g["params"], "lr": a.lr * g["scale"], "scale": g["scale"]} for g in groups], lr=a.lr, weight_decay=1e-4); sched = None                     # cosine + warm-up set per epoch
    best, bad, state = -1.0, 0, None; dl_tr, dl_va = mk(tr, True), mk(va, False)
    if a.init is not None:
        ck = torch.load(a.init, map_location="cpu"); missing = model.load_state_dict(ck["state_dict"], strict=False)
        print(f"initialised from {a.init} (missing {len(missing.missing_keys)}, unexpected {len(missing.unexpected_keys)} keys)", flush=True)
        if ema is not None: ema.load_state_dict(model.state_dict())
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tl = n = 0
        f_lr = min(1.0, (ep + 1) / a.warmup) if a.warmup else 1.0
        for g in opt.param_groups: g["lr"] = a.lr * g.get("scale", 1.0) * f_lr * 0.5 * (1 + math.cos(math.pi * ep / max(1, a.epochs)))
        for x, y in dl_tr:
            x = {k: v.to(dev) for k, v in x.items()}; y = y.to(dev); o = model(x, {s: x[f"has_{s}"].bool() for s in streams if f"has_{s}" in x})
            loss = torch.nn.functional.cross_entropy(o["logits"], y, label_smoothing=0.05) + a.alignment_weight * o["alignment_loss"] \
                - a.gate_entropy * o["gate_entropy"]
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if ema is not None:
                with torch.no_grad():
                    for pe, pm in zip(ema.parameters(), model.parameters()): pe.mul_(a.ema).add_(pm.detach(), alpha=1 - a.ema)
                    for be, bm in zip(ema.buffers(), model.buffers()): be.copy_(bm)
            tl += float(loss.detach()) * len(y); n += len(y)
        judged = ema if ema is not None else model
        f1 = macro_f1(*evaluate(judged, dl_va, dev, streams), len(classes))[0]
        print(f"  ep {ep + 1:3d}  loss {tl / max(n, 1):.3f}  val macro-F1 {f1:.3f}  ({time.time() - t0:.0f} s)", flush=True)
        if f1 > best + 1e-4: best, bad, state = f1, 0, {k: v.detach().cpu().clone() for k, v in judged.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience: break
    if state is None: state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state); a.out.mkdir(parents=True, exist_ok=True)
    cfg = {"classes": classes, "streams": streams, "seq_len": a.seq_len, "image_size": a.image_size, "train_clocks": tr_ck, "split": sp,
           "train_scenes": tr_sc, "modality_dropout": a.modality_dropout,
           "rgb_mode": a.rgb_mode,
           "arch": {"gate": a.gate, "pool": a.pool, "radar_dropout": a.radar_dropout, "age_embed": a.age_embed,
                    "optical_encoder": a.optical_encoder, "optical_pretrained": a.optical_pretrained, "crop": a.crop, "crop_margin": a.crop_margin},
           "model": "har_sim_model.MultiSensorCrossAttentionNet", "normalisation": {"rgb": "x/127.5-1", "depth": "m/6", "thermal": "(C-15)/25"}}
    torch.save({"state_dict": state, "config": cfg}, a.out / "best_har_sim.pt")
    rep = {"val_f1": best, "test": {}}
    groups = {"radar only": tuple(x for x in streams if not x.startswith("radar")),
              **{f"{x} only": tuple(y for y in streams if y != x) for x in streams if not x.startswith("radar")}}
    for sc in te_sc + (["all scenes"] if len(te_sc) > 1 else []):
        for ck in te_ck:
            scs = te_sc if sc == "all scenes" else [sc]
            te = part("test", [ck], scs) if not a.smoke else [it for it in items if it["clock"] == ck]
            if not te: continue
            dl = mk(te, False); y, p = evaluate(model, dl, dev, streams); f, per = macro_f1(y, p, len(classes))
            r = {"macro_f1": f, "acc": float((y == p).mean()), "per_class_f1": dict(zip(classes, per)), "n": int(len(y)), "without": {}, "only": {}}
            for s_ in streams + (["radar1+radar2"] if "radar1" in streams and "radar2" in streams else []):
                r["without"][s_] = macro_f1(*evaluate(model, dl, dev, streams, tuple(s_.split("+"))), len(classes))[0]
            opt_s = [x for x in streams if not x.startswith("radar")]
            if opt_s: r["without"]["all optical"] = macro_f1(*evaluate(model, dl, dev, streams, tuple(opt_s)), len(classes))[0]
            for g, drop in groups.items():
                if len(drop) < len(streams): r["only"][g] = macro_f1(*evaluate(model, dl, dev, streams, drop), len(classes))[0]
            rep["test"][f"{sc}|{ck}"] = r
            print(f"test {sc} / {ck}: macro-F1 {f:.3f} (acc {r['acc']:.3f}, {r['n']} clips){' [room not trained on]' if sc not in tr_sc and sc != 'all scenes' else ''}\n"
                  f"    without: " + ", ".join(f"{k} {v:.3f}" for k, v in r["without"].items()) + "\n"
                  f"    only:    " + ", ".join(f"{k} {v:.3f}" for k, v in r["only"].items()), flush=True)
    if a.real_data is not None: rep["real"] = real_eval(a, model, classes, streams, mk, dev, opt_lr=a.lr)
    (a.out / "report.json").write_text(json.dumps(rep, indent=1)); print(f"saved {a.out / 'best_har_sim.pt'} and report.json")


if __name__ == "__main__":
    main()
