"""Simulated-HAR model benchmark (har_sim_v3_Cdet_s2: 2 x BGT60 radar + RGB + depth + thermal, 7 activities): the whole
pipeline on fresh DiscoSim data, every stage profiled.

  1. simulate  DiscoSim har_clips: the model's held-out people (never trained on) in lab_room (a room it never trained
               in), each activity once, chosen clocks; all sensors (radar rd32, RGB, depth, thermal) + ground truth
  2. detect    pretrained person detector (torchvision Faster R-CNN MobileNetV3, as in training) -> person boxes for the
               camera crop; recall / IoU against the simulator's boxes
  3. model     har_sim_model on the person-centred clips: macro-F1, accuracy, per class, confusion, every stream removed,
               one sensor type only, difference to the model card's reference; latency per clip (batch 1, forward only)
  Profile per stage: wall time, per item, CPU %, peak RSS, GPU memory, cProfile by package; resources over time.
  Report: <out>/har_sim/<run>/index.html (+ report.json / report.md / sheet.png / resources.png), also <out>/har_sim/latest/.

    python ci/sim_bench/sim_bench.py --bench har_sim                       # 2 people x 7 activities, sync clock
    python ci/sim_bench/sim_bench.py --bench har_sim --people 8 --clocks sync,async   # the full reference cell (112 takes)
    python ci/sim_bench/sim_bench.py --bench har_sim --data <existing set>             # skip the simulation, reuse clips
"""
from __future__ import annotations

import argparse
import cProfile
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
FROZEN = getattr(sys, "frozen", False)
CKPT = "artifacts/har_sim_v3_Cdet_s2/best_har_sim.pt"


def _bucket(prof):
    st = __import__("pstats").Stats(prof).stats; out = Counter()
    for (fn, _l, _n), (_c, _nc, tt, _ct, _cl) in st.items():
        f = fn.replace("\\", "/")
        k = ("discosim" if "/discosim/" in f else "torchvision" if "/torchvision/" in f else "torch" if "/torch/" in f else
             "pyvista/vtk" if "/pyvista/" in f or "/vtkmodules/" in f else "numpy/scipy" if "/numpy/" in f or "/scipy/" in f else
             "har_sim" if "har_sim" in f or "train_har_sim" in f or "person_boxes" in f else
             "builtin" if fn.startswith("~") or fn.startswith("<") else "other")
        out[k] += tt
    tot = sum(out.values()) or 1.0
    return {k: {"s": round(v, 2), "pct": round(100 * v / tot, 1)} for k, v in out.most_common()}


class Stage:
    """wall / CPU time, peak RSS and GPU memory of one stage (+ cProfile unless off)"""
    def __init__(self, name, sampler, profile=True):
        self.name, self.sampler, self.profile = name, sampler, profile; self.res = {"name": name}

    def __enter__(self):
        self.t0, self.c0 = time.perf_counter(), time.process_time(); self.i0 = len(self.sampler.rows)
        try:
            import torch
            if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        self.prof = cProfile.Profile() if self.profile else None
        if self.prof: self.prof.enable()
        return self

    def __exit__(self, *exc):
        if self.prof: self.prof.disable()
        wall = time.perf_counter() - self.t0; cpu = time.process_time() - self.c0
        self.sampler.sample(); rows = self.sampler.rows[self.i0:]
        rss = [r["rss_mb"] for r in rows if r.get("rss_mb") is not None]
        self.res.update(wall_s=round(wall, 2), cpu_s=round(cpu, 2), cpu_pct_of_one_core=round(100 * cpu / max(wall, 1e-9), 0),
                        rss_peak_mb=max(rss) if rss else None, t_start_s=rows[0]["t_s"] if rows else None, t_end_s=rows[-1]["t_s"] if rows else None)
        try:
            import torch
            if torch.cuda.is_available(): self.res["gpu_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
        except Exception:
            pass
        if self.prof:
            self.res["by_package"] = _bucket(self.prof); self.pstats = self.prof
        return False


def pick_people(card, n):
    """held-out people of the model, alternating female / male"""
    held = card.get("trained_on", {}).get("held_out_people") or card.get("eval_set", {}).get("people") or []
    f = [p for p in held if "female" in p]; m = [p for p in held if "female" not in p]; out = []
    while (f or m) and len(out) < n:
        if f: out.append(f.pop(0))
        if (m) and len(out) < n: out.append(m.pop(0))
    return out


def gpu_sync():
    try:
        import torch
        if torch.cuda.is_available(): torch.cuda.synchronize()
    except Exception:
        pass


def simulate(a, data, people, say):
    from discosim.tools import har_clips
    argv = ["--out", str(data), "--characters", "all", "--only-characters", ",".join(people), "--only-scenes", a.scene,
            "--clocks", a.clocks, "--reps", "2", "--no-bundle", "--activities", a.activities]
    say("har_clips " + " ".join(argv))
    har_clips.main(argv)
    return sorted(Path(data).glob("*/*/*/meta/*.json"))


def detect(a, data, dev, say):
    import person_boxes as PB
    model = PB.load_detector("frcnn", dev)
    clips = sorted(Path(data).rglob("camera/*.npy")); frames = 0; ious = []; hits = n_gt = 0; t_det = 0.0; per_frame = []
    for cam in clips:
        d, st = cam.parent.parent, cam.stem; out = d / "person_boxes" / f"{st}.npy"
        imgs = np.load(cam, mmap_mode="r"); gpu_sync(); t0 = time.perf_counter()
        boxes = PB.detect(model, imgs, dev, 0.5, a.det_batch); gpu_sync(); dt = time.perf_counter() - t0
        t_det += dt; frames += len(imgs); out.parent.mkdir(exist_ok=True); np.save(out, boxes)
        lab = d / "labels" / f"{st}.json"
        if lab.exists():
            gt = [f.get("bbox_xywh") for f in json.loads(lab.read_text())["frames"]]
            for g, b in zip(gt, boxes):
                if g is None or not np.all(np.isfinite(g)) or g[2] * g[3] < 25: continue
                n_gt += 1
                if np.all(np.isfinite(b[:4])):
                    v = PB.iou(g, b[:4]); ious.append(v); hits += v >= 0.5
    # isolated latency, one frame at a time (what a live pipeline pays per camera frame)
    if clips:
        imgs = np.load(clips[0], mmap_mode="r")
        for i in range(min(len(imgs), a.micro_iters + 3)):
            gpu_sync(); t0 = time.perf_counter(); PB.detect(model, imgs[i:i + 1], dev, 0.5, 1); gpu_sync()
            if i >= 3: per_frame.append((time.perf_counter() - t0) * 1e3)
    comp = None
    if clips:                                           # MACs of one camera frame through the detector
        import torch, sim_bench as SB
        x1 = torch.from_numpy(np.ascontiguousarray(np.load(clips[0], mmap_mode="r")[0])).to(dev).permute(2, 0, 1).float() / 255.0
        comp = SB.compute_profile(model, lambda: model([x1]), _stats(per_frame).get("p50"))
    r = {"compute": comp, "clips": len(clips), "frames": frames, "batched_ms_per_frame": round(1e3 * t_det / max(frames, 1), 2),
         "single_frame_ms": _stats(per_frame), "recall_at_iou_0_5": round(hits / n_gt, 3) if n_gt else None,
         "mean_iou": round(float(np.mean(ious)), 3) if ious else None, "gt_frames": n_gt}
    say(f"detector: {frames} frames, {r['batched_ms_per_frame']} ms/frame batched, single frame p50 {r['single_frame_ms'].get('p50')} ms; "
        f"recall@0.5 {r['recall_at_iou_0_5']}, mean IoU {r['mean_iou']}")
    del model                                           # free the detector before the model stage (8 GB shared memory on a Jetson)
    try:
        import torch
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    except Exception:
        pass
    return r


def _stats(x):
    x = np.asarray(x, float)
    if not len(x): return {"n": 0}
    return {"n": int(len(x)), "mean": round(float(x.mean()), 2), "p50": round(float(np.percentile(x, 50)), 2),
            "p95": round(float(np.percentile(x, 95)), 2), "max": round(float(x.max()), 2)}


def model_stage(a, data, dev, ckpt, say):
    import torch
    from torch.utils.data import DataLoader
    import eval_har_sim as E
    import train_har_sim as T
    model, cfg = E.load_model(ckpt, device=dev); card, _ = E.card_for(ckpt)
    params = sum(p.numel() for p in model.parameters())
    ns = SimpleNamespace(data=Path(data), clocks=a.clocks, all_people=False, crop=None, batch_size=8, workers=0, device=dev)
    rep = E.sim_eval(ns, model, cfg, card, None) or {}
    # per clip: prediction + forward-only latency at batch 1
    items = [it for it in T.discover(data, a.clocks.split(",")) if it["character"] in {c for c, v in cfg.get("split", {}).items() if v == "test"}]
    arch = cfg.get("arch", {}); streams = cfg["streams"]; classes = cfg["classes"]
    ds = T.SimHarDataset(items, classes, streams, cfg["seq_len"], cfg["image_size"], False, 0, arch.get("crop", "none"),
                         arch.get("crop_margin", 1.25), cfg.get("rgb_mode", "color"))
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=T.collate)
    lat, load, preds = [], [], []; t_load = time.perf_counter()
    with torch.no_grad():
        for i, (x, y) in enumerate(dl):
            load.append((time.perf_counter() - t_load) * 1e3)
            x = {k: v.to(dev) for k, v in x.items()}
            pres = {s: x.get(f"has_{s}", torch.ones(1, dtype=torch.bool, device=dev)).bool() for s in streams}
            gpu_sync(); t0 = time.perf_counter(); out = model(x, pres); gpu_sync(); dt = (time.perf_counter() - t0) * 1e3
            if i >= 2: lat.append(dt)
            p = int(out["logits"].argmax(-1)); preds.append({**items[i], "true": classes[int(y)], "pred": classes[p],
                                                             "conf": round(float(torch.softmax(out["logits"], -1).max()), 3)})
            t_load = time.perf_counter()
    tprof = None
    if a.torch_profile and len(ds):
        try:
            from torch.profiler import profile, ProfilerActivity
            acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
            x, _ = T.collate([ds[0]]); x = {k: v.to(dev) for k, v in x.items()}
            pres = {s: x.get(f"has_{s}", torch.ones(1, dtype=torch.bool, device=dev)).bool() for s in streams}
            with torch.no_grad(), profile(activities=acts, record_shapes=False) as pr:
                for _ in range(5): model(x, pres)
            tprof = pr.key_averages().table(sort_by="self_cuda_time_total" if torch.cuda.is_available() else "self_cpu_time_total", row_limit=25)
        except Exception as ex:
            tprof = f"torch profiler failed: {ex}"
    r = {"checkpoint": ckpt, "params": params, "device": str(dev), "streams": streams, "classes": classes, "crop": arch.get("crop", "none"),
         "seq_len": cfg["seq_len"], "image_size": cfg["image_size"], "eval": rep, "forward_ms_batch1": _stats(lat),
         "data_prep_ms_per_clip": _stats(load[1:]), "reference": card.get("reference", {}).get("sim", {}), "predictions": preds}
    if len(ds):                                         # MACs of one 30-step window through the model
        import sim_bench as SB
        x, _ = T.collate([ds[0]]); x = {k: v.to(dev) for k, v in x.items()}
        pres = {s_: x.get(f"has_{s_}", torch.ones(1, dtype=torch.bool, device=dev)).bool() for s_ in streams}
        r["compute"] = SB.compute_profile(model, lambda: model(x, pres), r["forward_ms_batch1"].get("p50"))
    say(f"model: {params / 1e6:.2f} M params on {dev}; forward p50 {r['forward_ms_batch1'].get('p50')} ms / clip (batch 1), "
        f"data prep p50 {r['data_prep_ms_per_clip'].get('p50')} ms")
    return r, tprof


def sheet(od, preds, max_rows=7):
    """one clip per activity: middle RGB / depth / thermal frame, detector box, true -> predicted"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seen, rows = set(), []
    for p in preds:
        if p["true"] not in seen:
            seen.add(p["true"]); rows.append(p)
        if len(rows) >= max_rows: break
    if not rows: return None
    fig, ax = plt.subplots(len(rows), 3, figsize=(9, 2.6 * len(rows)), squeeze=False)
    for i, p in enumerate(rows):
        d, st = Path(p["dir"]), p["stem"]
        for j, (sub, cmap) in enumerate((("camera", None), ("depth", "viridis"), ("thermal", "inferno"))):
            a_ = ax[i, j]; a_.axis("off"); f = d / sub / f"{st}.npy"
            if not f.exists(): continue
            arr = np.load(f, mmap_mode="r"); fr = np.asarray(arr[len(arr) // 2])
            a_.imshow(fr if sub == "camera" else fr.squeeze(), cmap=cmap)
            if sub == "camera" and (d / "person_boxes" / f"{st}.npy").exists():
                b = np.load(d / "person_boxes" / f"{st}.npy")[len(arr) // 2]
                if np.all(np.isfinite(b[:4])):
                    a_.add_patch(plt.Rectangle((b[0], b[1]), b[2], b[3], fill=False, ec="lime", lw=1.5))
            if j == 0:
                ok = p["true"] == p["pred"]
                a_.set_title(f"{p['true']} -> {p['pred']} ({p['conf']:.2f})", fontsize=9, color="green" if ok else "red")
            elif i == 0:
                a_.set_title(sub, fontsize=9)
    fig.tight_layout(); fig.savefig(od / "sheet.png", dpi=80); plt.close(fig)
    return "sheet.png"


def resources_plot(od, rows, stages):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not rows: return None
    t = [r["t_s"] for r in rows]
    fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    ax[0].plot(t, [r.get("rss_mb") for r in rows]); ax[0].set_ylabel("RSS MB")
    ax[1].plot(t, [r.get("cpu_proc_pct") for r in rows]); ax[1].set_ylabel("CPU % (process)"); ax[1].set_xlabel("s")
    for s in stages:
        if s.get("t_start_s") is not None:
            for a_ in ax: a_.axvspan(s["t_start_s"], s["t_end_s"], alpha=0.08)
            ax[0].text(s["t_start_s"], ax[0].get_ylim()[1], s["name"], fontsize=8, va="top")
    fig.tight_layout(); fig.savefig(od / "resources.png", dpi=80); plt.close(fig)
    return "resources.png"


def markdown(rep):
    L = [f"# Simulated-HAR model benchmark ({rep['status']})", "",
         f"model `{rep.get('model', {}).get('checkpoint')}` | {rep.get('model', {}).get('params', 0) / 1e6:.2f} M params | device {rep.get('device')} | "
         f"people {', '.join(rep.get('people', []))} | scene {rep.get('scene')} | clocks {rep.get('clocks')}", ""]
    ev = rep.get("model", {}).get("eval", {})
    if ev:
        L += ["## HAR result (people and room never trained on)", "", "| cell | macro-F1 | accuracy | clips | reference | ms / clip (batch 8) |", "|---|---|---|---|---|---|"]
        ref = rep["model"].get("reference", {})
        for k, r in ev.items():
            rf = ref.get(k, {}).get("macro_f1")
            rtxt = "" if rf is None else "%.3f (%+.3f)" % (rf, r["macro_f1"] - rf)
            L.append(f"| {k} | {r['macro_f1']:.3f} | {r['acc']:.3f} | {r['n']} | {rtxt} | {r['ms_per_clip']} |")
        for k, r in ev.items():
            L += ["", f"### {k}", "", "per class F1: " + ", ".join(f"{c} {v:.2f}" for c, v in r.get("per_class_f1", {}).items()),
                  "", "without one stream: " + ", ".join(f"{s} {v:.3f}" for s, v in r.get("without", {}).items()),
                  "", "one sensor type only: " + ", ".join(f"{s} {v:.3f}" for s, v in r.get("only", {}).items()),
                  "", "confusion (true: predicted counts): " + "; ".join(f"{t}: " + ", ".join(f"{p} {n}" for p, n in row.items()) for t, row in r.get("confusion", {}).items())]
    L += ["", "## Profile per stage", "", "| stage | wall s | per item | CPU (% of one core) | peak RSS MB | GPU peak MB | top packages (own time) |", "|---|---|---|---|---|---|---|"]
    for s in rep.get("stages", []):
        top = ", ".join(f"{k} {v['pct']}%" for k, v in list(s.get("by_package", {}).items())[:4])
        L.append(f"| {s['name']} | {s['wall_s']} | {s.get('per_item', '')} | {s['cpu_pct_of_one_core']} | {s.get('rss_peak_mb')} | {s.get('gpu_peak_mb', '')} | {top} |")
    m = rep.get("model", {}); d = rep.get("detector", {})
    L += ["", "## Latency", "",
          f"- simulation: {rep.get('sim', {}).get('s_per_take')} s per take ({rep.get('sim', {}).get('takes')} takes, all sensors, {rep.get('sim', {}).get('take_s')} s each)",
          f"- detector: {d.get('batched_ms_per_frame')} ms / frame batched; single frame {d.get('single_frame_ms')}; recall@IoU0.5 {d.get('recall_at_iou_0_5')}, mean IoU {d.get('mean_iou')}",
          f"- model forward (batch 1, one {m.get('seq_len')}-step window): {m.get('forward_ms_batch1')}",
          f"- model compute per window: {(m.get('compute') or {}).get('mmacs')} MMAC ({(m.get('compute') or {}).get('gflops')} GFLOP), achieved "
          f"{(m.get('compute') or {}).get('achieved_gflops_per_s')} GFLOP/s; by block (MMAC) {(m.get('compute') or {}).get('mmacs_by_block')}",
          f"- detector compute per frame: {(d.get('compute') or {}).get('mmacs')} MMAC, achieved {(d.get('compute') or {}).get('achieved_gflops_per_s')} GFLOP/s",
          f"- data preparation per clip (load + crop + resize): {m.get('data_prep_ms_per_clip')}"]
    if rep.get("error"):
        L += ["", f"**error at {rep['stage']}:** {rep['error']}"]
    return "\n".join(L) + "\n"


def index_html(od, rep, md):
    import html
    imgs = "".join(f'<h2>{t}</h2><img src="{f}" style="max-width:100%">' for t, f in (("Clips: true -> predicted", rep.get("sheet")), ("Resources", rep.get("resources_png"))) if f)
    (od / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>har_sim bench</title><style>body{font-family:sans-serif;max-width:1100px;margin:auto}"
        "pre{background:#f4f4f4;padding:8px;overflow:auto}</style>"
        f"<h1>Simulated-HAR model benchmark: {html.escape(rep['status'])}</h1><pre>{html.escape(md)}</pre>{imgs}"
        '<p>Files: <a href="report.json">report.json</a> <a href="report.md">report.md</a> <a href="profile_simulate.txt">profile_simulate.txt</a> '
        '<a href="profile_model.txt">profile_model.txt</a> <a href="bench.log">bench.log</a></p>', encoding="utf-8")


HAR_ONLY = {"--people": 1, "--clocks": 1, "--scene": 1, "--activities": 1, "--data": 1, "--keep-data": 0, "--har-checkpoint": 1, "--det-batch": 1}
SHARED = {"--device": 1, "--torch-profile": 0, "--no-cprofile": 0, "--micro-iters": 1, "--out": 1}


def split_args(argv):
    """sim_bench --bench all: har_sim options go here only, shared ones to both, the rest to the Crossattention bench"""
    own, har, i = [], [], 0
    while i < len(argv):
        k = argv[i].split("=")[0]; n = 0 if "=" in argv[i] else HAR_ONLY.get(k, SHARED.get(k, 0))
        chunk = argv[i:i + 1 + n]; i += 1 + n
        if k in HAR_ONLY: har += [c.replace("--har-checkpoint", "--checkpoint") for c in chunk]
        elif k in SHARED: own += chunk; har += chunk
        else: own += chunk
    return own, har


def main(argv=None, repo_root=None, ds_root=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=CKPT); ap.add_argument("--device", default="auto")
    ap.add_argument("--people", type=int, default=2, help="held-out people (alternating female / male; 8 = the whole reference cell)")
    ap.add_argument("--clocks", default="sync", help="sync and/or async"); ap.add_argument("--scene", default="lab_room")
    ap.add_argument("--activities", default="walk_slow,walk_fast,sit_floor,stand_up,wave,exercise,stand_idle")
    ap.add_argument("--data", default=None, help="reuse an existing clip set (skip the simulation)")
    ap.add_argument("--keep-data", action="store_true", help="keep the generated clips (default: deleted after the run)")
    ap.add_argument("--det-batch", type=int, default=int(os.environ.get("HAR_SIM_DET_BATCH", 16)),
                    help="person-detector batch (frames per forward); lower it on small GPUs, e.g. 4 on a Jetson Orin")
    ap.add_argument("--micro-iters", type=int, default=20); ap.add_argument("--torch-profile", action="store_true")
    ap.add_argument("--no-cprofile", action="store_true")
    ap.add_argument("--out", default=os.environ.get("SIM_BENCH_OUT", str(Path(sys.executable).parent / "sim_bench_out") if FROZEN else "sim_bench_out"))
    a, _unknown = ap.parse_known_args(argv)

    import sim_bench as SB                                     # shared helpers (resource sampler, roots)
    root = Path(repo_root) if repo_root else SB.find_repo_root(None)
    for p in (root, root / "har_sim"):
        if str(p) not in sys.path: sys.path.insert(0, str(p))
    ds = Path(ds_root) if ds_root else SB.find_ds_root(None, root)
    if str(ds) not in sys.path: sys.path.insert(0, str(ds))
    import torch
    hub = Path(sys._MEIPASS) / "torch_hub" if FROZEN else None
    if hub is not None and any((hub / "checkpoints").glob("*.pth")):
        torch.hub.set_dir(str(hub))                  # bundled detector weights: <hub>/checkpoints/*.pth, no download
    elif hub is not None:                            # not bundled: download once into the user's torch cache, not the bundle
        torch.hub.set_dir(str(Path.home() / ".cache" / "torch" / "hub"))

    run_id = time.strftime("har_sim_%Y%m%d_%H%M%S"); od = Path(a.out) / "har_sim" / run_id; od.mkdir(parents=True, exist_ok=True)
    log = open(od / "bench.log", "w", encoding="utf-8")
    def say(*x):
        s = " ".join(str(v) for v in x); print(s, flush=True); log.write(s + "\n"); log.flush()
    import torch
    dev = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) or a.device == "cuda" else "cpu")
    ckpt = a.checkpoint if Path(a.checkpoint).is_absolute() else str(root / a.checkpoint)
    import eval_har_sim as E
    card, _ = E.card_for(ckpt); people = pick_people(card, a.people)
    rep = {"status": "pass", "stage": "boot", "run_id": run_id, "device": str(dev), "people": people, "scene": a.scene, "clocks": a.clocks,
           "torch": torch.__version__, "cuda": torch.cuda.is_available(), "args": vars(a), "stages": [], "error": None}
    say(f"har_sim bench: {Path(ckpt).parent.name} on {dev}; people {people}; scene {a.scene}; clocks {a.clocks}; out {od}")
    sampler = SB.ResourceSampler(0.5); sampler.start()
    data = Path(a.data) if a.data else od / "clips"; S = {}
    try:
        if not a.data:
            rep["stage"] = "simulate"
            with Stage("simulate", sampler, not a.no_cprofile) as st:
                metas = simulate(a, data, people, say)
            n = len(metas); st.res["per_item"] = f"{st.res['wall_s'] / max(n, 1):.1f} s / take"
            rep["sim"] = {"takes": n, "s_per_take": round(st.res["wall_s"] / max(n, 1), 2), "take_s": 12.0}
            rep["stages"].append(st.res); S["simulate"] = getattr(st, "pstats", None)
            if not n: raise RuntimeError("the simulation produced no takes (people / scene not in this DiscoSim build?)")
        rep["stage"] = "detect"
        with Stage("detect", sampler, not a.no_cprofile) as st:
            rep["detector"] = detect(a, data, dev, say)
        st.res["per_item"] = f"{rep['detector']['batched_ms_per_frame']} ms / frame"; rep["stages"].append(st.res)
        rep["stage"] = "model"
        with Stage("model", sampler, not a.no_cprofile) as st:
            rep["model"], tprof = model_stage(a, data, dev, ckpt, say)
        st.res["per_item"] = f"{rep['model']['forward_ms_batch1'].get('p50')} ms / clip (forward)"; rep["stages"].append(st.res)
        S["model"] = getattr(st, "pstats", None)
        if tprof: (od / "torch_profile.txt").write_text(tprof)
        rep["stage"] = "done"
    except Exception as ex:
        import traceback
        rep.update(status="fail", error=f"{type(ex).__name__}: {ex}"); say(traceback.format_exc())
    sampler.stop()
    for k, p in S.items():
        if p is not None:
            import io, pstats
            s = io.StringIO(); pstats.Stats(p, stream=s).sort_stats("cumulative").print_stats(40); (od / f"profile_{k}.txt").write_text(s.getvalue())
    try:
        rep["sheet"] = sheet(od, rep.get("model", {}).get("predictions", []))
        rep["resources_png"] = resources_plot(od, sampler.rows, rep["stages"])
    except Exception as ex:
        rep.setdefault("notes", []).append(f"plots skipped: {ex}")
    rep["resources"] = sampler.summary()
    (od / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    md = markdown(rep); (od / "report.md").write_text(md, encoding="utf-8"); index_html(od, rep, md)
    if not a.keep_data and not a.data:
        shutil.rmtree(data, ignore_errors=True)
    latest = od.parent / "latest"; shutil.rmtree(latest, ignore_errors=True); shutil.copytree(od, latest)
    say(md); say(f"report: {latest / 'index.html'}")
    log.close()
    return 0 if rep["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
