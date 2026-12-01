"""Multimodal HAR x DiscoSim CI benchmark: run the multimodal HAR GUI inference path (gui_app.InferenceWorker, unchanged:
dual-radar + RGB cross-attention net, detect / human gate, motion gate, range gate, smoothing) on DiscoSim-simulated dual
BGT60 radar cubes and RGB frames for a few minutes - a person walking, standing still and an empty room - then report

  * HAR performance vs simulator ground truth: GUI output per frame (walking vs no activity), presence (detect head) for
    walking / still / empty, steady-state and all-frame accuracy, reaction time after each change, confusion matrix;
  * model performance + memory: inference latency in the GUI loop and isolated, CPU ms, params, RSS when loaded, GPU memory;
  * simulator performance + memory: body / radar synthesis per radar / camera render ms per frame, the GUI's radar DSP,
    real-time factor, RSS when built and working set, cProfile by package, CPU / RSS / GPU over time;
  * screenshots (scene, GUI camera + radar panels, probabilities), run.gif, index.html; gates + baseline regressions.

    python ci/sim_bench/sim_bench.py --minutes 3
    python ci/sim_bench/sim_bench.py --checkpoint artifacts/walking_bg_audio_v1_A/best_multimodal_crossattention.pt
    python ci/sim_bench/sim_bench.py --sim-only --minutes 1           # simulator only (no torch / model)

Benchmarks (--bench, default all): crossattention = the above (walking_bg_audio_v1, the JetsonCA model); har_sim = the
simulated-HAR model har_sim_v3_Cdet_s2 (2 radars + RGB + depth + thermal, 7 activities) on fresh DiscoSim takes of people
and a room it never trained on, detector crop, every stage profiled (ci/sim_bench/har_sim_bench.py: --people --clocks
--scene --data --keep-data --har-checkpoint); all = both, start page <out>/index.html.

Roots: --repo-root (folder with gui_app.py; default: found above this file), --discosim-root (env DISCOSIM_ROOT; default
../DiscoSim, ../../DiscoSim). Exit codes: 0 pass, 1 fail, 2 skip. Output: <out>/<run>/ and <out>/latest/ (open index.html).
"""
from __future__ import annotations

import argparse
import cProfile
import csv
import io
import json
import os
import platform
import pstats
import sys
import threading
import time
import traceback
import types
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sim_source import HarSimSource, SimCamera, SimDualRadarSession, SimMic  # noqa: E402
from snapshots import Snapshotter, write_index  # noqa: E402

DEFAULT_CKPT = "artifacts/walking_bg_audio_v1/best_multimodal_crossattention.pt"
FROZEN = Path(getattr(sys, "_MEIPASS", "")) if getattr(sys, "frozen", False) else None
EXPECT = {"walking": "walking", "still": "none", "empty": "none"}       # expected GUI output per ground-truth class


class Skip(Exception):
    """a required part is missing -> exit 2"""


def ensure_tk():
    """gui_app imports tkinter / PIL.ImageTk at module level; the InferenceWorker never touches Tk. Headless images
    without Tk get inert stand-ins so the import works (the GUI window itself is not part of the benchmark)."""
    try:
        import tkinter  # noqa: F401
        from tkinter import ttk  # noqa: F401
        from PIL import ImageTk  # noqa: F401
        return "tkinter"
    except Exception:
        pass

    class _Any:
        def __init__(self, *a, **k): pass
        def __call__(self, *a, **k): return _Any()
        def __getattr__(self, n): return _Any()

    def mod(name):
        m = types.ModuleType(name)
        m.__getattr__ = lambda n: type(n, (_Any,), {})
        return m
    tk = mod("tkinter"); ttk = mod("tkinter.ttk"); st = mod("tkinter.scrolledtext"); fd = mod("tkinter.filedialog"); mb = mod("tkinter.messagebox")
    tk.ttk, tk.scrolledtext, tk.filedialog, tk.messagebox = ttk, st, fd, mb
    sys.modules.update({"tkinter": tk, "tkinter.ttk": ttk, "tkinter.scrolledtext": st, "tkinter.filedialog": fd, "tkinter.messagebox": mb})
    try:
        from PIL import ImageTk  # noqa: F401
    except Exception:
        import PIL
        itk = mod("PIL.ImageTk"); sys.modules["PIL.ImageTk"] = itk; PIL.ImageTk = itk
    return "stub (no Tk in this environment)"


def norm(s):
    return str(s).strip().lower().replace("-", " ").replace("_", " ")


def pct(x, q):
    return round(float(np.percentile(x, q)), 3) if len(x) else None


def stats(x):
    x = np.asarray(x, float)
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "mean": round(float(x.mean()), 3), "p50": pct(x, 50), "p95": pct(x, 95), "max": round(float(x.max()), 3)}


def rss_mb():
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 2 ** 20, 1)
    except Exception:
        return None


class ResourceSampler(threading.Thread):
    def __init__(self, period=1.0):
        super().__init__(daemon=True, name="resources"); self.period = period; self.rows = []; self._stop = threading.Event()
        try:
            import psutil
            self.p = psutil.Process(); self.p.cpu_percent(None); psutil.cpu_percent(None); self.psutil = psutil
        except Exception:
            self.p = None
        self.t0 = time.perf_counter()

    def run(self):
        while not self._stop.wait(self.period):
            self.sample()

    def sample(self):
        r = {"t_s": round(time.perf_counter() - self.t0, 2)}
        if self.p is not None:
            r.update(rss_mb=round(self.p.memory_info().rss / 2 ** 20, 1), cpu_proc_pct=self.p.cpu_percent(None),
                     cpu_sys_pct=self.psutil.cpu_percent(None), threads=self.p.num_threads())
        try:
            import torch
            if torch.cuda.is_available():
                r.update(gpu_alloc_mb=round(torch.cuda.memory_allocated() / 2 ** 20, 1), gpu_peak_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1))
        except Exception:
            pass
        self.rows.append(r)

    def stop(self):
        self._stop.set(); self.sample()

    def summary(self):
        out = {}
        for k in ("rss_mb", "cpu_proc_pct", "cpu_sys_pct", "gpu_alloc_mb", "gpu_peak_mb"):
            v = [r[k] for r in self.rows if r.get(k) is not None]
            if v:
                out[k] = {"mean": round(float(np.mean(v)), 1), "max": round(float(np.max(v)), 1)}
        return out


def prof_text(prof, n=40):
    s = io.StringIO(); ps = pstats.Stats(prof, stream=s); ps.sort_stats("cumulative").print_stats(n)
    s.write("\n\n==== by own time ====\n"); ps.sort_stats("tottime").print_stats(n)
    return s.getvalue()


def prof_buckets(prof):
    """Own time grouped by package: where the wall time goes (discosim / gestureEdge / torch / numpy / cv2 / other)."""
    st = pstats.Stats(prof).stats; out = Counter()
    for (fn, _ln, _name), (_cc, _nc, tt, _ct, _callers) in st.items():
        f = fn.replace("\\", "/")
        key = ("discosim" if "/discosim/" in f else "gestureEdge" if "/gestureEdge/" in f else "torch" if "/torch/" in f else
               "numpy/scipy" if "/numpy/" in f or "/scipy/" in f else "radar_utils/cv2" if "radar_utils" in f or "cv2" in f else
               "builtin" if fn.startswith("~") or fn.startswith("<") else "other")
        out[key] += tt
    tot = sum(out.values()) or 1.0
    return {k: {"s": round(v, 2), "pct": round(100 * v / tot, 1)} for k, v in out.most_common()}


def dig(d, path):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def gate(rep, name, value, limit, op):
    if limit is None:
        return
    ok = value is not None and (value >= limit if op == ">=" else value <= limit)
    rep["gates"].append({"name": name, "value": value, "limit": limit, "op": op, "ok": bool(ok)})


def junit(rep):
    from xml.sax.saxutils import escape, quoteattr
    cases = [("run", rep["status"] == "fail" and rep["error"] is not None, (rep["error"] or {}).get("message", ""))]
    cases += [(f"gate: {x['name']}", not x["ok"], f"{x['value']} {x['op']} {x['limit']}") for x in rep["gates"]]
    cases += [(f"regression: {x['metric']}", True, f"{x['baseline']} -> {x['now']}") for x in rep["regressions"]]
    skipped = rep["status"] == "skip"
    out = [f'<?xml version="1.0" encoding="UTF-8"?>',
           f'<testsuite name="gestureedge-discosim-bench" tests="{len(cases)}" failures="{sum(c[1] for c in cases)}" skipped="{int(skipped)}" time="{rep.get("total_wall_s", 0)}">']
    for name, failed, msg in cases:
        out.append(f'  <testcase classname="sim_bench" name={quoteattr(name)}>')
        if skipped and name == "run":
            out.append(f'    <skipped message={quoteattr((rep["error"] or {}).get("message", ""))}/>')
        elif failed:
            out.append(f'    <failure message={quoteattr(msg[:500])}>{escape(msg)}</failure>')
        out.append("  </testcase>")
    out.append("</testsuite>")
    return "\n".join(out) + "\n"


def find_repo_root(arg):
    if FROZEN and not arg:
        return FROZEN
    if arg:
        return Path(arg).resolve()
    if os.environ.get("HAR_REPO_ROOT"):
        return Path(os.environ["HAR_REPO_ROOT"]).resolve()
    for p in [HERE, *HERE.parents]:
        if (p / "gui_app.py").is_file() and (p / "model.py").is_file():
            return p
    return Path.cwd()


def find_ds_root(arg, root):
    if FROZEN and not arg:
        return FROZEN
    for c in (arg, os.environ.get("DISCOSIM_ROOT"), root.parent / "DiscoSim", root.parent.parent / "DiscoSim", root / "DiscoSim"):
        if c and (Path(c) / "discosim" / "__init__.py").is_file():
            return Path(c).resolve()
    return Path(arg or os.environ.get("DISCOSIM_ROOT") or root.parent / "DiscoSim").resolve()


def prof_buckets_har(prof, repo_root):
    st = pstats.Stats(prof).stats; out = Counter(); rr = str(repo_root).replace("\\", "/")
    for (fn, _ln, _name), (_cc, _nc, tt, _ct, _callers) in st.items():
        f = fn.replace("\\", "/")
        key = ("discosim" if "/discosim/" in f else "torch" if "/torch/" in f else "vtk/pyvista" if "/vtkmodules/" in f or "/pyvista/" in f else
               "numpy/scipy" if "/numpy/" in f or "/scipy/" in f else "cv2" if "cv2" in f else
               "HAR GUI + model code" if f.startswith(rr) and "/ci/" not in f else "builtin" if fn.startswith("~") or fn.startswith("<") else "other")
        out[key] += tt
    tot = sum(out.values()) or 1.0
    return {k: {"s": round(v, 2), "pct": round(100 * v / tot, 1)} for k, v in out.most_common()}


# ----------------------------------------------------------------------------------------------- GUI worker + record
class Recorder:
    """One row per frame: the GUI worker's state after it processed the frame (what the GUI shows)."""

    def __init__(self, src, worker, sess):
        self.src, self.worker, self.sess = src, worker, sess; self.rows = []; self.predict = []

    def on_frame(self, k):
        st = self.worker.latest_state
        t = k / self.src.fps
        p = self.predict[-1] if self.predict and self.predict[-1]["k"] == k else None
        self.rows.append({"k": k, "t": round(t, 3), "gt": self.src.segment_at(t), "prediction": str(st.get("prediction", "-")),
                          "raw": str(st.get("raw_prediction", "-")), "conf": float(st.get("confidence", 0.0) or 0.0),
                          "detect": float(st.get("detect_prob", 0.0) or 0.0), "human": float(st.get("human_prob", 0.0) or 0.0),
                          "gate": bool(st.get("gate_open", False)), "motion_ok": bool(st.get("motion_ok", True)),
                          "in_range": bool(st.get("in_range", False)), "range_m": float(st.get("target_range_m", 0.0) or 0.0),
                          "status": str(st.get("status", "")), "latency_ms": float(st.get("latency_ms", 0.0) or 0.0) if p else None,
                          "cpu_ms": p["cpu_ms"] if p else None, "probs": np.asarray(st.get("probs", []), float).round(4).tolist(),
                          "reliance": {k2: round(float(v), 3) for k2, v in (st.get("reliance") or {}).items()},
                          "inferred": p is not None, "hierarchy": str(st.get("hierarchy_text", ""))[:120]})


class NoMicAudio:
    """Stands in for live_audio.LiveAudioBuffer: no microphone, no samples. The GUI then takes its own 'mic gives nothing'
    path: zero mel patches with audio_present=False, so the audio branch is masked out (and the real mic is never opened)."""
    running = False
    last_error = "simulated: no microphone"

    def start(self, device=None, **k):
        pass

    def stop(self):
        pass

    def snapshot(self):
        return np.zeros(0, np.float32)

    def level_stats(self):
        return {"has_data": False, "ok": False, "rms": 0.0, "peak": 0.0}

    def __getattr__(self, name):           # recording sink etc.: inert
        return lambda *a, **k: np.zeros(0, np.float32)


def make_worker(gui, args, sess, cam, rec_holder, audio="absent"):
    """gui_app.InferenceWorker built exactly like the GUI (_worker_from_args); sensors swapped for the simulation."""
    gui.DualRadarSession = sess                     # called as DualRadarSession(**kwargs) -> the simulated session
    gui.CameraStream = cam                          # called as CameraStream(index, w, h, fps)
    gui.get_version_full = lambda: "DiscoSim"
    worker = gui._worker_from_args(args, detect_threshold=args.detect_threshold, human_threshold=args.human_threshold,
                                   camera_device=0 if cam is not None else -1, audio_device=None)
    if audio == "absent":
        worker.audio_buffer = NoMicAudio()
    elif audio == "silence":                        # quiet room noise: audio present with real silence features
        worker.audio_buffer = SimMic("silence", worker.audio_sample_rate, seconds=worker.window_len / max(float(args.frame_rate), 1.0) + 1.0)
    orig = worker._predict

    def _predict(*a, **k):
        c0 = time.process_time(); t0 = time.perf_counter()
        out = orig(*a, **k)
        if not sess.exhausted and rec_holder:
            rec_holder[0].predict.append({"k": sess.k, "cpu_ms": (time.process_time() - c0) * 1e3, "wall_ms": (time.perf_counter() - t0) * 1e3})
        return out
    worker._predict = _predict
    worker.stop_event = sess.stop_event
    return worker


# ---------------------------------------------------------------------------------------------------------- scoring
def score(src, rec, window_len, warmup=None):
    warmup = window_len if warmup is None else int(warmup)
    t_cal = warmup / src.fps                         # calibration: the first window fills, nothing is scored before it
    rows = [r for r in rec.rows if r["inferred"] and r["k"] >= warmup]
    if not rows:
        return {"frames": 0, "warmup_frames": warmup}
    W = window_len / src.fps
    def steady(r):                                   # whole model window has one ground-truth class
        return all(src.segment_at(r["t"] - d) == r["gt"] for d in np.linspace(0, W, 9))
    def act_ok(r):
        return (r["prediction"] == "walking") if r["gt"] == "walking" else (r["prediction"] != "walking")
    thr = rec.worker.detect_threshold if rec.worker.enable_detect_head else rec.worker.human_threshold
    def pres_ok(r):
        p = r["detect"] if rec.worker.enable_detect_head else r["human"]
        return (p >= thr) == (r["gt"] != "empty")
    out = {"frames": len(rows), "warmup_frames": warmup, "warmup_s": round(t_cal, 2), "window_s": round(W, 2), "presence_threshold": thr, "per_class": {}}
    for name, sel in (("all", rows), ("steady", [r for r in rows if steady(r)])):
        out[f"activity_acc_{name}"] = round(float(np.mean([act_ok(r) for r in sel])), 3) if sel else None
        out[f"presence_acc_{name}"] = round(float(np.mean([pres_ok(r) for r in sel])), 3) if sel else None
        out[f"frames_{name}"] = len(sel)
    for c in ("walking", "still", "empty"):
        sel = [r for r in rows if r["gt"] == c and steady(r)]
        if sel:
            out["per_class"][c] = {"frames": len(sel), "activity_acc": round(float(np.mean([act_ok(r) for r in sel])), 3),
                                   "presence_acc": round(float(np.mean([pres_ok(r) for r in sel])), 3),
                                   "detect_mean": round(float(np.mean([r["detect"] for r in sel])), 3),
                                   "outputs": dict(Counter(r["prediction"] for r in sel))}
    cm = Counter((r["gt"], r["prediction"]) for r in rows if steady(r))
    out["confusion_steady"] = {f"{a} -> {b}": v for (a, b), v in sorted(cm.items())}
    # reaction: segment start -> first frame from which the GUI output is right for 2 frames in a row
    lat = {c: [] for c in ("walking", "still", "empty")}; seg_list = []
    for s in src.segments:
        if s.t0 >= src.duration or s.t0 < t_cal:
            continue
        rs = [r for r in rec.rows if s.t0 <= r["t"] < min(s.t1, src.duration) and r["k"] >= warmup]
        hit = next((rs[i]["t"] for i in range(len(rs) - 1) if act_ok(rs[i]) and act_ok(rs[i + 1])), None)
        lat[s.kind].append(None if hit is None else round(hit - s.t0, 2))
        seg_list.append({"kind": s.kind, "t0": round(s.t0, 2), "t1": round(min(s.t1, src.duration), 2), "reaction_s": None if hit is None else round(hit - s.t0, 2)})
    out["reaction_s"] = {c: {"segments": len(v), "reacted": sum(x is not None for x in v),
                             **({"p50": round(float(np.median([x for x in v if x is not None])), 2),
                                 "max": round(float(max(x for x in v if x is not None)), 2)} if any(x is not None for x in v) else {})}
                         for c, v in lat.items() if v}
    out["segments"] = seg_list
    return out


def compute_profile(model, forward, latency_ms_p50):
    """MACs / FLOPs of one forward (bench_core forward-hook counter, as in the live benchmark_profile reports:
    conv / linear / attention / recurrent counted; norm, activation, pooling excluded) + achieved GFLOP/s at the p50 latency"""
    try:
        import bench_core
        s = bench_core.count_ops(model, forward).summary()
        g = s["total_gflops"]
        return {"mmacs": round(s["total_mops"], 1), "gflops": round(g, 3),
                "achieved_gflops_per_s": round(g / (latency_ms_p50 / 1e3), 1) if latency_ms_p50 else None,
                "mmacs_by_block": {k: round(v, 2) for k, v in sorted(s["mmacs_by_block"].items(), key=lambda kv: -kv[1])},
                "mmacs_by_op": {k: round(v, 2) for k, v in s["mops_by_op"].items()}, "counted": s["counted"], "excluded": s["excluded"]}
    except Exception as ex:
        return {"error": f"{type(ex).__name__}: {ex}"}


def model_microbench(worker, iters=30, warmup=3, torch_profile=None):
    import torch
    m, dev, W, S = worker.model, worker.device, worker.window_len, worker.image_size
    g = torch.Generator().manual_seed(0)
    r1 = torch.rand(1, W, 3, 32, 32, generator=g).to(dev); r2 = torch.rand(1, W, 3, 32, 32, generator=g).to(dev)
    cam = (torch.rand(1, W, 3, S, S, generator=g) * 2 - 1).to(dev); yes = torch.tensor([True], device=dev)
    def once():
        with torch.no_grad():
            m(radar=r1, camera=cam, radar2=r2, radar_present=yes, camera_present=yes)
        if str(dev).startswith("cuda"):
            torch.cuda.synchronize()
    cuda = str(dev).startswith("cuda"); rss0 = rss_mb()
    if cuda:
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); g0 = torch.cuda.memory_allocated()
    for _ in range(warmup):
        once()
    ts, cs = [], []
    for _ in range(iters):
        a = time.perf_counter(); c = time.process_time(); once(); ts.append((time.perf_counter() - a) * 1e3); cs.append((time.process_time() - c) * 1e3)
    rss1 = rss_mb()
    pb = sum(x.numel() * x.element_size() for x in m.parameters()); bb = sum(x.numel() * x.element_size() for x in m.buffers())
    out = {"device": str(dev), "window": W, "image_size": S, "iters": iters, "latency_ms": stats(ts), "cpu_ms": stats(cs),
           "cpu_cores_busy": round(float(np.sum(cs) / max(np.sum(ts), 1e-9)), 2), "torch": torch.__version__, "threads": torch.get_num_threads(),
           "params": int(sum(x.numel() for x in m.parameters())), "params_mb": round(pb / 2 ** 20, 2), "buffers_mb": round(bb / 2 ** 20, 2),
           "input_mb": round((r1.numel() * 2 + cam.numel()) * 4 / 2 ** 20, 2),
           "rss_growth_during_inference_mb": round(rss1 - rss0, 1) if rss0 is not None and rss1 is not None else None}
    def fwd():
        m(radar=r1, camera=cam, radar2=r2, radar_present=yes, camera_present=yes)
    out["compute"] = compute_profile(m, fwd, out["latency_ms"].get("p50"))
    if cuda:
        out["gpu_peak_activation_mb"] = round((torch.cuda.max_memory_allocated() - g0) / 2 ** 20, 2)
        out["gpu_allocated_mb"] = round(torch.cuda.memory_allocated() / 2 ** 20, 2)
    if torch_profile:
        from torch.profiler import ProfilerActivity, profile
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
        with profile(activities=acts, profile_memory=True) as prof:
            for _ in range(5):
                once()
        ka = prof.key_averages()
        Path(torch_profile).write_text("==== by self CPU time ====\n" + ka.table(sort_by="self_cpu_time_total", row_limit=30) +
                                       "\n\n==== by CPU memory ====\n" + ka.table(sort_by="self_cpu_memory_usage", row_limit=20))
    return out


def memory_perf(rep, src, sess, rec, phases, sampler):
    P = {p["phase"]: p["rss_mb"] for p in phases}
    def delta(a, b):
        return round(P[b] - P[a], 1) if P.get(a) is not None and P.get(b) is not None else None
    base = "torch + GUI code imported" if "torch + GUI code imported" in P else "start (python + numpy)"
    before_run = "model loaded" if "model loaded" in P else "simulator built"
    tm = src.timings
    sim = {"rss_build_mb": delta(base, "simulator built"), "rss_working_set_mb": delta(before_run, "sim frame 5 rendered"),
           "data_footprint": src.footprint(), "frame_memory": src.probe_frame_memory(src.n_frames - 1),
           "frame_wall_ms": stats(tm.frame_ms), "frame_cpu_ms": stats(tm.cpu_ms), "body_ms": stats(tm.body_ms),
           "radar_synth_ms": {n: stats(v) for n, v in tm.radar_ms.items()}, "camera_render_ms": stats(tm.camera_ms),
           "cpu_cores_busy": round(float(np.sum(tm.cpu_ms) / max(np.sum(tm.frame_ms), 1e-9)), 2),
           "rtf": dig(rep, "sim_profile.rtf_sim_only"), "budget_ms": round(1e3 / src.fps, 1)}
    out = {"phases": phases, "simulator": sim}
    if rec is not None and rec.predict:
        mm = rep.get("model_micro") or {}
        out["model"] = {"rss_load_mb": delta("simulator built", "model loaded"), "checkpoint_mb": dig(rep, "model.size_mb"),
                        "params": mm.get("params"), "params_mb": mm.get("params_mb"), "buffers_mb": mm.get("buffers_mb"), "input_mb": mm.get("input_mb"),
                        "rss_growth_during_inference_mb": mm.get("rss_growth_during_inference_mb"),
                        "gpu_peak_activation_mb": mm.get("gpu_peak_activation_mb"), "gpu_allocated_mb": mm.get("gpu_allocated_mb"),
                        "infer_wall_ms_loop": stats([p["wall_ms"] for p in rec.predict]), "infer_cpu_ms_loop": stats([p["cpu_ms"] for p in rec.predict]),
                        "infer_wall_ms_isolated": mm.get("latency_ms"), "cpu_cores_busy": mm.get("cpu_cores_busy"),
                        "device": mm.get("device"), "threads": mm.get("threads")}
    if sess is not None and sess.worker_ms:
        out["gui_worker"] = {"wall_ms_per_frame": stats(sess.worker_ms), "cpu_ms_per_frame": stats(sess.worker_cpu_ms),
                             "radar_dsp_ms": {n: stats(v) for n, v in sess.gui_dsp_ms.items()},
                             "note": "GUI loop per frame: camera preprocessing, radar panels, gates, the network, smoothing, its 10 ms sleep"}
    rs = sampler.summary()
    out["process"] = {"rss_peak_mb": dig(rs, "rss_mb.max"), "rss_mean_mb": dig(rs, "rss_mb.mean"), "cpu_proc_pct_mean": dig(rs, "cpu_proc_pct.mean"),
                      "gpu_peak_mb": dig(rs, "gpu_peak_mb.max"), "rss_growth_during_run_mb": delta(before_run, "run end")}
    m = out.get("model", {})
    out["summary"] = {"sim_rss_mb": sim["rss_build_mb"], "sim_working_set_mb": sim["rss_working_set_mb"], "sim_frame_ms": dig(sim, "frame_wall_ms.p50"),
                      "camera_render_ms": dig(sim, "camera_render_ms.p50"), "model_rss_mb": m.get("rss_load_mb"), "model_params_mb": m.get("params_mb"),
                      "model_infer_ms": dig(m, "infer_wall_ms_loop.p50"), "model_infer_cpu_ms": dig(m, "infer_cpu_ms_loop.p50"),
                      "process_rss_peak_mb": out["process"]["rss_peak_mb"]}
    return out


# ------------------------------------------------------------------------------------------------------------- main
def main(argv=None):
    """--bench crossattention | har_sim | all (default): which benchmark(s) to run"""
    argv = list(sys.argv[1:] if argv is None else argv)
    pre = argparse.ArgumentParser(add_help=False); pre.add_argument("--bench", default="all", choices=["all", "crossattention", "har_sim"])
    b, argv = pre.parse_known_args(argv)
    if b.bench == "crossattention":
        return main_crossattention(argv)
    import har_sim_bench
    if b.bench == "har_sim":
        return har_sim_bench.main(argv)
    if any(x in ("-h", "--help") for x in argv):
        return main_crossattention(argv)
    own, har = har_sim_bench.split_args(argv)
    print("== benchmark 1/2: Crossattention model (walking_bg_audio_v1, GUI inference path)", flush=True)
    rc1 = main_crossattention(own)
    print("== benchmark 2/2: simulated-HAR model (har_sim_v3_Cdet_s2)", flush=True)
    try:
        rc2 = har_sim_bench.main(har)
    except Exception as ex:                               # never lose the first report because of the second
        import traceback; traceback.print_exc(); rc2 = 1; print(f"har_sim bench failed: {ex}")
    o = None
    for i, x in enumerate(own):
        if x == "--out" and i + 1 < len(own): o = own[i + 1]
        elif x.startswith("--out="): o = x.split("=", 1)[1]
    out = Path(o or os.environ.get("SIM_BENCH_OUT") or (str(Path(sys.executable).parent / "sim_bench_out") if FROZEN else "sim_bench_out"))
    write_start_page(out, rc1, rc2)
    return max(rc1, rc2)


def write_start_page(out, rc1, rc2):
    import html
    def card(title, rel, rc):
        ok = {0: "pass", 1: "fail", 2: "skip"}.get(rc, str(rc))
        return f'<li><a href="{rel}">{html.escape(title)}</a> - <b>{ok}</b></li>'
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>multimodal HAR benchmarks</title><style>body{font-family:sans-serif;max-width:900px;margin:auto}</style>"
        f"<h1>Multimodal HAR x DiscoSim benchmarks</h1><p>{time.strftime('%Y-%m-%d %H:%M')}</p><ul>"
        + card("Crossattention model walking_bg_audio_v1 (GUI inference path, walking / still / empty)", "latest/index.html", rc1)
        + card("Simulated-HAR model har_sim_v3_Cdet_s2 (7 activities, 5 sensors, unseen people + room)", "har_sim/latest/index.html", rc2)
        + "</ul>", encoding="utf-8")
    print(f"start page: {out / 'index.html'}", flush=True)


def main_crossattention(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=float(os.environ.get("SIM_BENCH_MINUTES", 3)), help="simulated minutes")
    ap.add_argument("--repo-root", default=None); ap.add_argument("--discosim-root", default=None)
    ap.add_argument("--checkpoint", default=os.environ.get("HAR_CHECKPOINT", DEFAULT_CKPT), help="relative to the repo root")
    ap.add_argument("--device", default=os.environ.get("SIM_BENCH_DEVICE", "auto"), help="auto | cpu | cuda")
    ap.add_argument("--frame-rate", type=float, default=5.0, help="radar frame rate = GUI loop rate (GUI default 5 Hz)")
    ap.add_argument("--camera", default=os.environ.get("SIM_BENCH_CAMERA", "auto"), choices=["auto", "require", "off"],
                    help="auto: DiscoSim RGB render if available, else the GUI runs radar-only; require: fail without it")
    ap.add_argument("--camera-size", default="640x480", help="rendered camera resolution (the GUI's webcam default)")
    ap.add_argument("--warmup-frames", type=int, default=None, help="frames left out of the scoring at the start (default: the model window, 30)")
    ap.add_argument("--audio", default=os.environ.get("SIM_BENCH_AUDIO", "absent"), choices=["absent", "silence", "gui-no-audio"],
                    help="absent: simulated mic without samples -> audio_present=False (model masks audio, like a missing mic); "
                         "silence: quiet room noise, audio present; gui-no-audio: the GUI's --no-audio flag (audio masked since the gui_app fix; "
                         "used to feed zeros flagged as present)")
    ap.add_argument("--walk-range", default="1.3,2.4", help="walking distance from the sensors in m (min,max)")
    ap.add_argument("--radars", default="both", choices=["both", "radar1", "radar2"],
                    help="radar instances the GUI uses (the radar loop drives the simulation clock, so radar cannot be switched off)")
    ap.add_argument("--preset", default="configs/presets/241randomwalk.yaml"); ap.add_argument("--profile", default="bgt60tr13c_safe")
    ap.add_argument("--character", default=None); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--walk-s", default="10,16"); ap.add_argument("--still-s", default="8,12"); ap.add_argument("--empty-s", default="8,12")
    ap.add_argument("--gui-args", default="", help="extra gui_app arguments, e.g. \"--detect-threshold 0.5 --smooth-n 3\"")
    ap.add_argument("--sim-only", action="store_true")
    ap.add_argument("--require", action="store_true", default=os.environ.get("SIM_BENCH_REQUIRE") == "1")
    ap.add_argument("--no-cprofile", action="store_true"); ap.add_argument("--torch-profile", action="store_true")
    ap.add_argument("--micro-iters", type=int, default=30)
    ap.add_argument("--screenshots-every", type=float, default=float(os.environ.get("SIM_BENCH_SCREENSHOTS_EVERY", 2.0)))
    ap.add_argument("--gif-speed", type=float, default=4.0)
    ap.add_argument("--min-activity-acc", type=float, default=None, help="gate: steady-state activity accuracy")
    ap.add_argument("--min-presence-acc", type=float, default=None, help="gate: steady-state presence accuracy")
    ap.add_argument("--max-infer-p95-ms", type=float, default=None); ap.add_argument("--min-rtf", type=float, default=None)
    ap.add_argument("--baseline", default=None); ap.add_argument("--tolerance", type=float, default=0.25)
    ap.add_argument("--timeout-min", type=float, default=float(os.environ.get("SIM_BENCH_TIMEOUT_MIN", 90)))
    ap.add_argument("--out", default=os.environ.get("SIM_BENCH_OUT", str(Path(sys.executable).parent / "sim_bench_out") if FROZEN else "sim_bench_out"))
    a = ap.parse_args(argv)

    run_id = time.strftime("bench_%Y%m%d_%H%M%S"); od = Path(a.out) / run_id; od.mkdir(parents=True, exist_ok=True)
    log = open(od / "bench.log", "w", encoding="utf-8"); lock = threading.Lock()
    def say(*x):
        s = " ".join(str(v) for v in x)
        with lock:
            print(s, flush=True); log.write(s + "\n"); log.flush()
    rep = {"status": "pass", "stage": "boot", "run_id": run_id, "kind": "multimodal_har", "args": vars(a), "gates": [], "regressions": [], "error": None,
           "env": {"python": sys.version.split()[0], "os": platform.platform(), "cpu_count": os.cpu_count(), "ci": bool(os.environ.get("CI")),
                   "commit": os.environ.get("CI_COMMIT_SHORT_SHA"), "pipeline": os.environ.get("CI_PIPELINE_ID")}}
    t_all = time.time(); done = threading.Event(); S = {}
    def watchdog():
        if not done.wait(a.timeout_min * 60):
            rep.update(status="fail", error={"type": "Timeout", "message": f"no result after {a.timeout_min:g} min", "stage": rep["stage"], "traceback": ""})
            say(f"TIMEOUT at stage {rep['stage']}"); write_reports(od, rep, S); log.close(); os._exit(1)
    threading.Thread(target=watchdog, daemon=True).start()
    sampler = ResourceSampler(); sampler.start(); phases = []; S["phases"] = phases
    def mark(name):
        phases.append({"phase": name, "t_s": round(time.perf_counter() - sampler.t0, 2), "rss_mb": rss_mb()})
    mark("start (python + numpy)")
    try:
        root = find_repo_root(a.repo_root); ds_root = find_ds_root(a.discosim_root, root)
        rep["roots"] = {"repo": str(root), "discosim": str(ds_root)}; say("roots", rep["roots"])
        if not FROZEN and not (ds_root / "discosim" / "__init__.py").is_file():
            raise Skip(f"DiscoSim not found at {ds_root} (--discosim-root / DISCOSIM_ROOT)")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        gui = None
        if not a.sim_only:
            try:
                import torch
            except ImportError as ex:
                raise Skip(f"torch missing ({ex}); use --sim-only") from ex
            rep["env"].update(torch=torch.__version__, cuda=torch.cuda.is_available(), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
            ckpt = Path(a.checkpoint); ckpt = ckpt if ckpt.is_absolute() else root / ckpt
            if not ckpt.is_file():
                raise Skip(f"checkpoint not found: {ckpt} (--checkpoint / HAR_CHECKPOINT)")
            if a.device == "auto":
                a.device = "cuda" if torch.cuda.is_available() else "cpu"
            rep["env"]["tk"] = ensure_tk()
            os.environ["_JETSONCA_LIB_REEXEC"] = "1"            # gui_app would re-exec itself under conda on import
            t0 = time.perf_counter(); import gui_app as gui
            rep["import_gui_s"] = round(time.perf_counter() - t0, 2); mark("torch + GUI code imported")

        rep["stage"] = "preset"; say("== preset")
        cw, ch = (int(x) for x in a.camera_size.lower().split("x"))
        rng = lambda s: tuple(float(x) for x in s.split(","))
        src = HarSimSource(ds_root, a.preset, a.profile, a.frame_rate, a.minutes, a.seed, rng(a.walk_s), rng(a.still_s), rng(a.empty_s),
                           a.camera, (cw, ch), a.character, rng(a.walk_range), log=say)
        import discosim
        rep["sim"] = {**src.info, "discosim": getattr(discosim, "__version__", None)}; S["src"] = src; mark("simulator built")
        snap = Snapshotter(src, od, a.screenshots_every, log=say) if a.screenshots_every > 0 else None; S["snap"] = snap

        rep["stage"] = "run"; say(f"== run: {src.n_frames} frames ({src.duration:.0f} s simulated) - {src.info['segments']}")
        stop = threading.Event()
        prof = None if a.no_cprofile else cProfile.Profile()
        sess = rec = worker = None; t_run = time.perf_counter()
        if a.sim_only:
            if prof: prof.enable()
            for k in range(src.n_frames):
                src.render(k)
                if snap is not None and snap.due(k):
                    if prof: prof.disable()
                    snap.take(k)
                    if prof: prof.enable()
                if k % 50 == 0:
                    say(f"   frame {k}/{src.n_frames}")
            if prof: prof.disable()
        else:
            saved = sys.argv; sys.argv = ["gui_app.py", "--checkpoint", str(ckpt), "--device", a.device,
                                          *(["--no-audio"] if a.audio == "gui-no-audio" else []), "--frame-rate", str(a.frame_rate), *a.gui_args.split()]
            try:
                gargs = gui.parse_args()
            finally:
                sys.argv = saved
            sess = SimDualRadarSession(src, stop, profile=gargs.radar_profile, num_rx=gargs.num_rx, min_range_m=gargs.min_range_m,
                                       max_range_m=None if gargs.no_range_gate else gargs.max_range_m)
            cam = SimCamera(src) if src.camera_ok else None
            t0 = time.perf_counter(); holder = []
            worker = make_worker(gui, gargs, sess, cam, holder, a.audio)
            rec = Recorder(src, worker, sess); holder.append(rec)
            if a.radars != "both":
                worker.set_radar_instances(a.radars == "radar1", a.radars == "radar2")
            def on_frame(k):
                if src.camera_ok is False and worker.camera_enabled and a.camera != "off":
                    worker.set_modalities(camera=False, radar=True)    # renderer failed: GUI goes radar-only
                rec.on_frame(k)
                if snap is not None and snap.due(k):
                    if prof: prof.disable()
                    snap.take(k)
                    if prof: prof.enable()
            sess.on_frame = on_frame
            if a.camera == "off":
                worker.set_modalities(camera=False, radar=True)
            rep["model"] = {"checkpoint": str(ckpt), "labels": list(worker.labels), "display_labels": list(worker.display_labels),
                            "all_labels": list(worker.config.get("all_labels") or []), "window": worker.window_len, "image_size": worker.image_size,
                            "device": a.device, "load_s": round(time.perf_counter() - t0, 2), "size_mb": round(ckpt.stat().st_size / 2 ** 20, 2),
                            "detect_head": worker.enable_detect_head, "detect_threshold": worker.detect_threshold, "human_threshold": worker.human_threshold,
                            "motion_gate": worker.use_motion_gate, "range_gate_m": [worker.min_range_m, worker.max_range_m] if worker.require_in_range else None,
                            "smooth_n": worker.smooth_n,
                            "audio": {"absent": "absent: no microphone signal (audio_present=False, branch masked)",
                                      "silence": "silence: quiet room noise (-60 dBFS), audio present",
                                      "gui-no-audio": "GUI --no-audio flag (audio_present=False since the gui_app fix)"}[a.audio] if worker.config.get("enable_audio") else "checkpoint has no audio",
                            "config": {k: v for k, v in worker.config.items() if isinstance(v, (int, float, str, bool))}}
            mark("model loaded")
            say("   model", rep["model"]["labels"], "window", worker.window_len, "on", a.device, "| GUI gates: detect", worker.detect_threshold,
                "motion", worker.use_motion_gate, "range", rep["model"]["range_gate_m"])
            if snap is not None:
                snap.worker, snap.rec = worker, rec
            def progress():
                while not stop.wait(15):
                    say(f"   {sess.status_text}  inferences {len(rec.predict)}  GUI: {worker.latest_state.get('prediction')}  wall {time.perf_counter() - t_run:.0f} s")
            threading.Thread(target=progress, daemon=True).start()
            if prof: prof.enable()
            worker.run()
            if prof: prof.disable()
            stop.set()
            if sess.error:
                raise sess.error
        wall = time.perf_counter() - t_run
        if snap is not None:
            wall -= sum(snap.ms) / 1e3
        for k, tp, r in src.rss_marks:
            phases.append({"phase": f"sim frame {k} rendered", "t_s": round(tp - sampler.t0, 2), "rss_mb": r})
        phases.sort(key=lambda p: p["t_s"]); mark("run end")
        S["rec"] = rec
        rep["camera"] = {"mode": a.camera, "rendered": bool(src.camera_ok) and a.camera != "off", "note": src.camera_note,
                         "gui_camera_modality": bool(worker.camera_enabled) if worker is not None else None}
        if a.camera == "require" and not rep["camera"]["rendered"]:
            raise AssertionError(f"--camera require: {src.camera_note}")

        rep["stage"] = "bench"; say("== bench")
        tm = src.timings; nfr = len(tm.frame_ms)
        rep["sim_profile"] = {"frames": nfr, "wall_s": round(wall, 2), "sim_s": round(nfr / src.fps, 2),
                              "rtf_end_to_end": round(nfr / src.fps / max(wall, 1e-9), 3),
                              "rtf_sim_only": round(nfr / src.fps / max(sum(tm.frame_ms) / 1e3, 1e-9), 3),
                              "frame_ms": stats(tm.frame_ms), "body_ms": stats(tm.body_ms), "camera_render_ms": stats(tm.camera_ms),
                              "radar_synth_ms": {n: stats(v) for n, v in tm.radar_ms.items()}, "budget_ms_per_frame": round(1e3 / src.fps, 1)}
        if sess is not None:
            rep["sim_profile"]["gui_radar_dsp_ms"] = {n: stats(v) for n, v in sess.gui_dsp_ms.items()}
            rep["sim_profile"]["worker_ms_between_frames"] = stats(sess.worker_ms)
        if rec is not None:
            if not rec.predict:
                raise AssertionError("the network never ran (window never filled?)")
            rep["model_loop"] = {"inferences": len(rec.predict), "latency_ms": stats([p["wall_ms"] for p in rec.predict]),
                                 "cpu_ms": stats([p["cpu_ms"] for p in rec.predict]),
                                 "reliance_mean": {k: round(float(np.mean([r["reliance"].get(k, 0) for r in rec.rows if r["inferred"]])), 3)
                                                   for k in ("camera", "radar", "audio")}}
            rep["model_micro"] = model_microbench(worker, a.micro_iters, torch_profile=(od / "profile_torch.txt") if a.torch_profile else None)
            rep["har"] = score(src, rec, worker.window_len, a.warmup_frames)
            h = rep["har"]; say(f"   HAR: activity acc steady {h.get('activity_acc_steady')} all {h.get('activity_acc_all')} | presence steady "
                                f"{h.get('presence_acc_steady')} | per class { {c: (v['activity_acc'], v['presence_acc']) for c, v in h.get('per_class', {}).items()} }")
        rep["memory_perf"] = memory_perf(rep, src, sess, rec, phases, sampler)
        say("   memory / performance", json.dumps(rep["memory_perf"]["summary"]))
        if prof is not None:
            (od / "profile_main.txt").write_text(prof_text(prof)); prof.dump_stats(str(od / "profile_main.prof"))
            rep["cprofile_buckets_main"] = prof_buckets_har(prof, root)

        rep["stage"] = "gates"
        gate(rep, "steady-state activity accuracy", dig(rep, "har.activity_acc_steady"), a.min_activity_acc, ">=")
        gate(rep, "steady-state presence accuracy", dig(rep, "har.presence_acc_steady"), a.min_presence_acc, ">=")
        gate(rep, "in-loop inference p95 ms", dig(rep, "model_loop.latency_ms.p95"), a.max_infer_p95_ms, "<=")
        gate(rep, "simulator real-time factor", dig(rep, "sim_profile.rtf_sim_only"), a.min_rtf, ">=")
        if a.baseline:
            compare_baseline(rep, a.baseline, a.tolerance)
        if any(not g["ok"] for g in rep["gates"]) or rep["regressions"]:
            rep["status"] = "fail"
        rep["stage"] = "done"
    except Skip as ex:
        rep.update(status="fail" if a.require else "skip", error={"type": "Skip", "message": str(ex), "stage": rep["stage"], "traceback": ""})
    except Exception as ex:
        rep.update(status="fail", error={"type": type(ex).__name__, "message": str(ex)[:2000], "stage": rep["stage"], "traceback": traceback.format_exc()[-5000:]})
    if S.get("snap") is not None:
        try:
            rep["screenshots"] = S["snap"].finish(od, a.gif_speed)
        except Exception as ex:
            rep["screenshots"] = {"error": f"{type(ex).__name__}: {ex}"}
    done.set(); sampler.stop()
    rep["resources"] = sampler.summary(); S["resources"] = sampler.rows; rep["total_wall_s"] = round(time.time() - t_all, 1)
    if rep["error"]:
        say(f"ERROR at {rep['error']['stage']}: {rep['error']['type']}: {rep['error']['message']}")
    write_reports(od, rep, S); say(f"SIM BENCH {rep['status'].upper()} -> {od}"); log.close()
    latest = Path(a.out) / "latest"
    try:
        import shutil
        shutil.rmtree(latest, ignore_errors=True); shutil.copytree(od, latest, ignore=shutil.ignore_patterns("*.prof"))
    except Exception:
        pass
    return {"pass": 0, "fail": 1, "skip": 2}[rep["status"]]


def compare_baseline(rep, path, tol):
    try:
        b = json.loads(Path(path).read_text())
    except Exception as ex:
        rep["baseline"] = f"not read: {ex}"; return
    rep["baseline"] = {"run_id": b.get("run_id"), "commit": dig(b, "env.commit")}
    for key, kind in [("har.activity_acc_steady", "acc"), ("har.presence_acc_steady", "acc"), ("model_loop.latency_ms.p95", "time"),
                      ("model_micro.latency_ms.p50", "time"), ("sim_profile.frame_ms.p50", "time"), ("memory_perf.process.rss_peak_mb", "mem")]:
        new, old = dig(rep, key), dig(b, key)
        if new is None or old is None:
            continue
        bad = (new < old - tol) if kind == "acc" else (new > old * (1 + tol) and new - old > (1.0 if kind == "time" else 50.0))
        e = {"metric": key, "baseline": old, "now": new, "regressed": bool(bad)}
        rep.setdefault("baseline_diff", []).append(e)
        if bad:
            rep["regressions"].append(e)


# --------------------------------------------------------------------------------------------------------- reports
def write_reports(od, rep, S):
    od = Path(od)
    (od / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    rec = S.get("rec")
    if rec is not None and rec.rows:
        labs = list(rec.worker.display_labels)
        with open(od / "timeline.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["k", "t_s", "gt", "gui_prediction", "raw", "conf", "detect", "human", "gate", "motion_ok", "in_range", "range_m",
                        "infer_ms", "cpu_ms", "rel_camera", "rel_radar"] + [f"p_{l}" for l in labs])
            for r in rec.rows:
                w.writerow([r["k"], r["t"], r["gt"], r["prediction"], r["raw"], round(r["conf"], 3), round(r["detect"], 3), round(r["human"], 3),
                            int(r["gate"]), int(r["motion_ok"]), int(r["in_range"]), round(r["range_m"], 2),
                            "" if r["latency_ms"] is None else round(r["latency_ms"], 2), "" if r["cpu_ms"] is None else round(r["cpu_ms"], 2),
                            r["reliance"].get("camera", ""), r["reliance"].get("radar", "")] + list(r["probs"]))
    rows = S.get("resources") or []
    if rows:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "t_s", k))
        with open(od / "resources.csv", "w", newline="") as f:
            w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    try:
        plots(od, rep, S)
    except Exception as ex:
        rep.setdefault("notes", []).append(f"plots skipped: {ex}")
    (od / "report.md").write_text(markdown(rep), encoding="utf-8")
    (od / "junit.xml").write_text(junit(rep).replace("gestureedge-discosim-bench", "multimodalhar-discosim-bench"))
    (od / "metrics.txt").write_text(metrics(rep))
    snap = S.get("snap")
    write_index(od, rep, snap.shots if snap is not None else [])


def plots(od, rep, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, phases = S.get("resources") or [], S.get("phases") or []
    if rows and any(r.get("rss_mb") is not None for r in rows):
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 5), sharex=True); t = [r["t_s"] for r in rows]
        a1.plot(t, [r.get("rss_mb") for r in rows], "C0-", label="process RSS")
        if any(r.get("gpu_alloc_mb") is not None for r in rows):
            a1.plot(t, [r.get("gpu_alloc_mb") for r in rows], "C3-", label="GPU allocated")
        for i, p in enumerate(phases):
            a1.axvline(p["t_s"], c="0.6", ls="--", lw=0.8)
            a1.annotate(f"{p['phase']}\n{p['rss_mb']} MB", (p["t_s"], p["rss_mb"] or 0), fontsize=7, xytext=(3, -22 if i % 2 else 4), textcoords="offset points")
        a1.set_ylabel("MB"); a1.legend(fontsize=8, loc="lower right"); a1.set_title("memory over the run (phases dashed)")
        a2.plot(t, [r.get("cpu_proc_pct") for r in rows], "C1-", label="process CPU %"); a2.plot(t, [r.get("cpu_sys_pct") for r in rows], "C2-", lw=0.8, label="system CPU %")
        a2.set_xlabel("wall time (s)"); a2.set_ylabel("%"); a2.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(od / "memory.png", dpi=90); plt.close(fig)
    rec, src = S.get("rec"), S.get("src")
    if src is not None:
        fig, axs = plt.subplots(3 if rec is not None else 1, 1, figsize=(14, 7.5 if rec is not None else 2.5), sharex=True, squeeze=False); axs = axs[:, 0]
        cols = {"walking": "#4c9be8", "still": "#f2b134", "empty": "#bbbbbb"}
        for ax in axs:
            for s in src.segments:
                if s.t0 < src.duration:
                    ax.axvspan(s.t0, min(s.t1, src.duration), color=cols[s.kind], alpha=0.25, lw=0)
        wu = dig(rep, "har.warmup_s")
        if wu:
            for ax in axs:
                ax.axvspan(0, wu, facecolor="none", edgecolor="k", hatch="///", lw=0, alpha=0.4)
        axs[0].set_yticks([]); axs[0].set_title("ground truth: blue walking, yellow standing still, grey empty room, hatched = calibration (not scored)" +
                                                 (f" | activity acc (steady) {dig(rep, 'har.activity_acc_steady')}, presence {dig(rep, 'har.presence_acc_steady')}" if rec else ""))
        if rec is not None and rec.rows:
            t = [r["t"] for r in rec.rows]
            y = [1 if r["prediction"] == "walking" else 0 for r in rec.rows]
            axs[0].step(t, y, where="post", c="k", lw=1.5, label="GUI output = walking"); axs[0].set_ylim(-0.2, 1.3); axs[0].legend(fontsize=8, loc="upper right")
            axs[1].plot(t, [r["detect"] for r in rec.rows], "C3-", lw=1, label="detect prob"); axs[1].plot(t, [r["human"] for r in rec.rows], "C2-", lw=0.8, label="human prob")
            axs[1].axhline(rec.worker.detect_threshold, c="C3", ls="--", lw=0.8); axs[1].set_ylim(0, 1.05); axs[1].legend(fontsize=8, loc="upper right"); axs[1].set_ylabel("presence")
            axs[2].plot(t, [1 if r["motion_ok"] else 0 for r in rec.rows], "C1-", lw=1, label="motion gate open")
            axs[2].plot(t, [r["range_m"] for r in rec.rows], "C4.", ms=2, label="target range (m)")
            axs[2].legend(fontsize=8, loc="upper right"); axs[2].set_xlabel("simulated time (s)")
        fig.tight_layout(); fig.savefig(od / "timeline.png", dpi=90); plt.close(fig)
    if rec is not None and rec.predict:
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
        axs[0].hist([p["wall_ms"] for p in rec.predict], bins=40, color="C0"); axs[0].set_xlabel("in-loop inference (ms)")
        axs[1].plot(src.timings.frame_ms, lw=0.6, label="sim frame"); axs[1].axhline(1e3 / src.fps, c="r", ls="--", lw=1, label="real-time budget")
        axs[1].set_xlabel("frame"); axs[1].set_ylabel("ms"); axs[1].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(od / "latency.png", dpi=90); plt.close(fig)


def pp(st):
    return f"{dig(st, 'p50')} / {dig(st, 'p95')}" if isinstance(st, dict) and st.get("n") else "-"


def markdown(rep):
    s, h, ml, mm, sp = rep.get("sim") or {}, rep.get("har") or {}, rep.get("model_loop") or {}, rep.get("model_micro") or {}, rep.get("sim_profile") or {}
    L = [f"# Multimodal HAR x DiscoSim benchmark {rep['run_id']}: **{rep['status'].upper()}**", "",
         f"Scene `{s.get('preset')}`, radars `{s.get('profile')}` @ {s.get('fps')} Hz, camera {dig(s, 'camera.size')} "
         f"({'rendered' if dig(rep, 'camera.rendered') else 'NOT rendered: ' + str(dig(rep, 'camera.note'))}), seed {s.get('seed')}; "
         f"{sp.get('sim_s')} s simulated ({s.get('segments')}) in {sp.get('wall_s')} s wall.", ""]
    if h.get("frames"):
        L += ["## HAR (vs simulator ground truth)", "", "Expected GUI output: walking -> `walking`; standing still / empty room -> no activity. "
              f"Presence = detect prob >= {h.get('presence_threshold')} for walking / still, below it for empty. "
              f"The first {h.get('warmup_frames')} frames ({h.get('warmup_s')} s, the model window filling = calibration) are not scored.", "",
              "| | activity (GUI output) | presence (detect head) | frames |", "|---|---|---|---|",
              f"| steady state (window = one class) | {h.get('activity_acc_steady')} | {h.get('presence_acc_steady')} | {h.get('frames_steady')} |",
              f"| all frames | {h.get('activity_acc_all')} | {h.get('presence_acc_all')} | {h.get('frames_all')} |"]
        for c, v in h.get("per_class", {}).items():
            L.append(f"| {c} | {v['activity_acc']} | {v['presence_acc']} (detect mean {v['detect_mean']}) | {v['frames']} |")
        L += ["", "Reaction time after a change (s): " + ", ".join(f"{c} p50 {v.get('p50')} max {v.get('max')} ({v['reacted']}/{v['segments']})"
                                                            for c, v in (h.get("reaction_s") or {}).items()), "",
              f"Confusion (steady state, ground truth -> GUI output): {h.get('confusion_steady')}", ""]
    if ml:
        L += ["## Model", "", f"`{dig(rep, 'model.checkpoint')}` labels {dig(rep, 'model.labels')} (all {dig(rep, 'model.all_labels')}), window "
              f"{dig(rep, 'model.window')} frames, image {dig(rep, 'model.image_size')}, {mm.get('params')} params on {mm.get('device')}; GUI gates: detect "
              f"{dig(rep, 'model.detect_threshold')}, motion {dig(rep, 'model.motion_gate')}, range {dig(rep, 'model.range_gate_m')} m, smoothing "
              f"{dig(rep, 'model.smooth_n')}, audio {dig(rep, 'model.audio')}", "",
              "| | n | p50 ms | p95 ms | max ms |", "|---|---|---|---|---|",
              f"| in the GUI loop | {dig(ml, 'latency_ms.n')} | {dig(ml, 'latency_ms.p50')} | {dig(ml, 'latency_ms.p95')} | {dig(ml, 'latency_ms.max')} |",
              f"| isolated (batch 1) | {dig(mm, 'latency_ms.n')} | {dig(mm, 'latency_ms.p50')} | {dig(mm, 'latency_ms.p95')} | {dig(mm, 'latency_ms.max')} |", "",
              f"Compute per forward: {dig(mm, 'compute.mmacs')} MMAC ({dig(mm, 'compute.gflops')} GFLOP), achieved {dig(mm, 'compute.achieved_gflops_per_s')} GFLOP/s "
              f"at the isolated p50 on {dig(mm, 'device')}; by block (MMAC): {dig(mm, 'compute.mmacs_by_block')}", "",
              f"Reliance (mean): {ml.get('reliance_mean')}", ""]
    mp = rep.get("memory_perf") or {}
    if mp:
        sim, mod, gw = mp.get("simulator") or {}, mp.get("model") or {}, mp.get("gui_worker") or {}
        fp = sim.get("data_footprint") or {}
        L += ["## Memory & performance: simulator vs model", "", "| | simulator instance | model | GUI worker (per frame) |", "|---|---|---|---|",
              f"| RSS added when loaded (MB) | {sim.get('rss_build_mb')} | {mod.get('rss_load_mb', '-')} | - |",
              f"| RSS added by the first frames (MB) | {sim.get('rss_working_set_mb')} (after 6 frames, incl. renderer) | - | - |",
              f"| data held (MB) | {fp.get('total_mb')} (radars {fp.get('radars_mb')}, avatar {fp.get('avatar_mb')}, env {fp.get('environment_mb')}) | "
              f"params {mod.get('params_mb', '-')} + buffers {mod.get('buffers_mb', '-')} (checkpoint {mod.get('checkpoint_mb', '-')}) | - |",
              f"| working memory per step (MB) | heap peak {dig(sim, 'frame_memory.frame_peak_heap_mb')} | input {mod.get('input_mb', '-')}; RSS growth "
              f"{mod.get('rss_growth_during_inference_mb', '-')}; GPU activations {mod.get('gpu_peak_activation_mb', '-')} | - |",
              f"| wall ms p50 / p95 | {pp(sim.get('frame_wall_ms'))} per frame (budget {sim.get('budget_ms')}) | {pp(mod.get('infer_wall_ms_loop'))} "
              f"(isolated {pp(mod.get('infer_wall_ms_isolated'))}) | {pp(gw.get('wall_ms_per_frame'))} |",
              f"| CPU ms p50 / p95 | {pp(sim.get('frame_cpu_ms'))} | {pp(mod.get('infer_cpu_ms_loop'))} | {pp(gw.get('cpu_ms_per_frame'))} |",
              f"| CPU cores busy | {sim.get('cpu_cores_busy')} | {mod.get('cpu_cores_busy', '-')} ({mod.get('threads', '-')} torch threads) | - |", "",
              "Simulator per frame (p50 / p95 ms): body " + pp(sim.get("body_ms")) + ", camera render " + pp(sim.get("camera_render_ms")) + ", " +
              ", ".join(f"radar synth {n} {pp(v)}" for n, v in (sim.get("radar_synth_ms") or {}).items()) +
              ("; GUI radar DSP " + ", ".join(f"{n} {pp(v)}" for n, v in (gw.get("radar_dsp_ms") or {}).items()) if gw else ""), "",
              f"Real-time factor: simulator {sp.get('rtf_sim_only')}, end to end {sp.get('rtf_end_to_end')}. Process: RSS peak "
              f"{dig(mp, 'process.rss_peak_mb')} MB, growth during the run {dig(mp, 'process.rss_growth_during_run_mb')} MB, CPU {dig(mp, 'process.cpu_proc_pct_mean')} %.", "",
              "RSS by phase: " + " -> ".join(f"{p['phase']} {p['rss_mb']} MB" for p in mp.get("phases", [])), "", "![memory](memory.png)", ""]
    if rep.get("cprofile_buckets_main"):
        L += ["cProfile own time by package: " + ", ".join(f"{n} {v['pct']} %" for n, v in rep["cprofile_buckets_main"].items()), ""]
    sc = rep.get("screenshots") or {}
    if sc.get("count"):
        L += ["## Screenshots", "", f"{sc['count']} in `screenshots/`; open `index.html`.", "", "![run](run.gif)", "", "![timeline](timeline.png)", ""]
    if rep["gates"]:
        L += ["## Gates", ""] + [f"- {'PASS' if x['ok'] else 'FAIL'} {x['name']}: {x['value']} {x['op']} {x['limit']}" for x in rep["gates"]] + [""]
    if rep.get("baseline_diff"):
        L += ["## Against baseline", ""] + [f"- {'REGRESSED' if x['regressed'] else 'ok'} {x['metric']}: {x['baseline']} -> {x['now']}" for x in rep["baseline_diff"]] + [""]
    if rep["error"]:
        L += [f"**{rep['error']['type']} at stage `{rep['error']['stage']}`**: {rep['error']['message']}", "", "```", rep["error"].get("traceback", ""), "```"]
    L += ["", f"Environment: {rep['env']}", f"Roots: {rep.get('roots')}"]
    return "\n".join(L) + "\n"


def metrics(rep):
    keys = {"activity_acc_steady": "har.activity_acc_steady", "presence_acc_steady": "har.presence_acc_steady", "activity_acc_all": "har.activity_acc_all",
            "walking_acc": "har.per_class.walking.activity_acc", "still_acc": "har.per_class.still.activity_acc", "empty_presence_acc": "har.per_class.empty.presence_acc",
            "infer_loop_p50_ms": "model_loop.latency_ms.p50", "infer_loop_p95_ms": "model_loop.latency_ms.p95", "infer_micro_p50_ms": "model_micro.latency_ms.p50",
            "sim_frame_p50_ms": "sim_profile.frame_ms.p50", "camera_render_p50_ms": "sim_profile.camera_render_ms.p50", "sim_rtf": "sim_profile.rtf_sim_only",
            "e2e_rtf": "sim_profile.rtf_end_to_end", "rss_peak_mb": "memory_perf.process.rss_peak_mb", "sim_rss_mb": "memory_perf.simulator.rss_build_mb",
            "sim_working_set_mb": "memory_perf.simulator.rss_working_set_mb", "model_rss_mb": "memory_perf.model.rss_load_mb",
            "model_params_mb": "memory_perf.model.params_mb", "model_infer_cpu_ms": "memory_perf.model.infer_cpu_ms_loop.p50"}
    return "".join(f"sim_bench_{k} {dig(rep, v)}\n" for k, v in keys.items() if dig(rep, v) is not None)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    sys.exit(main())
