"""gestureEdge x DiscoSim CI benchmark: run the live gestureEdge GUI inference path (gestureEdge.gui.Worker, unchanged) on
simulated dual-BGT60 radar frames from DiscoSim's gesture table scene for a few minutes, then report

  * end-to-end gesture performance vs simulator ground truth: per-take accuracy + decision latency for the network
    (GestureEdgeNet [+ infer calibrator]) and for the drive DSP, confusion matrices, Idle false positives;
  * model performance: inference latency in the loop (p50 / p95 / max) and an isolated micro-benchmark, params, size,
    optional torch.profiler op table;
  * simulation engine profile: body / radar synthesis / DSP ms per frame and radar, real-time factor, cProfile top
    functions (sim + GUI worker), process CPU / RSS / GPU memory over time;
  * pass / fail gates and an optional comparison with a baseline report (regressions).

    python ci/sim_bench/sim_bench.py --minutes 3                         # virtual time (CI default, deterministic)
    python ci/sim_bench/sim_bench.py --minutes 2 --pace realtime         # wall-clock pacing, counts late frames
    python ci/sim_bench/sim_bench.py --sim-only --minutes 1              # simulator only, no torch model
    python ci/sim_bench/sim_bench.py --baseline last/report.json --min-take-acc 0.5 --max-infer-p95-ms 80

Roots: --gestureedge-root (folder with gestureEdge/ and radar_utils.py; default: found above this file),
--discosim-root (env DISCOSIM_ROOT; default ../DiscoSim next to the gestureEdge root or ./DiscoSim).
Exit codes: 0 pass, 1 fail (crash, non-finite output, gate or regression), 2 skip (DiscoSim / checkpoint / package
missing and not required). Output: <out>/<run_id>/ report.json, report.md, junit.xml, timeline.csv, resources.csv,
profile_*.txt / *.prof, timeline.png, latency.png, bench.log.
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
from sim_source import SimDualRadarSession, SimRadarSource  # noqa: E402
from snapshots import Snapshotter, write_index  # noqa: E402

DEFAULT_CKPT = "artifacts/gesture_edge_bgt/best_gesture_edge.pt"


class Skip(Exception):
    """a required part is missing -> exit 2"""


# ----------------------------------------------------------------------------------------------------------- helpers
FROZEN = Path(getattr(sys, "_MEIPASS", "")) if getattr(sys, "frozen", False) else None


def find_ge_root(arg):
    if FROZEN and not arg:
        return FROZEN
    if arg:
        return Path(arg).resolve()
    if os.environ.get("GESTUREEDGE_ROOT"):
        return Path(os.environ["GESTUREEDGE_ROOT"]).resolve()
    for p in [HERE, *HERE.parents]:
        if (p / "gestureEdge" / "gui.py").is_file():
            return p
    return Path.cwd()


def find_ds_root(arg, ge_root):
    if FROZEN and not arg:
        return FROZEN
    for c in (arg, os.environ.get("DISCOSIM_ROOT"), ge_root.parent / "DiscoSim", ge_root.parent.parent / "DiscoSim", ge_root / "DiscoSim", ge_root / "third_party" / "DiscoSim"):
        if c and (Path(c) / "discosim" / "__init__.py").is_file():
            return Path(c).resolve()
    return Path(arg or os.environ.get("DISCOSIM_ROOT") or ge_root.parent / "DiscoSim").resolve()


def ensure_tk():
    """gestureEdge.gui imports tkinter / PIL.ImageTk at module level; the Worker never touches Tk. Headless images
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


# ----------------------------------------------------------------------------------------------- the GUI worker hook
def make_worker(gui, args_ns, session, rec):
    class BenchWorker(gui.Worker):
        """gestureEdge.gui.Worker with the radar session swapped for DiscoSim; inference / DSP outputs are recorded."""

        def run(self):                                  # = Worker.run with the simulated session
            self.clear_window()
            with session:
                if self.sense_mode == "lockstep":
                    self._run_lockstep(session)
                else:
                    self._run_adaptive(session)

        def _infer(self):
            c0 = time.process_time()
            out = super()._infer()
            rec.on_infer(session.k, session.t, out, cpu_ms=(time.process_time() - c0) * 1e3)
            return out

        def _apply_drive_dsp(self, frame_chw, frame_chw2=None):
            out = super()._apply_drive_dsp(frame_chw, frame_chw2)
            rec.on_dsp(session.k, session.t, out)
            return out

    w = BenchWorker(args_ns)
    w.stop_event = session.stop_event
    return w


class Recorder:
    def __init__(self, labels):
        self.labels = list(labels); self.infer = []; self.dsp = []

    def on_infer(self, k, t, out, cpu_ms=None):
        pred, conf, probs, rel1, rel2, ms, raw = out
        if raw == "-" and ms == 0.0:
            return
        self.infer.append({"k": int(k), "t": float(t), "pred": str(pred), "conf": float(conf), "raw": str(raw), "ms": float(ms), "cpu_ms": cpu_ms,
                           "rel1": float(rel1), "rel2": float(rel2), "probs": np.asarray(probs, float).round(4).tolist()})

    def on_dsp(self, k, t, out):
        name, conf, _probs, moving, doppler, honk = out
        self.dsp.append({"k": int(k), "t": float(t), "pred": str(name), "moving": bool(moving), "doppler": float(doppler), "honk": bool(honk)})


# ---------------------------------------------------------------------------------------------------------- scoring
def score(src, rec, window_s, model_labels):
    """Take-level scoring against DiscoSim ground truth (see README for the definitions)."""
    lab_of = {norm(l): l for l in model_labels}
    def to_model(sim_label):
        return lab_of.get(norm(sim_label)) or lab_of.get(norm(sim_label).replace("palm ", "")) or None
    takes = []; cm_net = Counter(); cm_dsp = Counter()
    for tk in src.takes:
        want = to_model(tk.label)
        # network: windows (t - window_s, t] that contain >= 80 % of the stroke (or the best-covered ones if none does)
        cov = []
        for r in rec.infer:
            a, b = r["t"] - window_s, r["t"]
            ov = max(0.0, min(b, tk.s1) - max(a, tk.s0)) / max(1e-6, tk.s1 - tk.s0)
            if r["t"] <= tk.t1 + window_s:
                cov.append((ov, r))
        full = [r for ov, r in cov if ov >= 0.8]
        if not full and cov:
            best = max(ov for ov, _ in cov)
            full = [r for ov, r in cov if ov >= best - 1e-6 and best > 0]
        net_pred = Counter(r["raw"] for r in full).most_common(1)[0][0] if full else None
        mean_p = np.mean([r["probs"] for r in full], 0) if full else None
        first = next((r["t"] for r in rec.infer if tk.s0 <= r["t"] <= tk.t1 + window_s and r["raw"] == want), None)
        # drive DSP: non-idle outputs between stroke start and the next take
        d = [r["pred"] for r in rec.dsp if tk.s0 <= r["t"] <= tk.t1 and r["pred"] not in ("-", "Palm Tilting")]
        dsp_pred = Counter(d).most_common(1)[0][0] if d else "-"
        dfirst = next((r["t"] for r in rec.dsp if tk.s0 <= r["t"] <= tk.t1 and r["pred"] == want), None)
        takes.append({"label": tk.label, "model_label": want, "stroke": [round(tk.s0, 2), round(tk.s1, 2)],
                      "net_pred": net_pred, "net_ok": net_pred == want, "net_windows": len(full),
                      "net_p_true": round(float(mean_p[model_labels.index(want)]), 3) if mean_p is not None and want in model_labels else None,
                      "net_first_correct_s": round(first - tk.s0, 2) if first is not None else None,
                      "dsp_pred": dsp_pred, "dsp_ok": dsp_pred == want,
                      "dsp_first_correct_s": round(dfirst - tk.s0, 2) if dfirst is not None else None})
        cm_net[(tk.label, net_pred or "none")] += 1; cm_dsp[(tk.label, dsp_pred)] += 1
    # Idle: frames > 1.5 s into an Idle stretch, no stroke in the last window
    idle_frames = [r for r in rec.dsp if src.label_at(r["t"]) in ("Idle", "sit_stand") and src.label_at(r["t"] - 1.5) in ("Idle", "sit_stand")]
    idle_fp = sum(r["pred"] not in ("-",) for r in idle_frames)
    idle_net = Counter(r["raw"] for r in rec.infer
                       if not any(max(0.0, min(r["t"], t.s1) - max(r["t"] - window_s, t.s0)) > 0 for t in src.takes))
    n = len(takes)
    def acc(key):
        return round(sum(t[key] for t in takes) / n, 3) if n else None
    def lat(key):
        v = [t[key] for t in takes if t[key] is not None]
        return stats(v)
    per_class = {}
    for c in sorted({t["label"] for t in takes}):
        tt = [t for t in takes if t["label"] == c]
        per_class[c] = {"n": len(tt), "net_acc": round(sum(t["net_ok"] for t in tt) / len(tt), 3), "dsp_acc": round(sum(t["dsp_ok"] for t in tt) / len(tt), 3)}
    return {"takes": n, "net_take_acc": acc("net_ok"), "dsp_take_acc": acc("dsp_ok"), "per_class": per_class,
            "net_first_correct_s": lat("net_first_correct_s"), "dsp_first_correct_s": lat("dsp_first_correct_s"),
            "dsp_idle_false_pos_rate": round(idle_fp / len(idle_frames), 3) if idle_frames else None, "dsp_idle_frames": len(idle_frames),
            "net_pred_on_idle_windows": dict(idle_net),
            "confusion_net": {f"{a} -> {b}": v for (a, b), v in sorted(cm_net.items())},
            "confusion_dsp": {f"{a} -> {b}": v for (a, b), v in sorted(cm_dsp.items())}, "take_list": takes}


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


def model_microbench(worker, iters=50, warmup=5, torch_profile=None):
    import torch
    m, dev, W = worker.model, worker.device, worker.window
    g = torch.Generator().manual_seed(0)
    r1 = torch.rand(1, W, 3, 32, 32, generator=g).to(dev); r2 = torch.rand(1, W, 3, 32, 32, generator=g).to(dev)
    p = torch.tensor([True], device=dev)
    def once():
        with torch.no_grad():
            m(r1, r2, radar1_present=p, radar2_present=p)
        if str(dev).startswith("cuda"):
            torch.cuda.synchronize()
    cuda = str(dev).startswith("cuda")
    rss0 = rss_mb()
    if cuda:
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); g0 = torch.cuda.memory_allocated()
    for _ in range(warmup):
        once()
    ts = []; cs = []
    for _ in range(iters):
        a = time.perf_counter(); c = time.process_time(); once()
        ts.append((time.perf_counter() - a) * 1e3); cs.append((time.process_time() - c) * 1e3)
    rss1 = rss_mb()
    pb = sum(x.numel() * x.element_size() for x in m.parameters()); bb = sum(x.numel() * x.element_size() for x in m.buffers())
    out = {"device": str(dev), "window": W, "iters": iters, "latency_ms": stats(ts), "cpu_ms": stats(cs),
           "cpu_cores_busy": round(float(np.sum(cs) / max(np.sum(ts), 1e-9)), 2), "torch": torch.__version__, "threads": torch.get_num_threads(),
           "params": int(sum(x.numel() for x in m.parameters())), "params_mb": round(pb / 2 ** 20, 2), "buffers_mb": round(bb / 2 ** 20, 2),
           "input_mb": round(2 * r1.numel() * r1.element_size() / 2 ** 20, 3),
           "rss_growth_during_inference_mb": round(rss1 - rss0, 1) if rss0 is not None and rss1 is not None else None, "cuda": torch.cuda.is_available()}
    out["compute"] = compute_profile(m, once, out["latency_ms"].get("p50"))
    if cuda:
        out["gpu_peak_activation_mb"] = round((torch.cuda.max_memory_allocated() - g0) / 2 ** 20, 2)
        out["gpu_allocated_mb"] = round(torch.cuda.memory_allocated() / 2 ** 20, 2)
    if torch_profile:
        from torch.profiler import ProfilerActivity, profile
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if str(dev).startswith("cuda") else [])
        with profile(activities=acts, record_shapes=False, profile_memory=True) as prof:
            for _ in range(10):
                once()
        ka = prof.key_averages()
        Path(torch_profile).write_text("==== by self CPU time ====\n" + ka.table(sort_by="self_cpu_time_total", row_limit=30) +
                                       "\n\n==== by CPU memory ====\n" + ka.table(sort_by="self_cpu_memory_usage", row_limit=20))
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


# ------------------------------------------------------------------------------------------------------------- main
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=float(os.environ.get("SIM_BENCH_MINUTES", 3)), help="simulated minutes of gestures")
    ap.add_argument("--pace", default="virtual", choices=["virtual", "realtime"])
    ap.add_argument("--sense-mode", default="lockstep", choices=["lockstep", "async", "cycle", "adaptive"],
                    help="gestureEdge Worker mode; anything but lockstep needs --pace realtime")
    ap.add_argument("--jitter-ms", type=float, default=7.7, help="realtime: arrival jitter sd (bench fit: ~7.7 ms)")
    ap.add_argument("--gestureedge-root", default=None); ap.add_argument("--discosim-root", default=None)
    ap.add_argument("--checkpoint", default=os.environ.get("GE_CHECKPOINT", DEFAULT_CKPT), help="relative to the gestureEdge root")
    ap.add_argument("--calib-dir", default=None, help="folder with infer_calibrate.pt (default: the checkpoint's folder); 'none' = off")
    ap.add_argument("--device", default=os.environ.get("SIM_BENCH_DEVICE", "auto"), help="auto | cpu | cuda")
    ap.add_argument("--preset", default="configs/presets/gesture_table_colocated.yaml"); ap.add_argument("--profile", default="bgt60tr13c_gesture")
    ap.add_argument("--classes", default="Push,Pull,Hold"); ap.add_argument("--protocol", default="sweep", choices=["sweep", "stroke"])
    ap.add_argument("--character", default=None); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sim-only", action="store_true", help="benchmark the simulator only (no torch / model)")
    ap.add_argument("--require", action="store_true", default=os.environ.get("SIM_BENCH_REQUIRE") == "1",
                    help="missing DiscoSim / checkpoint / package = fail instead of skip")
    ap.add_argument("--no-cprofile", action="store_true"); ap.add_argument("--torch-profile", action="store_true")
    ap.add_argument("--micro-iters", type=int, default=50)
    ap.add_argument("--screenshots-every", type=float, default=float(os.environ.get("SIM_BENCH_SCREENSHOTS_EVERY", 2.0)),
                    help="screenshot every N simulated seconds (0 = off): scene, GUI radar panel, predictions -> screenshots/, run.gif, index.html")
    ap.add_argument("--screenshot-view", default="auto", choices=["auto", "camera", "sketch"],
                    help="camera panel: DiscoSim RGB render (needs pyvista / OpenGL) or a pinhole sketch of the body mesh; auto = render if possible")
    ap.add_argument("--gif-speed", type=float, default=4.0, help="run.gif speed-up vs simulated time")
    ap.add_argument("--min-take-acc", type=float, default=None, help="gate: network take accuracy")
    ap.add_argument("--min-dsp-acc", type=float, default=None, help="gate: drive DSP take accuracy")
    ap.add_argument("--max-infer-p95-ms", type=float, default=None, help="gate: in-loop inference p95")
    ap.add_argument("--min-rtf", type=float, default=None, help="gate: simulator real-time factor (sim s per wall s)")
    ap.add_argument("--baseline", default=None, help="previous report.json: fail on regressions beyond --tolerance")
    ap.add_argument("--tolerance", type=float, default=0.25, help="allowed relative slow-down / absolute accuracy drop vs baseline")
    ap.add_argument("--timeout-min", type=float, default=float(os.environ.get("SIM_BENCH_TIMEOUT_MIN", 60)))
    ap.add_argument("--out", default=os.environ.get("SIM_BENCH_OUT", str(Path(sys.executable).parent / "sim_bench_out") if FROZEN else "sim_bench_out"))
    return ap


def main_bgt(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)

    run_id = time.strftime("bench_%Y%m%d_%H%M%S"); od = Path(a.out) / run_id; od.mkdir(parents=True, exist_ok=True)
    log = open(od / "bench.log", "w", encoding="utf-8"); lock = threading.Lock()
    def say(*x):
        s = " ".join(str(v) for v in x)
        with lock:
            print(s, flush=True); log.write(s + "\n"); log.flush()
    rep = {"status": "pass", "stage": "boot", "run_id": run_id, "args": vars(a), "gates": [], "regressions": [], "error": None,
           "env": {"python": sys.version.split()[0], "os": platform.platform(), "cpu_count": os.cpu_count(), "ci": bool(os.environ.get("CI")),
                   "commit": os.environ.get("CI_COMMIT_SHORT_SHA"), "pipeline": os.environ.get("CI_PIPELINE_ID")}}
    t_all = time.time(); done = threading.Event(); S = {}

    def watchdog():
        if not done.wait(a.timeout_min * 60):
            rep.update(status="fail", error={"type": "Timeout", "message": f"no result after {a.timeout_min:g} min", "stage": rep["stage"], "traceback": ""})
            say(f"TIMEOUT at stage {rep['stage']}"); write_reports(od, rep, S); log.close(); os._exit(1)
    threading.Thread(target=watchdog, daemon=True).start()

    sampler = ResourceSampler(); sampler.start()
    phases = []
    def mark(name):
        phases.append({"phase": name, "t_s": round(time.perf_counter() - sampler.t0, 2), "rss_mb": rss_mb()})
    mark("start (python + numpy)"); S["phases"] = phases
    try:
        # ------------------------------------------------------------------ boot: roots, imports
        ge_root = find_ge_root(a.gestureedge_root); ds_root = find_ds_root(a.discosim_root, ge_root)
        rep["roots"] = {"gestureedge": str(ge_root), "discosim": str(ds_root)}; say("roots", rep["roots"])
        if not FROZEN and not (ds_root / "discosim" / "__init__.py").is_file():
            raise Skip(f"DiscoSim not found at {ds_root} (--discosim-root / DISCOSIM_ROOT)")
        if a.pace == "virtual" and a.sense_mode != "lockstep":
            raise ValueError("--sense-mode async/cycle/adaptive needs --pace realtime (it timestamps frames with the wall clock)")
        torch = None
        if not a.sim_only:
            try:
                import torch
            except ImportError as ex:
                raise Skip(f"torch missing ({ex}); use --sim-only") from ex
            rep["env"].update(torch=torch.__version__, cuda=torch.cuda.is_available(),
                              gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
            ckpt = Path(a.checkpoint); ckpt = ckpt if ckpt.is_absolute() else ge_root / ckpt
            if not ckpt.is_file():
                raise Skip(f"checkpoint not found: {ckpt} (--checkpoint / GE_CHECKPOINT)")
            if a.device == "auto":
                a.device = "cuda" if torch.cuda.is_available() else "cpu"
            rep["env"]["tk"] = ensure_tk()
            if str(ge_root) not in sys.path:
                sys.path.insert(0, str(ge_root))
            t0 = time.perf_counter()
            import gestureEdge.gui as gui
            rep["import_gui_s"] = round(time.perf_counter() - t0, 2)
            mark("torch + gestureEdge imported")

        # ------------------------------------------------------------------ preset: build the scenario
        rep["stage"] = "preset"; say("== preset")
        src = SimRadarSource(ds_root, a.preset, a.profile, [c for c in a.classes.split(",") if c], a.minutes, a.seed, a.protocol,
                             2, a.character, log=say)
        import discosim
        rep["sim"] = {**src.info, "discosim": getattr(discosim, "__version__", None)}
        S["src"] = src
        mark("simulator built")
        snap = Snapshotter(src, od, a.screenshots_every, a.screenshot_view, log=say) if a.screenshots_every > 0 else None
        S["snap"] = snap

        # ------------------------------------------------------------------ run
        rep["stage"] = "run"; say(f"== run: {src.n_frames} frames ({src.duration:.0f} s simulated), pace {a.pace}, sense {a.sense_mode}")
        stop = threading.Event()
        # one active cProfile per process (Python >= 3.12): realtime profiles the simulator thread, virtual the main thread
        # (which then runs both the simulator and the GUI worker)
        prof_main = None if (a.no_cprofile or a.pace == "realtime") else cProfile.Profile()
        prof_prod = None if (a.no_cprofile or a.pace != "realtime") else cProfile.Profile()
        sess = SimDualRadarSession(src, stop, a.pace, a.jitter_ms if a.pace == "realtime" else 0.0, profiler=prof_prod, seed=a.seed) \
            if not a.sim_only else None
        rec = None; worker = None
        t_run = time.perf_counter()
        if a.sim_only:
            if prof_main: prof_main.enable()
            for k in range(src.n_frames):
                src.render(k)
                if snap is not None and snap.due(k):
                    if prof_main: prof_main.disable()
                    snap.take(k)
                    if prof_main: prof_main.enable()
                if k % 50 == 0:
                    say(f"   frame {k}/{src.n_frames}")
            if prof_main: prof_main.disable()
        else:
            calib = (ckpt.parent if a.calib_dir is None else Path(a.calib_dir)) if a.calib_dir != "none" else od / "_no_calibrator"
            ns = argparse.Namespace(device=a.device, gesture_edge_checkpoint=str(ckpt), gesture_edge_bgt_data=str(calib),
                                    sense_mode=a.sense_mode, frame_rate=src.fps, radar_profile="gesture", num_rx=3)
            t0 = time.perf_counter()
            rec = Recorder([])
            worker = make_worker(gui, ns, sess, rec); rec.labels = list(worker.labels)
            if snap is not None:
                snap.worker, snap.rec = worker, rec
                if a.pace == "virtual":
                    sess.snap = snap; sess.pause_prof = prof_main
                else:                                   # realtime: own thread, wall-clock interval, no OpenGL render
                    def shoot():
                        last_k = -1
                        while not stop.wait(a.screenshots_every / 2):
                            k = sess.k
                            if k >= 0 and (last_k < 0 or k // snap.every != last_k // snap.every):
                                snap.take(k, allow_camera=False); last_k = k
                    threading.Thread(target=shoot, daemon=True, name="screenshots").start()
            rep["model"] = {"checkpoint": str(ckpt), "labels": list(worker.labels), "window": worker.window, "backend": worker.backend,
                            "device": a.device, "load_s": round(time.perf_counter() - t0, 2), "size_mb": round(ckpt.stat().st_size / 2 ** 20, 2),
                            "config": {k: v for k, v in worker.config.items() if isinstance(v, (int, float, str, bool, list))}}
            mark("model loaded")
            say("   model", rep["model"]["labels"], "window", worker.window, "backend", worker.backend, "on", a.device)
            S["window_s"] = worker.window / src.fps
            def progress():
                while not stop.wait(15):
                    say(f"   {sess.status_text}  inferences {len(rec.infer)}  wall {time.perf_counter() - t_run:.0f} s")
            threading.Thread(target=progress, daemon=True).start()
            if prof_main: prof_main.enable()
            worker.run()
            if prof_main: prof_main.disable()
            stop.set()
            if sess.error:
                raise sess.error
        wall = time.perf_counter() - t_run
        for k, tp, r in src.rss_marks:                    # simulator working set: RSS after its first frames
            phases.append({"phase": f"sim frame {k} rendered", "t_s": round(tp - sampler.t0, 2), "rss_mb": r})
        phases.sort(key=lambda p: p["t_s"])
        mark("run end")
        if snap is not None and a.pace == "virtual":
            wall -= sum(snap.ms) / 1e3                   # screenshots are not part of the measured loop
        S["rec"] = rec

        # ------------------------------------------------------------------ bench: numbers
        rep["stage"] = "bench"; say("== bench")
        tm = src.timings; nfr = len(tm.frame_ms)
        rep["sim_profile"] = {"frames": nfr, "wall_s": round(wall, 2), "sim_s": round(nfr / src.fps, 2),
                              "rtf_end_to_end": round(nfr / src.fps / max(wall, 1e-9), 3),
                              "rtf_sim_only": round(nfr / src.fps / max(sum(tm.frame_ms) / 1e3, 1e-9), 3),
                              "frame_ms": stats(tm.frame_ms), "body_ms": stats(tm.body_ms),
                              "radar_synth_ms": {n: stats(v) for n, v in tm.radar_ms.items()},
                              "dsp_ms": {n: stats(v) for n, v in tm.dsp_ms.items()},
                              "budget_ms_per_frame": round(1e3 / src.fps, 1)}
        if sess is not None:
            rep["sim_profile"]["worker_ms_between_frames"] = stats(sess.worker_ms)
            if a.pace == "realtime":
                late = np.asarray(sess.late_ms)
                rep["sim_profile"]["realtime"] = {"late_frames": int((late > 0).sum()), "late_frac": round(float((late > 0).mean()), 3) if len(late) else None,
                                                  "late_ms": stats(late[late > 0]), "worker_wait_ms": stats(sess.wait_ms)}
        if rec is not None:
            lat = [r["ms"] for r in rec.infer]
            rep["model_loop"] = {"inferences": len(rec.infer), "latency_ms": stats(lat), "dsp_frames": len(rec.dsp),
                                 "inferences_per_sim_s": round(len(rec.infer) / max(nfr / src.fps, 1e-9), 3),
                                 "reliance_mean": [round(float(np.mean([r["rel1"] for r in rec.infer])), 3) if rec.infer else None,
                                                   round(float(np.mean([r["rel2"] for r in rec.infer])), 3) if rec.infer else None]}
            if not rec.infer:
                raise AssertionError("the network never ran (window never filled?)")
            if not all(np.isfinite(r["probs"]).all() for r in rec.infer):
                raise AssertionError("non-finite network output")
            rep["model_micro"] = model_microbench(worker, a.micro_iters, torch_profile=(od / "profile_torch.txt") if a.torch_profile else None)
            say("   micro", rep["model_micro"]["latency_ms"], "params", rep["model_micro"]["params"])
            rep["gesture"] = score(src, rec, S["window_s"], list(worker.labels))
            g = rep["gesture"]; say(f"   takes {g['takes']}: net acc {g['net_take_acc']}  dsp acc {g['dsp_take_acc']}  per class {g['per_class']}")
        rep["memory_perf"] = memory_perf(rep, src, sess, rec, phases, sampler)
        say("   memory / performance", json.dumps(rep["memory_perf"]["summary"]))
        if prof_main is not None:
            (od / "profile_main.txt").write_text(prof_text(prof_main)); prof_main.dump_stats(str(od / "profile_main.prof"))
            rep["cprofile_buckets_main"] = prof_buckets(prof_main)
        if prof_prod is not None:
            (od / "profile_producer.txt").write_text(prof_text(prof_prod)); prof_prod.dump_stats(str(od / "profile_producer.prof"))
            rep["cprofile_buckets_producer"] = prof_buckets(prof_prod)
        say("   sim", {k: rep["sim_profile"][k] for k in ("frames", "wall_s", "rtf_end_to_end", "rtf_sim_only")}, "frame", rep["sim_profile"]["frame_ms"])

        # ------------------------------------------------------------------ gates + baseline
        rep["stage"] = "gates"
        gate(rep, "net take accuracy", dig(rep, "gesture.net_take_acc"), a.min_take_acc, ">=")
        gate(rep, "dsp take accuracy", dig(rep, "gesture.dsp_take_acc"), a.min_dsp_acc, ">=")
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
    rep["resources"] = sampler.summary(); S["resources"] = sampler.rows
    rep["total_wall_s"] = round(time.time() - t_all, 1)
    if rep["error"]:
        say(f"ERROR at {rep['error']['stage']}: {rep['error']['type']}: {rep['error']['message']}")
    write_reports(od, rep, S)
    say(f"SIM BENCH {rep['status'].upper()} -> {od}"); log.close()
    latest = Path(a.out) / "latest"                      # full copy of this run (screenshots + index.html included)
    try:
        import shutil
        shutil.rmtree(latest, ignore_errors=True)
        shutil.copytree(od, latest, ignore=shutil.ignore_patterns("*.prof"))
    except Exception:
        pass
    return {"pass": 0, "fail": 1, "skip": 2}[rep["status"]]


def memory_perf(rep, src, sess, rec, phases, sampler):
    """Memory and performance of the simulator instance vs the model, side by side."""
    P = {p["phase"]: p["rss_mb"] for p in phases}
    def delta(a, b):
        return round(P[b] - P[a], 1) if P.get(a) is not None and P.get(b) is not None else None
    base = "torch + gestureEdge imported" if "torch + gestureEdge imported" in P else "start (python + numpy)"
    tm = src.timings
    before_run = "model loaded" if "model loaded" in P else "simulator built"
    sim = {"rss_build_mb": delta(base, "simulator built"), "rss_working_set_mb": delta(before_run, "sim frame 5 rendered"),
           "data_footprint": src.footprint(),
           "frame_memory": src.probe_frame_memory(src.n_frames - 1),
           "frame_wall_ms": stats(tm.frame_ms), "frame_cpu_ms": stats(tm.cpu_ms),
           "cpu_cores_busy": round(float(np.sum(tm.cpu_ms) / max(np.sum(tm.frame_ms), 1e-9)), 2),
           "rtf": dig(rep, "sim_profile.rtf_sim_only"), "budget_ms": round(1e3 / src.fps, 1)}
    out = {"phases": phases, "simulator": sim}
    if rec is not None and rec.infer:
        mm = rep.get("model_micro") or {}
        cpu = [r["cpu_ms"] for r in rec.infer if r.get("cpu_ms") is not None]
        out["model"] = {"rss_load_mb": delta("simulator built", "model loaded"), "checkpoint_mb": dig(rep, "model.size_mb"),
                        "params": mm.get("params"), "params_mb": mm.get("params_mb"), "buffers_mb": mm.get("buffers_mb"), "input_mb": mm.get("input_mb"),
                        "rss_growth_during_inference_mb": mm.get("rss_growth_during_inference_mb"),
                        "gpu_peak_activation_mb": mm.get("gpu_peak_activation_mb"), "gpu_allocated_mb": mm.get("gpu_allocated_mb"),
                        "infer_wall_ms_loop": dig(rep, "model_loop.latency_ms"), "infer_cpu_ms_loop": stats(cpu),
                        "infer_wall_ms_isolated": mm.get("latency_ms"), "cpu_cores_busy": mm.get("cpu_cores_busy"),
                        "device": mm.get("device"), "threads": mm.get("threads")}
    if sess is not None and sess.worker_ms:
        out["gui_worker"] = {"wall_ms_per_frame": stats(sess.worker_ms), "cpu_ms_per_frame": stats(sess.worker_cpu_ms),
                             "note": "everything the GUI worker does per frame: live_rd_to_frame, drive DSP, network (when the window is full), panel rendering"}
    rs = sampler.summary()
    out["process"] = {"rss_peak_mb": dig(rs, "rss_mb.max"), "rss_mean_mb": dig(rs, "rss_mb.mean"), "cpu_proc_pct_mean": dig(rs, "cpu_proc_pct.mean"),
                      "gpu_peak_mb": dig(rs, "gpu_peak_mb.max"), "rss_growth_during_run_mb": delta(before_run, "run end")}
    m = out.get("model", {})
    out["summary"] = {"sim_rss_mb": sim["rss_build_mb"], "sim_working_set_mb": sim["rss_working_set_mb"], "sim_frame_ms": dig(sim, "frame_wall_ms.p50"), "sim_frame_cpu_ms": dig(sim, "frame_cpu_ms.p50"),
                      "model_rss_mb": m.get("rss_load_mb"), "model_params_mb": m.get("params_mb"), "model_infer_ms": dig(m, "infer_wall_ms_loop.p50"),
                      "model_infer_cpu_ms": dig(m, "infer_cpu_ms_loop.p50"), "process_rss_peak_mb": out["process"]["rss_peak_mb"]}
    return out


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


def compare_baseline(rep, path, tol):
    try:
        b = json.loads(Path(path).read_text())
    except Exception as ex:
        rep["baseline"] = f"not read: {ex}"; return
    rep["baseline"] = {"run_id": b.get("run_id"), "commit": dig(b, "env.commit")}
    checks = [("gesture.net_take_acc", "acc"), ("gesture.dsp_take_acc", "acc"), ("model_loop.latency_ms.p95", "time"),
              ("model_micro.latency_ms.p50", "time"), ("sim_profile.frame_ms.p50", "time")]
    for key, kind in checks:
        new, old = dig(rep, key), dig(b, key)
        if new is None or old is None:
            continue
        bad = (new < old - tol) if kind == "acc" else (new > old * (1 + tol) and new - old > 1.0)
        entry = {"metric": key, "baseline": old, "now": new, "regressed": bool(bad)}
        rep.setdefault("baseline_diff", []).append(entry)
        if bad:
            rep["regressions"].append(entry)


# --------------------------------------------------------------------------------------------------------- reports
def write_reports(od, rep, S):
    od = Path(od)
    (od / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    rec, src = S.get("rec"), S.get("src")
    if rec is not None and src is not None:
        dsp_by_k = {r["k"]: r for r in rec.dsp}; inf_by_k = {r["k"]: r for r in rec.infer}
        with open(od / "timeline.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["k", "t_s", "gt", "dsp_pred", "net_raw", "net_pred", "net_conf", "infer_ms", "rel1", "rel2"] + [f"p_{l}" for l in rec.labels])
            for k in sorted(set(dsp_by_k) | set(inf_by_k)):
                d, i = dsp_by_k.get(k, {}), inf_by_k.get(k, {})
                t = k / src.fps
                w.writerow([k, round(t, 2), src.label_at(t), d.get("pred", ""), i.get("raw", ""), i.get("pred", ""), round(i.get("conf", 0), 3) if i else "",
                            round(i["ms"], 2) if i else "", round(i.get("rel1", 0), 3) if i else "", round(i.get("rel2", 0), 3) if i else ""] + (i.get("probs") or [""] * len(rec.labels)))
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
    snap = S.get("snap")
    write_index(od, rep, snap.shots if snap is not None else [])
    (od / "junit.xml").write_text(junit(rep))
    (od / "metrics.txt").write_text(metrics(rep))


def plots(od, rep, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, phases = S.get("resources") or [], S.get("phases") or []
    if rows and any(r.get("rss_mb") is not None for r in rows):
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
        t = [r["t_s"] for r in rows]
        a1.plot(t, [r.get("rss_mb") for r in rows], "C0-", label="process RSS")
        if any(r.get("gpu_alloc_mb") is not None for r in rows):
            a1.plot(t, [r.get("gpu_alloc_mb") for r in rows], "C3-", label="GPU allocated")
        for i, p in enumerate(phases):
            a1.axvline(p["t_s"], c="0.6", ls="--", lw=0.8)
            a1.annotate(f"{p['phase']}\n{p['rss_mb']} MB", (p["t_s"], p["rss_mb"] or 0), fontsize=7, xytext=(3, -22 if i % 2 else 4), textcoords="offset points")
        a1.set_ylabel("MB"); a1.legend(fontsize=8, loc="lower right"); a1.set_title("memory over the run (phases dashed)")
        a2.plot(t, [r.get("cpu_proc_pct") for r in rows], "C1-", label="process CPU %")
        a2.plot(t, [r.get("cpu_sys_pct") for r in rows], "C2-", lw=0.8, label="system CPU %")
        a2.set_xlabel("wall time (s)"); a2.set_ylabel("%"); a2.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(od / "memory.png", dpi=90); plt.close(fig)
    rec, src = S.get("rec"), S.get("src")
    if rec is None or src is None or not rec.dsp:
        return
    classes = list(rec.labels) + ["Idle"]; idx = {norm(c): i for i, c in enumerate(classes)}
    def y(l):
        return idx.get(norm(l), idx.get(norm(l).replace("palm ", ""), len(classes) - 1))
    fig, ax = plt.subplots(figsize=(14, 4))
    ts = np.arange(len(src.timings.frame_ms)) / src.fps
    ax.step(ts, [y(src.label_at(t)) if src.label_at(t) not in ("Idle", "sit_stand") else len(classes) - 1 for t in ts], where="post", c="k", lw=2, label="ground truth")
    for tk in src.takes:
        ax.axvspan(tk.s0, tk.s1, color="0.9", zorder=0)
    ax.plot([r["t"] for r in rec.dsp], [y(r["pred"]) if r["pred"] != "-" else len(classes) - 1 for r in rec.dsp], "C1.", ms=3, label="drive DSP")
    ax.plot([r["t"] for r in rec.infer], [y(r["raw"]) + 0.15 for r in rec.infer], "C0.", ms=3, label="network (raw)")
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes); ax.set_xlabel("simulated time (s)")
    ax.set_title(f"gestureEdge on DiscoSim: net take acc {dig(rep, 'gesture.net_take_acc')}, DSP {dig(rep, 'gesture.dsp_take_acc')} (grey = strokes)")
    ax.legend(loc="upper right", fontsize=8); fig.tight_layout(); fig.savefig(od / "timeline.png", dpi=90); plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    axs[0].hist([r["ms"] for r in rec.infer], bins=40, color="C0"); axs[0].set_xlabel("in-loop inference (ms)"); axs[0].set_ylabel("count")
    tm = src.timings
    axs[1].plot(tm.frame_ms, lw=0.6, label="sim frame"); axs[1].axhline(1e3 / src.fps, c="r", ls="--", lw=1, label="real-time budget")
    axs[1].set_xlabel("frame"); axs[1].set_ylabel("ms"); axs[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(od / "latency.png", dpi=90); plt.close(fig)


def markdown(rep):
    g, m, mm, sp = rep.get("gesture") or {}, rep.get("model_loop") or {}, rep.get("model_micro") or {}, rep.get("sim_profile") or {}
    L = [f"# gestureEdge x DiscoSim benchmark {rep['run_id']}: **{rep['status'].upper()}**", ""]
    s = rep.get("sim") or {}
    L += [f"Scene `{s.get('preset')}`, radar `{s.get('profile')}` @ {s.get('fps')} Hz, {s.get('takes')} takes of {s.get('classes')} "
          f"({s.get('protocol')}), seed {s.get('seed')}; {sp.get('sim_s')} s simulated in {sp.get('wall_s')} s wall "
          f"(pace `{rep['args']['pace']}`, sense `{rep['args']['sense_mode']}`).", ""]
    if g:
        L += ["## Gestures (vs simulator ground truth)", "", "| | network | drive DSP |", "|---|---|---|",
              f"| take accuracy | {g.get('net_take_acc')} | {g.get('dsp_take_acc')} |",
              f"| first correct after stroke start, p50 (s) | {dig(g, 'net_first_correct_s.p50')} | {dig(g, 'dsp_first_correct_s.p50')} |", "",
              "Per class: " + ", ".join(f"{c} net {v['net_acc']} / DSP {v['dsp_acc']} (n={v['n']})" for c, v in g.get("per_class", {}).items()), "",
              f"DSP Idle false-positive rate {g.get('dsp_idle_false_pos_rate')} ({g.get('dsp_idle_frames')} frames); network on Idle-only windows: {g.get('net_pred_on_idle_windows')}", "",
              f"Confusion (network): {g.get('confusion_net')}", "", f"Confusion (DSP): {g.get('confusion_dsp')}", ""]
    if m:
        L += ["## Model", "", f"`{dig(rep, 'model.checkpoint')}` ({dig(rep, 'model.backend')}, window {dig(rep, 'model.window')}, "
              f"{mm.get('params')} params, {dig(rep, 'model.size_mb')} MB) on {mm.get('device')} (torch {mm.get('torch')}, {mm.get('threads')} threads)", "",
              "| | n | p50 ms | p95 ms | max ms |", "|---|---|---|---|---|",
              f"| in the GUI loop | {dig(m, 'latency_ms.n')} | {dig(m, 'latency_ms.p50')} | {dig(m, 'latency_ms.p95')} | {dig(m, 'latency_ms.max')} |",
              f"| isolated (batch 1) | {dig(mm, 'latency_ms.n')} | {dig(mm, 'latency_ms.p50')} | {dig(mm, 'latency_ms.p95')} | {dig(mm, 'latency_ms.max')} |", "",
              (f"Compute per forward: {dig(mm, 'compute.mmacs')} MMAC ({dig(mm, 'compute.gflops')} GFLOP), achieved {dig(mm, 'compute.achieved_gflops_per_s')} GFLOP/s at the isolated p50; "
               f"by block (MMAC): {dig(mm, 'compute.mmacs_by_block')}" if dig(mm, 'compute.mmacs') is not None else f"Compute per forward: {dig(mm, 'compute.error')}"), "",
              f"Radar reliance (mean radar1 / radar2): {m.get('reliance_mean')}", ""]
    if sp:
        L += ["## Simulation engine", "", f"Budget {sp.get('budget_ms_per_frame')} ms per frame; real-time factor sim-only **{sp.get('rtf_sim_only')}**, "
              f"end-to-end (sim + GUI worker) **{sp.get('rtf_end_to_end')}**", "", "| stage | p50 ms | p95 ms | max ms |", "|---|---|---|---|"]
        rows = [("frame (all)", sp.get("frame_ms")), ("body pose", sp.get("body_ms"))] + \
               [(f"radar synth {n}", v) for n, v in (sp.get("radar_synth_ms") or {}).items()] + [(f"BGT DSP {n}", v) for n, v in (sp.get("dsp_ms") or {}).items()]
        if sp.get("worker_ms_between_frames"):
            rows.append(("GUI worker (preprocess + DSP + model + panels)", sp["worker_ms_between_frames"]))
        L += [f"| {n} | {dig(v, 'p50')} | {dig(v, 'p95')} | {dig(v, 'max')} |" for n, v in rows if v]
        if sp.get("realtime"):
            L += ["", f"Realtime: {sp['realtime']}"]
        L += [""]
    L += memory_md(rep.get("memory_perf"))
    for k in ("cprofile_buckets_main", "cprofile_buckets_producer"):
        if rep.get(k):
            L += [f"cProfile own time by package ({k.split('_')[-1]}): " + ", ".join(f"{n} {v['pct']} %" for n, v in rep[k].items()), ""]
    if rep.get("resources"):
        L += [f"Resources: {rep['resources']}", ""]
    sc = rep.get("screenshots") or {}
    if sc.get("count"):
        L += ["## Screenshots", "", f"{sc['count']} screenshots in `screenshots/` (every {sc['every_frames']} frames, {sc.get('render_ms')} ms each, "
              f"camera {'render' if sc.get('camera') else 'sketch'}); open `index.html` for the gallery.", "", "![run](run.gif)", "", "![timeline](timeline.png)", ""]
    if rep["gates"]:
        L += ["## Gates", ""] + [f"- {'PASS' if x['ok'] else 'FAIL'} {x['name']}: {x['value']} {x['op']} {x['limit']}" for x in rep["gates"]] + [""]
    if rep.get("baseline_diff"):
        L += ["## Against baseline", ""] + [f"- {'REGRESSED' if x['regressed'] else 'ok'} {x['metric']}: {x['baseline']} -> {x['now']}" for x in rep["baseline_diff"]] + [""]
    if rep["error"]:
        L += [f"**{rep['error']['type']} at stage `{rep['error']['stage']}`**: {rep['error']['message']}", "", "```", rep["error"].get("traceback", ""), "```"]
    L += ["", f"Environment: {rep['env']}", f"Roots: {rep.get('roots')}"]
    return "\n".join(L) + "\n"


def metrics(rep):
    """GitLab metrics report (key value per line)."""
    keys = {"net_take_acc": "gesture.net_take_acc", "dsp_take_acc": "gesture.dsp_take_acc", "infer_loop_p50_ms": "model_loop.latency_ms.p50",
            "infer_loop_p95_ms": "model_loop.latency_ms.p95", "infer_micro_p50_ms": "model_micro.latency_ms.p50",
            "sim_frame_p50_ms": "sim_profile.frame_ms.p50", "sim_rtf": "sim_profile.rtf_sim_only", "e2e_rtf": "sim_profile.rtf_end_to_end",
            "rss_max_mb": "resources.rss_mb.max", "sim_rss_mb": "memory_perf.simulator.rss_build_mb", "sim_working_set_mb": "memory_perf.simulator.rss_working_set_mb",
            "sim_frame_cpu_ms": "memory_perf.simulator.frame_cpu_ms.p50", "sim_frame_heap_peak_mb": "memory_perf.simulator.frame_memory.frame_peak_heap_mb",
            "model_rss_mb": "memory_perf.model.rss_load_mb", "model_params_mb": "memory_perf.model.params_mb",
            "model_infer_cpu_ms": "memory_perf.model.infer_cpu_ms_loop.p50", "model_gpu_activation_mb": "memory_perf.model.gpu_peak_activation_mb"}
    return "".join(f"sim_bench_{k} {dig(rep, v)}\n" for k, v in keys.items() if dig(rep, v) is not None)


def memory_md(mp):
    if not mp:
        return []
    sim, mod, gw = mp.get("simulator") or {}, mp.get("model") or {}, mp.get("gui_worker") or {}
    fp = sim.get("data_footprint") or {}
    def pp(st):
        return f"{dig(st, 'p50')} / {dig(st, 'p95')}" if st and st.get("n") else "-"
    L = ["## Memory & performance: simulator vs model", "",
         "| | simulator instance | model | GUI worker (per frame) |", "|---|---|---|---|",
         f"| RSS added when loaded (MB) | {sim.get('rss_build_mb')} | {mod.get('rss_load_mb', '-')} | - |",
         f"| RSS added by the first frames (working set, MB) | {sim.get('rss_working_set_mb')} (after 6 frames) | see RSS growth below | - |",
         f"| data held (MB) | {fp.get('total_mb')} (radars {fp.get('radars_mb')}, avatar {fp.get('avatar_mb')}, env {fp.get('environment_mb')}) | "
         f"params {mod.get('params_mb', '-')} + buffers {mod.get('buffers_mb', '-')} ({mod.get('params', '-')} params; checkpoint {mod.get('checkpoint_mb', '-')}) | - |",
         f"| working memory per step (MB) | heap peak {dig(sim, 'frame_memory.frame_peak_heap_mb')} per frame | "
         f"input {mod.get('input_mb', '-')}; RSS growth {mod.get('rss_growth_during_inference_mb', '-')}; GPU activations {mod.get('gpu_peak_activation_mb', '-')} | - |",
         f"| wall ms p50 / p95 | {pp(sim.get('frame_wall_ms'))} per frame (budget {sim.get('budget_ms')}) | {pp(mod.get('infer_wall_ms_loop'))} per inference "
         f"(isolated {pp(mod.get('infer_wall_ms_isolated'))}) | {pp(gw.get('wall_ms_per_frame'))} |",
         f"| CPU ms p50 / p95 | {pp(sim.get('frame_cpu_ms'))} | {pp(mod.get('infer_cpu_ms_loop'))} | {pp(gw.get('cpu_ms_per_frame'))} |",
         f"| CPU cores busy | {sim.get('cpu_cores_busy')} | {mod.get('cpu_cores_busy', '-')} ({mod.get('threads', '-')} torch threads, {mod.get('device', '-')}) | - |", ""]
    pr = mp.get("process") or {}
    L += [f"Process: RSS peak {pr.get('rss_peak_mb')} MB (mean {pr.get('rss_mean_mb')}), growth during the run {pr.get('rss_growth_during_run_mb')} MB, "
          f"CPU {pr.get('cpu_proc_pct_mean')} % mean, GPU peak {pr.get('gpu_peak_mb')} MB", "",
          "RSS by phase: " + " -> ".join(f"{p['phase']} {p['rss_mb']} MB" for p in mp.get("phases", [])), "", "![memory](memory.png)", ""]
    return L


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


# ---------------------------------------------------------------------------------------------------- bench dispatch
BENCHES = ("bgt", "tokens", "ifx")


def _bench_mod(name):
    if name == "tokens":
        import token_bench as m
    elif name == "ifx":
        import ifx_bench as m
    else:
        m = sys.modules[__name__]
    return m


def _filter_args(argv, parser):
    """the options of argv that this bench's parser knows (with their values)"""
    acts = parser._option_string_actions; out = []; i = 0
    while i < len(argv):
        x = argv[i]; name = x.split("=", 1)[0]
        act = acts.get(name) if x.startswith("--") else None
        takes = act is not None and act.nargs != 0
        if act is not None:
            out.append(x)
            if takes and "=" not in x and i + 1 < len(argv):
                out.append(argv[i + 1]); i += 1
        elif x.startswith("--") and "=" not in x and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            i += 1                                           # unknown option of another bench: skip its value too
        i += 1
    return out


def write_start_page(out, rcs):
    import html
    rows = []
    for name, sub, rc in (("gesture_edge_bgt (GestureEdgeNet, live GUI path)", "latest", rcs.get("bgt")),
                          ("token model (hybrid, unsynchronized radars)", "tokens/latest", rcs.get("tokens")),
                          ("Infineon POC models (sim-pretrained CNN / TCN + real-data judge)", "ifx/latest", rcs.get("ifx"))):
        if rc is None:
            continue
        st = {0: "pass", 1: "FAIL", 2: "skip"}.get(rc, rc)
        rows.append(f'<li><a href="{sub}/index.html">{html.escape(name)}</a>: {st}</li>')
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "index.html").write_text("<!doctype html><meta charset=utf-8><title>gestureEdge x DiscoSim benchmarks</title>"
                                          "<body style='font-family:system-ui;max-width:900px;margin:auto'><h1>gestureEdge x DiscoSim benchmarks</h1>"
                                          f"<ul>{''.join(rows)}</ul><p>{time.strftime('%Y-%m-%d %H:%M')}</p>", encoding="utf-8")


def main(argv=None):
    """--bench all (default) | bgt | tokens | ifx; the other options go to the bench(es) that know them"""
    argv = list(sys.argv[1:] if argv is None else argv); bench = os.environ.get("SIM_BENCH", "all"); rest = []; i = 0
    while i < len(argv):
        if argv[i] == "--bench" and i + 1 < len(argv):
            bench = argv[i + 1]; i += 2; continue
        if argv[i].startswith("--bench="):
            bench = argv[i].split("=", 1)[1]; i += 1; continue
        rest.append(argv[i]); i += 1
    if bench in BENCHES and bench != "bgt":
        return _bench_mod(bench).main(rest)
    if bench == "bgt" or any(x in ("-h", "--help") for x in rest):
        if bench != "bgt":
            print("--bench all | bgt | tokens | ifx   (default all; options below are bgt's, see --bench tokens --help / --bench ifx --help)\n")
        return main_bgt(rest)
    if bench != "all":
        raise SystemExit(f"--bench {bench}: use all, bgt, tokens or ifx")
    names = list(BENCHES) if not any(x == "--sim-only" for x in rest) else ["bgt"]
    rcs = {}
    for name in names:
        mod = _bench_mod(name)
        own = _filter_args(rest, mod.build_parser())
        print(f"\n==================== bench {name}: {' '.join(own)}", flush=True)
        try:
            rcs[name] = (main_bgt if name == "bgt" else mod.main)(own)
        except SystemExit as ex:
            rcs[name] = ex.code if isinstance(ex.code, int) else 1
    out = next((x.split("=", 1)[1] for x in rest if x.startswith("--out=")), None)
    if out is None and "--out" in rest:
        out = rest[rest.index("--out") + 1]
    out = out or os.environ.get("SIM_BENCH_OUT", str(Path(sys.executable).parent / "sim_bench_out") if FROZEN else "sim_bench_out")
    write_start_page(out, rcs)
    print(f"\nbenchmarks: {rcs} -> {Path(out) / 'index.html'}")
    return 1 if any(v == 1 for v in rcs.values()) else 0 if any(v == 0 for v in rcs.values()) else 2


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    sys.exit(main())
