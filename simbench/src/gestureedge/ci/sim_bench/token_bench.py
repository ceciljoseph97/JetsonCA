"""Token-model benchmark (gestureEdge hybrid token recognizer on DiscoSim).

The token model (gestureEdge.live_tokens.TokenRecognizer: one token per radar frame, stamped by the host arrival
clock, + per-radar hand tracks for the hybrid checkpoint) was trained to cope with unsynchronized radars, drops and a
junk radar. This bench feeds it DiscoSim gesture-table frames under DiscoSim's timing model, so the claim is tested
on frames the model never saw and with the timing measured on the real bench:

  sync             both radars on the system clock (ideal transport)
  bench_pair       realistic profile: radar1 = bgt60_usb (own clock, measured jitter), radar2 locked to it (bench pair)
  independent_usb  both radars on their own bgt60_usb clocks, radar2 half a frame after radar1 (interleaved)
  stress           the same, bgt60_usb_stress (50 ppm drift spread, 8 ms jitter, 80 ms spikes, 1 % burst drops)
  radar2_missing   bench_pair timing, radar2 never arrives
  radar1_junk      bench_pair timing, radar1 replaced by occluded-radar noise (same generator as training)
  radar2_junk      the same for radar2

Each radar is rendered at its own capture time (body pose at t_capture), frames are pushed in host-arrival order and
the recognizer predicts after every arrival. Rendered maps are cached by (radar, capture time), so conditions that
share a schedule share the simulation cost.

    python ci/sim_bench/sim_bench.py --bench tokens --minutes 2
    python ci/sim_bench/token_bench.py --minutes 2 --conditions sync,stress --device cuda

Output: <out>/tokens/<run>/ report.json, report.md, index.html, accuracy.png, timeline.png, latency.png,
timing.png, profile_*.txt; full copy in <out>/tokens/latest.
"""
from __future__ import annotations

import argparse
import cProfile
import io
import json
import os
import platform
import pstats
import sys
import time
import traceback
import types
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sim_bench as SB  # noqa: E402
from sim_source import SimRadarSource  # noqa: E402

DEFAULT_CKPT = "artifacts/gesture_edge_tokens_idle/best_token_hybrid.pt"
BENCH_PAIR = {"profile": "realistic"}
CONDITIONS = OrderedDict([
    ("sync", ({"global_sync": True}, None)),
    ("bench_pair", (BENCH_PAIR, None)),
    # own clocks, radar2 half a frame (100 ms) after radar1: the interleaved case (the radars never fire together)
    ("independent_usb", ({"sensors": {"radar1": {"preset": "bgt60_usb", "offset_ms": 20.0},
                                      "radar2": {"preset": "bgt60_usb", "offset_ms": 120.0}}}, None)),
    ("stress", ({"sensors": {"radar1": {"preset": "bgt60_usb_stress", "offset_ms": 20.0},
                             "radar2": {"preset": "bgt60_usb_stress", "offset_ms": 120.0}}}, None)),
    ("radar2_missing", (BENCH_PAIR, ("missing", 1))),
    ("radar1_junk", (BENCH_PAIR, ("junk", 0))),
    ("radar2_junk", (BENCH_PAIR, ("junk", 1))),
])
# reference: 5-fold accuracy on real BGT clips (Crossattention artifacts/gesture_edge_tokens_idle/comparison.md, hybrid)
REAL_REF = {"sync": 0.912, "bench_pair": 0.907, "independent_usb": 0.883, "stress": 0.883, "radar2_missing": 0.852,
            "radar1_junk": 0.677, "radar2_junk": 0.871}
REAL_REF_NAME = {"sync": "clean", "bench_pair": "arrival_jitter_40ms", "independent_usb": "interleaved_half_rate",
                 "stress": "interleaved_plus_jitter_20ms", "radar2_missing": "radar2_missing", "radar1_junk": "radar1_junk",
                 "radar2_junk": "radar2_junk"}


class Renderer:
    """One radar map at an arbitrary capture time; maps cached by (radar, t), body poses by t (small LRU)."""

    def __init__(self, src):
        self.src = src; self.maps = {}; self.bodies = OrderedDict()
        self.body_ms = []; self.radar_ms = {n: [] for n in src.names}; self.dsp_ms = {n: [] for n in src.names}
        self.hits = 0

    def body(self, t):
        key = round(float(t), 6)
        if key in self.bodies:
            self.bodies.move_to_end(key); return self.bodies[key]
        a = time.perf_counter(); vd = self.src.eng.body(float(max(t, 0.0)), True); self.body_ms.append((time.perf_counter() - a) * 1e3)
        self.bodies[key] = vd
        while len(self.bodies) > 4:
            self.bodies.popitem(last=False)
        return vd

    def map(self, name, t):
        key = (name, round(float(t), 6))
        m = self.maps.get(key)
        if m is not None:
            self.hits += 1; return m
        v, dv = self.body(t); src = self.src
        a = time.perf_counter(); raw, _ = src.eng.radars[name].frame(v, dv); b = time.perf_counter()
        m = src._pre([src.algos[name].compute_doppler_map(raw[i].astype(np.float64), i) for i in range(raw.shape[0])])[:3]
        c = time.perf_counter()
        self.radar_ms[name].append((b - a) * 1e3); self.dsp_ms[name].append((c - b) * 1e3)
        if not np.isfinite(m).all():
            raise FloatingPointError(f"{name}: non-finite range-Doppler map at t={t:.3f} s")
        m = np.ascontiguousarray(m, dtype=np.float32); self.maps[key] = m
        return m

    def summary(self):
        frame = [sum(x) for x in zip(*[self.radar_ms[n] for n in self.src.names])] if all(self.radar_ms.values()) else []
        return {"renders": {n: len(v) for n, v in self.radar_ms.items()}, "cache_hits": self.hits, "body_ms": SB.stats(self.body_ms),
                "radar_ms": {n: SB.stats(v) for n, v in self.radar_ms.items()}, "dsp_ms": {n: SB.stats(v) for n, v in self.dsp_ms.items()},
                "radar_plus_dsp_ms_per_map": SB.stats([r + d for n in self.src.names for r, d in zip(self.radar_ms[n], self.dsp_ms[n])]),
                "both_radars_ms": SB.stats(frame)}


def junk_sequence(n, seed):
    import torch
    from gestureEdge.token_dataset import junk_frames
    rng = np.random.default_rng(seed)
    return junk_frames(torch.zeros(max(n, 1), 3, 32, 32), rng, rho=0.75, gamma=3.2, hand_mix=0.0).numpy()


def sync_dev(dev):
    import torch
    if str(dev).startswith("cuda"):
        torch.cuda.synchronize()


def run_condition(name, src, R, model, labels, cfg, dev, span, seed, say):
    from discosim.core.timing import TimingModel
    from gestureEdge.live_tokens import TokenRecognizer
    block, effect = CONDITIONS[name]
    tm = TimingModel({**block, "seed": seed})
    sch = tm.stack([(n, src.fps) for n in src.names], src.duration, trial=0)
    events = []; dropped = {n: 0 for n in src.names}; delivered = {n: 0 for n in src.names}
    for si, n in enumerate(src.names):
        if effect == ("missing", si):
            continue
        s = sch[n]
        for i in range(len(s["k"])):
            if not s["kept"][i]:
                dropped[n] += 1; continue
            events.append((float(s["t_host"][i]), si, float(s["t_capture"][i]))); delivered[n] += 1
    events.sort()
    junk = {}
    if effect and effect[0] == "junk":
        junk[effect[1]] = junk_sequence(delivered[src.names[effect[1]]], seed + 17)
    used = Counter()
    rec = TokenRecognizer(model, labels, frame_rate=src.fps, span_s=span, device=str(dev), cfg=cfg)
    infer = []; push_ms = []; fwd_ms = []; pred_ms = []; sim_ms = []
    t_wall = time.perf_counter(); renders0 = sum(len(v) for v in R.radar_ms.values())
    for t_host, si, t_cap in events:
        a = time.perf_counter()
        if si in junk:
            m = junk[si][used[si]]
        else:
            m = R.map(src.names[si], t_cap)
        used[si] += 1
        b = time.perf_counter(); rec.push(si, t_host, m); sync_dev(dev); c = time.perf_counter()
        out = rec.predict(); sync_dev(dev); d = time.perf_counter()
        sim_ms.append((b - a) * 1e3); push_ms.append((c - b) * 1e3)
        if out is None:
            continue
        pred_ms.append((d - c) * 1e3); fwd_ms.append(out["ms"])
        infer.append({"t": t_host, "sensor": si, "raw": out["label"], "conf": out["conf"], "stable": out["stable"],
                      "probs": [round(float(p), 4) for p in out["probs"]], "reliance": out["reliance"],
                      "track_weight": out["track_weight"], "track_share": out.get("track_share"), "tokens": out["tokens"],
                      "per_sensor": out["per_sensor"]})
    wall = time.perf_counter() - t_wall
    g = SB.score(src, types.SimpleNamespace(infer=infer, dsp=[]), span, labels)
    for k in ("dsp_take_acc", "dsp_first_correct_s", "dsp_idle_false_pos_rate", "dsp_idle_frames", "confusion_dsp"):
        g.pop(k, None)
    for t in g["take_list"]:
        for k in ("dsp_pred", "dsp_ok", "dsp_first_correct_s"):
            t.pop(k, None)
    for c in g["per_class"].values():
        c.pop("dsp_acc", None)
    idle = g.get("net_pred_on_idle_windows") or {}
    n_idle = sum(idle.values())
    idle_lab = next((l for l in labels if SB.norm(l) == "idle"), None)
    g["net_idle_false_pos_rate"] = round(1 - idle.get(idle_lab, 0) / n_idle, 3) if n_idle and idle_lab else None
    tl = {}
    for si, n in enumerate(src.names):
        s = sch[n]; lat = (s["t_host"] - s["t_capture"]) * 1e3
        tl[n] = {"preset": getattr(s["spec"], "preset", None), "clock": s["spec"].clock, "rate_hz": round(float(s["rate_hz"]), 4),
                 "drift_ppm": round(s["drift_ppm"], 1), "offset_ms": round(s["offset_s"] * 1e3, 2), "frames": int(len(s["k"])),
                 "dropped": dropped[n], "delivered": 0 if effect == ("missing", si) else delivered[n],
                 "latency_ms": SB.stats(lat[s["kept"]]) if len(lat) else {"n": 0}}
    if all(len(sch[n]["k"]) for n in src.names):
        a, b = sch[src.names[0]]["t_capture"], sch[src.names[1]]["t_capture"]
        tl["radar2_minus_radar1_capture_ms"] = SB.stats([(b[np.abs(b - x).argmin()] - x) * 1e3 for x in a])
    rep = {"condition": name, "timing_block": block, "effect": effect, "events": len(events), "predictions": len(infer),
           "gesture": g, "timing": tl,
           "reliance_mean": [round(float(np.mean([r["reliance"][i] for r in infer])), 3) for i in (0, 1)] if infer else None,
           "track_share_mean": round(float(np.mean([r["track_share"] for r in infer if r["track_share"] is not None])), 3)
           if infer and any(r["track_share"] is not None for r in infer) else None,
           "tokens_per_window": SB.stats([r["tokens"] for r in infer]),
           "ms": {"push_encode_track": SB.stats(push_ms), "forward": SB.stats(fwd_ms), "predict_wall": SB.stats(pred_ms),
                  "frame_fetch_or_render": SB.stats(sim_ms)},
           "new_renders": sum(len(v) for v in R.radar_ms.values()) - renders0, "wall_s": round(wall, 1),
           "real_ref": {"condition": REAL_REF_NAME.get(name), "acc": REAL_REF.get(name)}}
    say(f"[tokens] {name:16s} take acc {g['net_take_acc']} ({g['takes']} takes), idle FP {g['net_idle_false_pos_rate']}, "
        f"forward p50 {rep['ms']['forward'].get('p50')} ms, {rep['new_renders']} new renders, {wall:.0f} s")
    return rep, infer


def model_profile(model, labels, cfg, dev, fps, span, iters, torch_profile=None):
    """Isolated latency + MACs of the two parts the live loop runs: encode_frames (per arrival) and forward_features
    (per prediction, full window: span x fps x 2 tokens)."""
    import torch
    from gestureEdge.live_tokens import TokenRecognizer
    rec = TokenRecognizer(model, labels, frame_rate=fps, span_s=span, device=str(dev), cfg=cfg)
    g = np.random.default_rng(0); n = int(round(span * fps))
    for k in range(n):
        for s in (0, 1):
            rec.push(s, k / fps + 0.01 * s, g.random((3, 32, 32), dtype=np.float32))
    cap = {}
    orig = model.forward_features
    def grab(*a, **kw):
        cap["a"], cap["kw"] = a, kw; return orig(*a, **kw)
    model.forward_features = grab
    try:
        rec.predict()
    finally:
        model.forward_features = orig
    frame = torch.from_numpy(g.random((1, 3, 32, 32), dtype=np.float32)).to(dev)
    def enc():
        with torch.no_grad():
            model.encode_frames(frame)
        sync_dev(dev)
    def fwd():
        with torch.no_grad():
            model.forward_features(*cap["a"], **cap["kw"])
        sync_dev(dev)
    out = {"tokens_in_window": int(cap["a"][0].shape[1]) if cap else None, "params": int(sum(p.numel() for p in model.parameters())),
           "params_mb": round(sum(p.numel() * p.element_size() for p in model.parameters()) / 2 ** 20, 2), "device": str(dev),
           "torch": torch.__version__, "threads": torch.get_num_threads(), "track_dim": int(getattr(model, "track_dim", 0))}
    for nm, fn in (("encode_frame", enc), ("forward_window", fwd)):
        for _ in range(5):
            fn()
        ts = []
        for _ in range(iters):
            a = time.perf_counter(); fn(); ts.append((time.perf_counter() - a) * 1e3)
        st = SB.stats(ts)
        out[nm] = {"latency_ms": st, "compute": SB.compute_profile(model, fn, st.get("p50"))}
    if torch_profile:
        from torch.profiler import ProfilerActivity, profile
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if str(dev).startswith("cuda") else [])
        with profile(activities=acts, profile_memory=True) as prof:
            for _ in range(10):
                fwd(); enc()
        Path(torch_profile).write_text(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=30))
    return out


# ------------------------------------------------------------------------------------------------------------ report
def plots(od, rep, infers, src, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conds = list(rep["conditions"])
    acc = [rep["conditions"][c]["gesture"]["net_take_acc"] or 0 for c in conds]
    ref = [REAL_REF.get(c) for c in conds]
    fig, ax = plt.subplots(figsize=(10, 3.6)); x = np.arange(len(conds))
    ax.bar(x - 0.2, acc, 0.4, label="DiscoSim (this run)", color="C0")
    ax.bar(x + 0.2, [r or 0 for r in ref], 0.4, label="real BGT clips, 5-fold (training report)", color="0.7")
    for i, v in enumerate(acc):
        ax.text(i - 0.2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(conds, rotation=20, fontsize=8); ax.set_ylim(0, 1.08); ax.set_ylabel("take accuracy")
    ax.set_title("hybrid token model: gesture take accuracy per timing / sensor condition"); ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(od / "accuracy.png", dpi=90); plt.close(fig)

    classes = list(labels); idx = {SB.norm(c): i for i, c in enumerate(classes)}
    idle_i = idx.get("idle", len(classes))
    def y(l):
        return idx.get(SB.norm(l), idx.get(SB.norm(l).replace("palm ", ""), idx.get("palm " + SB.norm(l), idle_i)))
    show = [c for c in ("sync", "stress", "radar1_junk") if c in infers] or conds[:3]
    fig, axs = plt.subplots(len(show), 1, figsize=(14, 2.6 * len(show)), sharex=True, squeeze=False)
    ts = np.arange(0, src.duration, 0.05)
    for ax, c in zip(axs[:, 0], show):
        ax.step(ts, [y(src.label_at(t)) for t in ts], where="post", c="k", lw=2, label="ground truth")
        for tk in src.takes:
            ax.axvspan(tk.s0, tk.s1, color="0.9", zorder=0)
        inf = infers[c]
        ax.plot([r["t"] for r in inf], [y(r["raw"]) + 0.12 for r in inf], "C0.", ms=2.5, label="token model")
        ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=7)
        ax.set_title(f"{c}: take acc {rep['conditions'][c]['gesture']['net_take_acc']}", fontsize=9)
    axs[0, 0].legend(fontsize=7, loc="upper right"); axs[-1, 0].set_xlabel("simulated time (s)")
    fig.tight_layout(); fig.savefig(od / "timeline.png", dpi=90); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.2))
    p50 = [rep["conditions"][c]["ms"]["forward"].get("p50") or 0 for c in conds]
    p95 = [rep["conditions"][c]["ms"]["forward"].get("p95") or 0 for c in conds]
    axs[0].bar(x - 0.2, p50, 0.4, label="p50"); axs[0].bar(x + 0.2, p95, 0.4, label="p95")
    axs[0].set_xticks(x); axs[0].set_xticklabels(conds, rotation=30, fontsize=7); axs[0].set_ylabel("forward ms (window)"); axs[0].legend(fontsize=7)
    sm = rep["simulator"]
    parts = {"body": sm["body_ms"].get("mean") or 0}
    for n in src.names:
        parts[f"{n} synth"] = sm["radar_ms"][n].get("mean") or 0; parts[f"{n} DSP"] = sm["dsp_ms"][n].get("mean") or 0
    mp = rep.get("model") or {}
    parts["encode"] = (mp.get("encode_frame") or {}).get("latency_ms", {}).get("p50") or 0
    parts["forward"] = (mp.get("forward_window") or {}).get("latency_ms", {}).get("p50") or 0
    axs[1].barh(list(parts), list(parts.values()), color=["C2"] + ["C1", "C4"] * len(src.names) + ["C0", "C3"])
    axs[1].set_xlabel("ms per call (mean / p50)"); axs[1].set_title("where the time goes", fontsize=9)
    fig.tight_layout(); fig.savefig(od / "latency.png", dpi=90); plt.close(fig)

    tc = [c for c in ("bench_pair", "independent_usb", "stress") if c in rep["conditions"]]
    if tc:
        fig, ax = plt.subplots(figsize=(8, 3))
        for i, c in enumerate(tc):
            inf = infers[c]
            ax.plot([r["t"] for r in inf], [r["reliance"][0] for r in inf], lw=0.7, label=f"{c}: radar1 reliance")
        ax.set_ylim(0, 1); ax.set_xlabel("simulated time (s)"); ax.set_ylabel("reliance on radar1"); ax.legend(fontsize=7)
        ax.set_title("sensor reliance (0.5 = both radars used equally)", fontsize=9)
        fig.tight_layout(); fig.savefig(od / "timing.png", dpi=90); plt.close(fig)


def markdown(rep):
    L = [f"# Token model on DiscoSim: {rep['status'].upper()}", "",
         f"run {rep['run_id']}, checkpoint `{rep['args']['checkpoint']}`, device {rep['args']['device']}, "
         f"{rep.get('sim', {}).get('bench_s')} s simulated, {rep.get('sim', {}).get('takes')} takes, total wall {rep.get('total_wall_s')} s", ""]
    if rep.get("error"):
        L += [f"**error** at {rep['error']['stage']}: {rep['error']['type']}: {rep['error']['message']}", ""]
    C = rep.get("conditions") or {}
    if C:
        L += ["| condition | take acc | real-clip ref | idle FP | first correct p50 (s) | reliance r1/r2 | forward p50 / p95 ms | push p50 ms | dropped r1/r2 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for c, r in C.items():
            g = r["gesture"]; t = r["timing"]; n1, n2 = list(t)[:2]
            ref = r["real_ref"]
            L.append(f"| {c} | {g['net_take_acc']} | {ref['acc']} ({ref['condition']}) | {g.get('net_idle_false_pos_rate')} | "
                     f"{g['net_first_correct_s'].get('p50')} | {r['reliance_mean']} | {r['ms']['forward'].get('p50')} / {r['ms']['forward'].get('p95')} | "
                     f"{r['ms']['push_encode_track'].get('p50')} | {t[n1]['dropped']}/{t[n2]['dropped']} |")
        L += ["", "Per class (take accuracy):", ""]
        cls = sorted({k for r in C.values() for k in r["gesture"]["per_class"]})
        L += ["| condition | " + " | ".join(cls) + " |", "| --- |" + " --- |" * len(cls)]
        for c, r in C.items():
            L.append(f"| {c} | " + " | ".join(str(r["gesture"]["per_class"].get(k, {}).get("net_acc", "")) for k in cls) + " |")
        L += ["", "Timing as scheduled by DiscoSim (`discosim.core.timing.TimingModel`):", "",
              "| condition | radar | preset / clock | drift ppm | latency p50 / p95 / max ms | r2-r1 capture p50 ms |", "| --- | --- | --- | --- | --- | --- |"]
        for c, r in C.items():
            for n, v in r["timing"].items():
                if not isinstance(v, dict) or "clock" not in v:
                    continue
                d = r["timing"].get("radar2_minus_radar1_capture_ms", {})
                la = v["latency_ms"]
                L.append(f"| {c} | {n} | {v['preset']} / {v['clock']} | {v['drift_ppm']} | {la.get('p50')} / {la.get('p95')} / {la.get('max')} | {d.get('p50')} |")
    M = rep.get("model")
    if M:
        L += ["", "## Model", "", f"params {M['params']:,} ({M['params_mb']} MB), track_dim {M['track_dim']}, torch {M['torch']}, "
              f"{M['threads']} threads, window {M['tokens_in_window']} tokens", ""]
        for nm in ("encode_frame", "forward_window"):
            v = M[nm]; c = v["compute"]
            L.append(f"* {nm}: p50 {v['latency_ms'].get('p50')} ms, p95 {v['latency_ms'].get('p95')} ms; "
                     + (f"{c['mmacs']} MMAC = {c['gflops']} GFLOP, {c['achieved_gflops_per_s']} GFLOP/s achieved"
                        if "mmacs" in c else f"MACs: {c.get('error')}"))
    S = rep.get("simulator")
    if S:
        L += ["", "## Simulator", "", f"renders {S['renders']}, cache hits {S['cache_hits']}; body {S['body_ms'].get('mean')} ms, "
              f"radar synth + DSP per map {S['radar_plus_dsp_ms_per_map'].get('mean')} ms (p95 {S['radar_plus_dsp_ms_per_map'].get('p95')})",
              f"real-time factor for one radar pair: {S.get('rtf_pair')} (sim s per wall s, 1.0 = live at {rep.get('sim', {}).get('fps')} Hz)"]
    R = rep.get("resources") or {}
    if R:
        L += ["", f"process RSS max {R.get('rss_mb', {}).get('max')} MB, CPU mean {R.get('cpu_proc_pct', {}).get('mean')} %"
              + (f", GPU peak {R['gpu_peak_mb']['max']} MB" if R.get("gpu_peak_mb") else "")]
    L += ["", "Take accuracy: majority of the token model's predictions over windows (t - span, t] covering >= 80 % of the stroke "
          "(sim_bench.score). Real-clip reference = the training report's closest stress test on recorded BGT clips (not the same data)."]
    return "\n".join(L) + "\n"


def index_html(od, rep):
    import html
    imgs = [p for p in ("accuracy.png", "timeline.png", "latency.png", "timing.png") if (od / p).is_file()]
    md = html.escape(markdown(rep))
    body = "".join(f'<p><img src="{p}" style="max-width:100%"></p>' for p in imgs)
    (od / "index.html").write_text(f"<!doctype html><meta charset=utf-8><title>token bench {rep['run_id']}</title>"
                                   f"<body style='font-family:system-ui;max-width:1100px;margin:auto'>{body}<pre style='white-space:pre-wrap'>{md}</pre>",
                                   encoding="utf-8")


# -------------------------------------------------------------------------------------------------------------- main
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--minutes", type=float, default=float(os.environ.get("SIM_BENCH_MINUTES", 2)))
    ap.add_argument("--conditions", default=",".join(CONDITIONS), help="comma list of " + ", ".join(CONDITIONS))
    ap.add_argument("--token-checkpoint", dest="checkpoint", default=os.environ.get("GE_TOKEN_CHECKPOINT", DEFAULT_CKPT), help="relative to the gestureEdge root")
    ap.add_argument("--span", type=float, default=None, help="seconds of token history (default: from the checkpoint, else 4)")
    ap.add_argument("--device", default=os.environ.get("SIM_BENCH_DEVICE", "auto"))
    ap.add_argument("--gestureedge-root", default=None); ap.add_argument("--discosim-root", default=None)
    ap.add_argument("--preset", default="configs/presets/gesture_table_colocated.yaml"); ap.add_argument("--profile", default="bgt60tr13c_gesture")
    ap.add_argument("--classes", default="Push,Pull,Hold"); ap.add_argument("--protocol", default="sweep", choices=["sweep", "stroke"])
    ap.add_argument("--character", default=None); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--micro-iters", type=int, default=100); ap.add_argument("--torch-profile", action="store_true")
    ap.add_argument("--no-cprofile", action="store_true")
    ap.add_argument("--min-acc", type=float, default=None, help="gate: take accuracy in the bench_pair condition")
    ap.add_argument("--out", default=os.environ.get("SIM_BENCH_OUT", str(Path(sys.executable).parent / "sim_bench_out") if SB.FROZEN else "sim_bench_out"))
    return ap


def main(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)
    conds = [c for c in a.conditions.split(",") if c]
    bad = [c for c in conds if c not in CONDITIONS]
    if bad:
        ap.error(f"unknown condition(s) {bad}; have {list(CONDITIONS)}")

    run_id = time.strftime("tokens_%Y%m%d_%H%M%S"); base = Path(a.out) / "tokens"; od = base / run_id; od.mkdir(parents=True, exist_ok=True)
    log = open(od / "bench.log", "w", encoding="utf-8")
    def say(*x):
        s = " ".join(str(v) for v in x); print(s, flush=True); log.write(s + "\n"); log.flush()
    rep = {"status": "pass", "stage": "boot", "run_id": run_id, "args": vars(a), "error": None, "gates": [],
           "env": {"python": sys.version.split()[0], "os": platform.platform(), "cpu": platform.processor(), "cpu_count": os.cpu_count(),
                   "commit": os.environ.get("CI_COMMIT_SHORT_SHA")}}
    t_all = time.time(); sampler = SB.ResourceSampler(); sampler.start(); infers = {}; src = None; labels = []
    prof = None if a.no_cprofile else cProfile.Profile()
    try:
        ge_root = SB.find_ge_root(a.gestureedge_root); ds_root = SB.find_ds_root(a.discosim_root, ge_root)
        rep["roots"] = {"gestureedge": str(ge_root), "discosim": str(ds_root)}; say("roots", rep["roots"])
        if not SB.FROZEN and not (ds_root / "discosim" / "__init__.py").is_file():
            raise SB.Skip(f"DiscoSim not found at {ds_root}")
        try:
            import torch
        except ImportError as ex:
            raise SB.Skip(f"torch missing ({ex})") from ex
        for p in (str(ge_root),):
            if p not in sys.path:
                sys.path.insert(0, p)
        ckpt = Path(a.checkpoint); ckpt = ckpt if ckpt.is_absolute() else ge_root / ckpt
        if not ckpt.is_file():
            raise SB.Skip(f"token checkpoint not found: {ckpt}")
        if a.device == "auto":
            a.device = "cuda" if torch.cuda.is_available() else "cpu"
        rep["env"].update(torch=torch.__version__, cuda=torch.cuda.is_available(),
                          gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
        from gestureEdge.token_model import load_token_ckpt
        rep["stage"] = "model"
        model, labels, cfg = load_token_ckpt(ckpt, a.device)
        span = float(a.span or cfg.get("span_s") or 4.0)
        rep["model_info"] = {"labels": labels, "span_s": span, "config": {k: v for k, v in cfg.items() if isinstance(v, (int, float, str, bool))}}
        say(f"[tokens] {ckpt.name}: labels {labels}, span {span} s, device {a.device}")

        rep["stage"] = "preset"
        src = SimRadarSource(ds_root, a.preset, a.profile, [c for c in a.classes.split(",") if c], a.minutes, a.seed, a.protocol,
                             2, a.character, log=say)
        import discosim
        rep["sim"] = {**src.info, "discosim": getattr(discosim, "__version__", None)}
        R = Renderer(src)

        rep["stage"] = "model profile"
        rep["model"] = model_profile(model, labels, cfg, a.device, src.fps, span, a.micro_iters,
                                     od / "profile_torch.txt" if a.torch_profile else None)
        mp = rep["model"]
        say(f"[tokens] encode p50 {mp['encode_frame']['latency_ms'].get('p50')} ms, forward p50 {mp['forward_window']['latency_ms'].get('p50')} ms, "
            f"MMAC encode {mp['encode_frame']['compute'].get('mmacs')} / forward {mp['forward_window']['compute'].get('mmacs')}")

        rep["conditions"] = {}
        for c in conds:
            rep["stage"] = f"condition {c}"
            if prof is not None:
                prof.enable()
            try:
                r, inf = run_condition(c, src, R, model, labels, cfg, a.device, span, a.seed, say)
            finally:
                if prof is not None:
                    prof.disable()
            rep["conditions"][c] = r; infers[c] = inf
        rep["simulator"] = R.summary()
        pm = rep["simulator"]["both_radars_ms"].get("mean")
        body = rep["simulator"]["body_ms"].get("mean") or 0
        rep["simulator"]["rtf_pair"] = round((1e3 / src.fps) / (pm + body), 2) if pm else None
        if a.min_acc is not None and "bench_pair" in rep["conditions"]:
            v = rep["conditions"]["bench_pair"]["gesture"]["net_take_acc"]; ok = v is not None and v >= a.min_acc
            rep["gates"].append({"name": "bench_pair take acc", "value": v, "limit": a.min_acc, "ok": ok})
            if not ok:
                rep["status"] = "fail"
        rep["stage"] = "done"
    except SB.Skip as ex:
        rep.update(status="skip", error={"type": "Skip", "message": str(ex), "stage": rep["stage"], "traceback": ""}); say(f"SKIP: {ex}")
    except Exception as ex:
        rep.update(status="fail", error={"type": type(ex).__name__, "message": str(ex), "stage": rep["stage"], "traceback": traceback.format_exc()})
        say(traceback.format_exc())
    sampler.stop(); rep["resources"] = sampler.summary(); rep["total_wall_s"] = round(time.time() - t_all, 1)
    if prof is not None and rep.get("conditions"):
        s = io.StringIO(); pstats.Stats(prof, stream=s).sort_stats("cumulative").print_stats(40)
        (od / "profile_cprofile.txt").write_text(s.getvalue())
        rep["cprofile_buckets"] = SB.prof_buckets(prof) if hasattr(SB, "prof_buckets") else None
    for c, inf in infers.items():
        with open(od / f"predictions_{c}.csv", "w", encoding="utf-8") as f:
            f.write("t_host,sensor,gt,pred,conf,stable,rel1,rel2,tokens," + ",".join(f"p_{l}" for l in labels) + "\n")
            for r in inf:
                f.write(f"{r['t']:.3f},{r['sensor']},{src.label_at(r['t'])},{r['raw']},{r['conf']:.3f},{int(r['stable'])},"
                        f"{r['reliance'][0]:.3f},{r['reliance'][1]:.3f},{r['tokens']}," + ",".join(str(p) for p in r["probs"]) + "\n")
    for c in (rep.get("conditions") or {}).values():
        c["gesture"]["take_list"] = c["gesture"]["take_list"][:200]
    (od / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    try:
        if rep.get("conditions"):
            plots(od, rep, infers, src, labels)
    except Exception as ex:
        rep.setdefault("notes", []).append(f"plots skipped: {type(ex).__name__}: {ex}")
    (od / "report.md").write_text(markdown(rep), encoding="utf-8")
    index_html(od, rep)
    say(f"TOKEN BENCH {rep['status'].upper()} -> {od}"); log.close()
    try:
        import shutil
        latest = base / "latest"; shutil.rmtree(latest, ignore_errors=True); shutil.copytree(od, latest)
    except Exception:
        pass
    return {"pass": 0, "fail": 1, "skip": 2}[rep["status"]]


if __name__ == "__main__":
    sys.exit(main())
