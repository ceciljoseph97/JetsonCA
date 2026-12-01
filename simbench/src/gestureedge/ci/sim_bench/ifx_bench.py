"""Infineon proof-of-concept benchmark: the 60 GHz gesture models on fresh DiscoSim takes.

Two kinds of model, both on radar1 raw IF (100 frames x 3 RX x 32 chirps x 64 samples, 33.3 Hz, raw_mti input):

  sim-pretrained  CNN and TCN trained on the simulated Infineon set only (IFX_60GHz_poc_v4, 5 seeds each; these are the
                  pretraining weights of the 0.95-vs-0.81 unseen-room result). On fresh takes (new seeds: new placement,
                  tempo, stroke) they show whether DiscoSim still produces the data the models learned: a regression check
                  for the simulator and the radar chain. Reference: simulated-only models on held-out simulated characters
                  scored macro-F1 0.93 (CNN) / 0.95 (TCN) (ifx_poc_models_v5). The 48-character set of the GPU PC is not
                  on every machine, so the default characters (6, gender-balanced, seeded) may include training characters;
                  pass --characters to pin a list.
  judge           CNN + TCN trained on REAL recordings only (TorchScript, the same file ifx_calibrate --judge uses).
                  Its accuracy on simulated takes is the realism score: how real the simulated gestures look to a
                  model that has only seen the real data set. Reference at export: sim-test F1 0.33 (CNN) / 0.27 (TCN).

Takes are made in-process exactly like discosim.tools.ifx_clips (same take sampler, scene ifx_meeting_room, radar
preset bgt60tr13c_ifx_gesture, synced clock) but only radar1 is rendered, with new seeds.

    python ci/sim_bench/sim_bench.py --bench ifx --takes-per-class 6
    python ci/sim_bench/ifx_bench.py --takes-per-class 2 --device cuda

Output: <out>/ifx/<run>/ report.json, report.md, index.html, confusion.png, latency.png, takes.png, profile_*.txt;
full copy in <out>/ifx/latest.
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
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sim_bench as SB  # noqa: E402

CLASSES = ["Push", "SwipeLeft", "SwipeRight", "SwipeUp", "SwipeDown"]
ART = "artifacts/ifx_poc"
DEFAULT_SEED0 = 500_000            # take seeds far from the data set's (ifx_clips seed_of: 0 .. 1e6, seed0 0)
REF = {"sim_pretrained_cnn": {"sim_test_f1": 0.933, "real_test_f1": 0.656,
                              "note": "100 % simulated (v4 data, 3 seeds): held-out simulated characters 0.933, real people u2 + u8 0.656"},
       "sim_pretrained_tcn": {"sim_test_f1": 0.952, "real_test_f1": 0.621,
                              "note": "100 % simulated: held-out simulated characters 0.952, real people u2 + u8 0.621"},
       "judge": {"sim_test_f1": {"cnn": 0.331, "tcn": 0.274}, "real_test_f1": {"cnn": 0.997, "tcn": 0.928},
                 "note": "real-only models at export (judge.json), simulated test characters of IFX_60GHz_poc_v4"}}


def make_model(kind, ncls=5, feat=128):
    """= Crossattention gestureEdge/simreal/ifx_poc_models.make_model (the architecture the weights were trained with)"""
    import torch
    import torch.nn as nn

    class TCNBlock(nn.Module):
        def __init__(s, ch, d):
            super().__init__()
            s.net = nn.Sequential(nn.Conv1d(ch, ch, 3, padding=d, dilation=d), nn.BatchNorm1d(ch), nn.ReLU(inplace=True), nn.Dropout(0.2),
                                  nn.Conv1d(ch, ch, 3, padding=d, dilation=d), nn.BatchNorm1d(ch), nn.ReLU(inplace=True), nn.Dropout(0.2))

        def forward(s, x):
            return x + s.net(x)

    class Pool4(nn.Module):
        def forward(s, x):
            b, c, h, w = x.shape
            return x.reshape(b, c, 4, h // 4, 4, w // 4).mean((3, 5))

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            blk = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.MaxPool2d(2)]  # noqa: E731
            s.enc = nn.Sequential(*blk(3, 32), *blk(32, 64), *blk(64, 128), Pool4(), nn.Flatten(),
                                  nn.Linear(128 * 16, feat), nn.ReLU(inplace=True), nn.Dropout(0.3))
            s.kind = kind
            if kind == "lstm":
                s.temporal = nn.LSTM(feat, feat, batch_first=True)
            elif kind == "tcn":
                s.temporal = nn.Sequential(*[TCNBlock(feat, d) for d in (1, 2, 4, 8)])
            s.head = nn.Sequential(nn.Linear(2 * feat, feat), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(feat, ncls))

        def forward(s, x):
            b, t = x.shape[:2]
            f = s.enc(x.reshape(b * t, *x.shape[2:])).reshape(b, t, -1)
            if s.kind == "cnn":
                z = torch.cat([f.mean(1), f.max(1).values], 1)
            else:
                h = s.temporal(f)[0] if s.kind == "lstm" else s.temporal(f.transpose(1, 2)).transpose(1, 2)
                z = torch.cat([h.mean(1), h.max(1).values], 1)
            return s.head(z)
    return Net()


def raw_mti(x):
    """= ifx_poc_models._load_x for simulated raw, rep raw_mti: per-chirp DC, slow-time mean, clip std; 100 frames"""
    x = np.asarray(x, np.float32)
    x = x - x.mean(axis=-1, keepdims=True)
    x = x - x.mean(axis=-2, keepdims=True)
    x = x / (x.std() + 1e-6)
    if len(x) < 100:
        x = np.concatenate([x, np.repeat(x[-1:], 100 - len(x), 0)], 0)
    return x[:100]


def test_characters(n_test=6, seed=0):
    from discosim.avatar import characters as chs
    from discosim.core import features
    names = sorted(c["name"] for c in chs.available())
    ok = features.allowed("characters")
    names = [n for n in names if n.startswith("rb_") and (ok is None or n in ok)]
    rng = np.random.default_rng(seed)
    fem = sorted(g for g in names if "female" in g); mal = sorted(g for g in names if "female" not in g)
    rng.shuffle(fem); rng.shuffle(mal); h = n_test // 2
    return sorted(fem[:h] + mal[:n_test - h]), names


class TakeMaker:
    """ifx_clips.run_take (sync clock), radar1 only, with per-stage timing"""

    def __init__(self, say):
        from discosim.tools import ifx_clips as IC
        self.IC = IC; self.eng = None; self.cur = None; self.say = say
        self.body_ms, self.radar_ms, self.setup_s, self.take_s, self.dsp_ms = [], [], [], [], []

    def take(self, gesture, character, seed):
        from discosim.ifx.dataset import RADAR
        from discosim.ifx.process import Processor
        IC = self.IC; t0 = time.perf_counter()
        if self.eng is None:
            self.eng = IC.make_engine(character)
        elif character != self.cur:
            IC.close_renderers(self.eng); self.eng.set_character(character, rescenario=False)
        self.cur = character
        tk, src = IC._take_setup(self.eng, gesture, character, seed)
        self.setup_s.append(time.perf_counter() - t0)
        r = self.eng.cfg.radars[0]; n = RADAR["frames"]; f = r.frame_rate_hz
        proc = Processor(r.num_chirps, r.num_samples, len(r.rx_layout))
        raws, rd = [], []
        for k in range(n):
            a = time.perf_counter(); v, dv = self.eng.body(float(k / f), True); b = time.perf_counter()
            raw, _ = self.eng.radars["radar1"].frame(v, dv); c = time.perf_counter()
            rd.append(proc.frame(raw)); d = time.perf_counter()
            raws.append(raw.astype(np.float32))
            self.body_ms.append((b - a) * 1e3); self.radar_ms.append((c - b) * 1e3); self.dsp_ms.append((d - c) * 1e3)
        self.take_s.append(time.perf_counter() - t0)
        from discosim.ifx import takes
        si = takes.stroke_interval(tk)
        return {"raw": np.stack(raws), "rd": np.stack(rd).astype(np.float32), "label": CLASSES.index(gesture), "gesture": gesture,
                "character": character, "seed": seed, "stroke_s": [float(si[0]), float(si[1])] if si else None,
                "take": {k: v for k, v in tk.items() if isinstance(v, (int, float, str))}}


def metrics(y, p, n=5):
    cm = np.zeros((n, n), int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    f1 = []
    for c in range(n):
        tp = cm[c, c]; fp = cm[:, c].sum() - tp; fn = cm[c].sum() - tp
        f1.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    present = [c for c in range(n) if cm[c].sum()]
    return {"acc": round(float(np.trace(cm) / max(cm.sum(), 1)), 3),
            "macro_f1": round(float(np.mean([f1[c] for c in present])) if present else 0.0, 3),
            "f1": {CLASSES[c]: round(float(f1[c]), 3) for c in range(n)},
            "recall": {CLASSES[c]: round(float(cm[c, c] / cm[c].sum()), 3) if cm[c].sum() else None for c in range(n)},
            "confusion": cm.tolist()}


def latency(fn, iters, sync):
    for _ in range(3):
        fn(); sync()
    ts = []
    for _ in range(iters):
        a = time.perf_counter(); fn(); sync(); ts.append((time.perf_counter() - a) * 1e3)
    return SB.stats(ts)


def load_models(root, dev, seeds, kinds, say):
    import torch
    models = {}
    for kind in kinds:
        for s in seeds:
            f = root / ART / "pretrain" / f"sync_raw_mti_{kind}_s{s}.pt"
            if not f.is_file():
                say(f"[ifx] missing {f}"); continue
            m = make_model(kind).to(dev)
            m.load_state_dict(torch.load(f, map_location=dev)); m.eval()
            models.setdefault(kind, []).append((s, m))
    judge = None
    jf = root / ART / "judge" / "judge.pt"
    if jf.is_file():
        judge = torch.jit.load(str(jf), map_location="cpu").eval()
        try:
            judge = judge.to(dev)
        except Exception:
            pass
    return models, judge


def evaluate(models, judge, X, Xraw, y, dev, batch):
    import torch
    out = {}
    def run(fn, data):
        P = []
        with torch.no_grad():
            for i in range(0, len(data), batch):
                xb = torch.from_numpy(np.ascontiguousarray(data[i:i + batch])).to(dev)
                P.append(torch.softmax(fn(xb).float(), -1).cpu().numpy())
        return np.concatenate(P, 0)
    for kind, lst in models.items():
        probs = []; per_seed = []
        for s, m in lst:
            p = run(m, X); probs.append(p)
            per_seed.append({"seed": s, **{k: v for k, v in metrics(y, p.argmax(1)).items() if k in ("acc", "macro_f1")}})
        pm = np.mean(probs, 0)
        f1s = [r["macro_f1"] for r in per_seed]
        out[f"sim_pretrained_{kind}"] = {"ensemble": metrics(y, pm.argmax(1)), "per_seed": per_seed,
                                         "macro_f1_mean": round(float(np.mean(f1s)), 3), "macro_f1_sd": round(float(np.std(f1s)), 3),
                                         "p_true_mean": round(float(np.mean(pm[np.arange(len(y)), y])), 3), "pred": pm.argmax(1).tolist()}
    if judge is not None:
        p = run(lambda xb: judge(xb), Xraw)     # the judge normalises raw IF itself (log-probabilities)
        out["judge"] = {"ensemble": metrics(y, p.argmax(1)), "p_true_mean": round(float(np.mean(p[np.arange(len(y)), y])), 3),
                        "pred": p.argmax(1).tolist()}
    return out


def profile_models(models, judge, dev, iters, torch_profile=None):
    import torch
    cuda = str(dev).startswith("cuda")
    def sync():
        if cuda:
            torch.cuda.synchronize()
    x = torch.randn(1, 100, 3, 32, 64, device=dev)
    out = {}
    for kind, lst in models.items():
        m = lst[0][1]
        def fwd(m=m):
            with torch.no_grad():
                m(x)
        st = latency(fwd, iters, sync)
        out[kind] = {"params": int(sum(p.numel() for p in m.parameters())), "latency_ms_batch1": st,
                     "compute": SB.compute_profile(m, fwd, st.get("p50"))}
    if judge is not None:
        def jf():
            with torch.no_grad():
                judge(x)
        st = latency(jf, iters, sync)
        out["judge"] = {"params": int(sum(p.numel() for p in judge.parameters())), "latency_ms_batch1": st,
                        "note": "TorchScript CNN + TCN ensemble (MACs = sum of the two sim-pretrained architectures)"}
        mm = [out[k]["compute"].get("mmacs") for k in ("cnn", "tcn") if k in out]
        if len(mm) == 2 and all(mm):
            out["judge"]["mmacs_est"] = round(sum(mm), 1)
    if torch_profile and models:
        from torch.profiler import ProfilerActivity, profile
        m = next(iter(models.values()))[0][1]
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
        with profile(activities=acts, profile_memory=True) as prof:
            with torch.no_grad():
                for _ in range(10):
                    m(x)
        Path(torch_profile).write_text(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=30))
    return out


# ------------------------------------------------------------------------------------------------------------ report
def plots(od, rep, takes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = rep["results"]; keys = list(R)
    fig, axs = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.8), squeeze=False)
    short = ["Push", "Left", "Right", "Up", "Down"]
    for ax, k in zip(axs[0], keys):
        cm = np.asarray(R[k]["ensemble"]["confusion"], float); cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(cmn, vmin=0, vmax=1, cmap="Blues")
        for i in range(5):
            for j in range(5):
                if cm[i, j]:
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8, color="w" if cmn[i, j] > 0.5 else "k")
        ax.set_xticks(range(5)); ax.set_xticklabels(short, fontsize=7); ax.set_yticks(range(5)); ax.set_yticklabels(short, fontsize=7)
        ax.set_xlabel("predicted"); ax.set_title(f"{k}\nmacro-F1 {R[k]['ensemble']['macro_f1']}", fontsize=9)
    axs[0, 0].set_ylabel("simulated gesture")
    fig.tight_layout(); fig.savefig(od / "confusion.png", dpi=90); plt.close(fig)

    M = rep.get("model_profile") or {}; S = rep["simulator"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.2))
    nm = [k for k in M]; v = [M[k]["latency_ms_batch1"].get("p50") or 0 for k in nm]
    axs[0].barh(nm, v, color="C0"); axs[0].set_xlabel("ms per clip (batch 1, p50)"); axs[0].set_title("model latency", fontsize=9)
    for i, k in enumerate(nm):
        mm = (M[k].get("compute") or {}).get("mmacs") or M[k].get("mmacs_est")
        if mm:
            axs[0].text(v[i], i, f" {mm:.0f} MMAC", va="center", fontsize=7)
    parts = {"body / frame": S["body_ms"].get("mean") or 0, "radar synth / frame": S["radar_ms"].get("mean") or 0,
             "DSP / frame": S["dsp_ms"].get("mean") or 0}
    axs[1].barh(list(parts), list(parts.values()), color=["C2", "C1", "C4"]); axs[1].set_xlabel("ms")
    axs[1].set_title(f"simulation: {S['take_s'].get('mean')} s per 3 s take", fontsize=9)
    fig.tight_layout(); fig.savefig(od / "latency.png", dpi=90); plt.close(fig)

    show = []
    for c in range(5):
        t = next((t for t in takes if t["label"] == c), None)
        if t is not None:
            show.append(t)
    if show:
        fig, axs = plt.subplots(2, len(show), figsize=(2.6 * len(show), 4.4), squeeze=False)
        for j, t in enumerate(show):
            rd = t["rd"]                                            # (100, 3, 32, 32): range-Doppler, channel 0
            axs[0, j].imshow(rd[:, 0].max(-1).T, aspect="auto", origin="lower", cmap="magma"); axs[0, j].set_title(t["gesture"], fontsize=9)
            axs[1, j].imshow(rd[:, 0].max(-2).T, aspect="auto", origin="lower", cmap="magma")
            if t["stroke_s"]:
                for ax in axs[:, j]:
                    for s in t["stroke_s"]:
                        ax.axvline(s * 33.33, c="c", lw=0.8)
            axs[1, j].set_xlabel("frame")
        axs[0, 0].set_ylabel("map row (max over cols)"); axs[1, 0].set_ylabel("map col (max over rows)")
        fig.suptitle("simulated takes: radar1 range-Doppler map profiles over the 100 frames (cyan = stroke)", fontsize=9)
        fig.tight_layout(); fig.savefig(od / "takes.png", dpi=90); plt.close(fig)


def markdown(rep):
    L = [f"# Infineon POC models on DiscoSim: {rep['status'].upper()}", "",
         f"run {rep['run_id']}, device {rep['args']['device']}, {rep.get('n_takes')} fresh takes "
         f"({rep['args']['takes_per_class']} per class), characters {rep.get('characters')}, total wall {rep.get('total_wall_s')} s", ""]
    if rep.get("error"):
        L += [f"**error** at {rep['error']['stage']}: {rep['error']['type']}: {rep['error']['message']}", ""]
    R = rep.get("results") or {}
    if R:
        L += ["| model | macro-F1 (ensemble) | per seed mean +- sd | accuracy | p(true) | recall Push / Left / Right / Up / Down | reference |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for k, r in R.items():
            e = r["ensemble"]; rc = " / ".join(str(e["recall"][c]) for c in CLASSES)
            ps = f"{r['macro_f1_mean']} +- {r['macro_f1_sd']} ({len(r['per_seed'])} seeds)" if "per_seed" in r else "-"
            ref = REF.get(k, {})
            rs = (f"sim-test F1 {ref['sim_test_f1']}, real-test F1 {ref['real_test_f1']}" if "real_test_f1" in ref and k != "judge"
                  else f"sim-test F1 CNN {ref['sim_test_f1']['cnn']} / TCN {ref['sim_test_f1']['tcn']} at export" if k == "judge" else "")
            L.append(f"| {k} | {e['macro_f1']} | {ps} | {e['acc']} | {r['p_true_mean']} | {rc} | {rs} |")
        L += ["", "Reading: sim-pretrained on fresh simulated takes = the simulator still makes the data the models learned "
              "(drops here mean DiscoSim's radar chain or take sampler changed). Judge on simulated takes = realism "
              "(how real-looking the simulated gestures are to models trained only on the real recordings; higher is better, real people score 0.93-1.0)."]
    M = rep.get("model_profile")
    if M:
        L += ["", "## Models", "", "| model | params | batch-1 p50 / p95 ms | MMAC per clip | GFLOP/s achieved |", "| --- | --- | --- | --- | --- |"]
        for k, v in M.items():
            c = v.get("compute") or {}
            L.append(f"| {k} | {v['params']:,} | {v['latency_ms_batch1'].get('p50')} / {v['latency_ms_batch1'].get('p95')} | "
                     f"{c.get('mmacs', v.get('mmacs_est', ''))} | {c.get('achieved_gflops_per_s', '')} |")
    S = rep.get("simulator")
    if S:
        L += ["", "## Simulator", "", f"{S['takes']} takes, {S['take_s'].get('mean')} s per 3 s take (p95 {S['take_s'].get('p95')}); per frame: "
              f"body {S['body_ms'].get('mean')} ms, radar synthesis {S['radar_ms'].get('mean')} ms, DSP {S['dsp_ms'].get('mean')} ms; "
              f"take setup {S['setup_s'].get('mean')} s; real-time factor {S.get('rtf')} (sim s per wall s)"]
    Rs = rep.get("resources") or {}
    if Rs:
        L += ["", f"process RSS max {Rs.get('rss_mb', {}).get('max')} MB, CPU mean {Rs.get('cpu_proc_pct', {}).get('mean')} %"
              + (f", GPU peak {Rs['gpu_peak_mb']['max']} MB" if Rs.get("gpu_peak_mb") else "")]
    return "\n".join(L) + "\n"


def index_html(od, rep):
    import html
    imgs = [p for p in ("confusion.png", "takes.png", "latency.png") if (od / p).is_file()]
    body = "".join(f'<p><img src="{p}" style="max-width:100%"></p>' for p in imgs)
    (od / "index.html").write_text(f"<!doctype html><meta charset=utf-8><title>ifx bench {rep['run_id']}</title>"
                                   f"<body style='font-family:system-ui;max-width:1100px;margin:auto'>{body}"
                                   f"<pre style='white-space:pre-wrap'>{html.escape(markdown(rep))}</pre>", encoding="utf-8")


# -------------------------------------------------------------------------------------------------------------- main
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--takes-per-class", type=int, default=int(os.environ.get("IFX_TAKES_PER_CLASS", 6)))
    ap.add_argument("--characters", default="test", help="'test' = 6 seeded, gender-balanced Rocketbox characters, or a comma list")
    ap.add_argument("--seeds", default="0,1,2,3,4", help="sim-pretrained model seeds"); ap.add_argument("--models", default="cnn,tcn")
    ap.add_argument("--seed0", type=int, default=DEFAULT_SEED0); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default=os.environ.get("SIM_BENCH_DEVICE", "auto"))
    ap.add_argument("--gestureedge-root", default=None); ap.add_argument("--discosim-root", default=None)
    ap.add_argument("--micro-iters", type=int, default=30); ap.add_argument("--torch-profile", action="store_true")
    ap.add_argument("--no-cprofile", action="store_true")
    ap.add_argument("--min-f1", type=float, default=None, help="gate: sim-pretrained TCN ensemble macro-F1")
    ap.add_argument("--out", default=os.environ.get("SIM_BENCH_OUT", str(Path(sys.executable).parent / "sim_bench_out") if SB.FROZEN else "sim_bench_out"))
    return ap


def main(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)
    run_id = time.strftime("ifx_%Y%m%d_%H%M%S"); base = Path(a.out) / "ifx"; od = base / run_id; od.mkdir(parents=True, exist_ok=True)
    log = open(od / "bench.log", "w", encoding="utf-8")
    def say(*x):
        s = " ".join(str(v) for v in x); print(s, flush=True); log.write(s + "\n"); log.flush()
    rep = {"status": "pass", "stage": "boot", "run_id": run_id, "args": vars(a), "error": None, "gates": [],
           "env": {"python": sys.version.split()[0], "os": platform.platform(), "cpu_count": os.cpu_count()}, "reference": REF}
    t_all = time.time(); sampler = SB.ResourceSampler(); sampler.start(); takes = []
    profs = {k: (None if a.no_cprofile else cProfile.Profile()) for k in ("simulate", "model")}
    try:
        ge_root = SB.find_ge_root(a.gestureedge_root); ds_root = SB.find_ds_root(a.discosim_root, ge_root)
        rep["roots"] = {"gestureedge": str(ge_root), "discosim": str(ds_root)}; say("roots", rep["roots"])
        if not SB.FROZEN and not (ds_root / "discosim" / "__init__.py").is_file():
            raise SB.Skip(f"DiscoSim not found at {ds_root}")
        for p in (str(ds_root), str(ge_root)):
            if p not in sys.path:
                sys.path.insert(0, p)
        try:
            import torch
        except ImportError as ex:
            raise SB.Skip(f"torch missing ({ex})") from ex
        if a.device == "auto":
            a.device = "cuda" if torch.cuda.is_available() else "cpu"
        rep["env"].update(torch=torch.__version__, cuda=torch.cuda.is_available(),
                          gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
        rep["stage"] = "models"
        models, judge = load_models(ge_root, a.device, [int(s) for s in a.seeds.split(",") if s != ""],
                                    [m for m in a.models.split(",") if m], say)
        if not models and judge is None:
            raise SB.Skip(f"no Infineon models under {ge_root / ART}")
        say(f"[ifx] models: {', '.join(f'{k} x{len(v)}' for k, v in models.items())}{', judge' if judge is not None else ''}")
        rep["stage"] = "model profile"
        rep["model_profile"] = profile_models(models, judge, a.device, a.micro_iters, od / "profile_torch.txt" if a.torch_profile else None)

        rep["stage"] = "simulate"
        test, allc = test_characters()
        chars = test if a.characters == "test" else [c for c in a.characters.split(",") if c]
        rep["characters"] = chars
        from discosim.tools.ifx_clips import seed_of
        plan = [(g, chars[(r * len(CLASSES) + i) % len(chars)], seed_of(g, chars[(r * len(CLASSES) + i) % len(chars)], r, a.seed0))
                for r in range(a.takes_per_class) for i, g in enumerate(CLASSES)]
        plan.sort(key=lambda x: x[1])                           # one character switch per character
        TM = TakeMaker(say); t0 = time.perf_counter()
        for k, (g, c, sd) in enumerate(plan):
            if profs["simulate"] is not None:
                profs["simulate"].enable()
            try:
                t = TM.take(g, c, sd)
            finally:
                if profs["simulate"] is not None:
                    profs["simulate"].disable()
            takes.append(t)
            say(f"[ifx] take {k + 1}/{len(plan)}: {g:10s} {c:24s} seed {sd} {TM.take_s[-1]:.1f} s")
        rep["n_takes"] = len(takes)
        rep["simulator"] = {"takes": len(takes), "wall_s": round(time.perf_counter() - t0, 1), "take_s": SB.stats(TM.take_s),
                            "setup_s": SB.stats(TM.setup_s), "body_ms": SB.stats(TM.body_ms), "radar_ms": SB.stats(TM.radar_ms),
                            "dsp_ms": SB.stats(TM.dsp_ms), "rtf": round(3.0 / float(np.mean(TM.take_s)), 3) if TM.take_s else None}

        rep["stage"] = "evaluate"
        y = np.array([t["label"] for t in takes]); X = np.stack([raw_mti(t["raw"]) for t in takes]).astype(np.float32)
        Xraw = np.stack([t["raw"][:100] for t in takes]).astype(np.float32)
        if profs["model"] is not None:
            profs["model"].enable()
        try:
            rep["results"] = evaluate(models, judge, X, Xraw, y, a.device, a.batch)
        finally:
            if profs["model"] is not None:
                profs["model"].disable()
        for k, r in rep["results"].items():
            say(f"[ifx] {k:20s} macro-F1 {r['ensemble']['macro_f1']} acc {r['ensemble']['acc']} recall {r['ensemble']['recall']}")
        rep["takes"] = [{"gesture": t["gesture"], "character": t["character"], "seed": t["seed"], "stroke_s": t["stroke_s"],
                         **{k: CLASSES[r["pred"][i]] for k, r in rep["results"].items()}} for i, t in enumerate(takes)]
        if a.min_f1 is not None and "sim_pretrained_tcn" in rep["results"]:
            v = rep["results"]["sim_pretrained_tcn"]["ensemble"]["macro_f1"]; ok = v >= a.min_f1
            rep["gates"].append({"name": "sim-pretrained TCN macro-F1", "value": v, "limit": a.min_f1, "ok": ok})
            if not ok:
                rep["status"] = "fail"
        rep["stage"] = "done"
    except SB.Skip as ex:
        rep.update(status="skip", error={"type": "Skip", "message": str(ex), "stage": rep["stage"], "traceback": ""}); say(f"SKIP: {ex}")
    except Exception as ex:
        rep.update(status="fail", error={"type": type(ex).__name__, "message": str(ex), "stage": rep["stage"], "traceback": traceback.format_exc()})
        say(traceback.format_exc())
    sampler.stop(); rep["resources"] = sampler.summary(); rep["total_wall_s"] = round(time.time() - t_all, 1)
    rep["cprofile_buckets"] = {}
    for k, p in profs.items():
        if p is None or not p.getstats():
            continue
        s = io.StringIO(); pstats.Stats(p, stream=s).sort_stats("cumulative").print_stats(40)
        (od / f"profile_{k}.txt").write_text(s.getvalue())
        try:
            rep["cprofile_buckets"][k] = SB.prof_buckets(p)
        except Exception:
            pass
    (od / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    try:
        if rep.get("results"):
            plots(od, rep, takes)
    except Exception as ex:
        rep.setdefault("notes", []).append(f"plots skipped: {type(ex).__name__}: {ex}")
    (od / "report.md").write_text(markdown(rep), encoding="utf-8")
    index_html(od, rep)
    say(f"IFX BENCH {rep['status'].upper()} -> {od}"); log.close()
    try:
        import shutil
        latest = base / "latest"; shutil.rmtree(latest, ignore_errors=True); shutil.copytree(od, latest)
    except Exception:
        pass
    return {"pass": 0, "fail": 1, "skip": 2}[rep["status"]]


if __name__ == "__main__":
    sys.exit(main())
