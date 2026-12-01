"""Fit DiscoSim timing presets to real arrival times of a sensor bench, and check the fit by simulating it.

Input: npz files with host arrival stamps (key `t`, seconds), one file per sensor, recorded together; repeat --pair for
more sessions (pooled). Example (gestureEdge experiment_live.py sessions):
  python -m discosim.tools.fit_timing --nominal 5.0 \\
      --pair <exp>/20261028_140545_front/frames_r1.npz <exp>/20261028_140545_front/frames_r2.npz --pair ...
Model (core/timing.py): arrival = capture on a steady own clock (period T = drift against the nominal rate) + latency;
latency = fixed + jitter from an empirical quantile table (jitter_q_ms). Second sensor of a pair: the leader's arrival
+ an offset table (share_host, preset bgt60_pair). Absolute latency is not observable from host stamps alone.
Writes fit.json (BENCH_FIT tables + clock numbers for core/timing.py), fit.md and fit.png (real vs simulated)."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
QS = np.linspace(0, 100, 101)                                                  # quantile table: every 1 % (tails matter)


def load(p):
    t = np.sort(np.asarray(np.load(p)["t"], float)); return t - t[0]


def frame_index(t, T0):
    """Frame number of every arrival from the nominal period (gaps of n periods = n - 1 lost frames)."""
    return np.concatenate([[0], np.cumsum(np.maximum(1, np.round(np.diff(t) / T0)))]).astype(int)


def clock_fit(t, T0):
    k = frame_index(t, T0); A = np.vstack([k, np.ones_like(k)]).T
    (T, b), *_ = np.linalg.lstsq(A, t, rcond=None)
    res = t - (k * T + b)
    return {"k": k, "T": float(T), "ppm": float((T / T0 - 1) * 1e6), "res_ms": (res - res.min()) * 1e3}


def stats(t, T0):
    c = clock_fit(t, T0); dt = np.diff(t) * 1e3; r = c["res_ms"]
    lag = lambda x, L: float(np.corrcoef(x[:-L], x[L:])[0, 1]) if len(x) > L + 2 else float("nan")
    return {"frames": int(len(t)), "span_s": float(t[-1] - t[0]), "rate_hz": float((len(t) - 1) / max(t[-1] - t[0], 1e-9)),
            "drift_ppm": c["ppm"], "lost": int(c["k"][-1] + 1 - len(t)), "dups": int((dt < 0.5 * T0 * 1e3).sum()),
            "interval_ms": dict(zip(("p1", "p5", "p50", "p95", "p99", "max"), map(float, np.percentile(dt, [1, 5, 50, 95, 99, 100])))),
            "jitter_ms": {"sd": float(r.std()), "p50": float(np.median(r)), "p95": float(np.percentile(r, 95)), "max": float(r.max())},
            "interval_lag1": lag(dt - dt.mean(), 1), "jitter_lag5": lag(r, 5)}


def pair_offsets(t1, t2):
    """Arrival of sensor 2 minus the nearest arrival of sensor 1 (ms)."""
    j = np.clip(np.searchsorted(t1, t2), 1, len(t1) - 1); j = np.where(np.abs(t1[j - 1] - t2) < np.abs(t1[j] - t2), j - 1, j)
    return (t2 - t1[j]) * 1e3


def fit(pairs, T0):
    jit, ppm, d, real = [], [], [], []
    for a, b in pairs:
        t1, t2 = load(a), load(b)
        for t in (t1, t2): c = clock_fit(t, T0); jit.append(c["res_ms"]); ppm.append(c["ppm"])
        d.append(pair_offsets(t1, t2)); real.append({"session": Path(a).parent.name, "r1": stats(t1, T0), "r2": stats(t2, T0),
                                                    "pair_ms": dict(zip(("p5", "p50", "p95"), map(float, np.percentile(d[-1], [5, 50, 95]))))})
    J, D = np.concatenate(jit), np.concatenate(d)
    lost = sum(s["r1"]["lost"] + s["r2"]["lost"] for s in real); n = sum(s["r1"]["frames"] + s["r2"]["frames"] for s in real)
    return {"nominal_hz": 1.0 / T0, "drift_ppm": float(np.mean(ppm)), "drift_sd_ppm": float(np.std(ppm)),
            "drop_p": lost / max(n + lost, 1),
            "BENCH_R": [round(float(x), 2) for x in np.percentile(J, QS)], "BENCH_PAIR": [round(float(x), 2) for x in np.percentile(D, QS)],
            "sessions": real}


def simulate(f, T0, duration, trials=3):
    """Schedules from the fitted tables (the bgt60_usb / bgt60_pair presets with these numbers)."""
    from discosim.core import timing as tm
    old = dict(tm.bench_fit()); tm.BENCH_FIT.update(BENCH_R=f["BENCH_R"], BENCH_PAIR=f["BENCH_PAIR"])
    try:
        out = []
        for tr in range(trials):
            m = tm.TimingModel({"profile": "realistic", "seed": 7,
                                "sensors": {"radar1": {"preset": "bgt60_usb", "drift_ppm": f["drift_ppm"]}}})
            S = m.stack([("radar1", 1.0 / T0), ("radar2", 1.0 / T0)], duration, trial=tr)
            t1, t2 = (S[n]["t_host"][S[n]["kept"]] for n in ("radar1", "radar2"))
            d = pair_offsets(t1, t2)
            out.append({"r1": stats(t1, T0), "r2": stats(t2, T0), "pair_ms": dict(zip(("p5", "p50", "p95"), map(float, np.percentile(d, [5, 50, 95])))),
                        "t1": t1, "t2": t2})
        return out
    finally:
        tm.BENCH_FIT.clear(); tm.BENCH_FIT.update(old)


def report(f, sim):
    row = lambda name, s, p: (f"| {name} | {s['rate_hz']:.4f} | {s['drift_ppm']:+.0f} | {s['lost']} | {s['interval_ms']['p5']:.0f} / {s['interval_ms']['p50']:.0f} / "
                              f"{s['interval_ms']['p95']:.0f} / {s['interval_ms']['max']:.0f} | {s['jitter_ms']['sd']:.1f} | {s['interval_lag1']:+.2f} | "
                              f"{p['p5']:+.2f} / {p['p50']:+.2f} / {p['p95']:+.2f} |")
    L = ["# Timing fit: real bench vs DiscoSim", "",
         f"nominal {f['nominal_hz']:g} Hz; fitted frame clock {f['drift_ppm']:+.1f} ppm (spread {f['drift_sd_ppm']:.1f}), drop rate {100 * f['drop_p']:.2f} %", "",
         "| run | rate Hz | drift ppm | lost | interval p5/p50/p95/max ms | arrival jitter sd ms | interval lag-1 | r2 - r1 p5/p50/p95 ms |",
         "|---|---|---|---|---|---|---|---|"]
    for s in f["sessions"]: L.append(row(f"real {s['session']} r1", s["r1"], s["pair_ms"]))
    for i, s in enumerate(sim): L.append(row(f"sim trial {i} r1", s["r1"], s["pair_ms"]))
    L += ["", "Jitter tables (ms at 0, 1, ..., 100 %; percentiles 0 / 5 / 50 / 95 / 99 / 100 shown):",
          f"- BENCH_R    {[f['BENCH_R'][i] for i in (0, 5, 50, 95, 99, 100)]}", f"- BENCH_PAIR {[f['BENCH_PAIR'][i] for i in (0, 5, 50, 95, 99, 100)]}", "",
          "Not modelled: the slow part of the jitter (arrival-jitter autocorrelation at lag 5 = "
          f"{np.mean([s['r1']['jitter_lag5'] for s in f['sessions']]):.2f} real vs {np.mean([s['r1']['jitter_lag5'] for s in sim]):.2f} sim; the model draws jitter independently per frame)."]
    return "\n".join(L) + "\n"


def plot(f, sim, pairs, png):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception: return False
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    real1 = [load(a) for a, _ in pairs]; real_pairs = [pair_offsets(load(a), load(b)) for a, b in pairs]
    b = np.linspace(150, 250, 51)
    ax[0].hist(np.concatenate([np.diff(t) * 1e3 for t in real1]), b, density=True, alpha=.6, label="real")
    ax[0].hist(np.concatenate([np.diff(s["t1"]) * 1e3 for s in sim]), b, density=True, alpha=.6, label="sim"); ax[0].set_title("radar1 frame interval (ms)")
    T0 = 1.0 / f["nominal_hz"]; b = np.linspace(0, 50, 51)
    ax[1].hist(np.concatenate([clock_fit(t, T0)["res_ms"] for t in real1]), b, density=True, alpha=.6, label="real")
    ax[1].hist(np.concatenate([clock_fit(s["t1"], T0)["res_ms"] for s in sim]), b, density=True, alpha=.6, label="sim"); ax[1].set_title("arrival jitter vs fitted clock (ms)")
    b = np.linspace(-3, 3, 61)
    ax[2].hist(np.concatenate(real_pairs), b, density=True, alpha=.6, label="real")
    ax[2].hist(np.concatenate([pair_offsets(s["t1"], s["t2"]) for s in sim]), b, density=True, alpha=.6, label="sim"); ax[2].set_title("radar2 - radar1 arrival (ms)")
    for a in ax: a.legend()
    fig.tight_layout(); fig.savefig(png, dpi=110); plt.close(fig); return True


def main(argv=None):
    ap = argparse.ArgumentParser(description="fit DiscoSim timing presets to real arrival stamps")
    ap.add_argument("--pair", nargs=2, action="append", required=True, metavar=("R1_NPZ", "R2_NPZ"))
    ap.add_argument("--nominal", type=float, required=True, help="nominal frame rate (Hz)")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "timing" / "fit"))
    ap.add_argument("--write", action="store_true", help="store the tables in configs/timing/bgt60_bench.json (used by bgt60_usb / bgt60_pair)")
    a = ap.parse_args(argv); T0 = 1.0 / a.nominal; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    f = fit(a.pair, T0); dur = float(np.mean([s["r1"]["span_s"] for s in f["sessions"]]))
    sim = simulate(f, T0, dur, a.trials); md = report(f, sim)
    (out / "fit.json").write_text(json.dumps({k: v for k, v in f.items()}, indent=1)); (out / "fit.md").write_text(md)
    ok = plot(f, sim, a.pair, out / "fit.png")
    print(md); print(f"-> {out / 'fit.json'}, fit.md" + (", fit.png" if ok else ""))
    if a.write:
        from discosim.core import timing as tm
        tm.BENCH_FILE.parent.mkdir(parents=True, exist_ok=True)
        tm.BENCH_FILE.write_text(json.dumps({
            "about": "BGT60TR13C bench timing fitted by discosim/tools/fit_timing.py; tables = arrival jitter (BENCH_R, ms "
                     "above the fitted frame clock) and radar2 - radar1 arrival (BENCH_PAIR, ms), at 0, 1, ..., 100 %",
            "nominal_hz": f["nominal_hz"], "drift_ppm": round(f["drift_ppm"], 1), "drift_sd_ppm": round(f["drift_sd_ppm"], 1),
            "drop_p": f["drop_p"], "sources": [[f"{Path(x).parent.name}/{Path(x).name}" for x in p] for p in a.pair],
            "sessions": [{"session": s["session"], "r1": s["r1"], "r2": s["r2"], "pair_ms": s["pair_ms"]} for s in f["sessions"]],
            "tables": {"BENCH_R": f["BENCH_R"], "BENCH_PAIR": f["BENCH_PAIR"]}}, indent=1))
        print(f"-> {tm.BENCH_FILE}")


if __name__ == "__main__":
    main()
