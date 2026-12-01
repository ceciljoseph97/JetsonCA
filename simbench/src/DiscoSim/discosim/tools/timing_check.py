"""System-level timing check of a sensor stack (core/timing.py), no rendering, numpy only:

    python -m discosim.tools.timing_check [--config configs/simulation_config.yaml] [--profile realistic] [--compare]

For every sensor of the config (radars, camera_rgb, depth / thermal if enabled), over --duration s x --trials:
  rate / drift / start offset, frames lost and longest gap, capture -> host latency, host-interval jitter, and how well
  a lower-envelope clock fit on the host stamps (as gestureEdge/timing.SensorClock does) recovers the true capture times.
For every sensor pair: how far apart the fused frames really were (true capture times) when frames are paired by
  host stamps - causal ("latest arrived", what a live fusion gets) and offline ("nearest stamp"), against the best
  possible pairing by true capture time (limited only by the frame rates).
--compare: global capture sync / own clocks (ideal transport) / own clocks + realistic transport / the config's timing.
Writes outputs/timing/<config>_<profile>.json, .md and .png."""
from __future__ import annotations
import argparse, copy, json, math, sys
from pathlib import Path
import numpy as np

from discosim import ROOT, CONFIGS
from discosim.core.config import SimConfig
from discosim.core.timing import TimingModel


def sensors_of(cfg):
    s = [(r.name, r.frame_rate_hz) for r in cfg.radars] + [("camera_rgb", cfg.camera.fps)]
    return s + [(k, cfg.camera.fps) for k in ("depth", "thermal") if getattr(cfg, k).enabled]


def envelope_clock(th, T, q=0.3, iters=6, early=0.15):
    """Lower-envelope clock fit on host stamps only, as gestureEdge/timing.SensorClock: arrival = a + b k + latency,
    latency >= 0, so the earliest arrivals trace the frame clock and k = floor((t - a) / b + early) (any lag shorter than
    one period maps to the right frame). -> (clean times a + b k, estimated index k, period b)"""
    th = np.asarray(th, float); a, b = th[0], T
    for _ in range(iters):
        k = np.floor((th - a) / b + early).astype(int)
        # arrivals sharing an index: the earlier ones were late (a spike, then the queued frames arrive in a bunch), not
        # later frames - walk back from the end so each frame is at most the next one's index - 1 (SensorClock.last_fix)
        for i in range(len(k) - 2, -1, -1):
            if k[i] >= k[i + 1]: k[i] = k[i + 1] - 1
        k = k - k[0]                                                          # anchor: first arrival = frame 0
        A = np.c_[np.ones(len(k)), k]; c, *_ = np.linalg.lstsq(A, th, rcond=None)
        r = th - A @ c; keep = r <= np.quantile(r, q)
        c, *_ = np.linalg.lstsq(A[keep], th[keep], rcond=None); a, b = c                # fit through the lower 30 %
    A = np.c_[np.ones(len(k)), k]
    return a + b * k + np.min(th - A @ np.array([a, b])), k, b                        # clean times on the lower edge


_GE = None
def gesture_edge_clock():
    """gestureEdge/timing.SensorClock (the real system's clock recovery) if the Crossattention repo is next to DiscoSim."""
    global _GE
    if _GE is None:
        import importlib.util
        p = ROOT.parent / "Crossattention" / "gestureEdge" / "timing.py"; _GE = False
        if p.exists():
            try:
                spec = importlib.util.spec_from_file_location("gestureedge_timing", p); m = importlib.util.module_from_spec(spec)
                sys.modules["gestureedge_timing"] = m; spec.loader.exec_module(m); _GE = m.SensorClock
            except Exception as ex:
                print(f"gestureEdge SensorClock not usable ({ex!r}); using the built-in envelope fit", flush=True)
    return _GE or None


def recover_clock(th, T, method):
    """-> (clean times, frame index from host stamps only, method used)"""
    SC = gesture_edge_clock() if method in ("auto", "gestureedge") else None
    if SC is None:
        clean, k, _ = envelope_clock(th, T); return clean, k, "envelope fit (batch)"
    clk = SC(T); ks, cl = [], []
    for t in th:
        c, k, _ = clk.update(float(t)); ks.append(k); cl.append(c)
        if clk.last_fix: ks[-2] = clk.last_fix[1]; cl[-2] = clk.last_fix[2]; clk.last_fix = None   # the earlier frame was late
    return np.array(cl), np.array(ks), "gestureEdge SensorClock (online)"


CLOCK = "auto"


def sensor_stats(s):
    kept = s["kept"]; tc, th = s["t_capture"][kept], s["t_host"][kept]; T = 1.0 / s["rate_hz"]
    if len(tc) < 8: return None
    lat = (th - tc) * 1e3; dh = np.diff(th) * 1e3
    clean, k_est, method = recover_clock(th, T, CLOCK); kt = s["k"][kept]
    err_raw = (th - tc); err_rec = (clean - tc)[min(20, len(tc) // 4):]          # after the clock has settled
    true_lost = int((~kept).sum()); est_lost = int(np.sum(np.clip(np.diff(k_est) - 1, 0, None)))
    slips = int(np.count_nonzero(np.diff(k_est - kt)))                            # frame index jumps against the truth
    late = int(np.sum((th - tc) > 0.85 * T))
    gaps = np.diff(tc)
    return {"clock": s["spec"].clock, "rate_hz": s["rate_hz"], "drift_ppm": s["drift_ppm"], "offset_ms": 1e3 * s["offset_s"],
            "frames": int(len(kept)), "lost_pct": 100.0 * true_lost / max(len(kept), 1), "longest_gap_s": float(gaps.max()),
            "latency_ms": {"p50": float(np.median(lat)), "p95": float(np.percentile(lat, 95)), "max": float(lat.max())},
            "host_interval_jitter_ms_p95": float(np.percentile(np.abs(dh - T * 1e3 * np.round(dh / (T * 1e3))), 95)),
            "stamp_jitter_ms_p95": {"raw_host": float(np.percentile(np.abs(err_raw - np.median(err_raw)), 95) * 1e3),
                                    "after_clock_fit": float(np.percentile(np.abs(err_rec - np.median(err_rec)), 95) * 1e3)},
            "lost_detected": est_lost, "lost_true": true_lost, "index_slips": slips, "later_than_085_period": late, "clock_method": method}


def pair_stats(a, b):
    """Frames of a paired with frames of b by host stamps; error = true capture-time difference of the pair."""
    ka, kb = a["kept"], b["kept"]
    ta_c, ta_h = a["t_capture"][ka], a["t_host"][ka]; tb_c, tb_h = b["t_capture"][kb], b["t_host"][kb]
    if len(ta_c) < 2 or len(tb_c) < 2: return None
    i = np.searchsorted(tb_h, ta_h, side="right") - 1; ok = i >= 0                 # causal: latest b arrived before a arrived
    causal = np.abs(ta_c[ok] - tb_c[i[ok]])
    j = np.clip(np.searchsorted(tb_h, ta_h), 1, len(tb_h) - 1)                  # offline: nearest host stamp
    j = np.where(np.abs(tb_h[j - 1] - ta_h) < np.abs(tb_h[j] - ta_h), j - 1, j); nearest = np.abs(ta_c - tb_c[j])
    m = np.clip(np.searchsorted(tb_c, ta_c), 1, len(tb_c) - 1)                  # best possible: nearest true capture
    m = np.where(np.abs(tb_c[m - 1] - ta_c) < np.abs(tb_c[m] - ta_c), m - 1, m); best = np.abs(ta_c - tb_c[m])
    q = lambda x: {"p50": float(np.median(x) * 1e3), "p95": float(np.percentile(x, 95) * 1e3), "max": float(x.max() * 1e3)}
    return {"causal_ms": q(causal), "nearest_ms": q(nearest), "best_possible_ms": q(best),
            "wrong_partner_pct": float(100.0 * np.mean(j != m)), "_series": (ta_c[ok], causal)}


def run(cfg, timing, duration, trials):
    tm = TimingModel(timing); names = sensors_of(cfg); per, pairs, first = {}, {}, None
    for tr in range(trials):
        S = TimingModel(copy.deepcopy(timing)).stack(names, duration, trial=tr)
        first = first or S
        for n, s in S.items(): per.setdefault(n, []).append(sensor_stats(s))
        keys = list(S)
        for x in range(len(keys)):
            for y in range(x + 1, len(keys)):
                pairs.setdefault(f"{keys[x]} + {keys[y]}", []).append(pair_stats(S[keys[x]], S[keys[y]]))
    def agg(lst):                                                              # worst over trials for every number
        lst = [l for l in lst if l]; out = {}
        if not lst: return None
        for k, v in lst[0].items():
            if k.startswith("_"): continue
            if isinstance(v, dict): out[k] = {kk: max(l[k][kk] for l in lst) for kk in v}
            elif isinstance(v, (int, float)): out[k] = max(l[k] for l in lst) if not k.startswith(("rate", "offset", "drift")) else lst[0][k]
            else: out[k] = v
        return out
    return {"profile": tm.profile, "sensors": {n: agg(v) for n, v in per.items()}, "pairs": {p: agg(v) for p, v in pairs.items()}}, first


def report_md(cfg_name, res, duration, trials):
    L = [f"# Timing check: {cfg_name}, profile '{res['profile']}' ({trials} x {duration:g} s, worst trial per number)", "",
         "| sensor | clock | rate Hz | drift ppm | lost % | longest gap s | latency p50 / p95 / max ms | arrivals > 0.85 period | stamp jitter p95 ms: raw -> clock fit | index slips | drops detected / true |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for n, s in res["sensors"].items():
        if not s: continue
        la, sj = s["latency_ms"], s["stamp_jitter_ms_p95"]
        L.append(f"| {n} | {s['clock']} | {s['rate_hz']:.2f} | {s['drift_ppm']:+.0f} | {s['lost_pct']:.1f} | {s['longest_gap_s']:.2f} | "
                 f"{la['p50']:.0f} / {la['p95']:.0f} / {la['max']:.0f} | {s['later_than_085_period']} | {sj['raw_host']:.1f} -> {sj['after_clock_fit']:.1f} | "
                 f"{s['index_slips']} | {s['lost_detected']} / {s['lost_true']} |")
    m = next((s["clock_method"] for s in res["sensors"].values() if s), "")
    L += ["", f"Clock recovery from host stamps only: {m}. An index slip = the recovered frame number jumps against the truth "
          "(a frame later than ~0.85 period can be taken for the next one)."]
    L += ["", "Pairs (true capture-time difference of fused frames; causal = latest arrived, as a live fusion sees it):", "",
          "| pair | best possible p95 ms | nearest stamp p95 / max ms | causal p95 / max ms | wrong partner % |", "| --- | --- | --- | --- | --- |"]
    for p, s in res["pairs"].items():
        if not s: continue
        L.append(f"| {p} | {s['best_possible_ms']['p95']:.0f} | {s['nearest_ms']['p95']:.0f} / {s['nearest_ms']['max']:.0f} | "
                 f"{s['causal_ms']['p95']:.0f} / {s['causal_ms']['max']:.0f} | {s['wrong_partner_pct']:.1f} |")
    return "\n".join(L)


def plot(res, first, png, title):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    names = list(first); fig = plt.figure(figsize=(15, 8.5)); gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1])
    ax = fig.add_subplot(gs[0, :]); t1 = 4.0
    for r, n in enumerate(names):
        s = first[n]; m = s["t_capture"] < t1; tc, th, ok = s["t_capture"][m], s["t_host"][m], s["kept"][m]
        y = len(names) - r
        ax.vlines(tc[ok], y - 0.32, y + 0.05, color="C0", lw=1.2); ax.plot(th[ok], np.full(ok.sum(), y + 0.22), "o", ms=3.5, color="C1")
        for a, b in zip(tc[ok], th[ok]): ax.plot([a, b], [y + 0.05, y + 0.22], color="#999", lw=0.7)
        ax.plot(tc[~ok], np.full((~ok).sum(), y), "x", color="red", ms=8, mew=2)
    ax.set_yticks(range(len(names), 0, -1)); ax.set_yticklabels(names); ax.set_xlim(0, t1); ax.set_xlabel("system time [s]")
    ax.set_title("first 4 s: capture (blue tick) -> host arrival (orange dot), lost frames (red x)", fontsize=10)
    b = fig.add_subplot(gs[1, 0])
    for n in names:
        s = first[n]; lat = (s["t_host"] - s["t_capture"])[s["kept"]] * 1e3
        if lat.max() - lat.min() > 1e-6: b.hist(lat, bins=60, histtype="step", lw=1.4, label=n)
    b.set_xlabel("capture -> host latency [ms]"); b.set_ylabel("frames"); b.set_title("latency distribution", fontsize=10)
    if b.get_legend_handles_labels()[0]: b.legend(fontsize=8)
    c = fig.add_subplot(gs[1, 1]); keys = list(first)
    for x in range(len(keys)):
        for y in range(x + 1, len(keys)):
            if keys[x] != keys[0]: continue                                  # pairs with the first radar (readable)
            ps = pair_stats(first[keys[x]], first[keys[y]])
            if ps: c.plot(ps["_series"][0], ps["_series"][1] * 1e3, lw=0.8, label=f"{keys[x]} + {keys[y]}")
    c.set_xlabel("system time [s]"); c.set_ylabel("|capture difference| [ms]"); c.set_title("causal fusion misalignment (radar pairs)", fontsize=10)
    if c.get_legend_handles_labels()[0]: c.legend(fontsize=7)
    fig.suptitle(title, fontsize=11); fig.tight_layout(); fig.savefig(png, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="DiscoSim sensor-stack timing check")
    ap.add_argument("--config", default=str(CONFIGS / "simulation_config.yaml"))
    ap.add_argument("--profile", default=None, help="override the config's timing profile: ideal | synced | realistic | <preset>")
    ap.add_argument("--duration", type=float, default=300.0); ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--compare", action="store_true", help="global sync / own clocks / own clocks + realistic transport / config")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "timing"))
    ap.add_argument("--clock", default="auto", choices=["auto", "gestureedge", "envelope"], help="clock recovery under test")
    a = ap.parse_args()
    global CLOCK; CLOCK = a.clock
    cfg = SimConfig.load(a.config); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); stem = Path(a.config).stem
    base = dict(cfg.timing or {})
    if a.profile: base = {**base, "profile": a.profile, "sensors": {} if a.profile != base.get("profile") else base.get("sensors", {})}
    runs = [("config" if not a.profile else a.profile, base)]
    if a.compare: runs = [("global_sync", {"global_sync": True}), ("own_clocks", {}), ("own_clocks_realistic", {"profile": "realistic"}),
                          ("config", dict(cfg.timing or {}))]
    summary = []
    for label, timing in runs:
        res, first = run(cfg, timing, a.duration, a.trials); md = report_md(stem, res, a.duration, a.trials)
        tag = f"{stem}_{label}"; (out / f"{tag}.json").write_text(json.dumps(res, indent=1)); (out / f"{tag}.md").write_text(md)
        plot(res, first, out / f"{tag}.png", f"Timing check: {stem}, {label} - sensors {', '.join(first)}")
        print(md + f"\n-> {out / tag}.md / .json / .png\n", flush=True)
        worst = max((p["causal_ms"]["p95"] for p in res["pairs"].values() if p), default=0.0)
        lost = max((s["lost_pct"] for s in res["sensors"].values() if s), default=0.0)
        lat = max((s["latency_ms"]["p95"] for s in res["sensors"].values() if s), default=0.0)
        summary.append(f"| {label} | {lat:.0f} | {lost:.1f} | {worst:.0f} |")
    if len(runs) > 1:
        print("| timing | worst latency p95 ms | worst lost % | worst causal pair misalignment p95 ms |\n| --- | --- | --- | --- |\n" + "\n".join(summary))


if __name__ == "__main__":
    main()
