"""Fidelity statistics of 32 x 32 range-Doppler clips (gestureEdge format), identical for real and simulated data.
numpy only. Axes: channel x range row x Doppler column; zero Doppler between columns 15 / 16; rows 0-1 = leakage.

clip_stats(x) -> per clip numbers; set_stats(clips) -> one summary per set; score(sim, real, spread) -> distance.
Definitions follow Crossattention gestureEdge/simreal/eda.py (signal cells > 0.25 x frame peak, channel max)."""
from __future__ import annotations
import math
import numpy as np

MID, SKIP, SIGNAL = 15.5, 2, 0.25
SCALARS = ["floor_median", "floor_p90", "floor_gt05", "far_doppler", "skirt", "near_range", "body_range", "contrast",
           "change", "quiet_change", "motion_p95", "moving_frames", "peak_speed"]
ROW_BINS = [(0, 2), (2, 7), (7, 15), (15, 25), (25, 32)]


def _series(x):
    f = np.asarray(x, np.float32).max(1).copy(); f[:, :SKIP] = 0
    hw = np.where(f > SIGNAL * f.max((1, 2), keepdims=True), f, 0.0)
    ce = hw.sum(1); e = ce.sum(1) + 1e-9; cols = np.arange(32) - MID
    cen = (ce * cols).sum(1) / e
    body = f[:, SKIP:]; contrast = body.max((1, 2)) / (np.median(body.reshape(len(f), -1), 1) + 1e-6)
    ch = np.abs(np.diff(np.asarray(x, np.float32), axis=0)).mean((1, 2, 3)); ch = np.r_[ch[:1], ch]
    return cen, contrast, ch


def clip_stats(x, col_ms):
    """x (T, 3, 32, 32) -> dict (scalars + peak rows + first side)"""
    x = np.asarray(x, np.float32); cen, con, ch = _series(x)
    q = x[np.argsort(ch)[:15]].copy(); q[:, :, :SKIP] = 0; b = q[:, :, SKIP:]
    colp = b.mean((0, 1, 2)); rowp = b.mean((0, 1, 3))
    lo, hi = np.percentile(ch, 20), np.percentile(ch, 90)
    moving = ch > lo + 0.5 * (hi - lo) if hi > lo * 1.3 else np.zeros_like(ch, bool)
    t = max(0.35, 0.5 * np.percentile(np.abs(cen), 90)); sg = np.where(cen > t, 1, np.where(cen < -t, -1, 0)); nz = sg[sg != 0]
    pk = np.array([np.unravel_index(np.argmax(f), f.shape)[0] for f in x.max(1)])
    return {"floor_median": float(np.median(b)), "floor_p90": float(np.percentile(b, 90)), "floor_gt05": float((b > 0.5).mean()),
            "far_doppler": float(colp[np.r_[0:8, 24:32]].mean()), "skirt": float(colp[[11, 12, 13, 18, 19, 20]].mean()),
            "near_range": float(rowp[0:4].mean()), "body_range": float(rowp[14:20].mean()), "contrast": float(np.median(con)),
            "change": float(ch.mean()), "quiet_change": float(lo), "motion_p95": float(np.percentile(ch, 95)),
            "moving_frames": float(moving.sum()), "peak_speed": float(np.max(np.abs(cen))) * col_ms,
            "peak_rows": [float(np.mean((pk >= a) & (pk < c))) for a, c in ROW_BINS], "first_side": int(nz[0]) if len(nz) else 0}


def set_stats(clips):
    """clips: [(class name, clip_stats dict)] -> {"all": {...}, "<class>": {...}}"""
    def agg(rows):
        d = {k: float(np.median([r[k] for r in rows])) for k in SCALARS}
        d["peak_rows"] = [float(np.mean([r["peak_rows"][i] for r in rows])) for i in range(len(ROW_BINS))]
        d["first_side"] = float(np.mean([r["first_side"] for r in rows])); d["n"] = len(rows); return d
    out = {"all": agg([r for _, r in clips])}
    for c in sorted({c for c, _ in clips}): out[c] = agg([r for k, r in clips if k == c])
    return out


# per-class numbers that carry the gesture (the rest are compared on the pooled set)
CLASS_KEYS = ["peak_speed", "moving_frames", "contrast", "motion_p95"]
WEIGHTS = {"floor_median": 1, "floor_p90": 1, "floor_gt05": 0.5, "far_doppler": 1, "skirt": 1, "near_range": 1, "body_range": 1,
           "contrast": 2, "change": 1, "quiet_change": 1, "motion_p95": 2, "moving_frames": 1, "peak_speed": 2,
           "peak_rows": 2, "first_side": 1}


def terms(sim, real, spread):
    """-> {term: squared normalised distance}; spread = typical person-to-person difference of each term in the real data"""
    out = {}
    for k in SCALARS:
        d = math.log(max(sim["all"][k], 1e-6) / max(real["all"][k], 1e-6)) / max(spread.get(k, 0.15), 0.15)
        out[k] = WEIGHTS[k] * d * d
    out["peak_rows"] = WEIGHTS["peak_rows"] * (sum(abs(a - b) for a, b in zip(sim["all"]["peak_rows"], real["all"]["peak_rows"])) /
                                               max(spread.get("peak_rows", 0.1), 0.1)) ** 2
    for c in [c for c in real if c != "all" and c in sim]:
        for k in CLASS_KEYS:
            d = math.log(max(sim[c][k], 1e-6) / max(real[c][k], 1e-6)) / max(spread.get(f"{c}:{k}", spread.get(k, 0.15)), 0.15)
            out[f"{c}:{k}"] = 0.5 * WEIGHTS[k] * d * d
        d = (sim[c]["first_side"] - real[c]["first_side"]) / max(spread.get(f"{c}:first_side", 0.3), 0.15)
        out[f"{c}:first_side"] = WEIGHTS["first_side"] * d * d
    return out


def score(sim, real, spread):
    t = terms(sim, real, spread); return float(np.mean(list(t.values()))), t


def person_spread(by_person):
    """{person: set_stats} -> typical leave-one-person-out difference per term (log units / shares)"""
    ps = sorted(by_person); sp = {}
    def val(s, k, c="all"):
        return s[c][k] if c in s else None
    for k in SCALARS:
        v = [math.log(max(by_person[p]["all"][k], 1e-6)) for p in ps]; sp[k] = float(np.std(v))
    pr = np.array([by_person[p]["all"]["peak_rows"] for p in ps]); sp["peak_rows"] = float(np.mean(np.abs(pr - pr.mean(0)).sum(1)))
    for c in [c for c in by_person[ps[0]] if c != "all"]:
        for k in CLASS_KEYS:
            v = [math.log(max(by_person[p][c][k], 1e-6)) for p in ps if c in by_person[p]]; sp[f"{c}:{k}"] = float(np.std(v))
        v = [by_person[p][c]["first_side"] for p in ps if c in by_person[p]]; sp[f"{c}:first_side"] = float(np.std(v))
    return sp
