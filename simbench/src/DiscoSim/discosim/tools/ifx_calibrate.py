"""Calibrate the Infineon gesture simulation against the real recordings (noise floor, Doppler skirt, near-range residue,
gesture tempo, hand placement). Resumable; numpy only (+ DiscoSim).

  python -m discosim.tools.ifx_calibrate targets --real <cache>/real [--real-raw <60ghzFMCW/fulldata>] --out <dir>   # real statistics (once)
  python -m discosim.tools.ifx_calibrate run --out <dir> [--budget-s 900] [--workers N]   # search; re-run to continue
  python -m discosim.tools.ifx_calibrate show --out <dir>
  python -m discosim.tools.ifx_calibrate holdout --out <dir>                          # fresh takes, best setting
  python -m discosim.tools.ifx_calibrate write --out <dir>                            # -> preset json + ifx/calibration.json
  python -m discosim.tools.ifx_calibrate fit --out <dir> [--targets <old dir>/targets.json]   # targeted fit (below); re-run to continue

Targets: the real TRAINING people (u1 u3 u4 u5 u6 - never the test people u2 / u8). Every statistic of ifx/stats.py is
compared as a log ratio (or share difference) divided by how much it varies from one real person to the next, so "close"
means "as close as another real person". Reference = the same score for each training person against the other four;
the search has converged when the simulation scores at or below the median of those reference scores. u7 (validation
person) is scored against the same target as a sanity check (a noisy single person: report, do not optimise on it).

Search: the same fixed take set for every candidate (characters x classes x seeds, same radar noise seeds - common random
numbers, so differences come from the parameters), (1+lambda) local search with adaptive steps; stages noise -> motion ->
joint. A holdout run on fresh takes checks that the result is not tuned to the fixed set.

Kinematics (2026-11-26, with --real-raw): the raw-IF gesture statistics of tools/ifx_kinematics (range of the moving peak,
radial speed early / late in the stroke, angular sweep and mean phase on both antenna pairs) are added to the score, in
units of their person-to-person spread, weighted by --kin-weight. New parameters: stroke shape (swipe arc towards the
radar, vertical swipe length, push depth, down-swipe start height) and the board's fixed per-RX phase offsets.

Targeted fit (fit, 2026-11-26): the random search above stalls on the kinematic terms, so fit works in two phases.
1. level (closed form, repeated until it settles): leakage raised by the gap in the moving-to-static energy share (mov_db;
   the static IF energy is mostly leakage) with the chirp jitter lowered by the same factor (the jitter acts on the whole
   IF, so the leakage residue after clutter removal stays), and the per-RX phase offsets shifted by the circular mean gap
   between real and simulated mean phases.
2. sweep: coordinate search over the parameters that move the kinematics and the map peak position (FIT_KEYS: arm raise
   speed, swipe arc, hand reach, person distance, push depth, swipe lengths and tilt, hand height, stroke speed, body
   micro-motion, jitter, hand reflectivity, leakage). Each sweep tries every parameter one step up and down on the same
   takes (2 seeds per character by default), keeps the improving moves, combines them, and halves the steps that did not
   help. Ends with a holdout on fresh characters; write as usual.

Judge (--judge, 2026-11-27): the kinematic statistics cover only the strongest frames and cannot tell whether the simulated
gestures stay apart (a fit that matched them better made real Up look like simulated Left). A judge = classifiers trained on
REAL recordings only (Crossattention ifx_poc_models.py export-judge, TorchScript) classifies every simulated take; its
per-class negative log-likelihood of the true class (clipped at 5) is added to the score, weighted by --judge-weight, and its
per-class accuracy is printed. Simulated gestures that a real-trained model confuses are penalised directly.
The closed-form swipe tilt / lean step of the level phase is off unless --shape-closed-form (it overshot)."""
from __future__ import annotations
import argparse, json, math, os, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

CLASSES = ["Push", "SwipeLeft", "SwipeRight", "SwipeUp", "SwipeDown"]
TRAIN_PEOPLE, VAL_PEOPLE = ["u1", "u3", "u4", "u5", "u6"], ["u7"]
CHARS = ["rb_female_adult_05", "rb_female_adult_09", "rb_male_adult_05", "rb_male_adult_08"]
HOLDOUT_CHARS = ["rb_female_adult_13", "rb_female_adult_17", "rb_male_adult_11", "rb_male_adult_16", "dad_bod"]
PRESET = "bgt60tr13c_ifx_gesture"
# name: (low, high, initial step, group)
SPACE = {"nf_db": (14, 34, 2.0, "noise"), "snr_cap_db": (24, 48, 2.0, "noise"), "chirp_jitter": (0.0, 0.03, 0.004, "noise"),
         "chirp_jitter_rho": (0.5, 0.98, 0.08, "noise"), "leak_db": (-75, -25, 3.0, "noise"), "noise_frame_rho": (0.0, 0.6, 0.1, "noise"),
         "stroke_lo": (0.4, 2.6, 0.2, "motion"), "stroke_width": (0.3, 1.5, 0.2, "motion"), "amp_c": (0.45, 1.6, 0.08, "motion"),
         "reach_c": (0.15, 0.45, 0.04, "motion"), "hand_dz_c": (-0.30, 0.10, 0.04, "motion"), "raise_c": (0.4, 1.6, 0.15, "motion"),
         "p_raised": (0.0, 1.0, 0.15, "motion"), "p_late_lower": (0.0, 1.0, 0.15, "motion"),
         "dist_scale": (0.6, 1.4, 0.06, "motion"), "dist_spread": (0.2, 1.2, 0.1, "motion"), "push_amp": (0.3, 1.5, 0.1, "motion"), "swipe_amp": (0.6, 2.2, 0.1, "motion"), "idle_c": (0.3, 3.0, 0.3, "motion"), "hand_gain": (1.0, 12.0, 1.0, "noise"),
         "swipe_bulge_m": (0.0, 0.30, 0.03, "motion"), "vswipe_amp": (0.5, 2.5, 0.15, "motion"), "push_out_m": (0.10, 0.60, 0.05, "motion"),
         "vdown_dz_m": (-0.10, 0.40, 0.05, "motion"), "rx_ph21": (-3.14, 3.14, 0.3, "motion"), "rx_ph31": (-3.14, 3.14, 0.3, "motion"),
         "clutter_scale": (0.2, 40.0, 1.0, "noise"), "swipe_tilt": (-0.8, 0.8, 0.15, "motion"), "vswipe_lean": (0.0, 1.3, 0.12, "motion")}
START = {"nf_db": 24, "snr_cap_db": 36, "chirp_jitter": 0.012, "chirp_jitter_rho": 0.8, "leak_db": -60, "noise_frame_rho": 0.0,
         "stroke_lo": 1.3, "stroke_width": 1.0, "amp_c": 0.9, "reach_c": 0.39, "hand_dz_c": -0.075, "raise_c": 1.0,
         "p_raised": 0.5, "p_late_lower": 0.5, "dist_scale": 1.0, "dist_spread": 1.0, "idle_c": 0.75, "hand_gain": 1.0, "push_amp": 1.0, "swipe_amp": 1.0,
         "swipe_bulge_m": 0.03, "vswipe_amp": 1.0, "push_out_m": 0.28, "vdown_dz_m": 0.0, "rx_ph21": 0.0, "rx_ph31": 0.0, "clutter_scale": 1.0, "swipe_tilt": 0.0, "vswipe_lean": 0.0}
RADAR_KEYS = ["nf_db", "snr_cap_db", "chirp_jitter", "chirp_jitter_rho", "leak_db", "noise_frame_rho", "hand_gain", "clutter_scale"]
SHAPE_KEYS = ["swipe_bulge_m", "vswipe_amp", "push_out_m", "vdown_dz_m", "swipe_tilt", "vswipe_lean"]     # -> avatar/gesture.TARGET_SHAPE via takes.apply_tempo
PHASE_KEYS = ["rx_ph21", "rx_ph31"]                                          # -> radar rx_phase_rad = [0, ph21, ph31]


def tempo_of(p):
    """search parameters -> takes.TEMPO entries"""
    return {"stroke_scale": (p["stroke_lo"], p["stroke_lo"] + p["stroke_width"]), "amp": (p["amp_c"] - 0.15, p["amp_c"] + 0.15),
            "reach_m": (max(0.08, p["reach_c"] - 0.06), p["reach_c"] + 0.06), "hand_dz_m": (p["hand_dz_c"] - 0.075, p["hand_dz_c"] + 0.075),
            "raise_s": (max(0.2, p["raise_c"] - 0.25), p["raise_c"] + 0.25), "lower_s": (max(0.2, p["raise_c"] - 0.25), p["raise_c"] + 0.25),
            "p_raised": float(p["p_raised"]), "p_late_lower": float(p["p_late_lower"]), "dist_scale": float(p.get("dist_scale", 1.0)), "dist_spread": float(p.get("dist_spread", 1.0)),
            "push_amp": float(p.get("push_amp", 1.0)), "swipe_amp": float(p.get("swipe_amp", 1.0)),
            "idle_scale": (0.7 * p.get("idle_c", 0.75), 1.3 * p.get("idle_c", 0.75)),
            **{k: float(p.get(k, START[k])) for k in SHAPE_KEYS}}


def start_from_calibration():
    """search start = the current ifx/calibration.json (inverse of tempo_of), so a new search refines the last result"""
    from discosim.ifx import takes as T
    f = Path(T.__file__).with_name("calibration.json")
    if not f.exists(): return dict(START)
    c = json.loads(f.read_text()); t = c.get("tempo", {}); r = c.get("radar", {}); p = dict(START)
    mid = lambda k: float(np.mean(t[k])) if k in t else None
    if "stroke_scale" in t: p["stroke_lo"], p["stroke_width"] = float(t["stroke_scale"][0]), float(t["stroke_scale"][1] - t["stroke_scale"][0])
    for k, src in (("amp_c", "amp"), ("reach_c", "reach_m"), ("hand_dz_c", "hand_dz_m"), ("raise_c", "raise_s")):
        if mid(src) is not None: p[k] = mid(src)
    if "idle_scale" in t: p["idle_c"] = float(t["idle_scale"][0]) / 0.7
    for k in ("p_raised", "p_late_lower", "dist_scale", "dist_spread", "push_amp", "swipe_amp", *SHAPE_KEYS):
        if k in t: p[k] = float(t[k])
    for k in RADAR_KEYS:
        if k in r: p[k] = float(r[k])
    ph = r.get("rx_phase_rad") or []
    for k, v in zip(PHASE_KEYS, ph[1:]): p[k] = float(v)
    return clip(p)


def take_set(chars, seeds=(1,)):
    return [(g, c, 7919 * (1 + CLASSES.index(g)) + 104729 * (1 + i) + s) for i, c in enumerate(chars) for g in CLASSES for s in seeds]


# ------------------------------------------------------------------ simulation worker (radar1 only)
_ENG = {}
_JUDGE = {}


def _judge():
    """TorchScript judge from DISCOSIM_IFX_JUDGE (set by fit / run / holdout before the worker pool starts), cached per process"""
    p = os.environ.get("DISCOSIM_IFX_JUDGE", "")
    if not p: return None
    if p not in _JUDGE:
        import torch
        torch.set_num_threads(1); _JUDGE[p] = torch.jit.load(p, map_location="cpu").eval()
    return _JUDGE[p]


def judge_logp(raw):
    """raw IF (frames, 3, chirps, samples) -> log-probabilities over CLASSES, or None without a judge"""
    j = _judge()
    if j is None: return None
    import torch
    with torch.no_grad(): return j(torch.from_numpy(np.ascontiguousarray(raw, np.float32))[None]).numpy()[0]


def _engine(char):
    """one engine per character and worker process (cached: switching characters costs nothing after the first use)"""
    from discosim.core.config import SimConfig
    from discosim.core import registry
    from discosim.avatar import characters as chs
    from discosim.engine import SimEngine
    if char not in _ENG:
        glb, h = chs.resolve(char)
        _ENG[char] = SimEngine(SimConfig(radars=[registry.make(PRESET, name="radar1")], environment="ifx_meeting_room",
                                         character_glb=glb, character_height_m=h, foot_ik=False))
    return _ENG[char]


def simulate(args):
    """(params, takes) -> [(class, clip_stats)]"""
    params, tks = args
    from discosim.ifx import takes as T, stats as S
    from discosim.ifx.process import Processor
    from discosim.ifx.dataset import RADAR
    from discosim.tools.ifx_kinematics import features as kin_features
    T.apply_tempo(tempo_of(params)); out = []; kin = []
    for g, c, seed in sorted(tks, key=lambda x: x[1]):
        eng = _engine(c); r = eng.cfg.radars[0]
        for k in RADAR_KEYS: setattr(r, k, float(params[k]))
        r.rx_phase_rad = [0.0] + [float(params.get(k, 0.0)) for k in PHASE_KEYS]
        tk = T.sample(g, seed); tk["character"] = c; src, r1, _r2, _cam = T.build(tk, eng.avatar)
        eng.source = src; eng.footlock = None; r.position = [float(x) for x in r1[0]]; r.look_at = [float(x) for x in r1[1]]
        eng.seed = seed % 1000; eng.rebuild_radars()                       # same noise draws for the same take in every candidate
        proc = Processor(r.num_chirps, r.num_samples, len(r.rx_layout)); n = RADAR["frames"]; x = np.zeros((n, 3, 32, 32), np.float32)
        rawf = np.zeros((n, len(r.rx_layout), r.num_chirps, r.num_samples), np.float32)
        for k in range(n):
            v, dv = eng.body(k / r.frame_rate_hz, True); raw, _ = eng.radars["radar1"].frame(v, dv); x[k] = proc.frame(raw); rawf[k] = raw
        out.append((g, S.clip_stats(x, r.v_max_m_s / 16))); f = kin_features(rawf); lp = judge_logp(rawf)
        if lp is not None: f["_judge_lp"] = lp.tolist()
        kin.append((g, f))
    return {"rd": out, "kin": kin}


# ------------------------------------------------------------------ targets
def targets(a):
    from discosim.ifx import stats as S
    from discosim.core import registry
    col = registry.make(PRESET).v_max_m_s / 16; by = {}
    for p in sorted(Path(a.real).rglob("*.npz")):
        if p.parent.name not in CLASSES or p.name.endswith(".tmp.npz"): continue
        z = np.load(p); m = json.loads(str(z["meta"])); u = m.get("person")
        if u not in TRAIN_PEOPLE + VAL_PEOPLE: continue
        if a.per_person_class and sum(1 for c, _ in by.get(u, []) if c == p.parent.name) >= a.per_person_class: continue
        by.setdefault(u, []).append((p.parent.name, S.clip_stats(z["radar1"].astype(np.float32), col)))
    per = {u: S.set_stats(v) for u, v in by.items()}
    train = S.set_stats([x for u in TRAIN_PEOPLE if u in by for x in by[u]]); spread = S.person_spread({u: per[u] for u in TRAIN_PEOPLE if u in per})
    ref = {}
    for u in [u for u in TRAIN_PEOPLE if u in by]:
        rest = S.set_stats([x for v in TRAIN_PEOPLE if v in by and v != u for x in by[v]]); ref[u] = S.score(per[u], rest, spread)[0]
    val = {u: S.score(per[u], train, spread)[0] for u in VAL_PEOPLE if u in per}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    T = {"train": train, "spread": spread, "reference": ref, "reference_median": float(np.median(list(ref.values()))), "val": val,
         "n": {u: len(v) for u, v in by.items()}, "col_ms": col}
    if a.real_raw: T["kin"] = kin_targets(a.real_raw, a.kin_n); print("kinematics reference (each training person vs the others):", T["kin"]["reference"])
    json.dump(T, open(out / "targets.json", "w"), indent=1)
    print("real clips per person:", {u: len(v) for u, v in by.items()})
    print("reference (each training person vs the other four):", {u: round(v, 2) for u, v in ref.items()}, "median", round(float(np.median(list(ref.values()))), 2))
    print("u7 vs training people:", {u: round(v, 2) for u, v in val.items()})


def kin_targets(raw_dir, n=40, room="e1"):
    """raw-IF kinematics of the real training people (tools/ifx_kinematics): class means, person-to-person spread, reference"""
    import glob
    from discosim.tools.ifx_kinematics import features, summarise
    if not glob.glob(os.path.join(raw_dir, "Push_*.npy")) and os.path.isdir(os.path.join(raw_dir, "fulldata")): raw_dir = os.path.join(raw_dir, "fulldata")
    if not glob.glob(os.path.join(raw_dir, "Push_*.npy")): raise SystemExit(f"no <Class>_<room>_<user>_s*.npy recordings in {raw_dir}")
    per = {}
    for u in TRAIN_PEOPLE + VAL_PEOPLE:
        rows = {c: [features(np.load(f)) for f in sorted(glob.glob(os.path.join(raw_dir, f"{c}_{room}_{u}_s*.npy")))[:n]] for c in CLASSES}
        if any(rows.values()): per[u] = rows
    train = summarise({c: [r for u in TRAIN_PEOPLE if u in per for r in per[u][c]] for c in CLASSES})
    pm = {u: summarise(per[u]) for u in TRAIN_PEOPLE if u in per}
    spread = {c: {k: float(max(np.std([_kin_val(pm[u][c][k], k) for u in pm if c in pm[u]]), KIN_FLOOR.get(k, 0.15))) for k in KIN_KEYS} for c in CLASSES}
    ref = {u: kin_score(pm[u], {"train": summarise({c: [r for v in TRAIN_PEOPLE if v in per and v != u for r in per[v][c]] for c in CLASSES}),
                                "spread": spread})[0] for u in pm}
    return {"train": train, "spread": spread, "reference": {u: round(v, 3) for u, v in ref.items()},
            "reference_median": float(np.median(list(ref.values()))), "people": list(per), "room": room, "n": n}


KIN_KEYS = ["range_bin", "dop_early", "dop_late", "dph21", "dph31", "ph21", "ph31", "mov_db"]
KIN_FLOOR = {"mov_db": 1.0}                    # spread floor (dB) - the person-to-person spread of the moving share is tiny


def _kin_val(v, k): return v


def kin_score(sim, kin_t):
    """mean |sim - real| / person spread over classes and kinematic keys (phases compared on the circle)"""
    terms = {}
    for c in CLASSES:
        if c not in sim or c not in kin_t["train"]: continue
        for k in KIN_KEYS:
            d = sim[c][k] - kin_t["train"][c][k]
            if k.startswith(("ph", "dph")): d = float(np.angle(np.exp(1j * d)))
            terms[f"kin:{c}:{k}"] = abs(d) / kin_t["spread"][c][k]
    return (float(np.mean(list(terms.values()))) if terms else 0.0), terms


# ------------------------------------------------------------------ search
def evaluate(params_list, takes, workers, ex=None):
    """each candidate on the full take set; candidates spread over the workers (one candidate's takes split too).
    Takes are split by character so a worker keeps its engine / character between candidates."""
    from discosim.ifx import stats as S
    chars = sorted({c for _, c, _ in takes}); groups = [[t for t in takes if t[1] == c] for c in chars]
    jobs = [(i, (p, g)) for i, p in enumerate(params_list) for g in groups]
    from discosim.tools.ifx_kinematics import summarise
    res = [[] for _ in params_list]; kin = [{c: [] for c in CLASSES} for _ in params_list]; own = ex is None
    ex = ex or ProcessPoolExecutor(workers)
    try:
        for (i, _), r in zip(jobs, ex.map(simulate, [j for _, j in jobs])):
            res[i] += r["rd"]
            for g, f in r["kin"]: kin[i][g].append(f)
    finally:
        if own: ex.shutdown()
    return [(S.set_stats(r), {**summarise(k), **judge_summary(k)}) for r, k in zip(res, kin)]


JUDGE_NLL_CAP = 5.0


def judge_summary(kin_rows):
    """{class: [feature dicts with '_judge_lp']} -> {'_judge': {class: {nll, acc, n, pred}}} (empty without a judge)"""
    out = {}
    for c, rows in kin_rows.items():
        lps = [np.asarray(r["_judge_lp"]) for r in rows if "_judge_lp" in r]
        if not lps: continue
        i = CLASSES.index(c); L = np.stack(lps)
        out[c] = {"nll": float(np.mean(np.minimum(-L[:, i], JUDGE_NLL_CAP))), "acc": float(np.mean(L.argmax(1) == i)), "n": len(lps),
                  "pred": np.bincount(L.argmax(1), minlength=len(CLASSES)).tolist()}
    return {"_judge": out} if out else {}


def judge_score(kin, jw):
    """(weighted mean NLL over classes, per-class terms); 0 without judge data"""
    J = kin.get("_judge") if isinstance(kin, dict) else None
    if not J or not jw: return 0.0, {}
    terms = {f"judge:{c}": jw * v["nll"] for c, v in J.items()}
    return float(np.mean(list(terms.values()))), terms


def judge_line(kin):
    J = kin.get("_judge") if isinstance(kin, dict) else None
    if not J: return ""
    return "judge (real-trained model) accuracy on simulated takes: " + ", ".join(f"{c} {v['acc']:.2f}" for c, v in J.items()) + \
        f"  (mean {np.mean([v['acc'] for v in J.values()]):.2f})"


def clip(p):
    return {k: float(min(max(v, SPACE[k][0]), SPACE[k][1])) for k, v in p.items()}


def run(a):
    from discosim.ifx import stats as S
    out = Path(a.out); T = json.load(open(out / "targets.json")); st_path = out / "state.json"
    st = json.load(open(st_path)) if st_path.exists() else {"best": start_from_calibration(), "best_score": None,
                                                           "steps": {k: v[2] for k, v in SPACE.items()}, "history": [], "evals": 0, "fails": 0}
    st["best"] = {**START, **st["best"]}; st["steps"] = {**{k: v[2] for k, v in SPACE.items()}, **st["steps"]}   # new parameters
    chars = a.chars.split(",") if a.chars else CHARS
    if st.get("chars", CHARS) != chars: st["best_score"] = None; st["chars"] = chars        # new take set: re-score the best
    if st.get("kin_weight", 0.0) != (a.kin_weight if "kin" in T else 0.0):                  # score definition changed: re-score
        st["best_score"] = None; st["kin_weight"] = a.kin_weight if "kin" in T else 0.0
    rng = np.random.default_rng(len(st["history"]) + 17); takes = take_set(chars); t0 = time.time(); lam = max(1, a.workers // len(CHARS))
    ex = ProcessPoolExecutor(a.workers)
    kw = a.kin_weight if "kin" in T else 0.0
    ref_total = T["reference_median"] + kw * (T["kin"]["reference_median"] if kw else 0.0)
    def sc(st_kin):
        stats, kin = st_kin; v, terms = S.score(stats, T["train"], T["spread"])
        if kw:
            kv, kt = kin_score(kin, T["kin"]); v += kw * kv; terms = {**terms, **{k: kw * x for k, x in kt.items()}}
        return v, terms
    if kw: print(f"score = rd statistics + {kw:g} x kinematics; reference = {T['reference_median']:.2f} + {kw:g} x {T['kin']['reference_median']:.2f} = {ref_total:.2f}", flush=True)
    if st["best_score"] is None:
        s = evaluate([st["best"]], takes, a.workers, ex)[0]; st["best_score"], terms = sc(s); st["evals"] += 1
        st["history"].append({"params": st["best"], "score": st["best_score"], "accepted": True, "stage": "start", "worst": sorted(terms.items(), key=lambda x: -x[1])[:5]})
        json.dump(st, open(st_path, "w"), indent=1); print(f"start score {st['best_score']:.2f} (reference median {T['reference_median']:.2f})", flush=True)
    while time.time() - t0 < a.budget_s and st["evals"] < a.max_evals:
        if st["best_score"] <= ref_total and st["evals"] >= a.min_evals: print("converged"); break
        stage = "noise" if st["evals"] < a.stage_evals else "motion" if st["evals"] < 2 * a.stage_evals else "joint"
        keys = [k for k, v in SPACE.items() if stage == "joint" or v[3] == stage]
        cands = []
        for _ in range(lam):
            p = dict(st["best"]); ks = rng.choice(keys, size=min(len(keys), int(rng.integers(1, 4))), replace=False)
            for k in ks: p[k] = p[k] + rng.normal(0, st["steps"][k])
            cands.append(clip(p))
        stats = evaluate(cands, takes, a.workers, ex); st["evals"] += len(cands)
        scored = [(sc(s), p) for s, p in zip(stats, cands)]; (best_s, terms), best_p = min(scored, key=lambda x: x[0][0])
        acc = best_s < st["best_score"] - 1e-3
        for k in keys: st["steps"][k] = float(min(max(st["steps"][k] * (1.25 if acc else 0.92), SPACE[k][2] * 0.15), SPACE[k][2] * 3))
        if acc: st["best"], st["best_score"], st["fails"] = best_p, best_s, 0
        else: st["fails"] += 1
        st["history"].append({"params": best_p, "score": best_s, "accepted": acc, "stage": stage, "worst": sorted(terms.items(), key=lambda x: -x[1])[:5]})
        json.dump(st, open(st_path, "w"), indent=1)
        print(f"eval {st['evals']:3d} [{stage:6s}] cand {best_s:7.2f} best {st['best_score']:7.2f} {'ACCEPT' if acc else '      '} "
              f"(reference {ref_total:.2f})  worst: " + ", ".join(f"{k} {v:.1f}" for k, v in sorted(terms.items(), key=lambda x: -x[1])[:3]), flush=True)
    ex.shutdown(); show(a)


def show(a):
    out = Path(a.out); T = json.load(open(out / "targets.json")); st = json.load(open(out / "state.json"))
    print(f"evals {st['evals']}, best score {st['best_score']:.2f}, reference median {T['reference_median']:.2f}, u7 {T['val']}")
    print("best:", json.dumps({k: round(v, 4) for k, v in st["best"].items()}))
    print("worst terms of the last accepted:", next((h["worst"] for h in reversed(st["history"]) if h["accepted"]), None))


def holdout(a):
    from discosim.ifx import stats as S
    out = Path(a.out); T = json.load(open(out / "targets.json")); st = json.load(open(out / "state.json"))
    hc = a.holdout_chars.split(",") if a.holdout_chars else HOLDOUT_CHARS
    jw = set_judge(a, st)
    s, kin = evaluate([st["best"]], take_set(hc, seeds=(a.holdout_seed,)), a.workers)[0]; v, terms = S.score(s, T["train"], T["spread"])
    kw = st.get("kin_weight", 0.0)
    if kw and "kin" in T: kv, kt = kin_score(kin, T["kin"]); v += kw * kv; terms = {**terms, **{k: kw * x for k, x in kt.items()}}
    jv, jt = judge_score(kin, jw); v += jv; terms = {**terms, **jt}
    st["holdout"] = {"score": v, "terms": terms, "stats": s, "kin": kin, "chars": hc, "seed": a.holdout_seed}; json.dump(st, open(out / "state.json", "w"), indent=1)
    print(f"holdout (fresh characters / seeds): {v:.2f}  vs fixed-set best {st['best_score']:.2f}, reference median {T['reference_median']:.2f}")
    print("largest terms:", ", ".join(f"{k} {x:.1f}" for k, x in sorted(terms.items(), key=lambda x: -x[1])[:6]))
    if judge_line(kin): print("holdout " + judge_line(kin))
    J = kin.get("_judge", {}) if isinstance(kin, dict) else {}
    if J: print("holdout judge predictions per simulated class (Push, Left, Right, Up, Down): " + "; ".join(f"{c} {v['pred']}" for c, v in J.items()))


def write(a):
    import discosim
    from discosim.ifx import takes as T
    out = Path(a.out); st = json.load(open(out / "state.json")); tg = json.load(open(out / "targets.json")); p = st["best"]
    repo = Path(discosim.__file__).resolve().parents[1]
    pre = next(f for f in (repo / "configs" / "sensors").glob("*.json") if PRESET in f.read_text())
    d = json.loads(pre.read_text()); s = d["sensors"][0]
    for k in RADAR_KEYS: s["params"][k] = round(float(p[k]), 4)
    if any(abs(float(p.get(k, 0.0))) > 1e-6 for k in PHASE_KEYS): s["params"]["rx_phase_rad"] = [0.0] + [round(float(p.get(k, 0.0)), 4) for k in PHASE_KEYS]
    s["specs"]["eff_noise_figure_db"] = s["params"]["nf_db"]
    s["description"] = (f"Chirp of the Infineon 60 GHz FMCW radar gesture data set: 58.5-62.5 GHz, 64 samples @ 2 MHz, 32 chirps @ 300 us, 33.3 Hz. "
                        f"Noise floor, chirp jitter (Doppler skirt / near-range residue) and leakage calibrated by tools/ifx_calibrate against the "
                        f"real training people u1 u3-u6 (score {st['best_score']:.2f}, reference {tg['reference_median']:.2f}, holdout "
                        f"{st.get('holdout', {}).get('score', float('nan')):.2f}).")
    pre.write_text(json.dumps(d, indent=1))
    cal = {"tempo": {k: (list(v) if isinstance(v, tuple) else v) for k, v in tempo_of(p).items()},
           "radar": {**{k: p[k] for k in RADAR_KEYS}, "rx_phase_rad": [0.0] + [float(p.get(k, 0.0)) for k in PHASE_KEYS]},
           "kin_weight": st.get("kin_weight", 0.0),
           "score": st["best_score"], "reference_median": tg["reference_median"], "holdout": st.get("holdout", {}).get("score"),
           "evals": st["evals"], "written": time.strftime("%Y-%m-%d %H:%M")}
    (Path(T.__file__).parent / "calibration.json").write_text(json.dumps(cal, indent=1))
    print("wrote", pre, "and", Path(T.__file__).parent / "calibration.json")


# ------------------------------------------------------------------ targeted fit
FIT_KEYS = ["raise_c", "swipe_bulge_m", "reach_c", "dist_scale", "push_out_m", "swipe_amp", "vswipe_amp", "swipe_tilt", "vswipe_lean",
            "hand_dz_c", "vdown_dz_m", "stroke_lo", "idle_c", "chirp_jitter", "hand_gain", "leak_db"]
LOG_KEYS = {"chirp_jitter": 0.4, "hand_gain": 0.25, "clutter_scale": 0.4}     # multiplicative steps (log step)
SWEEP_SHRINK = 0.7            # step factor for parameters that did not help in a sweep
LEAN_LEVEL_MAX = 0.9          # the closed-form step leans vertical swipes at most this far (rad); the sweep may go further


RANGE_BIN_M = 0.0375          # range bin of the data set's chirp (4 GHz): c / 2B


def level_step(p, kin, kin_t, shape=True, hand_range=True):
    """closed-form step -> (new params, mov_db gap in dB, largest angle gap in rad). See the module docstring.
    Also the swipe shape: swipe_tilt by the gap in sweep direction of left / right swipes (angle of (RX2-RX1, RX3-RX1)
    sweep), vswipe_lean so that the RX2-RX1 sweep of up / down swipes shrinks to the real one (cos(lean) scales it)."""
    cs = [c for c in CLASSES if c in kin and c in kin_t["train"]]; R = kin_t["train"]
    d = float(np.mean([kin[c]["mov_db"] - R[c]["mov_db"] for c in cs]))
    q = dict(p); q["leak_db"] = p["leak_db"] + d; q["chirp_jitter"] = p["chirp_jitter"] * 10 ** (-d / 20); gaps = []
    for k, key in zip(PHASE_KEYS, ("ph21", "ph31")):
        g = float(np.angle(np.mean([np.exp(1j * (R[c][key] - kin[c][key])) for c in cs]))); gaps.append(abs(g))
        q[k] = float(np.angle(np.exp(1j * (p[k] + g))))
    tg = []                                                   # sweep direction of the horizontal swipes
    for c in (("SwipeLeft", "SwipeRight") if shape else ()):
        if c in cs and abs(kin[c]["dph31"]) > 0.2 and abs(R[c]["dph31"]) > 0.2:
            sr, ss = np.sign(R[c]["dph31"]), np.sign(kin[c]["dph31"])
            tg.append(math.atan2(sr * R[c]["dph21"], sr * R[c]["dph31"]) - math.atan2(ss * kin[c]["dph21"], ss * kin[c]["dph31"]))
    if tg:
        q["swipe_tilt"] = p.get("swipe_tilt", 0.0) + float(np.mean(tg)); gaps.append(abs(float(np.mean(tg))))
    vs = [c for c in ("SwipeUp", "SwipeDown") if c in cs and shape]     # vertical sweep of the vertical swipes
    if vs and np.mean([abs(kin[c]["dph21"]) for c in vs]) > 0.2:
        r = np.mean([abs(R[c]["dph21"]) for c in vs]) / np.mean([abs(kin[c]["dph21"]) for c in vs])
        lo = math.cos(LEAN_LEVEL_MAX); new = math.acos(float(np.clip(math.cos(p.get("vswipe_lean", 0.0)) * r, lo, 1.0)))
        gaps.append(abs(new - p.get("vswipe_lean", 0.0))); q["vswipe_lean"] = new
    if hand_range:                                            # hand distance: swipes via the reach, pushes via the push depth
        sw = [c for c in ("SwipeLeft", "SwipeRight", "SwipeUp", "SwipeDown") if c in cs]
        if sw:
            gs = float(np.mean([R[c]["range_bin"] - kin[c]["range_bin"] for c in sw]))     # > 0: simulated hand too close
            if abs(gs) > 0.5:
                dr = -gs * RANGE_BIN_M; q["reach_c"] = p["reach_c"] + dr; gaps.append(abs(gs) / 10)
            else: dr = 0.0
            if "Push" in cs:
                gp = R["Push"]["range_bin"] - kin["Push"]["range_bin"]
                eff = max(0.2, p.get("push_amp", 1.0) * p.get("amp_c", 1.0))           # push displacement = push_amp x amp x shape
                dp = (-dr - gp * RANGE_BIN_M) / eff                                    # keep the push peak where the real one is
                if abs(gp) > 0.5 or abs(dr) > 0: q["push_out_m"] = p["push_out_m"] + dp; gaps.append(abs(gp) / 10)
    return clip(q), d, max(gaps)


def step_candidates(p, steps, keys):
    """[(key, direction, params)] one step up and down per key"""
    out = []
    for k in keys:
        for sgn in (1, -1):
            q = dict(p); q[k] = p[k] * math.exp(sgn * steps[k]) if k in LOG_KEYS else p[k] + sgn * steps[k]; q = clip(q)
            if abs(q[k] - p[k]) > 1e-9: out.append((k, sgn, q))
    return out


def sweep_update(p, base, tried, steps, keys):
    """tried: [(key, direction, params, score)] -> (combined params or None, improved keys); adapts steps in place"""
    good = {}
    for k, sgn, q, v in tried:
        if v < base - 1e-3 and (k not in good or v < good[k][1]): good[k] = (q[k], v)
    for k in keys:
        lo = (LOG_KEYS[k] if k in LOG_KEYS else SPACE[k][2]) * 0.1; hi = (LOG_KEYS[k] if k in LOG_KEYS else SPACE[k][2]) * 2
        steps[k] = float(min(max(steps[k] * (1.2 if k in good else SWEEP_SHRINK), lo), hi))
    if len(good) < 2: return None, list(good)
    q = dict(p); q.update({k: v for k, (v, _) in good.items()}); return clip(q), list(good)


def kin_table(kin, kin_t):
    keys = KIN_KEYS
    print("kinematics real / sim per class:")
    for c in CLASSES:
        if c in kin and c in kin_t["train"]:
            print(f"  {c:10s} " + "  ".join(f"{k} {kin_t['train'][c][k]:+.2f}/{kin[c][k]:+.2f}" for k in keys))
    if judge_line(kin): print(judge_line(kin))


def set_judge(a, st):
    """judge path + weight from the arguments (or the state, for holdout); sets DISCOSIM_IFX_JUDGE for the worker processes"""
    p = getattr(a, "judge", "") or st.get("judge", "")
    if p and not Path(p).exists(): raise SystemExit(f"judge not found: {p}")
    jw = (a.judge_weight if getattr(a, "judge", "") else st.get("judge_weight", 0.0)) if p else 0.0
    st["judge"], st["judge_weight"] = (str(Path(p).resolve()) if p else ""), jw
    if p: os.environ["DISCOSIM_IFX_JUDGE"] = st["judge"]
    else: os.environ.pop("DISCOSIM_IFX_JUDGE", None)
    return jw


def fit(a):
    import shutil
    from discosim.ifx import stats as S
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if not (out / "targets.json").exists():
        if not a.targets: raise SystemExit(f"no {out / 'targets.json'}: run targets (with --real-raw) or pass --targets <dir>/targets.json")
        shutil.copy(a.targets, out / "targets.json")
    T = json.load(open(out / "targets.json"))
    if "kin" not in T: raise SystemExit("targets.json has no kinematics: re-run targets with --real-raw")
    st_path = out / "state.json"
    st = json.load(open(st_path)) if st_path.exists() else {"best": start_from_calibration(), "best_score": None, "history": [], "evals": 0}
    st["best"] = {**START, **st["best"]}
    fs = st.setdefault("fit", {"phase": "level", "level_iter": 0, "sweep": 0, "steps": {}})
    fs["steps"] = {**{k: LOG_KEYS.get(k, SPACE[k][2]) for k in FIT_KEYS}, **fs["steps"]}
    chars = a.chars.split(",") if a.chars else CHARS; seeds = tuple(int(s) for s in a.seeds.split(","))
    takes = take_set(chars, seeds); kw = a.kin_weight; st["kin_weight"] = kw; st["chars"] = chars
    jw = set_judge(a, st)
    ref_total = T["reference_median"] + kw * T["kin"]["reference_median"]
    def sc(s):
        stats, kin = s; v, terms = S.score(stats, T["train"], T["spread"]); kv, kt = kin_score(kin, T["kin"]); jv, jt = judge_score(kin, jw)
        return v + kw * kv + jv, {**terms, **{k: kw * x for k, x in kt.items()}, **jt}
    def save(): json.dump(st, open(st_path, "w"), indent=1)
    def worst(terms, n=4): return sorted(terms.items(), key=lambda x: -x[1])[:n]
    print(f"fit: {len(takes)} takes per candidate ({len(chars)} characters x 5 classes x {len(seeds)} seeds); "
          f"reference {T['reference_median']:.2f} + {kw:g} x {T['kin']['reference_median']:.2f} = {ref_total:.2f}"
          + (f"; judge {st['judge']} weight {jw:g} (the reference has no judge term: use the holdout and the judge accuracy)" if jw else ""), flush=True)
    ex = ProcessPoolExecutor(a.workers); t0 = time.time()
    if st.get("score_def") != [kw, jw, st.get("judge", "")] and fs["phase"] == "sweep":   # score changed since the last run
        s = evaluate([st["best"]], takes, a.workers, ex)[0]; st["evals"] += 1; st["best_score"] = sc(s)[0]
        print(f"re-scored the best with the new score definition: {st['best_score']:.2f}", flush=True)
    st["score_def"] = [kw, jw, st.get("judge", "")]
    try:
        while fs["phase"] == "level":                                    # 1. closed form
            s = evaluate([st["best"]], takes, a.workers, ex)[0]; st["evals"] += 1; v, terms = sc(s)
            fs.setdefault("start_score", v); st["best_score"] = v
            prev = fs.get("level_prev")
            if prev and v > prev["score"] + a.level_max_worse:       # the closed-form step made it worse: undo it, go to the sweep
                print(f"level {fs['level_iter']}: score {v:.2f} worse than {prev['score']:.2f}: step undone", flush=True)
                if judge_line(s[1]): print("  " + judge_line(s[1]), flush=True)
                st["best"], st["best_score"] = prev["params"], prev["score"]; fs["phase"] = "sweep"; save(); break
            fs["level_prev"] = {"params": st["best"], "score": v}
            q, d, g = level_step(st["best"], s[1], T["kin"], shape=a.shape_closed_form, hand_range=not a.no_range_step)
            st["history"].append({"params": st["best"], "score": v, "accepted": True, "stage": f"level{fs['level_iter']}", "worst": worst(terms, 5)})
            print(f"level {fs['level_iter']}: score {v:.2f}  mov_db gap {d:+.1f} dB  angle gap {g:.2f} rad  "
                  f"leak {st['best']['leak_db']:.1f} dB jitter {st['best']['chirp_jitter']:.4f} tilt {st['best'].get('swipe_tilt', 0):+.2f} "
                  f"lean {st['best'].get('vswipe_lean', 0):.2f}  worst: "
                  + ", ".join(f"{k} {x:.1f}" for k, x in worst(terms, 3)), flush=True)
            if judge_line(s[1]): print("  " + judge_line(s[1]), flush=True)
            if (abs(d) < a.level_tol_db and g < 0.1) or fs["level_iter"] >= a.level_iters:
                fs["phase"] = "sweep"; kin_table(s[1], T["kin"])
            else:
                st["best"] = q; fs["level_iter"] += 1
            save()
        while fs["sweep"] < a.sweeps and time.time() - t0 < a.budget_s:   # 2. coordinate search
            if st["best_score"] <= ref_total and not a.past_reference and not jw: print("converged (at or below the person-to-person reference)"); break
            keys = [k for k in FIT_KEYS if fs["steps"][k] > (LOG_KEYS.get(k, SPACE[k][2])) * 0.1 + 1e-12]
            if not keys: print("all steps at their minimum"); break
            cands = step_candidates(st["best"], fs["steps"], keys)
            res = evaluate([q for _, _, q in cands], takes, a.workers, ex); st["evals"] += len(cands)
            scored = [(k, sgn, q, *sc(s)) for (k, sgn, q), s in zip(cands, res)]
            base = st["best_score"]; combo, good = sweep_update(st["best"], base, [(k, sgn, q, v) for k, sgn, q, v, _ in scored], fs["steps"], keys)
            k1, _, q1, v1, t1 = min(scored, key=lambda x: x[3]); new, new_v, new_t, how = q1, v1, t1, f"single {k1}"
            if combo is not None:
                cs = evaluate([combo], takes, a.workers, ex)[0]; st["evals"] += 1; cv, ct = sc(cs)
                if cv < new_v: new, new_v, new_t, how = combo, cv, ct, "combined " + "+".join(good)
            acc = new_v < base - 1e-3
            if acc: st["best"], st["best_score"] = new, new_v
            fs["sweep"] += 1
            st["history"].append({"params": new, "score": new_v, "accepted": acc, "stage": f"sweep{fs['sweep']}", "worst": worst(new_t, 5)})
            save()
            jl = judge_line(evaluate([st["best"]], takes, a.workers, ex)[0][1]) if jw and acc and a.judge_every else ""
            print(f"sweep {fs['sweep']:2d}: {len(cands)} candidates, best {st['best_score']:.2f} ({how}{'' if acc else ', rejected'}; "
                  f"improving: {', '.join(good) or 'none'})  worst: " + ", ".join(f"{k} {x:.1f}" for k, x in worst(new_t, 3)), flush=True)
            if jl: print("  " + jl, flush=True)
        s = evaluate([st["best"]], takes, a.workers, ex)[0]; kin_table(s[1], T["kin"])
    finally:
        ex.shutdown()
    print(f"fit: start {fs.get('start_score', float('nan')):.2f} -> best {st['best_score']:.2f} (reference {ref_total:.2f}), {st['evals']} evaluations")
    show(a)
    if not a.no_holdout: holdout(a)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["targets", "run", "show", "holdout", "write", "fit"])
    ap.add_argument("--real", default=""); ap.add_argument("--out", default="outputs/ifx/calibration")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1)); ap.add_argument("--budget-s", type=float, default=900)
    ap.add_argument("--max-evals", type=int, default=150); ap.add_argument("--min-evals", type=int, default=20)
    ap.add_argument("--stage-evals", type=int, default=24); ap.add_argument("--per-person-class", type=int, default=0)
    ap.add_argument("--chars", default="", help="search characters (default CHARS)"); ap.add_argument("--holdout-chars", default="")
    ap.add_argument("--holdout-seed", type=int, default=3)
    ap.add_argument("--real-raw", default="", help="targets: the real .npy recordings (60ghzFMCW/fulldata) for the raw-IF kinematics")
    ap.add_argument("--kin-n", type=int, default=40, help="targets: real recordings per person and class for the kinematics")
    ap.add_argument("--kin-weight", type=float, default=1.0, help="run: weight of the kinematics in the score (0 = rd statistics only)")
    ap.add_argument("--targets", default="", help="fit: copy this targets.json into --out if it has none")
    ap.add_argument("--seeds", default="1,2", help="fit: take seeds per character and class (more = less noise, slower)")
    ap.add_argument("--sweeps", type=int, default=12, help="fit: coordinate sweeps (each ~2 x 15 candidates)")
    ap.add_argument("--level-iters", type=int, default=3); ap.add_argument("--level-tol-db", type=float, default=1.0)
    ap.add_argument("--no-holdout", action="store_true", help="fit: skip the holdout check at the end")
    ap.add_argument("--judge", default="", help="fit / holdout: TorchScript judge (Crossattention ifx_poc_models.py export-judge)")
    ap.add_argument("--judge-weight", type=float, default=1.0, help="fit: weight of the judge's per-class NLL in the score")
    ap.add_argument("--judge-every", action="store_true", help="fit: print the judge accuracy after every accepted sweep (one extra evaluation)")
    ap.add_argument("--shape-closed-form", action="store_true", help="fit: closed-form swipe tilt / vertical lean in the level step")
    ap.add_argument("--no-range-step", action="store_true", help="fit: no closed-form hand distance (reach / push depth) in the level step")
    ap.add_argument("--level-max-worse", type=float, default=0.3, help="fit: undo a level step that raises the score by more than this")
    ap.add_argument("--past-reference", action="store_true", help="fit: keep sweeping after reaching the reference (the fixed set is "
                    "optimistic: check the holdout)")
    a = ap.parse_args(argv)
    {"targets": targets, "run": run, "show": show, "holdout": holdout, "write": write, "fit": fit}[a.cmd](a)


if __name__ == "__main__":
    main()
