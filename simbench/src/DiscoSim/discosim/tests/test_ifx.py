"""Infineon 60 GHz gesture data set: names, preset, DSP shape, one simulated take (radar only)."""
import json
import numpy as np
from discosim.ifx import dataset
from discosim.ifx.process import Processor


def test_parse_names():
    r = dataset.parse("SwipeLeft_e3_u4_s12.npy")
    assert (r["gesture"], r["room"], r["person"]) == ("SwipeLeft", "e3", "u4")
    assert dataset.LABELS["Background"] == 5 and len(dataset.CLASSES) == 5


def test_batches_class_balanced():
    from discosim.tools.ifx_clips import plan, CLASSES
    P = plan(CLASSES, ["a", "b", "c"], 2, 0); b0 = P[:12]
    assert len(P) == 36 and sorted({x[0] for x in b0}) == sorted(CLASSES) and {x[1] for x in b0} == {"a", "b"}


def test_preset():
    from discosim.core import registry
    assert not [m for m in registry.check() if "ifx" in m]
    c = registry.make("bgt60tr13c_ifx_gesture")
    assert c.has_rd32 and c.num_samples == 64 and c.num_chirps == 32 and abs(c.frame_rate_hz - 33.33) < 0.01


def test_processor_shape():
    raw = np.random.default_rng(0).normal(size=(3, 32, 64)).astype(np.float32)
    x = Processor(32, 64, 3).frame(raw)
    assert x.shape == (3, 32, 32) and np.isfinite(x).all()


def test_sim_take_radar_only():
    from discosim.tools import ifx_clips
    eng = ifx_clips.make_engine("dad_bod")
    res = ifx_clips.run_take(eng, "SwipeRight", "dad_bod", 7, mods=(), save_raw=True, clocks=("sync", "async"))
    out = res["sync"]; asy = res["async"]
    assert asy["radar1"].shape == (100, 3, 32, 32) and asy["radar2"].shape == (100, 3, 32, 32)
    assert np.all(np.diff(asy["ts_radar1_host"]) > 0) and np.std(np.diff(asy["ts_radar1_host"])) > 1e-3     # irregular arrival
    assert 0 < asy["radar2_miss"].mean() < 1 and json.loads(asy["meta"])["clock"] == "async"
    assert out["radar1"].shape == (100, 3, 32, 32) and out["raw"].shape == (100, 3, 32, 64)
    assert out["radar2"].shape == (100, 3, 32, 32) and out["radar2_miss"].sum() == 0 and out["raw2"].shape == (100, 3, 32, 64)
    assert np.abs(np.diff(out["radar2"], axis=0)).mean() > 0.005 and not np.allclose(out["radar1"], out["radar2"])
    m = json.loads(out["meta"]); s = out["stroke"]
    assert int(out["label"]) == 2 and 0 <= s[0] < s[1] < 100 and m["take"]["label"] == "SwipeRight"
    assert np.abs(np.diff(out["radar1"], axis=0)).mean() > 0.005          # the arm moves the range-Doppler map


def test_stats_and_score():
    from discosim.ifx import stats as S
    rng = np.random.default_rng(0)
    x = rng.random((100, 3, 32, 32)).astype(np.float32) * 0.002
    for k in range(30, 60): x[k, :, 20, 6 + k % 20] = 1.0                                          # a bright cell moving in Doppler
    s = S.clip_stats(x, 0.26)
    assert set(S.SCALARS) <= set(s) and abs(sum(s["peak_rows"]) - 1) < 1e-6 and s["moving_frames"] > 0 and s["peak_speed"] > 0
    agg = S.set_stats([("Push", s), ("Push", s)]); v, t = S.score(agg, agg, {})
    assert v == 0.0 and all(x == 0 for x in t.values())


def test_radar_options_default_off():
    """chirp_jitter / noise_frame_rho at 0 must leave the radar output unchanged (same seed, same body)"""
    from discosim.core import registry
    from discosim.tools import ifx_clips as C
    eng = C.make_engine("dad_bod"); r = registry.make("bgt60tr13c_ifx_gesture", name="radar1")
    r.position, r.look_at = [0.0, 0.0, 1.1], [1.0, 0.0, 1.1]; r.chirp_jitter = 0.0; r.noise_frame_rho = 0.0
    eng.cfg.radars = [r]; eng.seed = 3; eng.rebuild_radars(); v, dv = eng.body(1.0, True)
    a = eng.radars["radar1"].frame(v, dv)[0]
    eng.rebuild_radars(); b = eng.radars["radar1"].frame(v, dv)[0]
    assert np.array_equal(a, b)
    r.chirp_jitter = 0.02; eng.rebuild_radars(); c = eng.radars["radar1"].frame(v, dv)[0]
    assert not np.array_equal(a, c)


def test_calibration_parameters_map_to_tempo():
    from discosim.tools.ifx_calibrate import START, tempo_of, SPACE
    t = tempo_of(START)
    assert t["stroke_scale"][1] > t["stroke_scale"][0] and 0 <= t["p_raised"] <= 1 and set(START) == set(SPACE)


def test_convert_recording(tmp_path=None):
    import tempfile, json
    from pathlib import Path
    from discosim.ifx.process import convert_recording
    d = Path(tempfile.mkdtemp()); raw = (np.random.default_rng(1).random((100, 3, 32, 64)) * 4095).astype(np.float32)
    np.save(d / "Push_e1_u2_s3.npy", raw)
    rec = {"file": str(d / "Push_e1_u2_s3.npy"), "gesture": "Push", "person": "u2", "room": "e1", "sample": 3, "name": "Push_e1_u2_s3"}
    assert convert_recording(rec, d / "out" / "x.npz", np.float16)
    z = np.load(d / "out" / "x.npz")
    assert z["radar1"].dtype == np.float16 and z["radar1"].shape == (100, 3, 32, 32) and z["radar2_miss"].all() and json.loads(str(z["meta"]))["person"] == "u2"
    assert not convert_recording(rec, d / "out" / "x.npz")                   # existing file is kept


def test_hand_gain_default_off_and_calibration_loaded():
    from discosim.core.config import RadarConfig
    from discosim.ifx import takes
    assert RadarConfig().hand_gain == 1.0 and RadarConfig().chirp_jitter == 0.0
    assert takes.TEMPO["push_amp"] != 1.0 or takes.TEMPO["swipe_amp"] != 1.0      # ifx/calibration.json applied


def test_provenance_and_raw_reps():
    from discosim.tools import ifx_clips
    pv = ifx_clips.provenance()
    assert pv["motion_source"] == "procedural-calibrated" and len(pv["calibration"]["sha1"]) == 12
    assert ifx_clips.seed_of("Push", "dad_bod", 0) == ifx_clips.plan(["Push"], ["dad_bod"], 1, 0)[0][2]


def test_jobs_args_parse():
    """the GUI data-set dialog (tools/ifx_jobs) builds arguments tools/ifx_clips accepts; 'none' raw reps; size estimate"""
    import contextlib, io, tempfile
    from discosim.tools import ifx_clips
    from discosim.tools.ifx_jobs import Options, shard_args, command_line, estimate
    with tempfile.TemporaryDirectory() as d:
        for o in (Options(out=d, reps=1, characters="dad_bod", shards=2), Options(out=d, reps=2, characters="dad_bod", raw_reps="none",
                                                                                 clocks=["sync"], modalities=["rgb"], raw_radars=["radar1", "radar2"])):
            for a in shard_args(o):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf): ifx_clips.main(a + ["--batch-size", "1000", "--list"])
                assert "takes (1 characters" in buf.getvalue(), buf.getvalue()
            assert "discosim.tools.ifx_clips" in command_line(o)
    e = estimate(Options(), 40); assert e["takes"] == 600 and 2000 < e["mb"] < 4000, e     # measured: 2.7 GB for this set
    return f"{len(shard_args(Options(shards=4)))} shards, default 40-character set ~{e['mb'] / 1024:.1f} GB"


def test_swipe_tilt_default_unchanged_and_tilts():
    import math
    from discosim.avatar import gesture as G
    P0, b = np.zeros(3), np.array([1.0, 0, 0])
    p0 = G.target_motion("swipe_left", 0.0, 1.0, P0, b)[0] if "swipe_left" in G.STAND_GESTURES else None
    name = next(n for n, v in G.STAND_GESTURES.items() if v[3] == "swipe_left")
    a = G.target_motion(name, 0.0, 1.0, P0, b)[0]; assert abs(a[2]) < 1e-9          # default: horizontal
    old = G.TARGET_SHAPE["swipe_tilt"]; G.TARGET_SHAPE["swipe_tilt"] = 0.5
    try:
        e0, e1 = G.target_motion(name, 0.0, 1.0, P0, b)[0], G.target_motion(name, 1.0, 1.0, P0, b)[0]
        assert e1[2] - e0[2] > 0 and abs(math.atan2(e1[2] - e0[2], np.linalg.norm((e1 - e0)[:2])) - 0.5) < 1e-6
    finally:
        G.TARGET_SHAPE["swipe_tilt"] = old


def _kin(mov, ph21, ph31, rng=10.0):
    from discosim.tools.ifx_calibrate import CLASSES, KIN_KEYS
    return {c: {**{k: 0.0 for k in KIN_KEYS}, "range_bin": rng, "mov_db": mov, "ph21": ph21, "ph31": ph31} for c in CLASSES}


def test_fit_level_step_closed_form():
    from discosim.tools import ifx_calibrate as C
    p = dict(C.START, leak_db=-59.0, chirp_jitter=0.009, rx_ph21=0.0, rx_ph31=0.1)
    q, d, g = C.level_step(p, _kin(-20.0, -0.3, -0.5), {"train": _kin(-37.0, -0.9, 0.6)})
    assert abs(d - 17.0) < 1e-9 and abs(q["leak_db"] + 42.0) < 1e-9 and abs(q["chirp_jitter"] - 0.009 / 10 ** (17 / 20)) < 1e-12
    assert abs(q["rx_ph21"] + 0.6) < 1e-9 and abs(q["rx_ph31"] - 1.2) < 1e-9 and abs(g - 1.1) < 1e-9


def test_fit_sweep_steps_and_combination():
    from discosim.tools import ifx_calibrate as C
    p = dict(C.START); steps = {"reach_c": 0.04, "chirp_jitter": 0.4, "push_out_m": 0.05}
    cands = C.step_candidates(p, steps, list(steps))
    assert len(cands) == 6 and any(k == "chirp_jitter" and abs(q[k] - p[k] * np.exp(0.4)) < 1e-12 for k, s, q in cands)
    tried = [(k, s, q, 1.0 if (k, s) in {("reach_c", 1), ("chirp_jitter", -1)} else 3.0) for k, s, q in cands]
    combo, good = C.sweep_update(p, 2.0, tried, steps, list(steps))
    assert sorted(good) == ["chirp_jitter", "reach_c"] and combo["reach_c"] > p["reach_c"] and combo["chirp_jitter"] < p["chirp_jitter"]
    assert abs(steps["push_out_m"] - 0.05 * C.SWEEP_SHRINK) < 1e-12 and abs(steps["reach_c"] - 0.048) < 1e-12


def test_fit_end_to_end_with_stand_in_simulator(tmp_path=None):
    """fit on a toy simulator: mov_db follows the leakage, phases follow the offsets, range follows the reach"""
    import tempfile, pathlib
    from discosim.tools import ifx_calibrate as C
    out = pathlib.Path(tmp_path or tempfile.mkdtemp())
    real = _kin(-37.0, -0.9, 0.6, rng=12.6); spread = {c: {k: 1.0 for k in C.KIN_KEYS} for c in C.CLASSES}
    rd = {"all": {"x": 0.0}}
    json.dump({"train": rd, "spread": {}, "reference_median": 0.0, "val": {}, "kin": {"train": real, "spread": spread, "reference_median": 0.05}},
              open(out / "targets.json", "w"))
    def fake_eval(ps, takes, workers, ex=None):
        return [(rd, _kin(-20.0 - (p["leak_db"] + 59.0), -0.3 + p["rx_ph21"], -0.5 + p["rx_ph31"], rng=10 + 20 * (0.39 - p["reach_c"]))) for p in ps]
    saved = (C.evaluate, C.start_from_calibration, C.ProcessPoolExecutor)
    class _Ex:
        def __init__(self, *a): pass
        def shutdown(self): pass
    import discosim.ifx.stats as S; s_saved = S.score; S.score = lambda sim, real_, spread_: (0.0, {})
    C.evaluate, C.start_from_calibration, C.ProcessPoolExecutor = fake_eval, (lambda: dict(C.START, leak_db=-59.0, chirp_jitter=0.009)), _Ex
    try:
        C.main(["fit", "--out", str(out), "--sweeps", "8", "--workers", "1", "--no-holdout", "--budget-s", "60"])
    finally:
        C.evaluate, C.start_from_calibration, C.ProcessPoolExecutor = saved; S.score = s_saved
    st = json.load(open(out / "state.json")); b = st["best"]
    assert abs(b["leak_db"] + 42.0) < 0.5 and abs(b["rx_ph21"] + 0.6) < 0.05 and abs(b["rx_ph31"] - 1.1) < 0.05
    assert b["reach_c"] < C.START["reach_c"] and st["best_score"] < st["history"][0]["score"]


def test_fit_level_step_tilt_and_lean():
    """real left / right swipes sweep both antenna pairs (tilted), real up / down barely sweep RX2-RX1"""
    import math
    from discosim.tools import ifx_calibrate as C
    real = _kin(-37.0, 0.0, 0.0); sim = _kin(-37.0, 0.0, 0.0)
    real["SwipeLeft"].update(dph21=1.17, dph31=1.80); real["SwipeRight"].update(dph21=-1.15, dph31=-1.83)
    sim["SwipeLeft"].update(dph21=0.0, dph31=1.0); sim["SwipeRight"].update(dph21=0.0, dph31=-1.1)
    real["SwipeUp"].update(dph21=0.30); real["SwipeDown"].update(dph21=0.26); sim["SwipeUp"].update(dph21=1.25); sim["SwipeDown"].update(dph21=-1.24)
    p = dict(C.START, swipe_tilt=0.0, vswipe_lean=0.0)
    q, d, g = C.level_step(p, sim, {"train": real})
    want_t = 0.5 * (math.atan2(1.17, 1.8) + math.atan2(1.15, 1.83))
    assert abs(q["swipe_tilt"] - want_t) < 1e-9 and 0.5 < q["swipe_tilt"] < 0.6
    assert abs(q["vswipe_lean"] - C.LEAN_LEVEL_MAX) < 1e-9          # ratio 0.22 asks for more: capped
    assert g >= q["vswipe_lean"] - 1e-9


def test_vswipe_lean_default_unchanged_and_leans_away():
    from discosim.avatar import gesture as G
    P0, b = np.zeros(3), np.array([1.0, 0, 0])
    up = next(n for n, v in G.STAND_GESTURES.items() if v[3] == "swipe_up")
    a0, a1 = G.target_motion(up, 0.0, 1.0, P0, b)[0], G.target_motion(up, 1.0, 1.0, P0, b)[0]
    assert abs((a1 - a0)[0]) < 1e-9                       # default: no radial component
    old = G.TARGET_SHAPE["vswipe_lean"]; G.TARGET_SHAPE["vswipe_lean"] = 0.6
    try:
        e0, e1 = G.target_motion(up, 0.0, 1.0, P0, b)[0], G.target_motion(up, 1.0, 1.0, P0, b)[0]
        assert (e1 - e0)[2] > 0 and (e1 - e0)[0] < 0      # goes up and away from the radar (b points to the radar)
    finally:
        G.TARGET_SHAPE["vswipe_lean"] = old


def test_judge_summary_and_score():
    """per-class NLL (capped) / accuracy of a real-trained judge on simulated takes; no judge -> no term"""
    from discosim.tools import ifx_calibrate as C
    lp = lambda i, p: np.log(np.where(np.arange(5) == i, p, (1 - p) / 4))
    rows = {c: [{"_judge_lp": lp(C.CLASSES.index(c), 0.9).tolist()}] * 2 for c in C.CLASSES}
    rows["SwipeLeft"] = [{"_judge_lp": lp(3, 0.999999).tolist()}, {"_judge_lp": lp(1, 0.9).tolist()}]   # one taken for Up
    J = C.judge_summary(rows)["_judge"]
    assert abs(J["Push"]["nll"] + np.log(0.9)) < 1e-9 and J["Push"]["acc"] == 1.0 and J["SwipeLeft"]["acc"] == 0.5
    assert abs(J["SwipeLeft"]["nll"] - 0.5 * (C.JUDGE_NLL_CAP - np.log(0.9))) < 1e-6 and J["SwipeLeft"]["pred"] == [0, 1, 0, 1, 0]
    v, terms = C.judge_score({"_judge": J}, 2.0)
    assert abs(v - np.mean([2 * J[c]["nll"] for c in C.CLASSES])) < 1e-9 and set(terms) == {f"judge:{c}" for c in C.CLASSES}
    assert C.judge_score({}, 2.0) == (0.0, {}) and C.judge_summary({c: [{}] for c in C.CLASSES}) == {}
    assert "SwipeLeft 0.50" in C.judge_line({"_judge": J})


def test_level_step_shape_off_keeps_tilt():
    from discosim.tools import ifx_calibrate as C
    real = _kin(-37.0, 0.0, 0.0); sim = _kin(-37.0, 0.0, 0.0)
    real["SwipeLeft"].update(dph21=1.17, dph31=1.80); sim["SwipeLeft"].update(dph21=0.0, dph31=1.0)
    real["SwipeUp"].update(dph21=0.30); sim["SwipeUp"].update(dph21=1.25)
    q, _, _ = C.level_step(dict(C.START), sim, {"train": real}, shape=False)
    assert q["swipe_tilt"] == C.START["swipe_tilt"] and q["vswipe_lean"] == C.START["vswipe_lean"]


def test_level_step_hand_range():
    """simulated swipes 3 bins too close -> reach 11 cm shorter; push peak kept at the real push distance"""
    from discosim.tools import ifx_calibrate as C
    real = _kin(-37.0, 0.0, 0.0, rng=12.6); sim = _kin(-37.0, 0.0, 0.0, rng=9.6)
    real["Push"]["range_bin"] = 6.2; sim["Push"]["range_bin"] = 7.2
    p = dict(C.START, reach_c=0.30, push_out_m=0.28, push_amp=0.6, amp_c=1.0)
    q, _, g = C.level_step(p, sim, {"train": real}, shape=False)
    assert abs(q["reach_c"] - (0.30 - 3 * 0.0375)) < 1e-9
    assert abs(q["push_out_m"] - (0.28 + (3 * 0.0375 + 1.0 * 0.0375) / 0.6)) < 1e-9 and g >= 0.3 - 1e-9
    q2, _, _ = C.level_step(p, sim, {"train": real}, shape=False, hand_range=False)
    assert q2["reach_c"] == 0.30 and q2["push_out_m"] == 0.28
