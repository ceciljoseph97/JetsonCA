"""Sensor timing model (core/timing.py) and the timing check (tools/timing_check.py); numpy only, no rendering."""
import numpy as np
from discosim.core.timing import TimingModel, resolve
from discosim.tools.timing_check import sensor_stats, pair_stats, recover_clock


def test_global_sync_is_the_old_grid():
    m = TimingModel({"global_sync": True}); s = m.schedule("radar1", 3.0, 10.0)
    assert m.ideal and len(s["k"]) == 30 and np.allclose(s["t_capture"], np.arange(30) / 3.0) and np.allclose(s["t_host"], s["t_capture"])
    assert s["kept"].all()
    d = TimingModel({}).stack([("radar1", 3.0), ("radar2", 3.0)], 60.0)
    assert d["radar1"]["spec"].clock == "own" and abs(d["radar1"]["offset_s"] - d["radar2"]["offset_s"]) > 1e-4
    p = TimingModel({"sensors": {"radar2": {"sync": True}}}).stack([("radar1", 3.0), ("radar2", 3.0)], 10.0)
    assert p["radar2"]["spec"].clock == "system" and np.allclose(p["radar2"]["t_capture"], np.arange(30) / 3.0) and p["radar1"]["spec"].clock == "own"
    return "global sync = k / rate grid; default = own clock per sensor (different phases); per-sensor sync works"


def test_realistic_stack():
    S = TimingModel({"profile": "realistic", "seed": 3}).stack([("radar1", 3.0), ("radar2", 3.0), ("camera_rgb", 7.4), ("depth", 7.4), ("thermal", 7.4)], 600.0)
    for n, s in S.items():
        assert np.all(np.diff(s["t_host"]) > 0), f"{n}: host stamps not monotonic"
        assert np.all(s["t_host"] >= s["t_capture"] - 1e-9), f"{n}: negative latency"
    assert np.allclose(S["depth"]["t_capture"], S["camera_rgb"]["t_capture"]), "depth must ride the rgb trigger"
    assert S["radar2"]["spec"].clock == "follow" and S["radar2"]["spec"].share_host, "realistic: radar2 locked to radar1 (bench pair)"
    assert np.allclose(S["radar2"]["t_capture"], S["radar1"]["t_capture"])
    lost = {n: 100 * (1 - s["kept"].mean()) for n, s in S.items()}
    assert lost["radar1"] == 0 and lost["radar2"] == 0 and 0.5 < lost["camera_rgb"] < 6, lost
    U = TimingModel({"profile": "realistic", "seed": 3, "sensors": {"radar2": {"trigger": False}}}).stack([("radar1", 3.0), ("radar2", 3.0)], 60.0)
    assert U["radar2"]["spec"].clock == "own" and abs(U["radar1"]["offset_s"] - U["radar2"]["offset_s"]) > 1e-4, "unlocked radar2: own clock"
    O = TimingModel({"profile": "realistic", "sensors": {"radar2": {"offset_ms": 40.0}}}); assert not O.triggered("radar2"), "own clock settings unlock"
    I = TimingModel({}); assert not I.triggered("radar2") and I.spec("radar2").clock == "own", "default (ideal transport): radars unsynced"
    X = TimingModel({"profile": "realistic", "sensors": {"radar1": "bgt60_usb_stress", "radar2": {"preset": "bgt60_usb_stress", "trigger": False}}})
    Y = X.stack([("radar1", 3.0), ("radar2", 3.0)], 600.0); assert all(0.2 < 100 * (1 - Y[n]["kept"].mean()) < 4 for n in Y), "stress preset loses frames"
    th = TimingModel({"sensors": {"thermal": {"rate_hz": 8.7}}}).schedule("thermal", 7.4, 10.0); assert th["rate_hz"] == 8.7 and th["spec"].clock == "own"
    return "radar2 locked to radar1, depth follows rgb, unlock / stress presets work, host stamps monotonic, losses " + ", ".join(f"{n} {v:.1f} %" for n, v in lost.items())


def test_drift_and_presets():
    s = TimingModel({"sensors": {"radar1": {"clock": "own", "drift_ppm": 500}}}).schedule("radar1", 2.0, 1000.0)
    span = s["t_capture"][-1] - s["t_capture"][0]; dev = s["t_device"][-1] - s["t_device"][0]
    assert abs(span / dev - 1 - 500e-6) < 1e-9
    st = resolve(["bgt60_usb", "windows_host"]); assert st.quantize_ms == 15.625 and st.clock == "own"
    q = TimingModel({"sensors": {"radar1": ["bgt60_usb", "windows_host"]}}).schedule("radar1", 3.0, 60.0)
    assert np.allclose(np.round(q["t_host"] / 0.015625), q["t_host"] / 0.015625)
    return "+500 ppm stretches the capture clock by 5e-4; presets combine; host stamps quantized to 15.625 ms"


def test_clock_recovery_and_pairs():
    m = TimingModel({"profile": "realistic", "seed": 1, "sensors": {"radar1": "bgt60_usb_stress"}})   # drops + spikes to recover from
    s = m.schedule("radar1", 3.0, 300.0); st = sensor_stats(s)
    assert st["index_slips"] == 0 and st["lost_detected"] == st["lost_true"], st
    assert st["stamp_jitter_ms_p95"]["after_clock_fit"] < st["stamp_jitter_ms_p95"]["raw_host"] / 2, st["stamp_jitter_ms_p95"]
    S = TimingModel({"global_sync": True, "profile": "synced"}).stack([("radar1", 3.0), ("radar2", 3.0)], 120.0); p = pair_stats(S["radar1"], S["radar2"])
    assert p["best_possible_ms"]["max"] < 1e-6 and p["nearest_ms"]["max"] < 1e-6
    return (f"radar clock recovered ({st['clock_method']}): jitter p95 {st['stamp_jitter_ms_p95']['raw_host']:.1f} -> "
            f"{st['stamp_jitter_ms_p95']['after_clock_fit']:.1f} ms, drops {st['lost_detected']}/{st['lost_true']}; synced pair aligned")


def test_bench_fit():
    """bgt60_usb / bgt60_pair reproduce the real BGT60 bench (Crossattention experiments, 5 Hz, configs/timing/bgt60_bench.json)."""
    from discosim.tools.fit_timing import stats, pair_offsets
    S = TimingModel({"profile": "realistic", "seed": 5}).stack([("radar1", 5.0), ("radar2", 5.0)], 200.0)
    t1, t2 = S["radar1"]["t_host"], S["radar2"]["t_host"]; st = stats(t1, 0.2); d = pair_offsets(t1, t2)
    assert abs(st["drift_ppm"] + 456) < 15 and st["lost"] == 0 and st["dups"] == 0, st
    assert 178 < st["interval_ms"]["p5"] < 188 and 212 < st["interval_ms"]["p95"] < 222 and 6 < st["jitter_ms"]["sd"] < 9.5, st
    assert -0.6 < st["interval_lag1"] < -0.4 and abs(np.median(d)) < 0.6 and np.percentile(np.abs(d), 90) < 2.0
    return (f"intervals p5/p50/p95 {st['interval_ms']['p5']:.0f}/{st['interval_ms']['p50']:.0f}/{st['interval_ms']['p95']:.0f} ms "
            f"(bench 183/200/217), jitter sd {st['jitter_ms']['sd']:.1f} ms, r2 - r1 median {np.median(d):+.2f} ms, no drops")
