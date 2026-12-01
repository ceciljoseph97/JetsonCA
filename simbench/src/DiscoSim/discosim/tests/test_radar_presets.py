"""Radar presets beyond the BGT60TR13C (REQUIREMENTS_1 Phase 1.3 / R0): registry consistent, published dR / Rmax within 2 %,
one headless frame each with the right shapes, rd32 only where the BGT HAR contract applies, BGT path unchanged."""
import numpy as np
from discosim.core import registry
from discosim.core.config import SimConfig, bgt60
from discosim.engine import SimEngine

NEW = ["iwr6843isk_people_8m", "awr1843boost_usrr", "awr1642boost_srr", "bgt60atr24c_4ghz", "awr2188_single_8x8_srr"]


def test_registry_presets_published():
    registry.entries(reload=True)
    assert registry.check() == [], registry.check()
    ids = registry.ids("radar"); assert all(s in ids for s in NEW), ids
    out = []
    for sid in NEW:
        s = registry.get(sid); r = registry.make(sid); pub = s.get("published") or {}
        assert s.get("source") and not r.check(), (sid, r.check())
        if "range_resolution_cm" in pub:
            assert abs(r.range_res_m * 100 / pub["range_resolution_cm"] - 1) < 0.02, (sid, r.range_res_m, pub)
        if pub.get("max_range_kind") == "if_limit":
            assert abs(r.max_range_m / pub["max_range_m"] - 1) < 0.02, (sid, r.max_range_m, pub)
        out.append(f"{sid} dR {r.range_res_m * 100:.1f} cm Rmax {r.max_range_m:.1f} m")
    return "; ".join(out)


def test_one_frame_each():
    cfg = SimConfig(); b = cfg.radars[0]
    cfg.radars = [registry.make(s, name=f"r{i}", position=b.position, look_at=b.look_at) for i, s in enumerate(NEW)]
    e = SimEngine(cfg); v, dv = e.body(1.0, True); out = []
    for r in cfg.radars:
        o = e.radar_frame(r.name, 1.0, v, dv)
        assert o["raw"].shape == (len(r.rx_layout), r.num_chirps, r.num_samples), (r.sensor_id, o["raw"].shape)
        assert np.iscomplexobj(o["raw"]) == r.complex_if
        assert o["rd_db"].shape == (r.num_samples, r.num_chirps if r.complex_if else 2 * r.num_chirps) and np.isfinite(o["rd_db"]).all()
        assert "rd32" not in o and not r.has_rd32
        out.append(f"{r.sensor_id} rd {o['rd_db'].shape}")
    assert all(bgt60("x", p).has_rd32 for p in ("safe", "gesture", "balanced"))
    return "; ".join(out) + "; BGT presets keep rd32"


def test_tdm_and_complex_formulas():
    r = registry.make("iwr6843isk_people_8m")
    assert abs(r.chirp_period_tx_s - 3 * r.chirp_rep_s) < 1e-15 and abs(r.v_max_m_s - r.wavelength_m / (4 * 3 * r.chirp_rep_s)) < 1e-12
    b = bgt60("x", "safe"); assert b.chirp_period_tx_s == b.chirp_rep_s and not b.complex_if
    assert abs(r.max_range_m - r.sample_rate_hz * 299_792_458.0 / (2 * r.slope_hz_s)) < 1e-9
    return f"TDM same-TX period {r.chirp_period_tx_s * 1e6:.0f} us (3 x 92), complex-IF Rmax = fs c / 2S"
