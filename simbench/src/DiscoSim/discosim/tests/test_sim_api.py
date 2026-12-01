"""Discrete sim contract (REQUIREMENTS_1 Phase 1.1 / 1.5): reset determinism, step / body parity, actions, observe products,
GT schema. numpy only (radar products without torch: rd32 checked only when torch is installed)."""
import numpy as np
from discosim.core.config import SimConfig
from discosim.engine import SimEngine, WorldState, GT_SCHEMA

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False


def _engine():
    cfg = SimConfig()
    if not HAVE_TORCH:
        for r in cfg.radars: r.output_32x32 = False
    return SimEngine(cfg)


def test_reset_determinism():
    e = _engine(); n = e.cfg.radars[0].name
    outs = []
    for _ in range(2):
        e.reset(seed=7)
        for _k in range(3): e.step()
        o = e.observe([n]); outs.append((e.body(e.t)[0], o[f"rd@{n}"], e.radars[n].frame(*e.body(e.t, True))[0]))
    (v0, rd0, raw0), (v1, rd1, raw1) = outs
    assert np.abs(v0 - v1).max() <= 1e-6 and np.array_equal(rd0, rd1) and np.array_equal(raw0, raw1)
    e.reset(seed=8); raw2 = e.radars[n].frame(*e.body(e.t, True))[0]
    assert not np.array_equal(raw0, raw2), "another seed must give other radar noise"
    return f"reset(7) twice -> identical body, rd@{n} and raw; reset(8) differs"


def test_step_body_parity():
    e = _engine(); e.reset(seed=0, t0=0.5); dt = 0.1
    for _ in range(12): ws = e.step(dt=dt)
    assert isinstance(ws, WorldState) and ws.step == 12 and abs(ws.t - (0.5 + 12 * dt)) < 1e-9
    assert np.abs(e.body(e.t)[0] - e.body(0.5 + 12 * dt)[0]).max() <= 1e-6
    d = ws.to_dict(); a = d["actors"][0]
    assert d["gt_schema"] == GT_SCHEMA and a["track_id"] == 0 and a["class"] == "human" and len(a["bbox3d"]) == 2 and "yaw_rad" in a["pose"]
    e.step(); assert abs(e.t - (ws.t + 1 / max(r.frame_rate_hz for r in e.cfg.radars))) < 1e-9          # default dt = fastest radar frame
    return f"12 x step(0.1) == body(1.7); WorldState {sorted(d)}; default dt = 1 radar frame"


def test_step_actions_and_observe():
    e = _engine(); e.start_drive((2.0, 0.0), np.pi); e.reset(seed=1)
    x0 = np.array(e.world().actors[0]["pose"]["pelvis_xyz"][:2])
    for _ in range(20): e.step({"human": {"v": 1.0, "omega": 0.0}}, dt=0.1)
    x1 = np.array(e.world().actors[0]["pose"]["pelvis_xyz"][:2])
    assert 1.5 < np.linalg.norm(x1 - x0) < 2.5 and (x1 - x0)[0] < -1.5, (x0, x1)                  # 2 s at 1 m/s towards -x
    o = e.observe()
    n = e.cfg.radars[0].name
    assert o[f"rd@{n}"].ndim == 2 and o[f"points@{n}"].shape[1] == 6 and ("rd32@" + n in o) == HAVE_TORCH
    g = o["gt"][0]; assert {"track_id", "class", "pose", "bbox3d", "bbox2d", "visible", "label"} <= set(g), sorted(g)
    e2 = _engine()
    try: e2.step({"human": {"v": 1.0}}); raise AssertionError("scripted motion accepted an action")
    except ValueError: pass
    return f"actions steer the drive ({np.linalg.norm(x1 - x0):.2f} m in 2 s); observe keys {sorted(o)}; scripted scenario rejects actions"


def test_recorder_gt_schema():
    import json, tempfile
    from pathlib import Path
    try:
        import h5py  # noqa: F401
        h5 = True
    except Exception:
        h5 = False
    e = _engine()
    with tempfile.TemporaryDirectory() as d:
        out, stem = e.record(d, 0, duration=1.5, label="gt_check", hdf5=h5)
        meta = json.loads((Path(out) / "meta" / f"{stem}.json").read_text()); gt = json.loads((Path(out) / "gt" / f"{stem}.json").read_text())
        assert meta["gt_schema"] == GT_SCHEMA and meta["tracks"][0]["track_id"] == 0 and len(meta["radar_configs"]) == len(e.cfg.radars)
        assert all(k in meta["products"] for k in [r.name for r in e.cfg.radars])
        t0 = gt[0]["tracks"][0]
        assert {"t_capture", "t_host", "pelvis_xyz", "tracks"} <= set(gt[0]) and {"track_id", "class", "pose", "bbox3d", "bbox2d", "visible"} <= set(t0)
        if h5:
            import h5py
            with h5py.File(Path(out) / "h5" / f"clip_{stem}.h5") as f:
                assert {"track_id", "bbox3d", "bbox2d", "visible", "t_capture", "yaw_rad", "pelvis_xyz"} <= set(f["gt"].keys())
    return f"{len(gt)} radar frames: meta gt_schema {meta['gt_schema']}, radar_configs, products; GT tracks {sorted(t0)}" + (", HDF5 gt group ok" if h5 else " (no h5py here)")
