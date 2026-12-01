"""Engine smoke test from the repository location: avatar, scenario, radar frame, state at t_k, labels."""
import numpy as np
from discosim import CONFIGS
from discosim.core.config import SimConfig
from discosim.engine import SimEngine


def test_engine_scenario_radar_state():
    cfg = SimConfig.load(CONFIGS / "lab_room.yaml"); e = SimEngine(cfg)
    scn = e.set_scenario({"start": cfg.scenario["start"], "steps": [
        {"action": "wave", "target": [2.5, 0.5], "face": "radar"}], "pad_end_s": 0.6})
    o = e.radar_frame("radar1", 1.0)
    assert o["rd32"].shape == (3, 32, 32) and o["n_scatterers"] > 1000
    s = e.state_at(2.0)
    assert s["label"] in {l["label"] for l in e.labels()} | {"idle"} and len(s["radar"]) == 2
    return f"duration {scn.duration:.1f} s, {o['n_scatterers']} scatterers, {len(o['points'])} detections, labels {[l['label'] for l in e.labels()]}"
