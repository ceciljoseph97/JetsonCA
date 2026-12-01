"""High-fidelity path from the repository location: Sionna scene build + ray-traced export of a short clip."""
import json, tempfile, time
from pathlib import Path
import numpy as np
from discosim import CONFIGS, SCRATCH
from discosim.core.config import SimConfig
from discosim.engine import SimEngine
SLOW = True


def test_sionna_export_short_clip():
    cfg = SimConfig.load(CONFIGS / "lab_room.yaml"); e = SimEngine(cfg)
    e.set_scenario({"start": {"pos": [3.5, 0.2], "heading_deg": 180.0}, "steps": [{"action": "walk", "target": [2.0, 0.2]}], "pad_end_s": 0.3})
    out = SCRATCH / "test_sionna"; t0 = time.time()
    e.export_sionna(out, 0, duration=3.0, label="test", rays=2e5, wait=True)
    m = json.loads((out / "meta" / "00.json").read_text()); r = np.load(out / "radar1" / "00.npy")
    assert r.shape[1:] == (3, 32, 32) and r.shape[0] == 9, r.shape
    return f"{r.shape[0]} frames in {time.time() - t0:.0f} s, simulator '{m.get('simulator')}'"
