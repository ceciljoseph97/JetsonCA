"""Vendored BGT DSP (sensors/radar/bgt_dsp.py) == the live AI-DISCO pipeline (Crossattention), bit for bit."""
import sys
import numpy as np
from discosim import CROSS
from discosim.sensors.radar import bgt_dsp


def _originals():
    if not (CROSS / "range_doppler.py").exists(): return None
    if str(CROSS) not in sys.path: sys.path.append(str(CROSS))
    import range_doppler, radar_utils
    return range_doppler, radar_utils


def test_rd_and_32x32_identical():
    o = _originals()
    if o is None: return "skipped: Crossattention not found (set DISCOSIM_CROSSATTENTION)"
    rd, ru = o; rng = np.random.default_rng(1)
    cfg = {"num_chirps_per_frame": 32, "num_samples_per_chirp": 64}
    a1, a2 = bgt_dsp.DopplerAlgo(cfg, 3), rd.DopplerAlgo(cfg, 3)
    for _ in range(4):                                                   # several frames: MTI state must match too
        raw = rng.normal(size=(3, 32, 64)) + 0.3 * np.sin(np.arange(64) / 3.0)
        t1, p1 = bgt_dsp.process_raw_frame(raw, a1, 3, return_power=True)
        t2, p2 = ru.process_raw_frame(raw, a2, 3, return_power=True)
        assert np.array_equal(t1.numpy(), t2.numpy()) and np.array_equal(p1.numpy(), p2.numpy())
    return "4 frames, tensor + power identical"
