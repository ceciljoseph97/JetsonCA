"""Raw frames -> gestureEdge range-Doppler tensors, identical for real and simulated data: the vendored live BGT DSP
(per-frame mean removal, MTI alpha 0.8 running through the recording, Blackman-Harris windows, zero-padded range and
Doppler FFTs) and the live 32 x 32 min-max preprocessing (sensors/radar/bgt_dsp.py)."""
from __future__ import annotations
import numpy as np

from discosim.sensors.radar.bgt_dsp import DopplerAlgo, do_preprocessing


class Processor:
    def __init__(self, num_chirps=32, num_samples=64, num_rx=3):
        self.algo = DopplerAlgo({"num_chirps_per_frame": num_chirps, "num_samples_per_chirp": num_samples}, num_rx); self.nrx = num_rx

    def frame(self, raw):
        """raw (rx, chirps, samples) -> (3, 32, 32) float32"""
        maps = [self.algo.compute_doppler_map(np.asarray(raw[i], np.float64), i) for i in range(self.nrx)]
        return do_preprocessing(maps)[:3].astype(np.float32)


def recording(raw):
    """raw (frames, rx, chirps, samples) -> (frames, 3, 32, 32)"""
    raw = np.asarray(raw); p = Processor(raw.shape[2], raw.shape[3], raw.shape[1])
    return np.stack([p.frame(f) for f in raw])


def convert_recording(rec, out_path, dtype=np.float32):
    """one real recording (dataset.index entry) -> npz in the layout of tools/ifx_clips: radar1 (frames, 3, 32, 32) from
    the shared processing (ADC counts / 4095 -> live BGT DSP), radar2 = zeros + radar2_miss = 1 (one radar in the data
    set), label, t, meta. The single real converter (tools/ifx_real CLI and Crossattention ifx_cache.py use it)."""
    import json, os
    from pathlib import Path
    from discosim.ifx.dataset import LABELS, RADAR, ADC_FULL, ROOMS, DOI
    p = Path(out_path)
    if p.exists(): return False
    rd = recording(np.load(rec["file"]).astype(np.float32) / ADC_FULL).astype(dtype)
    meta = {"gesture": rec["gesture"], "simulated": False, "frame_rate_hz": RADAR["frame_rate_hz"], "person": rec["person"], "room": rec["room"],
            "room_name": ROOMS.get(rec["room"]), "sample": rec["sample"], "anomaly": rec.get("anomaly"), "source_file": Path(rec["file"]).name,
            "dataset": f"Infineon 60 GHz FMCW radar gesture data set, doi:{DOI}"}
    p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, radar1=rd, radar2=np.zeros_like(rd), radar2_miss=np.ones(len(rd), np.uint8), label=np.int64(LABELS[rec["gesture"]]),
                        t=(np.arange(len(rd)) / RADAR["frame_rate_hz"]).astype(np.float32), meta=json.dumps(meta))
    os.replace(tmp, p); return True
