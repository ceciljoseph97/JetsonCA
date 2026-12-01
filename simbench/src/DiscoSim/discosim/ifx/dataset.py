"""Infineon gesture data set: file names, radar settings and recording setup.

File name <Gesture>_e<room>_u<person>_s<sample>.npy, array (100 frames, 3 RX, 32 chirps, 64 samples) of raw ADC counts
(12 bit). Rooms: e1 closed meeting room, e2 open-space office, e3 library, e4 kitchen, e5 exercise room, e6 bedroom.
Setup (Strobel et al. 2024 / Seifi et al. 2025, the data set papers): gestures towards the radar within +-30 deg (field
of view +-45 deg) at 0.6, 0.8 or 1.0 m, radar mounted 0.95-1.35 m high, full arm extension, ~0.3-0.5 s per gesture,
one gesture per ~3 s recording."""
from __future__ import annotations
from pathlib import Path

CLASSES = ["Push", "SwipeLeft", "SwipeRight", "SwipeUp", "SwipeDown"]
LABELS = {c: i for i, c in enumerate(CLASSES)} | {"Background": 5}
GESTURE = {"Push": "ifx_push", "SwipeLeft": "ifx_swipe_left", "SwipeRight": "ifx_swipe_right", "SwipeUp": "ifx_swipe_up",
           "SwipeDown": "ifx_swipe_down", "Background": "ifx_move"}
ROOMS = {"e1": "closed meeting room", "e2": "open-space office", "e3": "library", "e4": "kitchen", "e5": "exercise room", "e6": "bedroom"}
RADAR = {"f0_hz": 58.5e9, "f1_hz": 62.5e9, "num_samples": 64, "sample_rate_hz": 2.0e6, "num_chirps": 32, "chirp_rep_s": 300e-6,
         "frame_rate_hz": 33.33, "frames": 100}
SETUP = {"distance_m": [0.6, 0.8, 1.0], "angle_deg": [-30.0, 0.0, 30.0], "radar_height_m": [0.95, 1.35]}
DOI = "10.21227/s12w-cc46"
ADC_FULL = 4095.0


def parse(name):
    a = Path(name).stem.split("_")
    if len(a) == 4 and a[0] in CLASSES and a[1].startswith("e") and a[2].startswith("u") and a[3].startswith("s"):
        return {"gesture": a[0], "room": a[1], "person": a[2], "sample": int(a[3][1:]), "anomaly": None}
    if len(a) == 5 and a[0] in CLASSES:                                  # extension: Gesture_Anomaly_e_u_s
        return {"gesture": a[0], "anomaly": a[1], "room": a[2], "person": a[3], "sample": int(a[4][1:])}
    return None


def index(folder):
    out = []
    for p in sorted(Path(folder).rglob("*.npy")):
        r = parse(p.name)
        if r: r.update(file=str(p), name=p.stem); out.append(r)
    return out
