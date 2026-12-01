"""One simulated take of the Infineon gesture data set: the person stands 0.6 / 0.8 / 1.0 m from the radar at -30 / 0 /
+30 deg (jittered), facing it; the radar sits 0.95-1.35 m high looking along +x; the right arm makes one gesture
(full-arm swipe or push towards the radar, ~0.3-0.5 s) somewhere in the 3 s (100 frames at 33.3 Hz) recording;
the camera sits on the radar (RGB-D + thermal rig) looking at the person."""
from __future__ import annotations
import math
import numpy as np

from discosim.ifx.dataset import RADAR, SETUP, GESTURE


# Gesture timing, fitted to the real recordings (ifx_compare: ~1 s of motion, peak Doppler speed 0.5-0.9 m/s, SwipeDown
# starting away from the radar = the arm-raise is often not in the 3 s window). stroke_scale multiplies the 0.40 s base
# stroke of avatar/gesture.py; hand_dz_m = gesture centre height against the radar (real SwipeUp starts towards, SwipeDown
# away from the radar = people swipe slightly below its height); reach_m = hand in front of the shoulder (real map peaks at
# 0.56-0.9 m = near the body, not at arm's length); dist_spread compresses the 0.6 / 0.8 / 1.0 m spread around 0.8 m, dist_scale scales the nominal 0.6 / 0.8 / 1.0 m person distance and
# idle_scale the body micro-motion (both fitted by tools/ifx_calibrate); p_raised = hand already up when the recording starts; p_late_lower = arm only drops after it.
TEMPO = {"push_amp": 1.0, "swipe_amp": 1.0, "dist_scale": 1.0, "dist_spread": 1.0, "idle_scale": (0.5, 1.0), "reach_m": (0.15, 0.30), "hand_dz_m": (-0.15, 0.0), "stroke_scale": (1.3, 2.3), "amp": (0.7, 1.1), "raise_s": (0.7, 1.3), "lower_s": (0.7, 1.3), "pre_s": (0.1, 0.5),
         "post_s": (0.1, 0.5), "stroke_start": (0.5, 1.8), "p_raised": 0.5, "p_late_lower": 0.5}


SHAPE_KEYS = ("swipe_bulge_m", "vswipe_amp", "push_out_m", "push_back_m", "vdown_dz_m", "swipe_tilt", "vswipe_lean")   # stroke shape (avatar/gesture.TARGET_SHAPE)


def apply_tempo(d):
    """merge tempo values (calibration.json or an override) into TEMPO and the stroke shape of avatar/gesture.py"""
    from discosim.avatar import gesture as _g
    for k, v in d.items():
        TEMPO[k] = tuple(v) if isinstance(v, list) else v
        if k in SHAPE_KEYS: _g.TARGET_SHAPE[k] = float(v)


def _load_calibration():
    """calibrated TEMPO from ifx/calibration.json (written by tools/ifx_calibrate); then DISCOSIM_IFX_TEMPO (JSON), used by
    tools/ifx_kinematics to try values without touching the calibration file"""
    import json, os, pathlib
    f = pathlib.Path(__file__).with_name("calibration.json")
    if f.exists(): apply_tempo(json.loads(f.read_text()).get("tempo", {}))
    if os.environ.get("DISCOSIM_IFX_TEMPO"): apply_tempo(json.loads(os.environ["DISCOSIM_IFX_TEMPO"]))


_load_calibration()


def _timing(rng, T=None, base=0.40, duration=3.0):
    T = TEMPO if T is None else T
    U = lambda k: float(rng.uniform(*T[k]))
    ts = U("stroke_start"); sc = U("stroke_scale"); raise_s = U("raise_s"); pre = U("pre_s")
    raised = bool(rng.random() < T["p_raised"])
    t_start = (-raise_s - float(rng.uniform(0, 0.5))) if raised else ts - pre - raise_s
    pre = ts - t_start - raise_s
    te = ts + base * sc; late = bool(rng.random() < T["p_late_lower"])
    post = (duration - te + float(rng.uniform(0.05, 0.4))) if late else U("post_s")
    return {"t_start": t_start, "raise_s": raise_s, "pre_s": pre, "scale_t": sc, "amp": U("amp"), "post_s": post,
            "lower_s": U("lower_s"), "raised_at_start": raised, "lowered_after_end": late}


def sample(gesture, seed):
    """the random choices of a take (JSON-able); the body-dependent points are filled in by build()"""
    rng = np.random.default_rng(seed)
    d0 = float(rng.choice(SETUP["distance_m"])); mid = float(np.mean(SETUP["distance_m"]))
    d = float((mid + (d0 - mid) * TEMPO.get("dist_spread", 1.0)) * TEMPO.get("dist_scale", 1.0) + rng.normal(0, 0.03)); ang = float(rng.choice(SETUP["angle_deg"]) + rng.normal(0, 3.0))
    tk = {"gesture": gesture, "seed": int(seed), "distance_m": d, "angle_deg": ang, "radar_height_m": float(rng.uniform(*SETUP["radar_height_m"])),
          "reach_m": float(rng.uniform(*TEMPO["reach_m"])), "hand_dz_m": float(rng.uniform(*TEMPO["hand_dz_m"])), "lateral_m": float(rng.uniform(-0.05, 0.05)),
          "idle": {"seed": int(seed), "scale": float(rng.uniform(*TEMPO.get("idle_scale", (0.5, 1.0))))},
          "body_turn_deg": float(rng.normal(0, 4.0)),
          # second radar (not in the real data set): same sensor beside the first one, toed in at the gesture centre
          "radar2_side": float(rng.choice([-1.0, 1.0])), "radar2_offset_m": float(rng.uniform(0.35, 0.6)),
          "radar2_dz_m": float(rng.uniform(-0.15, 0.15))}
    tk.update(_timing(rng))
    if gesture == "Push": tk["amp"] *= float(TEMPO.get("push_amp", 1.0))            # per-gesture size (fitted: real pushes are
    elif gesture.startswith("Swipe"): tk["amp"] *= float(TEMPO.get("swipe_amp", 1.0))  # shorter, real swipes larger than the base)
    if gesture == "Background":
        tk["background"] = "idle" if rng.random() < 0.5 else "move"
        if tk["background"] == "move":
            tk["move_offset"] = [float(rng.uniform(-0.1, 0.15)), float(rng.uniform(-0.25, 0.25)), float(rng.uniform(-0.3, 0.1))]
            tk["scale_t"] = float(rng.uniform(0.8, 1.6))
    return tk


def build(tk, avatar):
    """-> (Teleop source, radar1 pose, radar2 pose, camera pose), poses = (position, look_at); fills tk['center'] etc."""
    from discosim.avatar.teleop import Teleop
    from discosim.avatar.idle import IdleMotion
    h = tk["radar_height_m"]; radar = np.array([0.0, 0.0, h]); a = math.radians(tk["angle_deg"])
    body = np.array([tk["distance_m"] * math.cos(a), tk["distance_m"] * math.sin(a)])
    heading = math.atan2(-body[1], -body[0]) + math.radians(tk["body_turn_deg"])          # facing the radar
    src = Teleop(avatar.hips_h, pos=body.tolist(), heading=heading, t0=-3.0).ground_on(avatar)
    avatar.idle = IdleMotion(tk["idle"], character=tk.get("character", ""))
    R, p = avatar.pose_source(src, 0.0, ik=False); sh = p[avatar.index["RightArm"]]
    b = radar[:2] - sh[:2]; b = np.r_[b / np.linalg.norm(b), 0.0]; L = np.cross([0, 0, 1.0], b)
    center = sh + tk["reach_m"] * b + tk["lateral_m"] * L
    if "hand_dz_m" in tk: center[2] = h + tk["hand_dz_m"]              # height against the radar (DiscoSim >= 0.15)
    else: center[2] -= tk.get("hand_drop_m", 0.0)                       # older takes: below the shoulder
    name = GESTURE[tk["gesture"]]
    if tk["gesture"] == "Background":
        if tk["background"] == "move":
            o = tk["move_offset"]; center = center + o[0] * b + o[1] * L + np.array([0, 0, o[2]])
        else: name = None
    if name:
        src.target_action(tk["t_start"], name, center.tolist(), b.tolist(), tk["scale_t"], tk["post_s"], tk["pre_s"], tk["raise_s"],
                          tk["lower_s"], tk["amp"])
    tk.update(center=center.tolist(), toward=b.tolist(), body_xy=body.tolist(), heading=heading, character=tk.get("character", ""))
    chest = np.array([body[0], body[1], sh[2] - 0.15])
    cam = (radar + np.array([0.0, 0.0, 0.06]), chest)
    r2 = radar + np.array([0.0, tk.get("radar2_side", 1.0) * tk.get("radar2_offset_m", 0.45), tk.get("radar2_dz_m", 0.0)])
    tk.update(radar1_pos=radar.tolist(), radar2_pos=r2.tolist())
    return src, (radar, radar + np.array([1.0, 0.0, 0.0])), (r2, center), cam


def stroke_interval(tk):
    """(t0, t1) of the stroke itself (the label interval) or None for the background class"""
    from discosim.avatar.gesture import STAND_GESTURES
    if tk["gesture"] == "Background": return None
    t0 = tk["t_start"] + tk["raise_s"] + tk["pre_s"]; return (t0, t0 + STAND_GESTURES[GESTURE[tk["gesture"]]][4] * tk["scale_t"])
