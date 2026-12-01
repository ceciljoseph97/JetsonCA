"""Rule-based hand gestures on synthetic MediaPipe landmarks, stabiliser timing, interaction-zone geometry."""
import math
import numpy as np
from discosim.control.hand_gestures import classify, Stabilizer


def hand(ext, thumb="out", tilt=0.0):
    """Synthetic right hand, palm facing the camera, fingers up (image y down). ext: (index, middle, ring, pinky)."""
    w = np.array([0.5, 0.8]); P = np.zeros((21, 3)); P[0, :2] = w
    bases = [np.array([x, 0.62]) for x in (0.44, 0.49, 0.54, 0.585)]
    up = np.array([math.sin(tilt), -math.cos(tilt)])
    for f, (b, e) in enumerate(zip(bases, ext)):
        k = 5 + 4 * f; P[k, :2] = b
        if e: pts = [b + up * 0.06, b + up * 0.11, b + up * 0.15]
        else: pts = [b + np.array([0, -0.04]), b + np.array([0.0, -0.01]), b + np.array([0, 0.03])]      # folded over the palm
        for j, q in enumerate(pts): P[k + 1 + j, :2] = q
    tb = np.array([0.42, 0.74]); P[1, :2] = tb
    if thumb == "out": T = [tb + [-0.04, -0.03], tb + [-0.075, -0.05], tb + [-0.105, -0.07]]
    elif thumb == "up": T = [tb + [-0.01, -0.07], tb + [-0.015, -0.14], tb + [-0.02, -0.21]]
    else: T = [tb + [0.02, -0.04], tb + [0.05, -0.06], tb + [0.07, -0.07]]                               # across the palm
    for j, q in enumerate(T): P[2 + j, :2] = q
    return P


def test_classify():
    assert classify(hand((1, 1, 1, 1)))[0] == "open_palm"
    assert classify(hand((0, 0, 0, 0), thumb="in"))[0] == "fist"
    assert classify(hand((1, 0, 0, 0), thumb="in"))[0] == "point"
    assert classify(hand((1, 1, 0, 0), thumb="in"))[0] == "victory"
    assert classify(hand((1, 0, 0, 1), thumb="in"))[0] == "rock"
    assert classify(hand((0, 0, 0, 0), thumb="up"))[0] == "thumb_up"
    g, px = classify(hand((1, 0, 0, 0), thumb="in", tilt=0.6)); assert g == "point" and px > 0.4
    assert classify(None)[0] == "none"


def test_stabilizer():
    s = Stabilizer(0.3, 1.0); ev = [s.update(g, t) for g, t in (("fist", 0.0), ("fist", 0.2), ("fist", 0.35), ("fist", 0.6))]
    assert ev == [None, None, "fist", None]
    assert s.update("none", 0.7) is None and s.update("fist", 0.8) is None and s.update("fist", 1.2) is None   # cooldown
    assert s.update("open_palm", 1.3) is None and s.update("open_palm", 1.7) == "open_palm"


def test_zone_spot():
    from discosim.avatar.interact import spot, Goto
    z = {"kind": "surface", "name": "desk", "lo": np.array([1.0, 1.0]), "hi": np.array([2.0, 1.6]), "top": 0.75, "actions": ["pick_up"]}
    s = spot(z, (1.5, 0.0)); assert np.allclose(s["stand"], [1.5, 0.55]) and abs(s["face"] - math.pi / 2) < 1e-9
    g = Goto([np.array([1.0, 0.0]), s["stand"]], s["face"], z, "pick_up"); x, y, h = 0.0, 0.0, 0.0
    for _ in range(600):
        v, w, done = g.step(x, y, h)
        if done: break
        h += w * 0.033; x += v * math.cos(h) * 0.033; y += v * math.sin(h) * 0.033
    assert done and np.linalg.norm([x - 1.5, y - 0.55]) < 0.2
