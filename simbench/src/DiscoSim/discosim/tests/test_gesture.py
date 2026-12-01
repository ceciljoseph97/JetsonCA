"""Hand gestures of the seated operator (avatar/gesture.py): labels, IK accuracy, directions, smoothness, table clearance.
numpy only (avatar + mocap cache), no rendering, no radar."""
import numpy as np
from discosim import ROOT
from discosim.avatar.skinned import Avatar
from discosim.avatar import motion
from discosim.avatar.gesture import CLASSES, HandIK

RIG = [([0.05, 0.09, 0.87], [1.0, 0.09, 0.92]), ([0.05, -0.09, 0.87], [1.0, -0.09, 0.92])]   # gesture_table presets
_AV = {}


def scene(reps=1, seed=0, more=False):
    if "av" not in _AV: _AV["av"] = Avatar(ROOT / "assets/dad_bod/dad_bod.glb", 1.75)
    av = _AV["av"]
    steps = [{"action": "sit_stand_143_18", "target": [0.72, 0.0], "face": 180.0, "from_s": 2.067, "play_s": 0.05},
             {"action": "gestures", "target": None, "gestures": {"reps": reps, "seed": seed}}]
    if more: steps.append({"action": "wave", "target": None})
    s = motion.Scenario({"start": {"pos": [0.72, 0.0], "heading_deg": 180.0}, "steps": steps}, av.hips_h, radar_xy=(0.05, 0.09), rig=RIG)
    av.ground_scenario(s); return av, s


def test_labels_and_reach():
    av, s = scene(); I = av.index; labs = s.labels()
    takes = [l for l in labs if l.get("gesture")]
    assert sorted(l["label"] for l in takes) == sorted(CLASSES), takes
    assert all(l["t0"] < l["stroke"][0] < l["stroke"][1] < l["t1"] for l in takes)
    hk = HandIK(av); worst = 0.0
    for l in takes:
        for t in np.linspace(*l["stroke"], 6):
            h = s.hand(t); R, p = av.pose_source(s, t); f, n = hk.palm_frame(R[I["RightHand"]])
            worst = max(worst, float(np.linalg.norm(p[I["RightHand"]] + hk.palm_len * f - h["pos"])))
            assert f @ h["f"] > 0.98 and n @ h["n"] > 0.95
    assert worst < 0.01, worst
    return f"{len(takes)} takes ({', '.join(sorted(CLASSES))}), palm on target within {worst * 100:.1f} cm, palm towards the radars"


def test_directions():
    _, s = scene(); out = []
    for l in s.labels():
        g = l.get("gesture"); a, b = l.get("stroke", (0, 0))
        if not g: continue
        P = np.array([s.hand(t)["pos"] for t in np.linspace(a, b - 1e-3, 40)]); d = P[:, 0] - 0.05     # distance in front of the radars
        if g == "Push": assert d[len(d) // 3] < d[0] - 0.08 and abs(d[-1] - d[0]) < 0.01
        if g == "Pull": assert d[len(d) // 3] > d[0] + 0.08
        if g == "Swipe_Left": assert P[-1, 1] < P[0, 1] - 0.25            # operator faces -x: the operator's left is -y
        if g == "Swipe_Right": assert P[-1, 1] > P[0, 1] + 0.25
        if g == "Circle_CW": assert P[8, 1] > P[0, 1] + 0.03             # from the top towards the operator's right
        if g == "Circle_CCW": assert P[8, 1] < P[0, 1] - 0.03
        if g == "Hold": assert np.ptp(P, 0).max() < 0.02
        out.append(g)
    return "push / pull distance, swipe sides, circle senses (as the operator sees them), hold still: " + ", ".join(out)


def test_smooth_and_clear_of_table():
    av, s = scene(more=True)                                         # a later step: the hand goes back to the base pose
    vmax, pen, prev = 0.0, 0, None
    for t in np.arange(1.1, s.segs[-1]["t0"] - 1.05, 1 / 60):          # between the lap -> table and table -> lap moves
        v, dv = av.surface_and_velocity(s, t); vmax = max(vmax, float(np.linalg.norm(dv, axis=1).max()))
        inn = np.all((v > [0, -0.6, 0.71]) & (v < [0.6, 0.6, 0.75]), 1) & (av.labels != "pelvis")
        pen = max(pen, int(inn.sum()))
    assert vmax < 4.0, vmax                                          # no jumps (a jump shows as tens of m/s)
    assert pen < 80, pen                                             # the hand only touches the table top (rest)
    assert s.hand(s.segs[-1]["t0"] - 1e-3)["settle"] < 0.01, "hand must be back in the base pose before the next step"
    return f"max vertex speed {vmax:.1f} m/s, at most {pen} hand vertices touch the table top, hand released before the next step"


def test_sweep_protocol_and_body_motion():
    """Drive-clip protocol (slow sweeps, as measured in the real BGT clips) + breathing / sway of the seated body."""
    av = _AV.get("av") or scene()[0]
    steps = [{"action": "sit_stand_143_18", "target": [0.72, 0.0], "face": 180.0, "from_s": 2.067, "play_s": 0.05},
             {"action": "gestures", "target": None, "gestures": {"classes": ["Push", "Pull", "Hold"], "reps": 1, "seed": 3, "protocol": "sweep"}}]
    s = motion.Scenario({"start": {"pos": [0.72, 0.0], "heading_deg": 180.0}, "steps": steps}, av.hips_h, radar_xy=(0.05, 0.09), rig=RIG)
    av.ground_scenario(s); I = av.index; out = []
    for l in [l for l in s.labels() if l.get("gesture")]:
        a, b = l["stroke"]; d0, d1 = s.hand(a)["pos"][0] - 0.05, s.hand(b - 1e-3)["pos"][0] - 0.05
        assert b - a > 5.0, (l["label"], b - a)                                   # seconds, not a 0.4 s stroke
        if l["label"] == "Push": assert d0 - d1 > 0.2, (d0, d1)
        if l["label"] == "Pull": assert d1 - d0 > 0.2, (d0, d1)
        if l["label"] == "Palm_Hold" or l["label"] == "Hold": assert abs(d1 - d0) < 0.03
        out.append(f"{l['label']} {d0 * 100:.0f}->{d1 * 100:.0f} cm in {b - a:.1f} s")
    idle = [l for l in s.labels() if l["label"] == "Idle"][0]
    C = np.array([av.pose_source(s, t)[1][I["Spine2"]] for t in np.arange(idle["t0"] + 1.1, idle["t1"], 0.1)])
    sway = float(np.ptp(C[:, :2], 0).max())
    assert 0.0005 < sway < 0.01, sway                                              # mm-level chest motion, not frozen, not swaying wildly
    return "; ".join(out) + f"; chest moves {sway * 1000:.1f} mm while resting"
