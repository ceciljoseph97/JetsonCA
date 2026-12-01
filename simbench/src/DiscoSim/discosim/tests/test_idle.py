"""Idle micro-motion: deterministic, physiological amplitudes, weights by mode, off = unchanged pose, GT state."""
import numpy as np
from discosim.avatar import characters
from discosim.avatar.skinned import Avatar
from discosim.avatar.teleop import Teleop
from discosim.avatar.idle import IdleMotion


def _setup(cfg=None):
    av = Avatar(characters.path_of("dad_bod"), 1.78); av.idle = IdleMotion(cfg, "dad_bod")
    return av, Teleop(av.hips_h, pos=(0, 0), heading=0.0)


def test_idle_amplitudes_and_determinism():
    av, tp = _setup(); I = av.index
    P = np.array([av.pose_source(tp, t, ik=False)[1][I["Spine2"]] for t in np.arange(2, 22, 0.1)])
    rng = (P.max(0) - P.min(0)) * 1000
    assert 3 < rng[:2].max() < 80 and rng[2] < 15                     # mm: sway / shifts, small vertical
    a = av.pose_source(tp, 7.3, ik=False)[1]; b = av.pose_source(tp, 7.3, ik=False)[1]; assert np.allclose(a, b)
    av2, tp2 = _setup(); assert np.allclose(av2.pose_source(tp2, 7.3, ik=False)[1], a)       # same seed, same body
    st = av.idle_state(tp, 7.3); assert st["mode"] == "stand" and 10 <= st["breath_rate_bpm"] <= 20 and 0 <= st["breath"] <= 1


def test_idle_off_and_modes():
    av, tp = _setup({"enabled": False}); I = av.index
    p1 = av.pose_source(tp, 3.0, ik=False)[1]; p2 = av.pose_source(tp, 9.0, ik=False)[1]; assert np.allclose(p1, p2)
    av, tp = _setup(); tp.command(1.0, 1.0, 0.0)
    assert tp.idle_mode(2.0) == ("move", 0.0)
    tp.command(3.0, 0.0, 0.0); m, w = tp.idle_mode(3.1); assert m == "stand" and w == 0.0
    m, w = tp.idle_mode(5.0); assert m == "stand" and w == 1.0
    a = tp.action(6.0, "hand:fist"); assert tp.idle_mode(6.5) == ("move", 0.0)
