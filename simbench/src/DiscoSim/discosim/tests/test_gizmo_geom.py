"""Transform gizmo geometry: constant screen size, hit priorities (pure numpy, no OpenGL)."""
import math
import numpy as np
from discosim.gui import gizmo_geom as G

CAM, FOC, VA, W, H = np.array([6.0, -6.0, 4.0]), np.array([1.0, 0.5, 0.8]), 30.0, 900, 600


def _proj():
    f = FOC - CAM; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    fp = (H / 2) / math.tan(math.radians(VA) / 2)
    def to_screen(p):
        d = np.asarray(p, float) - CAM; z = d @ f; return np.array([W / 2 + fp * (d @ r) / z, H / 2 - fp * (d @ u) / z])
    return to_screen


def test_screen_constant_size():
    ts = _proj()
    for piv in ([1.0, 0.5, 0.8], [1.0, 0.5, -20.0], [0.0, 30.0, 0.0]):
        piv = np.array(piv); L = G.screen_scale(CAM, FOC, VA, H, piv)
        assert L > 0
        px = np.linalg.norm(ts(piv + L * np.cross([0, 0, 1.0], piv - CAM) / np.linalg.norm(np.cross([0, 0, 1.0], piv - CAM))) - ts(piv))
        assert 0.6 * G.PX < px < 1.6 * G.PX                 # roughly PX pixels regardless of distance


def test_hits():
    ts = _proj(); c = np.array([1.0, 0.5, 0.8]); L = G.screen_scale(CAM, FOC, VA, H, c)
    Hm = G.move_handles(c, L)
    assert G.hit(Hm, ts, ts(c)) == "c"
    assert G.hit(Hm, ts, ts(c + [0.6 * L, 0, 0])) == "x"
    assert G.hit(Hm, ts, ts(c + [0, 0, 0.6 * L])) == "z"
    assert G.hit(Hm, ts, ts(c + [0.4 * L, 0.4 * L, 0])) == "xy"
    assert G.hit(Hm, ts, ts(c - [0.6 * L, 0.6 * L, 0])) is None
    Hr = G.rotate_handles(c, L, pitch_frame=(np.array([1.0, 0, 0]), np.array([0, 0, 1.0])))
    assert G.hit(Hr, ts, ts(Hr["yaw"][1][10])) == "yaw" and G.hit(Hr, ts, ts(c)) is None
    Hs = G.scale_handles(c, 90.0, L)
    assert np.allclose(Hs["sx"][1] - c, [0, 0.9 * L, 0], atol=1e-9)          # local x of a yaw-90 object = world +y
    assert G.hit(Hs, ts, ts(Hs["sy"][1])) == "sy" and G.hit(Hs, ts, ts(c)) == "s"
    assert G.snap(0.437, 0.1) == 0.4 and G.snap(22.0, 15.0) == 15.0


def test_all_mode():
    ts = _proj(); c = np.array([1.0, 0.5, 0.8]); L = G.screen_scale(CAM, FOC, VA, H, c)
    Ha = G.all_handles(c, L, 30.0)
    assert {"x", "y", "z", "xy", "c", "yaw", "sx-", "sy-", "sz"} <= set(Ha)
    assert G.hit(Ha, ts, ts(Ha["sx-"][1])) == "sx-" and G.hit(Ha, ts, ts(Ha["sz"][1])) == "sz"
    k = int(np.argmax([ts(p)[1] for p in Ha["yaw"][1]])); assert G.hit(Ha, ts, ts(Ha["yaw"][1][k])) == "yaw"
    Hl = G.move_handles(c, L, R=G.yaw_axes(90.0)); d = Hl["x"][2] - Hl["x"][1]
    assert np.allclose(d / np.linalg.norm(d), [0, 1, 0], atol=1e-9)
