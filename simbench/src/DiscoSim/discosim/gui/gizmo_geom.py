"""Transform-gizmo geometry (Unreal-style), pure numpy so it can be tested without OpenGL.

The gizmo has a constant size on screen: its world length L follows the camera distance (screen_scale). Modes:
  move    axis arrows x / y / z (world axes), plane square 'xy' (drag on the horizontal plane), centre 'c' (same, free)
  rotate  yaw ring (horizontal), for sensors also a pitch ring
  scale   local-axis handles 'sx' / 'sy' / 'sz' (cube at the end: drag moves that face), centre cube 's' (uniform)
  all     (default) move + yaw ring (outside the arrows) + scale cubes 'sx-' / 'sy-' (on the negative local axes, the -face
          moves) and 'sz' (on the z shaft), so everything is reachable without switching modes
Handles: {name: (kind, data...)}, kind 'seg' a, b | 'quad' (4 corners) | 'pt' (point) | 'ring' (points)."""
from __future__ import annotations
import math
import numpy as np

PX = 110.0                       # gizmo arm length on screen [px]
COL = {"x": "#e8443a", "y": "#3cb043", "z": "#2f7fd8", "xy": "#e8d43a", "c": "#f2f2f2", "yaw": "#f0b400", "pitch": "#c040c0",
       "sx": "#e8443a", "sy": "#3cb043", "sz": "#2f7fd8", "s": "#f2f2f2", "sx-": "#ff8a80", "sy-": "#8be08b", "sz-": "#8fb8ff"}
HOT = "#ffff40"                  # hovered / dragged handle
MODES = ("all", "move", "rotate", "scale")


def screen_scale(cam_pos, cam_focal, view_angle_deg, height_px, pivot, px=PX):
    """World length that covers `px` pixels at the pivot (perspective camera)."""
    cam_pos, cam_focal, pivot = (np.asarray(v, float) for v in (cam_pos, cam_focal, pivot))
    f = cam_focal - cam_pos; f /= max(np.linalg.norm(f), 1e-9)
    d = max(float((pivot - cam_pos) @ f), 0.05)
    return px * 2.0 * d * math.tan(math.radians(view_angle_deg) / 2.0) / max(float(height_px), 1.0)


def yaw_axes(yaw_deg):
    a = math.radians(yaw_deg); return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


def ring(c, a, b, r, n=64):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False); return np.asarray(c, float) + r * (np.outer(np.cos(th), a) + np.outer(np.sin(th), b))


def move_handles(c, L, axes=("x", "y", "z"), plane=True, R=None):
    """R: 3x3 axis frame (columns) for local-space moves; default world axes."""
    c = np.asarray(c, float); H = {}; R = np.eye(3) if R is None else np.asarray(R, float)
    for k in axes:
        d = R[:, "xyz".index(k)]; H[k] = ("seg", c + 0.15 * L * d, c + 1.0 * L * d)
    if plane:
        q0, q1 = 0.28 * L, 0.52 * L; ex, ey = R[:, 0], R[:, 1]
        H["xy"] = ("quad", np.array([c + q0 * ex + q0 * ey, c + q1 * ex + q0 * ey, c + q1 * ex + q1 * ey, c + q0 * ex + q1 * ey]))
    H["c"] = ("pt", c.copy())
    return H


def rotate_handles(c, L, pitch_frame=None, r=0.85):
    c = np.asarray(c, float); H = {"yaw": ("ring", ring(c, [1.0, 0, 0], [0, 1.0, 0], r * L))}
    if pitch_frame is not None:                                   # (forward, up) of a sensor: ring in their plane
        f, u = pitch_frame; H["pitch"] = ("ring", ring(c, f, u, 0.73 * r * L))
    return H


def all_handles(c, L, yaw_deg=None, can=("move", "rotate", "scale"), pitch_frame=None, R=None):
    """Universal gizmo: move arrows + plane + centre, yaw (and pitch) ring outside the arrows, scale cubes."""
    H = {}
    if "move" in can: H.update(move_handles(c, L, R=R))
    if "rotate" in can: H.update(rotate_handles(c, L, pitch_frame, r=1.25 if pitch_frame is None else 1.4))
    if "scale" in can and yaw_deg is not None:
        c = np.asarray(c, float); A = yaw_axes(yaw_deg)
        H["sx-"] = ("pt", c - A[:, 0] * 0.7 * L); H["sy-"] = ("pt", c - A[:, 1] * 0.7 * L); H["sz"] = ("pt", c + A[:, 2] * 0.62 * L)
    return H


def scale_handles(c, yaw_deg, L, axes=(0, 1, 2)):
    c = np.asarray(c, float); R = yaw_axes(yaw_deg); H = {}
    for i in axes: H[("sx", "sy", "sz")[i]] = ("pt", c + R[:, i] * 0.9 * L)
    H["s"] = ("pt", c.copy())
    return H


def _in_poly(q, P):
    inside = False; n = len(P)
    for i in range(n):
        (x1, y1), (x2, y2) = P[i], P[(i + 1) % n]
        if (y1 > q[1]) != (y2 > q[1]) and q[0] < (x2 - x1) * (q[1] - y1) / (y2 - y1 + 1e-12) + x1: inside = not inside
    return inside


def hit(handles, to_screen, q, tol=10.0):
    """Handle under the screen point q, or None. Priority: points (centre, scale cubes) > plane square > axes / rings."""
    q = np.asarray(q, float); best = None
    for k, h in handles.items():
        kind = h[0]; data = h[1] if len(h) == 2 else h[1:]          # ('seg', a, b) or ('seg', (a, b))
        if kind == "pt":
            d = float(np.linalg.norm(to_screen(data) - q)) - 6.0            # cubes / centre win over nearby lines
        elif kind == "seg":
            a, b = to_screen(data[0]), to_screen(data[1]); ab = b - a
            s = float(np.clip((q - a) @ ab / max(ab @ ab, 1e-9), 0, 1)); d = float(np.linalg.norm(a + s * ab - q))
        elif kind == "quad":
            S = np.array([to_screen(p) for p in data]); d = -3.0 if _in_poly(q, S) else 1e9
        else:
            S = np.array([to_screen(p) for p in data]); S = np.vstack([S, S[:1]])
            dd = []
            for a, b in zip(S[:-1], S[1:]):
                ab = b - a; s = float(np.clip((q - a) @ ab / max(ab @ ab, 1e-9), 0, 1)); dd.append(float(np.linalg.norm(a + s * ab - q)))
            d = min(dd)
        if d < tol and (best is None or d < best[0]): best = (d, k)
    return best[1] if best else None


def snap(v, step):
    return float(np.round(v / step) * step) if step else float(v)
