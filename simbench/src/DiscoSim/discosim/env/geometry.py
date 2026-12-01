"""Parametric geometry for the scene editor: oriented boxes, wall segments with door openings (+ door leaves) and the
room generator (floor, ceiling and four perimeter walls from a size). Pure numpy; used by env/environment.py."""
from __future__ import annotations
import math
import numpy as np

# one-way field transmission through a slab at 60 GHz for the fast radar model (power = square). Indicative values:
# plasterboard / drywall a few dB, wooden door ~6 dB, glass ~3 dB, concrete / brick wall > 30 dB, metal opaque.
TRANSMISSION = {"plasterboard": 0.5, "wood": 0.5, "glass": 0.7, "concrete": 0.02, "ceiling_board": 0.5, "metal": 0.0,
                "brick": 0.05, "none": 1.0}


def yaw_matrix(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def obox_mesh(center, size, yaw_deg=0.0, tile_m=1.0):
    """Box of `size` (local x, y, z) centred at `center`, turned by yaw about z. UVs in local metres / tile."""
    from discosim.env.environment import box_mesh
    h = np.asarray(size, float) / 2
    V, F, UV = box_mesh(-h, h, tile_m)
    return V @ yaw_matrix(yaw_deg).T + np.asarray(center, float), F, UV


def wall_frame(w):
    s, e = np.asarray(w["start"], float), np.asarray(w["end"], float)
    d = e - s; L = float(np.linalg.norm(d)); yaw = math.degrees(math.atan2(d[1], d[0])) if L > 1e-9 else 0.0
    return s, e, L, yaw


def wall_pieces(w):
    """Wall segment spec -> [(role, center, size, yaw)] with door openings cut out (role: wall | lintel | leaf).
    w: {start: [x, y], end: [x, y], height, thickness, z0, doors: [{offset (centre, m from start), width, height,
        open_deg (0 = closed), hinge: start | end, swing: 1 | -1, leaf: true}]}"""
    s, e, L, yaw = wall_frame(w); h = float(w.get("height", 2.5)); t = float(w.get("thickness", 0.15)); z0 = float(w.get("z0", 0.0))
    ux = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0]); uy = np.array([-ux[1], ux[0], 0.0])
    base = np.array([s[0], s[1], z0])
    doors = sorted(w.get("doors", []), key=lambda d: d["offset"])
    spans = []
    for d in doors:
        a = max(0.0, d["offset"] - d.get("width", 0.9) / 2); b = min(L, d["offset"] + d.get("width", 0.9) / 2)
        if b > a: spans.append((a, b, min(h, d.get("height", 2.05)), d))
    out = []; u = 0.0
    def piece(role, u0, u1, zlo, zhi, thick=t, yaw_=yaw, centre=None):
        c = centre if centre is not None else base + ux * (u0 + u1) / 2 + np.array([0, 0, (zlo + zhi) / 2])
        out.append((role, c, np.array([u1 - u0, thick, zhi - zlo]), yaw_))
    for a, b, dh, d in spans:
        if a > u + 1e-6: piece("wall", u, a, 0, h)
        if h - dh > 1e-3: piece("lintel", a, b, dh, h)
        if d.get("leaf", True):                                         # door leaf, hinged at one jamb
            width = b - a; ang = float(d.get("open_deg", 0.0)) * (1 if d.get("swing", 1) >= 0 else -1)
            hinge_u = a if d.get("hinge", "start") == "start" else b; sgn = 1 if hinge_u == a else -1
            leaf_yaw = yaw + (ang if sgn > 0 else -ang)
            dirv = np.array([math.cos(math.radians(leaf_yaw)), math.sin(math.radians(leaf_yaw)), 0.0]) * sgn
            hinge = base + ux * hinge_u
            c = hinge + dirv * width / 2 + np.array([0, 0, (dh - 0.01) / 2])
            piece("leaf", 0, width, 0, dh - 0.01, thick=0.04, yaw_=leaf_yaw, centre=c)
        u = max(u, b)
    if L > u + 1e-6: piece("wall", u, L, 0, h)
    return out


ROOM_SIDES = ("front", "back", "left", "right")          # front = -x (sensor wall), back = +x, left = +y, right = -y


def room_objects(room):
    """Room block -> object specs: floor, ceiling, wall_front / back / left / right (wall segments that can carry doors).
    room: {origin: [x0, y0] inner corner, size: [L, W, H], thickness: {side: m}, floor_thickness, floor: {...},
           ceiling: {...}, walls: {side: {radio, visual, hide_in_3d, doors: [...]}}}"""
    x0, y0 = room.get("origin", [0.0, 0.0]); L, W, H = room["size"]; x1, y1 = x0 + L, y0 + W
    th = {"front": 0.15, "back": 0.15, "left": 0.15, "right": 0.15, **room.get("thickness", {})}
    tf = room.get("floor_thickness", 0.2)
    lo_out = [x0 - th["front"], y0 - th["right"]]; hi_out = [x1 + th["back"], y1 + th["left"]]
    fl = room.get("floor", {}); ce = room.get("ceiling", {})
    objs = [{"name": "floor", "type": "box", "lo": [lo_out[0], lo_out[1], -tf], "hi": [hi_out[0], hi_out[1], 0.0], "occlude": False,
             "_room": "floor", **{k: v for k, v in fl.items() if k not in ("name", "type", "lo", "hi")}},
            {"name": "ceiling", "type": "box", "lo": [lo_out[0], lo_out[1], H], "hi": [hi_out[0], hi_out[1], H + tf], "occlude": False,
             "_room": "ceiling", "hide_in_3d": True, **{k: v for k, v in ce.items() if k not in ("name", "type", "lo", "hi")}}]
    ends = {"front": ([x0 - th["front"] / 2, lo_out[1]], [x0 - th["front"] / 2, hi_out[1]]),
            "back": ([x1 + th["back"] / 2, lo_out[1]], [x1 + th["back"] / 2, hi_out[1]]),
            "left": ([lo_out[0], y1 + th["left"] / 2], [hi_out[0], y1 + th["left"] / 2]),
            "right": ([lo_out[0], y0 - th["right"] / 2], [hi_out[0], y0 - th["right"] / 2])}
    for side in ROOM_SIDES:
        w = room.get("walls", {}).get(side, {})
        if w.get("removed"): continue                                  # opened side (room joined to an extension)
        s, e = ends[side]
        objs.append({"name": f"wall_{side}", "type": "wall", "start": s, "end": e, "height": H, "thickness": th[side], "_room": side,
                     **{k: v for k, v in w.items() if k not in ("name", "type", "start", "end", "height", "thickness")}})
    return objs


def room_inner(room):
    x0, y0 = room.get("origin", [0.0, 0.0]); L, W, H = room["size"]
    return np.array([x0, y0, 0.0]), np.array([x0 + L, y0 + W, H])
