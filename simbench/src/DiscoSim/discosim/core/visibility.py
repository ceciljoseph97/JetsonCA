"""Sensor sanity check: can each sensor see the person? Line of sight through the radar occluder slabs (walls, doors,
boxes, cabinet rows) and field of view, for the GUI warnings ("thermal: view blocked by wall_left"). Pure numpy."""
from __future__ import annotations
import math
import numpy as np


def segment_hits(p0, p1, occluders, eps=1e-6):
    """Occluder slabs crossed by the segment p0 -> p1: [(name, material, s)] sorted by s in (0, 1).
    occluders: [(name, center, size, yaw_deg, material)] as Environment.occluders()."""
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float); out = []
    for name, c, size, yaw, mat in occluders:
        a = math.radians(yaw); ca, sa = math.cos(a), math.sin(a)
        R = np.array([[ca, sa, 0.0], [-sa, ca, 0.0], [0.0, 0.0, 1.0]])           # world -> box frame
        q0 = R @ (p0 - np.asarray(c, float)); d = R @ (p1 - p0); h = np.asarray(size, float) / 2
        lo, hi = 0.0, 1.0; ok = True
        for k in range(3):
            if abs(d[k]) < eps:
                if abs(q0[k]) > h[k]: ok = False; break
                continue
            t1, t2 = (-h[k] - q0[k]) / d[k], (h[k] - q0[k]) / d[k]
            lo, hi = max(lo, min(t1, t2)), min(hi, max(t1, t2))
            if lo > hi: ok = False; break
        if ok and hi > 1e-4 and lo < 1 - 1e-4: out.append((name, mat, lo))
    return sorted(out, key=lambda x: x[2])


def in_fov(pos, look_at, target, hfov_deg, vfov_deg):
    """Target inside the sensor's (pinhole-like) field of view."""
    pos, la, tg = (np.asarray(x, float) for x in (pos, look_at, target))
    f = la - pos; f /= max(np.linalg.norm(f), 1e-9)
    r = np.cross(f, [0.0, 0.0, 1.0]); r /= max(np.linalg.norm(r), 1e-9); u = np.cross(r, f)
    v = tg - pos; z = v @ f
    if z <= 0.05: return False
    return abs(math.degrees(math.atan2(v @ r, z))) <= hfov_deg / 2 and abs(math.degrees(math.atan2(v @ u, z))) <= vfov_deg / 2


def check_sensors(poses, targets, occluders):
    """poses: {name: (kind, pos, look_at, hfov, vfov, ...)} (Viewport.sensor_poses); targets: person points (hips, head).
    -> {name: {"blocked_by": [names], "in_fov": bool, "ok": bool, "text": str}}"""
    out = {}
    for name, (kind, pos, la, hf, vf, *_r) in poses.items():
        blocked, seen = [], False
        for t in targets:
            hits = segment_hits(pos, t, occluders)
            if not hits: seen = True
            for n, m, _ in hits:
                if n not in blocked: blocked.append(n)
        fov = any(in_fov(pos, la, t, hf, vf) for t in targets)
        # radar sees through plasterboard / wood / glass (attenuated); cameras see through nothing
        ok = fov and (seen or kind == "radar")
        parts = []
        if not fov: parts.append("person outside the field of view")
        if not seen and blocked: parts.append(f"view {'attenuated' if kind == 'radar' else 'blocked'} by {', '.join(blocked[:3])}")
        out[name] = {"blocked_by": [] if seen else blocked, "in_fov": fov, "ok": ok and not (not seen and blocked),
                     "text": "; ".join(parts) or "sees the person"}
    return out
