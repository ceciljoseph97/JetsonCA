"""Interaction zones for drive mode, and click-to-go steering.

zones(env, seats): every chair / couch (action 'sit') and every desk / table / shelf (actions 'pick_up', 'drink').
spot(zone, actor_xy) -> where to stand, which way to face, how far away, where to draw the prompt.
Goto: follows a planner route, turns to the final heading, then reports done (the GUI then sits / picks up)."""
from __future__ import annotations
import math
import numpy as np

from discosim.avatar.teleop import SEAT_WORDS, seat_spot

SURFACE_WORDS = ("desk", "table", "shelf", "counter", "cabinet", "cupboard", "sideboard", "kitchen")
NOT_SURFACE = ("sensor", "radar", "mount", "tripod", "camera")
REACH = 1.6          # seat: sit directly from this distance (the sit clip blends in), as the E key
SURF_REACH = 0.65    # surface: use it from this distance
SHOW = 4.5           # zones drawn within this distance
ACTION_LABEL = {"sit": "Sit", "pick_up": "Pick up", "drink": "Drink", "up": "Stand up"}


def zones(env, seat_list):
    Z = [{"kind": "seat", "name": st["name"], "seat": st, "actions": ["sit"]} for st in seat_list]
    seat_names = {st["name"] for st in seat_list}
    for o in env.objects:
        sp = getattr(o, "spec", {}) or {}
        tag = f"{o.name} {sp.get('asset', '')} {sp.get('file', '')} {sp.get('type', '')}".lower()
        if o.name in seat_names or any(w in tag for w in SEAT_WORDS) or not any(w in tag for w in SURFACE_WORDS): continue
        if any(w in tag for w in NOT_SURFACE): continue
        if o.radio_V is None or not len(o.radio_V): continue
        V = np.asarray(o.radio_V, float); lo, hi = V.min(0), V.max(0)
        if hi[2] - lo[2] < 0.3: continue
        Z.append({"kind": "surface", "name": o.name, "lo": lo[:2], "hi": hi[:2], "top": float(hi[2]), "actions": ["pick_up", "drink"]})
    return Z


def spot(z, actor_xy):
    """-> dict(stand xy, heading rad, dist [m] from the actor to `stand`, anchor xyz for the prompt, approach xy to walk to)."""
    a = np.asarray(actor_xy, float)
    if z["kind"] == "seat":
        st = z["seat"]; pt, hd, dist = seat_spot(st, a)
        f = np.array([math.cos(hd), math.sin(hd)])
        approach = pt + 0.6 * f                                           # in front of the seat, facing it
        if not np.isfinite(dist): dist = float(np.linalg.norm(a - pt)) + 1.0
        return {"stand": pt, "heading": hd, "dist": dist, "anchor": np.r_[pt, 0.95], "approach": approach, "face": hd + math.pi}
    lo, hi = np.asarray(z["lo"]), np.asarray(z["hi"]); q = np.clip(a, lo, hi); n = a - q
    if np.linalg.norm(n) < 1e-6:                                          # inside the footprint: nearest edge
        d = np.array([a[0] - lo[0], hi[0] - a[0], a[1] - lo[1], hi[1] - a[1]]); k = int(np.argmin(d))
        n = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]][k], float); q = a.copy()
    n = n / np.linalg.norm(n); stand = q + 0.45 * n; face = math.atan2(-n[1], -n[0])
    return {"stand": stand, "heading": face, "dist": float(np.linalg.norm(a - stand)), "anchor": np.r_[q, z["top"] + 0.25],
            "approach": stand, "face": face}


def reach(z):
    return REACH if z["kind"] == "seat" else SURF_REACH


class Goto:
    """Walk a route (list of xy), then turn to `face` (rad). step(x, y, h) -> (v, w, done)."""
    def __init__(self, path, face, zone, action, v_walk=1.0):
        self.path = [np.asarray(p, float) for p in path]; self.i = 0; self.face = face; self.zone = zone; self.action = action
        self.v = v_walk; self.t_stuck = 0.0; self.last_d = None

    def step(self, x, y, h, dt=0.033):
        p = np.array([x, y])
        while self.i < len(self.path) - 1 and np.linalg.norm(self.path[self.i] - p) < 0.3: self.i += 1
        tgt = self.path[self.i]; d = float(np.linalg.norm(tgt - p)); last = self.i == len(self.path) - 1
        if last and d < 0.15:
            dpsi = (self.face - h + math.pi) % (2 * math.pi) - math.pi
            return 0.0, float(np.clip(4.0 * dpsi, -2.5, 2.5)), abs(dpsi) < 0.2
        bearing = math.atan2(tgt[1] - y, tgt[0] - x); dpsi = (bearing - h + math.pi) % (2 * math.pi) - math.pi
        v = self.v * max(0.0, math.cos(dpsi)) ** 2 * (min(1.0, max(0.35, d / 0.6)) if last else 1.0)
        if self.last_d is not None and abs(self.last_d - d) < 1e-3 and v > 0.05: self.t_stuck += dt
        self.last_d = d
        return v, float(np.clip(3.5 * dpsi, -2.5, 2.5)), False

    @property
    def stuck(self):
        return self.t_stuck > 1.5
