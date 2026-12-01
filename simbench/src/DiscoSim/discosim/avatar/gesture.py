"""Hand gestures of a seated operator in front of a radar rig (gestureEdge scene).

A scenario step {"action": "gestures", "gestures": {...}} holds the body in the pose it reached (e.g. seated) and
plays a sequence of gesture takes with the right hand. Each take: rest (Idle) -> prep (hand rises from its rest pose to
the start point, arcing over obstacles) -> settle -> stroke -> post-hold -> retract (back to rest). The class label
covers prep .. retract; `stroke` gives the stroke interval.

Positions are in the RIG frame: origin = mean of the radar positions, b = boresight (mean look direction), l = radar
left (z x b), u = b x l. A point (d, y, z) = origin + d b + y l + z u, i.e. d = distance in front of the radars.
The operator faces the radars, so the operator's left is -l and "clockwise" is as the operator sees it.

Classes (defaults from the gestureEdge spec; ranges are sampled per take, seeded):
  Push        hand 40 -> 20 cm from the radars and back, 0.3-0.5 s per direction
  Pull        20 -> 40 cm and back
  Swipe_Left / Swipe_Right   30-40 cm sideways sweep at ~30 cm, 0.3-0.5 s (operator's left / right)
  Circle_CW / Circle_CCW     radius 10-15 cm, one loop in 0.7-0.9 s, in the plane facing the radars
  Hold        open palm held at ~30 cm for 1.0-1.6 s (physiological tremor)
Palm faces the radars, fingers up, during the gesture; open hand (fingers nearly straight).
Step options (all optional): classes, reps (per class), seed, rest_s [lo, hi] (Idle before each take), lead_s,
protocol ("stroke": quick 0.3-0.5 s strokes as in the gestureEdge spec; "sweep": the slow drive-clip motion measured in
the real BGT clips, Push / Pull / Hold only; ranges in SWEEP, override with sweep: {...}),
zone_d (centre distance, m), zone_y / zone_z (centre offsets, m; defaults 0.08 = towards the right hand, 0.12 = above
the radars, so the wrist stays above the table), body_motion {breath_deg, breath_hz, sway_deg, drift_m, on} (breathing and postural sway of the seated body),
jitter_y / jitter_z (per-take spread, m), elbow_min_z (m, default
table height + 0.09: the forearm stays above the table), table_z (default radar height - 0.12).
Between takes the right hand rests on the table (palm down, in front of the right shoulder); the first second of the
step moves it there from the base pose (labelled Idle).
speed [lo, hi] (time scale), labels {class: name} (renaming for a training set)."""
from __future__ import annotations
import itertools, math
import numpy as np

_UID = itertools.count()
CLASSES = ("Push", "Pull", "Swipe_Left", "Swipe_Right", "Circle_CW", "Circle_CCW", "Hold")
IDLE = "Idle"
OPEN_CURL = 0.15                      # finger curl during a gesture (1 = relaxed default)
REST_CURL = 0.3                       # hand resting flat-ish on the table
REST_FWD, REST_SIDE = 0.28, 0.17      # resting hand: in front of the hips / to the right (seated at a table)
REST_LIFT = 0.05                      # palm-centre height above the table top (hand thickness)
SETTLE_S = 1.0                        # base pose (e.g. hands on the lap) -> right hand resting on the table


def min_jerk(u):
    u = min(max(u, 0.0), 1.0); return u * u * u * (10 - 15 * u + 6 * u * u)


def ease_linear(u, ramp):
    """0 -> 1 at constant speed with smooth (min-jerk-like) start and stop, each `ramp` of the unit interval."""
    u = min(max(u, 0.0), 1.0); r = min(max(ramp, 1e-3), 0.5); v = 1.0 / (1.0 - r)            # plateau speed
    if u < r: return v * (u * u / (2 * r))
    if u > 1 - r: return 1.0 - v * ((1 - u) ** 2 / (2 * r))
    return v * (r / 2 + (u - r))


# Sweep protocol (gestureEdge collect_drive "drive" clips, measured 2026-11-06 from 26 takes per class): about 1 s to
# reach the start, then a slow sweep over ~5-6 s: Push ~70 -> ~22 cm, Pull ~18 -> ~70 cm (range centroid, includes the
# arm), Palm Hold steady at 30-42 cm. Hand distances here are the palm's; the arm adds range behind it.
SWEEP = {"far": [0.44, 0.52], "near": [0.15, 0.21], "sweep_s": [5.8, 7.0], "hold_d": [0.28, 0.40], "hold_s": [7.0, 8.2],
         "prep_s": [0.7, 1.1], "ramp": 0.12}


def rig_frame(radars):
    """radars: [(position, look_at)] -> origin, b, l, u (unit vectors)."""
    P = np.array([r[0] for r in radars], float); L = np.array([r[1] for r in radars], float)
    o = P.mean(0); b = (L - P).mean(0); b /= np.linalg.norm(b)
    l = np.cross([0, 0, 1.0], b); l /= np.linalg.norm(l); u = np.cross(b, l)
    return o, b, l, u


class Take:
    """One gesture: sampled parameters and its timeline (seconds from the take start)."""

    def __init__(self, cls, rng, opt, t_rest):
        self.cls = cls; U = lambda a, b: float(rng.uniform(a, b))
        sp = opt.get("speed", [0.9, 1.1]); k = U(*sp)                     # tempo of the whole take
        self.cy = opt.get("zone_y", 0.08) + U(-1, 1) * opt.get("jitter_y", 0.04)
        self.cz = opt.get("zone_z", 0.12) + U(-1, 1) * opt.get("jitter_z", 0.03)
        d0 = opt.get("zone_d", 0.30); self.protocol = opt.get("protocol", "stroke")
        self.rest = t_rest; self.prep = U(0.45, 0.7) * k; self.settle = U(0.05, 0.2); self.post = U(0.1, 0.3)
        self.retract = U(0.45, 0.75) * k
        if self.protocol == "sweep" and cls in ("Push", "Pull", "Hold"):
            sw = {**SWEEP, **(opt.get("sweep") or {})}
            self.prep = U(*sw["prep_s"]) * k; self.settle = U(0.0, 0.15)
            if cls == "Hold":
                d = U(*sw["hold_d"]); T = U(*sw["hold_s"]); ph = rng.uniform(0, 2 * math.pi, 6); fr = rng.uniform(8.0, 12.0, 3)
                amp = U(0.001, 0.002); self.stroke = T
                self.f = lambda s: (d + amp * math.sin(fr[0] * 2 * math.pi * s + ph[0]) + 0.006 * math.sin(0.5 * s + ph[3]),
                                    amp * math.sin(fr[1] * 2 * math.pi * s + ph[1]) + 0.004 * math.sin(0.4 * s + ph[4]),
                                    amp * math.sin(fr[2] * 2 * math.pi * s + ph[2]) + 0.004 * math.sin(0.45 * s + ph[5]))
            else:
                far, near, T = U(*sw["far"]), U(*sw["near"]), U(*sw["sweep_s"]) / k; ramp = float(sw["ramp"])
                a, c = (far, near) if cls == "Push" else (near, far)
                wob = U(0.0, 0.015); fw = U(0.3, 0.7)                     # a slightly uneven hand speed
                self.stroke = T
                self.f = lambda s: (a + (c - a) * ease_linear(s / T, ramp) + wob * math.sin(2 * math.pi * fw * s) * math.sin(math.pi * min(s / T, 1)), 0.0, 0.0)
        elif cls in ("Push", "Pull"):
            far, near = d0 + U(0.07, 0.13), d0 - U(0.07, 0.13)             # ~40 -> ~20 cm at d0 = 0.30
            a, c = (far, near) if cls == "Push" else (near, far)
            t1, t2, pause = U(0.3, 0.5) * k, U(0.3, 0.5) * k, U(0.03, 0.12)
            self.stroke = t1 + pause + t2
            self.f = lambda s: (a + (c - a) * min_jerk(s / t1) if s < t1 else c if s < t1 + pause
                                else c + (a - c) * min_jerk((s - t1 - pause) / t2), 0.0, 0.0)
        elif cls.startswith("Swipe"):
            A, d = U(0.30, 0.40), d0 + U(-0.04, 0.04); T = U(0.3, 0.5) * k
            sgn = -1.0 if cls == "Swipe_Left" else 1.0                     # operator's left = rig -l
            arc = U(0.0, 0.03)
            self.stroke = T
            self.f = lambda s: (d, sgn * A * (min_jerk(s / T) - 0.5), arc * math.sin(math.pi * min(s / T, 1.0)))
        elif cls.startswith("Circle"):
            r, d = U(0.10, 0.15), d0 + U(-0.03, 0.03); T = U(0.7, 0.9) * k
            sgn = -1.0 if cls == "Circle_CW" else 1.0                      # + rotation about b = CCW as the operator sees it
            self.stroke = T
            self.f = lambda s: (d, r * math.cos(math.pi / 2 + sgn * 2 * math.pi * min_jerk(s / T)),
                                r * math.sin(math.pi / 2 + sgn * 2 * math.pi * min_jerk(s / T)))     # centred on the zone
        elif cls == "Hold":
            d = d0 + U(-0.05, 0.05); T = U(1.0, 1.6)
            ph = rng.uniform(0, 2 * math.pi, 6); fr = rng.uniform(8.0, 12.0, 3); amp = U(0.001, 0.002)
            self.stroke = T
            self.f = lambda s: (d + amp * math.sin(fr[0] * 2 * math.pi * s + ph[0]) + 0.004 * math.sin(0.7 * s + ph[3]),
                                amp * math.sin(fr[1] * 2 * math.pi * s + ph[1]) + 0.003 * math.sin(0.5 * s + ph[4]),
                                amp * math.sin(fr[2] * 2 * math.pi * s + ph[2]) + 0.003 * math.sin(0.6 * s + ph[5]))
        else:
            raise ValueError(f"unknown gesture '{cls}' (have {CLASSES})")
        self.t_prep = self.rest; self.t_stroke = self.t_prep + self.prep + self.settle
        self.t_retract = self.t_stroke + self.stroke + self.post; self.duration = self.t_retract + self.retract

    def local(self, s):
        """Stroke-path point (d, y, z) at stroke time s (clamped), including the take's zone offset."""
        d, y, z = self.f(min(max(s, 0.0), self.stroke)); return d, y + self.cy, z + self.cz

    def samples(self, n=24):
        return [self.local(s) for s in np.linspace(0, self.stroke, n)]


class GestureTrack:
    """A sequence of takes after a held pose; evaluated by Scenario.hand(t) and Scenario.labels()."""

    def __init__(self, opt, radars, t0, seed_offset=0, release=False, body_xy=None, heading=None):
        """release: more motion follows the step -> the hand goes back to its base pose in the last SETTLE_S."""
        opt = dict(opt or {}); self.opt = opt; self.t0 = t0; self.release = release; self.uid = next(_UID)
        self.o, self.b, self.l, self.u = rig_frame(radars)
        rng = np.random.default_rng(int(opt.get("seed", 0)) + seed_offset)
        classes = list(opt.get("classes") or CLASSES); reps = int(opt.get("reps", 2))
        order = [c for c in classes for _ in range(reps)]; rng.shuffle(order)
        rest = opt.get("rest_s", [1.0, 2.0]); lead = float(opt.get("lead_s", SETTLE_S + 0.6)); names = dict(opt.get("labels") or {})
        self.takes, t = [], t0
        for i, c in enumerate(order):
            tk = Take(c, rng, opt, lead if i == 0 else float(rng.uniform(*rest)))
            tk.start = t; tk.label = names.get(c, c); tk.index = i; self.takes.append(tk); t += tk.duration
        self.t1 = t + float(rng.uniform(*rest)) if order else t0 + lead
        if release: self.t1 = max(self.t1, t + SETTLE_S + 0.3)
        # hand orientation during a gesture: palm towards the radars (normal -b), fingers up, tilted 15 deg to the radars
        self.n = -self.b; f = self.u * math.cos(math.radians(15)) - self.b * math.sin(math.radians(15)); self.fdir = f / np.linalg.norm(f)
        # body micro-motion of the seated operator (own seed stream: the takes stay as they were)
        bo = {**BODY_MOTION, **(opt.get("body_motion") or {})}; br = np.random.default_rng([int(opt.get("seed", 0)), 7, seed_offset])
        self.breath = (math.radians(br.uniform(*bo["breath_deg"])), br.uniform(*bo["breath_hz"]), br.uniform(0, 2 * math.pi))
        self.sway = [(math.radians(bo["sway_deg"]) * w, br.uniform(0.04, 0.3), br.uniform(0, 2 * math.pi), axis)
                     for axis in ("pitch", "roll") for w in br.dirichlet([1, 1, 1])]
        self.drift = [(bo["drift_m"] * w, br.uniform(0.03, 0.2), br.uniform(0, 2 * math.pi), ax) for ax in (0, 1) for w in br.dirichlet([1, 1])]
        self.body_on = bool(bo.get("on", True)); self.face_rig = bool(bo.get("face_rig", True)); self.face_max = math.radians(bo["face_max_deg"])
        self.head = [(math.radians(bo[f"head_{ax}_deg"]) * w, br.uniform(0.07, 0.35), br.uniform(0, 2 * math.pi), ax)
                     for ax in ("yaw", "pitch", "roll") for w in br.dirichlet([1, 1, 1])]
        self.table_z = float(opt.get("table_z", self.o[2] - 0.12))              # radars on a 12 cm stand
        self.elbow_min_z = float(opt.get("elbow_min_z", self.table_z + 0.09))
        # resting hand on the table: fixed in the world (in front of the right shoulder of the seated body)
        self.rest_xy = None
        if body_xy is not None and heading is not None:
            fw = np.array([math.cos(heading), math.sin(heading)]); right = np.array([math.sin(heading), -math.cos(heading)])
            self.rest_xy = np.asarray(body_xy, float) + REST_FWD * fw + REST_SIDE * right

    def body_motion(self, t, M, xy, heading):
        """Breathing (spine pitch at the breathing rate) + postural sway (slow pitch / roll) + a few mm of hip drift.
        M: {bone: world rotation} of the held pose (changed in place); xy: hips position -> new xy."""
        if not self.body_on: return xy
        tt = t - self.t0; A, f, ph = self.breath
        env = min_jerk(tt / 1.0)                                          # fades in from the held pose ...
        if self.release: env = min(env, min_jerk((self.t1 - t) / 1.0))   # ... and out before the next step
        if env <= 0.0: return xy
        pitch = A * 0.5 * (1 - math.cos(2 * math.pi * f * tt + ph)); roll = 0.0
        for a, fr, p, ax in self.sway:
            v = a * math.sin(2 * math.pi * fr * tt + p)
            if ax == "pitch": pitch += v
            else: roll += v
        pitch *= env; roll *= env
        fwd = np.array([math.cos(heading), math.sin(heading), 0.0]); left = np.array([-math.sin(heading), math.cos(heading), 0.0])
        for b in UPPER:
            if b in M:
                s = LEAN_SHARE.get(b, 1.0); M[b] = axis_angle(left, pitch * s) @ axis_angle(fwd, roll * s) @ M[b]
        z = np.array([0, 0, 1.0])
        wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
        facing = lambda b: math.atan2(*(M[b] @ np.array([1.0, 0, 0]))[[1, 0]])
        if self.face_rig and "Spine2" in M and "Head" in M:           # chest, then head, towards the rig
            want = math.atan2(self.o[1] - xy[1], self.o[0] - xy[0])
            c = env * float(np.clip(wrap(want - facing("Spine2")), -self.face_max, self.face_max))
            for b in UPPER:
                if b in M: M[b] = axis_angle(z, c * LEAN_SHARE.get(b, 1.0)) @ M[b]
            h = env * float(np.clip(wrap(want - facing("Head")), -self.face_max, self.face_max))
            for b, sh in (("Neck", 0.4), ("Head", 1.0)):
                if b in M: M[b] = axis_angle(z, h * sh) @ M[b]
        if "Head" in M:                                                 # idle head movement
            hy = hp = hr = 0.0
            for a, fr, p, ax in self.head:
                v = a * math.sin(2 * math.pi * fr * tt + p)
                if ax == "yaw": hy += v
                elif ax == "pitch": hp += v
                else: hr += v
            hf = M["Head"] @ np.array([1.0, 0, 0]); hf[2] = 0; hf /= max(np.linalg.norm(hf), 1e-9); hl = np.cross(z, hf)
            Rh = axis_angle(z, env * hy) @ axis_angle(hl, env * hp) @ axis_angle(hf, env * hr)
            for b, sh in (("Neck", 0.35), ("Head", 1.0)):
                if b in M: M[b] = (Rh if sh == 1.0 else axis_angle(z, 0.35 * env * hy)) @ M[b]
        d = np.zeros(2)
        for a, fr, p, ax in self.drift: d[ax] += a * math.sin(2 * math.pi * fr * tt + p)
        return np.asarray(xy, float) + env * d

    def world(self, d, y, z):
        return self.o + d * self.b + y * self.l + z * self.u

    def take_at(self, t):
        for tk in self.takes:
            if tk.start <= t < tk.start + tk.duration: return tk
        return None

    def hand(self, t):
        """-> {"pos", "n", "f" (gesture target palm centre / normal / finger dir), "a" (0 hand resting on the table .. 1 at
        the gesture target), "settle" (0 base pose .. 1 resting on the table; first SETTLE_S of the step), "take", "reach",
        "rig", "label", "table_z", "elbow_min_z"}. The hand rests on the table between takes."""
        settle = min_jerk((t - self.t0) / SETTLE_S)
        if self.release: settle = min(settle, min_jerk((self.t1 - t) / SETTLE_S))
        out = {"a": 0.0, "settle": settle, "pos": None, "n": self.n, "f": self.fdir, "take": None, "reach": [],
               "rig": (self.b, self.l, self.u), "label": IDLE, "table_z": self.table_z, "elbow_min_z": self.elbow_min_z,
               "rest_xy": self.rest_xy}
        tk = self.take_at(t)
        if tk is None or t - tk.start < tk.t_prep: return out
        s = t - tk.start
        if s < tk.t_stroke:
            a = min_jerk((s - tk.t_prep) / tk.prep); loc = tk.local(0.0)
        elif s < tk.t_retract:
            a = 1.0; loc = tk.local(s - tk.t_stroke)
        else:
            a = 1.0 - min_jerk((s - tk.t_retract) / tk.retract); loc = tk.local(tk.stroke)
        out.update(a=a, pos=self.world(*loc), take=(self.uid, tk.index), reach=[self.world(*q) for q in tk.samples()], label=tk.label)
        return out

    def labels(self):
        out, t = [], self.t0
        for tk in self.takes:
            a, b = tk.start + tk.t_prep, tk.start + tk.duration
            if a > t + 1e-6: out.append({"t0": round(t, 3), "t1": round(a, 3), "label": IDLE, "clip": "gesture"})
            out.append({"t0": round(a, 3), "t1": round(b, 3), "label": tk.label, "clip": "gesture", "gesture": tk.cls,
                        "stroke": [round(tk.start + tk.t_stroke, 3), round(tk.start + tk.t_stroke + tk.stroke, 3)]})
            t = b
        if self.t1 > t + 1e-6: out.append({"t0": round(t, 3), "t1": round(self.t1, 3), "label": IDLE, "clip": "gesture"})
        return out


# ---------------------------------------------------------------- avatar side: lean + right-arm IK + hand pose
ARM = ("RightArm", "RightForeArm", "RightHand")
UPPER = ("Spine", "Spine1", "Spine2", "Neck", "Head", "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
         "RightShoulder", "RightArm", "RightForeArm", "RightHand")
LEAN_SHARE = {"Spine": 1 / 3, "Spine1": 2 / 3}
MAX_LEAN = math.radians(35.0)
# seated body micro-motion (adds the body's slow Doppler that keeps a still person visible after the MTI)
# Effective values, calibrated 2026-11-06 so that simulated Idle clips match the real BGT Idle contrast relative to the
# gesture classes (5 Hz gesture profile, simreal/compare.py); smaller than a real chest excursion because the model's
# body reflects uniformly and is not partly hidden by the table / hand as in the real setup.
BODY_MOTION = {"breath_deg": [0.2, 0.35], "breath_hz": [0.2, 0.3], "sway_deg": 0.15, "drift_m": 0.002, "on": True,
               # chest and head turned towards the radar / camera rig (the seated mocap frame looks to one side), and a
               # small idle head movement (deg, sums of slow sines)
               "face_rig": True, "face_max_deg": 40.0, "head_yaw_deg": 4.0, "head_pitch_deg": 2.5, "head_roll_deg": 1.5}


def axis_angle(k, a):
    k = np.asarray(k, float); k = k / np.linalg.norm(k); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


class HandIK:
    """Applies Scenario.hand(t) to a posed avatar: torso lean (as much as the take needs to reach its nearest point),
    two-bone right-arm IK with the elbow down / out, hand orientation, forearm twist share, open fingers."""

    def __init__(self, avatar):
        self.av = avatar; I = avatar.index
        self.idx = [I[b] for b in ARM]
        pr = avatar.p_rest
        self.l1 = float(np.linalg.norm(pr[I["RightForeArm"]] - pr[I["RightArm"]]))
        self.l2 = float(np.linalg.norm(pr[I["RightHand"]] - pr[I["RightForeArm"]]))
        mid, ind, pin = pr[I["RightHandMiddle1"]], pr[I["RightHandIndex1"]], pr[I["RightHandPinky1"]]
        self.palm_len = float(np.linalg.norm(mid - pr[I["RightHand"]])) * 0.8     # wrist -> palm centre
        d0 = mid - pr[I["RightHand"]]; d0 /= np.linalg.norm(d0)
        a0 = ind - pin; n0 = np.cross(a0, d0); n0 -= (n0 @ d0) * d0; n0 /= np.linalg.norm(n0)
        # palm normal sign: for the right hand, (index - pinky) x fingers points out of the palm; check with the mesh
        self.B0 = np.c_[d0, n0, np.cross(d0, n0)]; self.R0 = avatar.R_rest[I["RightHand"]]
        self.lean_cache = {}

    def hand_rot(self, f, n):
        f = f / np.linalg.norm(f); n = n - (n @ f) * f; n /= np.linalg.norm(n)
        return np.c_[f, n, np.cross(f, n)] @ self.B0.T @ self.R0

    def palm_frame(self, R_hand):
        B = R_hand @ self.R0.T @ self.B0; return B[:, 0], B[:, 1]           # finger dir, palm normal

    def _lean_rot(self, rot, R, p, angle):
        I = self.av.index
        left = p[I["LeftUpLeg"]] - p[I["RightUpLeg"]]; left[2] = 0; left /= np.linalg.norm(left)
        out = dict(rot)
        for b in UPPER:
            if b in out: out[b] = axis_angle(left, angle * LEAN_SHARE.get(b, 1.0)) @ out[b]
        return out

    def lean_for(self, key, rot, hips, R, p, pts, fdir):
        """Smallest forward lean (rad) so that the wrist reaches every point of the take within 96 % of the arm."""
        if key in self.lean_cache: return self.lean_cache[key]
        reach = 0.96 * (self.l1 + self.l2); best = MAX_LEAN; wr = [q - self.palm_len * fdir for q in pts]
        for a in np.arange(0.0, MAX_LEAN + 1e-9, math.radians(2.5)):
            _, pl = self.av.joint_world(self._lean_rot(rot, R, p, a), hips)
            if max(np.linalg.norm(w - pl[self.idx[0]]) for w in wr) <= reach: best = a; break
        self.lean_cache[key] = best; return best

    def rest_frame(self, sh, h):
        """Right hand resting on the table in front of the shoulder: palm centre, finger dir (to the radars), palm normal (down)."""
        b, l, u = h["rig"]; bh = b - (b @ np.array([0, 0, 1.0])) * np.array([0, 0, 1.0]); bh /= np.linalg.norm(bh)
        if h.get("rest_xy") is not None: P = np.array([h["rest_xy"][0], h["rest_xy"][1], 0.0])
        else: P = sh - 0.30 * bh - 0.02 * l
        P[2] = h["table_z"] + REST_LIFT
        return P, -bh, np.array([0, 0, -1.0])

    def apply(self, rot, hips, R, p, h, curl_cb):
        """rot: mapped-bone world rotations of the base pose (after foot lock); h: Scenario.hand(t)."""
        av = self.av; a = float(h["a"]); settle = float(h["settle"]); b, l, u = h["rig"]
        iu, il, ih = self.idx
        lean = self.lean_for(h["take"], rot, hips, R, p, h["reach"], h["f"]) * a if h["take"] is not None else 0.0
        rot = self._lean_rot(rot, R, p, lean) if lean > 1e-6 else dict(rot)
        R1, p1 = av.joint_world(rot, hips); sh = p1[iu]
        pref = -u * 0.75 + l * 0.55 + b * 0.25                                    # elbow down, out to the right, back
        rP, rF, rN = self.rest_frame(sh, h)
        zr = h["table_z"] + 0.05                                                   # forearm lying on the table
        if settle < 1.0:                                  # base pose -> resting on the table: up beside the body, then over
            fb, nb = self.palm_frame(R1[ih]); P0 = p1[ih] + self.palm_len * fb; E0 = p1[il]
            zc = h["table_z"] + 0.12
            c1 = P0 + 0.12 * b + 0.10 * l; c1[2] = zc; c2 = rP.copy(); c2[2] = zc
            s = settle; palm = (1 - s) ** 3 * P0 + 3 * s * (1 - s) ** 2 * c1 + 3 * s * s * (1 - s) * c2 + s ** 3 * rP
            fm = u * 0.35 + l; fm /= np.linalg.norm(fm); nm = -b                 # turn via fingers-to-the-side
            if s < 0.5: f = self._slerp_dir(fb, fm, 2 * s); n = self._slerp_dir(nb, nm, 2 * s)
            else: f = self._slerp_dir(fm, rF, 2 * s - 1); n = self._slerp_dir(nm, rN, 2 * s - 1)
            wr1 = rP - self.palm_len * rF; E1 = self.elbow_at(sh, wr1, self.elbow_pole(sh, wr1, pref, zr, out=l))
            em = (1 - s) * E0 + s * E1; curl = 1.0 + (REST_CURL - 1.0) * s; twist_w = s
        elif a <= 0.0:                                    # resting
            palm, f, n = rP, rF, rN; em = None; zmin = zr; curl = REST_CURL; twist_w = 1.0
        else:                                             # rest <-> gesture: a low arc over the table
            tgt = h["pos"]
            if a < 1.0:
                ctrl = 0.5 * (rP + tgt); ctrl[2] = max(rP[2], tgt[2]) + 0.06
                palm = (1 - a) ** 2 * rP + 2 * a * (1 - a) * ctrl + a * a * tgt
                f = self._slerp_dir(rF, h["f"], a); n = self._slerp_dir(rN, h["n"], a)
                wr0 = rP - self.palm_len * rF; E0 = self.elbow_at(sh, wr0, self.elbow_pole(sh, wr0, pref, zr, out=l))
                wr1 = tgt - self.palm_len * h["f"]; E1 = self.elbow_at(sh, wr1, self.elbow_pole(sh, wr1, pref, h["elbow_min_z"], out=l))
                em = (1 - a) * E0 + a * E1
            else:
                palm, f, n = tgt, h["f"], h["n"]; em = None; zmin = h["elbow_min_z"]
            curl = REST_CURL + (OPEN_CURL - REST_CURL) * a; twist_w = 1.0
        Rh = self.hand_rot(f, n); f = Rh @ self.R0.T @ self.B0[:, 0]
        wrist = palm - self.palm_len * f
        if em is None:
            pole = self.elbow_pole(sh, wrist, pref, zmin, out=l)
        else:                                             # the elbow follows a straight line between its two end positions
            dh = (wrist - sh) / max(np.linalg.norm(wrist - sh), 1e-9)
            pe = (em - sh) - ((em - sh) @ dh) * dh; pp = pref - (pref @ dh) * dh     # regularized: never parallel to the arm
            pole = pe + pp / max(np.linalg.norm(pp), 1e-9) * max(0.0, 0.05 - float(np.linalg.norm(pe)))  # only near the axis
        from discosim.avatar.ik import two_bone
        ru, rl, _ = two_bone(R1, p1, (iu, il, ih), wrist, pole=pole)
        rot["RightArm"], rot["RightForeArm"] = ru, rl
        # forearm takes half of the hand's twist about the forearm axis (less candy-wrapper at the wrist)
        R2, p2 = av.joint_world(rot, hips)
        e = p2[ih] - p2[il]; e /= np.linalg.norm(e)
        follow = R2[il] @ av.R_rest[il].T @ av.R_rest[ih]                  # hand rigidly following the forearm
        Rrel = Rh @ follow.T
        w = math.sqrt(max(0.0, 1 + np.trace(Rrel))) / 2
        v = np.array([Rrel[2, 1] - Rrel[1, 2], Rrel[0, 2] - Rrel[2, 0], Rrel[1, 0] - Rrel[0, 1]]) / (4 * max(w, 1e-6))
        tw = 2 * math.atan2(float(v @ e), w)
        rot["RightForeArm"] = axis_angle(e, 0.5 * tw * twist_w) @ rot["RightForeArm"]
        rot["RightHand"] = Rh
        curl_cb("Right", curl)
        return rot

    def elbow_pole(self, sh, wrist, pole, zmin, out=None):
        """Bend direction: the preferred pole (down / out / back), swivelled about the shoulder-wrist axis just enough to
        keep the elbow above zmin (the table), or as high as possible."""
        d = wrist - sh; dist = float(np.clip(np.linalg.norm(d), abs(self.l1 - self.l2) + 1e-4, self.l1 + self.l2 - 1e-4))
        dh = d / max(np.linalg.norm(d), 1e-9)
        ca = (self.l1 ** 2 + dist ** 2 - self.l2 ** 2) / (2 * self.l1 * dist); r = self.l1 * math.sqrt(max(0.0, 1 - ca * ca))
        c = sh + dh * self.l1 * ca
        e1 = pole - (pole @ dh) * dh
        if np.linalg.norm(e1) < 1e-6: return pole
        e1 /= np.linalg.norm(e1); e2 = np.cross(dh, e1)
        A, B = r * e1[2], r * e2[2]; K = math.hypot(A, B)
        if c[2] + A >= zmin or K < 1e-9: return e1                          # preferred elbow already high enough
        psi = math.atan2(B, A); q = (zmin - c[2]) / K
        if q >= 1: phi = psi
        else:
            w = math.acos(max(-1.0, q)); cand = [psi - w, psi + w]
            side = pole if out is None else out                                    # stay on the outer side: continuous
            phi = max(cand, key=lambda x: float((math.cos(x) * e1 + math.sin(x) * e2) @ side))
        return math.cos(phi) * e1 + math.sin(phi) * e2

    def elbow_at(self, sh, wrist, pole):
        d = wrist - sh; dist = float(np.clip(np.linalg.norm(d), abs(self.l1 - self.l2) + 1e-4, self.l1 + self.l2 - 1e-4))
        dh = d / max(np.linalg.norm(d), 1e-9); ca = (self.l1 ** 2 + dist ** 2 - self.l2 ** 2) / (2 * self.l1 * dist)
        e = pole - (pole @ dh) * dh; e /= max(np.linalg.norm(e), 1e-9)
        return sh + dh * self.l1 * ca + e * self.l1 * math.sqrt(max(0.0, 1 - ca * ca))

    @staticmethod
    def _slerp_dir(x, y, a):
        x = x / np.linalg.norm(x); y = y / np.linalg.norm(y); c = float(np.clip(x @ y, -1, 1))
        if c > 0.9999: return y
        th = math.acos(c); return (math.sin((1 - a) * th) * x + math.sin(a * th) * y) / math.sin(th)


# ---------------------------------------------------------------- drive mode: standing hand gestures (right hand)
# Hand shapes: finger curl as a scale of the relaxed curl (1 = relaxed, ~0 straight, ~3 fist), thumb fold (1 across the
# palm, < 0 spread). Orientation in the body frame: "show" = palm to the front, fingers up; "point" = index forward,
# palm to the left / down; "thumb" = knuckles forward, palm to the left (thumb on top).
FIST = 3.1
HAND_SHAPES = {
    "open": {"Index": 0.08, "Middle": 0.08, "Ring": 0.1, "Pinky": 0.12, "Thumb": -0.35},
    "fist": {"Index": FIST, "Middle": FIST, "Ring": FIST, "Pinky": FIST, "Thumb": 1.0},
    "point": {"Index": 0.05, "Middle": FIST, "Ring": FIST, "Pinky": FIST, "Thumb": 0.9},
    "victory": {"Index": 0.05, "Middle": 0.05, "Ring": FIST, "Pinky": FIST, "Thumb": 1.0},
    "rock": {"Index": 0.05, "Middle": FIST, "Ring": FIST, "Pinky": 0.05, "Thumb": 0.8},
    "thumb_up": {"Index": FIST, "Middle": FIST, "Ring": FIST, "Pinky": FIST, "Thumb": -0.45},
    "four": {"Index": 0.08, "Middle": 0.08, "Ring": 0.1, "Pinky": 0.12, "Thumb": 1.0},
    "claw": {"Index": 1.3, "Middle": 1.3, "Ring": 1.3, "Pinky": 1.3, "Thumb": 0.5},
}
# name: label, shape, orientation, motion, stroke seconds. Static shapes are held; the radar gestures (gestureEdge
# classes) move the open palm in front of the chest.
STAND_GESTURES = {
    "wave": ("wave", "open", "wave", "wave", 1.9),                 # friendly wave beside the head (also key 1 / action "wave")
    "open_palm": ("hand_open_palm", "open", "show", "hold", 1.3),
    "fist": ("hand_fist", "fist", "show", "hold", 1.3),
    "point": ("hand_point", "point", "point", "hold", 1.3),
    "victory": ("hand_victory", "victory", "show", "hold", 1.3),
    "thumb_up": ("hand_thumb_up", "thumb_up", "thumb", "hold", 1.3),
    "rock": ("hand_rock", "rock", "show", "hold", 1.3),
    "push": ("hand_push", "open", "show", "push", 0.9),
    "pull": ("hand_pull", "open", "show", "pull", 0.9),
    "swipe_left": ("hand_swipe_left", "open", "show", "swipe_left", 0.55),
    "swipe_right": ("hand_swipe_right", "open", "show", "swipe_right", 0.55),
    "circle_cw": ("hand_circle_cw", "open", "show", "circle_cw", 0.9),
    "circle_ccw": ("hand_circle_ccw", "open", "show", "circle_ccw", 0.9),
}
# Target gestures: the hand moves around an absolute point in front of a radar (Teleop.target_action gives target = the
# gesture's centre point, toward = unit vector hand -> radar); stroke seconds are nominal, scaled per take.
# Infineon 60 GHz FMCW radar gesture data set (Seifi, Sukianto, Carbonelli 2024, doi:10.21227/s12w-cc46): full-arm
# swipes and push towards the radar, ~0.3-0.5 s, palm to the radar.
STAND_GESTURES.update({
    "ifx_push": ("Push", "open", "target", "push", 0.40),
    "ifx_swipe_left": ("SwipeLeft", "open", "target", "swipe_left", 0.40),
    "ifx_swipe_right": ("SwipeRight", "open", "target", "swipe_right", 0.40),
    "ifx_swipe_up": ("SwipeUp", "open", "target", "swipe_up", 0.40),
    "ifx_swipe_down": ("SwipeDown", "open", "target", "swipe_down", 0.40),
    "ifx_move": ("Background", "open", "target", "move", 0.80),       # background: an aimless hand movement
})
G_RAISE, G_POST, G_LOWER = 0.5, 0.2, 0.5


def _mix_shape(a, b, u):
    A = HAND_SHAPES[a] if isinstance(a, str) else a; B = HAND_SHAPES[b] if isinstance(b, str) else b
    return {k: (1 - u) * A[k] + u * B[k] for k in A}


# Shape of the target (Infineon data-set) strokes; ifx/takes.py overrides these from ifx/calibration.json ("tempo").
#   swipe_bulge_m: how far the hand comes towards the radar mid-swipe (a full-arm swipe pivots at the shoulder: an arc)
#   vswipe_amp:    extra length factor of vertical swipes (on top of the take's amp)
#   push_out_m / push_back_m: push stroke towards the radar / start offset away from it
#   vdown_dz_m:    SwipeDown starts higher by this (people start the down swipe from a raised hand)
#   swipe_tilt:    left / right swipes tilted by this angle (rad) out of the horizontal (+ = towards the person's left goes up)
#   vswipe_lean:   up / down swipes leaned by this angle (rad) from the vertical, top away from the radar (up swipe recedes,
#                  down swipe approaches, as in the real recordings); 0 = straight up / down
TARGET_SHAPE = {"swipe_bulge_m": 0.03, "vswipe_amp": 1.0, "push_out_m": 0.28, "push_back_m": 0.10, "vdown_dz_m": 0.0, "swipe_tilt": 0.0, "vswipe_lean": 0.0}


def target_motion(name, s, T, P0, b, U=np.array([0, 0, 1.0]), rate=1.0, amp=1.0):
    """Target gesture at stroke time s (0 .. T): palm centre, finger direction, palm normal (out of the palm), hand shape.
    P0: the gesture's centre point, b: unit vector from the hand to the radar, amp: stroke length scale.
    Directions are the person's own: SwipeLeft = towards the person's left (their left = U x b, facing the radar)."""
    b = np.asarray(b, float); b = b - (b @ U) * U; b /= np.linalg.norm(b); L = np.cross(U, b)
    motion = STAND_GESTURES[name][3]; u = min_jerk(min(max(s / T, 0.0), 1.0)); P = np.asarray(P0, float).copy()
    f_up = U * math.cos(0.25) + b * math.sin(0.25)                         # fingers up, slightly towards the radar
    if motion == "push":                                                  # arm extends towards the radar and comes back
        return P + amp * (-TARGET_SHAPE["push_back_m"] + TARGET_SHAPE["push_out_m"] * math.sin(math.pi * u)) * b, f_up, b, HAND_SHAPES["open"]
    if motion in ("swipe_left", "swipe_right"):                           # 40 cm sideways at arm's length
        sg = 1.0 if motion == "swipe_left" else -1.0
        tl = TARGET_SHAPE.get("swipe_tilt", 0.0); d = L * math.cos(tl) + U * math.sin(tl)
        return P + amp * sg * (u - 0.5) * 0.40 * d + TARGET_SHAPE["swipe_bulge_m"] * math.sin(math.pi * u) * b, f_up, b, HAND_SHAPES["open"]
    if motion in ("swipe_up", "swipe_down"):                              # 40 cm vertical, palm to the radar
        sg = 1.0 if motion == "swipe_up" else -1.0
        f = U * math.cos(0.6) + b * math.sin(0.6)
        dz = TARGET_SHAPE["vdown_dz_m"] if sg < 0 else 0.0
        ln = TARGET_SHAPE.get("vswipe_lean", 0.0); V = U * math.cos(ln) - b * math.sin(ln)
        return (P + amp * TARGET_SHAPE["vswipe_amp"] * sg * (u - 0.5) * 0.40 * V + dz * U + TARGET_SHAPE["swipe_bulge_m"] * math.sin(math.pi * u) * b,
                f, b, HAND_SHAPES["open"])
    # "move": a slow aimless drift (background class)
    return P + 0.12 * math.sin(math.pi * u) * (0.6 * L - 0.5 * U + 0.3 * b), f_up, b, _mix_shape("open", "claw", 0.3)


def gesture_duration(name):
    return G_RAISE + STAND_GESTURES[name][4] + G_POST + G_LOWER


def stand_target(name, s, sh, F, L, U):
    """Palm centre, finger direction, palm normal (out of the palm) at stroke time s (0 .. stroke) for a standing body
    (shoulder sh, forward F, left L, up U)."""
    _, shape, orient, motion, T = STAND_GESTURES[name]; R = -L                      # body's right
    u = min(max(s / T, 0.0), 1.0)
    if orient == "wave":                                                          # hand beside the head, forearm ~vertical
        th = math.radians(22.0) * math.sin(2 * math.pi * 2.1 * s) * min(1.0, s / 0.25, max(0.0, (T - s) / 0.25))
        E = sh + 0.10 * F - 0.08 * U + 0.26 * R                                   # elbow-ish pivot of the swing
        P = E + 0.30 * (math.cos(th) * U + math.sin(th) * R) + 0.02 * F
        f = math.cos(th) * U + math.sin(th) * R; n = F
        return P, f, n / np.linalg.norm(n), shape
    if orient == "point":
        P = sh + 0.50 * F - 0.02 * U + 0.03 * R; f = F; n = -0.55 * U + 0.85 * L
    elif orient == "thumb":
        P = sh + 0.36 * F - 0.10 * U + 0.02 * R; f = F * math.cos(0.5) - U * math.sin(0.5); n = L
    else:
        P = sh + 0.33 * F + 0.0 * U + 0.15 * R; a = math.radians(22)                 # in front of the right shoulder
        f = U * math.cos(a) + F * math.sin(a); n = F * math.cos(a) - U * math.sin(a)   # fingers tilted forward: less wrist bend
    if motion == "push": P = P + 0.20 * math.sin(math.pi * u) * F
    elif motion == "pull": P = P + 0.20 * F - 0.20 * math.sin(math.pi * u) * F
    elif motion in ("swipe_left", "swipe_right"):
        sg = 1.0 if motion == "swipe_left" else -1.0; P = P + sg * (min_jerk(u) - 0.5) * 0.36 * L
    elif motion in ("circle_cw", "circle_ccw"):                                     # as the person sees it, from the top
        th = 2 * math.pi * min_jerk(u); sg = 1.0 if motion == "circle_cw" else -1.0
        P = P + 0.12 * (sg * math.sin(th) * R + (math.cos(th) - 1.0) * U) + 0.12 * U
    return P, f / np.linalg.norm(f), n / np.linalg.norm(n), shape


def _qslerp_mat(A, B, w):
    from discosim.avatar import motion as mo
    return mo.q_to_mat(mo.q_slerp(mo.q_from_mat(A), mo.q_from_mat(B), w))


def _apply_stand(self, rot, hips, R, p, g, curl):
    """Drive-mode gesture g = Teleop.gesture_spec(t): IK of the right arm to the gesture's palm target (stand_target),
    blended with the base pose by g["a"] (raise / lower), hand shape blended the same way."""
    av = self.av; iu, il, ih = self.idx; a = float(g["a"]); w = a * a * (3 - 2 * a)
    h = float(g["h"]); F = np.array([math.cos(h), math.sin(h), 0.0]); U = np.array([0, 0, 1.0]); L = np.cross(U, F)
    base = dict(rot)
    R1, p1 = av.joint_world(rot, hips); sh = p1[iu]
    if g.get("target") is not None:
        palm, f, n, shape = target_motion(g["name"], g["s"], STAND_GESTURES[g["name"]][4] * g.get("scale_t", 1.0), g["target"], g["toward"],
                                          rate=1.0 / g.get("scale_t", 1.0), amp=g.get("amp", 1.0))
    else:
        palm, f, n, shape = stand_target(g["name"], g["s"], sh, F, L, U)
    Rh = self.hand_rot(f, n); f = Rh @ self.R0.T @ self.B0[:, 0]
    wrist = palm - self.palm_len * f
    pref = (-0.45 * U - 0.9 * L - 0.1 * F) if STAND_GESTURES[g["name"]][2] == "wave" else (-0.8 * U - 0.5 * L - 0.2 * F)   # elbow down / out
    pole = self.elbow_pole(sh, wrist, pref, -1e9, out=-L)
    from discosim.avatar.ik import two_bone
    ru, rl, _ = two_bone(R1, p1, (iu, il, ih), wrist, pole=pole)
    rot["RightArm"], rot["RightForeArm"] = ru, rl
    R2, p2 = av.joint_world(rot, hips)
    e = p2[ih] - p2[il]; e /= np.linalg.norm(e)
    follow = R2[il] @ av.R_rest[il].T @ av.R_rest[ih]; Rrel = Rh @ follow.T
    qw = math.sqrt(max(0.0, 1 + np.trace(Rrel))) / 2
    v = np.array([Rrel[2, 1] - Rrel[1, 2], Rrel[0, 2] - Rrel[2, 0], Rrel[1, 0] - Rrel[0, 1]]) / (4 * max(qw, 1e-6))
    rot["RightForeArm"] = axis_angle(e, 0.5 * 2 * math.atan2(float(v @ e), qw)) @ rot["RightForeArm"]
    rot["RightHand"] = Rh
    if w < 1.0:                                                                       # raise / lower: slerp from the base pose
        for b in ("RightArm", "RightForeArm", "RightHand"):
            B0 = base.get(b, R1[av.index[b]]); rot[b] = _qslerp_mat(B0, rot[b], w)
    for k, v_ in (HAND_SHAPES[shape] if isinstance(shape, str) else shape).items():
        curl["Right" + k] = (w * v_) if k == "Thumb" else (1.0 + (v_ - 1.0) * w)
    return rot


HandIK.apply_stand = _apply_stand
