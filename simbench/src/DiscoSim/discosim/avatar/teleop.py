"""Keyboard-driven character (GUI drive mode): a live motion source with the same interface as motion.Scenario.

The trajectory is a list of commands [(t, x, y, heading, v, omega)]: from time t the body moves at v m/s along its
heading while turning at omega rad/s, until the next command. Position / heading follow in closed form (arcs), so any
process holding the same command list evaluates the same body at any time t (radar and camera processes get the
commands as they are added) and a drive can be recorded afterwards like any scenario.

Gait: the walk / jog mocap cycles advanced by distance travelled (no foot sliding at any speed), blended towards a
standing pose as the speed drops; walking backwards plays the cycle in reverse. No foot IK (live), no physics:
the GUI stops the body at walls / furniture before it gets there.
"""
from __future__ import annotations
import math
import numpy as np

from discosim.avatar import motion as mo

STAND = ("sit_stand_143_18", 1)                  # standing frame (first frame of the sit-down clip)
V_WALK, V_JOG = 1.25, 2.6                        # m/s for full walk / jog blend
BLEND = 0.35                                     # s, crossfade into / out of an action

# drive-mode actions: clip, start s, end s (None = clip end), hold the last frame (until the matching "up" action), label
ACTIONS = {
    "wave": ("wave_113_27", 0.0, None, False, "wave"),
    "drink": ("drink_13_09", 0.0, None, False, "drink"),
    "pick_up": ("pick_up_26_09", 0.0, None, False, "pick_up"),
    "point": ("wave_point_13_26", 0.0, 7.0, False, "wave_point"),
    "exercise": ("exercise_13_30", 0.0, 9.0, False, "exercise"),
    "fall": ("fall_90_16", 0.0, 4.2, True, "fall"),
    "sit_floor": ("sit_stretch_114_16", 0.0, 8.8, True, "sit_floor"),
    "sit": ("sit_stand_143_18", 0.0, 2.08, True, "sit"),
}
FLOOR_CLIPS = ("fall_90_16", "sit_stretch_114_16")
# hand gestures (procedural right-arm IK + hand shape on the standing body, avatar/gesture.py STAND_GESTURES):
# "hand:<name>", e.g. hand:fist, hand:push, hand:swipe_left
UP = {"sit": ("sit_stand_143_18", 2.08, None, 1.0, "stand_up"),      # get up: the rest of the sit clip
      "fall": ("fall_90_16", 4.2, 0.0, -0.7, "get_up"),               # no get-up clip from the floor: the fall backwards
      "sit_floor": ("sit_stretch_114_16", 8.8, 0.0, -1.0, "get_up")}


class Teleop:
    live = True
    duration = 3600.0

    def __init__(self, target_hip_h, pos=(0.0, 0.0), heading=0.0, t0=0.0, commands=None):
        self.th = float(target_hip_h)
        self.cmds = [tuple(map(float, c)) for c in commands] if commands else [(float(t0), float(pos[0]), float(pos[1]), float(heading), 0.0, 0.0)]
        self.segs = []; self.ground = {}; self.spec = None; self.acts = []; self.ground_curve = {}
        self.walk = mo.MocapClip.get(mo.LOCO["walk"][0]); self.jog = mo.MocapClip.get(mo.LOCO["jog"][0])
        self.stand = mo.MocapClip.get(STAND[0])
        self._cyc = {}
        for c in (self.walk, self.jog):
            f0, L = getattr(c, "_cyc", None) or c.find_cycle(); c._cyc = (f0, L)
            disp = c.hips_c[f0 + L] - c.hips_c[f0]; sc = self.th / c.hip_h0
            self._cyc[c.name] = (f0, L, float(np.linalg.norm(disp[:2]) * sc), mo.yaw_of(disp), sc)
        self._dist = [0.0]                              # distance travelled at each command start (gait phase)
        for i in range(1, len(self.cmds)):
            a, b = self.cmds[i - 1], self.cmds[i]; self._dist.append(self._dist[-1] + a[4] * max(0.0, b[0] - a[0]))

    # ---------------------------------------------------------------- commands
    def state(self, t):
        """-> x, y, heading, v, omega, distance travelled (signed, for the gait phase) at time t."""
        import bisect
        if getattr(self, "_tk", None) is None or len(self._tk) != len(self.cmds) or (self.cmds and self._tk[-1] != self.cmds[-1][0]):
            self._tk = [c[0] for c in self.cmds]                           # command start times (rebuilt only when the list changed)
        i = max(0, bisect.bisect_right(self._tk, t) - 1)
        t0, x, y, h, v, w = self.cmds[i]; d0 = self._dist[i]; dt = max(0.0, t - t0)
        if abs(w) < 1e-6:
            x += v * dt * math.cos(h); y += v * dt * math.sin(h)
        else:
            x += v / w * (math.sin(h + w * dt) - math.sin(h)); y -= v / w * (math.cos(h + w * dt) - math.cos(h))
        return x, y, h + w * dt, v, w, d0 + v * dt

    def command(self, t, v, omega):
        """New command from time t (keeps the position / heading reached). Commands must come in time order."""
        t = max(float(t), self.cmds[-1][0])
        x, y, h, _, _, d = self.state(t)
        if self.cmds[-1][0] == t: self.cmds.pop(); self._dist.pop()
        self.cmds.append((t, x, y, h, float(v), float(omega))); self._dist.append(d)
        return self.cmds[-1]

    def steer(self, t, v_target, omega_target, accel=2.5, turn_accel=6.0, dt=0.1):
        """Rate-limited command towards (v_target, omega_target), called every dt by the GUI. -> new command or None."""
        v, w = self.cmds[-1][4], self.cmds[-1][5]
        v1 = v + float(np.clip(v_target - v, -accel * dt, accel * dt)); w1 = w + float(np.clip(omega_target - w, -turn_accel * dt, turn_accel * dt))
        if abs(v1) < 0.02 and v_target == 0: v1 = 0.0
        if abs(w1) < 0.02 and omega_target == 0: w1 = 0.0
        if abs(v1 - v) < 0.02 and abs(w1 - w) < 0.04 and not (v1 == 0.0 and v != 0.0) and not (w1 == 0.0 and w != 0.0):
            return None                                                    # dead-band: no command flood at 30 Hz
        return self.command(t, v1, w1)

    def add(self, cmd):
        """A command made elsewhere (sensor processes follow the GUI's list)."""
        cmd = tuple(map(float, cmd))
        if self.cmds and cmd[0] <= self.cmds[-1][0]:
            while self.cmds and self.cmds[-1][0] >= cmd[0]: self.cmds.pop(); self._dist.pop()
        d = self.state(cmd[0])[5] if self.cmds else 0.0
        self.cmds.append(cmd); self._dist.append(d)

    # ---------------------------------------------------------------- actions (mocap clips played where the body stands)
    def action(self, t, name, pos=None, heading=None, blend_in=BLEND):
        """Play ACTIONS[name] from time t (or 'up' = get up from the held sit / fall / floor pose). pos / heading: where the
        clip starts (e.g. in front of a chair, facing away from it); default = where the body is. Returns the action dict
        (send it to the sensor processes with add_action). The body stands still meanwhile; afterwards it continues from
        the clip's end pose (a command is added at the end)."""
        t = max(float(t), self.cmds[-1][0], self.acts[-1]["t0"] if self.acts else 0.0)
        held = self.held(t)
        if name == "wave": name = "hand:wave"                            # procedural wave (open hand, side to side), label "wave"
        if name.startswith("hand:"): return None if held is not None else self._hand_action(t, name[5:], heading)
        if name == "up":
            if held is None: return None
            clip, s0, s1, speed, label = UP[held["name"]]; hold = False
            x, y, h = held["end"]; base = held
        else:
            if held is not None: return None                             # get up first
            clip, s0, s1, hold, label = ACTIONS[name]; speed = 1.0
            x, y, h, *_ = self.state(t)
            if pos is not None: x, y = float(pos[0]), float(pos[1])
            if heading is not None: h = float(heading)
            base = None
        c = mo.MocapClip.get(clip); fps = mo.SRC_FPS
        f0 = int(np.clip(round(s0 * fps) + 1, 1, c.n - 1)); f1 = c.n - 1 if s1 is None else int(np.clip(round(s1 * fps) + 1, 1, c.n - 1))
        if base is not None:                                              # continue from the held clip's frame / placement
            Y = base["Y"]; x0, y0 = base["x0"], base["y0"]; fref = base["fref"]
        else:
            Y = mo.yaw_mat(h - c.yaw[f0]).tolist(); x0, y0 = x, y; fref = f0
        dur = abs(f1 - f0) / fps / abs(speed)
        a = {"t0": t, "t1": t + dur, "name": name if name != "up" else "up_" + held["name"], "clip": c.name, "f0": f0, "f1": f1,
             "fref": fref, "Y": np.asarray(Y).tolist(), "x0": x0, "y0": y0, "hold": hold, "label": label, "blend_in": float(blend_in),
             "from_hold": base is not None, "h": float(h)}
        a["end"] = self._clip_root(a, a["t1"]) + (float(h + c.yaw[f1] - c.yaw[fref]),)
        self.add_action(a)
        return a

    def _hand_action(self, t, g, heading=None):
        from discosim.avatar.gesture import STAND_GESTURES, gesture_duration
        if g not in STAND_GESTURES: return None
        x, y, h, *_ = self.state(t)
        if heading is not None: h = float(heading)
        d = self.state(t)[5]                                                                         # stop where it is
        self.cmds = [c for c in self.cmds if c[0] < t]; self._dist = self._dist[:len(self.cmds)]
        self.cmds.append((t, x, y, h, 0.0, 0.0)); self._dist.append(d)
        a = {"t0": t, "t1": t + gesture_duration(g), "name": "hand:" + g, "gesture": g, "hand": True, "clip": "hand_gesture",
             "label": STAND_GESTURES[g][0], "hold": False, "from_hold": False, "x0": x, "y0": y, "h": h, "end": (x, y, h),
             "blend_in": 0.3}
        self.add_action(a)
        return a

    def target_action(self, t, name, target, toward, scale_t=1.0, post=None, pre=0.0, raise_s=None, lower_s=None, amp=1.0):
        """Target gesture (avatar/gesture.py target_motion, e.g. ifx_push): the hand moves around an absolute point in front
        of a radar. scale_t stretches the stroke (tempo), amp scales its length."""
        a = self._hand_action(t, name)
        if a is None: return None
        from discosim.avatar.gesture import STAND_GESTURES, G_RAISE, G_POST, G_LOWER
        a["target"] = [float(v) for v in target]; a["toward"] = [float(v) for v in toward]; a["scale_t"] = float(scale_t); a["amp"] = float(amp)
        a["post"] = float(G_POST if post is None else post)                      # hold after the stroke before lowering
        a["pre"] = float(pre)                                                    # hand held in place before the stroke
        a["raise"] = float(raise_s or G_RAISE); a["lower"] = float(lower_s or G_LOWER)
        a["t1"] = a["t0"] + a["raise"] + a["pre"] + STAND_GESTURES[name][4] * scale_t + a["post"] + a["lower"]
        self.acts[-1] = a
        return a

    def gesture_spec(self, t):
        """the hand gesture playing at t -> {name, a (0 arm down .. 1 raised), s (stroke time), h (body heading)} or None"""
        from discosim.avatar.gesture import STAND_GESTURES, G_RAISE, G_POST, G_LOWER, min_jerk
        for a in reversed(self.acts):
            if a["t0"] <= t:
                if not a.get("hand") or t >= a["t1"]: return None
                T = STAND_GESTURES[a["gesture"]][4] * a.get("scale_t", 1.0); s = t - a["t0"]; pre = a.get("pre", 0.0)
                gr, gl = a.get("raise", G_RAISE), a.get("lower", G_LOWER)
                up = min_jerk(s / gr); down = 1.0 - min_jerk((s - gr - pre - T - a.get("post", G_POST)) / gl)
                g = {"name": a["gesture"], "a": min(up, down), "s": min(max(s - gr - pre, 0.0), T), "h": a["h"]}
                if a.get("target") is not None: g.update(target=a["target"], toward=a["toward"], scale_t=a.get("scale_t", 1.0), amp=a.get("amp", 1.0))
                return g
        return None

    def idle_mode(self, t):
        """-> (mode, weight) for the idle micro-motion (avatar/idle.py): stand / sit / floor ramp up ~1 s after the body
        came to rest; walking, turning or an action playing -> ("move", 0): breathing only."""
        last = None
        for a in reversed(self.acts):
            if a["t0"] <= t: last = a; break
        if last is not None:
            if last.get("hand") and t < last["t1"]: return "move", 0.0
            if last["hold"] and t < last.get("until", float("inf")):
                if t < last["t1"]: return "move", 0.0
                return ("sit" if last["name"] == "sit" else "floor"), _ramp(t - last["t1"])
            if not last["hold"] and t < last["t1"] + BLEND: return "move", 0.0
        i = max(0, int(np.searchsorted([c[0] for c in self.cmds], t, side="right")) - 1)
        if abs(self.cmds[i][4]) > 1e-3 or abs(self.cmds[i][5]) > 1e-3: return "move", 0.0
        j = i                                                                 # since when at rest
        while j > 0 and abs(self.cmds[j - 1][4]) <= 1e-3 and abs(self.cmds[j - 1][5]) <= 1e-3: j -= 1
        rest0 = self.cmds[j][0] if j > 0 else -1e9
        if last is not None: rest0 = max(rest0, last.get("until", last["t1"]) if last["hold"] else last["t1"] + BLEND)
        return "stand", _ramp(t - rest0)

    def add_action(self, a):
        a = dict(a)
        self.acts = [x for x in self.acts if x["t0"] < a["t0"]]
        if self.acts and self.acts[-1].get("hold") and a.get("from_hold"): self.acts[-1]["until"] = a["t0"]
        self.acts.append(a)
        if not a["hold"]:                                                 # walking resumes from the clip's end pose
            x, y, h = a["end"]
            self.cmds = [c for c in self.cmds if c[0] < a["t1"]]; self._dist = self._dist[:len(self.cmds)]
            d = self.state(a["t1"])[5]; self.cmds.append((a["t1"], x, y, h, 0.0, 0.0)); self._dist.append(d)
        else:
            x, y, h = a["end"]
            self.cmds = [c for c in self.cmds if c[0] < a["t0"]]; self._dist = self._dist[:len(self.cmds)]
            d = self.state(a["t0"])[5]; self.cmds.append((a["t0"], x, y, h, 0.0, 0.0)); self._dist.append(d)

    def held(self, t):
        """The held action (sitting, fallen, on the floor) at t, else None."""
        for a in reversed(self.acts):
            if a["t0"] <= t:
                return a if a["hold"] and t >= a["t0"] and t < a.get("until", float("inf")) else None
        return None

    def busy(self, t):
        """an action is playing or held at t (steering is ignored then, except 'up')"""
        return any(a["t0"] <= t < (a.get("until", float("inf")) if a["hold"] else a["t1"]) for a in self.acts)

    def _clip_root(self, a, t):
        c = mo.MocapClip.get(a["clip"]); fr = self._frame(a, t); sc = self.th / c.hip_h0
        Ms, hz = c.frame(fr); d = (c.hips_c[int(round(fr))] - c.hips_c[a["fref"]]) * sc
        r = np.asarray(a["Y"]) @ d
        return (float(a["x0"] + r[0]), float(a["y0"] + r[1]))

    def _frame(self, a, t):
        u = 0.0 if a["t1"] <= a["t0"] else min(1.0, max(0.0, (t - a["t0"]) / (a["t1"] - a["t0"])))
        return a["f0"] + u * (a["f1"] - a["f0"])

    def _act_pose(self, a, t):
        c = mo.MocapClip.get(a["clip"]); fr = self._frame(a, t); sc = self.th / c.hip_h0
        Ms, hz = c.frame(fr); Y = np.asarray(a["Y"])
        M = np.einsum("ij,bjk->bik", Y, Ms)
        r = Y @ ((hz - c.hips_c[a["fref"]]) * sc)
        g = self.ground.get(c.name, 0.0)
        if c.name in self.ground_curve:                                   # lying / floor clips: the lowest point stays on the floor
            fr_, off = self.ground_curve[c.name]; g = float(np.interp(fr, fr_, off))
        return M, np.array([a["x0"] + r[0], a["y0"] + r[1]]), hz[2] * sc + g, c.bones

    def where(self, t, dt=0.0):
        """(x, y) at t + dt if the current command were kept (GUI collision look-ahead)."""
        x, y, *_ = self.state(t + dt); return np.array([x, y])

    # ---------------------------------------------------------------- pose (motion.Scenario interface)
    def _cycle(self, clip, dist):
        f0, L, dc, myaw, sc = self._cyc[clip.name]
        u = (dist / dc) % 1.0
        Ms, hz = clip.frame(f0 + u * L)
        return Ms, hz[2] * sc + self.ground.get(clip.name, 0.0), myaw

    def pose(self, t):
        act = None
        for a in reversed(self.acts):
            if a["t0"] <= t:
                end = a.get("until", float("inf")) if a["hold"] else a["t1"] + BLEND
                if t < end: act = a
                break
        if act is not None and act.get("hand"):                           # hand gesture: standing body (the arm is IK, avatar side)
            st = self._loco_pose(t); u = min(1.0, (t - act["t0"]) / 0.3)
            return st if u >= 1.0 else self._mix(self._loco_pose(act["t0"] - 1e-6), st, u * u * (3 - 2 * u))
        base = self._loco_pose(t if act is None else min(t, act["t0"] - 1e-6))      # the pose before the action's command
        if act is None: return base
        M, xy, dz, bones = self._act_pose(act, t)
        Md = {b: M[i] for i, b in enumerate(bones)}
        if act.get("from_hold"): u = 1.0                                   # continues the held pose: no blend in
        else: u = min(1.0, (t - act["t0"]) / max(act["blend_in"], 1e-3))
        if not act["hold"] and t > act["t1"]:                              # blend out to standing at the end pose
            b2 = self._loco_pose(t); w2 = min(1.0, (t - act["t1"]) / BLEND)
            return self._mix((Md, xy, dz), b2, w2)
        if u >= 1.0: return Md, xy, dz
        u = u * u * (3 - 2 * u)
        hb = self.state(act["t0"] - 1e-6)[2]                              # turn the whole standing body towards the clip's heading
        dpsi = (act.get("h", hb) - hb + math.pi) % (2 * math.pi) - math.pi  # first, so per-bone slerps stay small (no limb whip)
        if abs(dpsi) > 1e-3:
            Rz = mo.yaw_mat(u * dpsi); bM, bxy, bz = base
            base = ({k: Rz @ v for k, v in bM.items()}, bxy, bz)
        return self._mix(base, (Md, xy, dz), u)

    @staticmethod
    def _mix(A, B, u):
        Ma, xa, za = A; Mb, xb, zb = B
        keys = [k for k in Mb if k in Ma]
        M = {k: mo.q_to_mat(mo.q_slerp(mo.q_from_mat(Ma[k]), mo.q_from_mat(Mb[k]), u)) for k in keys}
        return M, (1 - u) * np.asarray(xa) + u * np.asarray(xb), (1 - u) * za + u * zb

    def _loco_pose(self, t):
        x, y, h, v, w, dist = self.state(t)
        sp = abs(v); back = v < 0
        Ss, hs = self.stand.frame(STAND[1]); Ys = mo.yaw_mat(h - self.stand.yaw[STAND[1]])
        Ms = np.einsum("ij,bjk->bik", Ys, Ss); dz = hs[2] * (self.th / self.stand.hip_h0) + self.ground.get(self.stand.name, 0.0)
        bones = self.stand.bones
        if sp > 1e-3:
            a = min(1.0, sp / V_WALK)                                   # stand -> walk
            Mw, dzw, myaw = self._cycle(self.walk, -dist if back else dist)
            Mw = np.einsum("ij,bjk->bik", mo.yaw_mat(h - myaw), Mw)
            if sp > V_WALK and not back:                                 # walk -> jog
                b = min(1.0, (sp - V_WALK) / (V_JOG - V_WALK))
                Mj, dzj, myj = self._cycle(self.jog, dist)
                Mj = np.einsum("ij,bjk->bik", mo.yaw_mat(h - myj), Mj)
                Mw = _blend(Mw, Mj, b); dzw = (1 - b) * dzw + b * dzj
            Ms = _blend(Ms, Mw, a); dz = (1 - a) * dz + a * dzw
        return {b: Ms[i] for i, b in enumerate(bones)}, np.array([x, y]), dz

    def hand(self, t): return None
    def props(self): return []

    def labels(self):
        """idle / walk / walk_back / jog / turn segments from the commands, actions (wave, sit, fall, ...) on top."""
        out = []
        for i, (t0, x, y, h, v, w) in enumerate(self.cmds):
            lab = "jog" if v > 1.6 else "walk" if v > 0.05 else "walk_back" if v < -0.05 else "turn" if abs(w) > 0.05 else "idle"
            t1 = self.cmds[i + 1][0] if i + 1 < len(self.cmds) else self.duration
            out.append({"t0": round(t0, 3), "t1": round(t1, 3), "label": lab, "clip": "teleop"})
        for a in self.acts:
            a0, a1 = a["t0"], (a.get("until", self.duration) if a["hold"] else a["t1"])
            cut = []
            for l in out:
                if l["t1"] <= a0 or l["t0"] >= a1: cut.append(l); continue
                if l["t0"] < a0: cut.append({**l, "t1": round(a0, 3)})
                if l["t1"] > a1: cut.append({**l, "t0": round(a1, 3)})
            cut.append({"t0": round(a0, 3), "t1": round(a1, 3), "label": a["label"], "clip": a["clip"]})
            out = sorted(cut, key=lambda l: l["t0"])
        merged = []
        for l in out:
            if l["t1"] <= l["t0"]: continue
            if merged and merged[-1]["label"] == l["label"] and abs(merged[-1]["t1"] - l["t0"]) < 1e-6: merged[-1]["t1"] = l["t1"]; continue
            merged.append(dict(l))
        return merged

    def frame_labels(self, n, rate=3.0):
        labs = self.labels()
        return [next((l["label"] for l in reversed(labs) if f / rate >= l["t0"]), labs[0]["label"]) for f in range(n)]

    def path_points(self, dt=0.1):
        t1 = self.cmds[-1][0] + 1.0
        return np.array([self.state(t)[:2] for t in np.arange(self.cmds[0][0], t1, dt)])

    def freeze(self, t_end=None):
        """End of the drive at t_end: the body stops there, duration = the drive (Record / timeline then use it like a scenario)."""
        t = max(self.cmds[-1][0], float(t_end if t_end is not None else self.cmds[-1][0]))
        if self.cmds[-1][4] or self.cmds[-1][5] or t > self.cmds[-1][0]: self.command(t, 0.0, 0.0)
        self.live = False; self.duration = t + 1.0
        return self

    def to_dict(self):
        return {"kind": "teleop", "hip_h": self.th, "commands": [list(c) for c in self.cmds], "ground": dict(self.ground),
                "live": self.live, "duration": self.duration, "actions": [dict(a) for a in self.acts],
                "ground_curve": {k: [list(v[0]), list(v[1])] for k, v in self.ground_curve.items()}}

    @staticmethod
    def from_dict(d):
        s = Teleop(d["hip_h"], commands=d["commands"]); s.ground = dict(d.get("ground") or {}); s.acts = [dict(a) for a in d.get("actions") or []]
        s.live = bool(d.get("live", True)); s.duration = float(d.get("duration", Teleop.duration))
        s.ground_curve = {k: (list(v[0]), list(v[1])) for k, v in (d.get("ground_curve") or {}).items()}; return s

    def ground_on(self, avatar):
        """Per-clip floor correction on this body (same rule as Avatar.ground_scenario)."""
        extra = [(mo.MocapClip.get(n), list(np.linspace(1, mo.MocapClip.get(n).n - 1, 24))) for n in sorted({v[0] for v in ACTIONS.values()})]
        for c, frs in [(self.walk, None), (self.jog, None), (self.stand, [STAND[1]])] + extra:
            if frs is None:
                f0, L = c._cyc; frs = np.linspace(f0, f0 + L, 16)
            zmin = 1e9
            for f in frs:
                Ms, h = c.frame(f)
                rot = {b: Ms[i] @ avatar.Tc[b] for i, b in enumerate(c.bones) if b in avatar.Tc}
                s = avatar.hips_h / c.hip_h0
                zmin = min(zmin, avatar.skin(*avatar.joint_world(rot, np.array([0, 0, avatar.hips_h + h[2] * s])))[:, 2].min())
            self.ground[c.name] = -zmin + 0.005
        for n in FLOOR_CLIPS:                                             # per-frame floor contact (lying / sitting on the floor)
            c = mo.MocapClip.get(n); frs = np.linspace(1, c.n - 1, 120); off = []
            for f in frs:
                Ms, h = c.frame(f); s = avatar.hips_h / c.hip_h0
                rot = {b: Ms[i] @ avatar.Tc[b] for i, b in enumerate(c.bones) if b in avatar.Tc}
                off.append(-avatar.skin(*avatar.joint_world(rot, np.array([0, 0, avatar.hips_h + h[2] * s])))[:, 2].min() + 0.005)
            self.ground_curve[c.name] = (frs.tolist(), off)
        return self


def _ramp(dt, delay=0.3, dur=1.0):
    u = min(max((dt - delay) / dur, 0.0), 1.0); return u * u * (3 - 2 * u)


def _blend(A, B, u):
    if u <= 0: return A
    if u >= 1: return B
    return np.stack([mo.q_to_mat(mo.q_slerp(mo.q_from_mat(a), mo.q_from_mat(b), u)) for a, b in zip(A, B)])


# ---------------------------------------------------------------- seats in the environment (drive mode: E = sit here)
SEAT_WORDS = ("chair", "couch", "sofa", "bench", "stool", "armchair")


def seats(env):
    """Sittable objects: name / asset with chair, couch, sofa, bench, stool. -> [{name, center, facing, perp, half_width,
    couch}]; facing (unit xy) = away from the backrest (the object's tall part)."""
    out = []
    for o in env.objects:
        sp = getattr(o, "spec", {}) or {}
        tag = f"{o.name} {sp.get('asset', '')} {sp.get('file', '')}".lower()
        if not any(w in tag for w in SEAT_WORDS) or o.radio_V is None or not len(o.radio_V): continue
        V = np.asarray(o.radio_V, float); lo, hi = V.min(0), V.max(0); c = 0.5 * (lo + hi)
        top = V[V[:, 2] > lo[2] + 0.75 * (hi[2] - lo[2])]; b = (top.mean(0) - c)[:2] if len(top) else np.zeros(2)
        if np.linalg.norm(b) < 0.02: f = None                             # no backrest (stool / bench): face the person
        else: f = -b / np.linalg.norm(b)
        if f is not None:
            perp = np.array([-f[1], f[0]]); half = float(np.abs((V[:, :2] - c[:2]) @ perp).max())
        else: perp, half = np.array([0.0, 1.0]), 0.0
        out.append({"name": o.name, "center": c[:2], "facing": f, "perp": perp, "half_width": half,
                    "couch": any(w in tag for w in ("couch", "sofa", "bench"))})
    return out


def seat_spot(seat, actor_xy):
    """-> (hips point xy, facing heading rad, distance from the actor) for sitting on this seat."""
    a = np.asarray(actor_xy, float); c = np.asarray(seat["center"], float); f = seat["facing"]
    if f is None:
        d = a - c; f = d / max(np.linalg.norm(d), 1e-6)
    perp = np.array([-f[1], f[0]])
    off = 0.0
    if seat["couch"] and seat["half_width"] > 0.6:                       # nearest cushion along the couch
        span = seat["half_width"] - 0.4; off = float(np.clip((a - c) @ perp, -span, span))
    pt = c + 0.05 * f + off * perp
    dist = float(np.linalg.norm(a - pt))
    if seat["facing"] is not None and (a - pt) @ f < -0.3: dist = float("inf")      # behind the backrest: walk round first
    return pt, float(math.atan2(f[1], f[0])), dist


def sit_start(th, seat_pt, heading):
    """Where the sit clip must start (standing, facing `heading`) so that the hips end over seat_pt."""
    clip, s0, s1, hold, _ = ACTIONS["sit"]; c = mo.MocapClip.get(clip); fps = mo.SRC_FPS
    f0 = int(round(s0 * fps)) + 1; f1 = int(round(s1 * fps)) + 1; sc = th / c.hip_h0
    Y = mo.yaw_mat(heading - c.yaw[f0]); d = Y @ ((c.hips_c[f1] - c.hips_c[f0]) * sc)
    return np.asarray(seat_pt, float) - d[:2]
