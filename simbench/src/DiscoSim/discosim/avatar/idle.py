"""Idle micro-motion ("alive body"): breathing, heartbeat, postural sway, weight shifts, looking around, arm drift.

Why: a mocap or held pose is perfectly still, so after the radar's static-clutter removal (MTI) a standing or seated
person disappears, and the 3D view looks frozen. Real people are never still. This model adds the small, physiologically
plausible motions on top of any pose. It is deterministic (seeded, a pure function of time), so every sensor process
evaluates the same body, and it is fully parameterised and logged (per-frame state in the ground truth) so it can be
modelled, randomised or regressed out later.

Components (all angles are rotations of skeleton sub-trees, positions follow by forward kinematics):
  breath    chest rise: Spine2 sub-tree extends by spine_deg * b(t) about the body's left axis, shoulders lift by
            shoulder_deg * b(t); b(t) in [0, 1] (0 = exhaled) with rate rate_bpm (per-person, sampled from the range),
            slow rate variability `irregularity` (relative, band 0.01-0.05 Hz) and an inhale / exhale asymmetry.
            Chest-wall displacement ~ spine_deg [rad] x 0.35 m (0.7 deg -> ~4 mm peak to peak), the radar's breathing line.
  heart     same axis, heart_deg at rate heart_bpm (~0.2 mm): the cardiac micro-Doppler line, very small.
  sway      standing: whole body tilts about the ankle midpoint (ankle strategy), pitch / roll each a band-limited
            sum of `n` sines in band_hz with RMS amp_deg (0.35 deg -> ~6 mm RMS at the hips); seated: upper body about the
            hips with seated_scale x amp.
  shift     standing weight shifts: Poisson-like events every interval_s, the body rolls by +-amp_deg about the ankles
            (pelvis moves 1.5-3 cm sideways) over dur_s and stays there until the next shift; the trunk counter-rolls 60 %.
  look      gaze shifts: events every interval_s to a new head yaw / pitch (normal, sd yaw_deg / 2 and pitch_deg / 2,
            clipped; with probability return_p back to straight ahead), min-jerk over dur_s; neck takes 35 %, head 65 %.
  arms      slow arm drift (standing): each upper arm swings / abducts by a band-limited signal with RMS amp_deg.
Weights: breath and heart always run (also while walking); sway, shift, look and arms are scaled by the idle weight
w in [0, 1] from the motion source (`idle_mode(t)` -> (mode, w); mode stand | sit | floor | move | None), which ramps up
~1 s after the body stops and drops while it walks or plays an action. `floor`: breath, heart and look only.

Per-person variation: the rates and amplitudes are drawn once per (seed, character) from the ranges below.
Config: SimConfig.idle_motion = {"enabled": true, "seed": 0, "scale": 1.0, <component>: {<param>: value}} (empty = defaults).
"""
from __future__ import annotations
import math
import zlib
import numpy as np

DEFAULT = {
    "enabled": True, "seed": 0, "scale": 1.0,
    "breath": {"rate_bpm": [12.0, 18.0], "spine_deg": [0.55, 0.9], "shoulder_deg": [0.5, 1.0], "irregularity": 0.08, "inhale_frac": 0.42},
    "heart": {"rate_bpm": [60.0, 80.0], "heart_deg": 0.035},
    "sway": {"amp_deg": [0.25, 0.45], "band_hz": [0.05, 0.45], "n": 5, "seated_scale": 0.5},
    "shift": {"interval_s": [5.0, 14.0], "amp_deg": [0.8, 1.6], "dur_s": [0.8, 1.6]},
    "look": {"interval_s": [1.5, 5.0], "yaw_deg": 35.0, "pitch_deg": 10.0, "dur_s": [0.25, 0.5], "return_p": 0.35},
    "arms": {"amp_deg": [1.0, 2.0], "band_hz": [0.03, 0.25], "n": 3},
}
BLOCK = 30.0                       # s: event schedules are generated per block (random access in time, deterministic)
TRUNK = ("Spine", "Spine1", "Spine2")


def merge(cfg):
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULT.items()}
    for k, v in (cfg or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict): out[k].update(v)
        else: out[k] = v
    return out


def _rot(k, a):
    k = np.asarray(k, float); n = np.linalg.norm(k)
    if n < 1e-12 or abs(a) < 1e-12: return np.eye(3)
    k = k / n; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def _mj(u):
    u = min(max(u, 0.0), 1.0); return u * u * u * (10 - 15 * u + 6 * u * u)


class _Noise:
    """band-limited sum of sines with unit RMS"""
    def __init__(self, rng, band, n):
        self.f = rng.uniform(band[0], band[1], int(n)); self.ph = rng.uniform(0, 2 * math.pi, int(n))
        a = rng.uniform(0.5, 1.0, int(n)); self.a = a / math.sqrt(float((a ** 2).sum()) / 2.0)

    def __call__(self, t):
        return float((self.a * np.sin(2 * math.pi * self.f * t + self.ph)).sum())

    def integral(self, t):                                            # for frequency modulation (breath rate variability)
        return float((-self.a * np.cos(2 * math.pi * self.f * t + self.ph) / (2 * math.pi * self.f)).sum())


class IdleMotion:
    def __init__(self, cfg=None, character=""):
        self.cfg = merge(cfg); c = self.cfg; self.character = str(character)
        self.seed = int(c.get("seed", 0)); self.enabled = bool(c.get("enabled", True)); self.scale = float(c.get("scale", 1.0))
        rng = np.random.default_rng([self.seed, zlib.crc32(self.character.encode()) & 0xFFFFFFFF])
        U = lambda r: float(rng.uniform(*r)) if isinstance(r, (list, tuple)) else float(r)
        b, h, s, sh, lk, ar = (c[k] for k in ("breath", "heart", "sway", "shift", "look", "arms"))
        self.p = {"breath_hz": U(b["rate_bpm"]) / 60.0, "spine_rad": math.radians(U(b["spine_deg"])),
                  "shoulder_rad": math.radians(U(b["shoulder_deg"])), "irregularity": float(b["irregularity"]),
                  "inhale_frac": float(b.get("inhale_frac", 0.42)),
                  "heart_hz": U(h["rate_bpm"]) / 60.0, "heart_rad": math.radians(float(h["heart_deg"])),
                  "sway_rad": math.radians(U(s["amp_deg"])), "seated_scale": float(s["seated_scale"]),
                  "shift_rad": math.radians(U(sh["amp_deg"])), "arms_rad": math.radians(U(ar["amp_deg"]))}
        self.breath_var = _Noise(rng, (0.01, 0.05), 3)
        self.sway_pitch = _Noise(rng, s["band_hz"], s["n"]); self.sway_roll = _Noise(rng, s["band_hz"], s["n"])
        self.arm_n = [_Noise(rng, ar["band_hz"], ar["n"]) for _ in range(4)]
        self._ev = {}
        self._sub = None

    # ---------------------------------------------------------------- deterministic event schedules
    def _events(self, kind, blk):
        key = (kind, blk)
        if key not in self._ev:
            c = self.cfg[kind]; rng = np.random.default_rng([self.seed, zlib.crc32(self.character.encode()) & 0xFFFFFFFF, 11 if kind == "look" else 13, blk + 10_000])
            t = blk * BLOCK + float(rng.uniform(0, c["interval_s"][1])); out = []
            while t < (blk + 1) * BLOCK:
                d = float(rng.uniform(*c["dur_s"]))
                if kind == "look":
                    if rng.random() < c["return_p"]: v = (0.0, 0.0)
                    else: v = (float(np.clip(rng.normal(0, c["yaw_deg"] / 2), -c["yaw_deg"], c["yaw_deg"])),
                               float(np.clip(rng.normal(0, c["pitch_deg"] / 2), -c["pitch_deg"], c["pitch_deg"])))
                else: v = (float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.0)),)
                out.append((t, d, v)); t += float(rng.uniform(*c["interval_s"]))
            if len(self._ev) > 64: self._ev.clear()
            self._ev[key] = out
        return self._ev[key]

    def _track(self, kind, t, n):
        """value of the event process at t: previous target -> current target, min-jerk over the event duration"""
        blk = int(math.floor(t / BLOCK)); evs = [e for b in range(blk - 2, blk + 1) for e in self._events(kind, b)]
        prev, cur = (0.0,) * n, None
        for e in evs:
            if e[0] <= t: prev, cur = (cur[2] if cur else prev), e
        if cur is None: return np.zeros(n)
        u = _mj((t - cur[0]) / cur[1]); return (1 - u) * np.asarray(prev) + u * np.asarray(cur[2])

    # ---------------------------------------------------------------- signals
    def breath(self, t):
        """-> (b in [0, 1], phase in [0, 1))"""
        p = self.p; ph = p["breath_hz"] * (t + p["irregularity"] * self.breath_var.integral(t)); x = ph % 1.0
        fi = p["inhale_frac"]
        b = 0.5 - 0.5 * math.cos(math.pi * x / fi) if x < fi else 0.5 + 0.5 * math.cos(math.pi * (x - fi) / (1 - fi))
        return b, x

    def state(self, t, mode, w):
        """all component values at t (radians); also logged per frame (describe)"""
        if not self.enabled or mode is None: return None
        p = self.p; k = self.scale; b, ph = self.breath(t); w = float(min(max(w, 0.0), 1.0))
        st = {"mode": mode, "w": w, "breath": b, "breath_phase": ph,
              "spine": k * (p["spine_rad"] * b + p["heart_rad"] * math.sin(2 * math.pi * p["heart_hz"] * t)),
              "shoulder": k * p["shoulder_rad"] * b, "sway": (0.0, 0.0), "shift": 0.0, "look": (0.0, 0.0), "arms": (0.0,) * 4}
        if mode == "move" or w <= 0: return st
        if mode in ("stand", "sit"):
            sc = 1.0 if mode == "stand" else p["seated_scale"]
            st["sway"] = (k * w * sc * p["sway_rad"] * self.sway_pitch(t), k * w * sc * p["sway_rad"] * self.sway_roll(t))
        if mode == "stand":
            st["shift"] = k * w * p["shift_rad"] * float(self._track("shift", t, 1)[0])
            st["arms"] = tuple(k * w * p["arms_rad"] * n(t) for n in self.arm_n)
        y, pt = self._track("look", t, 2); st["look"] = (k * w * math.radians(y), k * w * math.radians(pt))
        return st

    def describe(self, t, mode, w):
        """JSON-able per-frame state (ground truth 'idle')"""
        st = self.state(t, mode, w)
        if st is None: return None
        p = self.p
        return {"mode": st["mode"], "weight": round(st["w"], 3), "breath": round(st["breath"], 4), "breath_phase": round(float(st["breath_phase"]), 4),
                "breath_rate_bpm": round(p["breath_hz"] * 60, 2), "heart_rate_bpm": round(p["heart_hz"] * 60, 2),
                "chest_disp_mm": round(st["spine"] * 0.35 * 1000, 3),
                "sway_pitch_deg": round(math.degrees(st["sway"][0]), 4), "sway_roll_deg": round(math.degrees(st["sway"][1]), 4),
                "shift_roll_deg": round(math.degrees(st["shift"]), 4),
                "head_yaw_deg": round(math.degrees(st["look"][0]), 3), "head_pitch_deg": round(math.degrees(st["look"][1]), 3)}

    def params(self):
        """the per-person parameters actually used (recorded with each clip)"""
        p = self.p
        return {"enabled": self.enabled, "seed": self.seed, "character": self.character, "scale": self.scale,
                "breath_rate_bpm": p["breath_hz"] * 60, "breath_spine_deg": math.degrees(p["spine_rad"]),
                "breath_shoulder_deg": math.degrees(p["shoulder_rad"]), "breath_irregularity": p["irregularity"],
                "heart_rate_bpm": p["heart_hz"] * 60, "heart_deg": math.degrees(p["heart_rad"]),
                "sway_rms_deg": math.degrees(p["sway_rad"]), "shift_deg": math.degrees(p["shift_rad"]),
                "arms_rms_deg": math.degrees(p["arms_rad"]), "config": self.cfg}

    # ---------------------------------------------------------------- applying it to a pose
    def _subtrees(self, av):
        if self._sub is None or self._sub[0] is not av:
            ch = {}
            for k, par in enumerate(av.jparent):
                if par >= 0: ch.setdefault(par, []).append(k)
            def sub(name):
                if name not in av.index: return set()
                out, st = set(), [av.index[name]]
                while st:
                    k = st.pop(); out.add(av.base[k]); st += ch.get(k, [])
                return out
            self._sub = (av, {n: sub(n) for n in ("Hips", "Spine", "Spine2", "Neck", "Head", "LeftShoulder", "RightShoulder", "LeftArm", "RightArm")})
        return self._sub[1]

    def apply(self, av, rot, R, p, t, mode, w):
        """rot: bone -> world rotation (the posed body, after foot IK); R, p its FK. -> (rot, hips position)"""
        st = self.state(t, mode, w); I = av.index; hips = p[I["Hips"]].copy()
        if st is None: return rot, hips
        S = self._subtrees(av)
        i = I["Hips"]; F = R[i] @ av.R_rest[i].T @ av.F0[:, 0]; F[2] = 0.0; F /= max(np.linalg.norm(F), 1e-9)
        Z = np.array([0, 0, 1.0]); L = np.cross(Z, F)
        rot = dict(rot)
        def turn(names, D):
            for b in names:
                if b in rot: rot[b] = D @ rot[b]
        # whole body (standing): sway + weight shift about the ankle midpoint
        if mode == "stand" and (st["sway"] != (0.0, 0.0) or st["shift"]):
            a = 0.5 * (p[I["LeftFoot"]] + p[I["RightFoot"]]) if "LeftFoot" in I and "RightFoot" in I else hips.copy()
            D = _rot(L, -st["sway"][0]) @ _rot(F, st["sway"][1] + st["shift"])
            turn(S["Hips"], D); hips = a + D @ (hips - a)
            turn(S["Spine"], _rot(F, -0.6 * st["shift"]))
        elif mode == "sit" and st["sway"] != (0.0, 0.0):
            turn(S["Spine"], _rot(L, -st["sway"][0]) @ _rot(F, st["sway"][1]))
        # breathing + heartbeat: upper chest extends, shoulders lift
        turn(S["Spine2"], _rot(L, -st["spine"]))
        turn(S["LeftShoulder"], _rot(F, -st["shoulder"])); turn(S["RightShoulder"], _rot(F, st["shoulder"]))
        # looking around
        yw, pt = st["look"]
        if yw or pt:
            turn(S["Neck"], _rot(Z, 0.35 * yw) @ _rot(L, 0.35 * pt)); turn(S["Head"], _rot(Z, 0.65 * yw) @ _rot(L, 0.65 * pt))
        if mode == "stand" and any(st["arms"]):
            a1, a2, a3, a4 = st["arms"]
            turn(S["LeftArm"], _rot(L, a1) @ _rot(F, -abs(a2) * 0.5)); turn(S["RightArm"], _rot(L, a3) @ _rot(F, abs(a4) * 0.5))
        return rot, hips
