"""Articulated walking human for radar/camera simulation (numpy only).

Rigid ellipsoid segments driven by a simplified Boulic-style gait. The same
module is imported by the Sionna radar synthesis and the Blender camera
render, so both modalities see identical motion.

World frame: x = radar boresight (forward), y = left, z = up. Metres, seconds.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


# ---------------------------------------------------------------- body model
@dataclass
class Body:
    height: float = 1.75
    girth: float = 1.15          # >1 = broader torso/limbs
    arm_abduction: float = 0.22  # rad, arms held away from the torso (clears belly/hips)
    forearm_twist: float = 0.7   # rad about the forearm axis (+ = palm towards the thigh)
    arm_swing: float = 0.40      # rad, shoulder flexion amplitude at full walking speed
    def dims(self):
        s = self.height / 1.75
        g = self.girth
        return dict(
            pelvis_h=1.00 * s, thigh=0.45 * s, shin=0.45 * s, foot=0.24 * s,
            torso=0.52 * s, neck=0.08 * s, head_r=0.11 * s,
            uarm=0.30 * s, farm=0.30 * s, hip_w=0.10 * s * g, shoulder_w=0.20 * s * g,
            # ellipsoid semi-axes (x depth, y width, z length/2)
            ax_torso=(0.13 * g, 0.19 * g, 0.27 * s), ax_pelvis=(0.12 * g, 0.17 * g, 0.10 * s),
            ax_head=(0.10, 0.085, 0.12 * s), ax_thigh=(0.075 * g, 0.075 * g, 0.225 * s),
            ax_shin=(0.055 * g, 0.055 * g, 0.225 * s), ax_foot=(0.12 * s, 0.045, 0.04),
            ax_uarm=(0.05 * g, 0.05 * g, 0.15 * s), ax_farm=(0.04 * g, 0.04 * g, 0.15 * s),
        )


SEGMENTS = ["pelvis", "torso", "head",
            "thigh_l", "shin_l", "foot_l", "thigh_r", "shin_r", "foot_r",
            "uarm_l", "farm_l", "uarm_r", "farm_r"]


def seg_axes(body: Body) -> dict[str, tuple]:
    d = body.dims()
    return {"pelvis": d["ax_pelvis"], "torso": d["ax_torso"], "head": d["ax_head"],
            "thigh_l": d["ax_thigh"], "thigh_r": d["ax_thigh"], "shin_l": d["ax_shin"], "shin_r": d["ax_shin"],
            "foot_l": d["ax_foot"], "foot_r": d["ax_foot"], "uarm_l": d["ax_uarm"], "uarm_r": d["ax_uarm"],
            "farm_l": d["ax_farm"], "farm_r": d["ax_farm"]}


def ellipsoid_mesh(axes, n_lat=12, n_lon=18):
    """Closed UV ellipsoid centred at origin. Returns (V[N,3], F[M,3])."""
    a, b, c = axes
    verts = [(0, 0, c)]
    for i in range(1, n_lat):
        th = np.pi * i / n_lat
        for j in range(n_lon):
            ph = 2 * np.pi * j / n_lon
            verts.append((a * np.sin(th) * np.cos(ph), b * np.sin(th) * np.sin(ph), c * np.cos(th)))
    verts.append((0, 0, -c))
    V = np.asarray(verts, np.float32)
    F = []
    for j in range(n_lon):
        F.append((0, 1 + j, 1 + (j + 1) % n_lon))
    for i in range(n_lat - 2):
        r0, r1 = 1 + i * n_lon, 1 + (i + 1) * n_lon
        for j in range(n_lon):
            j1 = (j + 1) % n_lon
            F.append((r0 + j, r1 + j, r1 + j1)); F.append((r0 + j, r1 + j1, r0 + j1))
    last = len(V) - 1; r0 = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        F.append((r0 + j, last, r0 + (j + 1) % n_lon))
    return V, np.asarray(F, np.int32)


# ---------------------------------------------------------------- rotations
def rx(a):
    c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def ry(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def rz(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# ---------------------------------------------------------------- trajectory
@dataclass
class BackAndForth:
    """Walk along a line between near/far points, turning on the spot."""
    near: float = 0.9
    far: float = 4.3
    lateral: float = 0.15
    speed: float = 1.1
    turn_time: float = 1.0
    start_far: bool = True
    duration: float = 10.0
    t0_offset: float = 0.0
    _seg: list = field(default_factory=list, init=False)

    def __post_init__(self):
        L = self.far - self.near
        ramp = 0.35
        walk_t = L / self.speed + ramp
        t, at_far = -self.t0_offset, self.start_far
        while t < self.duration + 1:
            self._seg.append(("walk", t, t + walk_t, at_far)); t += walk_t
            at_far = not at_far
            self._seg.append(("turn", t, t + self.turn_time, at_far)); t += self.turn_time
        self._ramp, self._walk_t = ramp, walk_t

    def state(self, t):
        """-> (x, y, heading, speed_scale 0..1, gait_amp 0..1)."""
        if t < self._seg[0][1]:
            x0 = self.far if self.start_far else self.near
            return x0, self.lateral, (np.pi if self.start_far else 0.0), 0.0, 0.25
        for kind, a, b, at_far in self._seg:
            if a <= t < b:
                u = (t - a) / (b - a)
                if kind == "walk":
                    # smooth start/stop: s(u) with zero velocity at ends
                    s = u - np.sin(2 * np.pi * u) / (2 * np.pi) * (2 * self._ramp / self._walk_t)
                    s = np.clip(s, 0, 1)
                    x = self.far - s * (self.far - self.near) if at_far else self.near + s * (self.far - self.near)
                    head = np.pi if at_far else 0.0
                    amp = np.clip(min(u, 1 - u) * self._walk_t / self._ramp, 0.25, 1.0)
                    return x, self.lateral, head, amp, amp
                else:  # turning in place (at_far == arrived at far end?)
                    arrived_far = at_far
                    x = self.far if arrived_far else self.near
                    h0 = 0.0 if arrived_far else np.pi
                    head = h0 + np.pi * (0.5 - 0.5 * np.cos(np.pi * u))
                    return x, self.lateral, head, 0.0, 0.3
        return self.far, self.lateral, np.pi, 0.0, 0.0


# ---------------------------------------------------------------- kinematics
class Walker:
    def __init__(self, body: Body | None = None, path: BackAndForth | None = None,
                 stride_len: float = 1.3, phase0: float = 0.0):
        self.body = body or Body()
        self.path = path or BackAndForth()
        self.stride_len = stride_len
        self.phase0 = phase0
        self.axes = seg_axes(self.body)
        # integrate gait phase so cadence follows instantaneous speed
        dt = 1e-3
        ts = np.arange(-1.0, self.path.duration + 1.5, dt)
        f = np.array([max(self.path.state(t)[4], 0.3) * self.path.speed / stride_len for t in ts])
        self._ts, self._phase = ts, phase0 + 2 * np.pi * np.cumsum(f) * dt

    def phase(self, t):
        return np.interp(t, self._ts, self._phase)

    def pose(self, t) -> dict[str, np.ndarray]:
        """World 4x4 transform of every segment's ellipsoid centre."""
        d = self.body.dims()
        x, y, head, _, amp = self.path.state(t)
        ph = self.phase(t)
        Rw = rz(head)
        bob = 0.025 * amp * np.cos(2 * ph)
        pelvis_p = np.array([x, y, d["pelvis_h"] + bob])
        yaw = 0.08 * amp * np.sin(ph)
        Rp = Rw @ rz(yaw)
        T = {}
        def put(name, R, p):
            M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p; T[name] = M
        put("pelvis", Rp, pelvis_p)
        # torso: counter-rotates against pelvis, slight forward lean
        Rt = Rw @ rz(-0.6 * yaw) @ ry(0.06)
        neck = pelvis_p + Rt @ np.array([0, 0, d["torso"] + 0.05])
        put("torso", Rt, pelvis_p + Rt @ np.array([0, 0, 0.05 + d["torso"] / 2]))
        put("head", Rt, neck + Rt @ np.array([0, 0, d["neck"] + d["head_r"]]))
        for side, sgn, off in (("l", 1, 0.0), ("r", -1, np.pi)):
            p = ph + off
            hip = 0.36 * amp * np.sin(p) + 0.04
            knee = 0.08 + 0.75 * amp * max(0.0, np.cos(p - 0.35)) ** 2
            ankle = -(hip - knee) * 0.7
            hip_j = pelvis_p + Rp @ np.array([0, sgn * d["hip_w"], -0.05])
            Rth = Rp @ ry(-hip)                    # flexion swings leg forward (+x)
            put(f"thigh_{side}", Rth, hip_j + Rth @ np.array([0, 0, -d["thigh"] / 2]))
            knee_j = hip_j + Rth @ np.array([0, 0, -d["thigh"]])
            Rsh = Rth @ ry(knee)
            put(f"shin_{side}", Rsh, knee_j + Rsh @ np.array([0, 0, -d["shin"] / 2]))
            ank = knee_j + Rsh @ np.array([0, 0, -d["shin"]])
            Rf = Rsh @ ry(ankle - (knee - hip) * 0.0)
            put(f"foot_{side}", Rf, ank + Rf @ np.array([0.07, 0, -0.01]))
            # arms swing opposite to the same-side leg
            pa = p - 0.25                                   # arms lag the opposite leg slightly
            fwd = -np.sin(pa)                               # +1 = arm fully forward
            sh = self.body.arm_swing * amp * fwd + 0.06
            elbow = 0.22 + 0.38 * amp * (0.5 + 0.5 * fwd) + 0.05 * (1 - amp)   # bends more on the forward swing
            sh_j = neck + Rt @ np.array([0, sgn * d["shoulder_w"], -0.04])
            Rua = Rt @ rx(sgn * self.body.arm_abduction) @ ry(-sh)   # +sgn = away from the body
            put(f"uarm_{side}", Rua, sh_j + Rua @ np.array([0, 0, -d["uarm"] / 2]))
            el_j = sh_j + Rua @ np.array([0, 0, -d["uarm"]])
            Rfa = Rua @ ry(-elbow) @ rz(-sgn * self.body.forearm_twist)
            put(f"farm_{side}", Rfa, el_j + Rfa @ np.array([0, 0, -d["farm"] / 2]))
        return T

    def pose_and_velocity(self, t, dt=2e-3):
        T0, T1 = self.pose(t - dt / 2), self.pose(t + dt / 2)
        T = self.pose(t)
        V = {k: (T1[k][:3, 3] - T0[k][:3, 3]) / dt for k in T}
        return T, V


if __name__ == "__main__":
    w = Walker()
    for t in np.linspace(0, 10, 11):
        T, V = w.pose_and_velocity(t)
        print(f"t={t:4.1f} pelvis x={T['pelvis'][0,3]:5.2f} vx={V['pelvis'][0]:+5.2f} "
              f"foot_l vx={V['foot_l'][0]:+5.2f} farm_r vx={V['farm_r'][0]:+5.2f} footz={T['foot_l'][2,3]:.2f}")
