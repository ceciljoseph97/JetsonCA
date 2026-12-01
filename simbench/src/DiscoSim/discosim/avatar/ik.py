"""Foot contact locking: detect planted feet on the unconstrained motion, pin them to world anchors and
solve two-bone leg IK (hip-knee-ankle) so the ankle reaches the anchor; the foot keeps its animated orientation.
Removes foot sliding from turns, crossfades and speed mismatch while keeping root motion from the mocap clips."""
from __future__ import annotations
import math
import numpy as np

LEGS = {"l": ("LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase"), "r": ("RightUpLeg", "RightLeg", "RightFoot", "RightToeBase")}


def rot_between(u, v):
    u = u / (np.linalg.norm(u) + 1e-12); v = v / (np.linalg.norm(v) + 1e-12)
    c = float(np.clip(u @ v, -1, 1)); ax = np.cross(u, v); s = np.linalg.norm(ax)
    if s < 1e-9:
        if c > 0: return np.eye(3)
        p = np.cross(u, [1, 0, 0]) if abs(u[0]) < 0.9 else np.cross(u, [0, 1, 0]); p /= np.linalg.norm(p)
        return 2 * np.outer(p, p) - np.eye(3)
    k = ax / s; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def two_bone(R, p, idx, target, pole=None):
    """Rotate thigh and shank (or upper arm and forearm) so the ankle (wrist) reaches target; returns world rotations
    (up, leg, foot). The middle joint keeps its current bending direction, or bends towards `pole` when given."""
    iu, il, ifo = idx
    h, k, a = p[iu], p[il], p[ifo]
    l1, l2 = np.linalg.norm(k - h), np.linalg.norm(a - k)
    d = target - h; dist = np.clip(np.linalg.norm(d), abs(l1 - l2) + 1e-4, l1 + l2 - 1e-4); dh = d / (np.linalg.norm(d) + 1e-12)
    bend = (k - h) - ((k - h) @ dh) * dh if pole is None else np.asarray(pole, float) - (np.asarray(pole, float) @ dh) * dh
    if np.linalg.norm(bend) < 1e-6:
        bend = R[iu] @ np.array([0, 0, 1.0]); bend = bend - (bend @ dh) * dh
    bend /= np.linalg.norm(bend) + 1e-12
    ca = np.clip((l1 * l1 + dist * dist - l2 * l2) / (2 * l1 * dist), -1, 1)
    k2 = h + dh * l1 * ca + bend * l1 * math.sqrt(1 - ca * ca)
    T2 = h + dh * dist
    r1 = rot_between(k - h, k2 - h)
    r2 = rot_between(r1 @ (a - k), T2 - k2)
    return r1 @ R[iu], r2 @ r1 @ R[il], R[ifo]


class FootLock:
    def __init__(self, avatar, source, rate=60.0, z_margin=0.03, v_thr=1.2, min_len=0.10, blend=0.06):
        self.blend = blend
        n = max(2, int(source.duration * rate) + 1)
        ts = np.arange(n) / rate
        idx = {s: [avatar.index[b] for b in LEGS[s][:3]] for s in LEGS}
        P = {s: np.zeros((n, 3)) for s in LEGS}
        for i, t in enumerate(ts):
            R, p = avatar.pose_source(source, float(t), ik=False)
            for s in LEGS: P[s][i] = p[idx[s][2]]
        self.intervals = {}
        for s in LEGS:
            z = P[s][:, 2]; v = np.r_[0, np.linalg.norm(np.diff(P[s][:, :2], axis=0), axis=1) * rate]
            w = int(0.5 * rate)                                   # local floor: min ankle height within +-0.5 s
            zp = np.pad(z, w, mode="edge")
            floor = np.lib.stride_tricks.sliding_window_view(zp, 2 * w + 1).min(1)
            c = (z < floor + z_margin) & (v < v_thr) & (z < np.percentile(z, 5) + 0.25)
            iv = []; i = 0
            while i < n:
                if c[i]:
                    j = i
                    while j + 1 < n and c[j + 1]: j += 1
                    if (j - i + 1) / rate >= min_len:
                        anchor = P[s][i:j + 1].mean(0); anchor[2] = P[s][i:j + 1, 2].min()
                        iv.append((ts[i], ts[j], anchor))
                    i = j + 1
                else:
                    i += 1
            self.intervals[s] = iv
        self.idx = idx

    def targets(self, t):
        out = {}
        for s, iv in self.intervals.items():
            for t0, t1, anc in iv:
                if t0 - self.blend <= t <= t1 + self.blend:
                    w = min(1.0, (t - (t0 - self.blend)) / self.blend, ((t1 + self.blend) - t) / self.blend)
                    out[s] = (anc, max(0.0, min(1.0, w))); break
        return out

    def apply(self, avatar, R, p, t, rot, hips):
        tg = self.targets(t)
        if not tg: return R, p
        rot = dict(rot)
        for s, (anc, w) in tg.items():
            iu, il, ifo = self.idx[s]
            target = (1 - w) * p[ifo] + w * anc
            ru, rl, rf = two_bone(R, p, (iu, il, ifo), target)
            up, leg, foot = LEGS[s][:3]
            rot[up], rot[leg], rot[foot] = ru, rl, rf
        return avatar.joint_world(rot, hips)

    def stats(self):
        return {s: len(iv) for s, iv in self.intervals.items()}
