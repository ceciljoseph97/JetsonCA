"""Minimal BVH reader -> the same per-clip cache as mocap.build_cache (Blender-free).
D[f,b] = world rotation of bone b at frame f relative to frame 0 (T-pose), hips[f] world position, z-up."""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
from discosim.env.gltf import P_YUP


def _rot(axis, deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return {"X": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "Y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "Z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def read_bvh(path):
    tok = Path(path).read_text().split()
    i = 0; joints = []; stack = []; chan_total = 0
    while tok[i] != "MOTION":
        t = tok[i]
        if t in ("ROOT", "JOINT"):
            joints.append({"name": tok[i + 1], "parent": stack[-1] if stack else -1, "offset": None, "ch": [], "c0": 0})
            i += 2; continue
        if t == "End":
            depth = 0; i += 2
            while True:
                if tok[i] == "{": depth += 1
                elif tok[i] == "}":
                    depth -= 1
                    if depth == 0: i += 1; break
                i += 1
            continue
        if t == "{": stack.append(len(joints) - 1); i += 1; continue
        if t == "}": stack.pop(); i += 1; continue
        if t == "OFFSET": joints[-1]["offset"] = np.array([float(x) for x in tok[i + 1:i + 4]]); i += 4; continue
        if t == "CHANNELS":
            n = int(tok[i + 1]); joints[-1]["ch"] = tok[i + 2:i + 2 + n]; joints[-1]["c0"] = chan_total; chan_total += n
            i += 2 + n; continue
        i += 1
    nf = int(tok[i + 2]); ft = float(tok[i + 5]); data = np.array(tok[i + 6:i + 6 + nf * chan_total], float).reshape(nf, chan_total)
    return joints, data, ft


def clip_cache(path, mapping):
    joints, data, ft = read_bvh(path)
    names = [j["name"] for j in joints]
    nf = len(data); nj = len(joints)
    Rw = np.zeros((nf, nj, 3, 3)); Pw = np.zeros((nf, nj, 3))
    for k, j in enumerate(joints):
        ch = j["ch"]; vals = data[:, j["c0"]:j["c0"] + len(ch)]
        rot_axes = [(c[0], q) for q, c in enumerate(ch) if c.endswith("rotation")]
        for f in range(nf):
            R = np.eye(3)
            for ax, q in rot_axes: R = R @ _rot(ax, vals[f, q])
            if j["parent"] < 0:
                pos = np.array([vals[f, ch.index(c)] for c in ("Xposition", "Yposition", "Zposition")]) if "Xposition" in ch else j["offset"]
                Rw[f, k] = R; Pw[f, k] = pos
            else:
                p = j["parent"]; Rw[f, k] = Rw[f, p] @ R; Pw[f, k] = Pw[f, p] + Rw[f, p] @ j["offset"]
    bones = [b for b in mapping if b in names]
    D = []
    for f in range(nf):
        row = []
        for b in bones:
            k = names.index(b); Rrel = P_YUP @ (Rw[f, k] @ Rw[0, k].T) @ P_YUP.T
            from discosim.avatar.motion import q_from_mat
            row.append(q_from_mat(Rrel))
        D.append(row)
    hips = (P_YUP @ Pw[:, names.index("Hips")].T).T
    lu = P_YUP @ Pw[0, names.index("LeftUpLeg")]; ru = P_YUP @ Pw[0, names.index("RightUpLeg")]
    left = lu - ru; left[2] = 0; left /= np.linalg.norm(left)
    fwd = np.cross(left, [0, 0, 1.0])
    return dict(D=np.asarray(D, np.float32), hips=hips.astype(np.float32), bones=np.array([mapping[b] for b in bones]),
                facing0=math.atan2(fwd[1], fwd[0]), frame_time=ft)


def build_cache(names=None):
    from discosim.avatar import motion as mocap
    (mocap.MOCAP_DIR / "_cache").mkdir(exist_ok=True)
    out = []
    for p in sorted(mocap.MOCAP_DIR.glob("*.bvh")):
        if names and p.stem not in names: continue
        dst = mocap.MOCAP_DIR / "_cache" / f"{p.stem}.npz"
        if dst.exists(): continue
        np.savez(dst, **clip_cache(p, mocap.CMU_TO_MIXAMO)); out.append(p.stem)
    return out
