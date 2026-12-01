"""Standalone skinned avatar (no Blender): glTF/GLB parser, linear blend skinning in numpy,
retargeting of mocap.Scenario / walker.Walker motion onto the Mixamo rig.

World frame: z up, x = radar1 boresight, metres. Retarget (same as rig_character.py):
target joint world rotation = M_b(t) @ Tc_b, Tc_b = rest world rotation turned to face +x.
"""
from __future__ import annotations
import json, re, math
from pathlib import Path
import numpy as np

from discosim.env.gltf import GLB, P_YUP, CTYPES, NCOMP, _q2m

BONE_TO_SEG = {"Hips": "pelvis", "Spine": "torso", "Spine1": "torso", "Spine2": "torso", "Neck": "head", "Head": "head",
               "LeftUpLeg": "thigh_l", "LeftLeg": "shin_l", "LeftFoot": "foot_l", "RightUpLeg": "thigh_r",
               "RightLeg": "shin_r", "RightFoot": "foot_r", "LeftArm": "uarm_l", "LeftForeArm": "farm_l",
               "RightArm": "uarm_r", "RightForeArm": "farm_r"}


def base_name(n):
    return re.sub(r"_\d+$", "", n).replace("mixamorig:", "")


def part_of(base):
    if base in BONE_TO_SEG: return BONE_TO_SEG[base]
    for side, s in (("Left", "_l"), ("Right", "_r")):
        if base.startswith(side + "Hand"): return "farm" + s
        if base.startswith(side + "Toe"): return "foot" + s
    return "torso"


GROUND_CURVE_LABELS = ("sit_stretch", "sit_stand", "stand_up", "fall", "pick_up", "pick_up_carry")


def mocap_label(name):
    try:
        from discosim.avatar.motion import clip_index
        return clip_index().get(name, {}).get("label")
    except Exception:
        return None


class Avatar:
    FINGER_CURL = {"1": 0.35, "2": 0.55, "3": 0.40}

    def __init__(self, glb_path, height=1.75, cache_dir=None):
        """glb_path: a Mixamo-rigged GLB, or a rig file (.npz, avatar/autorig.py): the template skeleton with that mesh."""
        self.source_path = str(glb_path); rig = None
        if str(glb_path).lower().endswith(".npz"):
            from discosim import ROOT
            rig = np.load(glb_path); self.rig_meta = json.loads(str(rig["meta"]))
            glb_path = ROOT / self.rig_meta["template"]
        g = GLB(glb_path); self.g = g
        mesh_node = next(i for i, n in enumerate(g.j["nodes"]) if "mesh" in n and "skin" in n)
        skin = g.j["skins"][g.j["nodes"][mesh_node]["skin"]]
        prim = g.j["meshes"][g.j["nodes"][mesh_node]["mesh"]]["primitives"][0]
        pos = g.acc(prim["attributes"]["POSITION"]).astype(float)
        J = g.acc(prim["attributes"]["JOINTS_0"]).astype(int); Wt = g.acc(prim["attributes"]["WEIGHTS_0"]).astype(float)
        Wt /= np.maximum(Wt.sum(1, keepdims=True), 1e-9)
        self.uv = g.acc(prim["attributes"]["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in prim["attributes"] else None
        idx = g.acc(prim["indices"]).reshape(-1, 3).astype(np.int64)
        IBM = g.acc(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        W, parent = g.world_matrices()
        joints = skin["joints"]
        # bind pose vertices (glTF space), then -> z-up, scaled
        Mskin = np.stack([W[n] @ IBM[k] for k, n in enumerate(joints)])
        vh = np.c_[pos, np.ones(len(pos))]
        v_bind = np.einsum("vk,vkij,vj->vi", Wt, Mskin[J], vh)[:, :3]
        v_bind = v_bind @ P_YUP.T
        self.scale = height / (v_bind[:, 2].max() - v_bind[:, 2].min())
        z0 = v_bind[:, 2].min()
        self.v_rest = ((v_bind - [0, 0, z0]) * self.scale).astype(np.float64)
        self.tris = idx; self.J = J; self.Wt = Wt
        self.names = [g.j["nodes"][n].get("name", f"j{n}") for n in joints]
        self.base = [base_name(n) for n in self.names]
        self.index = {b: i for i, b in enumerate(self.base)}
        jparent = {}
        node_to_j = {n: k for k, n in enumerate(joints)}
        for k, n in enumerate(joints):
            p = parent.get(n)
            while p is not None and p not in node_to_j: p = parent.get(p)
            jparent[k] = node_to_j.get(p, -1) if p is not None else -1
        self.jparent = [jparent[k] for k in range(len(joints))]
        self.order = sorted(range(len(joints)), key=lambda k: self._depth(k))
        Rr, pr = [], []
        for k, n in enumerate(joints):
            M = W[n]; R = P_YUP @ M[:3, :3]
            R = R / np.cbrt(np.linalg.det(R)) if abs(np.linalg.det(R) - 1) > 1e-3 else R
            U, _, Vt = np.linalg.svd(R); Rr.append(U @ Vt)
            pr.append((P_YUP @ M[:3, 3] - [0, 0, z0]) * self.scale)
        self.R_rest = np.array(Rr); self.p_rest = np.array(pr)
        # facing frame (forward, left, up) from the left foot and legs
        hips = self.p_rest[self.index["Hips"]]
        heel, toe = self.p_rest[self.index["LeftFoot"]], self.p_rest[self.index["LeftToeBase"]]
        fwd = toe - heel; fwd[2] = 0; fwd /= np.linalg.norm(fwd)
        up = np.array([0, 0, 1.0]); left = np.cross(up, fwd)
        assert left @ (self.p_rest[self.index["LeftUpLeg"]] - hips) > 0, "left/right mismatch"
        self.F0 = np.c_[fwd, left, up]
        yaw = math.atan2(fwd[1], fwd[0]); c, s = math.cos(-yaw), math.sin(-yaw)
        Rc = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        self.Tc = {b: Rc @ self.R_rest[i] for b, i in self.index.items()}
        self.hips_h = hips[2]
        self.labels = np.array([part_of(self.base[j]) for j in J[np.arange(len(J)), Wt.argmax(1)]])
        # walker retarget constants (rig_character.Character.C)
        self.C = {}
        for b, seg in BONE_TO_SEG.items():
            if b in self.index:
                Rs = np.eye(3)
                if seg.startswith(("uarm_", "farm_")):
                    a = math.pi / 2 if seg.endswith("_l") else -math.pi / 2
                    Rs = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
                self.C[b] = np.linalg.inv(self.F0 @ Rs) @ self.R_rest[self.index[b]]
        self.curl = {}; self.curl_side = {}; self.curl_ang = {}; self.curl_finger = {}; self._thumb = None
        for i, b in enumerate(self.base):
            m = re.match(r"(Left|Right)Hand(Index|Middle|Ring|Pinky)(\d)$", b)
            if m:
                a = self.FINGER_CURL[m.group(3)]; self.curl_side[i] = m.group(1); self.curl_ang[i] = a; self.curl_finger[i] = m.group(2)
                self.curl[i] = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
        self._hand_ik = None
        self.idle = None                                      # avatar/idle.py IdleMotion (set by the engine from the config)
        self._ground = {}
        self._locks = {}
        self.rig_texture = None
        self.bind_R, self.bind_p = self.R_rest, self.p_rest      # skinning reference (a rig file may bind in its scan pose)
        if rig is not None:                                   # auto-rigged mesh on this skeleton (fitted at rig height)
            s = height / float(self.rig_meta["height_m"])
            self.v_rest = rig["v_bind"].astype(np.float64) * s; self.tris = rig["tris"].astype(np.int64)
            if "bind_R" in rig.files:                         # bound in the scan's pose (newer rigs); else T-pose bind
                self.bind_R = rig["bind_R"].astype(np.float64); self.bind_p = rig["bind_p"].astype(np.float64) * s
            self.uv = rig["uv"].astype(np.float32) if rig["uv"].size else None
            self.J = rig["J"].astype(int); self.Wt = rig["Wt"].astype(float)
            self.labels = np.array([part_of(self.base[j]) for j in self.J[np.arange(len(self.J)), self.Wt.argmax(1)]])
            self.rig_texture = (rig["texture"].tobytes(), self.rig_meta.get("texture_ext") or ".jpg") if rig["texture"].size else None
            if self.rig_texture is None: self.uv = None
            if "rest_p" in rig.files:                        # rig with its own bone lengths (rocketbox.py): template orientations,
                self.p_rest = rig["rest_p"].astype(np.float64) * s     # this body's joint offsets -> FK / IK use its proportions
                self.hips_h = float(self.p_rest[self.index["Hips"]][2])

    def _depth(self, k):
        d = 0
        while self.jparent[k] >= 0: k = self.jparent[k]; d += 1
        return d

    # ------------------------------------------------------------ posing
    THUMB_ANG = (0.45, 0.55, 0.65)       # rad per unit thumb curl (Thumb1..3), towards the palm; negative = spread out

    def thumbs(self):
        """{joint index: (side, axis in the joint's rest frame, angle per unit curl)}: the thumb folds towards the palm centre
        (between the index and middle knuckles). Built on first use from the rest pose."""
        if self._thumb is None:
            self._thumb = {}; I = self.index; pr = self.p_rest
            for side in ("Left", "Right"):
                need = [f"{side}HandIndex1", f"{side}HandMiddle1"] + [f"{side}HandThumb{n}" for n in (1, 2, 3)]
                if not all(b in I for b in need): continue
                tgt = 0.5 * (pr[I[f"{side}HandIndex1"]] + pr[I[f"{side}HandMiddle1"]])
                for n in (1, 2, 3):
                    k = I[f"{side}HandThumb{n}"]; ch = I.get(f"{side}HandThumb{n + 1}", I.get(f"{side}HandThumb3_end"))
                    if ch is None: continue
                    d = pr[ch] - pr[k]; v = tgt - pr[k]; ax = np.cross(d, v)
                    if np.linalg.norm(ax) < 1e-9: continue
                    ax /= np.linalg.norm(ax); self._thumb[k] = (side, self.R_rest[k].T @ ax, self.THUMB_ANG[n - 1])
        return self._thumb

    @staticmethod
    def _axis_rot(k, a):
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K

    def joint_world(self, rot_world, hips_pos, curl=None):
        """rot_world: base -> 3x3 world rotation; returns (R[J,3,3], p[J,3]) by forward kinematics.
        curl: {"Left"/"Right": scale of the relaxed finger curl} (1 = default, ~0 = open hand); per finger
        "RightIndex" / "RightMiddle" / ... override the side's scale; "RightThumb": thumb fold (0 = rest, 1 = across the
        palm, < 0 spread out) - hand shapes (gesture.HAND_SHAPES)."""
        th = self.thumbs() if curl and any(k.endswith("Thumb") for k in curl) else {}
        n = len(self.base); R = np.zeros((n, 3, 3)); p = np.zeros((n, 3))
        for k in self.order:
            par = self.jparent[k]; b = self.base[k]
            if par < 0:
                R[k] = rot_world.get(b, self.R_rest[k]); p[k] = hips_pos if b == "Hips" else self.p_rest[k]; continue
            Dp = R[par] @ self.R_rest[par].T
            p[k] = hips_pos if b == "Hips" else p[par] + Dp @ (self.p_rest[k] - self.p_rest[par])
            if b in rot_world:
                R[k] = rot_world[b]
            else:
                R[k] = Dp @ self.R_rest[k]
                if k in self.curl:          # relaxed fingers: bend about the joint's own x axis
                    sc = 1.0 if curl is None else curl.get(self.curl_side[k] + self.curl_finger[k], curl.get(self.curl_side[k], 1.0))
                    if sc == 1.0: R[k] = R[k] @ self.curl[k]
                    else:
                        a = self.curl_ang[k] * sc
                        R[k] = R[k] @ np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
                elif k in th:               # thumb fold (hand shapes only)
                    side, ax, ang = th[k]; amt = curl.get(side + "Thumb", 0.0)
                    if amt: R[k] = R[k] @ self._axis_rot(ax, amt * ang)
        return R, p

    def skin(self, R, p):
        K_R = np.einsum("jab,jcb->jac", R, self.bind_R)                      # R_j R_bind_j^T (bind = rest unless a rig says otherwise)
        K_t = p - np.einsum("jab,jb->ja", K_R, self.bind_p)
        v = self.v_rest
        out = np.zeros_like(v)
        for c in range(self.J.shape[1]):
            j = self.J[:, c]; w = self.Wt[:, c:c + 1]
            out += w * (np.einsum("vab,vb->va", K_R[j], v) + K_t[j])
        return out

    def pose_source(self, source, t, ik=True):
        """source: mocap.Scenario or walker.Walker -> (R, p) joint world transforms (foot IK when a FootLock is attached)."""
        if hasattr(source, "segs"):
            M, xy, dz = source.pose(t)
            rot = {b: M[b] @ self.Tc[b] for b in M if b in self.Tc}
            hips = np.array([xy[0], xy[1], self.hips_h + dz])
        else:
            T = source.pose(t); d = source.body.dims()
            rot = {b: T[BONE_TO_SEG[b]][:3, :3] @ self.C[b] for b in self.C}
            pw = T["pelvis"][:3, 3]
            hips = np.array([pw[0], pw[1], pw[2] - d["pelvis_h"] + self.hips_h + 0.035])
        R, p = self.joint_world(rot, hips)
        lock = self._locks.get(id(source)) if ik else None
        if lock is not None:
            R, p = lock.apply(self, R, p, t, rot, hips)
        h = source.hand(t) if hasattr(source, "hand") else None
        if h is None and self.idle is not None and self.idle.enabled and hasattr(source, "idle_mode"):
            mode, w = source.idle_mode(t)                    # breathing, sway, weight shifts, looking around (avatar/idle.py)
            if mode is not None:
                rot2 = {b: R[self.index[b]] for b in rot}
                rot2, hips2 = self.idle.apply(self, rot2, R, p, t, mode, w)
                R, p = self.joint_world(rot2, hips2); hips = hips2; rot = rot2
        if h is not None:                                    # gesture: torso lean + right-arm IK + hand pose (gesture.py)
            if self._hand_ik is None:
                from discosim.avatar.gesture import HandIK
                self._hand_ik = HandIK(self)
            rot = {b: R[self.index[b]] for b in rot}            # incl. the foot-locked legs
            curl = {}
            rot = self._hand_ik.apply(rot, hips, R, p, h, lambda side, s: curl.__setitem__(side, s))
            R, p = self.joint_world(rot, hips, curl)
        g = source.gesture_spec(t) if hasattr(source, "gesture_spec") else None
        if g is not None:                                    # drive mode hand gesture (standing): right-arm IK + hand shape
            if self._hand_ik is None:
                from discosim.avatar.gesture import HandIK
                self._hand_ik = HandIK(self)
            rot = {b: R[self.index[b]] for b in rot}
            curl = {}
            rot = self._hand_ik.apply_stand(rot, hips, R, p, g, curl)
            R, p = self.joint_world(rot, hips, curl)
        return R, p

    def idle_state(self, source, t):
        """per-frame idle micro-motion state for the ground truth (None when off / not applicable)"""
        if self.idle is None or not hasattr(source, "idle_mode") or (hasattr(source, "hand") and source.hand(t) is not None): return None
        mode, w = source.idle_mode(t)
        return self.idle.describe(t, mode, w)

    def attach_footlock(self, source, **kw):
        """Precompute foot contacts for this motion source (call after ground_scenario)."""
        from discosim.avatar.ik import FootLock
        self._locks = {id(source): FootLock(self, source, **kw)}
        return self._locks[id(source)]

    def surface(self, source, t):
        return self.skin(*self.pose_source(source, t))

    def surface_and_velocity(self, source, t, dt=4e-3):
        a = self.surface(source, t - dt / 2); b = self.surface(source, t + dt / 2)
        return 0.5 * (a + b), (b - a) / dt

    def ground_scenario(self, scn):
        """Per-clip vertical correction so the lowest point over the clip touches the floor. Clips whose floor contact
        changes (sitting down on the floor / a chair, getting up: GROUND_CURVE_LABELS) get a correction per frame of the
        segment instead: one constant made the standing part float by the depth of the seated part (~5 cm)."""
        for seg in scn.segs:
            c = seg["clip"]
            if c.name not in self._ground:
                frs = (np.linspace(seg["f0"], seg["f0"] + seg["L"], 16) if seg["kind"] == "loco"
                       else np.linspace(1, c.n - 1, 30))
                zmin = 1e9
                for f in frs:
                    Ms, h = c.frame(f)
                    rot = {b: Ms[i] @ self.Tc[b] for i, b in enumerate(c.bones) if b in self.Tc}
                    s = self.hips_h / c.hip_h0
                    zmin = min(zmin, self.skin(*self.joint_world(rot, np.array([0, 0, self.hips_h + h[2] * s])))[:, 2].min())
                self._ground[c.name] = -zmin + 0.005
            scn.ground[c.name] = self._ground[c.name]
            lab = mocap_label(c.name)
            if seg["kind"] == "clip" and lab in GROUND_CURVE_LABELS:   # contact changes (feet -> seat on the floor): follow it
                lo, hi = sorted((seg["fs"], seg["fe"])); frs = np.linspace(lo, hi, max(2, min(24, int((hi - lo) / 12) + 2)))
                corr = []
                for f in frs:
                    Ms, h = c.frame(f)
                    rot = {b: Ms[i] @ self.Tc[b] for i, b in enumerate(c.bones) if b in self.Tc}
                    s = self.hips_h / c.hip_h0
                    corr.append(-self.skin(*self.joint_world(rot, np.array([0, 0, self.hips_h + h[2] * s])))[:, 2].min() + 0.005)
                seg["ground_curve"] = (frs, np.array(corr))

    def texture_file(self, cache_dir):
        import hashlib
        if self.rig_texture is not None: data, ext = self.rig_texture
        else:
            data, mime = self.g.image_bytes(0); ext = ".png" if "png" in mime else ".jpg"
        tag = hashlib.md5(self.source_path.encode()).hexdigest()[:8]           # one file per character (no stale texture)
        p = Path(cache_dir) / f"avatar_tex_{tag}{ext}"
        if not p.exists(): p.write_bytes(data)
        return p

    def topology_npz(self, path, source=None, t=0.0):
        """Same format as rig_character.export_motion(t=[0]) -> input for scene_build.py --character."""
        v = self.v_rest if source is None else self.surface(source, t)
        np.savez_compressed(path, times=np.array([t]), verts=v[None].astype(np.float32), vel=np.zeros_like(v)[None].astype(np.float32),
                            tris=self.tris.astype(np.int32), labels=self.labels, root=np.zeros((1, 3), np.float32))
