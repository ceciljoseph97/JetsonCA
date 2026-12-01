"""Motion-capture clips (CMU BVH) -> retargetable motion + scenario engine.

Blender part (import + cache): MocapClip.load() imports a BVH into a hidden scene once,
samples every frame and caches  assets/mocap_cmu/_cache/<clip>.npz :
  D[f, b]   world rotation of bone b at frame f relative to the T-pose (frame 0) [quat wxyz]
  hips[f]   hips world position (BVH units), facing0 (T-pose forward yaw)
Everything after the cache is numpy-only.

Retarget convention ("canonical" frame: T-pose facing +x):
  M_b(t) = Yaw(psi) @ A @ D_b(f) @ A^-1,  A = Yaw(-facing0)
  target bone world rotation = Yaw(heading) @ M_b(t) @ T'_b   (T'_b = target rest rotated to face +x)
CMU data: mocap.cs.cmu.edu (NSF EIA-0196217), BVH conversion by B. Hahne (cgspeed).
"""
from __future__ import annotations
import csv, json, math
from pathlib import Path
import numpy as np

SIM_DIR = Path(__file__).resolve().parents[2]          # repository root (Blender-safe: no package import needed)
MOCAP_DIR = SIM_DIR / "assets" / "mocap_cmu"
SRC_FPS = 120.0
# CMU (MotionBuilder names) -> Mixamo base names
CMU_TO_MIXAMO = {"Hips": "Hips", "LeftUpLeg": "LeftUpLeg", "LeftLeg": "LeftLeg", "LeftFoot": "LeftFoot",
                 "LeftToeBase": "LeftToeBase", "RightUpLeg": "RightUpLeg", "RightLeg": "RightLeg",
                 "RightFoot": "RightFoot", "RightToeBase": "RightToeBase", "LowerBack": "Spine", "Spine": "Spine1",
                 "Spine1": "Spine2", "Neck": "Neck", "Head": "Head", "LeftShoulder": "LeftShoulder",
                 "LeftArm": "LeftArm", "LeftForeArm": "LeftForeArm", "LeftHand": "LeftHand",
                 "RightShoulder": "RightShoulder", "RightArm": "RightArm", "RightForeArm": "RightForeArm",
                 "RightHand": "RightHand"}
TARGET_BONES = list(CMU_TO_MIXAMO.values())


# ------------------------------------------------------------------ quaternion helpers (w, x, y, z)
def q_from_mat(R):
    R = np.asarray(R, float); t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2; return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    i = int(np.argmax(np.diag(R)))
    if i == 0:
        s = math.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2; return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    if i == 1:
        s = math.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]) * 2; return np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    s = math.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]) * 2; return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])

def q_to_mat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def q_slerp(a, b, u):
    d = float(np.dot(a, b))
    if d < 0: b, d = -b, -d
    if d > 0.9995:
        q = a + u * (b - a); return q / np.linalg.norm(q)
    th = math.acos(d); s = math.sin(th)
    return (math.sin((1 - u) * th) * a + math.sin(u * th) * b) / s

def yaw_mat(psi):
    c, s = math.cos(psi), math.sin(psi); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

def yaw_of(v):
    return math.atan2(v[1], v[0])


# ------------------------------------------------------------------ clip library
def clip_index():
    rows = list(csv.DictReader(open(MOCAP_DIR / "index.csv")))
    return {r["file"][:-4]: r for r in rows}

def resolve(name):
    """'wave' -> 'wave_111_37' (first clip with that label) or exact clip name."""
    idx = clip_index()
    if name in idx: return name
    for k, r in sorted(idx.items()):
        if r["label"] == name: return k
    raise KeyError(f"no mocap clip for {name!r}; labels: {sorted({r['label'] for r in idx.values()})}")


class MocapClip:
    _cache = {}

    def __init__(self, name):
        self.name = resolve(name)
        d = np.load(MOCAP_DIR / "_cache" / f"{self.name}.npz")
        self.D = d["D"]; self.hips = d["hips"]; self.bones = list(d["bones"]); self.facing0 = float(d["facing0"])
        self.hip_h0 = float(self.hips[0, 2]); self.n = len(self.hips)
        self.A = yaw_mat(-self.facing0)
        # facing of the hips over time (canonical frame)
        hb = self.bones.index("Hips")
        self.yaw = np.array([yaw_of(self.A @ q_to_mat(self.D[f, hb]) @ self.A.T @ np.array([1.0, 0, 0])) for f in range(self.n)])
        self.yaw = np.unwrap(self.yaw)
        self.hips_c = (self.A @ (self.hips - self.hips[0]).T).T          # canonical displacement, BVH units

    @classmethod
    def get(cls, name):
        n = resolve(name)
        if n not in cls._cache: cls._cache[n] = MocapClip(n)
        return cls._cache[n]

    @property
    def duration(self):
        return (self.n - 1) / SRC_FPS

    def frame(self, f):
        """Interpolated (M_canonical per target bone [B,3,3], hips displacement canonical [3]) at float frame f."""
        f = float(np.clip(f, 0, self.n - 1)); i = int(f); u = f - i; j = min(i + 1, self.n - 1)
        Ms = np.stack([self.A @ q_to_mat(q_slerp(self.D[i, b], self.D[j, b], u)) @ self.A.T for b in range(len(self.bones))])
        h = (1 - u) * self.hips_c[i] + u * self.hips_c[j]
        return Ms, h

    def find_cycle(self, lo_s=0.8, hi_s=1.6):
        """Best looping gait cycle (f0, L frames) by pose similarity of legs+arms."""
        sel = [self.bones.index(b) for b in ("LeftUpLeg", "LeftLeg", "RightUpLeg", "RightLeg", "LeftArm", "RightArm")]
        F = self.D[:, sel].reshape(self.n, -1)
        best = (1e9, 1, int(lo_s * SRC_FPS))
        for L in range(int(lo_s * SRC_FPS), min(int(hi_s * SRC_FPS), self.n - 3)):
            for f0 in range(int(0.15 * SRC_FPS), self.n - L - 1, 2):
                d = np.sum(np.minimum((F[f0] - F[f0 + L]) ** 2, (F[f0] + F[f0 + L]) ** 2))
                if d < best[0]: best = (d, f0, L)
        return best[1], best[2]


# ------------------------------------------------------------------ Blender-side cache builder
def build_cache(names=None, verbose=True):
    import bpy
    (MOCAP_DIR / "_cache").mkdir(exist_ok=True)
    names = names or [p.stem for p in sorted(MOCAP_DIR.glob("*.bvh"))]
    main = bpy.context.window.scene
    sc = bpy.data.scenes.get("mocap_src") or bpy.data.scenes.new("mocap_src")
    done = []
    for name in names:
        out = MOCAP_DIR / "_cache" / f"{name}.npz"
        if out.exists(): continue
        bpy.context.window.scene = sc
        for o in list(sc.objects): bpy.data.objects.remove(o, do_unlink=True)
        bpy.ops.import_anim.bvh(filepath=str(MOCAP_DIR / f"{name}.bvh"), frame_start=1, use_fps_scale=False,
                                rotate_mode="NATIVE", axis_forward="-Z", axis_up="Y")
        a = bpy.context.active_object
        f0, f1 = (int(v) for v in a.animation_data.action.frame_range)
        bones = [b for b in CMU_TO_MIXAMO if b in a.pose.bones]
        D, H = [], []
        R0 = None
        for f in range(f0, f1 + 1):
            sc.frame_set(f)
            W = a.matrix_world
            Rw = [np.array((W @ a.pose.bones[b].matrix).to_3x3().normalized()) for b in bones]
            if R0 is None:
                R0 = Rw
                lu = np.array(W @ a.pose.bones["LeftUpLeg"].head); ru = np.array(W @ a.pose.bones["RightUpLeg"].head)
                left = lu - ru; left[2] = 0; left /= np.linalg.norm(left)
                fwd = np.cross(left, [0, 0, 1.0]); facing0 = math.atan2(fwd[1], fwd[0])
            D.append([q_from_mat(r @ r0.T) for r, r0 in zip(Rw, R0)])
            H.append(np.array(W @ a.pose.bones["Hips"].head))
        np.savez(out, D=np.asarray(D, np.float32), hips=np.asarray(H, np.float32),
                 bones=np.array([CMU_TO_MIXAMO[b] for b in bones]), facing0=facing0)
        bpy.data.actions.remove(a.animation_data.action)
        for o in list(sc.objects): bpy.data.objects.remove(o, do_unlink=True)
        done.append(name)
    bpy.context.window.scene = main
    return done


# ------------------------------------------------------------------ scenario engine
LOCO = {"walk": ("walk_07_01", 1.0), "walk_slow": ("walk_slow_07_04", 1.0), "jog": ("jog_02_03", 1.0)}   # gaits
BLEND_S = 0.35


class Scenario:
    """steps: [{"action": "walk"|"jog"|label|clip, "target": [x, y] (opt), "face": "radar"|"path"|deg (opt),
                "play_s": seconds of the clip to use (opt), "from_s": start that many seconds into the clip (opt),
                "reverse": play the clip backwards from from_s (opt; e.g. the floor sit-down backwards = getting up),
                "hold_s": hold the clip's last frame that long afterwards, with idle micro-motion (opt),
                "label": activity label of the hold (opt, default "stand" / "sit" / "floor" from the hips height),
                "seg_label": activity label of the clip itself (opt, default the clip's label)}]
    The body is placed so that the clip frame it starts with is at the step position with the given heading; after the
    last segment the final pose is held (e.g. from_s = seated frame of a sit clip -> a seated operator).
    {"action": "gestures", "gestures": {...}}: hold the pose reached so far and play right-hand gesture takes towards the
    radar rig (avatar/gesture.py; needs `rig` = [(radar position, look_at)]).
    start: {"pos": [x, y], "heading_deg": h}.  Produces pose(t) -> (M[B,3,3] canonical-world, hips_world_disp)."""

    def __init__(self, spec, target_hip_h, radar_xy=(0.0, 0.0), rig=None):
        self.spec = spec; self.th = float(target_hip_h); self.radar_xy = np.array(radar_xy, float)
        self.rig = rig or [((float(radar_xy[0]), float(radar_xy[1]), 0.9), (float(radar_xy[0]) + 1.0, float(radar_xy[1]), 0.9))]
        self.segs = []; self.ground = {}
        pos = np.array(spec["start"]["pos"], float); head = math.radians(spec["start"].get("heading_deg", 180.0))
        t = 0.0
        for i_st, st in enumerate(spec["steps"]):
            act = st["action"]
            if act == "gestures":
                if not self.segs: raise ValueError("a gestures step needs a pose before it (e.g. a seated step)")
                from discosim.avatar.gesture import GestureTrack
                prev = self.segs[-1]
                gt = GestureTrack(st.get("gestures") or {}, self.rig, t, seed_offset=i_st, release=i_st < len(spec["steps"]) - 1,
                                  body_xy=self._eval(prev, prev["t1"])[1][:2], heading=head)
                self.segs.append({"kind": "hold", "clip": prev["clip"], "src": prev, "t_src": prev["t1"], "t0": t, "t1": gt.t1,
                                  "gest": gt, "end_pos": pos, "end_heading": head})
                t = gt.t1; continue
            if st.get("target") is not None:
                tgt = np.array(st["target"], float)
                if np.linalg.norm(tgt - pos) > 0.25:
                    gait = act if act in LOCO else st.get("gait", "walk")          # locomotion to the target
                    seg = self._loco(LOCO[gait][0], pos, tgt, t, head)
                    self.segs.append(seg); t = seg["t1"]; pos = tgt; head = seg["heading"]
            if act in LOCO:
                continue
            face = st.get("face", "keep")
            if face == "radar":
                head = yaw_of(self.radar_xy - pos)
            elif isinstance(face, (int, float)):
                head = math.radians(face)
            seg = self._clip(act, pos, head, t, st.get("play_s"), st.get("from_s"), bool(st.get("reverse", False)))
            if st.get("seg_label"): seg["label_override"] = st["seg_label"]
            self.segs.append(seg); t = seg["t1"]; pos = seg["end_pos"]; head = seg["end_heading"]
            if st.get("hold_s"):                                            # keep the end pose (idle micro-motion runs on it)
                self.segs.append({"kind": "still", "clip": seg["clip"], "src": seg, "t_src": seg["t1"], "t0": t, "t1": t + float(st["hold_s"]),
                                  "label": st.get("label"), "end_pos": pos, "end_heading": head})
                t += float(st["hold_s"])
        self.duration = t + spec.get("pad_end_s", 0.5)
        if not self.segs:
            raise ValueError("scenario has no motion")
        self.ground = {}          # clip name -> vertical correction [m], filled by Character.ground_scenario

    # ---- segment builders
    def _loco(self, name, p0, p1, t0, head_in):
        clip = MocapClip.get(name)
        f0, L = getattr(clip, "_cyc", None) or clip.find_cycle()
        clip._cyc = (f0, L)
        disp = clip.hips_c[f0 + L] - clip.hips_c[f0]
        sc = self.th / clip.hip_h0
        v = np.linalg.norm(disp[:2]) / (L / SRC_FPS) * sc
        move_yaw = yaw_of(disp)
        H = yaw_of(p1 - p0); dist = np.linalg.norm(p1 - p0)
        return {"kind": "loco", "clip": clip, "s": sc, "f0": f0, "L": L, "v": v, "move_yaw": move_yaw, "p0": p0, "dir": (p1 - p0) / dist,
                "t0": t0, "t1": t0 + dist / v, "heading": H, "heading_in": head_in}

    def _clip(self, name, pos, head, t0, play_s=None, from_s=None, reverse=False):
        clip = MocapClip.get(name)
        fs = 1 if from_s is None else int(np.clip(1 + from_s * SRC_FPS, 1, clip.n - 2))
        if reverse:
            if from_s is None: fs = clip.n - 1
            fe = 1 if play_s is None else max(1, int(fs - play_s * SRC_FPS))
        else:
            fe = clip.n - 1 if play_s is None else min(clip.n - 1, int(fs + play_s * SRC_FPS))
        Y = yaw_mat(head - clip.yaw[fs])
        sc = self.th / clip.hip_h0
        end = pos + (Y @ (clip.hips_c[fe] - clip.hips_c[fs]) * sc)[:2]
        return {"kind": "clip", "clip": clip, "s": sc, "fs": fs, "fe": fe, "pos": pos, "Y": Y, "t0": t0, "dir": -1 if reverse else 1,
                "t1": t0 + abs(fe - fs) / SRC_FPS, "end_pos": end, "end_heading": head + clip.yaw[fe] - clip.yaw[fs]}

    # ---- evaluation
    def _eval(self, seg, t):
        if seg["kind"] in ("hold", "still"):
            return self._eval(seg["src"], seg["t_src"])
        c = seg["clip"]
        if seg["kind"] == "loco":
            u = min(max(0.0, t - seg["t0"]), seg["t1"] - seg["t0"])      # freeze after arrival
            fr = seg["f0"] + (u * SRC_FPS) % seg["L"]
            Ms, h = c.frame(fr)
            lin = c.hips_c[seg["f0"]] + (fr - seg["f0"]) / seg["L"] * (c.hips_c[seg["f0"] + seg["L"]] - c.hips_c[seg["f0"]])
            resid = h - lin; resid[2] = h[2]
            # turn smoothly from the incoming heading over the first 0.6 s
            dh = (seg["heading"] - seg["heading_in"] + math.pi) % (2 * math.pi) - math.pi
            Hn = seg["heading_in"] + dh * min(1.0, u / 0.6) if u < 0.6 else seg["heading"]
            Y = yaw_mat(Hn - seg["move_yaw"])
            M = np.einsum("ij,bjk->bik", Y, Ms)
            root = np.r_[seg["p0"] + seg["dir"] * seg["v"] * min(u, seg["t1"] - seg["t0"]), 0.0] + Y @ (resid * seg["s"]) * np.array([1, 1, 0])
            return M, root, h[2] * seg["s"] + self.ground.get(c.name, 0.0)
        fr = seg["fs"] + seg.get("dir", 1) * (min(t, seg["t1"]) - seg["t0"]) * SRC_FPS
        Ms, h = c.frame(fr)
        Y = seg["Y"]
        M = np.einsum("ij,bjk->bik", Y, Ms)
        root = np.r_[seg["pos"], 0.0] + Y @ ((h - c.hips_c[seg["fs"]]) * seg["s"]) * np.array([1, 1, 0])
        gc = seg.get("ground_curve")                                  # per-frame floor contact (Avatar.ground_scenario)
        return M, root, h[2] * seg["s"] + (float(np.interp(fr, gc[0], gc[1])) if gc is not None else self.ground.get(c.name, 0.0))

    def pose(self, t):
        """-> dict bone -> 3x3 world delta (canonical), hips xy, hips dz (target units)."""
        k = 0
        for i, s in enumerate(self.segs):
            if t >= s["t0"]: k = i
        seg = self.segs[k]
        M, root, dz = self._eval(seg, t)
        if k > 0 and t - seg["t0"] < BLEND_S:                       # crossfade from previous segment
            u = (t - seg["t0"]) / BLEND_S; u = u * u * (3 - 2 * u)
            Mp, rp, dzp = self._eval(self.segs[k - 1], t)
            M = np.stack([q_to_mat(q_slerp(q_from_mat(a), q_from_mat(b), u)) for a, b in zip(Mp, M)])
            root = (1 - u) * rp + u * root; dz = (1 - u) * dzp + u * dz
        bones = seg["clip"].bones
        Md = {b: M[i] for i, b in enumerate(bones)}; xy = root[:2]
        if seg["kind"] == "hold" and t >= seg["t0"]:                  # seated operator: breathing + postural sway
            xy = seg["gest"].body_motion(min(t, seg["t1"]) if seg is not self.segs[-1] else t, Md, xy, seg["end_heading"])
        return Md, xy, dz

    SIT_LABELS = ("sit_stand", "sit_stretch", "stand_up")

    def props(self):
        """Chair under the first sitting clip: position = hips at the lowest point, facing = body facing."""
        idx = clip_index()
        for seg in self.segs:
            if seg["kind"] == "clip" and idx[seg["clip"].name]["label"] in self.SIT_LABELS:
                c = seg["clip"]
                lo, hi = sorted((seg["fs"], seg["fe"]))
                fr = lo + int(np.argmin(c.hips_c[lo:hi + 1, 2]))
                t = seg["t0"] + abs(fr - seg["fs"]) / SRC_FPS
                M, xy, dz = self.pose(t)
                hz = (self.th + dz) / max(self.th, 1e-6)
                if hz < 0.45 or hz > 0.8: continue          # sitting on the floor, or never seated (standing frame): no chair
                fwd = M["Hips"] @ np.array([1.0, 0, 0])
                yaw = yaw_of(fwd)
                back = -np.array([math.cos(yaw), math.sin(yaw)]) * 0.08
                return [{"name": "chair", "pos": (xy + back).tolist(), "yaw": yaw, "t": t, "hips_dz": float(dz)}]
        return []

    def frame_labels(self, n, rate=3.0):
        """Activity label per radar frame (last segment label holds after the end)."""
        labs = self.labels(); out = []
        for f in range(n):
            t = f / rate; cur = labs[0]["label"]
            for l in labs:
                if t >= l["t0"]: cur = l["label"]
            out.append(cur)
        return out

    IDLE_LABELS = ("idle", "stand", "standing", "look_around", "talk", "phone")

    def idle_mode(self, t):
        """-> (mode, weight) for the idle micro-motion (avatar/idle.py): after the last segment (held end pose: sit /
        floor / stand from the hips height) and in idle-type clips; locomotion and other clips -> ("move", 0)."""
        seg = next((s for s in self.segs if s["t0"] <= t < s["t1"]), None)
        if seg is None and self.segs and t >= self.segs[-1]["t1"]:
            s = self.segs[-1]
            if s["kind"] == "hold": return None, 0.0                       # gesture operator: own body motion
            if s["kind"] == "still": return self.idle_mode(s["t1"] - 1e-6)
            _, _, dz = self.pose(s["t1"]); hz = (self.th + dz) / max(self.th, 1e-6)          # dz: hips offset from standing
            mode = "floor" if hz < 0.45 else "sit" if hz < 0.8 else "stand"
            u = min(max((t - s["t1"] - 0.2) / 1.0, 0.0), 1.0); return mode, u * u * (3 - 2 * u)
        if seg is None: return "move", 0.0
        if seg["kind"] == "hold": return None, 0.0
        if seg["kind"] == "still":                                         # held end pose: idle micro-motion ramps in
            _, _, dz = self.pose(seg["t_src"]); hz = (self.th + dz) / max(self.th, 1e-6)
            mode = "floor" if hz < 0.45 else "sit" if hz < 0.8 else "stand"
            u = min(max((t - seg["t0"] - 0.2) / 1.0, 0.0), 1.0); return mode, u * u * (3 - 2 * u)
        if seg["kind"] == "clip" and clip_index().get(seg["clip"].name, {}).get("label") in self.IDLE_LABELS: return "stand", 1.0
        return "move", 0.0

    def hand(self, t):
        """Right-hand gesture target at time t (avatar/gesture.py) or None."""
        for i, s in enumerate(self.segs):
            if s["kind"] == "hold" and s["t0"] <= t and (t < s["t1"] or i == len(self.segs) - 1):
                return s["gest"].hand(min(t, s["t1"]))                 # the last step's hand stays on the table
        return None

    def path_points(self, dt=0.1):
        return np.array([self.pose(t)[1] for t in np.arange(0, self.duration, dt)])

    def labels(self):
        out = []
        for s in self.segs:
            if s["kind"] == "still":
                _, _, dz = self.pose(s["t_src"]); hz = (self.th + dz) / max(self.th, 1e-6)
                out.append({"t0": round(s["t0"], 2), "t1": round(s["t1"], 2), "clip": s["clip"].name,
                            "label": s.get("label") or ("sit_floor" if hz < 0.45 else "sit" if hz < 0.8 else "stand")})
            else: out += s["gest"].labels() if s["kind"] == "hold" else self._seg_labels([s])
        return out

    def _seg_labels(self, segs):
        return [{"t0": round(s["t0"], 2), "t1": round(s["t1"], 2),
                 "label": s.get("label_override") or (clip_index()[s["clip"].name]["label"] if s["kind"] == "loco" and s["clip"].name in clip_index() else
                           "walk" if s["kind"] == "loco" and "walk" in s["clip"].name else
                           "jog" if s["kind"] == "loco" else clip_index()[s["clip"].name]["label"]),
                 "clip": s["clip"].name} for s in segs]
