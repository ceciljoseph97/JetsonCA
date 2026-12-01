"""Simulated multimodal HAR data set: activities x characters (male / female) x repeats, every take recorded with one
system clock (sync) and with every sensor on its own clock (async). All modalities: 2 x BGT60TR13C radar (range-Doppler
rd32 + raw IF), RGB, depth, thermal, ground truth (pose, boxes, per-frame activity labels). Resumable.

    python -m discosim.tools.har_clips --check --out <dir>                 # verify motions first: sheets + numbers, no data
    python -m discosim.tools.har_clips --out <dir> --reps 2                # generate
        [--activities walk_slow,walk_fast,sit_floor,stand_up,wave,exercise,stand_idle] [--characters all|<names>]
        [--clocks sync,async] [--duration 12] [--camera-fps 6] [--modalities rgb,depth,thermal] [--hdf5] [--list]
        [--scenes raum241,lab_room] [--no-vary | --rig-jitter 1.0 --occluder-p 0.35]
        [--only-characters a,b --only-scenes lab_room]   # a subset of the full plan, same scenes and seeds (regenerate a test cell)

Layout (Crossattention dataset.py / data/walking contract): <out>/<clock>/<activity>/<character>@<scene>/{radar,radar1,
radar2,raw_radar1,raw_radar2,camera,depth,thermal,labels,gt,meta,bundle}/NN.npy|json, NN = repeat. The character name before
the @ = person-disjoint splits; the scene after it = room-disjoint tests. Scenes (--scenes): raum241 = configs/
simulation_config.yaml (Raum 241 sample, sensor desk at the partition wall), lab_room = configs/lab_room.yaml (AI-DISCO lab
room, other rig), har_room_a / har_room_b = variety rooms with the lab-room rig (tools/make_har_rooms.py: other size,
textures, furniture, light); each (character, repeat) gets the next scene, so with 2 repeats every person is in 2 rooms. The person
acts 2.0-4.2 m in front of the sensors within +- 22 deg, facing the sensors (+- 25 deg) for the in-place activities.
Variation per take (--no-vary: off): the whole sensor rig (radars + camera) moved by up to +- 0.35 m sideways, +- 0.15 m in
height, +- 12 deg yaw and +- 0.15 m look-at height (--rig-jitter scales it); with probability --occluder-p a box (0.5-1.0 m
wide, 0.45-0.95 m high) stands between the sensors and the person, partly hiding them (radar occlusion + camera). Both are
logged in meta.har.

Activities (CMU mocap, avatar/motion.py; idle micro-motion of avatar/idle.py on every held pose):
  walk_slow   slow walk (walk_slow_07_04) through random waypoints in front of the sensors
  walk_fast   normal-to-brisk walk (walk_07_01)
  sit_floor   sits down on the floor and stretches (sit_stretch_114_16, 0-8.8 s), then stays seated
  stand_up    seated on the floor, gets up (the floor sit-down played backwards), then stands
  wave        waves (wave_113_27 / wave_111_37), twice, then stands
  exercise    jumping jacks / side twists / squats (exercise_13_30, random start in the first 9 s)
  stand_idle  stands facing the sensors: breathing, sway, weight shifts, looking around only
Sync: every sensor on the system clock (radars at their frame rate, optical at --camera-fps, same instants where the
rates allow). Async: realistic transport and own clocks (BGT60 USB radars, radar2 not locked to radar1, USB webcam,
depth triggered with RGB, thermal core at 8.7 Hz), core/timing.py; meta.timing keeps the true and host time stamps."""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np

ACTIVITIES = ["walk_slow", "walk_fast", "sit_floor", "stand_up", "wave", "exercise", "stand_idle"]
STAND = "sit_stand_143_18"                  # standing frame = first frame of the sit-down clip (as avatar/teleop.py)
FLOOR = ("sit_stretch_114_16", 2.6, 8.8)    # floor sit-down + stretch: walks 1.3 m until 2.6 s (cut), sits 3-6 s, seated from 8.8 s
WAVES = ("wave_113_27", "wave_111_37")
EXERCISE = ("exercise_13_30", 9.0)          # clip, latest start (s): jumping jacks, side twists, squats
SYNC_TIMING = {"global_sync": True, "profile": "ideal"}
ASYNC_SENSORS = {"radar1": {"preset": "bgt60_usb"}, "radar2": {"preset": "bgt60_usb", "trigger": False},
                 "camera_rgb": {"preset": "webcam_usb"}, "depth": {"trigger": True}, "thermal": {"preset": "thermal_lepton"}}


def gender(name):
    n = name.lower()
    return "female" if "female" in n or "woman" in n or "women" in n else "male"


def characters(spec="all"):
    """balanced male / female order (alternating), visible registry characters"""
    from discosim.avatar import characters as chs
    names = [c["name"] for c in chs.available()] if spec == "all" else spec.split(",")
    f = [n for n in names if gender(n) == "female"]; m = [n for n in names if gender(n) == "male"]
    out = []
    for i in range(max(len(f), len(m))):
        out += ([m[i]] if i < len(m) else []) + ([f[i]] if i < len(f) else [])
    return out


def seed_of(act, char, rep, seed0=0):
    import zlib
    return (zlib.crc32(f"{act}|{char}|{rep}|{seed0}".encode()) % 2_000_000) + 1


# ------------------------------------------------------------------ where the person acts
class Stage:
    """Free floor in front of the sensors: 2.0-4.2 m from radar1 along its view, +- 22 deg, clear of furniture
    (verified sheets: at 1.4 m a standing person is cut by the frame, at > 28 deg walks leave the view)"""
    def __init__(self, eng, r_min=2.0, r_max=4.2, half_deg=22.0, margin=0.45):
        from discosim.scenarios import random_walk as rw
        self.rw = rw; self.env = eng.env; self.obs = rw.obstacles(eng.env, margin)
        r = eng.cfg.radars[0]; self.o = np.array(r.position[:2], float)
        d = np.array(r.look_at[:2], float) - self.o; self.yaw0 = math.atan2(d[1], d[0])
        self.r_min, self.r_max, self.half = r_min, r_max, math.radians(half_deg)

    def free(self, p):
        return not self.rw.blocked(p, self.obs)[0] and bool(self.env.on_floor(np.atleast_2d(p), 0.3)[0])

    def sample(self, rng, tries=400, r_max=None, r_min=None):
        for _ in range(tries):
            r = rng.uniform(r_min or self.r_min, r_max or self.r_max); a = self.yaw0 + rng.uniform(-self.half, self.half)
            p = self.o + r * np.array([math.cos(a), math.sin(a)])
            if self.free(p): return p
        raise RuntimeError("no free floor in front of the sensors (move furniture or the sensors)")

    def face(self, p, rng, jitter_deg=25.0):
        """heading (deg) from p towards the sensors, +- jitter"""
        v = self.o - p; return math.degrees(math.atan2(v[1], v[0])) + float(rng.uniform(-jitter_deg, jitter_deg))

    def path(self, rng, length_m, min_leg=1.0):
        """waypoints for a walk of about length_m (straight legs clear of furniture)"""
        for _ in range(20):                                                # a start that can reach somewhere
            pts = [self.sample(rng)]; total = 0.0; fails = 0
            while total < length_m and len(pts) < 60:
                q = self.sample(rng); L = float(np.linalg.norm(q - pts[-1]))
                if L >= min_leg and self.rw.path_free(pts[-1], q, self.obs):
                    pts.append(q); total += L; fails = 0; continue
                fails += 1
                if fails >= 80:                                             # boxed in: walk back along the last leg
                    if len(pts) < 2: break
                    pts.append(pts[-2].copy()); total += float(np.linalg.norm(pts[-1] - pts[-2])); fails = 0
            if len(pts) >= 2 and total >= length_m: return pts
        raise RuntimeError("no walkable path in front of the sensors (furniture / occluders too dense)")


def activity_spec(act, rng, stage, dur):
    """-> scenario spec (avatar/motion.Scenario) for one take of `act`, at least `dur` seconds long"""
    r2 = lambda p: [round(float(p[0]), 3), round(float(p[1]), 3)]
    if act in ("walk_slow", "walk_fast"):
        gait = "walk_slow" if act == "walk_slow" else "walk"; v = 0.75 if gait == "walk_slow" else 1.35
        pts = stage.path(rng, v * dur * 1.3 + 1.0)
        h = math.degrees(math.atan2(*(pts[1] - pts[0])[::-1]))
        return {"name": act, "start": {"pos": r2(pts[0]), "heading_deg": round(h, 1)},
                "steps": [{"action": gait, "target": r2(p)} for p in pts[1:]], "pad_end_s": 0.5}
    floor = act in ("sit_floor", "stand_up")                          # seated on the floor: far enough for the camera to see it
    p = stage.sample(rng, r_min=2.8 if floor else None) if floor else stage.sample(rng); f = round(stage.face(p, rng), 1)
    start = {"pos": r2(p), "heading_deg": f}
    if act == "sit_floor":
        lead = float(rng.uniform(0.5, 2.0)); sit = FLOOR[2] - FLOOR[1]        # stands a moment, sits down, stays seated
        steps = [{"action": STAND, "face": f, "play_s": 0.02, "hold_s": lead, "label": "stand"},
                 {"action": FLOOR[0], "face": f, "from_s": FLOOR[1], "play_s": sit, "hold_s": max(0.5, dur - lead - sit),
                  "label": "sit_floor", "seg_label": "sit_floor"}]
    elif act == "stand_up":
        lead = float(rng.uniform(1.0, 3.0)); up = FLOOR[2] - FLOOR[1] - 0.2    # seated a moment, gets up (no walk), stands
        steps = [{"action": FLOOR[0], "face": f, "from_s": FLOOR[2], "play_s": 0.02, "hold_s": lead, "label": "sit_floor", "seg_label": "sit_floor"},
                 {"action": FLOOR[0], "from_s": FLOOR[2], "play_s": up, "reverse": True, "seg_label": "stand_up",
                  "hold_s": max(0.5, dur - lead - up), "label": "stand"}]
    elif act == "wave":                                                  # the clips wave for 1-2.5 s: repeat with short pauses
        steps, t = [], 0.0
        while t < dur:
            w = str(rng.choice(WAVES)); pause = float(rng.uniform(0.0, 0.4))           # short: long pauses look like stand_idle
            steps.append({"action": w, "face": f, "hold_s": pause, "label": "wave"}); t += (3.0 if w == WAVES[0] else 2.7) + pause
    elif act == "exercise":
        s0 = float(rng.uniform(0.0, EXERCISE[1]))
        steps = [{"action": EXERCISE[0], "face": f, "from_s": round(s0, 2), "play_s": dur + 0.5}]
    elif act == "stand_idle":
        steps = [{"action": STAND, "face": f, "play_s": 0.02, "hold_s": dur + 0.5, "label": "stand_idle", "seg_label": "stand_idle"}]
    else:
        raise ValueError(f"unknown activity {act}; have {ACTIVITIES}")
    return {"name": act, "start": start, "steps": steps, "pad_end_s": 0.5}


# ------------------------------------------------------------------ scenes, rig pose, occluders
SCENES = {"raum241": "simulation_config.yaml", "lab_room": "lab_room.yaml",      # name -> configs/<file> (or a config path)
          "har_room_a": "har_room_a.yaml", "har_room_b": "har_room_b.yaml"}      # variety rooms (tools/make_har_rooms.py)


def scene_config(name):
    from discosim import CONFIGS
    return CONFIGS / SCENES[name] if name in SCENES else Path(name)


class Rig:
    """the scene's sensor rig (all radars + camera) and per-take jitter of it as one rigid body"""
    def __init__(self, eng):
        c = eng.cfg.camera
        self.base = [(list(r.position), list(r.look_at)) for r in eng.cfg.radars] + [(list(c.position), list(c.look_at))]
        P = np.array([p for p, _ in self.base], float); self.c = P[:, :2].mean(0)
        f = np.array(self.base[0][1][:2], float) - np.array(self.base[0][0][:2], float); self.f = f / max(np.linalg.norm(f), 1e-9)
        self.L = np.array([-self.f[1], self.f[0]])

    def _set(self, eng, poses):
        for r, (p, la) in zip(eng.cfg.radars, poses): r.position = [float(x) for x in p]; r.look_at = [float(x) for x in la]
        p, la = poses[-1]; eng.cfg.camera.position = [float(x) for x in p]; eng.cfg.camera.look_at = [float(x) for x in la]
        eng.rebuild_radars()

    def apply(self, eng, rng, amount=1.0):
        yaw = math.radians(rng.uniform(-12, 12) * amount); lat = rng.uniform(-0.35, 0.35) * amount
        dz = rng.uniform(-0.15, 0.15) * amount; dpitch = rng.uniform(-0.15, 0.15) * amount
        cy, sy = math.cos(yaw), math.sin(yaw); R = np.array([[cy, -sy], [sy, cy]])
        mv = lambda q: (self.c + R @ (np.array(q[:2], float) - self.c) + lat * self.L).tolist()
        poses = [(mv(p) + [p[2] + dz], mv(la) + [la[2] + dz + dpitch]) for p, la in self.base]
        self._set(eng, poses)
        return {"yaw_deg": round(math.degrees(yaw), 2), "lateral_m": round(lat, 3), "dz_m": round(dz, 3), "look_dz_m": round(dpitch, 3)}

    def reset(self, eng): self._set(eng, self.base)


def add_occluder(eng, base_spec, stage, rng, person_xy):
    """a box between radar1 and the person, clear of the person's path and of furniture -> description or None"""
    import copy
    from discosim.env import editing
    o = np.array(eng.cfg.radars[0].position[:2], float); P = np.atleast_2d(person_xy); q = P[len(P) // 2]
    d = q - o; n = np.linalg.norm(d)
    if n < 1.5: return None
    perp = np.array([-d[1], d[0]]) / n
    for _ in range(40):
        w, dp, h = rng.uniform(0.5, 1.0), rng.uniform(0.3, 0.5), rng.uniform(0.45, 0.95)
        c = o + d * rng.uniform(0.35, 0.65) + perp * rng.uniform(-0.35, 0.35)
        if np.linalg.norm(c - o) < 0.8 or np.min(np.linalg.norm(P - c, axis=1)) < max(w, dp) / 2 + 0.35: continue
        if not stage.free(c): continue
        spec = copy.deepcopy(base_spec); editing.add_box(spec, [float(c[0]), float(c[1])], (float(w), float(dp), float(h)), name="har_occluder")
        eng.set_environment(spec)
        return {"center": [round(float(c[0]), 3), round(float(c[1]), 3)], "size": [round(float(w), 2), round(float(dp), 2), round(float(h), 2)]}
    return None


def vary_take(eng, scene_state, stage, spec_rng, a):
    """rig jitter + optional occluder for the scenario already set -> meta dict (call undo_take afterwards)"""
    if not a.vary: return {"rig": None, "occluder": None}
    rig = scene_state["rig"].apply(eng, spec_rng, a.rig_jitter); occ = None
    if spec_rng.random() < a.occluder_p:
        occ = add_occluder(eng, scene_state["spec"], stage, spec_rng, eng.source.path_points(0.2))
    return {"rig": rig, "occluder": occ}


def undo_take(eng, scene_state, v):
    if v.get("occluder"): eng.set_environment(scene_state["spec"])
    if v.get("rig"): scene_state["rig"].reset(eng)


# ------------------------------------------------------------------ engine
def make_engine(config=None, camera_fps=6.0, radar_preset=""):
    from discosim import CONFIGS
    from discosim.core.config import SimConfig
    from discosim.engine import SimEngine
    cfg = SimConfig.load(scene_config(config) if config else CONFIGS / "simulation_config.yaml")
    cfg.camera.fps = float(camera_fps)
    if radar_preset:
        from discosim.core import registry
        cfg.radars = [registry.make(radar_preset, name=r.name, position=r.position, look_at=r.look_at) for r in cfg.radars]
    return SimEngine(cfg)


def scene_engines(a):
    """one engine per scene (its own environment and rig) -> {scene: {"eng", "stage", "rig", "spec"}}, built on first use"""
    import copy
    cache = {}
    def get(scene):
        if scene not in cache:
            eng = make_engine(a.config or scene, a.camera_fps, a.radar_preset)
            cache[scene] = {"eng": eng, "stage": Stage(eng), "rig": Rig(eng), "spec": copy.deepcopy(eng.env.spec), "char": None}
        return cache[scene]
    return get


def timing(clock, seed):
    return dict(SYNC_TIMING) if clock == "sync" else {"profile": "realistic", "seed": int(seed), "sensors": json.loads(json.dumps(ASYNC_SENSORS))}


# ------------------------------------------------------------------ verification
def check_take(eng, act, dur, n_img=6, mods=("rgb", "depth", "thermal")):
    """numbers + frames for one take (scenario already set): the activity must be visible and physically plausible"""
    from discosim.sensors.projection import project_bbox
    from discosim.scenarios.random_walk import check_trajectory
    src = eng.source; av = eng.avatar; T = np.arange(0.0, min(dur, eng.duration), 1 / 15)
    feet = [av.index[b] for b in ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase") if b in av.index]
    hips = av.index["Hips"]; fz, hz, vis, idle, speed = [], [], [], [], []
    prev = None
    for t in T:
        _, p = av.pose_source(src, float(t)); fz.append(float(p[feet, 2].min())); hz.append(float(p[hips, 2]))
        if prev is not None: speed.append(float(np.linalg.norm((p[hips, :2] - prev)) * 15))
        prev = p[hips, :2].copy()
        v = eng.body(float(t))[0]; _, vv = project_bbox(v, eng.cfg.camera); vis.append(float(vv))
        mode, w = src.idle_mode(float(t)) if hasattr(src, "idle_mode") else (None, 0.0); idle.append(float(w))
    chk = check_trajectory(eng) if act in ("walk_slow", "walk_fast") else {"in_obstacle": 0}
    labs = [l["label"] for l in src.labels()]
    out = {"activity": act, "duration_s": round(float(eng.duration), 2), "labels": labs,
           "feet_min_z_m": round(min(fz), 3), "feet_z_p05_m": round(float(np.percentile(fz, 5)), 3),
           "hips_z_range_m": [round(min(hz), 3), round(max(hz), 3)], "pelvis_speed_mean_m_s": round(float(np.mean(speed)), 2) if speed else 0.0,
           "visible_mean": round(float(np.mean(vis)), 2), "visible_min": round(float(np.min(vis)), 2),
           "idle_weight_mean": round(float(np.mean(idle)), 2), "in_obstacle": int(chk.get("in_obstacle", 0)), "props": [p["name"] for p in eng.props]}
    issues = []
    if out["feet_min_z_m"] < -0.04: issues.append("feet below the floor")
    if act not in ("sit_floor", "stand_up", "exercise") and out["feet_z_p05_m"] > 0.06: issues.append("feet off the floor (floating)")
    if out["visible_min"] < 0.5: issues.append("person partly out of the camera view")
    if out["in_obstacle"]: issues.append("walks through furniture")
    if act in ("sit_floor", "stand_up") and min(hz) > 0.5: issues.append("never low enough for floor sitting")
    if act == "stand_idle" and out["idle_weight_mean"] < 0.5: issues.append("idle micro-motion not running")
    if act in ("sit_floor", "stand_up") and out["props"]: issues.append("a chair prop under a floor sit")
    out["issues"] = issues
    frames = []
    for t in np.linspace(0.3, min(dur, eng.duration) - 0.3, n_img):
        v = eng.body(float(t))[0]; frames.append({m: np.asarray(eng.render_camera(verts=v, kind=m)) for m in mods})
    return out, frames


def _tile(img, kind, w=200):
    from PIL import Image
    a = np.asarray(img)
    if kind == "rgb": im = Image.fromarray(a.astype(np.uint8))
    else:
        x = a.astype(np.float32); x = np.where(np.isfinite(x), x, np.nan)
        lo, hi = np.nanpercentile(x, 2), np.nanpercentile(x, 98); x = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)
        x = np.nan_to_num(1 - x if kind == "depth" else x)
        im = Image.fromarray((np.stack([x, x ** 2, (1 - x) * (kind == "depth")], -1) * 255).astype(np.uint8))
    return im.resize((w, int(w * im.height / im.width)))


def sheet(rows, path, title):
    """rows: [(label, frames)] -> one PNG: per row the RGB frames over time, then depth and thermal of the middle frame"""
    from PIL import Image, ImageDraw
    tiles = [[_tile(f["rgb"], "rgb") for f in fr] + [_tile(fr[len(fr) // 2][k], k) for k in ("depth", "thermal") if k in fr[0]] for _, fr in rows]
    w = max(sum(t.width for t in r) for r in tiles) + 170; h = sum(max(t.height for t in r) for r in tiles) + 30
    S = Image.new("RGB", (w, h), "white"); d = ImageDraw.Draw(S); d.text((6, 6), title, fill="black"); y = 30
    for (lab, _), r in zip(rows, tiles):
        d.text((6, y + 6), lab[:26], fill="black"); x = 170
        for t in r: S.paste(t, (x, y)); x += t.width
        y += max(t.height for t in r)
    S.save(path)


def run_check(a):
    out = Path(a.out) / "check"; out.mkdir(parents=True, exist_ok=True)
    chars = a.characters.split(",") if a.characters != "all" else None
    if chars is None:
        allc = characters("all"); m = [c for c in allc if gender(c) == "male"][:2]; f = [c for c in allc if gender(c) == "female"][:2]
        chars = [x for pair in zip(m, f) for x in pair]
    get = scene_engines(a); scenes = a.scenes.split(","); acts = a.activities.split(","); report = []; k = 0
    n = len(chars) * len(acts) * len(scenes); print(f"{n} takes selected, {n} to do (check)", flush=True)
    rows = {act: [] for act in acts}
    for si, scene in enumerate(scenes):
        S = get(scene); eng, stage = S["eng"], S["stage"]
        for c in chars:
            if S["char"] != c: eng.set_character(c); S["char"] = c
            for act in acts:
                sd = seed_of(act, c, si, a.seed0); rng = np.random.default_rng(sd)
                spec = activity_spec(act, rng, stage, a.duration); eng.set_scenario(spec); v = vary_take(eng, S, stage, rng, a)
                try:
                    r, frames = check_take(eng, act, a.duration)
                finally:
                    undo_take(eng, S, v)
                r.update(character=c, gender=gender(c), seed=sd, scene=scene, variation=v); report.append(r)
                rows[act].append((f"{c} ({gender(c)[0]}) @{scene}" + (" +box" if v.get("occluder") else ""), frames)); k += 1
                print(f"{k}/{n} {act:10s} {c:24s} @{scene:8s} {r['duration_s']:5.1f} s  feet min {r['feet_min_z_m']:+.3f} m  hips {r['hips_z_range_m']}  "
                      f"visible {r['visible_min']:.2f}-{r['visible_mean']:.2f}  idle {r['idle_weight_mean']:.2f}  rig {v.get('rig')}  box {bool(v.get('occluder'))}  "
                      f"labels {'/'.join(dict.fromkeys(r['labels']))}  {'OK' if not r['issues'] else 'ISSUES: ' + '; '.join(r['issues'])}", flush=True)
    for act in acts: sheet(rows[act], out / f"{act}.png", f"{act}: RGB over the take, then depth and thermal (middle frame)")
    (out / "check.json").write_text(json.dumps(report, indent=1, default=float))
    bad = [r for r in report if r["issues"]]
    print(f"check: {len(report)} takes, {len(bad)} with issues; sheets in {out} (one PNG per activity)")


# ------------------------------------------------------------------ generation
def estimate(n_takes, clocks, dur, fps, mods):
    mb = 0.15 * ("rgb" in mods) + 0.10 * ("depth" in mods) + 0.04 * ("thermal" in mods)       # MB per optical frame (224 / 160 px)
    return n_takes * len(clocks) * (dur * fps * mb + 1.5)


def plan_takes(a, chars, acts):
    """[(character, repeat, activity, scene)] character-major; each (character, repeat) gets the next scene"""
    scenes = a.scenes.split(",")
    return [(c, r, act, scenes[(ci + r) % len(scenes)]) for ci, c in enumerate(chars) for r in range(a.reps) for act in acts]


def run_generate(a):
    acts = a.activities.split(","); clocks = a.clocks.split(","); mods = [m for m in a.modalities.split(",") if m and m != "none"]
    chars = characters(a.characters); out = Path(a.out)
    plan = plan_takes(a, chars, acts)
    if a.only_characters or a.only_scenes:           # subset of the FULL plan: every take keeps its scene and seed (e.g. a test set)
        oc = set(a.only_characters.split(",")) if a.only_characters else None; os_ = set(a.only_scenes.split(",")) if a.only_scenes else None
        unknown = sorted((oc or set()) - set(chars))
        if unknown: raise SystemExit(f"--only-characters not in the character list: {unknown}")
        plan = [p for p in plan if (oc is None or p[0] in oc) and (os_ is None or p[3] in os_)]
    si, sn = (int(x) for x in a.shard.split("/"))
    if sn > 1: plan = [p for k, p in enumerate(plan) if (k // len(acts)) % sn == si]   # whole (character, repeat) blocks per process
    folder = lambda ck, act, c, sc: out / ck / act / f"{c}@{sc}"
    done = lambda c, r, act, sc: all((folder(ck, act, c, sc) / "meta" / f"{r:02d}.json").exists() for ck in clocks)
    todo = [p for p in plan if not done(*p)]
    nf = sum(gender(c) == "female" for c in chars)
    print(f"HAR set: {len(acts)} activities x {len(chars)} characters ({nf} female, {len(chars) - nf} male) x {a.reps} repeats = {len(plan)} takes, "
          f"scenes {a.scenes}, variation {'on (rig jitter %.1f, occluder p %.2f)' % (a.rig_jitter, a.occluder_p) if a.vary else 'off'}, "
          f"clocks {clocks}, {a.duration:g} s, optical {mods} at {a.camera_fps:g} Hz; to do {len(todo)}; "
          f"about {estimate(len(todo), clocks, a.duration, a.camera_fps, mods) / 1024:.1f} GB -> {out}", flush=True)
    print(f"{len(plan)} takes selected, {len(todo)} to do (shard {a.shard})", flush=True)
    if a.list:
        for c, r, act, sc in plan: print(f"  {act:10s} {c:24s} @{sc:8s} rep {r}  seed {seed_of(act, c, r, a.seed0)}  {'done' if done(c, r, act, sc) else ''}")
        return
    get = scene_engines(a); t_all = time.time()
    log = out / "takes.csv"; out.mkdir(parents=True, exist_ok=True)
    if not log.exists(): log.write_text("time,activity,character,gender,scene,rep,seed,clock,occluder,seconds,duration_s\n")
    for i, (c, r, act, sc) in enumerate(todo):
        S = get(sc); eng, stage = S["eng"], S["stage"]
        if S["char"] != c: eng.set_character(c); S["char"] = c
        sd = seed_of(act, c, r, a.seed0); rng = np.random.default_rng(sd)
        spec = activity_spec(act, rng, stage, a.duration); eng.set_scenario(spec); v = vary_take(eng, S, stage, rng, a)
        try:
            for ck in clocks:
                d = folder(ck, act, c, sc)
                if (d / "meta" / f"{r:02d}.json").exists(): continue
                t0 = time.time(); eng.cfg.timing = timing(ck, sd); eng.seed = sd % 1000; eng.rebuild_radars()
                eng.record(d, r, duration=a.duration, label=act, camera=bool(mods), modalities=mods, hdf5=a.hdf5, bundle=a.bundle)
                m = json.loads((d / "meta" / f"{r:02d}.json").read_text())
                m["har"] = {"activity": act, "character": c, "gender": gender(c), "scene": sc, "repeat": r, "seed": sd, "clock": ck,
                            "variation": v, "tool": "discosim.tools.har_clips"}
                (d / "meta" / f"{r:02d}.json").write_text(json.dumps(m, indent=1, default=float))
                with open(log, "a") as fh:
                    fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{act},{c},{gender(c)},{sc},{r},{sd},{ck},{int(bool(v.get('occluder')))},{time.time() - t0:.1f},{a.duration}\n")
        finally:
            undo_take(eng, S, v)
        el = time.time() - t_all
        print(f"{i + 1}/{len(todo)} {act:10s} {c:24s} @{sc:8s} rep {r}{' +box' if v.get('occluder') else ''}  ({el / (i + 1):.0f} s per take, "
              f"about {el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min left)", flush=True)
    print(f"done: {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="outputs/har_sim"); ap.add_argument("--config", default=None)
    ap.add_argument("--activities", default=",".join(ACTIVITIES)); ap.add_argument("--characters", default="all")
    ap.add_argument("--reps", type=int, default=2); ap.add_argument("--clocks", default="sync,async")
    ap.add_argument("--duration", type=float, default=12.0, help="seconds per take (HAR window 30 radar frames = 10 s at 3 Hz)")
    ap.add_argument("--camera-fps", type=float, default=6.0, help="RGB / depth rate (the HAR model takes one optical frame per radar step)")
    ap.add_argument("--modalities", default="rgb,depth,thermal"); ap.add_argument("--radar-preset", default="", help="e.g. bgt60tr13c_balanced (5 Hz)")
    ap.add_argument("--hdf5", action="store_true", help="also write h5/clip_NN.h5"); ap.add_argument("--no-bundle", dest="bundle", action="store_false")
    ap.add_argument("--seed0", type=int, default=0); ap.add_argument("--list", action="store_true")
    ap.add_argument("--scenes", default="raum241,lab_room", help="rooms + sensor rigs: " + ", ".join(SCENES) + " (or config paths)")
    ap.add_argument("--no-vary", dest="vary", action="store_false", help="no rig jitter, no occluders")
    ap.add_argument("--rig-jitter", type=float, default=1.0, help="scale of the per-take rig movement (1 = +-0.35 m, +-12 deg, +-0.15 m)")
    ap.add_argument("--occluder-p", type=float, default=0.35, help="probability of a box between the sensors and the person")
    ap.add_argument("--only-characters", default="", help="take only these characters from the full plan (scene / seed unchanged)")
    ap.add_argument("--only-scenes", default="", help="take only the takes in these scenes from the full plan (e.g. lab_room)")
    ap.add_argument("--shard", default="0/1", help="i/n: this process takes every n-th (character, repeat) block (parallel runs)")
    ap.add_argument("--check", action="store_true", help="verify the motions (2 male + 2 female characters): numbers + one sheet per activity")
    a = ap.parse_args(argv)
    run_check(a) if a.check else run_generate(a)


if __name__ == "__main__":
    main()
