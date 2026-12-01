"""Simulation core: avatar + motion source (mocap Scenario, walker or keyboard drive) + N radars (fast model) + DSP.

Two ways to drive it:
  continuous  body(t), radar_frame(name, t), render_camera(t), state_at(t) - any sim time (GUI timeline scrub)
  discrete    reset(seed) -> WorldState; step(actions=None, dt=None) -> WorldState; observe(sensor_ids) -> products
              (the sim contract for capture / RL: step advances the engine clock self.t; actions steer actors)
Offline: record() simulates a synchronized clip on one sim clock (radars at their own rates, cameras, sensor timing)
and io/recorder.py writes it (data/walking layout + HDF5); export_sionna() runs the Sionna RT path on the same motion."""
from __future__ import annotations
import json, math, sys, subprocess, time
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from discosim import ROOT as SIM, SCRATCH, resolve
from discosim.avatar import motion as mocap, walker
from discosim.core.config import SimConfig, RadarConfig
from discosim.avatar.skinned import Avatar
from discosim.avatar import characters
from discosim.sensors.radar.fast import FastRadar
from discosim.sensors.radar.dsp import RadarDSP
from discosim.env.environment import Environment
from discosim.core import features

PY_ENV = sys.executable

GT_SCHEMA = 1           # ground-truth fields written with every recording / WorldState (docs/ARCHITECTURE.md, "Products")


@dataclass
class WorldState:
    """Discrete-time snapshot (reset / step): sim time, episode seed, step count and one entry per actor.
    actors: [{track_id, class, pose: {pelvis_xyz, yaw_rad}, bbox3d: [min xyz, max xyz], label}] (single human for now)."""
    t: float
    seed: int
    step: int
    actors: list

    def to_dict(self):
        return {"t": self.t, "seed": self.seed, "step": self.step, "actors": self.actors, "gt_schema": GT_SCHEMA}


class SimEngine:
    def __init__(self, cfg: SimConfig | None = None):
        self.cfg = cfg or SimConfig()
        self.avatar = Avatar(characters.path_of(self.cfg.character_glb), self.cfg.character_height_m)
        self.set_idle_motion(self.cfg.idle_motion)
        self.env = Environment.load(self.cfg.environment)
        self.static_facets = self.env.radar_facets()
        self.room = self.env.footprint()
        self.source = walker.Walker()
        self.props = []
        self._camera = None
        self._renderers = {}
        self.footlock = None
        self.t = 0.0; self.seed = 0; self.n_steps = 0             # discrete clock (reset / step)
        self.rebuild_radars()

    # ---------------------------------------------------------------- optical sensors (lazy, need pyvista)
    def renderer(self, kind="rgb"):
        features.require("render", f"{kind} render")
        if kind == "rgb":
            return self.camera()
        if kind == "rgb_fast":                     # cheap RGB for model inputs (no SSAO / supersampling)
            if kind not in self._renderers:
                from dataclasses import replace
                from discosim.sensors.render import CameraRenderer
                self._renderers[kind] = CameraRenderer(self.env, self.avatar, replace(self.cfg.camera, width=112, height=112),
                                                       SCRATCH, ssao=False, aa=False)
                self._renderers[kind].set_props(self.props)
            return self._renderers[kind]
        if kind not in self._renderers:
            from discosim.sensors.render import DepthRenderer, ThermalRenderer
            cls, cfg = {"depth": (DepthRenderer, self.cfg.depth), "thermal": (ThermalRenderer, self.cfg.thermal)}[kind]
            self._renderers[kind] = cls(self.env, self.avatar, cfg, self.cfg.camera)
            self._renderers[kind].set_props(self.props)
        return self._renderers[kind]

    def camera(self):
        """Lazily created offscreen RGB camera; shared by GUI and recording."""
        if self._camera is None:
            from discosim.sensors.render import CameraRenderer
            self._camera = CameraRenderer(self.env, self.avatar, self.cfg.camera, SCRATCH)
            self._camera.set_props(self.props)
        return self._camera

    def render_camera(self, t=None, verts=None, kind="rgb"):
        if verts is None: verts, _ = self.body(t)
        return self.renderer(kind).render(verts)

    def modalities(self):
        return ["rgb"] + [k for k, c in (("depth", self.cfg.depth), ("thermal", self.cfg.thermal)) if c.enabled]

    def sionna_scene_dir(self):
        if self.cfg.scene_dir:
            return self.cfg.scene_dir
        features.require("sionna", "Sionna RT scene")
        from discosim.sionna import sionna_scene
        return str(sionna_scene.build(self.env, self.avatar, self.cfg).relative_to(SIM))

    # ---------------------------------------------------------------- configuration
    def rebuild_radars(self):
        seed0 = 1000 * int(getattr(self, "seed", 0) or 0)                 # 0 -> radar i gets seed i (unchanged default)
        names = sorted({p for r in self.cfg.radars for p in r.multipath_planes})
        planes = self.env.planes(names)
        occ = self.env.occluders()
        from discosim.core.devices import resolve
        self.radar_device, self.radar_device_note = resolve("radar", (self.cfg.devices or {}).get("radar"))
        def kappa(r):                                                    # per-facet body reflectivity (hand_gain: forearm + hand)
            g = float(getattr(r, "hand_gain", 1.0))
            if g == 1.0 or getattr(self.avatar, "labels", None) is None: return 1.0
            lab = np.asarray(self.avatar.labels)[self.avatar.tris[:, 0]]
            return np.where(np.isin(lab, ["farm_l", "farm_r"]), g, 1.0)
        self.radars = {r.name: FastRadar(r, self.avatar.tris, self.static_facets, seed=seed0 + i, kappa_body=kappa(r), planes=planes, occluders=occ,
                                         device=self.radar_device)
                       for i, r in enumerate(self.cfg.radars)}
        self.dsp = {r.name: RadarDSP(r) for r in self.cfg.radars}

    def set_environment(self, spec):
        """Scene editor: apply an edited environment spec. Rebuilds the changed objects, the radar clutter facets, occluders
        and multipath planes; optical renderers are recreated on next use. -> (changed, removed) object names."""
        changed, removed = self.env.apply(spec)
        self.static_facets = self.env.radar_facets(); self.room = self.env.footprint(); self.rebuild_radars()
        if self._camera is not None: self._camera.close(); self._camera = None
        for k in list(self._renderers): self._renderers.pop(k).close()
        return changed, removed

    def set_radar(self, cfg: RadarConfig):
        self.cfg.radars = [cfg if r.name == cfg.name else r for r in self.cfg.radars]
        self.rebuild_radars()

    def set_idle_motion(self, cfg=None):
        """Idle micro-motion of the body (avatar/idle.py): {} = defaults; {"enabled": false} = off; scale, seed, per component."""
        from discosim.avatar.idle import IdleMotion
        self.cfg.idle_motion = dict(cfg or {})
        self.avatar.idle = IdleMotion(self.cfg.idle_motion, character=Path(str(self.cfg.character_glb)).parent.name or str(self.cfg.character_glb))
        return self.avatar.idle

    def set_character(self, name_or_path, height_m=None, rescenario=True):
        """Swap the body (registry name or rig / GLB path; height default = the character's own). Rebuilds the radar
        facet sets and the optical renderers, re-grounds the current scenario on the new body. -> Avatar"""
        path, h0 = characters.resolve(name_or_path)
        h = float(height_m or h0)
        av = Avatar(characters.path_of(path), h)                    # load first: a bad file leaves the old body in place
        self.cfg.character_glb, self.cfg.character_height_m = path, h
        self.avatar = av; self.footlock = None; self.set_idle_motion(self.cfg.idle_motion)
        self.rebuild_radars()
        if self._camera is not None: self._camera.close(); self._camera = None
        for k in list(self._renderers): self._renderers.pop(k).close()
        if getattr(self.source, "cmds", None) is not None:                # a drive: same commands on the new body
            from discosim.avatar.teleop import Teleop
            d = self.source.to_dict(); d["hip_h"] = av.hips_h; d["ground"] = {}; d["ground_curve"] = {}
            self.source = Teleop.from_dict(d).ground_on(av)
        elif rescenario and hasattr(self.source, "segs") and getattr(self.source, "spec", None) is not None:
            self.set_scenario(self.source.spec)
        return av

    def start_drive(self, pos, heading, t0=0.0):
        """Keyboard drive (avatar/teleop.py): the body stands at pos facing heading (rad); steer with Teleop.steer."""
        from discosim.avatar.teleop import Teleop
        return self.set_drive(Teleop(self.avatar.hips_h, pos, heading, t0).ground_on(self.avatar))

    def set_drive(self, tp):
        """Use a Teleop (or its dict, from the GUI) as the motion source."""
        if isinstance(tp, dict):
            from discosim.avatar.teleop import Teleop
            tp = Teleop.from_dict(tp)
            if not tp.ground or not tp.ground_curve: tp.ground_on(self.avatar)
        self.source = tp; self.footlock = None; self.avatar._locks = {}; self.props = []
        if self._camera is not None: self._camera.set_props([])
        for r in self._renderers.values(): r.set_props([])
        return tp

    def set_scenario(self, spec):
        radar_xy = self.cfg.radars[0].position[:2]
        scn = mocap.Scenario(spec, self.avatar.hips_h, radar_xy=radar_xy,
                             rig=[(list(r.position), list(r.look_at)) for r in self.cfg.radars] or None)
        self.avatar.ground_scenario(scn)
        if self.cfg.foot_ik:
            self.footlock = self.avatar.attach_footlock(scn)
        self.source = scn; self.props = scn.props()
        if self._camera is not None: self._camera.set_props(self.props)
        for r in self._renderers.values(): r.set_props(self.props)
        return scn

    @property
    def duration(self):
        return getattr(self.source, "duration", 10.0)

    # ---------------------------------------------------------------- discrete sim contract (reset / step / observe)
    def reset(self, seed=0, t0=0.0):
        """New episode: clock to t0, radar noise generators re-seeded from `seed`, DSP history (MTI) cleared.
        Motion stays what was set (set_scenario / set_drive / walker); same seed -> identical bodies and sensor frames."""
        self.seed = int(seed); self.t = float(t0); self.n_steps = 0
        if hasattr(self.source, "cmds") and getattr(self.source, "live", False):        # a live drive restarts standing
            from discosim.avatar.teleop import Teleop
            x, y, h, *_ = self.source.state(self.t)
            self.source = Teleop(self.source.th, (x, y), h, self.t); self.source.ground_on(self.avatar)
        self.rebuild_radars(); self.reset_dsp()
        return self.world()

    def step(self, actions=None, dt=None):
        """Advance the engine clock by dt (default: one frame of the fastest radar) after applying actions.
        actions: {"human": {"v": m/s, "omega": rad/s}} steers a keyboard-drive actor (set_drive / start_drive); a scripted
        scenario takes no actions (ValueError). Returns the WorldState at the new time."""
        if dt is None: dt = 1.0 / max([r.frame_rate_hz for r in self.cfg.radars] or [10.0])
        for actor, cmd in (actions or {}).items():
            if actor not in ("human", 0, "0"): raise ValueError(f"unknown actor '{actor}' (single human for now)")
            if getattr(self.source, "cmds", None) is None:
                raise ValueError("the human follows a scripted scenario; start_drive() first to steer it with actions")
            self.source.command(self.t, float(cmd.get("v", 0.0)), float(cmd.get("omega", 0.0)))
        self.t = float(self.t + dt); self.n_steps += 1
        return self.world()

    def world(self, t=None):
        """WorldState at t (default: the engine clock)."""
        t = self.t if t is None else float(t)
        return WorldState(t=t, seed=self.seed, step=self.n_steps, actors=[self.actor_gt(t)])

    def actor_gt(self, t, verts=None):
        """Ground truth of the human at t (GT schema 1): track_id, class, pose, bbox3d, label."""
        R, p = self.avatar.pose_source(self.source, t); av = self.avatar; i = av.index["Hips"]
        fwd = R[i] @ av.R_rest[i].T @ av.F0[:, 0]
        v = verts if verts is not None else self.body(t)[0]
        out = {"track_id": 0, "class": "human", "label": self.labels_at(t),
               "pose": {"pelvis_xyz": [float(x) for x in p[i]], "yaw_rad": float(math.atan2(fwd[1], fwd[0]))},
               "bbox3d": [[float(x) for x in v.min(0)], [float(x) for x in v.max(0)]]}
        idle = av.idle_state(self.source, t)
        if idle is not None: out["idle"] = idle                            # micro-motion state (avatar/idle.py)
        return out

    def observe(self, sensor_ids=None, t=None):
        """Products at t (default: the engine clock): {"rd@<radar>", "rd32@<radar>" (BGT only), "points@<radar>",
        "rgb@camera_rgb", "depth@depth", "thermal@thermal", "gt"}. sensor_ids: radar names / camera kinds (default: all radars).
        Radar DSP keeps its MTI history between calls (call in time order, as step does)."""
        t = self.t if t is None else float(t)
        ids = list(sensor_ids) if sensor_ids is not None else [r.name for r in self.cfg.radars]
        v, dv = self.body(t, True); out = {}
        for sid in ids:
            if sid in self.radars:
                o = self.radar_frame(sid, t, v, dv)
                out[f"rd@{sid}"] = o["rd_db"]; out[f"points@{sid}"] = o["points"]
                if o.get("rd32") is not None: out[f"rd32@{sid}"] = o["rd32"]
            elif sid in ("rgb", "camera_rgb", "depth", "thermal") and not features.has("optical"):
                features.require("optical", f"sensor {sid}")
            elif sid in ("rgb", "camera_rgb"): out["rgb@camera_rgb"] = self.render_camera(verts=v)
            elif sid in ("depth", "thermal"): out[f"{sid}@{sid}"] = self.render_camera(verts=v, kind=sid)
            else: raise KeyError(f"unknown sensor '{sid}' (radars {list(self.radars)}, cameras rgb / depth / thermal)")
        gt = self.actor_gt(t, v)
        try:
            from discosim.sensors.projection import project_bbox
            b2, vis = project_bbox(v, self.cfg.camera); gt.update(bbox2d=b2 or None, visible=float(vis))
        except Exception: pass
        out["gt"] = [gt]
        return out

    # ---------------------------------------------------------------- per-time evaluation
    def body(self, t, with_velocity=False):
        if with_velocity:
            return self.avatar.surface_and_velocity(self.source, t)
        return self.avatar.surface(self.source, t), None

    def radar_frame(self, name, t, verts=None, vel=None, points=True):
        if verts is None:
            verts, vel = self.body(t, True)
        t0 = time.perf_counter()
        raw, sc = self.radars[name].frame(verts, vel)
        out = self.dsp[name].process(raw, want_points=points)
        out["raw"] = raw; out["t"] = t; out["n_scatterers"] = len(sc["tau"]) if sc else 0
        if not out["n_scatterers"] and len(verts):                          # nothing of the body seen: say where both are
            r = next(x for x in self.cfg.radars if x.name == name)
            out["no_body"] = {"radar": list(map(float, r.position)), "look_at": list(map(float, r.look_at)),
                              "body_lo": verts.min(0).round(2).tolist(), "body_hi": verts.max(0).round(2).tolist()}
        out["sc"] = sc; out["compute_ms"] = (time.perf_counter() - t0) * 1e3
        return out

    def state_at(self, t, radars=None, warm=2):
        """Ground truth + sensor state at one time step t_k (for the timeline inspector): pose, joints, 3D / 2D boxes,
        foot contacts, action segment, and a radar frame per radar (DSP warmed up with the `warm` previous frames)."""
        from discosim.sensors.projection import project_bbox
        R, p = self.avatar.pose_source(self.source, t)
        v, dv = self.body(t, True)
        b2, vis = project_bbox(v, self.cfg.camera)
        seg = None
        for l in self.labels():
            if t >= l["t0"]: seg = l
        out = {"t": float(t), "label": self.labels_at(t), "segment": seg, "joints": p, "names": list(self.avatar.base),
               "parents": list(self.avatar.jparent), "pelvis": p[self.avatar.index["Hips"]], "bbox3d": (v.min(0), v.max(0)),
               "bbox2d": b2, "visible": vis, "speed": float(np.linalg.norm(dv.mean(0)[:2])) if dv is not None else 0.0,
               "contacts": ({s: round(w, 2) for s, (a, w) in self.footlock.targets(t).items()} if self.footlock else {}),
               "radar": {}}
        for r in self.cfg.radars:
            if radars is not None and r.name not in radars: continue
            dsp = RadarDSP(r)
            for k in range(warm, 0, -1):
                tt = t - k / r.frame_rate_hz
                if tt < 0: continue
                vv, dd = self.body(tt, True); raw, _ = self.radars[r.name].frame(vv, dd); dsp.process(raw, want_points=False)
            t0 = time.perf_counter(); raw, sc = self.radars[r.name].frame(v, dv); o = dsp.process(raw, want_points=True)
            o.update(raw=raw, sc=sc, t=float(t), n_scatterers=len(sc["tau"]) if sc else 0, compute_ms=(time.perf_counter() - t0) * 1e3,
                     label=out["label"])
            out["radar"][r.name] = o
        return out

    def reset_dsp(self):
        for d in self.dsp.values(): d.reset()

    def labels(self):
        """Action segments of the current scenario (cached per scenario object; Scenario.labels() is not cheap)."""
        if not hasattr(self.source, "labels"): return []
        if getattr(self, "_labels_src", None) is not self.source or getattr(self.source, "live", False):
            self._labels = self.source.labels(); self._labels_src = self.source
        return self._labels

    def labels_at(self, t):
        if hasattr(self.source, "labels"):
            cur = "idle"
            for l in self.labels():
                if t >= l["t0"]: cur = l["label"]
            return cur
        return "walk"

    # ---------------------------------------------------------------- offline recording
    def record(self, out_dir, index=0, duration=None, label="gen", camera_cb=None, progress=None, camera=False,
               modalities=None, hdf5=True, start=0.0, bundle=True):
        """Synchronized clip on one sim clock. Camera frames from camera_cb(t, verts) (rgb) or the built-in renderers
        (camera=True); modalities: subset of ["rgb", "depth", "thermal"] rendered at the camera timestamps.
        start: sim time of the first frame (GUI session recording: the part that was played / driven); timestamps are sim times."""
        from discosim.sensors.projection import project_bbox
        from discosim.core.timing import TimingModel
        mods = list(modalities if modalities is not None else (self.modalities() if (camera or camera_cb) else []))
        if mods or camera or camera_cb: features.require("optical", "camera / depth / thermal recording")
        out = Path(out_dir); duration = duration or self.duration
        # Sensor timing (core/timing.py): every frame is computed at its true capture time on the system clock; dropped
        # frames are not produced; stored timestamps are what the host sees (t_host), the true capture times are kept too.
        # Empty `timing:` block = ideal k / rate grid for every sensor (unchanged behaviour).
        tm = TimingModel(self.cfg.timing); fps = self.cfg.camera.fps
        def rides_rgb(k):                                                # rendered together with the rgb frame (RGB-D rig)
            if tm.ideal: return True
            st = tm.spec(k); return st.clock == "follow" and st.leader == "camera_rgb" and (st.rate_hz or fps) == fps
        own_opt = [k for k in mods if k != "rgb" and not rides_rgb(k)] if (camera or camera_cb) else []
        rgb_mods = [k for k in mods if k != "rgb" and k not in own_opt]
        extra = {}
        if mods or camera_cb is not None:
            user_cb = camera_cb if camera_cb is not None else (lambda t, v: self.render_camera(verts=v))
            def camera_cb(t, v):
                for k in rgb_mods: extra.setdefault(k, []).append(self.render_camera(verts=v, kind=k))
                b, vis = project_bbox(v, self.cfg.camera); extra.setdefault("bbox", []).append(b if b else [np.nan] * 4)
                extra.setdefault("vis", []).append(vis); extra.setdefault("action", []).append(self.labels_at(t))
                return user_cb(t, v)
        else:
            camera_cb = None
        self.reset_dsp()
        stems = f"{index:02d}"
        res = {r.name: {"rd32": [], "rd": [], "raw": [], "t": [], "pts": [], "t_host": [], "k": []} for r in self.cfg.radars}
        sensors = [(r.name, r.frame_rate_hz) for r in self.cfg.radars]
        if camera_cb is not None: sensors += [("camera_rgb", fps)] + [(k, fps) for k in mods if k != "rgb"]
        sched = tm.stack(sensors, duration)
        events = []
        for name, s in sched.items():
            if name in rgb_mods: continue                                 # rendered with camera_rgb
            kind = "radar" if name in res else "camera" if name == "camera_rgb" else "optical"
            events += [(float(tc) + start, kind, name, float(th) + start, int(k)) for tc, th, k, ok in zip(s["t_capture"], s["t_host"], s["k"], s["kept"]) if ok]
        events.sort(key=lambda e: (e[0], e[1]))
        cam = []; cam_t = []; cam_host = []; cam_k = []; opt = {k: {"img": [], "t": [], "t_host": [], "k": []} for k in own_opt}
        cache = {}
        for i, (t, kind, name, th, k) in enumerate(events):
            if t not in cache:
                cache = {t: self.body(t, True)}
            verts, vel = cache[t]
            if kind == "radar":
                o = self.radar_frame(name, t, verts, vel)
                res[name]["rd32"].append(o.get("rd32")); res[name]["rd"].append(o["rd_db"].astype(np.float16))
                res[name]["raw"].append(o["raw"].astype(np.complex64 if np.iscomplexobj(o["raw"]) else np.float16))
                res[name]["t"].append(t); res[name]["pts"].append(o["points"]); res[name]["t_host"].append(th); res[name]["k"].append(k)
            elif kind == "camera":
                cam.append(camera_cb(t, verts)); cam_t.append(t); cam_host.append(th); cam_k.append(k)
            else:
                opt[name]["img"].append(self.render_camera(verts=verts, kind=name)); opt[name]["t"].append(t)
                opt[name]["t_host"].append(th); opt[name]["k"].append(k)
            if progress: progress(i + 1, len(events))
        timing_meta = None
        if not tm.ideal:                                                  # observed (host) and true timestamps per sensor
            timing_meta = {"profile": tm.profile, "seed": tm.seed, "sensors": {}}
            for name, s in sched.items():
                if name in res: tc, th, kk = res[name]["t"], res[name]["t_host"], res[name]["k"]
                elif name == "camera_rgb": tc, th, kk = cam_t, cam_host, cam_k
                elif name in opt: tc, th, kk = opt[name]["t"], opt[name]["t_host"], opt[name]["k"]
                else:                                                     # rides the rgb frames: its own host stamps, same k
                    m = dict(zip(s["k"].tolist(), s["t_host"].tolist())); tc, kk = cam_t, cam_k; th = [m.get(k, np.nan) for k in kk]
                timing_meta["sensors"][name] = {"spec": s["spec"].to_dict(), "rate_hz": s["rate_hz"], "drift_ppm": s["drift_ppm"],
                                                "offset_s": s["offset_s"], "frames_scheduled": int(len(s["k"])),
                                                "frames_lost": int((~s["kept"]).sum()) if name not in rgb_mods else None,
                                                "capture_s": [float(x) for x in tc], "host_s": [float(x) for x in th], "frame_index": [int(x) for x in kk]}
        for k in own_opt: extra[k] = opt[k]["img"]                       # own-clock optical streams (own timestamps below)
        names = [r.name for r in self.cfg.radars]; r0 = self.cfg.radars[0]
        frame_labels = [self.labels_at(t) for t in res[names[0]]["t"]]
        gt = []                                                           # GT schema 1, per radar1 frame (t = capture time)
        for t, th in zip(res[names[0]]["t"], res[names[0]]["t_host"]):
            vb = self.body(t)[0]; g = self.actor_gt(t, vb); b2, vis = project_bbox(vb, self.cfg.camera)
            gt.append({"t": t, "t_capture": t, "t_host": th, "pelvis_xyz": g["pose"]["pelvis_xyz"],      # pelvis_xyz: pre-schema readers
                       "tracks": [{**g, "bbox2d": b2, "visible": round(float(vis), 4)}]})
        rd_shape = lambda n: list(np.shape(res[n]["rd32"])) if res[n]["rd32"] and res[n]["rd32"][0] is not None else None
        meta = {"gesture": label, "index": index, "simulated": True, "simulator": "DiscoSim fast model", "t_start": float(start),
                "duration_s": float(duration),
                "radar_frame_rate_hz": r0.frame_rate_hz, "radar_profile": r0.profile, "radar2_mirrored": False,
                "range_resolution_m": r0.range_res_m, "max_range_m": r0.max_range_m, "min_range_m": 0.0,
                "max_recognition_range_m": r0.max_range_m,
                "radar_shape": list(np.shape(res[names[0]]["rd32"])) if res[names[0]]["rd32"] else None,
                "radar1_shape": list(np.shape(res[names[0]]["rd32"])), "radar2_shape": list(np.shape(res[names[-1]]["rd32"])),
                "radar_timestamps_s": {n: res[n]["t_host"] for n in names},   # observed (host); == capture times when timing is ideal
                "radar_configs": [r.to_dict() for r in self.cfg.radars],
                "products": {n: (["rd32@" + n] if rd_shape(n) else []) + ["rd@" + n, "raw@" + n] for n in names},
                "gt_schema": GT_SCHEMA, "tracks": [{"track_id": 0, "class": "human", "character": self.cfg.character_glb}],
                "frame_labels": frame_labels, "segments": self.source.labels() if hasattr(self.source, "labels") else None,
                "scenario": getattr(self.source, "spec", None), "props": self.props, "environment": self.env.name,
                "idle_motion": self.avatar.idle.params() if self.avatar.idle is not None else None}
        if cam:
            meta.update({"camera_shape": list(np.stack(cam).shape), "camera_timestamps_s": cam_host,
                         **{f"{k}_timestamps_s": opt[k]["t_host"] for k in own_opt}})
        if timing_meta: meta["timing"] = timing_meta
        from discosim.io import recorder
        recorder.write_clip(out, stems, dict(names=names, res=res, cam=cam, cam_t=cam_t, cam_host=cam_host, extra=extra, opt=opt,
                                             own_opt=own_opt, camera_cfg=self.cfg.camera, frame_labels=frame_labels, gt=gt, meta=meta),
                            hdf5=hdf5, bundle=bundle)
        return out, stems

    # ---------------------------------------------------------------- Sionna RT export (high fidelity)
    def export_sionna(self, out_dir, index=0, duration=None, label="gen", rays=1e6, wait=True):
        out = Path(out_dir); duration = duration or self.duration; stem = f"{index:02d}"
        for sub in ("motion", "scenario"): (out / sub).mkdir(parents=True, exist_ok=True)
        times = sorted({round(k / r.frame_rate_hz, 6) for r in self.cfg.radars
                        for k in range(int(math.floor(duration * r.frame_rate_hz + 1e-9)))})
        V, Vel, root = [], [], []
        hips = self.avatar.index["Hips"]
        for t in times:
            v, dv = self.avatar.surface_and_velocity(self.source, t); V.append(v); Vel.append(dv)
            root.append(self.avatar.pose_source(self.source, t)[1][hips])
        np.savez_compressed(out / "motion" / f"{stem}.npz", times=np.array(times), verts=np.stack(V).astype(np.float32),
                            vel=np.stack(Vel).astype(np.float32), tris=self.avatar.tris.astype(np.int32),
                            labels=self.avatar.labels, root=np.stack(root).astype(np.float32))
        sd = out / "scenario"
        (sd / f"{stem}_rig.json").write_text(json.dumps({"radars": {r.name: {"position": r.position, "look_at": r.look_at}
                                                                   for r in self.cfg.radars}}))
        (sd / f"{stem}_props.json").write_text(json.dumps(self.props))
        (sd / f"{stem}_radars.json").write_text(json.dumps({r.name: {**r.sionna_chirp(), "tx_power_dbm": r.tx_power_dbm,
                                                                     "nf_db": r.nf_db, "snr_cap_db": r.snr_cap_db,
                                                                     "leak_db": r.leak_db, "rx_layout": r.rx_layout}
                                                            for r in self.cfg.radars}))
        spec = dict(getattr(self.source, "spec", {}) or {}); spec["_labels"] = self.source.labels() if hasattr(self.source, "labels") else []
        (sd / f"{stem}.json").write_text(json.dumps(spec))
        n_frames = int(math.floor(duration * self.cfg.radars[0].frame_rate_hz + 1e-9))
        from discosim.core.devices import resolve
        backend, note = resolve("sionna", (self.cfg.devices or {}).get("sionna"))
        if backend is None: raise RuntimeError(f"Sionna RT export not possible on this machine: {note}")
        cmd = [PY_ENV, "-m", "discosim.sionna.sim_radar", "--backend", backend, "--scene", self.sionna_scene_dir(), "--out", str(out), "--index", str(index),
               "--frames", str(n_frames), "--rays", str(rays), "--label", label,
               "--motion", str(out / "motion" / f"{stem}.npz"), "--props", str(sd / f"{stem}_props.json"),
               "--rig-json", str(sd / f"{stem}_rig.json"), "--radars-json", str(sd / f"{stem}_radars.json"),
               "--scenario", str(sd / f"{stem}.json")]
        log = open(SCRATCH / f"sionna_{out.name}_{stem}.log", "w")
        p = subprocess.Popen(cmd, cwd=str(SIM), stdout=log, stderr=subprocess.STDOUT)
        if wait:
            p.wait(); log.close()
            if p.returncode != 0:
                raise RuntimeError((SCRATCH / f"sionna_{out.name}_{stem}.log").read_text()[-1500:])
        return p
