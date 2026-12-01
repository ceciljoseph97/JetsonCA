"""DiscoSim -> multimodal HAR GUI: simulated dual BGT60 + RGB camera for gui_app.InferenceWorker (unchanged).

Scene: DiscoSim preset 241randomwalk (Raum 241): two BGT60TR13C 60 cm apart at 0.82 m, camera between them, all looking
into the room. Radars are switched to the registry 'safe' profile (32 chirps x 64 samples, the HAR recording profile)
at the GUI frame rate (5 Hz default).

Scenario (seeded, repeated until --minutes are filled), ground truth per frame:
  walking   collision-free walk through waypoints in front of the sensors (1.3-2.4 m, +-30 deg: inside the GUI range gate,
            whole body in the camera)
  still     standing at the last waypoint (breathing / body micro-motion only)  -> expected GUI output: no activity
  empty     nobody in the room (the body is moved out of every sensor's field of view) -> expected: no activity, no target

What the GUI gets:
  radar     the raw ADC cube per radar (DiscoSim FastRadar) -> the GUI's own radar_utils.process_raw_frame (DopplerAlgo,
            min-max, range gate) -> (3, 32, 32), i.e. DualRadarSession.read_tensors() minus the SDK
  camera    DiscoSim RGB render (pyvista / OpenGL) at the radar frame time, 640 x 480 like the webcam; if the renderer is
            unavailable the camera modality is switched off in the worker (reported) unless --camera require
  audio     simulated microphone (SimMic): 'absent' (default: no samples -> the GUI sets audio_present=False and the model
            masks its audio branch), 'silence' (quiet room noise), or 'gui-no-audio' (the GUI's --no-audio flag: an audio
            checkpoint then gets zeros flagged as present - reproduces that GUI path)
"""
from __future__ import annotations

import copy
import math
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HIDE = np.array([0.0, -60.0, 0.0])          # "empty": body far behind the sensors (outside every field of view)


def import_discosim(root):
    root = Path(root).resolve()
    if getattr(sys, "frozen", False):
        import discosim  # noqa: F401
        return discosim
    if not (root / "discosim" / "__init__.py").is_file():
        raise FileNotFoundError(f"DiscoSim not found at {root} (set --discosim-root or DISCOSIM_ROOT)")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import discosim  # noqa: F401
    return discosim


@dataclass
class Segment:
    kind: str           # walking | still | empty
    t0: float
    t1: float


@dataclass
class SimTimings:
    body_ms: list = field(default_factory=list)
    radar_ms: dict = field(default_factory=dict)      # DiscoSim raw-cube synthesis per radar
    camera_ms: list = field(default_factory=list)     # DiscoSim RGB render
    frame_ms: list = field(default_factory=list)      # body + radars + camera
    cpu_ms: list = field(default_factory=list)


class HarSimSource:
    def __init__(self, discosim_root, preset="configs/presets/241randomwalk.yaml", profile="bgt60tr13c_safe", fps=5.0,
                 minutes=3.0, seed=0, walk_s=(10.0, 16.0), still_s=(8.0, 12.0), empty_s=(8.0, 12.0), camera="auto",
                 cam_size=(640, 480), character=None, walk_range=(1.3, 2.4), log=print):
        import_discosim(discosim_root)
        from discosim import resolve
        from discosim.core import registry
        from discosim.core.config import SimConfig
        from discosim.engine import SimEngine
        t = time.perf_counter()
        cfg = SimConfig.load(resolve(preset))
        keep = ("name", "position", "look_at", "clutter_scale", "clutter_flicker", "multipath", "multipath_planes", "snr_cap_db", "nf_db", "leak_db")
        if profile:
            cfg.radars = [registry.make(profile, **{k: copy.deepcopy(getattr(r, k)) for k in keep if hasattr(r, k)}) for r in cfg.radars]
        for r in cfg.radars:
            r.frame_rate_hz = float(fps); r.output_32x32 = False      # the GUI does the 32 x 32 processing itself
        if cam_size:
            cfg.camera.width, cfg.camera.height = int(cam_size[0]), int(cam_size[1])
        if character:
            from discosim.avatar import characters
            cfg.character_glb, h = characters.resolve(character); cfg.character_height_m = float(h)
        self.cfg = cfg; self.eng = SimEngine(cfg); self.fps = float(fps)
        self.names = [r.name for r in cfg.radars][:2]
        if len(self.names) < 2:
            raise ValueError(f"preset {preset} needs two radars (has {self.names})")
        self.rng = np.random.default_rng(seed); self.walk_range = tuple(walk_range)
        self.plan = self._plan(minutes, walk_s, still_s, empty_s)
        self.scn = self.eng.set_scenario(self.plan["spec"])
        self.segments = self._segments()
        self.duration = min(float(self.scn.duration), minutes * 60.0)
        self.n_frames = int(self.duration * self.fps)
        self.build_s = time.perf_counter() - t
        self.timings = SimTimings(radar_ms={n: [] for n in self.names})
        self.rss_marks = []; self.last = None
        self.camera_mode = camera; self.camera_ok = camera != "off"; self.camera_note = None if camera != "off" else "--camera off"
        r = cfg.radars[0]
        self.info = {"preset": str(preset), "profile": r.sensor_id, "fps": self.fps, "chirps": r.num_chirps, "samples": r.num_samples,
                     "radars": {x.name: [round(v, 2) for v in x.position] for x in cfg.radars[:2]},
                     "camera": {"size": [cfg.camera.width, cfg.camera.height], "position": list(cfg.camera.position), "hfov_deg": getattr(cfg.camera, "hfov_deg", None)},
                     "character": str(cfg.character_glb), "seed": seed, "scenario_s": round(float(self.scn.duration), 2),
                     "bench_s": round(self.duration, 2), "walk_range_m": list(self.walk_range), "frames": self.n_frames, "build_s": round(self.build_s, 2),
                     "segments": {k: round(sum(min(s.t1, self.duration) - s.t0 for s in self.segments if s.kind == k and s.t0 < self.duration), 1)
                                  for k in ("walking", "still", "empty")}}
        log(f"[sim] {self.info}")

    # ------------------------------------------------------------------ scenario
    def _plan(self, minutes, walk_s, still_s, empty_s):
        from discosim.scenarios.random_walk import blocked, obstacles
        env = self.eng.env; obs = obstacles(env, 0.35)
        rp = np.array([np.mean([r.position[0] for r in self.cfg.radars]), np.mean([r.position[1] for r in self.cfg.radars])])
        la = np.array([np.mean([r.look_at[0] for r in self.cfg.radars]), np.mean([r.look_at[1] for r in self.cfg.radars])])
        fwd = (la - rp) / np.linalg.norm(la - rp); side = np.array([fwd[1], -fwd[0]])
        def sample():
            for _ in range(2000):
                rr = self.rng.uniform(*self.walk_range); a = math.radians(self.rng.uniform(-30, 30))
                p = rp + rr * (math.cos(a) * fwd + math.sin(a) * side)
                b = blocked(p[None], obs); b = b[0] if isinstance(b, tuple) else b
                if not bool(np.asarray(b).ravel()[0]):
                    return p
            raise RuntimeError("no free floor in front of the sensors")
        start = sample(); steps = []; kinds = []; t_est = 0.0; pos = start; holds = ["still", "empty"]; h = 0
        while t_est < minutes * 60.0 + 5.0:
            target_walk = self.rng.uniform(*walk_s); walked = 0.0
            while walked < target_walk:                                  # ~1.1 m/s slow-walk estimate
                q = sample()
                if np.linalg.norm(q - pos) < 0.6:
                    continue
                steps.append({"action": "walk_slow", "target": [round(float(q[0]), 3), round(float(q[1]), 3)]}); kinds.append("walking")
                walked += np.linalg.norm(q - pos) / 0.9; pos = q
            kind = holds[h % 2]; h += 1
            dur = float(self.rng.uniform(*(still_s if kind == "still" else empty_s)))
            steps.append({"action": "gestures", "target": None, "gestures": {"classes": [], "reps": 0, "lead_s": dur, "seed": int(h)}}); kinds.append(kind)
            t_est += walked + dur
        head = math.degrees(math.atan2(*(np.array(steps[0]["target"]) - start)[::-1]))
        return {"spec": {"start": {"pos": [round(float(start[0]), 3), round(float(start[1]), 3)], "heading_deg": round(head, 1)},
                         "steps": steps, "pad_end_s": 0.5}, "kinds": kinds}

    def _segments(self):
        """scenario segments -> walking / still / empty (the plan's hold kinds, in order)."""
        holds = iter([k for k in self.plan["kinds"] if k != "walking"]); out = []
        for s in self.scn.segs:
            kind = "walking" if s["kind"] in ("loco", "clip") else next(holds, "still")
            if out and out[-1].kind == kind:
                out[-1].t1 = float(s["t1"])
            else:
                out.append(Segment(kind, float(s["t0"]), float(s["t1"])))
        return out

    def segment_at(self, t):
        for s in self.segments:
            if s.t0 <= t < s.t1:
                return s.kind
        return self.segments[-1].kind if self.segments else "still"

    # ------------------------------------------------------------------ frames
    def render(self, k):
        """frame k: raw ADC cubes (rx, chirps, samples) per radar + RGB frame (or None)."""
        t = k / self.fps; tm = self.timings; c0 = time.process_time()
        a = time.perf_counter(); v, dv = self.eng.body(t, True); kind = self.segment_at(t)
        if kind == "empty":
            v = v + HIDE
        b = time.perf_counter(); tm.body_ms.append((b - a) * 1e3)
        raws = []
        for n in self.names:
            a = time.perf_counter(); raw, _ = self.eng.radars[n].frame(v, dv); tm.radar_ms[n].append((time.perf_counter() - a) * 1e3)
            raws.append(np.asarray(raw, dtype=np.float64))
        img = None
        if self.camera_ok:
            a = time.perf_counter()
            try:
                img = np.asarray(self.eng.render_camera(verts=v, kind="rgb"))
                if img.ndim != 3 or img.std() < 1.0:
                    raise RuntimeError(f"flat camera image {img.shape}")
                img = np.ascontiguousarray(img[..., :3].astype(np.uint8))
            except Exception as ex:
                img = None; self.camera_ok = False
                self.camera_note = f"camera render unavailable ({type(ex).__name__}: {str(ex)[:120]})"
            tm.camera_ms.append((time.perf_counter() - a) * 1e3)
        tm.frame_ms.append(tm.body_ms[-1] + sum(x[-1] for x in tm.radar_ms.values()) + (tm.camera_ms[-1] if tm.camera_ms and self.camera_ok else 0.0))
        tm.cpu_ms.append((time.process_time() - c0) * 1e3)
        self.last = (k, t, v, raws, img, kind)
        if k in (0, 5) and not any(m[0] == k for m in self.rss_marks):
            try:
                import psutil
                self.rss_marks.append((k, time.perf_counter(), round(psutil.Process().memory_info().rss / 2 ** 20, 1)))
            except Exception:
                pass
        return t, raws, img, kind

    # ------------------------------------------------------------------ memory
    def footprint(self):
        def nbytes(obj, depth=0, seen=None):
            seen = seen if seen is not None else set()
            if id(obj) in seen or depth > 3:
                return 0
            seen.add(id(obj))
            if isinstance(obj, np.ndarray):
                return obj.nbytes
            if isinstance(obj, dict):
                return sum(nbytes(v, depth + 1, seen) for v in obj.values())
            if isinstance(obj, (list, tuple)):
                return sum(nbytes(v, depth + 1, seen) for v in obj[:5000])
            if hasattr(obj, "__dict__") and not isinstance(obj, type):
                return sum(nbytes(v, depth + 1, seen) for v in vars(obj).values())
            return 0
        e = self.eng; mb = lambda x: round(x / 2 ** 20, 2)
        out = {"radars_mb": {n: mb(nbytes(e.radars[n])) for n in self.names}, "avatar_mb": mb(nbytes(e.avatar)), "environment_mb": mb(nbytes(e.env))}
        out["total_mb"] = round(sum(sum(v.values()) if isinstance(v, dict) else v for v in out.values()), 2)
        return out

    def probe_frame_memory(self, k):
        import tracemalloc
        tm = self.timings; lists = (tm.body_ms, tm.frame_ms, tm.cpu_ms, tm.camera_ms, *tm.radar_ms.values()); keep = [len(l) for l in lists]
        tracemalloc.start(); tracemalloc.reset_peak()
        try:
            self.render(min(k, self.n_frames - 1)); cur, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        for l, n in zip(lists, keep):
            del l[n:]
        return {"frame_peak_heap_mb": round(peak / 2 ** 20, 2), "frame_retained_heap_mb": round(cur / 2 ** 20, 2),
                "note": "tracemalloc: Python + numpy allocations (torch / VTK not included)"}


class SimMic:
    """Duck type of live_audio.LiveAudioBuffer, so the GUI's audio path runs without touching a real microphone.
    absent  : no samples -> the GUI's _build_audio_tensor sets audio_present=False (model masks the audio branch), as with a
              dead / missing mic
    silence : quiet room noise (-60 dBFS) -> audio_present=True with real silence features"""

    def __init__(self, mode="absent", sample_rate=16000, seconds=8.0, seed=0):
        self.mode = mode; self.sr = int(sample_rate); self.n = int(seconds * sample_rate); self.rng = np.random.default_rng(seed)
        self.running = mode == "silence"; self.last_error = None if mode == "silence" else "simulated: no microphone"

    def start(self, device=None, **_):
        self.running = self.mode == "silence"

    def stop(self):
        self.running = False

    def snapshot(self):
        if self.mode != "silence":
            return np.zeros(0, np.float32)
        return (self.rng.standard_normal(self.n) * 1e-3).astype(np.float32)

    def level_stats(self):
        return {"has_data": self.mode == "silence", "ok": False, "rms": 1e-3 if self.mode == "silence" else 0.0, "peak": 3e-3 if self.mode == "silence" else 0.0}

    def __getattr__(self, name):            # anything else the GUI might call on the buffer: no-op
        return lambda *a, **k: None


class SimCamera:
    """Duck type of realtime_multimodal.CameraStream: the latest simulated RGB frame."""

    def __init__(self, src):
        self.src = src

    def __call__(self, *a, **k):          # gui_app: CameraStream(index, w, h, fps)
        return self

    def start(self, warmup_s=0.0):
        return self

    def get_latest(self):
        last = self.src.last
        return None if last is None or last[4] is None else last[4].copy()

    def stop(self):
        pass


class SimDualRadarSession:
    """Duck type of radar_utils.DualRadarSession for gui_app.InferenceWorker: read_tensors() hands over the next frame,
    processed by the GUI's own radar_utils.process_raw_frame (DopplerAlgo + min-max + range gate)."""

    def __init__(self, src: HarSimSource, stop_event: threading.Event, profile="safe", num_rx=3, min_range_m=0.3, max_range_m=2.5,
                 on_frame=None):
        import torch
        from radar_utils import process_raw_frame
        from range_doppler import DopplerAlgo
        self._torch = torch; self._process = process_raw_frame
        self.src = src; self.stop_event = stop_event; self.profile = profile; self.num_rx = num_rx
        self.min_range_m = min_range_m; self.max_range_m = max_range_m; self.on_frame = on_frame
        r = src.cfg.radars[0]
        self.algos = [DopplerAlgo({"num_chirps_per_frame": r.num_chirps, "num_samples_per_chirp": r.num_samples}, num_rx) for _ in range(2)]
        self.slots = [type("Slot", (), {"available": True})() for _ in range(2)]
        self._miss_streak = [0, 0]; self._last = [None, None]
        self.k = -1; self.t = 0.0; self.exhausted = False; self.delivered = 0; self.error = None
        self.gui_dsp_ms = {n: [] for n in src.names}
        self.worker_ms = []; self.worker_cpu_ms = []; self._t_ret = None; self._c_ret = None

    def __call__(self, **kwargs):         # gui_app: DualRadarSession(num_rx=..., profile=..., ...)
        self.min_range_m = kwargs.get("min_range_m", self.min_range_m); self.max_range_m = kwargs.get("max_range_m", self.max_range_m)
        self.profile = kwargs.get("profile", self.profile)
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop_event.set()
        return False

    @property
    def status_text(self):
        return f"radar1=sim/live radar2=sim/live t={self.t:.1f}s k={self.k + 1}/{self.src.n_frames} [{self.src.segment_at(self.t)}]"

    def diagnose(self):
        return self.status_text

    def set_mirror_radar2(self, enabled):
        pass

    def set_range_limits(self, a, b):
        self.min_range_m, self.max_range_m = a, b

    def read_tensors(self):
        now = time.perf_counter()
        if self._t_ret is not None:
            self.worker_ms.append((now - self._t_ret) * 1e3); self.worker_cpu_ms.append((time.process_time() - self._c_ret) * 1e3)
        if self.on_frame is not None and self.k >= 0:
            self.on_frame(self.k)                                     # the worker has finished frame k (state is current)
        if self.exhausted or self.k + 1 >= self.src.n_frames or self.stop_event.is_set():
            self.exhausted = True; self._miss_streak = [1, 1]; self.stop_event.set()
            return None, None
        k = self.k + 1
        try:
            t, raws, img, kind = self.src.render(k)
            out = []
            for i, (n, raw) in enumerate(zip(self.src.names, raws)):
                a = time.perf_counter()
                ten = self._process(raw, self.algos[i], self.num_rx, radar_profile=self.profile, min_range_m=self.min_range_m, max_range_m=self.max_range_m)
                self.gui_dsp_ms[n].append((time.perf_counter() - a) * 1e3)
                if not bool(self._torch.isfinite(ten).all()):
                    raise FloatingPointError(f"{n}: non-finite radar tensor at t={t:.2f}")
                out.append(ten)
        except Exception as ex:
            self.error = ex; self.exhausted = True; self.stop_event.set()
            return None, None
        self.k, self.t = k, t; self._last = out; self._miss_streak = [0, 0]; self.delivered += 1
        self._t_ret = time.perf_counter(); self._c_ret = time.process_time()
        return out[0], out[1]
