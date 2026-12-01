"""DiscoSim -> gestureEdge radar frames: a drop-in for radar_utils.DualRadarSession that the real gestureEdge GUI Worker
reads from, so the unchanged live inference path (live_rd_to_frame -> drive DSP -> GestureEdgeNet [+ calibrator]) runs on
a simulated seated operator doing Push / Pull / Hold takes at the gesture table.

Radar frames are made exactly as DiscoSim's gesture_clips.py makes gestureEdge clips: FastRadar raw cube per BGT60
(real 5 Hz gesture profile, 256 chirps x 128 samples) -> vendored live BGT DSP (MTI, windows, FFTs) -> 32 x 32 min-max
maps (3 RX). Ground truth (label per frame, stroke intervals) comes from the DiscoSim scenario.

Pacing
  virtual   (default, CI) every read returns the next frame; simulated time = k / fps, independent of wall time.
            Deterministic for a seed; sim and model share one thread, so the profile separates cleanly.
  realtime  a producer thread renders frames ahead; each frame is released at its wall-clock due time (t0 + k / fps,
            radar2 ~1 ms after radar1, optional jitter). Frames the simulator could not render in time are counted as late.
"""
from __future__ import annotations

import copy
import math
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def import_discosim(root: Path):
    root = Path(root).resolve()
    if getattr(sys, "frozen", False):                    # PyInstaller build: discosim is bundled
        import discosim  # noqa: F401
        return discosim
    if not (root / "discosim" / "__init__.py").is_file():
        raise FileNotFoundError(f"DiscoSim not found at {root} (set --discosim-root or DISCOSIM_ROOT)")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import discosim  # noqa: F401
    return discosim


@dataclass
class Take:
    label: str          # DiscoSim label (Push, Pull, Palm_Hold ...)
    t0: float           # take start (hand starts to rise)
    s0: float           # stroke start
    s1: float           # stroke end
    t1: float           # next label starts


@dataclass
class SimTimings:
    body_ms: list = field(default_factory=list)
    radar_ms: dict = field(default_factory=dict)      # name -> synth ms per frame
    dsp_ms: dict = field(default_factory=dict)        # name -> DSP ms per frame
    frame_ms: list = field(default_factory=list)      # whole frame (body + all radars)
    cpu_ms: list = field(default_factory=list)        # process CPU time per frame (all threads: numpy / torch pools)


class SimRadarSource:
    """Renders frame k (both radars) of a DiscoSim gesture scenario."""

    def __init__(self, discosim_root, preset="configs/presets/gesture_table_colocated.yaml", profile="bgt60tr13c_gesture",
                 classes=("Push", "Pull", "Hold"), minutes=3.0, seed=0, protocol="sweep", idle_clips=2, character=None,
                 log=print):
        import_discosim(discosim_root)
        from discosim import resolve
        from discosim.tools import gesture_clips as gc
        from discosim.sensors.radar.bgt_dsp import DopplerAlgo, do_preprocessing
        self._pre = do_preprocessing
        t = time.perf_counter()
        take_s = 10.0                                            # one sweep take incl. rest ~ 9-10 s (measured)
        reps = max(1, math.ceil(minutes * 60.0 / (take_s * max(1, len(classes)))))
        self.cfg, self.eng, self.scn = gc.build(str(resolve(preset)), profile, list(classes), reps, seed, idle_clips, 40,
                                                protocol, None, None, character, None)
        self.build_s = time.perf_counter() - t
        self.fps = float(self.cfg.radars[0].frame_rate_hz)
        self.names = [r.name for r in self.cfg.radars][:2]
        if len(self.names) < 2:
            raise ValueError(f"preset {preset} needs two radars (has {self.names})")
        self.algos = {r.name: DopplerAlgo({"num_chirps_per_frame": r.num_chirps, "num_samples_per_chirp": r.num_samples},
                                          len(r.rx_layout)) for r in self.cfg.radars[:2]}
        self.duration = min(float(self.scn.duration), minutes * 60.0)
        self.n_frames = int(self.duration * self.fps)
        labs = self.scn.labels()
        self.labels = [(float(l["t0"]), str(l["label"])) for l in labs]
        self.takes = []
        for i, l in enumerate(labs):
            if l.get("gesture") and l.get("stroke"):
                t1 = float(labs[i + 1]["t0"]) if i + 1 < len(labs) else float(self.scn.duration)
                if float(l["stroke"][1]) <= self.duration:
                    self.takes.append(Take(str(l["label"]), float(l["t0"]), float(l["stroke"][0]), float(l["stroke"][1]), t1))
        self.rss_marks = []                                      # (frame, perf_counter, RSS MB) after frames 0 and 5
        self.timings = SimTimings(radar_ms={n: [] for n in self.names}, dsp_ms={n: [] for n in self.names})
        r = self.cfg.radars[0]
        self.info = {"preset": str(preset), "profile": r.sensor_id, "fps": self.fps, "chirps": r.num_chirps, "samples": r.num_samples,
                     "rx": len(r.rx_layout), "radars": self.names, "character": str(self.cfg.character_glb), "classes": list(classes),
                     "reps": reps, "seed": seed, "protocol": protocol, "scenario_s": round(float(self.scn.duration), 2),
                     "bench_s": round(self.duration, 2), "frames": self.n_frames, "takes": len(self.takes), "build_s": round(self.build_s, 2)}
        log(f"[sim] {self.info}")

    def label_at(self, t):
        cur = "Idle"
        for t0, lab in self.labels:
            if t >= t0:
                cur = lab
        return cur

    def render(self, k):
        """-> (t, [map_radar1 (3, 32, 32) float32, map_radar2])"""
        t = k / self.fps; tm = self.timings; c0 = time.process_time()
        a = time.perf_counter(); v, dv = self.eng.body(t, True); b = time.perf_counter(); tm.body_ms.append((b - a) * 1e3)
        maps = []
        for n in self.names:
            a = time.perf_counter(); raw, _ = self.eng.radars[n].frame(v, dv); b = time.perf_counter()
            m = self._pre([self.algos[n].compute_doppler_map(raw[i].astype(np.float64), i) for i in range(raw.shape[0])])[:3]
            c = time.perf_counter()
            tm.radar_ms[n].append((b - a) * 1e3); tm.dsp_ms[n].append((c - b) * 1e3)
            if not np.isfinite(m).all():
                raise FloatingPointError(f"{n}: non-finite range-Doppler map at t={t:.2f} s")
            maps.append(np.ascontiguousarray(m, dtype=np.float32))
        tm.frame_ms.append(sum(x[-1] for x in (tm.body_ms, *tm.radar_ms.values(), *tm.dsp_ms.values())))
        tm.cpu_ms.append((time.process_time() - c0) * 1e3)
        self.last = (k, t, v, maps)                              # for screenshots
        if k in (0, 5) and not any(m[0] == k for m in self.rss_marks):
            try:
                import psutil
                self.rss_marks.append((k, time.perf_counter(), round(psutil.Process().memory_info().rss / 2 ** 20, 1)))
            except Exception:
                pass
        return t, maps

    # ------------------------------------------------------------------ memory
    def footprint(self):
        """Resident data of this simulator instance: numpy arrays held by the radars, avatar and environment (MB)."""
        def nbytes(obj, depth=0, seen=None):
            seen = seen if seen is not None else set()
            if id(obj) in seen or depth > 3:
                return 0
            seen.add(id(obj))
            if isinstance(obj, np.ndarray):
                return obj.nbytes
            try:
                import torch
                if isinstance(obj, torch.Tensor):
                    return obj.element_size() * obj.nelement()
            except Exception:
                pass
            if isinstance(obj, dict):
                return sum(nbytes(v, depth + 1, seen) for v in obj.values())
            if isinstance(obj, (list, tuple)):
                return sum(nbytes(v, depth + 1, seen) for v in obj[:5000])
            if hasattr(obj, "__dict__") and not isinstance(obj, type):
                return sum(nbytes(v, depth + 1, seen) for v in vars(obj).values())
            return 0
        e = self.eng; mb = lambda x: round(x / 2 ** 20, 2)
        out = {"radars_mb": {n: mb(nbytes(e.radars[n])) for n in self.names}, "avatar_mb": mb(nbytes(e.avatar)),
               "environment_mb": mb(nbytes(e.env)), "dsp_state_mb": {n: mb(nbytes(self.algos[n])) for n in self.names}}
        try:
            out["avatar_vertices"] = int(len(e.avatar.base_verts)) if hasattr(e.avatar, "base_verts") else int(self.last[2].shape[0])
            out["avatar_triangles"] = int(len(e.avatar.tris))
        except Exception:
            pass
        try:
            out["static_facets"] = int(len(e.static_facets[0])) if isinstance(e.static_facets, (tuple, list)) else int(len(e.static_facets))
        except Exception:
            pass
        out["total_mb"] = round(sum(v if isinstance(v, (int, float)) else sum(v.values()) for k, v in out.items() if k.endswith("_mb")), 2)
        return out

    def probe_frame_memory(self, k):
        """Peak Python / numpy heap (tracemalloc) while rendering one frame (both radars + DSP). Timings are not recorded."""
        import tracemalloc
        tm = self.timings; keep = {id(l): len(l) for l in (tm.body_ms, tm.frame_ms, tm.cpu_ms, *tm.radar_ms.values(), *tm.dsp_ms.values())}
        tracemalloc.start(); tracemalloc.reset_peak()
        try:
            self.render(min(k, self.n_frames - 1))
            cur, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        for l in (tm.body_ms, tm.frame_ms, tm.cpu_ms, *tm.radar_ms.values(), *tm.dsp_ms.values()):
            del l[keep[id(l)]:]
        return {"frame_peak_heap_mb": round(peak / 2 ** 20, 2), "frame_retained_heap_mb": round(cur / 2 ** 20, 2),
                "note": "tracemalloc: Python + numpy allocations (torch tensors not included)"}


class SimDualRadarSession:
    """Duck type of radar_utils.DualRadarSession (what gestureEdge.gui.Worker uses): read_tensors(), read_slot(idx),
    slots[i].available, _miss_streak, status_text, context manager."""

    def __init__(self, source: SimRadarSource, stop_event: threading.Event, pace="virtual", jitter_ms=0.0, ahead=8,
                 profiler=None, seed=0):
        import torch
        self._torch = torch
        self.src = source; self.stop_event = stop_event; self.pace = pace; self.jitter_ms = float(jitter_ms)
        self.slots = [SimpleNamespace(available=True), SimpleNamespace(available=True)]
        self._miss_streak = [0, 0]
        self._last = [None, None]
        self.k = -1                      # index of the newest frame handed to the worker
        self.t = 0.0
        self.exhausted = False
        self.delivered = 0
        self.wait_ms = []                # realtime: worker waited for a frame (sim slower than due time -> late)
        self.late_ms = []                # realtime: frame ready after its due time by ...
        self.worker_ms = []              # virtual: worker time between two reads (preprocess + DSP + model + panels)
        self.worker_cpu_ms = []          # same, process CPU time
        self._c_ret = None
        self._t_ret = None
        self._rng = np.random.default_rng([seed, 7])
        self._prof = profiler
        self._q = [queue.Queue(maxsize=ahead), queue.Queue(maxsize=ahead)]
        self._thread = None
        self.error = None
        self.snap = None                 # Snapshotter (virtual pacing: taken here, between frames, time excluded)

    # --- context manager / status (DualRadarSession API)
    def __enter__(self):
        if self.pace == "realtime":
            self._t0 = time.perf_counter() + 0.5
            self._thread = threading.Thread(target=self._produce, name="discosim-producer", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self.stop_event.set()
        return False

    @property
    def status_text(self):
        return f"radar1=sim/{'live' if self._miss_streak[0] == 0 else 'stale'} radar2=sim/{'live' if self._miss_streak[1] == 0 else 'stale'} " \
               f"t={self.t:.1f}s k={self.k + 1}/{self.src.n_frames}"

    def diagnose(self):
        return self.status_text

    def set_mirror_radar2(self, enabled):
        pass

    def set_range_limits(self, *a):
        pass

    # --- frames
    def _finish(self):
        self.exhausted = True; self._miss_streak = [1, 1]; self.stop_event.set()

    def read_tensors(self):
        if self.pace == "realtime":
            a, b = self.read_slot(0), self.read_slot(1)
            return a[0], b[0]
        now = time.perf_counter()
        if self._t_ret is not None:
            self.worker_ms.append((now - self._t_ret) * 1e3)
            self.worker_cpu_ms.append((time.process_time() - self._c_ret) * 1e3)
        if self.snap is not None and self.snap.due(self.k):     # worker has processed frame k: GUI state is current
            pp = getattr(self, "pause_prof", None)
            if pp is not None: pp.disable()
            self.snap.take(self.k)
            if pp is not None: pp.enable()
        if self.exhausted or self.k + 1 >= self.src.n_frames or self.stop_event.is_set():
            self._finish(); return tuple(self._last)
        k = self.k + 1
        try:
            t, maps = self.src.render(k)
        except Exception as ex:
            self.error = ex; self._finish(); return tuple(self._last)
        self.k, self.t = k, t
        self._last = [self._torch.from_numpy(m) for m in maps]
        self._miss_streak = [0, 0]; self.delivered += 1
        self._t_ret = time.perf_counter(); self._c_ret = time.process_time()
        return tuple(self._last)

    def _produce(self):
        prof = self._prof
        try:
            if prof is not None:
                prof.enable()
            for k in range(self.src.n_frames):
                if self.stop_event.is_set():
                    break
                t, maps = self.src.render(k)
                due = self._t0 + t + (abs(self._rng.normal(0, self.jitter_ms)) / 1e3 if self.jitter_ms > 0 else 0.0)
                ready = time.perf_counter()
                self.late_ms.append(max(0.0, (ready - due) * 1e3))
                for i, m in enumerate(maps):
                    while not self.stop_event.is_set():
                        try:
                            self._q[i].put((k, t, due + 0.001 * i, m), timeout=0.2); break
                        except queue.Full:
                            continue
        except Exception as ex:
            self.error = ex
        finally:
            if prof is not None:
                prof.disable()
            for q in self._q:
                try:
                    q.put(None, timeout=1.0)
                except queue.Full:
                    pass

    def read_slot(self, idx):
        """(tensor, fresh); realtime: blocks until the next frame of this radar is due."""
        if self.pace != "realtime":
            if idx == 0:
                a, _ = self.read_tensors()
                return a, self._miss_streak[0] == 0
            return self._last[1], self._miss_streak[1] == 0
        a = time.perf_counter()
        try:
            item = self._q[idx].get(timeout=30.0)
        except queue.Empty:
            item = None
        if item is None:
            self._finish(); return self._last[idx], False
        k, t, due, m = item
        now = time.perf_counter()
        if due > now:
            time.sleep(due - now)
        self.wait_ms.append((time.perf_counter() - a) * 1e3)
        self._last[idx] = self._torch.from_numpy(m)
        self._miss_streak[idx] = 0
        if idx == 0:
            self.k, self.t = k, t; self.delivered += 1
        return self._last[idx], True
