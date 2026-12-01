"""Sensor timing model: when each frame is really captured, when the host sees it, and which frames never arrive.
numpy only. Used by engine.record (frames are rendered at their true capture time, stored with the observed host
timestamp) and by tools/timing_check.py (system-level check of a sensor stack's timing).

Two independent parts per sensor (radar name, "camera_rgb", "depth", "thermal"):
  CLOCK (when frames are captured). Default: every sensor on its OWN free-running clock - own start phase (random within
    one period unless offset_ms is set) and own frequency error (drift; random spread per sensor kind unless drift_ppm is
    set) - i.e. not synchronized. `sync: true` puts a sensor on the system clock (no phase, no drift); `global_sync: true`
    (timing block) does that for every sensor. `trigger: true` (depth / thermal): captured with camera_rgb (RGB-D rig;
    depth's default). On a radar other than radar1, `trigger: true` locks it to radar1 (bench pair: same frame clock and
    USB host path; default under the realistic profile unless offset_ms / drift_ppm are set). `rate_hz` = own sampling
    rate (depth / thermal; radars and camera_rgb use their configured rate).
  TRANSPORT (what the host sees): latency, jitter, spikes, drops, freezes, timestamp resolution - from the timing profile
    (ideal = none, realistic = preset per sensor kind, or a preset name) or the sensor's own `preset`, plus overrides.
Spec fields (also usable directly):

  clock         "system"  sensor captures on the system clock (NTP / PTP synced, or stamped by the host on capture)
                "own"     free-running sensor clock: own start offset and frequency error (drift) against the system
                "follow"  hardware-triggered by another sensor (`leader`): same capture instants (every n-th if slower)
  rate_hz       nominal frame rate (default: the sensor's configured rate)
  offset_ms     start phase / clock offset against the system clock
  drift_ppm     clock frequency error (own clock): +100 ppm = frames come 0.01 % too slowly, i.e. 0.36 s per hour
  drift_sd_ppm  per-sensor random spread of drift_ppm (two sensors of one type never drift the same way)
  random_phase  own clock starts at a random phase within one frame period (free-running sensors), on top of offset_ms
  capture_jitter_ms   jitter of the capture instant itself (trigger / exposure), normally ~0
  latency_ms    fixed part of capture -> host arrival (USB, driver, DSP, network)
  jitter_ms     random part of the latency (gamma distributed, >= 0, mean = jitter_ms)
  jitter_q_ms   random part of the latency as an empirical quantile table (ms at evenly spaced probabilities 0..1,
                inverse-CDF sampled; replaces jitter_ms) - what tools/fit_timing.py fits from real arrival times
  share_host    (follow) arrive together with the leader: leader's host stamp + this sensor's latency / jitter (one USB
                host path, one reader loop), instead of own latency from the shared capture instant
  spike_p, spike_ms   probability / size of latency spikes (OS scheduling, GC, USB retries)
  drop_p, drop_burst  fraction of frames lost, mean length of a loss burst (Gilbert-Elliott)
  freeze_every_s, freeze_s   periodic freezes (thermal flat-field correction): frames in the freeze are lost
  quantize_ms   host timestamp resolution (old Windows timer 15.625 ms; 0 = exact)

A frame k has: t_capture (truth, system time), t_host (observed: arrival stamped by the host, monotonic per sensor),
t_device (the sensor's own clock: k / rate in own-clock seconds), and whether it was dropped."""
from __future__ import annotations
import json, zlib
from pathlib import Path
from dataclasses import dataclass, field, asdict
import numpy as np

PRESETS = {
    "ideal":          {"clock": "system"},
    "synced":         {"clock": "system", "latency_ms": 5.0, "jitter_ms": 2.0},
    # BGT60TR13C over USB, fitted to the real bench by tools/fit_timing.py (BENCH_FIT below): steady frame clock, no
    # drops, no spikes, arrival jitter from the measured quantiles. Drift is the measured frame period against the host
    # (both boards alike: frame-period quantization at 5 Hz rather than crystal error), spread = board / session spread.
    # Absolute latency is not observable from host stamps alone; 12 ms is a prior.
    "bgt60_usb":      {"clock": "own", "drift_ppm": -456.0, "drift_sd_ppm": 3.0, "random_phase": True, "latency_ms": 12.0,
                       "jitter_q_ms": "BENCH_R"},
    # the second board of the bench pair: same frame clock as its leader, arrives with it (measured r2 - r1 quantiles)
    "bgt60_pair":     {"clock": "follow", "leader": "radar1", "share_host": True, "jitter_q_ms": "BENCH_PAIR"},
    # the earlier guess, kept for stress tests: independent clocks, 1 % drops in bursts, 80 ms latency spikes
    "bgt60_usb_stress": {"clock": "own", "drift_sd_ppm": 50.0, "random_phase": True, "latency_ms": 12.0, "jitter_ms": 8.0, "spike_p": 0.01,
                       "spike_ms": 80.0, "drop_p": 0.01, "drop_burst": 1.5},
    "webcam_usb":     {"clock": "own", "drift_sd_ppm": 200.0, "random_phase": True, "latency_ms": 60.0, "jitter_ms": 10.0, "capture_jitter_ms": 3.0,
                       "spike_p": 0.02, "spike_ms": 120.0, "drop_p": 0.02, "drop_burst": 2.0},
    "rgbd_rig":       {"clock": "follow", "leader": "camera_rgb", "latency_ms": 15.0, "jitter_ms": 3.0},
    "thermal_lepton": {"clock": "own", "rate_hz": 8.7, "drift_sd_ppm": 100.0, "random_phase": True, "latency_ms": 40.0, "jitter_ms": 6.0,
                       "freeze_every_s": 180.0, "freeze_s": 0.5, "drop_p": 0.01},
    "windows_host":   {"quantize_ms": 15.625},                       # combine: {"preset": ["bgt60_usb", "windows_host"]}
}
# Fit of the real bench, written by tools/fit_timing.py --write: jitter tables (ms at 1 % steps) + clock numbers + source.
BENCH_FILE = Path(__file__).resolve().parents[2] / "configs" / "timing" / "bgt60_bench.json"
BENCH_FIT: dict = {}


def bench_fit():
    if not BENCH_FIT:
        try: BENCH_FIT.update(json.loads(BENCH_FILE.read_text()).get("tables", {}))
        except (OSError, ValueError): pass
        BENCH_FIT.setdefault("BENCH_R", [0.0, 7.9, 12.1, 15.5, 17.5, 18.9, 20.1, 21.1, 22.1, 23.2, 24.3, 25.2, 26.4, 27.4, 28.4,
                                         29.4, 30.3, 31.3, 32.3, 33.8, 47.5])          # 5 % steps, if the file is missing
        BENCH_FIT.setdefault("BENCH_PAIR", [-1.0, -0.8, -0.7, -0.6, -0.5, -0.4, -0.35, -0.3, -0.2, -0.1, -0.05, 0.0, 0.05,
                                            0.1, 0.25, 0.4, 0.5, 0.6, 0.8, 1.05, 1.5])
    return BENCH_FIT


def jitter_table(q):
    """jitter_q_ms value -> list of ms: a list, or the name of a fitted table in BENCH_FIT."""
    if isinstance(q, str):
        t = bench_fit()
        if q not in t: raise ValueError(f"unknown jitter table '{q}' (have {sorted(t)})")
        return t[q]
    return list(q)


# realistic transport per sensor kind ("profile": "realistic" in the timing block)
REALISTIC = {"radar": "bgt60_usb", "camera_rgb": "webcam_usb", "depth": "rgbd_rig", "thermal": "thermal_lepton"}
# own-clock defaults per kind when not synchronized: drift spread (ppm, 1 sigma); start phase random within one period
CLOCK_SD_PPM = {"radar": 50.0, "camera_rgb": 200.0, "depth": 200.0, "thermal": 100.0}
RADAR_LEADER = "radar1"                                              # radar that other radars lock to (`trigger`)
CLOCK_KEYS = ("clock", "leader", "rate_hz", "offset_ms", "drift_ppm", "drift_sd_ppm", "random_phase")
USER_KEYS = ("sync", "trigger", "preset")


@dataclass
class SensorTiming:
    clock: str = "system"
    leader: str | None = None
    rate_hz: float | None = None
    offset_ms: float = 0.0
    drift_ppm: float = 0.0
    drift_sd_ppm: float = 0.0
    random_phase: bool = False
    capture_jitter_ms: float = 0.0
    latency_ms: float = 0.0
    jitter_ms: float = 0.0
    spike_p: float = 0.0
    spike_ms: float = 0.0
    drop_p: float = 0.0
    drop_burst: float = 1.0
    freeze_every_s: float = 0.0
    freeze_s: float = 0.0
    quantize_ms: float = 0.0
    jitter_q_ms: list | None = None
    share_host: bool = False
    preset: object = None

    @property
    def ideal(self):
        return (self.clock == "system" and not any((self.offset_ms, self.drift_ppm, self.drift_sd_ppm, self.random_phase, self.capture_jitter_ms, self.latency_ms,
                self.jitter_ms, self.jitter_q_ms, self.share_host, self.spike_p, self.drop_p, self.freeze_every_s, self.quantize_ms)))

    def to_dict(self):
        return {k: v for k, v in asdict(self).items() if v not in (None, 0.0, False) or k == "clock"}


def resolve(spec) -> SensorTiming:
    """Spec (dict, preset name, list of presets, or None) -> SensorTiming. Presets first, then explicit keys."""
    if spec is None: return SensorTiming()
    if isinstance(spec, (str, list, tuple)): spec = {"preset": spec}
    d = {}
    pres = spec.get("preset")
    for p in ([pres] if isinstance(pres, str) else list(pres or [])):
        if p not in PRESETS: raise ValueError(f"unknown timing preset '{p}' (have {sorted(PRESETS)})")
        d.update(PRESETS[p])
    d.update({k: v for k, v in spec.items() if k != "preset"})
    st = SensorTiming(**{k: v for k, v in d.items() if k in SensorTiming.__dataclass_fields__}); st.preset = pres
    if st.clock not in ("system", "own", "follow"): raise ValueError(f"timing clock must be system / own / follow, not '{st.clock}'")
    return st


class TimingModel:
    """The `timing:` block of the simulation config:
        timing: {global_sync: false, profile: ideal | realistic | <preset>, seed: 0,
                 sensors: {radar1: {sync: false, offset_ms: 37, drift_ppm: -80}, depth: {trigger: true}, thermal: {rate_hz: 8.7}}}
    Empty block = every sensor on its own unsynchronized clock (random phase, drift spread), ideal transport.
    global_sync = every sensor on the system clock (exact k / rate grid when the transport is ideal too)."""
    def __init__(self, block: dict | None = None):
        b = dict(block or {}); self.profile = b.get("profile", "ideal"); self.seed = int(b.get("seed", 0))
        self.global_sync = bool(b.get("global_sync", False)); self.specs = dict(b.get("sensors") or {})

    @staticmethod
    def kind(name):
        return "radar" if name not in ("camera_rgb", "depth", "thermal") else name

    def user(self, name) -> dict:
        u = self.specs.get(name) or {}
        return {"preset": u} if isinstance(u, (str, list, tuple)) else dict(u)

    def synced(self, name):
        return self.global_sync or bool(self.user(name).get("sync", False))

    def trigger_default(self, name, u=None):
        """Trigger / lock when the user did not set `trigger`: depth rides camera_rgb; under the realistic profile every
        radar but radar1 is locked to radar1 like the bench pair, unless it has its own clock settings."""
        u = self.user(name) if u is None else u; kind = self.kind(name)
        if kind == "depth": return True
        if kind == "radar" and name != RADAR_LEADER:
            return self.profile == "realistic" and "offset_ms" not in u and "drift_ppm" not in u
        return False

    def can_trigger(self, name):
        return self.kind(name) in ("depth", "thermal") or name != RADAR_LEADER

    def triggered(self, name):
        u = self.user(name)
        return (not self.synced(name) and self.can_trigger(name)
                and bool(u.get("trigger", self.trigger_default(name, u))))

    def leader(self, name):
        return "camera_rgb" if self.kind(name) != "radar" else self.user(name).get("leader", RADAR_LEADER)

    def spec(self, name) -> SensorTiming:
        u = self.user(name); kind = self.kind(name); trig = self.triggered(name)
        # transport: the sensor's own preset, else the profile (a locked radar under realistic: the bench pair)
        pres = u.get("preset") or (("bgt60_pair" if kind == "radar" and trig else REALISTIC[kind]) if self.profile == "realistic"
                                   else None if self.profile == "ideal" else self.profile)
        base = resolve(pres).to_dict() if pres else {}
        d = {k: v for k, v in base.items() if k not in CLOCK_KEYS}
        d.update({k: v for k, v in u.items() if k not in USER_KEYS and k not in CLOCK_KEYS})
        # clock
        if self.synced(name):
            d.update(clock="system")
        elif trig:
            d.update(clock="follow", leader=self.leader(name))
        else:                                                         # own clock: drift from the user, else the preset, else per kind
            d.update(clock="own", random_phase="offset_ms" not in u,
                     drift_ppm=float(u.get("drift_ppm", base.get("drift_ppm", 0.0))),
                     drift_sd_ppm=0.0 if "drift_ppm" in u else float(base.get("drift_sd_ppm", CLOCK_SD_PPM[kind])))
            if "offset_ms" in u: d["offset_ms"] = float(u["offset_ms"])
        if u.get("rate_hz") and kind in ("depth", "thermal"): d["rate_hz"] = float(u["rate_hz"])
        st = SensorTiming(**{k: v for k, v in d.items() if k in SensorTiming.__dataclass_fields__}); st.preset = pres
        return st

    @property
    def ideal(self):
        return (self.global_sync and self.profile == "ideal" and
                all(self.spec(n).ideal for n in self.specs))


    def rng(self, name, trial=0):
        return np.random.default_rng([self.seed, trial, zlib.crc32(name.encode())])

    def schedule(self, name, rate_hz, duration, trial=0, leaders=None):
        """Frames of one sensor within [0, duration) of system time.
        -> dict(k, t_capture, t_host, t_device, kept (bool), reason (0 ok, 1 drop, 2 freeze), spec, rate_hz)"""
        st = self.spec(name); rng = self.rng(name, trial)
        f = float(st.rate_hz or rate_hz); T = 1.0 / f
        if st.clock == "follow":
            lead = (leaders or {}).get(st.leader)
            if lead is None: raise ValueError(f"{name}: timing leader '{st.leader}' has no schedule (order / name)")
            step = max(1, int(round(lead["rate_hz"] / f)))
            t_cap = lead["t_capture"][::step].copy(); k = np.arange(len(t_cap)); f = lead["rate_hz"] / step; T = 1.0 / f
            t_dev = k * T; base_host = lead["t_host"][::step].copy() if st.share_host else None
        else:
            ppm = st.drift_ppm + (rng.normal(0, st.drift_sd_ppm) if st.drift_sd_ppm else 0.0)
            scale = 1.0 + ppm * 1e-6 if st.clock == "own" else 1.0
            off = st.offset_ms * 1e-3 + (rng.uniform(0, T) if st.random_phase and st.clock == "own" else 0.0)
            n = int(np.floor((duration - off) / (T * scale) + 1e-9)) + 1 if duration > off else 0
            k = np.arange(max(n, 0)); t_dev = k * T
            t_cap = off + t_dev * scale
            if st.capture_jitter_ms: t_cap = t_cap + rng.normal(0, st.capture_jitter_ms * 1e-3, len(k))
            keep = (t_cap >= 0) & (t_cap < duration); k, t_cap, t_dev = k[keep], t_cap[keep], t_dev[keep]
            base_host = None
        n = len(k)
        lat = np.full(n, st.latency_ms * 1e-3)
        if st.jitter_q_ms:                                            # empirical latency distribution (inverse CDF)
            q = np.asarray(jitter_table(st.jitter_q_ms), float) * 1e-3; lat += np.interp(rng.random(n), np.linspace(0, 1, len(q)), q)
        elif st.jitter_ms: lat += rng.gamma(2.0, st.jitter_ms * 1e-3 / 2.0, n)
        if st.spike_p: lat += (rng.random(n) < st.spike_p) * rng.exponential(st.spike_ms * 1e-3, n)
        t_host = (base_host if base_host is not None else t_cap) + lat
        for i in range(1, n):                                         # a host never sees frames out of order (bunching)
            if t_host[i] <= t_host[i - 1]: t_host[i] = t_host[i - 1] + 1e-4
        if st.quantize_ms: q = st.quantize_ms * 1e-3; t_host = np.floor(t_host / q) * q
        reason = np.zeros(n, np.int8)
        if st.drop_p > 0:                                             # Gilbert-Elliott: bursts of mean length drop_burst
            p_exit = 1.0 / max(st.drop_burst, 1.0); p_enter = st.drop_p * p_exit / max(1e-9, 1.0 - st.drop_p)
            bad = False
            for i in range(n):
                bad = (rng.random() >= p_exit) if bad else (rng.random() < p_enter)
                if bad: reason[i] = 1
        if st.freeze_every_s > 0 and st.freeze_s > 0:
            ph = rng.uniform(0, st.freeze_every_s)
            reason[((t_cap + ph) % st.freeze_every_s) < st.freeze_s] = 2
        return {"name": name, "k": k, "t_capture": t_cap, "t_host": t_host, "t_device": t_dev, "kept": reason == 0,
                "reason": reason, "rate_hz": f, "spec": st,
                "drift_ppm": float(ppm) if st.clock == "own" else 0.0, "offset_s": float(off) if st.clock != "follow" else float(t_cap[0]) if n else 0.0}

    def stack(self, sensors, duration, trial=0):
        """sensors: [(name, rate_hz)] -> {name: schedule}; leaders are scheduled before their followers.
        A follower whose leader is not in the stack falls back to its own clock."""
        out = {}; todo = list(sensors)
        for _ in range(len(todo) + 1):
            rest = []
            for name, rate in todo:
                st = self.spec(name)
                if st.clock == "follow" and st.leader not in out and any(n == st.leader for n, _ in todo): rest.append((name, rate)); continue
                if st.clock == "follow" and st.leader not in out:      # leader not in this stack: own clock instead
                    self.specs[name] = {**self.user(name), "trigger": False}
                out[name] = self.schedule(name, rate, duration, trial, out)
            if not rest: break
            todo = rest
        return out
