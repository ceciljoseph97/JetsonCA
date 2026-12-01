"""Sensor and scene configuration. Defaults reproduce the Infineon BGT60TR13C at 60 GHz
('safe' profile, exact chirp sequence from ifxradarsdk.sequence_from_metrics); every field can be changed
in the GUI or in a YAML / JSON file (configs/simulation_config.yaml).

Two file forms are accepted:
  explicit  {"radars": [{...all RadarConfig fields...}], "camera": {...}, ...}         (what Save config writes)
  registry  {"sensors": {"radars": [{"sensor": "bgt60tr13c_safe", "name": ..., "position": ...}], "camera": {...}}}
            -> parameters come from the sensor knowledge base (core/registry.py), any field can be overridden."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
import json, math
from pathlib import Path

C0 = 299_792_458.0
HERE = Path(__file__).resolve().parents[1]


@dataclass
class RadarConfig:
    name: str = "radar1"
    sensor_id: str = "bgt60tr13c_safe"    # registry entry this config started from ("" = hand-made)
    model: str = "BGT60TR13C"
    profile: str = "safe"
    f0_hz: float = 60.250346e9            # chirp start
    f1_hz: float = 61.249654e9            # chirp end
    num_chirps: int = 32
    chirp_rep_s: float = 503.5566e-6
    num_samples: int = 64
    sample_rate_hz: float = 1.0e6
    frame_rate_hz: float = 3.0
    num_tx: int = 1                       # > 1: TDM MIMO - chirps cycle TX1..TXn, num_chirps = chirps per TX (loops)
    # RX positions in the antenna plane [m] (x = right, y = up), lambda/2 L-shape like the BGT60TR13C
    rx_layout: list = field(default_factory=lambda: [[0.0, 0.0], [0.0, -0.002467], [-0.002467, 0.0]])   # BGT60TR13C board: RX2 below, RX3 left of RX1 (measured on the Infineon data set, 2026-11-25)
    rx_phase_rad: list = field(default_factory=list)   # fixed per-RX phase offset of the received IF [rad] (uncalibrated board channels); [] = none
    tx_layout: list = field(default_factory=lambda: [[0.0, 0.0]])   # TX positions (virtual array = TX + RX; used from Phase 2.3)
    if_mode: str = "real"                 # "real" (BGT60: real IF, Rmax = fs/2 c / 2S) | "complex1x" (TI: complex IF, Rmax = fs c / 2S)
    tx_power_dbm: float = 5.0
    nf_db: float = 28.0                   # effective, fitted to real BGT60 walking clips
    snr_cap_db: float = 10.0
    leak_db: float = -45.0
    fov_deg: float = 80.0
    beam_exponent: float = 2.0            # cos^n element pattern for the fast model
    position: list = field(default_factory=lambda: [0.0, 0.0, 0.80])
    look_at: list = field(default_factory=lambda: [3.0, 0.15, 1.05])
    output_32x32: bool = True             # also produce the BGT training format (min-max 3x32x32)
    # fast-model propagation extras
    multipath: bool = False               # first-order body<->plane bounces (image method) in the fast model
    multipath_gamma: float = 0.35         # plane reflection amplitude coefficient
    multipath_planes: list = field(default_factory=lambda: ["floor", "wall_back", "wall_left", "wall_right"])
    clutter_scale: float = 1.0            # scales static room/furniture reflections
    clutter_flicker: float = 0.0          # per-frame random amplitude change of static clutter (MTI residue), fraction
    chirp_jitter: float = 0.0             # slow-time amplitude jitter of the whole IF per chirp (oscillator phase noise / supply
                                          # ripple): turns strong static returns (leakage, body, furniture) into MTI residue = the
                                          # Doppler skirt around zero and the near-range floor of real BGT60 maps; std, fraction
    chirp_jitter_rho: float = 0.9         # chirp-to-chirp correlation of that jitter (AR(1)): higher = skirt closer to zero Doppler
    hand_gain: float = 1.0                # reflectivity of forearm + hand facets relative to the rest of the body (a palm facing the
                                          # radar is a strong, near-specular reflector at 60 GHz; the body model is uniform otherwise)
    noise_frame_rho: float = 0.0          # frame-to-frame correlation of the noise floor (AR(1)); real BGT60 floors change less
                                          # between frames than white noise (slow interference, MTI-filtered residue)

    # derived quantities
    @property
    def fc_hz(self): return 0.5 * (self.f0_hz + self.f1_hz)
    @property
    def bandwidth_hz(self): return self.f1_hz - self.f0_hz
    @property
    def wavelength_m(self): return C0 / self.fc_hz
    @property
    def ramp_s(self): return self.num_samples / self.sample_rate_hz
    @property
    def slope_hz_s(self): return self.bandwidth_hz / self.ramp_s
    @property
    def range_res_m(self): return C0 / (2 * self.bandwidth_hz)
    @property
    def complex_if(self): return self.if_mode == "complex1x"
    @property
    def max_range_m(self):                                                      # real IF: fs / 2 usable; complex IF: fs
        return (self.sample_rate_hz if self.complex_if else self.sample_rate_hz / 2) * C0 / (2 * self.slope_hz_s)
    @property
    def chirp_period_tx_s(self): return self.chirp_rep_s * max(1, int(self.num_tx))   # same-TX repetition (TDM MIMO)
    @property
    def v_max_m_s(self): return self.wavelength_m / (4 * self.chirp_period_tx_s)
    @property
    def v_res_m_s(self): return self.wavelength_m / (2 * self.num_chirps * self.chirp_period_tx_s)
    @property
    def burst_s(self): return self.num_chirps * self.chirp_period_tx_s
    @property
    def has_rd32(self):
        """BGT HAR / gesture training tensor (3 x 32 x 32 min-max) applies: real IF, 3 RX, product enabled."""
        return bool(self.output_32x32) and not self.complex_if and len(self.rx_layout) == 3

    def check(self):
        msgs = []
        if self.burst_s > 1.0 / self.frame_rate_hz:
            msgs.append(f"chirp burst {self.burst_s*1e3:.1f} ms longer than frame period {1e3/self.frame_rate_hz:.1f} ms")
        if self.ramp_s > self.chirp_rep_s:
            msgs.append("ramp longer than chirp repetition time")
        if not (0 < self.f0_hz < self.f1_hz):
            msgs.append("f0 must be below f1")
        if self.if_mode not in ("real", "complex1x"):
            msgs.append(f"if_mode '{self.if_mode}' unknown (real | complex1x)")
        return msgs

    def summary(self):
        mimo = f", {self.num_tx}TX x {len(self.rx_layout)}RX TDM" if self.num_tx > 1 else ""
        cplx = ", complex IF" if self.complex_if else ""
        return (f"{self.model}/{self.profile}: fc {self.fc_hz/1e9:.2f} GHz, B {self.bandwidth_hz/1e9:.2f} GHz, "
                f"dR {self.range_res_m*100:.1f} cm, Rmax {self.max_range_m:.2f} m, "
                f"vmax {self.v_max_m_s:.2f} m/s, dv {self.v_res_m_s:.3f} m/s, {self.frame_rate_hz:g} Hz{mimo}{cplx}")

    def to_dict(self):
        return asdict(self)

    def sionna_chirp(self):
        """Chirp dict in the format of scenes/*/rig.json['chirp'] (used by sim_radar.py)."""
        return dict(num_chirps=self.num_chirps, chirp_rep_s=self.chirp_rep_s, num_samples=self.num_samples,
                    sample_rate_hz=self.sample_rate_hz, f0_hz=self.f0_hz, f1_hz=self.f1_hz,
                    num_rx=len(self.rx_layout), frame_rate_hz=self.frame_rate_hz)


# exact BGT60TR13C sequences (ifxradarsdk DeviceFmcw.sequence_from_metrics, 2026-11-04)
BGT60_PROFILES = {
    "safe": dict(f0_hz=60.250346e9, f1_hz=61.249654e9, num_chirps=32, chirp_rep_s=503.5566e-6, num_samples=64,
                 sample_rate_hz=1.0e6, frame_rate_hz=3.0),
    "balanced": dict(f0_hz=60.000519e9, f1_hz=61.499481e9, num_chirps=64, chirp_rep_s=493.4855e-6, num_samples=64,
                     sample_rate_hz=1.0e6, frame_rate_hz=5.0),
    # SDK asks for 57.75-63.75 GHz; the device clamps to its RF range 58.0-63.5 GHz (radar_bgt.configure_bgt_device)
    "gesture": dict(f0_hz=58.0e9, f1_hz=63.5e9, num_chirps=256, chirp_rep_s=411.2379e-6, num_samples=128,
                    sample_rate_hz=2.5e6, frame_rate_hz=5.0),
    "live_20hz": dict(f0_hz=60.250346e9, f1_hz=61.249654e9, num_chirps=32, chirp_rep_s=503.5566e-6, num_samples=64,
                      sample_rate_hz=1.0e6, frame_rate_hz=20.0),
}


def _profiles_from_registry():
    """Chirp presets of the BGT60TR13C entries in the sensor registry (the registry is the source of truth;
    the literal BGT60_PROFILES above are the SDK values it was generated from, and a test keeps them equal)."""
    try:
        from discosim.core import registry
        keys = ("f0_hz", "f1_hz", "num_chirps", "chirp_rep_s", "num_samples", "sample_rate_hz", "frame_rate_hz")
        out = {s["preset"]: {k: s["params"][k] for k in keys} for s in registry.entries().values()
               if s["type"] == "radar" and s["model"] == "BGT60TR13C"}
        return out or dict(BGT60_PROFILES)
    except Exception:
        return dict(BGT60_PROFILES)


BGT60_SDK_REFERENCE = dict(BGT60_PROFILES)
BGT60_PROFILES = _profiles_from_registry()


def bgt60(name="radar1", profile="safe", **kw):
    c = RadarConfig(name=name, profile=profile, sensor_id=f"bgt60tr13c_{profile}", **BGT60_PROFILES[profile])
    for k, v in kw.items(): setattr(c, k, v)
    return c


@dataclass
class CameraConfig:
    name: str = "camera_rgb"
    sensor_id: str = "rgb_webcam_224"
    width: int = 224
    height: int = 224
    hfov_deg: float = 64.0
    fps: float = 7.4                      # recorded webcam rate; live view runs as fast as it can
    position: list = field(default_factory=lambda: [0.0, 0.06, 0.86])
    look_at: list = field(default_factory=lambda: [3.0, 0.1, 1.65])


    def intrinsics(self):
        fx = (self.width / 2) / math.tan(math.radians(self.hfov_deg) / 2); fy = fx
        return {"fx": fx, "fy": fy, "cx": self.width / 2, "cy": self.height / 2,
                "vfov_deg": math.degrees(2 * math.atan((self.height / 2) / fy))}


@dataclass
class DepthConfig:
    """Depth camera; pose follows camera_rgb unless position/look_at are set (RGB-D rig)."""
    name: str = "depth"
    sensor_id: str = "depth_rgbd_224"
    enabled: bool = True
    width: int = 224
    height: int = 224
    hfov_deg: float = 64.0
    max_range_m: float = 8.0
    noise_k: float = 0.0015               # sigma = k * z^2 [m] (structured-light / ToF-like)
    position: list | None = None
    look_at: list | None = None


@dataclass
class ThermalConfig:
    """LWIR thermal camera (radiometric, deg C per pixel); pose follows camera_rgb unless set."""
    name: str = "thermal"
    sensor_id: str = "thermal_lwir_160"
    enabled: bool = True
    width: int = 160
    height: int = 120
    hfov_deg: float = 57.0
    netd_k: float = 0.05                  # noise-equivalent temperature difference
    blur_px: float = 0.8                  # optics / detector MTF
    t_min_c: float = 15.0
    t_max_c: float = 40.0
    ambient_c: float = 21.0
    position: list | None = None
    look_at: list | None = None


@dataclass
class SimConfig:
    radars: list = field(default_factory=lambda: [bgt60("radar1"), bgt60("radar2", position=[0.35, -1.9, 0.90],
                                                                        look_at=[2.6, 0.15, 1.0])])
    camera: CameraConfig = field(default_factory=CameraConfig)
    depth: DepthConfig = field(default_factory=DepthConfig)
    thermal: ThermalConfig = field(default_factory=ThermalConfig)
    environment: str = "lab_room"          # discosim/env/specs/<name>.json (visual + radio scene)
    scene_dir: str = ""                    # Sionna scene; empty = built from the environment (scenes/<env>_char)
    character_glb: str = "assets/dad_bod/dad_bod.glb"
    character_height_m: float = 1.75
    out_root: str = "../Crossattention/data/har_sim"    # relative to the repository root
    model_config: str = "configs/model_config.yaml"     # default model for Run > Attach model
    models: list = field(default_factory=list)          # model configs attached automatically on start (Run > Attach)
    devices: dict = field(default_factory=lambda: {"radar": "auto", "sionna": "auto"})   # core/devices.py: auto | cuda | cpu | llvm
    foot_ik: bool = True                   # lock planted feet with two-bone leg IK (no foot sliding)

    scenario: dict | None = None           # GUI scenario: {"start": {...}, "steps": [...]} (saved with the config)
    gui: dict | None = None                # GUI state: viewport camera, monitor mode, loop, ZeroMQ port
    timing: dict = field(default_factory=dict)   # sensor timing (core/timing.py): {profile: ideal | realistic | <preset>, seed, sensors: {...}}
    idle_motion: dict = field(default_factory=dict)   # avatar/idle.py: breathing, sway, looking around ({} = defaults, on)

    KEYS = ("environment", "scene_dir", "character_glb", "character_height_m", "out_root", "foot_ik", "model_config", "models", "devices", "scenario", "gui", "timing", "idle_motion")

    def to_dict(self):
        return {"radars": [r.to_dict() for r in self.radars], "camera": asdict(self.camera),
                "depth": asdict(self.depth), "thermal": asdict(self.thermal), **{k: getattr(self, k) for k in self.KEYS}}

    @staticmethod
    def from_dict(d):
        d = dict(d)
        if "sensors" in d:                                             # registry form -> explicit form
            d.update(_resolve_sensors(d.pop("sensors")))
        ch = d.pop("character", None)
        if isinstance(ch, str): ch = {"name": ch}
        if isinstance(ch, dict) and ch.get("name"):                    # registry name (core/characters.py)
            from discosim.core import characters
            glb, h = characters.resolve(ch["name"])
            d.setdefault("character_glb", glb); d.setdefault("character_height_m", ch.get("height_m", h))
            d.setdefault("foot_ik", ch.get("foot_ik", True))
        elif isinstance(ch, dict):
            d.setdefault("character_glb", ch.get("glb", "assets/dad_bod/dad_bod.glb"))
            d.setdefault("character_height_m", ch.get("height_m", 1.75)); d.setdefault("foot_ik", ch.get("foot_ik", True))
        def mk(cls, x):
            return cls(**{k: v for k, v in (x or {}).items() if k in cls.__dataclass_fields__})
        return SimConfig(radars=[mk(RadarConfig, r) for r in d["radars"]], camera=mk(CameraConfig, d.get("camera")),
                         depth=mk(DepthConfig, d.get("depth")), thermal=mk(ThermalConfig, d.get("thermal")),
                         **{k: d[k] for k in SimConfig.KEYS if k in d})

    def save(self, path):
        def plain(x):                                                   # numpy scalars / arrays -> plain JSON / YAML types
            if hasattr(x, "tolist"): return x.tolist()
            raise TypeError(type(x))
        path = Path(path); d = json.loads(json.dumps(self.to_dict(), default=plain))
        if path.suffix.lower() in (".yaml", ".yml"):
            import yaml
            path.write_text("# DiscoSim simulation config (explicit form, written by Save config)\n" + yaml.safe_dump(d, sort_keys=False))
        else:
            path.write_text(json.dumps(d, indent=1))

    @staticmethod
    def load(path):
        path = Path(path)
        if path.suffix.lower() in (".yaml", ".yml"):
            import yaml
            return SimConfig.from_dict(yaml.safe_load(path.read_text()))
        return SimConfig.from_dict(json.loads(path.read_text()))


def _resolve_sensors(sensors):
    """{"radars": [{"sensor": id, **overrides}], "camera": {...}, "depth": {...}, "thermal": {...}} -> explicit dicts."""
    from discosim.core import registry
    out = {}
    def one(x, default_id):
        x = dict(x or {}); sid = x.pop("sensor", x.get("sensor_id") or default_id)
        return asdict(registry.make(sid, **x)) if sid else x
    out["radars"] = [one(r, "bgt60tr13c_safe") for r in sensors.get("radars", [])]
    for k, sid in (("camera", "rgb_webcam_224"), ("depth", "depth_rgbd_224"), ("thermal", "thermal_lwir_160")):
        if k in sensors: out[k] = one(sensors[k], sid)
    return out
