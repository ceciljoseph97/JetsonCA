"""Sensor knowledge base: discosim/sensors/registry.json (built-in) + configs/sensors/*.json (user / downloaded).

    from discosim.core import registry
    registry.ids("radar")                       -> ['bgt60tr13c_safe', ...]
    registry.make("bgt60tr13c_gesture", name="radar3", position=[...])   -> RadarConfig
    registry.search("infineon 60 ghz")          -> matching entries
    registry.check()                            -> list of spec/param mismatches (empty = consistent)

A sensor entry: {"id", "type" (radar | camera | depth | thermal | future: lidar, imu, uwb ...), "manufacturer", "model",
"preset", "description", "source", "params" (config fields), "specs" (derived / datasheet values)}. New sensor *types*
need a config dataclass + simulator module; new models / presets of an existing type only need a JSON entry.
Pure stdlib + json (Blender-safe)."""
from __future__ import annotations
import json
from pathlib import Path

BUILTIN = Path(__file__).resolve().parents[1] / "sensors" / "registry.json"
USER_DIR = Path(__file__).resolve().parents[2] / "configs" / "sensors"
_CACHE = None


def _load_file(p):
    d = json.loads(Path(p).read_text())
    return d.get("sensors", d if isinstance(d, list) else [d])


def entries(reload=False):
    global _CACHE
    if _CACHE is None or reload:
        out = {}
        for s in _load_file(BUILTIN): s["_origin"] = "builtin"; out[s["id"]] = s
        if USER_DIR.is_dir():
            for f in sorted(USER_DIR.glob("*.json")):
                for s in _load_file(f): s["_origin"] = str(f.name); out[s["id"]] = s       # user entries override built-ins
        _CACHE = out
    return _CACHE


def get(sensor_id):
    try: return entries()[sensor_id]
    except KeyError: raise KeyError(f"unknown sensor '{sensor_id}'; known: {sorted(entries())}") from None


def ids(kind=None, all_builds=False):
    """Sensor ids (of one kind). Only the sensors this build lists (core/features.py) unless all_builds."""
    from discosim.core import features
    return [k for k, s in entries().items() if (kind is None or s["type"] == kind) and (all_builds or features.in_build("sensors", k))]


def search(query, kind=None):
    words = query.lower().split()
    hay = lambda s: " ".join(str(s.get(k, "")) for k in ("id", "type", "manufacturer", "model", "preset", "description")).lower()
    return [s for s in entries().values() if (kind is None or s["type"] == kind) and all(w in hay(s) for w in words)]


def config_class(kind):
    from discosim.core import config as c
    return {"radar": c.RadarConfig, "camera": c.CameraConfig, "depth": c.DepthConfig, "thermal": c.ThermalConfig}[kind]


def make(sensor_id, **overrides):
    """Config dataclass for a registry entry; any field can be overridden (name, position, look_at, ...)."""
    s = get(sensor_id); cls = config_class(s["type"])
    kw = dict(s["params"]); kw.update(overrides)
    if s["type"] == "radar": kw.setdefault("model", s["model"]); kw.setdefault("profile", s.get("preset", "custom"))
    obj = cls(**{k: v for k, v in kw.items() if k in cls.__dataclass_fields__})
    obj.sensor_id = sensor_id
    return obj


def radar_specs(r):
    return {"fc_ghz": r.fc_hz / 1e9, "bandwidth_ghz": r.bandwidth_hz / 1e9, "range_resolution_cm": r.range_res_m * 100,
            "max_range_m": r.max_range_m, "max_velocity_ms": r.v_max_m_s, "doppler_resolution_ms": r.v_res_m_s,
            "chirps_per_frame": r.num_chirps, "samples_per_chirp": r.num_samples, "adc_rate_mhz": r.sample_rate_hz / 1e6,
            "frame_rate_hz": r.frame_rate_hz, "tx_power_dbm": r.tx_power_dbm, "eff_noise_figure_db": r.nf_db, "fov_deg": r.fov_deg}


def check(rtol=2e-3):
    """Every radar entry: specs must equal what the params imply (catches typos in hand-edited / downloaded entries)."""
    bad = []
    for sid in ids("radar"):
        got = radar_specs(make(sid)); want = get(sid).get("specs", {})
        for k, v in want.items():
            if k in got and abs(got[k] - v) > rtol * max(1.0, abs(v)):
                bad.append(f"{sid}.{k}: specs {v} vs params -> {got[k]:.4g}")
    return bad
