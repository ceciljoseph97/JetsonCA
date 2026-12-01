"""Build features and content: what this DiscoSim build may do and which scenes / presets / sensors / characters it ships.

A build profile (packaging/presets/<scope>.json) names a scope (full | gesture | multimodal | radar-only), a window
switch and the content lists. Where the profile comes from (first match wins):
    discosim/_profile.json       baked into a release bundle / runtime image by scripts/release/build_release.py
    DISCOSIM_PROFILE=<scope>     development: behave like that build (optionally DISCOSIM_WINDOW=0|1)
    (nothing)                    development checkout = scope "full", window on, everything allowed
DISCOSIM_FEATURES=render,gui     narrows the feature set further (never widens it beyond the profile).

A feature is available when the profile allows it AND its libraries are installed:
    has("render")                -> bool
    require("render", "camera")  -> raises FeatureDisabled with the reason (not in this build / extra not installed)
Content (None = no restriction):
    allowed("scenes") -> set | None,  in_build("sensors", "bgt60tr13c_safe") -> bool,  require_content(kind, name)
Only the standard library is used here, so every layer may import this module.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

from discosim import PKG, ROOT

# name -> libraries it needs (import names), features it needs, the pyproject extra that installs them, what it is
FEATURES = {
    "render":  {"modules": ["pyvista", "vtkmodules"], "needs": [], "extra": "render",
                "about": "offscreen OpenGL rendering (pyvista / VTK): optical sensors, 3D viewport, screenshots"},
    "optical": {"modules": [], "needs": ["render"], "extra": "render",
                "about": "optical sensors: RGB camera, depth, thermal"},
    "gui":     {"modules": ["PySide6", "pyvistaqt", "pyqtgraph"], "needs": ["render"], "extra": "gui",
                "about": "the simulator window (Qt)"},
    "models":  {"modules": [], "needs": [], "extra": "har",
                "about": "model attachment: HAR model sessions (TorchScript / ONNX / Crossattention) next to the simulator"},
    "sionna":  {"modules": ["sionna", "mitsuba"], "needs": [], "extra": "sionna",
                "about": "ray-traced radar (Sionna RT); never bundled"},
    "webcam":  {"modules": ["mediapipe"], "needs": ["gui"], "extra": "webcam",
                "about": "webcam hand-gesture control in the GUI"},
}
CONTENT_KINDS = ("scenes", "presets", "sensors", "characters")
PRESETS_DIR = ROOT / "packaging" / "presets"
BAKED = PKG / "_profile.json"


class FeatureDisabled(RuntimeError):
    """A feature or content item this build does not have (scope / window / missing extra)."""


_PROFILE = None


def load_preset(scope, window=None):
    """packaging/presets/<scope>.json resolved for one window setting -> profile dict (used by the build and in dev)."""
    p = PRESETS_DIR / f"{scope}.json"
    if not p.is_file():
        have = sorted(x.stem for x in PRESETS_DIR.glob("*.json")) if PRESETS_DIR.is_dir() else []
        raise FeatureDisabled(f"unknown build scope {scope!r}; have: {', '.join(have) or '(no packaging/presets)'}")
    d = json.loads(p.read_text(encoding="utf-8"))
    return resolve_profile(d, d.get("window_default", True) if window is None else window)


def resolve_profile(preset, window):
    """preset + window switch -> {scope, window, features, content, ...}: window adds gui (+ render), headless drops gui / webcam."""
    feats = set(preset.get("features", []))
    if window:
        feats |= {"gui", "render"}
    else:
        feats -= {"gui", "webcam"}
    for f in list(feats):                                   # features pull in what they need
        feats |= set(FEATURES.get(f, {}).get("needs", []))
    content = {k: (None if preset.get("content", {}).get(k) in (None, "*") else sorted(preset["content"][k])) for k in CONTENT_KINDS}
    return {"scope": preset["scope"], "window": bool(window), "features": sorted(feats), "content": content,
            "verify": preset.get("verify", {}), "description": preset.get("description", ""),
            "default_config": preset.get("default_config")}


def profile():
    """The active build profile (cached)."""
    global _PROFILE
    if _PROFILE is None:
        if BAKED.is_file():
            prof = json.loads(BAKED.read_text(encoding="utf-8")); prof["source"] = "baked"
        elif os.environ.get("DISCOSIM_PROFILE"):
            w = os.environ.get("DISCOSIM_WINDOW")
            prof = load_preset(os.environ["DISCOSIM_PROFILE"], None if w is None else w not in ("0", "false", "no"))
            prof["source"] = "DISCOSIM_PROFILE"
        else:
            prof = {"scope": "full", "window": True, "features": sorted(FEATURES), "source": "development checkout",
                    "content": {k: None for k in CONTENT_KINDS}, "verify": {}, "default_config": None}
        only = os.environ.get("DISCOSIM_FEATURES")
        if only is not None:
            prof["features"] = sorted(set(prof["features"]) & {x.strip() for x in only.split(",") if x.strip()})
        _PROFILE = prof
    return _PROFILE


def reset(prof=None):
    """Tests: forget the cached profile (or set one)."""
    global _PROFILE
    _PROFILE = prof


def _installed(mod):
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def missing(name):
    """-> libraries of this feature (and of the features it needs) that are not installed."""
    f = FEATURES[name]
    out = [m for m in f["modules"] if not _installed(m)]
    for n in f["needs"]:
        out += missing(n)
    return out


def allowed_feature(name):
    if name not in FEATURES:
        raise KeyError(f"unknown feature {name!r}; known: {', '.join(FEATURES)}")
    return name in profile()["features"]


def has(name):
    """True when this build allows the feature and its libraries are installed."""
    return allowed_feature(name) and not missing(name)


def why_not(name):
    """-> None when available, else a one-line reason."""
    p = profile()
    if not allowed_feature(name):
        w = "" if p["window"] or name not in ("gui", "webcam") else " (headless build)"
        return f"'{name}' ({FEATURES[name]['about']}) is not in this build: scope {p['scope']}{w}"
    m = missing(name)
    if m:
        x = FEATURES[name]["extra"]
        return (f"'{name}' needs {', '.join(sorted(set(m)))} (pyproject extra '{x}'): "
                f"uv sync --extra {x} --extra cpu   /   pip install -e .[{x}]")
    return None


def require(name, what=None):
    """Raise FeatureDisabled unless the feature is available. `what`: the thing that needed it (for the message)."""
    r = why_not(name)
    if r:
        raise FeatureDisabled((f"{what}: " if what else "") + r)


def allowed(kind):
    """-> set of names this build ships for a content kind, or None (no restriction)."""
    if kind not in CONTENT_KINDS:
        raise KeyError(f"unknown content kind {kind!r}; known: {', '.join(CONTENT_KINDS)}")
    v = profile()["content"].get(kind)
    return None if v is None else set(v)


def in_build(kind, name):
    a = allowed(kind)
    return a is None or Path(str(name)).stem in a or str(name) in a


def require_content(kind, name):
    if not in_build(kind, name):
        p = profile()
        raise FeatureDisabled(f"{kind[:-1]} '{name}' is not in this build (scope {p['scope']}); "
                              f"this build has: {', '.join(sorted(allowed(kind)))}")


def summary():
    """For `discosim version` / verify: scope, window, each feature's state, content lists."""
    p = profile()
    return {"scope": p["scope"], "window": p["window"], "source": p.get("source"),
            "features": {n: ("on" if has(n) else ("off" if not allowed_feature(n) else "missing: " + ", ".join(missing(n))))
                         for n in FEATURES},
            "content": p["content"]}


if __name__ == "__main__":
    print(json.dumps(summary(), indent=1))
