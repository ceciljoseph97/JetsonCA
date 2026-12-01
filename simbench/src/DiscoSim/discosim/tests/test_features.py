"""Build scopes (core/features.py + packaging/presets/*.json): presets consistent, gates behave, and the radar core runs with
every heavy optional library blocked (what a headless radar-only bundle has)."""
import json
import os
import subprocess
import sys
from itertools import product

from discosim import ROOT
from discosim.core import features as F

SCOPES = ("full", "gesture", "multimodal", "radar-only")


def test_presets_resolve():
    out = []
    for scope, window in product(SCOPES, (True, False)):
        p = F.load_preset(scope, window); fs = set(p["features"])
        assert p["scope"] == scope and p["window"] is window
        if window: assert {"gui", "render"} <= fs, (scope, fs)
        else: assert not fs & {"gui", "webcam"}, (scope, fs)
        assert ("models" in fs) == (scope == "full"), f"model attachment only in full: {scope} {fs}"
        if "optical" in fs: assert "render" in fs
        out.append(f"{scope}{'+gui' if window else ''}: {','.join(sorted(fs)) or '-'}")
    assert "render" not in F.load_preset("radar-only", False)["features"], "headless radar-only must not need VTK"
    return "; ".join(out)


def _tracked_sensor_ids(registry):
    """Sensor ids from the built-in registry + configs/sensors files git tracks (all of them outside a git checkout)."""
    ids = {k for k, e in registry.entries(reload=True).items() if e.get("_origin") == "builtin"}
    try:
        files = subprocess.run(["git", "ls-files", "configs/sensors"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    except Exception:
        return set(registry.ids(all_builds=True))
    for f in files:
        ids |= {s["id"] for s in json.loads((ROOT / f).read_text()).get("sensors", [])}
    return ids


def test_presets_content_exists():
    from discosim.core import registry, characters
    from discosim.env.environment import SPECS
    F.reset(F.load_preset("full", True))
    try:
        tracked = _tracked_sensor_ids(registry)                       # git-ignored user sensor files differ per machine
        sensors, chars = tracked, {c["name"] for c in characters.available(include_hidden=True)}
        for scope in SCOPES:
            d = json.loads((F.PRESETS_DIR / f"{scope}.json").read_text()); c = d["content"]
            if c["scenes"] != "*": assert all((SPECS / f"{s}.json").is_file() for s in c["scenes"]), (scope, c["scenes"])
            if c["presets"] != "*": assert all((ROOT / "configs" / "presets" / f"{s}.yaml").is_file() for s in c["presets"]), (scope, c["presets"])
            if c["sensors"] != "*": assert set(c["sensors"]) <= sensors, (scope, set(c["sensors"]) - sensors)
            if c["characters"] != "*": assert set(c["characters"]) <= chars, (scope, set(c["characters"]) - chars)
            for k in ("default_config", ):
                assert d.get(k) and (ROOT / d[k]).is_file(), (scope, k, d.get(k))
            sb = d.get("size_budget_mb") or {}
            assert all(isinstance(sb.get(w, {}).get(o), int) for w in ("gui", "headless") for o in ("linux", "windows")), (scope, sb)
            vp = (d.get("verify") or {}).get("preset")
            assert vp is None or (ROOT / vp).is_file(), (scope, vp)
            assert "lab_room" in (c["scenes"] if c["scenes"] != "*" else ["lab_room"]), f"{scope}: lab_room is the default scene"
    finally:
        F.reset()
    return f"{len(SCOPES)} presets: scenes / presets / sensors / characters / default configs exist"


def test_gates():
    from discosim.core import registry, characters
    from discosim.env.environment import Environment
    F.reset(F.load_preset("gesture", False))
    try:
        for fn, what in ((lambda: Environment.load("raum241_sample"), "scene"), (lambda: F.require("models"), "models"),
                         (lambda: F.require("gui"), "gui"), (lambda: characters.resolve("rb_male_adult_01"), "character")):
            try: fn(); raise AssertionError(f"{what} allowed in the gesture build")
            except F.FeatureDisabled as ex: assert "not in this build" in str(ex), ex
        ids = registry.ids("radar"); assert "iwr6843isk_people_8m" not in ids and "bgt60tr13c_gesture_33hz" in ids, ids
        assert [c["name"] for c in characters.available()] == ["dad_bod"]
        assert characters.resolve("dad_bod")[0].endswith("dad_bod.glb")
    finally:
        F.reset()
    return f"gesture build: refuses raum241 / models / gui / rocketbox; radars {ids}"


BLOCK = """
import sys, importlib.abc
HEAVY = {"pyvista", "vtk", "vtkmodules", "PySide6", "shiboken6", "pyvistaqt", "pyqtgraph", "onnxruntime", "onnx", "mitsuba", "sionna", "drjit", "mediapipe"}
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in HEAVY: raise ImportError(f"blocked: {name}")
sys.meta_path.insert(0, Block())
from discosim.core import features as F
assert F.summary()["features"]["render"] == "off", F.summary()
from discosim.core.config import SimConfig
from discosim.engine import SimEngine
import importlib.util, os
cfg = SimConfig()
if importlib.util.find_spec("torch") is None and os.environ.get("DISCOSIM_ALLOW_NO_TORCH") == "1":
    for r in cfg.radars: r.output_32x32 = False          # torch is required in real builds; this only lets the check run anyway
e = SimEngine(cfg); v, dv = e.body(1.0, True); o = e.radar_frame(e.cfg.radars[0].name, 1.0, v, dv)
try: e.render_camera(t=1.0); raise SystemExit("render allowed")
except F.FeatureDisabled: pass
print("radar core ok", o["rd_db"].shape, "rd32" in o, sorted(m for m in sys.modules if m.split(".")[0] in HEAVY))
"""


def test_radar_core_without_heavy_libraries():
    env = {**os.environ, "DISCOSIM_PROFILE": "radar-only", "DISCOSIM_WINDOW": "0", "PYTHONPATH": str(ROOT)}
    r = subprocess.run([sys.executable, "-c", BLOCK], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, (r.stdout + r.stderr)[-1500:]
    return r.stdout.strip().splitlines()[-1]
