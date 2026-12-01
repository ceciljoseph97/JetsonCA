# PyInstaller spec of the DiscoSim release bundles: one parameterised analysis for every scope / window combination
#   DiscoSim(.exe)      GUI (window builds only; windowed on Windows)     discosim-cli(.exe)   console tools (verify, seed, ...)
# Built by scripts/release/build_release.py, which resolves packaging/presets/<scope>.json, fetches the scene assets,
# bakes discosim/_profile.json + _build_info.json and passes the resolved profile in DISCOSIM_BUILD_PROFILE.
# Run directly (no profile): the full build with window.
import json
import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve().parents[1]
if os.environ.get("DISCOSIM_BUILD_PROFILE"):
    P = json.loads(Path(os.environ["DISCOSIM_BUILD_PROFILE"]).read_text())
else:
    sys.path.insert(0, str(ROOT))
    from discosim.core import features as _f
    P = _f.load_preset("full", True)
    P.update(exclude=json.loads((_f.PRESETS_DIR / "full.json").read_text()).get("exclude", {}), polyhaven=None, scenes_resolved=None)
F, C, WINDOW = set(P["features"]), P["content"], P["window"]
print(f"DiscoSim spec: scope {P['scope']}, window {WINDOW}, features {sorted(F)}")

# ---------------------------------------------------------------- what not to analyse
EXCLUDE = list(P["exclude"].get("always", [])) + ([] if WINDOW else list(P["exclude"].get("headless", [])))
EXCLUDE += ["discosim.sionna", "discosim.tests",                                   # never bundled
            "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.Qt3DCore", "PySide6.QtQuick", "PySide6.QtQml"]
if "gui" not in F:
    EXCLUDE += ["discosim.gui"]
if "render" not in F:
    EXCLUDE += ["pyvista", "vtk", "vtkmodules", "pyvistaqt"]
if "models" not in F:
    EXCLUDE += ["onnxruntime", "onnx"]
skip = tuple(x for x in EXCLUDE if x.startswith("discosim."))

# ---------------------------------------------------------------- code
hidden = collect_submodules("discosim", filter=lambda n: not n.startswith(skip))
datas = []
if "render" in F:
    hidden += ["vtkmodules.all", "vtkmodules.util.numpy_support"]; datas += collect_data_files("pyvista")
if "gui" in F:
    hidden += collect_submodules("pyvistaqt") + ["pyqtgraph"]; datas += collect_data_files("pyqtgraph")

# ---------------------------------------------------------------- package data: scene specs of this scope only
scenes = set(P.get("scenes_resolved") or [])
for src, dest in collect_data_files("discosim", excludes=["**/__pycache__/**", "sionna/**", "tests/**"]):
    d = dest.replace("\\", "/")
    if scenes and d.endswith("env/specs") and src.endswith(".json") and Path(src).stem not in scenes:
        continue
    datas.append((src, dest))

# ---------------------------------------------------------------- configs: presets of this scope; model configs only with models
MODEL_CFG = ("model_config.yaml", "model_config_onnx.yaml", "model_config_torchscript.yaml")
for f in sorted((ROOT / "configs").rglob("*")):
    if not f.is_file() or "__pycache__" in f.parts:
        continue
    rel = f.relative_to(ROOT)
    if rel.parts[1] == "presets" and C["presets"] is not None and f.stem not in C["presets"]:
        continue
    if f.name in MODEL_CFG and "models" not in F:
        continue
    datas.append((str(f), str(rel.parent)))

# ---------------------------------------------------------------- assets: motion data, props, the scope's characters and CC0 scene assets
A = ROOT / "assets"
for sub in ("dad_bod", "mocap_cmu", "props"):
    if (A / sub).is_dir():
        datas.append((str(A / sub), f"assets/{sub}"))
for d in sorted((A / "characters").iterdir()) if (A / "characters").is_dir() else []:
    if d.is_dir() and (C["characters"] is None or d.name in C["characters"]):
        datas.append((str(d), f"assets/characters/{d.name}"))
ph = A / "polyhaven"
for d in sorted(ph.iterdir()) if ph.is_dir() else []:
    if d.is_dir() and (P.get("polyhaven") is None or d.name in P["polyhaven"]):
        datas.append((str(d), f"assets/polyhaven/{d.name}"))
if (ph / "README.txt").is_file():
    datas.append((str(ph / "README.txt"), "assets/polyhaven"))
for f in ("README.md", "CREDITS.md"):
    if (ROOT / f).is_file():
        datas.append((str(ROOT / f), "."))

a = Analysis([str(ROOT / "scripts" / "release" / "discosim_entry.py")], pathex=[str(ROOT)], hiddenimports=hidden, datas=datas,
             excludes=EXCLUDE, noarchive=False)
pyz = PYZ(a.pure)
icon = str(A / "discosim.ico") if (A / "discosim.ico").is_file() else None
exes = [EXE(pyz, a.scripts, [], exclude_binaries=True, name="discosim-cli", console=True, icon=icon)]
if WINDOW:
    exes.insert(0, EXE(pyz, a.scripts, [], exclude_binaries=True, name="DiscoSim", console=os.name != "nt", icon=icon))
coll = COLLECT(*exes, a.binaries, a.datas, name="DiscoSim")
