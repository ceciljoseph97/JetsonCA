"""DiscoSim - modular radar / camera / depth / thermal simulator for human activity recognition (AI-DISCO).

Layers:  core (configs, sensor registry) -> env (scene, assets, glTF) -> avatar (skinned character, motion, IK)
         -> sensors (radar: fast model, BGT DSP, Sionna RT backend; optical: RGB / depth / thermal; sensor processes)
         -> engine (one sim clock) -> io (dataset, HDF5, ZeroMQ, ROS 2) -> har (model sessions) -> gui
Only numpy is needed to import discosim.core / discosim.avatar.motion (Blender-safe); heavier modules import lazily.
"""
__version__ = "0.16.0"
import os
from pathlib import Path

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent                          # repository root (DiscoSim/)
SIM_DIR = ROOT                             # old name, kept for scripts
ASSETS = ROOT / "assets"
SCENES = ROOT / "scenes"                   # generated Sionna RT scenes (git-ignored)
CONFIGS = ROOT / "configs"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"                 # git-ignored: caches, logs, screenshots
if getattr(__import__("sys"), "frozen", False):   # release bundle (PyInstaller): write next to the executable, not into _internal
    OUTPUTS = Path(__import__("sys").executable).resolve().parent / "outputs"
SCRATCH = OUTPUTS / "_scratch"
INSPECT = OUTPUTS / "inspect"
# Optional sibling project with the recorded data and the trained HAR models (AI-DISCO/4_code/Crossattention).
# Only the HAR "crossattention" backend and data tools use it; the simulator itself is standalone.
CROSS = Path(os.environ.get("DISCOSIM_CROSSATTENTION", ROOT.parent / "Crossattention")).resolve()
DATA = CROSS / "data"
for _d in (SCRATCH, INSPECT):
    try: _d.mkdir(parents=True, exist_ok=True)
    except OSError: pass


def resolve(path, base=ROOT):
    """Paths in configs are relative to the repository root unless absolute."""
    p = Path(path)
    return p if p.is_absolute() else (Path(base) / p).resolve()
