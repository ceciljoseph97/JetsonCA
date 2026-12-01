#!/usr/bin/env bash
# Build the install-free simulation benchmark ON the Jetson (aarch64), with the Python environment that already has
# JetPack's CUDA torch (e.g. the miniforge env JetsonCA runs in). PyInstaller cannot cross-build, so this runs on the
# Jetson itself; the result matches its Ubuntu / JetPack / glibc automatically.
#
#   conda activate <env with JetPack torch>                     # e.g. lecture_radar_systems (Python 3.10)
#   ci/sim_bench/build_bundle_jetson.sh --discosim-root ~/DiscoSim
#   -> dist/multimodalhar-simbench-linux-arm64/sim_bench/  (+ .tar.gz), then a 30 s smoke run of the frozen binary
#
# torch and numpy are pinned to what the environment has: pip never replaces JetPack's CUDA torch or moves numpy
# (a numpy 2 under a numpy-1 torch breaks it). VTK (camera render): installed if pip has an aarch64 wheel for this
# Python; without it the bundle is built radar-only (run it with --camera off).
# Options: --discosim-root DIR (DiscoSim checkout or unpacked DiscoSim pack; default ../DiscoSim, ../../DiscoSim)
#          --python PY (default: python3 of the active environment)   --no-smoke
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
PY=python3; DS=""; SMOKE=1
while [ $# -gt 0 ]; do
  case "$1" in
    --discosim-root) DS=$2; shift ;; --python) PY=$2; shift ;; --no-smoke) SMOKE=0 ;;
    -h|--help) sed -n 2,17p "$0"; exit 0 ;; *) echo "unknown option $1"; exit 2 ;;
  esac; shift
done
if [ -z "$DS" ]; then
  for c in "$ROOT/../DiscoSim" "$ROOT/../../DiscoSim"; do [ -f "$c/discosim/__init__.py" ] && DS=$c && break; done
fi
[ -n "$DS" ] && [ -f "$DS/discosim/__init__.py" ] || { echo "DiscoSim not found: pass --discosim-root <DiscoSim folder or unpacked pack>"; exit 1; }
DS=$(cd "$DS" && pwd)

echo "== environment"
"$PY" - <<'EOF'
import platform, sys
print("python", sys.version.split()[0], platform.machine(), sys.prefix)
assert sys.version_info >= (3, 10), "Python >= 3.10 needed (JetsonCA's miniforge env is 3.10)"
try:
    import torch
except ImportError:
    sys.exit("torch is not installed in this environment: install JetPack's CUDA torch wheel first (see JetsonCA/README.md)")
print("torch", torch.__version__, "| CUDA", torch.cuda.is_available(), torch.version.cuda,
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU visible (bench runs on CPU)")
EOF
CONS=$(mktemp); trap 'rm -f "$CONS"' EXIT
"$PY" - "$CONS" <<'EOF'
import sys, importlib.metadata as md
pins = []
for d in ("torch", "torchvision", "numpy"):
    try: pins.append(f"{d}=={md.version(d)}")
    except md.PackageNotFoundError: pass
open(sys.argv[1], "w").write("\n".join(pins) + "\n"); print("pinned:", ", ".join(pins))
EOF

echo "== dependencies (torch / numpy pinned)"
"$PY" -m pip install -c "$CONS" "pyinstaller>=6.6" scipy opencv-python-headless pyyaml pillow matplotlib psutil imageio h5py pyzmq
if ! "$PY" -m pip install -c "$CONS" "pyvista>=0.43" vtk; then
  echo "WARNING: no VTK / pyvista for this Python on aarch64 -> radar-only bundle (run it with --camera off)"
fi
"$PY" -c "import torch, numpy; print('still: torch', torch.__version__, '| numpy', numpy.__version__, '| CUDA', torch.cuda.is_available())"
"$PY" -c "import torchvision; print('torchvision', torchvision.__version__)" 2>/dev/null || \
  echo "WARNING: no torchvision (install JetPack's matching torchvision): the har_sim benchmark (person detector) will not run"

echo "== DiscoSim scene assets (CC0 textures; needs internet once, skipped when present)"
(cd "$DS" && for env in raum241_sample lab_room; do "$PY" -m discosim.env.assets "$env" >/dev/null || echo "warning: assets for $env not fetched"; done)

echo "== bundle"
cd "$ROOT"
"$PY" ci/sim_bench/build_bundle.py --discosim-root "$DS"
B=$(ls -d dist/*-simbench-linux-*/sim_bench | head -1)
echo "bundle: $ROOT/$B"

if [ "$SMOKE" = 1 ]; then
  echo "== smoke run of the frozen binary (30 s simulated)"
  CAM=""; "$PY" -c "import pyvista" 2>/dev/null || CAM="--camera off"
  PRE=""; if [ -z "${DISPLAY:-}" ] && [ -z "$CAM" ]; then
    if command -v xvfb-run >/dev/null 2>&1; then PRE="xvfb-run -a"; else CAM="--camera off"; echo "(no display and no xvfb-run: smoke without camera)"; fi
  fi
  $PRE "$B/sim_bench" --minutes 0.5 --micro-iters 3 --screenshots-every 0 $CAM --out "$B/sim_bench_out_smoke"
  rm -rf "$B/sim_bench_out_smoke"
fi
echo "done. Run:  $B/sim_bench --minutes 3 --device cuda --torch-profile     (report: $B/sim_bench_out/latest/index.html)"
