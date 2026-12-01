#!/usr/bin/env bash
# DiscoSim simulation benchmarks on the Jetson Orin (Ubuntu 22.04, aarch64, JetPack CUDA torch).
#
# Builds the install-free sim_bench executables of multimodalhar and gestureedge ON the Jetson (PyInstaller cannot
# cross-build an aarch64 binary on the Windows PC), runs them on the GPU and copies the reports into
# JetsonCA/simbench/reports/<date>_jetson-orin/ so a git push brings them back to the PC.
#
#   cd ~/JetsonCA && git pull
#   conda activate <env with JetPack torch>          # the env JetsonCA runs in (Python 3.10)
#   ./simbench/run_simbench_jetson.sh                # clone / pull, set up, build both executables, run, collect
#
# Options
#   --root DIR       where the three checkouts live (default ~/aidisco_simbench); existing checkouts are pulled
#   --no-pull        use the checkouts as they are (e.g. copied over by USB)
#   --python-only    skip the executables: run ci/sim_bench/sim_bench.py from source (fallback if PyInstaller fails)
#   --no-build       reuse executables built by an earlier run
#   --har-minutes N  multimodalhar scenario length (default 3, as on the PCs)
#   --ge-minutes N   gestureedge scenario length (default 2, as on the PCs)
#   --camera off     no camera rendering (only if VTK / OpenGL do not work on this Jetson)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); JCA=$(cd "$HERE/.." && pwd)
ROOT=$HOME/aidisco_simbench; PULL=1; MODE=exe; BUILD=1; HARMIN=3; GEMIN=2; CAMERA=auto; PY=python3
while [ $# -gt 0 ]; do
  case "$1" in
    --root) ROOT=$2; shift ;; --no-pull) PULL=0 ;; --python-only) MODE=py ;; --no-build) BUILD=0 ;;
    --har-minutes) HARMIN=$2; shift ;; --ge-minutes) GEMIN=$2; shift ;; --camera) CAMERA=$2; shift ;;
    --python) PY=$2; shift ;; -h|--help) sed -n 2,21p "$0"; exit 0 ;; *) echo "unknown option $1"; exit 2 ;;
  esac; shift
done
TAG=$(date +%Y-%m-%d)_jetson-orin
OUT=$HERE/reports/$TAG
LOG=$HERE/reports/${TAG}_run.log
mkdir -p "$ROOT" "$OUT"
exec > >(tee -a "$LOG") 2>&1
echo "[simbench] $(date)  root=$ROOT  mode=$MODE  out=$OUT"

declare -A URL=(
  [DiscoSim]=https://github.com/ceciljoseph97/DiscoSim.git
  [multimodalhar]=https://git.ihp-microelectronics.com/josepcec/multimodalhar.git
  [gestureedge]=https://git.ihp-microelectronics.com/josepcec/gestureedge.git
)
declare -a RESULTS

echo; echo "== 1. checkouts"
for r in DiscoSim multimodalhar gestureedge; do
  if [ -d "$ROOT/$r/.git" ]; then
    [ "$PULL" = 1 ] && (cd "$ROOT/$r" && git pull --ff-only) || true
  elif [ -d "$ROOT/$r" ]; then
    echo "$r: plain folder (no git), used as is"
  else
    git clone "${URL[$r]}" "$ROOT/$r" || { echo "clone of $r failed: copy the folder to $ROOT/$r and rerun with --no-pull"; exit 1; }
  fi
  (cd "$ROOT/$r" && echo "$r @ $(git log --oneline -1 2>/dev/null || echo 'no git')")
done
DS=$ROOT/DiscoSim

echo; echo "== 2. environment"
"$PY" - <<'EOF' || exit 1
import platform, sys
print("python", sys.version.split()[0], platform.machine(), sys.prefix)
assert sys.version_info >= (3, 10), "Python >= 3.10 needed"
import torch
print("torch", torch.__version__, "| CUDA", torch.cuda.is_available(), torch.version.cuda,
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU VISIBLE")
EOF
command -v nvpmodel >/dev/null 2>&1 && { nvpmodel -q 2>/dev/null | head -2; echo "(for comparable numbers: sudo nvpmodel -m 0 && sudo jetson_clocks)"; }
CONS=$(mktemp); trap 'rm -f "$CONS"' EXIT
"$PY" - "$CONS" <<'EOF'
import sys, importlib.metadata as md
pins = []
for d in ("torch", "torchvision", "numpy"):
    try: pins.append(f"{d}=={md.version(d)}")
    except md.PackageNotFoundError: pass
open(sys.argv[1], "w").write("\n".join(pins) + "\n"); print("pinned (never replaced):", ", ".join(pins))
EOF
"$PY" -m pip install -q -c "$CONS" "pyinstaller>=6.6" scipy opencv-python-headless pyyaml pillow matplotlib psutil imageio h5py pyzmq
if [ "$CAMERA" != off ] && ! "$PY" -m pip install -q -c "$CONS" "pyvista>=0.43" vtk; then
  echo "WARNING: no VTK / pyvista wheel for this Python on aarch64 -> camera off"; CAMERA=off
fi
"$PY" -c "import torchvision; print('torchvision', torchvision.__version__)" 2>/dev/null || \
  echo "WARNING: no torchvision (install JetPack's matching wheel): the har_sim benchmark (person detector) will fail"
PRE=""
if [ "$CAMERA" != off ] && [ -z "${DISPLAY:-}" ]; then
  if command -v xvfb-run >/dev/null 2>&1; then PRE="xvfb-run -a -s '-screen 0 1280x1024x24'"
  else echo "no DISPLAY and no xvfb-run (sudo apt install xvfb): camera off"; CAMERA=off; fi
fi
CAMARG=""; [ "$CAMERA" = off ] && CAMARG="--camera off"

echo; echo "== 3. DiscoSim scene assets (CC0 textures, fetched once)"
(cd "$DS" && for env in raum241_sample lab_room gesture_table ifx_meeting_room; do
   "$PY" -m discosim.env.assets "$env" >/dev/null 2>&1 && echo "  $env ok" || echo "  warning: assets for $env not fetched"; done)

build() {  # repo
  local r=$1
  echo "-- build $r"
  (cd "$ROOT/$r" && "$PY" ci/sim_bench/build_bundle.py --discosim-root "$DS" --no-archive) || return 1
  ls -d "$ROOT/$r"/dist/*-simbench-linux-arm64/sim_bench >/dev/null 2>&1
}
runbench() {  # name, repo, minutes
  local name=$1 r=$2 min=$3 dest=$OUT/$2 cam="$CAMARG"
  [ "$r" = gestureedge ] && cam=""          # gesture benchmarks are radar only
  mkdir -p "$dest"
  if [ "$MODE" = exe ]; then
    local B; B=$(ls -d "$ROOT/$r"/dist/*-simbench-linux-arm64/sim_bench 2>/dev/null | head -1)
    [ -n "$B" ] || { echo "no executable for $r"; return 1; }
    echo "-- run $name: $B/sim_bench --device cuda --minutes $min --torch-profile $cam"
    eval $PRE "\"$B/sim_bench\"" --device cuda --minutes "$min" --torch-profile $cam --out "\"$dest/sim_bench_out\""
  else
    echo "-- run $name from source: ci/sim_bench/sim_bench.py --device cuda --minutes $min --torch-profile $cam"
    (cd "$ROOT/$r" && DISCOSIM_ROOT="$DS" eval $PRE "$PY" ci/sim_bench/sim_bench.py --device cuda --minutes "$min" --torch-profile $cam --out "\"$dest/sim_bench_out\"")
  fi
}

if [ "$MODE" = exe ] && [ "$BUILD" = 1 ]; then
  echo; echo "== 4. build the executables (PyInstaller, on this Jetson)"
  for r in multimodalhar gestureedge; do
    if build "$r"; then RESULTS+=("ok    build $r"); else RESULTS+=("FAIL  build $r (rerun with --python-only)"); fi
  done
fi

echo; echo "== 5. run the benchmarks on the GPU"
runbench "multimodalhar (crossattention + har_sim)" multimodalhar "$HARMIN" && RESULTS+=("ok    multimodalhar") || RESULTS+=("FAIL  multimodalhar")
runbench "gestureedge (bgt + tokens + ifx)" gestureedge "$GEMIN" && RESULTS+=("ok    gestureedge") || RESULTS+=("FAIL  gestureedge")

echo; echo "== 6. collect"
for r in multimodalhar gestureedge; do
  # keep the reports (html, md, json, png, csv, logs); drop simulated clips and cProfile dumps
  find "$OUT/$r/sim_bench_out" -name clips -type d -prune -exec rm -rf {} + 2>/dev/null
  find "$OUT/$r/sim_bench_out" -name '*.prof' -delete 2>/dev/null
done
du -sh "$OUT" 2>/dev/null
echo; echo "== summary"; printf '%s\n' "${RESULTS[@]}"
echo "reports: $OUT/<repo>/sim_bench_out/index.html     log: $LOG"
echo "send back:  cd $JCA && git add simbench/reports && git commit -m 'Jetson DiscoSim benchmarks $TAG' && git push"
