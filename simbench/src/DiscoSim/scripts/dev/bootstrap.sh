#!/usr/bin/env sh
# One-command DiscoSim environment (Linux / macOS): uv venv (.venv) from pyproject.toml + scene assets, then a check.
#   sh scripts/dev/bootstrap.sh                       # GUI + model sessions, CPU torch   (= --extras gui,har)
#   sh scripts/dev/bootstrap.sh --cuda                # CUDA 12.4 torch
#   sh scripts/dev/bootstrap.sh --extras render       # headless with camera rendering (CI-like); --extras "" = core only
#   options: --scenes "raum241_sample gesture_table lab_room"   --no-check
set -e
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT"
EXTRAS="gui,har"; TORCH=cpu; SCENES="raum241_sample gesture_table lab_room"; CHECK=1
while [ $# -gt 0 ]; do
  case "$1" in
    --extras) EXTRAS=$2; shift ;; --cuda) TORCH=cu124 ;; --scenes) SCENES=$2; shift ;; --no-check) CHECK=0 ;;
    -h|--help) sed -n 2,7p "$0"; exit 0 ;; *) echo "unknown option $1"; exit 2 ;;
  esac; shift
done
command -v uv >/dev/null 2>&1 || { echo "installing uv"; curl -LsSf https://astral.sh/uv/install.sh | sh; PATH="$HOME/.local/bin:$PATH"; export PATH; }
ARGS="--extra $TORCH"
for e in $(echo "$EXTRAS" | tr ',' ' '); do ARGS="$ARGS --extra $e"; done
echo "[bootstrap] uv sync $ARGS"
# shellcheck disable=SC2086
uv sync $ARGS
for env in $SCENES; do uv run --no-sync python -m discosim.env.assets "$env"; done
if [ "$CHECK" = 1 ]; then
  uv run --no-sync python -m discosim seed --tests fast
  case ",$EXTRAS," in *,render,*|*,gui,*)
    PRE=""; [ -z "$DISPLAY" ] && command -v xvfb-run >/dev/null 2>&1 && PRE="xvfb-run -a"
    $PRE uv run --no-sync python -m discosim smoke --seconds 4 --model off --render auto ;;
  esac
fi
echo "[bootstrap] done. GUI: uv run discosim-gui   CLI: uv run discosim --help   (commit uv.lock if it changed)"
