#!/usr/bin/env sh
# Simulation benchmark launcher (Linux / macOS). Runs ci/sim_bench/sim_bench.py on the pinned DiscoSim release:
#   docker  if Docker is available: the DiscoSim runtime image, with this checkout mounted (nothing to install)
#   uv      otherwise: a uv environment from pyproject.toml + uv.lock, DiscoSim from DISCOSIM_ROOT / a sibling folder /
#           a cached clone of the pinned release (assets fetched once)
#
#   ci/sim_bench/sim_bench.sh --minutes 2                 # auto (docker, else uv)
#   ci/sim_bench/sim_bench.sh --uv --minutes 2            # force uv;  --docker forces Docker;  --gpu = CUDA image / --device cuda
#   ci/sim_bench/sim_bench.sh --bundle                    # build the install-free bundle (dist/<repo>-simbench-linux-x64.tar.gz)
#   then open sim_bench_out/latest/index.html
set -e
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
. "$HERE/discosim.env"
MODE=auto; GPU=0; n=$#
while [ $n -gt 0 ]; do
  a=$1; shift; n=$((n - 1))
  case "$a" in
    --docker) MODE=docker ;;
    --uv) MODE=uv ;;
    --gpu) GPU=1 ;;
    --bundle) MODE=bundle ;;
    *) set -- "$@" "$a" ;;
  esac
done
if [ "$MODE" = auto ]; then
  if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then MODE=docker; else MODE=uv; fi
fi
echo "[sim_bench] mode=$MODE  DiscoSim $DISCOSIM_VERSION ($DISCOSIM_SCOPE)"

if [ "$MODE" = docker ]; then
  TAG=$DISCOSIM_VERSION-$DISCOSIM_SCOPE; GPUFLAG=""
  if [ "$GPU" = 1 ]; then TAG="$TAG-cuda"; GPUFLAG="--gpus all"; set -- "$@" --device cuda; fi
  exec docker run --rm $GPUFLAG --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$ROOT:/work" -w /work \
       "$DISCOSIM_IMAGE:$TAG" python ci/sim_bench/sim_bench.py "$@"
fi

# ---- uv
if ! command -v uv >/dev/null 2>&1; then
  echo "[sim_bench] installing uv (https://docs.astral.sh/uv/)"; curl -LsSf https://astral.sh/uv/install.sh | sh
  PATH="$HOME/.local/bin:$PATH"; export PATH
fi
DS=""
for c in "$DISCOSIM_ROOT" "$ROOT/../DiscoSim" "$ROOT/../../DiscoSim"; do
  if [ -n "$c" ] && [ -f "$c/discosim/__init__.py" ]; then DS=$(cd "$c" && pwd); break; fi
done
if [ -z "$DS" ]; then
  DS="$ROOT/.cache/discosim-$DISCOSIM_VERSION"
  if [ ! -f "$DS/discosim/__init__.py" ]; then
    echo "[sim_bench] fetching DiscoSim v$DISCOSIM_VERSION -> $DS"
    git clone -q --depth 1 --branch "v$DISCOSIM_VERSION" "$DISCOSIM_REPO" "$DS"
  fi
fi
[ -f "$ROOT/uv.lock" ] || { echo "[sim_bench] no uv.lock yet: resolving (commit the new uv.lock)"; uv lock --project "$ROOT"; }
uv sync --project "$ROOT" --locked --quiet
for env in $DISCOSIM_ENVIRONMENTS; do
  if [ ! -f "$DS/.assets_$env" ]; then
    (cd "$DS" && uv run --project "$ROOT" --locked python -m discosim.env.assets "$env") && touch "$DS/.assets_$env"
  fi
done
if [ "$MODE" = bundle ]; then
  cd "$ROOT"; exec uv run --project "$ROOT" --locked --with "pyinstaller>=6.6" python ci/sim_bench/build_bundle.py --discosim-root "$DS" "$@"
fi
[ "$GPU" = 1 ] && set -- "$@" --device cuda
PRE=""
if [ "$(uname)" = Linux ] && [ -z "$DISPLAY" ] && command -v xvfb-run >/dev/null 2>&1; then PRE="xvfb-run -a"; fi
cd "$ROOT"
export DISCOSIM_PROFILE="$DISCOSIM_SCOPE" DISCOSIM_WINDOW=0      # DiscoSim >= 0.16 behaves like the scoped build (as in CI)
exec $PRE uv run --project "$ROOT" --locked python ci/sim_bench/sim_bench.py --discosim-root "$DS" "$@"
