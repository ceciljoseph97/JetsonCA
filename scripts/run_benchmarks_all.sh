#!/usr/bin/env bash
# All Jetson benchmark runs for the three-machine comparison (RTX 5090 PC, RTX 3050 laptop, Jetson Orin).
# Same models and commands as on the PCs; results land in artifacts/benchmark_*_jetson_*.json.
#
#   cd ~/JetsonCA && git pull
#   ./scripts/run_benchmarks_all.sh            # synthetic + live (both BGT60, LifeCam camera + mic plugged in)
#   ./scripts/run_benchmarks_all.sh --no-live  # synthetic only (no sensors needed)
#
# For comparable numbers run at full clocks first:  sudo nvpmodel -m 0 && sudo jetson_clocks
# One run failing (e.g. a missing sensor) does not stop the others; a summary is printed at the end.
set -u
cd "$(dirname "$0")/.."
LIVE=1
[ "${1:-}" = "--no-live" ] && LIVE=0
GE=artifacts/gesture_edge_bgt/best_gesture_edge.pt
HAR=artifacts/walking_bg_audio_v1/best_multimodal_crossattention.pt
TAG=jetson_$(date +%Y%m%d)
declare -a RESULTS

run() {  # name, command...
  local name=$1; shift
  echo; echo "==================== $name"; echo "$*"
  if "$@"; then RESULTS+=("ok    $name"); else RESULTS+=("FAIL  $name"); fi
}

python3 -c "import torch; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
command -v nvpmodel >/dev/null 2>&1 && nvpmodel -q 2>/dev/null | head -2

# 1. Gesture model (GestureEdgeNet, radar only), fixed input: both radars, radar1 only, radar2 only
run "gesture synthetic" python3 gestureEdge/benchmark.py --checkpoint "$GE" --device cuda --all-modes \
    --out "artifacts/benchmark_gesture_edge_${TAG}.json"
# 2. HAR model (cross-attention), fixed input: radar only, and all inputs
run "HAR synthetic radar only" python3 benchmark.py --checkpoint "$HAR" --device cuda --mode radar_only --runs 100 --warmup 20 \
    --out "artifacts/benchmark_har_radar_only_${TAG}.json"
run "HAR synthetic all inputs" python3 benchmark.py --checkpoint "$HAR" --device cuda --mode both --runs 100 --warmup 20 \
    --out "artifacts/benchmark_har_both_${TAG}.json"

if [ "$LIVE" = 1 ]; then
  # 3. Gesture model live: both BGT60, gesture profile, 5 Hz, one forward per new frame
  run "gesture live" python3 gestureEdge/benchmark.py --checkpoint "$GE" --device cuda --live --radar-profile gesture --frame-rate 5 \
      --out "artifacts/benchmark_gesture_edge_live_${TAG}.json"
  # 4. HAR model live: radars only; camera + radars (mic off); camera + radars + mic (as the September runs)
  run "HAR live radar only" python3 benchmark.py --checkpoint "$HAR" --device cuda --live --mode radar_only --frame-rate 5 --radar-profile safe \
      --runs 30 --warmup 10 --out "artifacts/benchmark_har_radar_only_live_${TAG}.json"
  run "HAR live camera + radars" python3 benchmark.py --checkpoint "$HAR" --device cuda --live --mode camera_radar --frame-rate 5 --radar-profile safe \
      --runs 30 --warmup 10 --out "artifacts/benchmark_har_live_camera_radar_${TAG}.json"
  run "HAR live all sensors" python3 benchmark.py --checkpoint "$HAR" --device cuda --live --mode both --frame-rate 5 --radar-profile safe \
      --runs 30 --warmup 10 --out "artifacts/benchmark_har_live_both_${TAG}.json"
fi

echo; echo "==================== summary"
printf '%s\n' "${RESULTS[@]}"
ls -la artifacts/benchmark_*_"${TAG}".json 2>/dev/null
echo "Commit and push the JSON files (git add artifacts/benchmark_*_${TAG}.json) so they reach the PC."
