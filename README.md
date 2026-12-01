# JetsonCA

Jetson Nano–oriented slice of `Crossattention` for **cam1 + radar2** edge inference and KPI benchmarking.

Training / full desktop GUI / large datasets stay in `../Crossattention`. This package is the edge slice you sync onto the Nano (includes a simplified Testing + Realtime GUI).

## Layout

| Path | Role |
|---|---|
| `model.py` | Multimodal cross-attention net (dual radar encoders, reliability, detect/coarse/sub heads) |
| `detector_pipeline.py` | Optional CFAR soft-mask + cam ROI (honors `detector_preprocess` in ckpt) |
| `benchmark.py` | AI-DISCO KPI bench (synthetic or `--live`) |
| `infer_headless.py` | Live inference, no GUI |
| `gui_app.py` | Testing + Realtime Tk GUI (cam + radar + optional live mic) |
| `live_audio.py` / `audio_features.py` | Mic ring buffer + numpy log-mel (audio ckpts) |
| `device_select.py` | Prefer Microsoft cam/mic by name; no hardcoded index |
| `export_onnx.py` | ONNX export → TensorRT (`radar`+`radar2`+detect/human outs) |
| `jetson_env.py` | Tegra detect + thread/memory tweaks |
| `realtime_multimodal.py` | Camera stream + checkpoint load |
| `radar_*.py` / `range_*.py` | BGT radar path (needs Infineon SDK) |
| `artifacts/walking_bg_audio_v1/best_multimodal_crossattention.pt` | **Default** Crossattention walking vs background + audio + DETECT |
| `artifacts/best_multimodal_crossattention.pt` | Legacy 3-class edge ckpt (crossing + walks) |
| `artifacts/best_multimodal_crossattention_detect.pt` | Older walk+DETECT ckpt (no audio) |

**Not included:** `train.py`, full Crossattention GUI, `data/`, evaluation notebooks.

## Architecture (synced with Crossattention)

Edge runtime matches the lab model contract:

- Dual radar encoders + reliability softmax (`radar2=` forward arg)
- Heads: activity · coarse · sub · human · **DETECT**
- GATE = `softmax(detect_logits)[target] ≥ thr` (falls back to human if no detect head in ckpt)
- `dual_radar_fuse=auto` reads ckpt (`none` preferred for reliability mix; `mean`/`max` early-fuse still supported)
- Optional `detector_preprocess` CFAR soft-mask when present in ckpt config
- **Audio:** trained in Crossattention (`--audio`); Jetson GUI wires live mic when the checkpoint has `enable_audio=true`. Default ckpt is `walking_bg_audio_v1`. R+C-only ckpts still run; mic combo is disabled.
- Camera pick is **not** hardcoded to index 0: probe live devices, prefer a **Microsoft** name if present, else first live camera. Override in the Testing tab or `--camera-device N`.
- **Modality dropout (GUI):** Camera / Radar master / Audio checkboxes plus Radar 1 / Radar 2 instance drops, same contract as Crossattention (`present=False` + buffer clear). At least one modality stays on.

**Figures** (`2_documentation/figures/`, regenerate with `python 2_documentation/scripts/render_architecture_figures.py`):

| File | What |
|---|---|
| `JetsonCA_architecture_crossattention.png` | Same 4-stream net as Crossattention (cam + radar1/2 + audio in xattn) |
| `JetsonCA_architecture_edge_pipeline.png` | Live path: LifeCam RGB+mic, dual BGT, DETECT + motion gate |
| `JetsonCA_shared_latent_and_loss.png` | `shared_proj` fusion + Crossattention `train.py` objective |
| `GestureRadarMonoModal_*.png` | Dual-radar gestureEdge (CNN↔MHA↔LSTM); GUI `--gesture-edge` |

```bash
# default: walking_bg_audio_v1 (audio + DETECT)
python3 gui_app.py --device cuda

# older walk+DETECT weights (no audio)
python3 gui_app.py --checkpoint artifacts/best_multimodal_crossattention_detect.pt --device cuda

# legacy 3-class edge weights (still loads; radar2 weights cloned from radar1)
python3 gui_app.py --checkpoint artifacts/best_multimodal_crossattention.pt --device cuda
```

## Setup on Jetson

```bash
# 1) JetPack CUDA torch (use NVIDIA wheel matching your JetPack — do NOT pip install torch from PyPI)
# Example placeholder — pick the correct wheel for JP 4.6 / 5.x:
# pip3 install torch torchvision --index-url https://...

cd ~/JetsonCA   # or wherever you cloned/copied
python3 -m pip install -r requirements-jetson.txt

# 2) Infineon radar SDK Python wrapper (required for --live with BGT radar)
# Uses a prebuilt wheel from third_party/ifxradarsdk/ if present, otherwise
# builds one from the bundled third_party/radar_sdk source tree.
chmod +x scripts/install_ifxradarsdk.sh
./scripts/install_ifxradarsdk.sh

# verify radar SDK import + discovery
python3 -c "from ifxradarsdk.fmcw import DeviceFmcw; print(DeviceFmcw.get_list())"

# optional: direct device open smoke test
python3 -c "from ifxradarsdk.fmcw import DeviceFmcw; d=DeviceFmcw(); print(d.get_sensor_information()); d.close()"
```

## Sync from Windows laptop

```powershell
# from Windows (OpenSSH / scp)
scp -r "D:\...\4_code\JetsonCA" user@<nano-ip>:~/

# or git
# on Nano: git clone <JetsonCA remote>
```

Then Remote-SSH into Nano and open `~/JetsonCA`.

## Benchmark (KPI gate)

```bash
chmod +x scripts/*.sh
./scripts/run_benchmark_jetson.sh

# or
python3 benchmark.py --device cuda --mode both --n-cameras 1 --n-radars 2 \
  --out artifacts/benchmark_cam1_radar2_kpi_jetson.json
```

Live sensors:

```bash
python3 benchmark.py --live --device cuda --n-cameras 1 --n-radars 2 \
  --out artifacts/benchmark_cam1_radar2_kpi_jetson_live.json
```

## Headless inference

```bash
./scripts/run_infer_jetson.sh
# Ctrl+C to stop
```

## GUI (VNC / local display)

Requires `DISPLAY` (e.g. TightVNC into the Orin desktop). Simplified Crossattention **Testing** + **Realtime** + **Profile** tabs — camera / radar / audio panels, device probe, Start/Stop/Benchmark, modality/instance dropout.

```bash
# TightVNC session — confirm display (often :1)
echo $DISPLAY   # should be :1 or :0

export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
cd ~/AIDisco/JetsonCA
git pull
pip3 install sounddevice   # live mic for walking_bg_audio_v1

python3 gui_app.py --device cuda
# Testing tab: Refresh devices → Microsoft cam/mic auto-selected if named
# Realtime tab: Start — uncheck Camera / Radar / Audio (or Radar 1/2) to drop modalities
# Profile tab / Benchmark button: memory + resource + compute (no KPI gate); stop live first

# camera-only (no radar SDK)
python3 gui_app.py --device cuda --no-radar

# pin indices only if you must (otherwise leave unset)
python3 gui_app.py --device cuda --camera-device 1 --audio-device 2

# explicit radar ports (when UUID discovery fails)
python3 gui_app.py --device cuda \
  --radar1-port /dev/ttyACM0 --radar2-port /dev/ttyACM1
```

If you see `CXXABI_1.3.15 not found` from OpenCV, conda’s newer `libstdc++` is not first on the library path. The GUI re-execs with `$CONDA_PREFIX/lib` prepended automatically after `git pull`; you can also set `LD_LIBRARY_PATH` as above, or:

```bash
conda install -c conda-forge "libstdcxx-ng>=13"
```

## TensorRT path (optional)

```bash
python3 export_onnx.py
# on Nano with TensorRT:
# trtexec --onnx=artifacts/multimodal_crossattention.onnx \
#   --saveEngine=artifacts/model_fp16.engine --fp16
```

## One-camera checks (today — no radar)

Plug USB camera, then:

```bash
cd ~/AIDisco/JetsonCA
git pull
chmod +x scripts/run_check_camera.sh
./scripts/run_check_camera.sh
```

Or step-by-step:

```bash
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
python check_camera.py --frames 30 --infer --out artifacts/camera_check_jetson.json
```

Writes:
- `artifacts/camera_check_jetson.json` — probe + capture + optional `camera_only` latency
- `artifacts/camera_preview.jpg` — last frame

Also useful (synthetic, no USB needed):

```bash
python benchmark.py --device cuda --mode camera_only \
  --out artifacts/benchmark_camera_only_jetson.json
```

### Live camera-only KPI bench (today — no radar)

Full AI-DISCO KPI report on USB frames (`radar_present=False`):

```bash
chmod +x scripts/run_benchmark_live_camera_only.sh
./scripts/run_benchmark_live_camera_only.sh

# or:
python benchmark.py --live --mode camera_only --device cuda --camera-device 0 \
  --out artifacts/benchmark_live_camera_only_kpi_jetson.json
```

### Live camera-only labels / jsonl (today)

```bash
cd ~/AIDisco/JetsonCA
git pull
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}

# timed latency + ~20s live prints / jsonl
chmod +x scripts/run_live_camera_only.sh
./scripts/run_live_camera_only.sh

# or:
python live_camera_only.py --device cuda --camera-device 0 --runs 30 --duration-s 20 \
  --out artifacts/live_camera_only_jetson.json

# continuous until Ctrl+C
python infer_headless.py --no-radar --device cuda --camera-device 0
```

How live modes differ:

| Command | Camera | Radar | Model flags |
|---|---|---|---|
| `benchmark.py` (no `--live`) | synthetic | synthetic | as `--mode` |
| `benchmark.py --live --mode camera_only` | USB live | none | `radar_present=False` + full KPI JSON |
| `live_camera_only.py` / `--no-radar` | USB live | none | labels/jsonl (+ light latency) |
| `benchmark.py --live` (default both) | USB live | needs BGT | both present |
| tomorrow `--live` + radars | USB | 1–2 BGT | full MM |

**Tomorrow:** radar SDK + dual BGT, then full live cam1+radar2.

## OpenCV note (Miniforge)

Synthetic `benchmark.py` no longer needs OpenCV. If `import cv2` fails with `CXXABI_1.3.15`,
the **system** libstdc++ is too old for the pip wheel — use conda’s newer one:

```bash
conda install -y -c conda-forge "libstdcxx-ng>=13"
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
python -c "import cv2; print(cv2.__version__)"

# still broken?
pip uninstall -y opencv-python opencv-python-headless
conda install -y -c conda-forge opencv
```

## AI-DISCO KPI targets (ours)

- latency mean < 100 ms, p95 < 150 ms, ≥ 8 FPS  
- weights < 32 MB, params < 5 M, buffer < 64 MB  
- < 15 GFLOPs/inf, < 8000 MMACs/inf  
- temporal < 50 MMACs, cross-attn < 100 MMACs  

Host (RTX) already clears these; **re-run on Orin** for the latency/FPS platform gate.

## Relation to Crossattention

| Crossattention | JetsonCA |
|---|---|
| Develop / train / GUI | Deploy / bench / live |
| Full repo + data | Slim edge package |
| Windows + desktop GPU | Jetson Nano class |

Keep model code in sync manually (or cherry-pick) when `model.py` / checkpoint format changes.

## Three-machine benchmark runs (Dec 2026)

`scripts/run_benchmarks_all.sh` runs every benchmark used for the RTX 5090 / RTX 3050 / Jetson Orin comparison, with the same
checkpoints and commands as on the PCs. It writes `artifacts/benchmark_*_jetson_<date>.json`.

```bash
git pull
sudo nvpmodel -m 0 && sudo jetson_clocks      # full clocks, for comparable numbers
./scripts/run_benchmarks_all.sh                # synthetic + live (both BGT60, LifeCam camera + mic plugged in)
./scripts/run_benchmarks_all.sh --no-live      # synthetic only
```

- Gesture model (`gestureEdge/benchmark.py`): fixed input for both / radar1 / radar2, and `--live` with both BGT60 (new: one forward per fresh frame, stages capture / preprocess / inference / loop).
- HAR model (`benchmark.py`): fixed input radar only and all inputs; live radar only, `camera_radar` (new: camera + both radars, audio masked) and `both` (camera + radars + mic).
