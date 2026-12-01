# multimodalhar

Multimodal human activity recognition (HAR) for AI-DISCO: dual BGT60TR13C radar + RGB camera (+ optional microphone) cross-attention network with human / detect presence heads, the live Tk GUI (`gui_app.py`), headless and benchmark tools. Edge slice of `Crossattention` (from `JetsonCA`): only what the GUI, the headless / benchmark / ONNX tools and the CI benchmark use. Data collection and training stay in `JetsonCA` / `Crossattention`.

## Layout

| path | what |
| --- | --- |
| `gui_app.py` | Testing + Realtime GUI: camera + 2 radars (+ mic), detect / motion / range gates, smoothing (`InferenceWorker`) |
| `model.py`, `checkpoint.py` | `MultiModalCrossAttentionNet` (dual radar encoders, reliability gates, activity / coarse / sub / human / detect heads), loader |
| `radar_utils.py`, `range_doppler.py`, `range_gating.py`, `preprocessing.py`, `radar_bgt.py`, `detector_pipeline.py` | BGT radar path (Infineon SDK `ifxradarsdk` optional) |
| `realtime_multimodal.py`, `live_audio.py`, `audio_features.py`, `device_select.py` | camera stream, microphone, log-mel features, device selection |
| `infer_headless.py`, `benchmark.py`, `bench_core.py`, `gui_benchmark.py`, `export_onnx.py` | headless inference, KPI benchmark, ONNX export |
| `scripts/` | Jetson helpers: Infineon SDK install, headless inference and benchmark runs |
| `artifacts/walking_bg_audio_v1/`, `artifacts/walking_bg_audio_v1_A/` | walking vs background checkpoints (audio + DETECT head) |
| `ci/sim_bench/` | CI benchmark on DiscoSim-simulated radar + camera ([README](ci/sim_bench/README.md)) |

```bash
python gui_app.py --checkpoint artifacts/walking_bg_audio_v1/best_multimodal_crossattention.pt --device cuda
```

`gui_app.py --gesture-edge` needs the gestureEdge package (separate repo `gestureedge`).

## Benchmarks on DiscoSim (local, current proof of concept)

Two benchmarks in one tool (`ci/sim_bench/sim_bench.py --bench all|crossattention|har_sim`, default all):
- **crossattention:** `walking_bg_audio_v1` (the JetsonCA model) through the GUI inference path, walking / still / empty in Raum 241;
- **har_sim:** the simulated-HAR model `har_sim_v3_Cdet_s2` (2 radars + RGB + depth + thermal, 7 activities) on fresh DiscoSim takes of people and a room it never trained on, with the person-detector crop. Every stage is profiled: simulation, detector, model.

```bat
uv lock                                              :: once (pyproject.toml changed)
ci\sim_bench\sim_bench.cmd --uv --minutes 3            :: both benchmarks from Python -> sim_bench_out\index.html
ci\sim_bench\sim_bench.cmd --bundle                    :: install-free sim_bench.exe (built in %USERPROFILE%\simbench, .zip in dist\)
sim_bench.exe --minutes 3 --torch-profile            :: both; --bench har_sim --people 8 --clocks sync,async = full reference cell
```
DiscoSim comes from the local working tree (`..\..\DiscoSim`), not from a release. Results so far: [reports/](reports/README.md).
Jetson (later): `ci/sim_bench/build_bundle_jetson.sh`, in the conda env with JetPack torch.

## CI and running it yourself (parked; CI jobs run `--bench crossattention`)

`.gitlab-ci.yml`: `check` on every push (compiles, keeps the pinned DiscoSim version consistent, checks `uv.lock`); `sim_bench` runs `walking_bg_audio_v1` with gates and `sim_bench:v1_A` informational, on merge requests, the default branch and schedules; `sim_bench:bundle-linux` / `-windows` build install-free bundles on release tags. The benchmark jobs run inside the **DiscoSim runtime image** (`<this project's registry>/discosim-runtime:<version>-multimodal`, built on a PC and pushed to this project's container registry). Nobody working on this repo has to install or know DiscoSim; see [ci/sim_bench/README.md](ci/sim_bench/README.md).

```bat
:: Windows / Linux (sim_bench.sh): Docker if available, else a uv environment (pyproject.toml + uv.lock)
ci\sim_bench\sim_bench.cmd --minutes 1
start sim_bench_out\latest\index.html
:: install-free bundle for this OS (Python, torch, code, DiscoSim, checkpoint): dist\*-simbench-*.zip
ci\sim_bench\sim_bench.cmd --bundle
```

Environment: `uv sync` (from `pyproject.toml` / `uv.lock`, CPU torch) or any Python 3.10+ with `torch`, `numpy`, `opencv-python`, `pillow`, `pyvista` (simulated camera), `sounddevice` (live mic); Jetson: `requirements-jetson.txt`.
