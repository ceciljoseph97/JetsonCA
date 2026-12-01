# gestureEdge

Dual-BGT60TR13C radar gesture recognition (Push, Pull, Palm Hold, Palm Tilt) for the AI-DISCO project: CNN-LSTM with cross-radar attention (`GestureEdgeNet`), drive DSP, adaptive sensing clocks, and the live Tk GUI worker. Only what the GUI, training and the benchmarks use; training of the token model and the `simreal` experiments stay in `Crossattention/gestureEdge`.

## Layout

| path | what |
| --- | --- |
| `gestureEdge/` | package: model (`GestureEdgeNet`), checkpoint loader, live GUI (`gui.py`), drive DSP, adaptive sensing, infer calibrator, training (`train.py`, `dataset.py`), clip collection, benchmark |
| `radar_utils.py`, `preprocessing.py`, `range_doppler.py`, `range_gating.py`, `radar_bgt.py`, `label_hierarchy.py`, `pcen.py`, `bench_core.py`, `detector_pipeline.py` | shared radar modules from Crossattention that `gestureEdge` imports (Infineon SDK `ifxradarsdk` optional) |
| `gestureEdge/live_tokens.py`, `token_model.py`, `timing.py`, `track.py`, `token_dataset.py` | time-token recognizer (one token per radar frame, host-arrival clock, per-radar hand tracks): inference stack of the hybrid token model, from Crossattention |
| `artifacts/gesture_edge_bgt/` | 4-class BGT drive checkpoint (`best_gesture_edge.pt`) + infer calibrator |
| `artifacts/gesture_edge_tokens_idle/` | hybrid token model (`best_token_hybrid.pt`, 4 gestures + Idle) and its 5-fold stress-test report on real clips |
| `artifacts/ifx_poc/` | Infineon 60 GHz POC models: CNN / TCN pretrained on DiscoSim only (5 seeds) + the real-data judge ([README](artifacts/ifx_poc/README.md)) |
| `ci/sim_bench/` | CI benchmark: runs the GUI inference path on DiscoSim-simulated radar frames, reports accuracy, latency, simulator profile ([README](ci/sim_bench/README.md)) |

## Benchmarks on DiscoSim (local, current proof of concept)

Three benchmarks in one tool (`ci/sim_bench/sim_bench.py --bench all|bgt|tokens|ifx`, default all; start page `sim_bench_out/index.html`):
- **bgt:** `GestureEdgeNet` (`artifacts/gesture_edge_bgt`) through the live GUI worker on the gesture table, lockstep radars;
- **tokens:** the hybrid token model under DiscoSim's timing model: synced, the measured bench pair, own clocks interleaved, stress (drift, jitter, spikes, drops), radar2 missing, one radar junk. Each radar is rendered at its own capture time, frames arrive in host order;
- **ifx:** the Infineon POC models on fresh DiscoSim takes of the 60 GHz data set (raw IF): sim-pretrained CNN / TCN (does the simulator still make the data they learned?) and the real-data judge (how real do the simulated gestures look?).
Every bench reports accuracy and profiles the simulator and the model (latency, MACs / GFLOP/s, memory, cProfile).

```bat
ci\sim_bench\run_sim_bench.bat                         :: all three (conda env lecture_radar_systems) -> sim_bench_out\index.html
ci\sim_bench\run_sim_bench.bat --bench tokens --device cuda --minutes 2
ci\sim_bench\sim_bench.cmd --uv --minutes 2              :: same from the uv environment
ci\sim_bench\sim_bench.cmd --bundle                      :: install-free sim_bench.exe (built in %USERPROFILE%\simbench, .zip in dist\)
```
DiscoSim comes from the local working tree (`..\..\DiscoSim`), not from a release. Results so far: [reports/](reports/README.md).

## CI and running it yourself (parked; CI jobs run `--bench bgt`)

`.gitlab-ci.yml`: `check` on every push (compiles, keeps the pinned DiscoSim version consistent, checks `uv.lock`); `sim_bench` runs the gesture benchmark on merge requests, the default branch and schedules; `sim_bench:bundle-linux` / `-windows` build install-free bundles on release tags. The benchmark jobs run inside the **DiscoSim runtime image** (`<this project's registry>/discosim-runtime:<version>-gesture`, built on a PC and pushed to this project's container registry). Nobody working on this repo has to install or know DiscoSim; see [ci/sim_bench/README.md](ci/sim_bench/README.md).

```bat
:: Windows / Linux (sim_bench.sh): Docker if available, else a uv environment (pyproject.toml + uv.lock)
ci\sim_bench\sim_bench.cmd --minutes 1
start sim_bench_out\latest\index.html
:: install-free bundle for this OS (Python, torch, code, DiscoSim, checkpoint): dist\*-simbench-*.zip
ci\sim_bench\sim_bench.cmd --bundle
```

Environment: `uv sync` (from `pyproject.toml` / `uv.lock`, CPU torch) or any Python 3.10+ with `torch`, `numpy`, `scipy`, `opencv-python`, `pillow`, `matplotlib`, `psutil`.
