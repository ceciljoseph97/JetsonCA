# Multimodal HAR × DiscoSim CI benchmark

This runs the **multimodal HAR GUI inference path unchanged** (`gui_app.InferenceWorker`) on a DiscoSim simulation for a few minutes. The worker is built exactly as the GUI builds it (`_worker_from_args` with the GUI's own argument defaults), and its pipeline is untouched:

- dual-radar + RGB cross-attention net;
- detect / human gate, motion gate, 0.3–2.5 m range gate;
- smoothing.

The simulation feeds it two BGT60 radars and an RGB camera while a person walks, stands still and leaves the room. The run then reports HAR quality, model performance and memory, and simulator performance and memory, and saves screenshots and a GIF. It is meant to run as GitLab CI in Docker.

```
DiscoSim Raum 241 (preset 241randomwalk): 2 x BGT60TR13C 60 cm apart at 0.82 m, camera between them
  scenario (seeded, repeated): walking (waypoints 0.9-2.3 m, +-30 deg) -> standing still -> walking -> empty room
  ├─ radar: raw ADC cube per radar (FastRadar, 'safe' profile: 32 chirps x 64 samples, 5 Hz)
  │    └─ the GUI's own radar_utils.process_raw_frame (DopplerAlgo, min-max, range gate) -> (3, 32, 32)   = DualRadarSession.read_tensors()
  ├─ camera: DiscoSim RGB render (pyvista, offscreen) 640 x 480 at the radar frame time              = CameraStream.get_latest()
  └─ audio: simulated mic without samples -> the GUI sets audio_present=False, the model masks its audio branch
        └─ gui_app.InferenceWorker.run()  (real class)  -> GUI state per frame -> scoring vs ground truth, profile, screenshots
```

**What is replaced:** only `gui_app.DualRadarSession`, `gui_app.CameraStream` and `get_version_full`, swapped for simulated ones. `_predict` is wrapped to time it.

## What is DiscoSim, and do I need it?

DiscoSim is the AI-DISCO sensor simulator (github.com/ceciljoseph97/DiscoSim): animated people in rooms, FMCW radar, cameras. Here it is only a **test fixture** that stands in for the real sensors. You never install or touch it:

- **In GitLab CI** the jobs run inside the *DiscoSim runtime image* `<this project's registry>/discosim-runtime:<version>-multimodal`. It contains Python, torch, DiscoSim, its scene assets and headless OpenGL. It is built on a PC from a DiscoSim commit and pushed to this project's container registry (in DiscoSim: `python scripts/release/build_runtime_image.py --scope multimodal --registry <registry>/josepcec/multimodalhar --push`); no GitHub involved. It is DiscoSim's **multimodal** build: only the scenes, sensors and features this benchmark needs. This repo only pins the version and the scope (`DISCOSIM_VERSION` and `DISCOSIM_SCOPE=multimodal` in `gitlab-ci.yml` and `ci/sim_bench/discosim.env`; the `check` job keeps the two equal). Local runs (`--uv`) behave the same way (`DISCOSIM_PROFILE=multimodal`), and the install-free bundle carries the same profile.
- **Locally** the launcher gets everything for you (next section).
- **Updating the simulator** is a deliberate merge request that bumps the pinned version. Its pipeline shows how the numbers move; nothing changes silently.

## Ground truth and expected GUI output

| scenario segment | the person | expected GUI output | expected presence (detect head) |
| --- | --- | --- | --- |
| `walking` | walks between waypoints in front of the sensors | `walking` | target |
| `still` | stands at the last waypoint; only breathing / body micro-motion | no activity (`none`) | target |
| `empty` | nobody in the room (the body is moved out of every field of view) | no activity (`none`) | no target |

**Scoring:**
- Every frame is scored on two things:
  - **activity:** whether the GUI output is `walking` exactly when the person walks;
  - **presence:** whether `detect_prob ≥ the detect threshold` exactly when a person is in the room.
- These are reported:
  - **steady state:** frames where the model's 30-frame window holds one class;
  - **all frames;**
  - **per class** (walking / still / empty);
  - **reaction time:** from each change in the scenario until the GUI output has been right for 2 frames in a row;
  - a **confusion matrix.**

The checkpoints (`walking_bg_audio_v1`, `walking_bg_audio_v1_A`) have a 1-class activity head ("walking") plus human and detect heads. "No activity" therefore comes from the GUI's gates (presence, motion, range), as in the live GUI.

## Run

Three ways, same results. The launcher `ci/sim_bench/sim_bench.cmd` (Windows) / `sim_bench.sh` (Linux, macOS) picks Docker if it is running, otherwise uv:

| | needs | what happens |
| --- | --- | --- |
| **Docker** (`--docker`) | Docker (Desktop on Windows) | runs in the DiscoSim runtime image with this checkout mounted; nothing else to install. `--gpu` uses the `-cuda` image |
| **uv** (`--uv`) | internet on first run | installs uv if missing, creates the environment from `pyproject.toml` + `uv.lock` (CPU torch), uses DiscoSim from `DISCOSIM_ROOT`, `../DiscoSim` or `../../DiscoSim`, else clones the pinned release into `.cache/` and fetches its assets once |
| **Install-free bundle** | nothing | a folder with `sim_bench(.exe)`, Python, torch, the code, DiscoSim and the checkpoint(s). Download it from the `sim_bench:bundle-linux` / `-windows` CI job, or build it with `--bundle` |

```bat
:: Windows (repo root)
ci\sim_bench\sim_bench.cmd --minutes 3
ci\sim_bench\sim_bench.cmd --checkpoint artifacts\walking_bg_audio_v1_A\best_multimodal_crossattention.pt
ci\sim_bench\sim_bench.cmd --camera off            :: radar-only
ci\sim_bench\run_compare.bat 2                       :: both checkpoints side by side (conda env)
start sim_bench_out\latest\index.html
```

```bash
# Linux / macOS (repo root)
ci/sim_bench/sim_bench.sh --minutes 3
ci/sim_bench/sim_bench.sh --docker --gpu --minutes 3
```

```bash
# install-free bundle: build (per OS; PyInstaller cannot cross-build), then run anywhere on that OS
ci/sim_bench/sim_bench.sh --bundle            # -> dist/multimodalhar-simbench-linux-x64.tar.gz      (Windows: sim_bench.cmd --bundle -> .zip)
./sim_bench/sim_bench --minutes 3             # in the unpacked folder (Windows: sim_bench.exe); reports in sim_bench_out/latest/
```

The first uv run creates `uv.lock`: commit it, so every machine resolves the same versions. `run_sim_bench.bat` remains as a shortcut for an existing conda env (`lecture_radar_systems`), e.g. for your GPU. Docker on Linux runs as your user, so the reports in `sim_bench_out/` are yours.

Options:

- `--minutes`
- `--checkpoint` (env `HAR_CHECKPOINT`)
- `--device auto|cpu|cuda`
- `--frame-rate` (default 5, as in the GUI)
- `--camera auto|require|off`: `auto` uses the render if it works, otherwise the GUI runs radar-only and the report says so.
- `--camera-size 640x480`
- `--audio absent|silence|gui-no-audio` (default `absent`), `--walk-range 1.3,2.4`, `--warmup-frames 30`
- `--radars both|radar1|radar2`
- Scenario: `--walk-s 10,16 --still-s 8,12 --empty-s 8,12 --seed`, plus `--character rb_...`, `--preset`, `--profile`.
- `--gui-args "--detect-threshold 0.5 --smooth-n 3"`: any gui_app option.
- Screenshots: `--screenshots-every 2 --gif-speed 4`.
- Gates: `--min-activity-acc`, `--min-presence-acc`, `--max-infer-p95-ms`, `--min-rtf`.
- Regression check: `--baseline report.json --tolerance 0.25`.
- `--torch-profile`, `--no-cprofile`, `--require`.

Exit codes: 0 = pass, 1 = fail, 2 = skip.

## Output (`sim_bench_out/<run>/`, copied to `latest/`; open `index.html`)

| file | content |
| --- | --- |
| `index.html` | status, HAR numbers, memory & performance table, run.gif, plots, screenshot gallery, full report |
| `report.md` / `report.json` | everything (`har`, `model`, `model_loop`, `model_micro`, `sim_profile`, `memory_perf`, `camera`, gates, baseline) |
| `screenshots/`, `run.gif`, `contact_sheet.png` | every 2 simulated s. Top row: the camera frame given to the GUI, a top view (radar FOV inside the range gate, camera FOV, person) and a side view. Bottom row: the GUI radar panel and the GUI output, with detect / human bars against the threshold, gates, range and reliance |
| `timeline.png` / `timeline.csv` | ground-truth segments vs GUI output, detect / human prob, motion gate, target range; per-frame CSV |
| `memory.png` / `resources.csv` | process RSS / GPU memory over the run with phases; CPU % |
| `latency.png` | in-loop inference histogram; sim frame time vs the real-time budget |
| `profile_main.txt/.prof`, `profile_torch.txt` | cProfile (sim + GUI worker), torch op table (`--torch-profile`) |
| `junit.xml`, `metrics.txt` | GitLab test and metrics reports |

### Memory & performance: simulator vs model

| | simulator instance | model |
| --- | --- | --- |
| memory when loaded | RSS added by building the scene | RSS added by loading the checkpoint |
| working set | RSS added by its first 6 frames (incl. the camera renderer) | RSS growth during inference; GPU activation peak (CUDA) |
| data held | arrays per radar, avatar, environment | params + buffers MB, checkpoint size, input size |
| per step | per frame: body, radar synthesis per radar, camera render (ms), heap peak, CPU ms, cores busy | per inference: wall ms (in the loop and isolated), CPU ms, cores busy |

Also reported:
- RSS at each phase of the run;
- process peak / mean RSS and the growth over the run;
- the GUI worker's ms per frame, including the GUI's own radar DSP per radar;
- the real-time factor;
- cProfile time by package: DiscoSim, torch, VTK, the HAR GUI + model code.

## CI

`gitlab-ci.yml` (included from the root `.gitlab-ci.yml`) has these jobs:

- **`sim_bench`** runs `walking_bg_audio_v1` with the camera required and gates (activity ≥ 0.85, presence ≥ 0.9); **`sim_bench:v1_A`** runs the other checkpoint informational only (`allow_failure`).
- **`sim_bench:radar-only`** and **`sim_bench:gpu`** are manual.
- **`discosim:mirror`** (manual) copies the runtime image from ghcr.io into this project's registry, for runners that cannot reach ghcr.io or a private package. Then set the CI/CD variable `DISCOSIM_IMAGE=$CI_REGISTRY_IMAGE/discosim-runtime`.
- **`sim_bench:bundle-linux`** builds the install-free Linux bundle in the runtime image and smoke-runs the frozen binary; **`sim_bench:bundle-windows`** does the same on a runner tagged `windows`. Both run on release tags or by hand and keep the archive for 90 days.

Each job compares against the last default-branch report of the same job and exposes "HAR sim bench report" on the merge request. `SIM_BENCH_GATES` adds thresholds.

Requirements: a Linux Docker executor that can pull the runtime image (no image builds, no docker-in-docker). The GPU job needs a runner tagged `gpu`; the Windows bundle needs a runner tagged `windows`. Before the first pipeline: build and push the runtime image of the pinned version into this project's container registry from a PC with Docker (DiscoSim: `python scripts/release/build_runtime_image.py --scope multimodal --registry <registry>/josepcec/multimodalhar --push`; the GitLab registry address is under Deploy > Container registry). Alternative: the `discosim:mirror` job copies the ghcr.io image.

## Notes

- **Camera:** the camera needs DiscoSim's pyvista renderer. On Windows it works in the conda env; in the runtime image it runs under Xvfb + Mesa (software OpenGL, slower); on a headless Linux machine the uv launcher uses `xvfb-run` when present, and the bundle needs it. Without it, `--camera auto` runs the GUI radar-only and says so in the report; CI uses `require`.
- **The empty room:** the body is moved 60 m behind the sensors. The radars see only static clutter (removed by MTI) and noise, and the camera sees the empty room.
- **Standing still:** the person holds the last walking pose, with breathing and sway. The right hand settles to a resting pose, which comes from DiscoSim's gesture hold.
- **Audio:** DiscoSim has no audio. By default (`--audio absent`) the GUI's microphone is replaced by one that delivers no samples, so the GUI takes its own "mic gives nothing" path (`audio_present=False`, the audio branch is masked) and no real mic is opened. `--audio silence` feeds quiet room noise (audio present).
- **GUI `--no-audio` with audio checkpoints (fixed 2026-11-17):** `gui_app` used to call the model without `audio`, and `MultiModalCrossAttentionNet.forward` then filled in zeros *with* `audio_present=True`. That fake silent stream got about 60 % of the reliability weight and the detect head stayed near 0 (walking never recognised). `InferenceWorker._predict` now passes `audio_present=False` (`checkpoint.audio_off_kwargs`) in that case; `--audio gui-no-audio` checks the fix. JetsonCA's `gui_app.py` still has the old behaviour.
- **Warm-up:** the first 30 frames (the model window filling, 6 s at 5 Hz) are not scored (`--warmup-frames`).
- **First results** (2 min, audio absent): `walking_bg_audio_v1` activity 0.94 / presence 1.00 steady state (walking 0.99, still 0.75, empty 1.00); `walking_bg_audio_v1_A` 0.43 / 0.20 (leans 90 % on the camera, detect ~0.1). CI gates v1 at 0.85 / 0.9; v1_A runs informational only.
- `ci\sim_bench\run_compare.bat [minutes]` runs both checkpoints and the `--no-audio` check and writes a side-by-side table to `sim_bench_out\compare\compare.md`.
