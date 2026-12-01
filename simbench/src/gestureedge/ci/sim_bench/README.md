# gestureEdge × DiscoSim CI benchmark

This runs the **live gestureEdge GUI inference path, unchanged**, on simulated dual-BGT60 radar frames from DiscoSim's gesture-table scene for a few minutes. It then reports gesture performance, model performance and a profile of the simulation engine. It is meant to drop into the gestureedge repo (`https://git.ihp-microelectronics.com/josepcec/gestureedge.git`) as `ci/sim_bench/` and to run as a GitLab CI job inside Docker.

```
DiscoSim gesture_table preset (seated operator, Push / Pull / Hold takes, seeded)
  └─ FastRadar raw cube per BGT60 (real 5 Hz gesture profile, 256 chirps × 128 samples, 2 radars 18 cm apart)
     └─ vendored live BGT DSP (MTI, windows, FFTs) → 32×32 min-max maps          ← same as gesture_clips.py
        └─ SimDualRadarSession  (duck type of radar_utils.DualRadarSession)
           └─ gestureEdge.gui.Worker  (real class: live_rd_to_frame → drive DSP → GestureEdgeNet [+ infer calibrator])
              └─ recorder → scoring vs simulator ground truth, latency, profile → report
```

Only `Worker.run` is replaced: it opens the simulated session in place of the hardware one. `_infer` and `_apply_drive_dsp` are wrapped so their outputs get recorded. Everything else is the code the GUI runs.

## What is DiscoSim, and do I need it?

DiscoSim is the AI-DISCO sensor simulator (github.com/ceciljoseph97/DiscoSim): animated people in rooms, FMCW radar, cameras. Here it is only a **test fixture** that stands in for the real sensors. You never install or touch it:

- **In GitLab CI** the jobs run inside the *DiscoSim runtime image* `<this project's registry>/discosim-runtime:<version>-gesture`. It contains Python, torch, DiscoSim, its scene assets and headless OpenGL. It is built on a PC from a DiscoSim commit and pushed to this project's container registry (in DiscoSim: `python scripts/release/build_runtime_image.py --scope gesture --registry <registry>/josepcec/gestureedge --push`); no GitHub involved. It is DiscoSim's **gesture** build: only the scenes, sensors and features this benchmark needs. This repo only pins the version and the scope (`DISCOSIM_VERSION` and `DISCOSIM_SCOPE=gesture` in `gitlab-ci.yml` and `ci/sim_bench/discosim.env`; the `check` job keeps the two equal). Local runs (`--uv`) behave the same way (`DISCOSIM_PROFILE=gesture`), and the install-free bundle carries the same profile.
- **Locally** the launcher gets everything for you (next section).
- **Updating the simulator** is a deliberate merge request that bumps the pinned version. Its pipeline shows how the numbers move; nothing changes silently.

## Files

| file | what |
| --- | --- |
| `sim_bench.py` | entry point (`--bench all|bgt|tokens|ifx`, default all) and the bgt bench: roots, run, scoring, profiling, gates, baseline comparison, reports |
| `token_bench.py` | hybrid token model under DiscoSim timing conditions (per-radar capture times, host-arrival order) |
| `ifx_bench.py` | Infineon POC models (sim-pretrained CNN / TCN, real-data judge) on fresh DiscoSim 60 GHz takes |
| `sim_source.py` | DiscoSim frame source + `SimDualRadarSession` (virtual or real-time pacing) |
| `snapshots.py` | screenshots, `run.gif`, contact sheet, `index.html` gallery |
| `sim_bench.cmd` / `sim_bench.sh` | launcher (Windows / Linux): Docker, uv or `--bundle` |
| `discosim.env` | pinned DiscoSim release + runtime image |
| `build_bundle.py` | install-free bundle (PyInstaller) |
| `Dockerfile` | runtime image + this repo as one image (to hand the benchmark to someone; CI does not build it) |
| `gitlab-ci.yml` | `sim_bench` (MR / default branch / schedule), `sim_bench:realtime`, `sim_bench:gpu`, `discosim:mirror`, `sim_bench:bundle-linux` / `-windows` |
| `run_sim_bench.bat` | shortcut for an existing conda env (Windows) |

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
ci\sim_bench\sim_bench.cmd --uv --minutes 2 --pace realtime --sense-mode adaptive
ci\sim_bench\sim_bench.cmd --sim-only --minutes 1
start sim_bench_out\latest\index.html
```

```bash
# Linux / macOS (repo root)
ci/sim_bench/sim_bench.sh --minutes 3
ci/sim_bench/sim_bench.sh --docker --gpu --minutes 3
```

```bash
# install-free bundle: build (per OS; PyInstaller cannot cross-build), then run anywhere on that OS
ci/sim_bench/sim_bench.sh --bundle            # -> dist/gestureedge-simbench-linux-x64.tar.gz      (Windows: sim_bench.cmd --bundle -> .zip)
./sim_bench/sim_bench --minutes 3             # in the unpacked folder (Windows: sim_bench.exe); reports in sim_bench_out/latest/
```

The first uv run creates `uv.lock`: commit it, so every machine resolves the same versions. `run_sim_bench.bat` remains as a shortcut for an existing conda env (`lecture_radar_systems`), e.g. for your GPU. Docker on Linux runs as your user, so the reports in `sim_bench_out/` are yours.

Main options:

- `--minutes`: simulated minutes. Takes are about 10 s each with the `sweep` protocol, so 3 min gives about 18 takes.
- `--pace virtual|realtime`:
  - `virtual` (the CI default) is deterministic for a seed, independent of runner speed.
  - `realtime` releases frames on the wall clock with the bench-fitted jitter (sd 7.7 ms) and counts late frames.
- `--sense-mode lockstep|async|cycle|adaptive`: the Worker's radar clock. Every mode except `lockstep` needs `--pace realtime`.
- Scene and model:
  - `--checkpoint` (env `GE_CHECKPOINT`) and `--calib-dir` (`none` turns the calibrator off).
  - `--device auto|cpu|cuda`.
  - `--classes`, `--protocol sweep|stroke`, `--character rb_...`, `--seed`, `--preset`, `--profile`.
- Gates (each one fails the job): `--min-take-acc`, `--min-dsp-acc`, `--max-infer-p95-ms`, `--min-rtf`.
- `--baseline report.json --tolerance 0.25`: regression check. A job fails on an absolute accuracy drop of more than 0.25, or on a slow-down of more than 25 % and more than 1 ms in loop p95, micro p50 or sim frame p50. In CI the baseline is the last default-branch report.
- `--screenshots-every 2 --screenshot-view auto|camera|sketch --gif-speed 4`: screenshots (0 = off). Their render time is left out of the profile and real-time numbers.
- `--torch-profile` writes an op table (`profile_torch.txt`). `--no-cprofile` turns cProfile off.
- `--require` (or `SIM_BENCH_REQUIRE=1`): a missing DiscoSim, checkpoint or torch counts as a failure instead of a skip.

Exit codes: 0 = pass, 1 = fail, 2 = skip.

## Output (`sim_bench_out/<run>/`, copied to `sim_bench_out/latest/`; open `index.html`)

| file | content |
| --- | --- |
| `report.md` / `report.json` | everything below |
| `junit.xml` | run + gates + regressions (GitLab test report) |
| `metrics.txt` | key numbers (GitLab metrics report) |
| `timeline.csv` / `timeline.png` | per frame: ground truth, drive-DSP output, network raw / debounced prediction, probabilities, latency, radar reliance |
| `latency.png` | in-loop inference histogram; sim frame time vs the 200 ms real-time budget |
| `memory.png` | process RSS (and GPU memory) over the run with the phases marked, process / system CPU % |
| `index.html` | open this: status, key numbers, `run.gif`, plots, screenshot gallery, full report |
| `screenshots/shot_*.png` | every `--screenshots-every` simulated seconds (default 2): camera view (DiscoSim render, or a pinhole sketch of the body mesh when there is no OpenGL), side + top view with table / radars / right hand, the gestureEdge GUI radar panel (the Worker's own image), network probabilities, ground truth, DSP output |
| `run.gif` / `contact_sheet.png` | all screenshots as an animation (`--gif-speed`, default 4x) / 20 of them on one sheet |
| `profile_main.txt/.prof` | cProfile of sim + GUI worker (virtual), cumulative and own time; open `.prof` with snakeviz |
| `profile_producer.*` | cProfile of the simulator thread (realtime) |
| `resources.csv` | process CPU %, RSS, threads, GPU memory every second |

### Metrics

**Gestures** (scored against the DiscoSim ground truth):
- Network take accuracy: for each take, the most common raw prediction over the 40-frame windows that contain at least 80 % of the stroke (if none does, the best-covered windows).
- Network first correct: seconds from stroke start to the first correct window.
- Drive-DSP take accuracy: the most common non-idle output between the stroke start and the next take.
- DSP Idle false-positive rate.
- Confusion matrices.
- What the network says on windows without any stroke (the checkpoint has no Idle class).

**Model:**
- In-loop latency: forward pass as timed by the Worker.
- Isolated batch-1 micro-benchmark: p50 / p95 / max.
- Parameter count, checkpoint size, device / threads.
- Mean radar reliance.

**Memory & performance, simulator vs model** (report section of that name, `memory_perf` in report.json, `memory.png`):

| | simulator instance | model |
| --- | --- | --- |
| memory when loaded | RSS added by building the scene (avatar, environment, 2 radars) | RSS added by loading the checkpoint |
| working set | RSS added by its first 6 frames (radar synthesis buffers) | RSS growth during inference; GPU activation peak (CUDA) |
| data held | numpy / torch arrays per radar, avatar, environment, DSP state | parameter + buffer MB, parameter count, checkpoint size, input size |
| per step | per frame: heap peak (tracemalloc), wall ms, CPU ms, CPU cores busy | per inference: wall ms in the loop and isolated, CPU ms, cores busy, torch threads |

Plus RSS at each phase: start, torch / gestureEdge imported, simulator built, model loaded, sim frames 0 and 5, run end. Also the process peak and mean RSS, the growth over the run, and the GUI worker's wall / CPU ms per frame. `--torch-profile` adds per-operator CPU memory to `profile_torch.txt`.

**Simulation engine:**
- Per-frame time (p50 / p95 / max) for body pose, radar synthesis per radar and BGT DSP per radar.
- Time the GUI worker takes per frame (preprocess + DSP + model + panels).
- Real-time factor, sim only and end to end.
- cProfile own time grouped by package.
- In realtime mode: late frames and how late.

## CI

`gitlab-ci.yml` (included from the root `.gitlab-ci.yml`):

- **`sim_bench`** runs on merge requests, the default branch and schedules, in the DiscoSim runtime image; compares with the last default-branch report.
- **`sim_bench:realtime`** and **`sim_bench:gpu`** are manual.
- **`discosim:mirror`** (manual) copies the runtime image from ghcr.io into this project's registry, for runners that cannot reach ghcr.io or a private package. Then set the CI/CD variable `DISCOSIM_IMAGE=$CI_REGISTRY_IMAGE/discosim-runtime`.
- **`sim_bench:bundle-linux`** builds the install-free Linux bundle in the runtime image and smoke-runs the frozen binary; **`sim_bench:bundle-windows`** does the same on a runner tagged `windows`. Both run on release tags or by hand and keep the archive for 90 days.

Requirements: a Linux Docker executor that can pull the runtime image (no image builds, no docker-in-docker). The GPU job needs a runner tagged `gpu`; the Windows bundle needs a runner tagged `windows`. Before the first pipeline: build and push the runtime image of the pinned version into this project's container registry from a PC with Docker (DiscoSim: `python scripts/release/build_runtime_image.py --scope gesture --registry <registry>/josepcec/gestureedge --push`; the GitLab registry address is under Deploy > Container registry). Alternative: the `discosim:mirror` job copies the ghcr.io image.

## Notes

- Without torch (only in `--sim-only` runs), DiscoSim's radar synthesis falls back to numpy: about 0.5 s per frame for two radars on 2 CPU cores, so the real-time factor is about 0.37. Virtual pacing still gives exact results. It only takes longer: 3 simulated minutes take about 8 wall minutes.
- The checkpoint is 4-class (Push, Pull, Palm Hold, Palm Tilt). The simulator has no Palm Tilt yet, so takes are Push / Pull / Hold, plus Idle stretches.
- `gestureEdge.gui` imports tkinter at module level. Images without Tk get inert stand-ins. The report's `env.tk` field says which was used.
