# gestureEdge x DiscoSim benchmark bench_20261201_191858: **PASS**

Scene `configs/presets/gesture_table_colocated.yaml`, radar `bgt60tr13c_gesture` @ 5.0 Hz, 11 takes of ['Push', 'Pull', 'Hold'] (sweep), seed 0; 120.0 s simulated in 125.07 s wall (pace `virtual`, sense `lockstep`).

## Gestures (vs simulator ground truth)

| | network | drive DSP |
|---|---|---|
| take accuracy | 0.364 | 0.909 |
| first correct after stroke start, p50 (s) | 0.14 | 1.71 |

Per class: Palm_Hold net 0.0 / DSP 0.75 (n=4), Pull net 1.0 / DSP 1.0 (n=4), Push net 0.0 / DSP 1.0 (n=3)

DSP Idle false-positive rate 0.727 (11 frames); network on Idle-only windows: {}

Confusion (network): {'Palm_Hold -> Pull': 4, 'Pull -> Pull': 4, 'Push -> Pull': 3}

Confusion (DSP): {'Palm_Hold -> Palm Hold': 3, 'Palm_Hold -> Pull': 1, 'Pull -> Pull': 4, 'Push -> Push': 3}

## Model

`/home/cj/AIDisco/JetsonCA/simbench/src/gestureedge/dist/gestureedge-simbench-linux-arm64/sim_bench/_internal/artifacts/gesture_edge_bgt/best_gesture_edge.pt` (gesture_edge, window 40, 950148 params, 3.64 MB) on cuda (torch 2.10.0, 6 threads)

| | n | p50 ms | p95 ms | max ms |
|---|---|---|---|---|
| in the GUI loop | 561 | 10.31 | 10.881 | 2162.508 |
| isolated (batch 1) | 50 | 8.09 | 8.247 | 8.277 |

Compute per forward: 870.4 MMAC (1.741 GFLOP), achieved 215.2 GFLOP/s at the isolated p50; by block (MMAC): {'cnn': 828.38, 'cross': 21.05, 'lstm': 20.97, 'head': 0.03}

Radar reliance (mean radar1 / radar2): [0.5, 0.5]

## Simulation engine

Budget 200.0 ms per frame; real-time factor sim-only **1.081**, end-to-end (sim + GUI worker) **0.959**

| stage | p50 ms | p95 ms | max ms |
|---|---|---|---|
| frame (all) | 184.519 | 192.8 | 706.062 |
| body pose | 42.574 | 44.667 | 50.373 |
| radar synth radar1 | 47.195 | 54.526 | 494.608 |
| radar synth radar2 | 54.548 | 56.055 | 104.874 |
| BGT DSP radar1 | 19.747 | 21.989 | 70.779 |
| BGT DSP radar2 | 19.723 | 20.759 | 22.953 |
| GUI worker (preprocess + DSP + model + panels) | 18.877 | 19.833 | 2242.534 |

## Memory & performance: simulator vs model

| | simulator instance | model | GUI worker (per frame) |
|---|---|---|---|
| RSS added when loaded (MB) | 11.0 | 148.5 | - |
| RSS added by the first frames (working set, MB) | 618.5 (after 6 frames) | see RSS growth below | - |
| data held (MB) | 7.35 (radars {'radar1': 2.02, 'radar2': 2.02}, avatar 1.61, env 0.2) | params 3.62 + buffers 0.0 (950148 params; checkpoint 3.64) | - |
| working memory per step (MB) | heap peak 10.88 per frame | input 0.938; RSS growth 0.0; GPU activations 10.56 | - |
| wall ms p50 / p95 | 184.519 / 192.8 per frame (budget 200.0) | 10.31 / 10.881 per inference (isolated 8.09 / 8.247) | 18.877 / 19.833 |
| CPU ms p50 / p95 | 167.332 / 174.456 | 12.831 / 13.708 | 18.415 / 19.389 |
| CPU cores busy | 0.9 | 0.97 (6 torch threads, cuda) | - |

Process: RSS peak 1699.8 MB (mean 1253.5), growth during the run 1016.5 MB, CPU 122.8 % mean, GPU peak 101.4 MB

RSS by phase: start (python + numpy) 44.7 MB -> torch + gestureEdge imported 496.9 MB -> simulator built 507.9 MB -> model loaded 656.4 MB -> sim frame 0 rendered 897.2 MB -> sim frame 5 rendered 1274.9 MB -> run end 1672.9 MB

![memory](memory.png)

cProfile own time by package (main): other 60.9 %, builtin 38.9 %, radar_utils/cv2 0.2 %

Resources: {'rss_mb': {'mean': 1263.9, 'max': 1782.6}, 'cpu_proc_pct': {'mean': 122.3, 'max': 595.7}, 'cpu_sys_pct': {'mean': 21.3, 'max': 100.0}, 'gpu_alloc_mb': {'mean': 10.6, 'max': 89.5}, 'gpu_peak_mb': {'mean': 67.5, 'max': 101.4}}

## Screenshots

60 screenshots in `screenshots/` (every 10 frames, 1118.5 ms each, camera render); open `index.html` for the gallery.

![run](run.gif)

![timeline](timeline.png)


Environment: {'python': '3.10.20', 'os': 'Linux-5.15.148-tegra-aarch64-with-glibc2.35', 'cpu_count': 6, 'ci': False, 'commit': None, 'pipeline': None, 'torch': '2.10.0', 'cuda': True, 'gpu': 'Orin', 'tk': 'tkinter'}
Roots: {'gestureedge': '/home/cj/AIDisco/JetsonCA/simbench/src/gestureedge/dist/gestureedge-simbench-linux-arm64/sim_bench/_internal', 'discosim': '/home/cj/AIDisco/JetsonCA/simbench/src/gestureedge/dist/gestureedge-simbench-linux-arm64/sim_bench/_internal'}
