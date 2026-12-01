# Multimodal HAR x DiscoSim benchmark bench_20261201_201855: **PASS**

Scene `configs/presets/241randomwalk.yaml`, radars `bgt60tr13c_safe` @ 5.0 Hz, camera [640, 480] (rendered), seed 0; 180.0 s simulated ({'walking': 104.5, 'still': 38.6, 'empty': 36.9}) in 1763.51 s wall.

## HAR (vs simulator ground truth)

Expected GUI output: walking -> `walking`; standing still / empty room -> no activity. Presence = detect prob >= 0.55 for walking / still, below it for empty. The first 30 frames (6.0 s, the model window filling = calibration) are not scored.

| | activity (GUI output) | presence (detect head) | frames |
|---|---|---|---|
| steady state (window = one class) | 0.93 | 1.0 | 430 |
| all frames | 0.79 | 0.871 | 870 |
| walking | 0.951 | 1.0 (detect mean 0.927) | 284 |
| still | 0.778 | 1.0 (detect mean 0.847) | 72 |
| empty | 1.0 | 1.0 (detect mean 0.001) | 74 |

Reaction time after a change (s): walking p50 0.23 max 2.17 (7/7), still p50 0.57 max 0.91 (4/4), empty p50 4.79 max 4.94 (3/4)

Confusion (steady state, ground truth -> GUI output): {'empty -> none': 74, 'still -> none': 56, 'still -> walking': 16, 'walking -> none': 14, 'walking -> walking': 270}

## Model

`/home/cj/AIDisco/JetsonCA/simbench/src/multimodalhar/dist/multimodalhar-simbench-linux-arm64/sim_bench/_internal/artifacts/walking_bg_audio_v1/best_multimodal_crossattention.pt` labels ['walking'] (all ['background', 'walking']), window 30 frames, image 112, 2881485 params on cuda; GUI gates: detect 0.55, motion True, range [0.3, 2.5] m, smoothing 5, audio absent: no microphone signal (audio_present=False, branch masked)

| | n | p50 ms | p95 ms | max ms |
|---|---|---|---|---|
| in the GUI loop | 871 | 53.783 | 55.402 | 2151.628 |
| isolated (batch 1) | 30 | 38.45 | 38.653 | 39.573 |

Compute per forward: 4779.2 MMAC (9.558 GFLOP), achieved 248.6 GFLOP/s at the isolated p50 on cuda; by block (MMAC): {'camera_encoder': 3793.31, 'radar_encoder': 309.66, 'radar2_encoder': 309.66, 'audio_encoder': 291.96, 'layers': 49.95, 'radar_temporal': 6.13, 'radar2_temporal': 6.13, 'camera_temporal': 6.13, 'audio_temporal': 6.13, 'shared_proj': 0.11, 'coarse_classifier': 0.02, 'subaction_classifier': 0.02, 'human_classifier': 0.02, 'detect_classifier': 0.02, 'activity_classifier': 0.02, 'radar1_quality': 0.0, 'radar2_quality': 0.0, 'camera_quality': 0.0, 'audio_quality': 0.0}

Reliance (mean): {'camera': 0.058, 'radar': 0.942, 'audio': 0.0}

## Memory & performance: simulator vs model

| | simulator instance | model | GUI worker (per frame) |
|---|---|---|---|
| RSS added when loaded (MB) | 18.0 | 130.3 | - |
| RSS added by the first frames (MB) | 668.9 (after 6 frames, incl. renderer) | - | - |
| data held (MB) | 12.47 (radars {'radar1': 4.76, 'radar2': 4.76}, avatar 1.61, env 1.34) | params 10.99 + buffers 0.01 (checkpoint 11.11) | - |
| working memory per step (MB) | heap peak 8.79 | input 5.01; RSS growth 0.0; GPU activations 92.15 | - |
| wall ms p50 / p95 | 1854.471 / 1918.615 per frame (budget 200.0) | 53.783 / 55.402 (isolated 38.45 / 38.653) | 86.101 / 111.195 |
| CPU ms p50 / p95 | 10104.33 / 10306.317 | 52.193 / 54.18 | 94.076 / 207.469 |
| CPU cores busy | 5.41 | 1.0 (6 torch threads) | - |

Simulator per frame (p50 / p95 ms): body 34.252 / 39.886, camera render 1731.068 / 1777.96, radar synth radar1 47.09 / 59.624, radar synth radar2 46.75 / 59.294; GUI radar DSP radar1 4.608 / 4.789, radar2 3.562 / 3.694

Real-time factor: simulator 0.108, end to end 0.102. Process: RSS peak 1995.3 MB, growth during the run 1290.0 MB, CPU 487.9 %.

RSS by phase: start (python + numpy) 47.0 MB -> torch + GUI code imported 499.6 MB -> simulator built 517.6 MB -> model loaded 647.9 MB -> sim frame 0 rendered 1282.4 MB -> sim frame 5 rendered 1316.8 MB -> run end 1937.9 MB

![memory](memory.png)

cProfile own time by package: builtin 93.0 %, other 7.0 %

## Screenshots

90 in `screenshots/`; open `index.html`.

![run](run.gif)

![timeline](timeline.png)


Environment: {'python': '3.10.20', 'os': 'Linux-5.15.148-tegra-aarch64-with-glibc2.35', 'cpu_count': 6, 'ci': False, 'commit': None, 'pipeline': None, 'torch': '2.10.0', 'cuda': True, 'gpu': 'Orin', 'tk': 'tkinter'}
Roots: {'repo': '/home/cj/AIDisco/JetsonCA/simbench/src/multimodalhar/dist/multimodalhar-simbench-linux-arm64/sim_bench/_internal', 'discosim': '/home/cj/AIDisco/JetsonCA/simbench/src/multimodalhar/dist/multimodalhar-simbench-linux-arm64/sim_bench/_internal'}
