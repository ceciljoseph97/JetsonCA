# Token model on DiscoSim: PASS

run tokens_20261201_192402, checkpoint `artifacts/gesture_edge_tokens_idle/best_token_hybrid.pt`, device cuda, 120.0 s simulated, 11 takes, total wall 749.1 s

| condition | take acc | real-clip ref | idle FP | first correct p50 (s) | reliance r1/r2 | forward p50 / p95 ms | push p50 ms | dropped r1/r2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sync | 0.818 | 0.912 (clean) | 1.0 | 2.27 | [0.505, 0.495] | 10.188 / 10.433 | 9.198 | 0/0 |
| bench_pair | 0.909 | 0.907 (arrival_jitter_40ms) | 0.877 | 2.155 | [0.497, 0.503] | 10.214 / 10.351 | 9.199 | 0/0 |
| independent_usb | 0.909 | 0.883 (interleaved_half_rate) | 1.0 | 2.38 | [0.498, 0.502] | 10.24 / 10.374 | 9.221 | 0/0 |
| stress | 0.909 | 0.883 (interleaved_plus_jitter_20ms) | 1.0 | 2.39 | [0.498, 0.502] | 10.21 / 10.395 | 9.211 | 7/9 |
| radar2_missing | 0.909 | 0.852 (radar2_missing) | 0.96 | 2.805 | [1.0, 0.0] | 9.311 / 9.549 | 6.661 | 0/0 |
| radar1_junk | 0.727 | 0.677 (radar1_junk) | 0.842 | 2.53 | [0.276, 0.724] | 9.348 / 9.569 | 6.675 | 0/0 |
| radar2_junk | 0.909 | 0.871 (radar2_junk) | 0.93 | 2.38 | [0.721, 0.279] | 9.349 / 9.542 | 6.679 | 0/0 |

Per class (take accuracy):

| condition | Palm_Hold | Pull | Push |
| --- | --- | --- | --- |
| sync | 0.5 | 1.0 | 1.0 |
| bench_pair | 0.75 | 1.0 | 1.0 |
| independent_usb | 0.75 | 1.0 | 1.0 |
| stress | 0.75 | 1.0 | 1.0 |
| radar2_missing | 0.75 | 1.0 | 1.0 |
| radar1_junk | 0.25 | 1.0 | 1.0 |
| radar2_junk | 0.75 | 1.0 | 1.0 |

Timing as scheduled by DiscoSim (`discosim.core.timing.TimingModel`):

| condition | radar | preset / clock | drift ppm | latency p50 / p95 / max ms | r2-r1 capture p50 ms |
| --- | --- | --- | --- | --- | --- |
| sync | radar1 | None / system | 0.0 | 0.0 / 0.0 / 0.0 | 0.0 |
| sync | radar2 | None / system | 0.0 | 0.0 / 0.0 / 0.0 | 0.0 |
| bench_pair | radar1 | bgt60_usb / own | -456.6 | 36.57 / 45.73 / 57.143 | 0.0 |
| bench_pair | radar2 | bgt60_pair / follow | 0.0 | 36.69 / 46.103 / 65.444 | 0.0 |
| independent_usb | radar1 | bgt60_usb / own | -456.6 | 36.558 / 45.726 / 57.143 | -99.773 |
| independent_usb | radar2 | bgt60_usb / own | -454.3 | 36.48 / 45.344 / 58.908 | -99.773 |
| stress | radar1 | bgt60_usb_stress / own | -9.3 | 18.837 / 31.738 / 53.633 | -97.734 |
| stress | radar2 | bgt60_usb_stress / own | 28.5 | 18.698 / 31.744 / 88.078 | -97.734 |
| radar2_missing | radar1 | bgt60_usb / own | -456.6 | 36.57 / 45.73 / 57.143 | 0.0 |
| radar2_missing | radar2 | bgt60_pair / follow | 0.0 | 36.69 / 46.103 / 65.444 | 0.0 |
| radar1_junk | radar1 | bgt60_usb / own | -456.6 | 36.57 / 45.73 / 57.143 | 0.0 |
| radar1_junk | radar2 | bgt60_pair / follow | 0.0 | 36.69 / 46.103 / 65.444 | 0.0 |
| radar2_junk | radar1 | bgt60_usb / own | -456.6 | 36.57 / 45.73 / 57.143 | 0.0 |
| radar2_junk | radar2 | bgt60_pair / follow | 0.0 | 36.69 / 46.103 / 65.444 | 0.0 |

## Model

params 530,885 (2.03 MB), track_dim 8, torch 2.10.0, 6 threads, window 40 tokens

* encode_frame: p50 1.922 ms, p95 1.982 ms; 10.4 MMAC = 0.021 GFLOP, 10.8 GFLOP/s achieved
* forward_window: p50 8.146 ms, p95 8.421 ms; 14.8 MMAC = 0.03 GFLOP, 3.6 GFLOP/s achieved

## Simulator

renders {'radar1': 2393, 'radar2': 2390}, cache hits 1802; body 41.971 ms, radar synth + DSP per map 70.719 ms (p95 75.306)
real-time factor for one radar pair: 1.39 (sim s per wall s, 1.0 = live at 5.0 Hz)

process RSS max 2047.9 MB, CPU mean 93.9 %, GPU peak 103.5 MB

Take accuracy: majority of the token model's predictions over windows (t - span, t] covering >= 80 % of the stroke (sim_bench.score). Real-clip reference = the training report's closest stress test on recorded BGT clips (not the same data).
