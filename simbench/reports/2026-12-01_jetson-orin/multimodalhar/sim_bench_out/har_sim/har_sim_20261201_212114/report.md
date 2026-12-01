# Simulated-HAR model benchmark (pass)

model `/home/cj/AIDisco/JetsonCA/simbench/src/multimodalhar/dist/multimodalhar-simbench-linux-arm64/sim_bench/_internal/artifacts/har_sim_v3_Cdet_s2/best_har_sim.pt` | 3.11 M params | device cuda | people rb_female_adult_07, rb_male_adult_02 | scene lab_room | clocks sync

## HAR result (people and room never trained on)

| cell | macro-F1 | accuracy | clips | reference | ms / clip (batch 8) |
|---|---|---|---|---|---|
| lab_room|sync | 1.000 | 1.000 | 14 | 0.964 (+0.036) | 166.0 |

### lab_room|sync

per class F1: exercise 1.00, sit_floor 1.00, stand_idle 1.00, stand_up 1.00, walk_fast 1.00, walk_slow 1.00, wave 1.00

without one stream: radar1 0.924, radar2 1.000, rgb 1.000, depth 1.000, thermal 1.000, radar1+radar2 0.467

one sensor type only: radar only 1.000, rgb only 0.109, depth only 0.633, thermal only 0.376

confusion (true: predicted counts): exercise: exercise 2; sit_floor: sit_floor 2; stand_idle: stand_idle 2; stand_up: stand_up 2; walk_fast: walk_fast 2; walk_slow: walk_slow 2; wave: wave 2

## Profile per stage

| stage | wall s | per item | CPU (% of one core) | peak RSS MB | GPU peak MB | top packages (own time) |
|---|---|---|---|---|---|---|
| simulate | 757.13 | 54.1 s / take | 296.0 | 1400.9 | 21.6 | builtin 75.5%, other 24.5%, numpy/scipy 0.0%, har_sim 0.0% |
| detect | 107.54 | 99.66 ms / frame | 29.0 | 2653.3 | 624.4 | builtin 84.6%, other 14.9%, har_sim 0.5% |
| model | 26.6 | 72.97 ms / clip (forward) | 124.0 | 2908.5 | 821.6 | har_sim 39.0%, builtin 35.2%, other 25.8% |

## Latency

- simulation: 54.08 s per take (14 takes, all sensors, 12.0 s each)
- detector: 99.66 ms / frame batched; single frame {'n': 20, 'mean': 101.0, 'p50': 100.05, 'p95': 108.11, 'max': 110.44}; recall@IoU0.5 0.876, mean IoU 0.773
- model forward (batch 1, one 30-step window): {'n': 12, 'mean': 73.03, 'p50': 72.97, 'p95': 73.51, 'max': 73.85}
- model compute per window: 11665.0 MMAC (23.33 GFLOP), achieved 319.7 GFLOP/s; by block (MMAC) {'encoder': 11565.71, 'layers': 68.44, 'temporal': 30.64, 'shared_proj': 0.15, 'activity_classifier': 0.02, 'quality': 0.0}
- detector compute per frame: 10668.2 MMAC, achieved 213.3 GFLOP/s
- data preparation per clip (load + crop + resize): {'n': 13, 'mean': 62.38, 'p50': 62.0, 'p95': 66.14, 'max': 69.63}
