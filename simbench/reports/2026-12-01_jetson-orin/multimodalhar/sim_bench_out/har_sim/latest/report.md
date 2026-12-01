# Simulated-HAR model benchmark (fail)

model `None` | 0.00 M params | device cuda | people rb_female_adult_07, rb_male_adult_02 | scene lab_room | clocks sync


## Profile per stage

| stage | wall s | per item | CPU (% of one core) | peak RSS MB | GPU peak MB | top packages (own time) |
|---|---|---|---|---|---|---|
| simulate | 772.22 | 55.2 s / take | 291.0 | 1429.6 | 21.6 | builtin 76.8%, other 23.2%, numpy/scipy 0.0%, har_sim 0.0% |

## Latency

- simulation: 55.16 s per take (14 takes, all sensors, 12.0 s each)
- detector: None ms / frame batched; single frame None; recall@IoU0.5 None, mean IoU None
- model forward (batch 1, one None-step window): None
- model compute per window: None MMAC (None GFLOP), achieved None GFLOP/s; by block (MMAC) None
- detector compute per frame: None MMAC, achieved None GFLOP/s
- data preparation per clip (load + crop + resize): None

**error at detect:** RuntimeError: operator torchvision::nms does not exist
