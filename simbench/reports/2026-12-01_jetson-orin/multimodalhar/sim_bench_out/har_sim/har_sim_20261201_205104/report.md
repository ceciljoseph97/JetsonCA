# Simulated-HAR model benchmark (fail)

model `None` | 0.00 M params | device cuda | people rb_female_adult_07, rb_male_adult_02 | scene lab_room | clocks sync


## Profile per stage

| stage | wall s | per item | CPU (% of one core) | peak RSS MB | GPU peak MB | top packages (own time) |
|---|---|---|---|---|---|---|
| simulate | 735.21 | 52.5 s / take | 302.0 | 2294.6 | 32.8 | builtin 76.6%, other 23.4%, numpy/scipy 0.0%, har_sim 0.0% |

## Latency

- simulation: 52.52 s per take (14 takes, all sensors, 12.0 s each)
- detector: None ms / frame batched; single frame None; recall@IoU0.5 None, mean IoU None
- model forward (batch 1, one None-step window): None
- model compute per window: None MMAC (None GFLOP), achieved None GFLOP/s; by block (MMAC) None
- detector compute per frame: None MMAC, achieved None GFLOP/s
- data preparation per clip (load + crop + resize): None

**error at detect:** RuntimeError: NVML_SUCCESS == r INTERNAL ASSERT FAILED at "/opt/pytorch/c10/cuda/CUDACachingAllocator.cpp":1154, please report a bug to PyTorch. 
