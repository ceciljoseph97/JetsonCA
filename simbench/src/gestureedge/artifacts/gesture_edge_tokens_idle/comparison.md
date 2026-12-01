accuracy (higher is better)
| test condition | hybrid | baseline |
| --- | --- | --- |
| clean | 0.912 ± 0.027 | 0.879 ± 0.079 |
| arrival_jitter_40ms | 0.907 ± 0.027 | 0.879 ± 0.079 |
| drop_10pct | 0.913 ± 0.029 | 0.886 ± 0.069 |
| interleaved_half_rate | 0.883 ± 0.043 | 0.816 ± 0.055 |
| interleaved_plus_jitter_20ms | 0.883 ± 0.047 | 0.801 ± 0.059 |
| radar2_missing | 0.852 ± 0.021 | 0.845 ± 0.091 |
| swapped | 0.901 ± 0.029 | 0.879 ± 0.079 |
| radar1_junk | 0.677 ± 0.064 | 0.419 ± 0.104 |
| radar2_junk | 0.871 ± 0.047 | 0.552 ± 0.125 |
| heldout_blocked | 0.624 ± 0.192 | 0.400 ± 0.078 |

calibration error ECE (lower is better)
| test condition | hybrid | baseline |
| --- | --- | --- |
| clean | 0.118 ± 0.018 | 0.134 ± 0.017 |
| arrival_jitter_40ms | 0.119 ± 0.016 | 0.134 ± 0.020 |
| drop_10pct | 0.120 ± 0.012 | 0.124 ± 0.033 |
| interleaved_half_rate | 0.128 ± 0.023 | 0.114 ± 0.024 |
| interleaved_plus_jitter_20ms | 0.127 ± 0.007 | 0.096 ± 0.024 |
| radar2_missing | 0.119 ± 0.035 | 0.163 ± 0.023 |
| swapped | 0.112 ± 0.017 | 0.134 ± 0.017 |
| radar1_junk | 0.119 ± 0.028 | 0.370 ± 0.127 |
| radar2_junk | 0.133 ± 0.030 | 0.278 ± 0.070 |
| heldout_blocked | 0.265 ± 0.102 | 0.421 ± 0.078 |

(5-fold, 3 timing draws per test clip, token test windows 4 s, baseline test windows 8 s, 1866s)
