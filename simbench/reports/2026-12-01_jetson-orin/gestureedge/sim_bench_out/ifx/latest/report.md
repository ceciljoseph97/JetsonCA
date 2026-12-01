# Infineon POC models on DiscoSim: PASS

run ifx_20261201_193633, device cuda, 30 fresh takes (6 per class), characters ['rb_female_adult_02', 'rb_female_adult_03', 'rb_female_adult_10', 'rb_male_adult_04', 'rb_male_adult_05', 'rb_male_adult_21'], total wall 265.0 s

| model | macro-F1 (ensemble) | per seed mean +- sd | accuracy | p(true) | recall Push / Left / Right / Up / Down | reference |
| --- | --- | --- | --- | --- | --- | --- |
| sim_pretrained_cnn | 0.966 | 0.936 +- 0.042 (5 seeds) | 0.967 | 0.754 | 0.833 / 1.0 / 1.0 / 1.0 / 1.0 | sim-test F1 0.933, real-test F1 0.656 |
| sim_pretrained_tcn | 1.0 | 0.973 +- 0.014 (5 seeds) | 1.0 | 0.883 | 1.0 / 1.0 / 1.0 / 1.0 / 1.0 | sim-test F1 0.952, real-test F1 0.621 |
| judge | 0.369 | - | 0.433 | 0.42 | 0.833 / 0.167 / 0.5 / 0.0 / 0.667 | sim-test F1 CNN 0.331 / TCN 0.274 at export |

Reading: sim-pretrained on fresh simulated takes = the simulator still makes the data the models learned (drops here mean DiscoSim's radar chain or take sampler changed). Judge on simulated takes = realism (how real-looking the simulated gestures are to models trained only on the real recordings; higher is better, real people score 0.93-1.0).

## Models

| model | params | batch-1 p50 / p95 ms | MMAC per clip | GFLOP/s achieved |
| --- | --- | --- | --- | --- |
| cnn | 389,509 | 10.663 / 10.7 | 2090.6 | 392.1 |
| tcn | 785,797 | 11.721 / 11.924 | 2130.0 | 363.4 |
| judge | 1,175,306 | 22.699 / 22.753 | 4220.6 |  |

## Simulator

30 takes, 8.534 s per 3 s take (p95 10.841); per frame: body 27.832 ms, radar synthesis 22.645 ms, DSP 3.92 ms; take setup 3.092 s; real-time factor 0.352 (sim s per wall s)

process RSS max 2824.1 MB, CPU mean 97.4 %, GPU peak 475.7 MB
