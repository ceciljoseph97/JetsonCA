# Infineon 60 GHz gesture POC models (used by `ci/sim_bench/ifx_bench.py`)

Copied from Crossattention `artifacts/simreal/` (trained by `gestureEdge/simreal/ifx_poc_models.py`, 2026-11-27).

- `pretrain/sync_raw_mti_{cnn,tcn}_s{0..4}.pt`: state dicts, CNN (390 k params) and TCN (786 k), trained on the simulated
  Infineon set only (`IFX_60GHz_poc_v4`, DiscoSim fit1 calibration, sync clock), input radar1 raw IF with static clutter
  removed (raw_mti, 100 x 3 x 32 x 64). These are the pretraining weights of the unseen-room result (TCN fine-tuned with
  4-20 real clips per class: 0.95-0.96 macro-F1 vs 0.81-0.86 real-only, `ifx_poc_rooms_v5`).
- `judge/judge.pt`: TorchScript CNN + TCN trained on real recordings only (2000 clips, people u1 u3-u6), input raw IF in any
  scale, output log-probabilities over Push, SwipeLeft, SwipeRight, SwipeUp, SwipeDown. Real test F1 0.997 / 0.928,
  simulated test F1 0.33 / 0.27 (`judge.json`).

Data set: Seifi, Sukianto, Carbonelli, "60 GHz FMCW Radar Gesture Dataset", IEEE DataPort 2024, doi:10.21227/s12w-cc46, CC BY 4.0.
