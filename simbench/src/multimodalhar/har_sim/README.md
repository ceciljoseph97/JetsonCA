# Simulated-HAR model in CI

The multimodal cross-attention HAR model trained only on DiscoSim's simulated HAR set (`har_sim_v3`):
2 x BGT60TR13C range-Doppler (rd32), RGB, depth and thermal, no audio. Seven activities: exercise, sit_floor,
stand_idle, stand_up, walk_fast, walk_slow, wave. Configuration C (radar dropout per radar) with person-centred camera
input from a pretrained detector, seed 2. See [model_card.json](model_card.json) for its lineage, held-out people,
reference numbers and gates.

| file | what |
| --- | --- |
| `../artifacts/har_sim_v3_Cdet_s2/best_har_sim.pt` | simulation-only model (weights + configuration, including the person split) |
| `../artifacts/har_sim_v3_Cdet_s2/real_finetuned.pt` | the same model fine-tuned on 4 real walking + 4 real waving clips (weights only; configuration of the model above) |
| `../artifacts/har_sim_v3_Cdet_s2/report.json` | training-time test: held-out people, lab room (never trained on): macro-F1 0.964 sync / 0.963 async |
| `../artifacts/har_sim_v3_Cdet_s2/real_test_report.json` | real recordings: zero-shot acc 0.51, fine-tuned 0.90 (radar only 0.94, RGB only 0.75) |
| `har_sim_model.py`, `train_har_sim.py`, `person_boxes.py` | model, trainer, detector boxes: copies from `AI-DISCO/4_code/Crossattention` (sha256 6c0a3f64a623959c / 8c9e633fb35230d9 / 8f17a8e6c0484654...). Change them there, copy them here. |
| `eval_har_sim.py` | evaluation + gates (CI) |
| `pack_eval_set.py`, `fetch_eval_set.py`, `eval_sets.json` | evaluation sets in this project's package registry |

## CI (`ci/har_sim/gitlab-ci.yml`)
- **`har_sim:smoke`**, on every push: both checkpoints load strictly and give finite outputs with all sensors, radar only, without radar1, and as on the real rig (radar2, depth and thermal absent).
- **`har_sim:eval`**, on merge requests, the default branch and schedules:
  - the held-out people in the lab room, sync and async;
  - every stream removed, and one sensor type only;
  - plus the real recordings when a real set is uploaded.
  - It fails below the gates in `model_card.json`: macro-F1 >= 0.90, radar only >= 0.85, at most 0.03 below the reference on the reference cell, and fine-tuned real accuracy >= 0.85.
  - Report: `har_sim_out/report.md` / `.json`, plus metrics in the merge-request widget.
  - Until an evaluation set is uploaded, the job is **skipped** (exit 77). Set `HAR_SIM_REQUIRE=1` to make that a failure.

## One-time setup: upload the evaluation sets
Run in this repo, with a Python that has torch (the Crossattention environment):

1. **Simulated set.** From the original data, so the numbers match the reference exactly:
   ```
   python har_sim/pack_eval_set.py sim --from "<AI-DISCO>/5_data/HAR/Simulated/har_sim_v3"
   ```
   Without `har_sim_v3` on this PC, regenerate the same takes (same rooms and seeds) with DiscoSim's `har_clips`. The detector boxes are then computed with torchvision:
   ```
   python har_sim/pack_eval_set.py sim --generate --discosim ../DiscoSim --python <DiscoSim env python> --box-python <torch+torchvision python>
   ```
   `--people 4` packs only 4 of the 8 held-out people (smaller; the reference comparison is then skipped).
2. **Real set:**
   ```
   python har_sim/pack_eval_set.py real --from ../../Crossattention/data
   ```
3. **Upload** each file, with a token from GitLab > Preferences > Access tokens, scope `api`:
   ```
   python har_sim/pack_eval_set.py upload dist-har/<file>.tar.gz --token <token>
   ```
4. **Commit `har_sim/eval_sets.json`.** The next pipeline fetches the sets (cached per runner) and evaluates.

## Locally
```
python har_sim/eval_har_sim.py --smoke
python har_sim/eval_har_sim.py --data <set> [--real-data ../../Crossattention/data] --gate
```
