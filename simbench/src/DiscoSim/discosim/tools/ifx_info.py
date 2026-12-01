"""Write the configuration and a README next to a simulated Infineon data set (re-run after any change).

    python -m discosim.tools.ifx_info --out <dataset root> [--reps 5 --batch-size 42]

<root>/README.md, <root>/config/{sensor_preset.json, scene.json, setup.json, characters.csv, discosim_version.txt},
<root>/screenshots/ (explorer captures, added by hand)."""
from __future__ import annotations
import argparse, csv, json, shutil, subprocess, time
from dataclasses import asdict
from pathlib import Path


def main(argv=None):
    import discosim
    from discosim.core import registry
    from discosim.core.config import CameraConfig, DepthConfig, ThermalConfig
    from discosim.avatar import characters as chs
    from discosim.ifx import dataset as ds
    from discosim.tools.ifx_clips import CLASSES, plan
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=42); a = ap.parse_args(argv)
    root = Path(a.out); cfg = root / "config"; cfg.mkdir(parents=True, exist_ok=True); (root / "screenshots").mkdir(exist_ok=True)
    repo = Path(discosim.__file__).resolve().parents[1]
    preset = next(p for p in (repo / "configs" / "sensors").glob("*.json") if "bgt60tr13c_ifx_gesture" in p.read_text())
    shutil.copy(preset, cfg / "sensor_preset.json"); shutil.copy(repo / "discosim" / "env" / "specs" / "ifx_meeting_room.json", cfg / "scene.json")
    chars = chs.available()
    with open(cfg / "characters.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["name", "height_m", "kind", "credit"])
        for c in chars: w.writerow([c["name"], f"{c['height_m']:.3f}", c["kind"], c["credit"]])
    try: commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception: commit = "?"
    dirty = "(+ uncommitted changes)" if subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True).stdout.strip() else ""
    (cfg / "discosim_version.txt").write_text(f"DiscoSim {discosim.__version__}, git {commit} {dirty}\nwritten {time.strftime('%Y-%m-%d %H:%M')}\n")
    r = registry.make("bgt60tr13c_ifx_gesture")
    setup = {"dataset": {"name": "60 GHz FMCW Radar Gesture Dataset", "authors": "Seifi, Sukianto, Carbonelli (Infineon)", "doi": ds.DOI,
                         "licence": "CC BY 4.0", "classes": ds.CLASSES, "rooms": ds.ROOMS},
             "labels": ds.LABELS, "radar_chirp": ds.RADAR, "setup_real": ds.SETUP,
             "sampling_sim": {"distance_m": "choice(0.6, 0.8, 1.0) + N(0, 0.03)", "angle_deg": "choice(-30, 0, 30) + N(0, 3)",
                              "radar_height_m": "U(0.95, 1.35)", "reach_m": "U(0.33, 0.45) in front of the right shoulder", "hand_drop_m": "U(0, 0.15)",
                              "stroke_tempo_scale": "U(0.75, 1.3)", "stroke_amplitude": "U(0.8, 1.2)", "gesture_start_s": "U(0.2, 1.1)",
                              "raise_s": "U(0.35, 0.6)", "lower_s": "U(0.4, 0.7)", "idle_micro_motion_scale": "U(0.5, 1.0)",
                              "body_turn_deg": "N(0, 4)", "radar2": "beside radar1: lateral +-U(0.35, 0.6) m, height +-U(0, 0.15) m, aimed at the gesture centre",
                              "background": "50 % idle (micro-motion only), 50 % random arm movement (ifx_move)"},
             "radar_config": r.to_dict(), "radar_noise": {"nf_db": r.nf_db, "snr_cap_db": r.snr_cap_db},
             "processing": "IF / 4095 (real ADC counts) -> vendored live BGT DSP (DopplerAlgo, MTI 0.8) -> do_preprocessing -> (3, 32, 32) min-max",
             "camera_rgb": {**asdict(CameraConfig()), "pose": "6 cm above radar1, looking at the chest"}, "depth": asdict(DepthConfig()),
             "thermal": asdict(ThermalConfig()), "scene": "ifx_meeting_room (6 x 5 x 2.8 m, plasterboard, concrete floor, table, cabinet, radar tripod)",
             "clocks": {"sync": "all sensors on one system clock, same instants", "async": __import__("discosim.tools.ifx_clips", fromlist=["x"]).ASYNC_TIMING,
                        "async_rates_hz": __import__("discosim.tools.ifx_clips", fromlist=["x"]).ASYNC_RATES},
             "characters": [c["name"] for c in chars], "frames_per_take": ds.RADAR["frames"], "frame_rate_hz": ds.RADAR["frame_rate_hz"]}
    (cfg / "setup.json").write_text(json.dumps(setup, indent=1, default=str))
    n = len(plan(CLASSES, [c["name"] for c in chars], a.reps, 0)); nb = -(-n // a.batch_size)
    cal_f = Path(discosim.__file__).parent / "ifx" / "calibration.json"
    if cal_f.exists():
        cal = json.loads(cal_f.read_text()); shutil.copy(cal_f, cfg / "calibration.json")
        calib_text = (f"Noise floor, chirp jitter (Doppler skirt / near-range residue), leakage, gesture tempo, hand placement, person "
                      f"distance and body micro-motion calibrated by tools/ifx_calibrate against the real training people u1 u3-u6 "
                      f"(score {cal['score']:.2f}; a real person scores {cal['reference_median']:.2f} against the others; holdout "
                      f"{cal.get('holdout') if cal.get('holdout') is None else round(cal['holdout'], 2)}; written {cal['written']}). Details: config/calibration.json.")
    else:
        calib_text = "NOT calibrated: no ifx/calibration.json (DiscoSim < 0.15 sets had a noise floor about 5 x too clean)."
    nf = sum(c["name"].startswith(("rb_female", "rb_business_female")) for c in chars)
    (root / "README.md").write_text(f"""# Simulated Infineon 60 GHz radar gestures (DiscoSim)

Simulated twin of the **60 GHz FMCW Radar Gesture Dataset** (Seifi, Sukianto, Carbonelli, Infineon; IEEE DataPort 2024,
doi:{ds.DOI}, CC BY 4.0), generated with DiscoSim {discosim.__version__} (git {commit}). Configuration: `config/`.

## Folders
| folder | content |
| --- | --- |
| `verify/sync/<Class>/`, `verify/async/<Class>/` | small check set: one take per class for two characters, both clocks, all sensors + raw IF |
| `verify/real/<Class>/` | one real recording per class (room e1), same processing - side by side in the explorer |
| `sim/sync/<Class>/SIM_<Class>_<character>_<seed>.npz` | the data set, all sensors on ONE clock (same 100 instants) |
| `sim/async/<Class>/SIM_<Class>_<character>_<seed>.npz` | the SAME takes (same motion, same seed), every sensor on its OWN clock |
| `sim/batches.csv` | log of every generated take (time, seconds, clocks) |
| `real/<Class>/<name>.npz` | all 21,000 real recordings in the same layout (optional) |
| `config/` | sensor preset, scene, sampling ranges, sensor configs, character list, DiscoSim version |
| `screenshots/` | explorer captures (`Crossattention/explore_dataset.py`) |

## Classes
Push 0, SwipeLeft 1, SwipeRight 2, SwipeUp 3, SwipeDown 4 (as the real data), Background 5 (simulated only: idle or random arm movement).
Swipe left / right = the person's own left / right (assumption; the data set does not say).

## Per take (100 frames, 3 s, 33.3 Hz)
| key | shape / type | sensor |
| --- | --- | --- |
| radar1 | (100, 3, 32, 32) float32 | BGT60TR13C at the data set's position (facing the person, 0.95-1.35 m high) - 3 x 32 x 32 range-Doppler tensors |
| radar2 | (100, 3, 32, 32) float32 | second BGT60TR13C (simulated only) 0.35-0.6 m beside radar1, aimed at the hand; radar2_miss (100,) = 0 |
| rgb | (100, 224, 224, 3) uint8 | RGB camera 6 cm above radar1 (hfov 64 deg) |
| depth | (100, 224, 224) uint16 mm | depth camera, same pose (ToF-like noise) |
| thermal | (100, 120, 160) float16 deg C | LWIR camera, same pose (hfov 57 deg, NETD 0.05 K) |
| joints | (100, J, 3) float16 m | skeleton ground truth (names in meta.joint_names) |
| stroke | (2,) int | first / last frame of the gesture stroke (-1 for Background) |
| raw, raw2 | (100, 3, 32, 64) float32 | simulated IF of radar1 / radar2 in the real data set's layout: synced recording of rep 0 (one take in five); every take with --save-raw |
| label, t, meta | | class id, frame times, JSON with every random choice of the take, sensor poses, character, scene, motion_source + calibration hash |

Real files: radar1 only (radar2 zeros, radar2_miss = 1 - the data set has one radar and no camera).
Both radars are always stored; pick radar1, radar2 or both at processing / training time.

## Clocks: every take is recorded twice
| | sync | async (irregular clocking) |
| --- | --- | --- |
| radar1 | 33.3 Hz system clock | BGT60 over USB: own clock (random phase, ~-460 ppm), host arrival jitter (bench fit) |
| radar2 | same instants as radar1 | independent BGT60 board: own phase / drift, NOT locked to radar1 |
| rgb | at every radar frame | webcam: own 30 Hz clock, 60 ms latency, jitter, spikes, ~2 % dropped frames |
| depth | at every radar frame | RGB-D rig: captured with the rgb frame, own transport |
| thermal | at every radar frame | LWIR core: own 8.7 Hz clock, flat-field freezes, drops |
| arrays | 100 frames, all aligned exactly | 100 radar1 frames; every other stream aligned to radar1 by host arrival (latest frame that had arrived) |
| extra keys | `*_miss` = 0 | `<s>_miss` = 1 where no new frame arrived; `idx_<s>`; `ts_<s>_capture` / `ts_<s>_host` per stream; `t` = radar1 host time, `t_capture` = truth |

Async frames are rendered at their true capture instants, so the content (not only the stamps) is off-grid.

## Setup (as the real data set)
Person 0.6 / 0.8 / 1.0 m from radar1 at -30 / 0 / +30 deg (jittered), facing it; one full right-arm gesture per take
(~0.3-0.5 s stroke) with tempo, reach, amplitude, start time and idle micro-motion randomised; {len(chars)} characters
({nf} female, {len(chars) - nf} male; Microsoft Rocketbox, MIT + Mixamo template); scene `ifx_meeting_room`.
{calib_text}

## Plan
{a.reps} reps x {len(chars)} characters x {len(CLASSES)} classes = {n} takes = {nb} batches of {a.batch_size}
(each batch: all classes for {a.batch_size // len(CLASSES)} characters), each take written twice (sync + async).

## Commands (PowerShell, from `...\\4_code\\DiscoSim`)
```powershell
$D = "C:\\CecilPersonal\\Work\\NextCloud\\Gemeinsame Dateien\\forschung\\AI-DISCO\\5_data\\Gesture\\Simulated\\IFX_60GHz"
python -m discosim.tools.ifx_clips --out "$D\\sim" --reps {a.reps} --batch-size {a.batch_size} --list
python -m discosim.tools.ifx_clips --out "$D\\sim" --reps {a.reps} --batch-size {a.batch_size} --batch next
```

## Open points
- Swipe direction convention (assumed: person's own left / right).
- Camera position invented (no camera in the real data set).
- Gesture frames change the radar maps somewhat more than in the real recordings (calibration pending).
""")
    print("wrote", root / "README.md", "and", cfg)


if __name__ == "__main__":
    main()
