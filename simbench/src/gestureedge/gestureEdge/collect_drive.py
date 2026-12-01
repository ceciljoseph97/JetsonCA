"""Save / count live BGT Push-Pull-Hold + Palm Tilt clips.

Each clip waits for a key. Enter records, n skips the class, q stops.
Space during a take ends it early. A radar2 miss is stored as zeros, not a copy of radar1.

  python gestureEdge/collect_drive.py --out artifacts/gesture_edge_bgt_both --reps 10
  python gestureEdge/collect_drive.py --out artifacts/gesture_edge_bgt_one --reps 10

  # "no gesture" clips for the token model (old 4-class training ignores this folder)
  python gestureEdge/collect_drive.py --class Idle --out artifacts/gesture_edge_bgt_idle --reps 15

Idle = everything that is not one of the gestures: hand resting on the desk, no
hand at all, reaching past the radars, typing, shifting in the chair, the hand
moving in and out of view. Not a palm held still over the radars: that is Palm Hold.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
  sys.path.insert(0, str(_ROOT))

from gestureEdge.preprocess import BGT_LABELS, DRIVE_LABELS, SOLI_ID_TO_NAME, live_rd_to_frame


IDLE_LABEL = "Idle"
IDLE_SOLI_ID = 11  # DeepSoli "Background"
COLLECT_LABELS: tuple[str, ...] = tuple(BGT_LABELS) + (IDLE_LABEL,)


def slug_for(label: str) -> str:
  return str(label).replace(" ", "_")


def class_dir(root: Path, label: str) -> Path:
  d = Path(root) / slug_for(label)
  d.mkdir(parents=True, exist_ok=True)
  return d


def _label_id(label: str) -> int:
  if label.lower() == IDLE_LABEL.lower():
    return IDLE_SOLI_ID
  if label in DRIVE_LABELS:
    return list(DRIVE_LABELS).index(label)
  for gid, name in SOLI_ID_TO_NAME.items():
    if name.lower() == label.lower() or name.replace(" ", "_").lower() == slug_for(label).lower():
      return int(gid)
  raise ValueError(f"Unknown collect label {label}")


def count_clips(root: Path) -> dict[str, int]:
  root = Path(root)
  out = {}
  for name in COLLECT_LABELS:
    d = root / slug_for(name)
    out[name] = len(list(d.glob("*.npz"))) if d.is_dir() else 0
  return out


def next_idx(folder: Path) -> int:
  existing = sorted(folder.glob("*.npz"))
  if not existing:
    return 0
  nums = []
  for p in existing:
    try:
      nums.append(int(p.stem))
    except ValueError:
      continue
  return (max(nums) + 1) if nums else 0


def save_clip(
  root: Path,
  label: str,
  radar1: torch.Tensor | np.ndarray,
  radar2: torch.Tensor | np.ndarray | None,
  radar2_miss: np.ndarray | None = None,
) -> Path:
  folder = class_dir(root, label)
  idx = next_idx(folder)
  r1 = radar1.detach().cpu().numpy() if isinstance(radar1, torch.Tensor) else np.asarray(radar1)
  if radar2 is None:
    r2 = r1
  else:
    r2 = radar2.detach().cpu().numpy() if isinstance(radar2, torch.Tensor) else np.asarray(radar2)
  lab_i = _label_id(label)
  path = folder / f"{idx:04d}.npz"
  payload = dict(
    radar1=np.asarray(r1, dtype=np.float32),
    radar2=np.asarray(r2, dtype=np.float32),
    label=np.int64(lab_i),
  )
  if radar2_miss is not None:
    payload["radar2_miss"] = np.asarray(radar2_miss, dtype=np.uint8)
  np.savez_compressed(path, **payload)
  man = Path(root) / "manifest.json"
  man.write_text(json.dumps(count_clips(root), indent=2), encoding="utf-8")
  return path


def _drain_keys() -> None:
  try:
    import msvcrt
  except ImportError:
    return
  while msvcrt.kbhit():
    msvcrt.getwch()


def _stop_pressed() -> bool:
  """Space or q ends the take. Enter from the prompt is already consumed."""
  try:
    import msvcrt
  except ImportError:
    return False
  hit = False
  while msvcrt.kbhit():
    ch = msvcrt.getwch()
    if ch in (" ", "q", "Q", "\x1b"):
      hit = True
  return hit


def _fresh_frame(session) -> tuple | None:
  t1, t2 = session.read_tensors()
  if t1 is None or int(session._miss_streak[0]) != 0:
    return None
  f1 = live_rd_to_frame(t1)
  if t2 is not None and int(session._miss_streak[1]) == 0:
    return f1, live_rd_to_frame(t2), False
  return f1, torch.zeros_like(f1), True


def _ask(label: str, i: int, reps: int) -> str:
  print(
    f"\n>>> {label}  {i + 1}/{reps}    Enter=record    n=next class    q=quit",
    flush=True,
  )
  line = input().strip().lower()
  if line == "q":
    return "quit"
  if line == "n":
    return "next"
  return "record"


def _prompt_and_record(session, n: int, label: str):
  _drain_keys()
  print(f"  RECORD {label}  (space=stop)", flush=True)
  f1, f2, miss = [], [], []
  t0 = time.time()
  while len(f1) < n:
    if _stop_pressed():
      break
    got = _fresh_frame(session)
    if got is not None:
      a, b, missed = got
      f1.append(a)
      f2.append(b)
      miss.append(missed)
      print(f"  {len(f1)}/{n}", end="\r", flush=True)
    else:
      time.sleep(0.01)
    if time.time() - t0 > 60:
      break
  print(flush=True)
  if len(f1) < 8:
    print(f"  discarded ({len(f1)} frames)", flush=True)
    return None
  return (
    torch.stack(f1, 0),
    torch.stack(f2, 0),
    np.asarray(miss, dtype=np.uint8),
  )


def parse_args():
  p = argparse.ArgumentParser(description="Collect BGT Push/Pull/Palm Hold/Palm Tilt (and Idle) clips")
  p.add_argument("--out", type=Path, default=Path("artifacts/gesture_edge_bgt"))
  p.add_argument("--class", dest="only_class", type=str, default=None, help="Push | Pull | Palm Hold | Palm Tilt | Idle")
  p.add_argument("--reps", type=int, default=10, help="Stop each class once the folder already has this many clips")
  p.add_argument("--window", type=int, default=40)
  p.add_argument("--num-rx", type=int, default=3)
  p.add_argument("--radar-profile", default="gesture")
  p.add_argument("--frame-rate", type=float, default=5.0)
  p.add_argument("--radar1-uuid", type=str, default=None)
  p.add_argument("--radar2-uuid", type=str, default=None)
  return p.parse_args()


def main():
  args = parse_args()
  from radar_utils import DualRadarSession

  labels = [args.only_class] if args.only_class else list(COLLECT_LABELS)
  resolved = []
  for lab in labels:
    key = lab.strip().lower().replace("_", " ")
    hit = None
    for name in COLLECT_LABELS:
      if key == name.lower() or key == slug_for(name).lower().replace("_", " "):
        hit = name
        break
    if hit is None:
      raise SystemExit(f"Unknown class {lab}; use {list(COLLECT_LABELS)}")
    resolved.append(hit)
  labels = resolved
  kwargs = dict(
    num_rx=args.num_rx,
    profile=args.radar_profile,
    frame_rate_hz=args.frame_rate,
    radar1_uuid=args.radar1_uuid,
    radar2_uuid=args.radar2_uuid,
    mirror_radar2=True,
  )
  import inspect

  sig = inspect.signature(DualRadarSession.__init__)
  kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
  args.out.mkdir(parents=True, exist_ok=True)
  print("counts", count_clips(args.out), flush=True)
  with DualRadarSession(**kwargs) as session:
    print(session.status_text, flush=True)
    if not session.slots[0].available:
      raise SystemExit("radar1 not available\n" + session.diagnose())
    print("Enter records one clip. n skips to the next class. q stops. space ends a take early.", flush=True)
    for lab in labels:
      have = count_clips(args.out).get(lab, 0)
      if have >= args.reps:
        print(f"skip {lab} ({have}/{args.reps})", flush=True)
        continue
      while count_clips(args.out).get(lab, 0) < args.reps:
        have = count_clips(args.out).get(lab, 0)
        action = _ask(lab, have, args.reps)
        if action == "quit":
          print("stopped", count_clips(args.out), flush=True)
          return
        if action == "next":
          break
        got = _prompt_and_record(session, args.window, lab)
        if got is None:
          continue
        r1, r2, miss = got
        path = save_clip(args.out, lab, r1, r2, radar2_miss=miss)
        n_miss = int(np.asarray(miss).sum())
        have = count_clips(args.out).get(lab, 0)
        print(
          f"  saved {path}  ({have}/{args.reps})  radar2_miss={n_miss}/{len(miss)}  {count_clips(args.out)}",
          flush=True,
        )
  print("done", count_clips(args.out), flush=True)


if __name__ == "__main__":
  main()
