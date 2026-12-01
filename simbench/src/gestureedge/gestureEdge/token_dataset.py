"""Token datasets: BGT npz clips and DeepSoli clips -> timestamped token sets.

A clip becomes a set of (frame, time, sensor) tokens drawn by ``timing.sample_timing``.
Recorded misses (``radar2_miss``) and all-zero frames are real holes: they never
become tokens. Soli is single-sensor; half the time it is presented as two
pseudo-sensors with independent sampling (and a little noise on the copy), so the
fusion layers see two streams that are not frame-locked.

Sensor effects (``apply_sensor_effects``) run before sampling:
  swap  reverse the sensor order, so no radar index can become a shortcut
  junk  replace one sensor with noise-like maps that match a real occluded radar
        (mean ~0.15, peak/mean ~4, slow frame-to-frame change), optionally with
        a faint copy of the real hand mixed in

With ``track=True`` each token also gets its radar's hand-track features and the
clip gets one fused-track vector (see ``track.py``).

Labels: the four BGT gestures plus "Idle" (no gesture: BGT clips recorded with
``collect_drive.py --class Idle`` and DeepSoli Background). Training windows have a
random length (``span_frames``), and with ``mix_p`` a clip is joined to another one
(rest -> gesture, gesture -> rest, gesture -> gesture). The label of a joined clip is
what happened in the last ``recent_frames`` frames, so the model learns to follow
changes instead of naming the whole window.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocess import BGT_LABELS, BGT_SLUGS, BGT_SOLI_IDS, soli_clip_to_tensor
from .timing import STRESS, TRAIN_BGT, TRAIN_SOLI, TimingSpec, merge_tokens, sample_timing
from .track import FUSED_DIM, TRACK_DIM, TrackParams, track_features_for_tokens

BGT_PERIOD_S = 0.2  # clips were recorded at the 5 fps GUI default
SOLI_TO_BGT = {gid: i for i, gid in enumerate(BGT_SOLI_IDS)}  # Push, Pull, Palm Hold, Palm Tilt
IDLE_LABEL = "Idle"
TOKEN_LABELS: tuple[str, ...] = tuple(BGT_LABELS) + (IDLE_LABEL,)
IDLE = len(BGT_LABELS)
SOLI_BACKGROUND_ID = 11
SOLI_TO_TOKEN = dict(SOLI_TO_BGT) | {SOLI_BACKGROUND_ID: IDLE}
TOKEN_SLUGS = tuple(BGT_SLUGS) + (IDLE_LABEL,)


def index_token_clips(root: Path) -> list[tuple[Path, int]]:
  """BGT npz clips under root/<class folder>/, the four gestures and Idle."""
  root = Path(root)
  out: list[tuple[Path, int]] = []
  if not root.is_dir():
    return out
  lookup = {slug.lower(): i for i, slug in enumerate(TOKEN_SLUGS)}
  lookup |= {name.lower(): i for i, name in enumerate(TOKEN_LABELS)}
  for path in sorted(root.rglob("*.npz")):
    lab = lookup.get(path.parent.name.lower())
    if lab is not None:
      out.append((path, lab))
  return out


def crop_clip(frames, avail, start: int, n: int):
  return [f[start : start + n] for f in frames], [a[start : start + n] for a in avail]


def join_clips(a: tuple, b: tuple, k_a: int, k_b: int, rng: np.random.Generator):
  """Last k_a frames region of clip a followed by k_b frames of clip b (random offsets)."""
  (fa, aa), (fb, ab) = a, b
  n_s = min(len(fa), len(fb))
  ta, tb = len(fa[0]), len(fb[0])
  k_a, k_b = min(k_a, ta), min(k_b, tb)
  sa = int(rng.integers(0, ta - k_a + 1))
  sb = int(rng.integers(0, tb - k_b + 1))
  frames = [torch.cat([fa[s][sa : sa + k_a], fb[s][sb : sb + k_b]], 0) for s in range(n_s)]
  avail = [np.concatenate([aa[s][sa : sa + k_a], ab[s][sb : sb + k_b]]) for s in range(n_s)]
  return frames, avail


def load_bgt_clip(path: Path) -> tuple[list[torch.Tensor], list[np.ndarray]]:
  """-> per-sensor frames (T,C,H,W) and availability masks (T,)."""
  z = np.load(path)
  r1 = torch.from_numpy(np.asarray(z["radar1"], dtype=np.float32))
  r2 = torch.from_numpy(np.asarray(z["radar2"], dtype=np.float32)) if "radar2" in z.files else None
  if r1.ndim == 3:
    r1 = r1.unsqueeze(0)
  frames = [r1]
  avail = [r1.reshape(len(r1), -1).amax(1).numpy() > 0]
  if r2 is not None:
    if r2.ndim == 3:
      r2 = r2.unsqueeze(0)
    a2 = r2.reshape(len(r2), -1).amax(1).numpy() > 0
    if "radar2_miss" in z.files:
      a2 &= np.asarray(z["radar2_miss"], dtype=bool) == False  # noqa: E712
    frames.append(r2)
    avail.append(a2)
  return frames, avail


# --------------------------------------------------------------------------- sensor effects


def _blur(a: np.ndarray) -> np.ndarray:
  for _ in range(2):
    a = (a + np.roll(a, 1, -1) + np.roll(a, -1, -1)) / 3
    a = (a + np.roll(a, 1, -2) + np.roll(a, -1, -2)) / 3
  return a


def _minmax(x: np.ndarray) -> np.ndarray:
  lo = x.min(axis=(-2, -1), keepdims=True)
  hi = x.max(axis=(-2, -1), keepdims=True)
  return (x - lo) / (hi - lo + 1e-6)


def junk_frames(
  like: torch.Tensor,
  rng: np.random.Generator,
  *,
  rho: float | None = None,
  gamma: float | None = None,
  hand_mix: float | None = None,
) -> torch.Tensor:
  """Noise-like maps shaped like ``like`` (T,C,H,W), per-channel min-max as live frames are.

  Defaults are drawn at random (training). Fixed values give a repeatable stress test.
  """
  rho = float(rng.uniform(0.6, 0.85)) if rho is None else float(rho)
  gamma = float(rng.uniform(2.5, 4.0)) if gamma is None else float(gamma)
  hand_mix = float(rng.uniform(0.0, 0.25)) if hand_mix is None else float(hand_mix)
  shape = tuple(like.shape)
  e = rng.standard_normal(shape).astype(np.float32)
  n = np.empty_like(e)
  n[0] = e[0]
  for t in range(1, shape[0]):
    n[t] = rho * n[t - 1] + np.sqrt(1 - rho * rho) * e[t]
  x = _minmax(_minmax(_blur(n)) ** gamma)
  if hand_mix > 0:
    x = _minmax((1 - hand_mix) * x + hand_mix * like.numpy())
  return torch.from_numpy(x.astype(np.float32))


def apply_sensor_effects(
  frames: list[torch.Tensor],
  avail: list[np.ndarray],
  spec: TimingSpec,
  rng: np.random.Generator,
  *,
  fixed: bool = False,
) -> tuple[list[torch.Tensor], list[np.ndarray]]:
  """Junk then swap, as the spec asks. ``fixed`` uses the stress-test junk settings."""
  frames, avail = list(frames), list(avail)
  n_s = len(frames)
  if spec.junk_p > 0 and rng.random() < spec.junk_p:
    s = int(spec.junk_sensor) if spec.junk_sensor is not None else int(rng.integers(0, n_s))
    if s < n_s:
      kw = {"rho": 0.75, "gamma": 3.2, "hand_mix": 0.0} if fixed else {}
      frames[s] = junk_frames(frames[s], rng, **kw)
      avail[s] = np.ones(len(frames[s]), dtype=bool)
  if n_s > 1 and spec.swap_p > 0 and rng.random() < spec.swap_p:
    frames, avail = frames[::-1], avail[::-1]
  return frames, avail


# --------------------------------------------------------------------------- tokens


def tokens_from_clip(
  frames: list[torch.Tensor],
  avail: list[np.ndarray],
  period_s: float,
  spec: TimingSpec,
  rng: np.random.Generator,
  *,
  use_clock: bool = False,
  track: bool = False,
  effects_rng: np.random.Generator | None = None,
  fixed_effects: bool = False,
  track_params: TrackParams | None = None,
) -> dict[str, torch.Tensor]:
  frames, avail = apply_sensor_effects(frames, avail, spec, effects_rng or rng, fixed=fixed_effects)
  timing = sample_timing([len(f) for f in frames], period_s, spec, rng, available=avail, use_clock=use_clock)
  sens, idx, t = merge_tokens(timing)
  if len(t) == 0:
    # Everything dropped: one blank token keeps shapes valid. Masked as invalid.
    c, h, w = frames[0].shape[1:]
    item = {
      "frames": torch.zeros(1, c, h, w),
      "times": torch.zeros(1),
      "sensor": torch.zeros(1, dtype=torch.long),
      "valid": torch.zeros(1, dtype=torch.bool),
    }
    if track:
      item["track"] = torch.zeros(1, TRACK_DIM)
      item["fused"] = torch.zeros(FUSED_DIM)
    return item
  out = torch.stack([frames[s][i] for s, i in zip(sens.tolist(), idx.tolist())], 0)
  item = {
    "frames": out,
    "times": torch.from_numpy(t),
    "sensor": torch.from_numpy(sens),
    "valid": torch.ones(len(t), dtype=torch.bool),
  }
  if track:
    kw = {"params": track_params} if track_params is not None else {}
    tf, fu = track_features_for_tokens(frames, sens, idx, t, n_sensors=max(2, len(frames)), **kw)
    item["track"] = torch.from_numpy(tf)
    item["fused"] = torch.from_numpy(fu)
  return item


def eval_rngs(seed: int, i: int) -> tuple[np.random.Generator, np.random.Generator]:
  """(timing rng, effects rng) for clip i. The baseline eval uses the same two streams."""
  return np.random.default_rng((seed, i)), np.random.default_rng((seed, i, 7))


class BgtTokenDataset(Dataset):
  def __init__(
    self,
    files: list[tuple[Path, int]],
    *,
    train: bool,
    spec: TimingSpec | None = None,
    seed: int = 0,
    use_clock: bool = False,
    amp_noise: float = 0.02,
    track: bool = False,
    track_params: TrackParams | None = None,
    span_frames: tuple[int, int] | None = None,
    eval_span: int | None = None,
    mix_p: float = 0.0,
    recent_frames: int = 10,
    idle_label: int | None = IDLE,
  ):
    self.files = list(files)
    self.train = bool(train)
    self.spec = spec if spec is not None else (TRAIN_BGT if train else STRESS["clean"])
    self.seed = int(seed)
    self.use_clock = bool(use_clock)
    self.amp_noise = float(amp_noise)
    self.track = bool(track)
    self.track_params = track_params
    self.span_frames = span_frames
    self.eval_span = eval_span
    self.mix_p = float(mix_p)
    self.recent_frames = int(recent_frames)
    self.idle_idx = [k for k, (_, lab) in enumerate(self.files) if idle_label is not None and lab == idle_label]
    self._rng = np.random.default_rng(seed)
    self._cache: dict[int, tuple[list[torch.Tensor], list[np.ndarray]]] = {}

  def __len__(self) -> int:
    return len(self.files)

  def clip(self, i: int):
    if i not in self._cache:
      self._cache[i] = load_bgt_clip(self.files[i][0])
    return self._cache[i]

  def _partner(self, i: int, rng: np.random.Generator) -> int:
    lab = self.files[i][1]
    if self.idle_idx and lab not in {self.files[k][1] for k in self.idle_idx} and rng.random() < 0.7:
      return int(rng.choice(self.idle_idx))
    others = [k for k, (_, l) in enumerate(self.files) if l != lab]
    return int(rng.choice(others)) if others else i

  def _train_view(self, i: int, rng: np.random.Generator):
    """Random-length window; sometimes a joined clip labelled by its last frames."""
    frames, avail = self.clip(i)
    label = int(self.files[i][1])
    k_b = None
    if self.mix_p > 0 and len(self.files) > 1 and rng.random() < self.mix_p:
      j = self._partner(i, rng)
      base, other = (frames, avail), self.clip(j)
      lab_base, lab_other = label, int(self.files[j][1])
      if rng.random() < 0.5:
        a, b, lab_a, lab_b = other, base, lab_other, lab_base
      else:
        a, b, lab_a, lab_b = base, other, lab_base, lab_other
      total = min(len(a[0][0]), len(b[0][0]))
      k_b = int(rng.integers(4, max(5, total - 3)))
      frames, avail = join_clips(a, b, total - k_b, k_b, rng)
    t_len = len(frames[0])
    n = t_len
    if self.span_frames is not None:
      lo, hi = self.span_frames
      n = int(rng.integers(min(lo, t_len), min(hi, t_len) + 1))
    if k_b is not None:
      # Joined clip: keep its end (the label is about the most recent frames).
      frames, avail = crop_clip(frames, avail, t_len - n, n)
      in_b = min(k_b, n)
      label = lab_b if (in_b >= self.recent_frames or in_b >= n) else lab_a
    elif n < t_len:
      frames, avail = crop_clip(frames, avail, int(rng.integers(0, t_len - n + 1)), n)
    return frames, avail, label

  def __getitem__(self, i: int) -> dict:
    if self.train:
      rng, erng = self._rng, self._rng
      frames, avail, label = self._train_view(i, rng)
      if rng.random() < 0.3 and self.amp_noise > 0:
        frames = [(f + self.amp_noise * torch.randn_like(f)).clamp(0, 1) for f in frames]
    else:
      # Eval is repeatable: the draws depend on (seed, clip) only.
      rng, erng = eval_rngs(self.seed, i)
      frames, avail = self.clip(i)
      label = int(self.files[i][1])
      if self.eval_span is not None and self.eval_span < len(frames[0]):
        crng = np.random.default_rng((self.seed, i, 11))
        start = int(crng.integers(0, len(frames[0]) - self.eval_span + 1))
        frames, avail = crop_clip(frames, avail, start, self.eval_span)
    item = tokens_from_clip(
      frames,
      avail,
      BGT_PERIOD_S,
      self.spec,
      rng,
      use_clock=self.use_clock,
      track=self.track,
      effects_rng=erng,
      fixed_effects=not self.train,
      track_params=self.track_params,
    )
    item["label"] = label
    return item


class SoliTokenDataset(Dataset):
  """DeepSoli clips of the four BGT gestures (Push, Pull, Palm Hold, Palm Tilt), plus Background as Idle."""

  def __init__(
    self,
    data_path: Path,
    refs: list,
    *,
    train: bool,
    soli_fps: float = 40.0,
    seed: int = 0,
    spec: TimingSpec | None = None,
    track: bool = False,
    track_params: TrackParams | None = None,
    include_idle: bool = False,
  ):
    from .dataset import SoliGestureDataset

    self.label_map = SOLI_TO_TOKEN if include_idle else SOLI_TO_BGT
    self.refs = [r for r in refs if int(r.gesture) in self.label_map]
    self._reader = SoliGestureDataset(Path(data_path), self.refs, window=1)
    self.train = bool(train)
    self.period = 1.0 / float(soli_fps)
    self.seed = int(seed)
    self.track = bool(track)
    self.track_params = track_params
    self._rng = np.random.default_rng(seed)
    if spec is not None:
      self.spec = spec
    else:
      self.spec = TRAIN_SOLI if train else TimingSpec(strides=(8,), max_span_frames=None)

  def __len__(self) -> int:
    return len(self.refs)

  def __getitem__(self, i: int) -> dict:
    ref = self.refs[i]
    with self._reader._open_h5(ref.key) as h:
      ch = [np.asarray(h[f"ch{c}"], dtype=np.float32) for c in range(3)]
    clip = soli_clip_to_tensor(*ch)
    rng = self._rng if self.train else np.random.default_rng((self.seed, i))
    if self.train and rng.random() < 0.5:
      frames = [clip, (clip + 0.01 * torch.randn_like(clip)).clamp(0, 1)]
    else:
      frames = [clip]
    avail = [np.ones(len(clip), dtype=bool) for _ in frames]
    item = tokens_from_clip(frames, avail, self.period, self.spec, rng, track=self.track, track_params=self.track_params)
    item["label"] = self.label_map[int(ref.gesture)]
    return item


def collate_tokens(batch: list[dict]) -> dict[str, torch.Tensor]:
  n = max(int(b["frames"].shape[0]) for b in batch)
  c, h, w = batch[0]["frames"].shape[1:]
  bsz = len(batch)
  frames = torch.zeros(bsz, n, c, h, w)
  times = torch.zeros(bsz, n)
  sensor = torch.zeros(bsz, n, dtype=torch.long)
  valid = torch.zeros(bsz, n, dtype=torch.bool)
  has_track = all("track" in b for b in batch)
  track = torch.zeros(bsz, n, TRACK_DIM) if has_track else None
  fused = torch.zeros(bsz, FUSED_DIM) if has_track else None
  for j, b in enumerate(batch):
    m = int(b["frames"].shape[0])
    frames[j, :m] = b["frames"]
    times[j, :m] = b["times"]
    sensor[j, :m] = b["sensor"]
    valid[j, :m] = b["valid"]
    if has_track:
      track[j, :m] = b["track"]
      fused[j] = b["fused"]
  out = {
    "frames": frames,
    "times": times,
    "sensor": sensor,
    "valid": valid,
    "label": torch.as_tensor([int(b["label"]) for b in batch], dtype=torch.long),
  }
  if has_track:
    out["track"] = track
    out["fused"] = fused
  return out
