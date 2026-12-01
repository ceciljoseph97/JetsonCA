"""Software clock and timestamped tokens for gestureEdge. numpy only, no radar SDK.

The only thing assumed about the hardware is that frames arrive with a host
timestamp. Arrival time = capture time + latency, and latency is never negative.
So the earliest arrivals trace the true frame clock. ``SensorClock`` fits that
lower edge per sensor:

    t_arrival(k) = a + b * k + latency(k),   latency(k) >= 0

``b`` is the real frame period (drift and wrong fps settings show up here), ``k``
is the frame index (a dropped frame advances k by 2), and ``a + b*k`` is a
jitter-free timestamp. Nothing is put on a shared grid. Every frame becomes one
token (sensor, time, frame) and is used once. A dropped frame is a missing token.

``sample_timing`` draws the same kinds of irregularity for training: sub-sampled
frame rates, phase offsets between sensors that come from real frames (stride +
offset, not shifted timestamps), random drops, a whole sensor missing, small rate
scaling and residual jitter.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np


# --------------------------------------------------------------------------- clock


class SensorClock:
  """Lower-envelope fit of arrival time against frame index, for one sensor."""

  def __init__(
    self,
    nominal_period_s: float,
    *,
    history: int = 64,
    min_fit: int = 6,
    rate_tol: float = 0.1,
    envelope_q: float = 0.3,
  ):
    self.nominal = float(nominal_period_s)
    self.history = int(history)
    self.min_fit = int(min_fit)
    self.rate_tol = float(rate_tol)
    self.envelope_q = float(envelope_q)
    self.reset()

  def reset(self) -> None:
    self._k: deque[int] = deque(maxlen=self.history)
    self._t: deque[float] = deque(maxlen=self.history)
    self.a: float | None = None
    self.b: float = self.nominal
    self.k_last: int | None = None
    self.dropped = 0
    self.latency = 0.0  # median arrival lag over the clean line
    self.last_fix: tuple[int, int, float] | None = None

  @property
  def fitted(self) -> bool:
    return len(self._k) >= self.min_fit

  def predict(self, k: int) -> float:
    if self.a is None:
      raise RuntimeError("clock has no frames yet")
    return float(self.a + self.b * k)

  # Arrivals may be this much (in periods) earlier than the fitted lower edge.
  EARLY_MARGIN = 0.15

  def update(self, t_arrival: float) -> tuple[float, int, int]:
    """Add one arrival. Returns (clean time, frame index, frames skipped before it).

    The index is the floor against the fitted line, so any lag shorter than one
    period maps to the right frame. If a later frame lands on the same index, the
    earlier one was late, not the next frame: it is moved back by one and
    ``last_fix`` = (old index, new index, new clean time) reports that.
    """
    t = float(t_arrival)
    self.last_fix = None
    if self.k_last is None:
      self.a = t
      k, gap = 0, 0
    else:
      k_raw = int(np.floor((t - self.a) / self.b + self.EARLY_MARGIN))
      # Gap far beyond the history, or a clock that ran backwards: start over.
      if k_raw - self.k_last > self.history or k_raw < self.k_last - 2:
        self.reset()
        return self.update(t)
      if k_raw > self.k_last:
        k = k_raw
      else:
        k = self.k_last + 1
        k_prev = self._k[-2] if len(self._k) >= 2 else None
        # Two frames on one index: the earlier one was late. Move it back if that slot is free.
        movable = k_prev is None or self.k_last - 1 > k_prev
        if movable:
          old = self.k_last
          self._k[-1] = old - 1
          self.k_last = old - 1
          self.dropped = max(0, self.dropped - 1)
          k = old
          self.last_fix = (old, old - 1, self.predict(old - 1))
      gap = k - self.k_last - 1
    self.dropped += gap
    self.k_last = k
    self._k.append(k)
    self._t.append(t)
    self._fit()
    return self.predict(k), k, gap

  def _fit(self) -> None:
    k = np.asarray(self._k, dtype=np.float64)
    t = np.asarray(self._t, dtype=np.float64)
    if len(k) < self.min_fit or np.ptp(k) == 0:
      # Not enough frames for a slope: nominal period, lowest intercept seen.
      self.a = float(np.min(t - self.nominal * k))
      self.b = self.nominal
      return
    lo, hi = self.nominal * (1 - self.rate_tol), self.nominal * (1 + self.rate_tol)
    sel = np.ones(len(k), dtype=bool)
    b = self.nominal
    for _ in range(3):
      b, a0 = np.polyfit(k[sel], t[sel], 1)
      b = float(np.clip(b, lo, hi))
      r = t - b * k
      # Keep the low-latency points: they sit on the true clock.
      sel = r <= np.quantile(r, self.envelope_q)
      if sel.sum() < 3:
        break
    self.b = b
    # Intercept from the earliest arrivals, robust to one early outlier.
    self.a = float(np.quantile(t - b * k, 0.05))
    self.latency = float(np.median(t - (self.a + b * k)))


def clean_times(arrivals: np.ndarray, nominal_period_s: float) -> tuple[np.ndarray, np.ndarray]:
  """Run one SensorClock over a whole arrival sequence. Returns (clean times, frame indices)."""
  clock = SensorClock(nominal_period_s)
  out_t: list[float] = []
  out_k: list[int] = []
  for x in np.asarray(arrivals, dtype=np.float64):
    t, k, _ = clock.update(float(x))
    if clock.last_fix is not None and out_t:
      _old, new_k, new_t = clock.last_fix
      out_k[-1], out_t[-1] = new_k, new_t
    out_t.append(t)
    out_k.append(k)
  return np.asarray(out_t, dtype=np.float64), np.asarray(out_k, dtype=np.int64)


# --------------------------------------------------------------------------- tokens


@dataclass
class Token:
  sensor: int
  t: float  # clean time from SensorClock (seconds)
  t_arrival: float
  k: int
  payload: object  # frame or cached feature


@dataclass
class TokenWindow:
  """Last ``span_s`` seconds of tokens from all sensors. Each frame appears once."""

  span_s: float
  max_tokens: int = 128
  tokens: deque = field(default_factory=deque)

  def push(self, tok: Token) -> None:
    self.tokens.append(tok)
    newest = max(x.t for x in self.tokens)
    while self.tokens and (newest - self.tokens[0].t > self.span_s or len(self.tokens) > self.max_tokens):
      self.tokens.popleft()

  def snapshot(self) -> tuple[list[object], np.ndarray, np.ndarray]:
    """(payloads, times relative to newest token (<= 0), sensor ids), sorted by time."""
    toks = sorted(self.tokens, key=lambda x: x.t)
    if not toks:
      return [], np.zeros(0, np.float32), np.zeros(0, np.int64)
    t_ref = toks[-1].t
    times = np.asarray([x.t - t_ref for x in toks], dtype=np.float32)
    sens = np.asarray([x.sensor for x in toks], dtype=np.int64)
    return [x.payload for x in toks], times, sens

  def clear(self) -> None:
    self.tokens.clear()


class MultiSensorClock:
  """One SensorClock per sensor feeding one TokenWindow."""

  def __init__(self, nominal_period_s: float, n_sensors: int = 2, *, span_s: float = 8.0, max_tokens: int = 128):
    self.clocks = [SensorClock(nominal_period_s) for _ in range(n_sensors)]
    self.window = TokenWindow(span_s=span_s, max_tokens=max_tokens)
    # Clocks start at different moments. Offsets between sensors are kept by using
    # one host time base: clean times stay in host seconds, so they are comparable.

    self._last: list[Token | None] = [None] * n_sensors

  def push(self, sensor: int, t_arrival: float, payload: object) -> Token:
    clock = self.clocks[sensor]
    t_clean, k, _gap = clock.update(t_arrival)
    prev = self._last[sensor]
    if clock.last_fix is not None and prev is not None:
      # The previous frame was late, not one frame further: correct its token.
      _old, new_k, new_t = clock.last_fix
      prev.k, prev.t = new_k, new_t
    tok = Token(sensor=int(sensor), t=t_clean, t_arrival=float(t_arrival), k=k, payload=payload)
    self._last[sensor] = tok
    self.window.push(tok)
    return tok

  def status(self) -> str:
    parts = []
    for i, c in enumerate(self.clocks):
      if c.k_last is None:
        parts.append(f"r{i + 1}=-")
      else:
        parts.append(f"r{i + 1}={1.0 / c.b:.2f}fps drop={c.dropped}")
    return " ".join(parts) + f" tokens={len(self.window.tokens)}"


# --------------------------------------------------------------------------- training-time timing


@dataclass(frozen=True)
class TimingSpec:
  """How one clip is sampled into tokens. Fixed values make a named stress test."""

  strides: tuple[int, ...] = (1,)  # candidate per-sensor sub-sampling of the clip frames
  interleave_p: float = 0.0  # chance the sensors get different offsets within the stride
  drop_p: tuple[float, float] = (0.0, 0.0)  # per-frame drop prob drawn uniformly in this range
  sensor_drop_p: float = 0.0  # chance one whole sensor is missing
  drop_sensor: int | None = None  # which one (None = random)
  rate_scale: float = 0.0  # time axis scaled by 1+U(-x, x), per clip
  jitter_s: float = 0.0  # residual timestamp noise (std, seconds) after the clock fit
  arrival_jitter_s: float = 0.0  # raw latency added before a SensorClock fit (stress tests)
  max_span_frames: int | None = None  # random crop length in clip frames
  # Sensor effects, applied to the frames before sampling (token_dataset.apply_sensor_effects).
  swap_p: float = 0.0  # chance the sensor order is reversed (no radar is special)
  junk_p: float = 0.0  # chance one sensor's frames are replaced by noise-like maps
  junk_sensor: int | None = None  # which one (None = random)


TRAIN_BGT = TimingSpec(
  strides=(1, 1, 2),
  interleave_p=0.5,
  drop_p=(0.0, 0.15),
  sensor_drop_p=0.2,
  rate_scale=0.03,
  jitter_s=0.01,
)
# Soli frames are much faster than BGT frames. Wide strides teach rate independence.
TRAIN_SOLI = TimingSpec(
  strides=(1, 2, 4, 8),
  interleave_p=0.5,
  drop_p=(0.0, 0.15),
  sensor_drop_p=0.3,
  rate_scale=0.05,
  jitter_s=0.003,
  max_span_frames=80,
)

# Same timing as TRAIN_BGT / TRAIN_SOLI, plus: either radar can be first, either can be junk.
TRAIN_BGT_SYM = replace(TRAIN_BGT, swap_p=0.5, junk_p=0.15)
TRAIN_SOLI_SYM = replace(TRAIN_SOLI, swap_p=0.5, junk_p=0.15)

STRESS: dict[str, TimingSpec] = {
  "clean": TimingSpec(),
  "arrival_jitter_40ms": TimingSpec(arrival_jitter_s=0.04),
  "drop_10pct": TimingSpec(drop_p=(0.1, 0.1)),
  "interleaved_half_rate": TimingSpec(strides=(2,), interleave_p=1.0),
  "interleaved_plus_jitter_20ms": TimingSpec(strides=(2,), interleave_p=1.0, arrival_jitter_s=0.02),
  "radar2_missing": TimingSpec(sensor_drop_p=1.0, drop_sensor=1),
  # Sensor dependence: accuracy should not move when the radars trade places.
  "swapped": TimingSpec(swap_p=1.0),
  "radar1_junk": TimingSpec(junk_p=1.0, junk_sensor=0),
  "radar2_junk": TimingSpec(junk_p=1.0, junk_sensor=1),
}


@dataclass
class SampledTiming:
  """Which clip frames become tokens, and when. Index lists refer to each sensor's clip."""

  index: list[np.ndarray]  # per sensor, kept clip-frame indices
  times: list[np.ndarray]  # per sensor, token time in seconds (same length as index)
  arrivals: list[np.ndarray]  # per sensor, simulated host arrival times (for clock-based pipelines)


def sample_timing(
  n_frames: list[int],
  period_s: float,
  spec: TimingSpec,
  rng: np.random.Generator,
  *,
  available: list[np.ndarray] | None = None,
  drop_sensor: int | None = None,
  use_clock: bool = False,
) -> SampledTiming:
  """Draw token indices and times for one clip.

  ``available[s]`` marks clip frames that really exist (a recorded miss is False).
  A missing sensor is chosen at random unless ``drop_sensor`` fixes it. With
  ``use_clock`` the token times come from a SensorClock fit of simulated arrivals,
  exactly as live; otherwise they are the nominal times plus residual jitter.
  """
  n_s = len(n_frames)
  n_min = min(n_frames)
  start, stop = 0, n_min
  if spec.max_span_frames and n_min > spec.max_span_frames:
    start = int(rng.integers(0, n_min - spec.max_span_frames + 1))
    stop = start + spec.max_span_frames
  stride = int(rng.choice(spec.strides))
  inter = n_s > 1 and stride > 1 and rng.random() < spec.interleave_p
  base_off = int(rng.integers(0, stride))
  scale = 1.0 + (rng.uniform(-spec.rate_scale, spec.rate_scale) if spec.rate_scale > 0 else 0.0)
  p_drop = float(rng.uniform(*spec.drop_p)) if spec.drop_p[1] > 0 else 0.0
  missing = None
  if n_s > 1 and spec.sensor_drop_p > 0 and rng.random() < spec.sensor_drop_p:
    fixed = drop_sensor if drop_sensor is not None else spec.drop_sensor
    missing = int(fixed) if fixed is not None else int(rng.integers(0, n_s))

  index, times, arrivals = [], [], []
  for s in range(n_s):
    if missing == s:
      index.append(np.zeros(0, np.int64))
      times.append(np.zeros(0, np.float32))
      arrivals.append(np.zeros(0, np.float64))
      continue
    off = (base_off + s) % stride if inter else base_off
    idx = np.arange(start + off, stop, stride, dtype=np.int64)
    keep = np.ones(len(idx), dtype=bool)
    if available is not None:
      keep &= np.asarray(available[s], dtype=bool)[idx]
    if p_drop > 0:
      keep &= rng.random(len(idx)) >= p_drop
    idx = idx[keep]
    t_true = (idx - start).astype(np.float64) * period_s * scale
    arr = t_true + (np.abs(rng.normal(0.0, spec.arrival_jitter_s, len(idx))) if spec.arrival_jitter_s > 0 else 0.0)
    if use_clock and len(idx):
      # Same latency law on every sensor, so the lower-envelope times stay comparable.
      t_tok, _k = clean_times(arr, period_s * stride)
    else:
      t_tok = arr.copy()
    if spec.jitter_s > 0 and len(idx):
      t_tok = t_tok + rng.normal(0.0, spec.jitter_s, len(idx))
    index.append(idx)
    times.append(t_tok.astype(np.float32))
    arrivals.append(arr.astype(np.float64))
  return SampledTiming(index=index, times=times, arrivals=arrivals)


def merge_tokens(timing: SampledTiming) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """(sensor ids, clip-frame index, time relative to newest) sorted by time."""
  sens = np.concatenate([np.full(len(i), s, np.int64) for s, i in enumerate(timing.index)]) if timing.index else np.zeros(0, np.int64)
  idx = np.concatenate(timing.index) if timing.index else np.zeros(0, np.int64)
  t = np.concatenate(timing.times).astype(np.float32) if timing.times else np.zeros(0, np.float32)
  if len(t) == 0:
    return sens, idx, t
  order = np.argsort(t, kind="stable")
  sens, idx, t = sens[order], idx[order], t[order]
  return sens, idx, (t - t[-1]).astype(np.float32)
