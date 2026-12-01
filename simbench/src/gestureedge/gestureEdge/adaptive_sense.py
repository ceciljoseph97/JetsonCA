"""Irregular dual-radar clock for gestureEdge.

Both devices keep framing on their own clocks. Frames are not paired by index,
and a hole on one radar is not filled with the other radar's map.

Doppler is already formed inside each BGT frame. The irregular axis is the
frame time. Each sensor is projected onto one uniform processing grid by its
nearest own frame. If that frame is farther than ``max_gap``, the sensor is
absent on that step (weight 0). A missing step stays a hole. It is not a
copied frame and it is not a zero-order hold of the other sensor.

Modes
  async     both sensors, weight falls with |t_frame - t_grid|
  cycle     step k admits sensor k % 2 (frame-level time division)
  adaptive  contextual bandit on CFAR detection counts. Sparse (one radar has
            the hits) learns to admit that radar. Both radars detecting learns
            to keep both. A radar dropped for DWELL steps is put back in the
            legal set so the policy cannot lock.

Chirp-level fixes for the same irregularity (non-uniform PRI, difference
co-chirps, NUFFT / non-uniform Keystone) apply on slow-time before this RD
map exists. Here the hole is only at frame rate, so the projection is a
nearest own-frame with a hard gap.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np
import torch

from detector_pipeline import rd_power_map
from gestureEdge.preprocess import FRAME_HW

MAX_GAP_FRAMES = 0.75
# Steps a radar may lose before it is forced back into the legal actions.
DWELL = 3
# Context bins are 0, 1, 2+. Counts above this share one Q cell.
COUNT_CAP = 2
_ACTIONS = ("r1", "r2", "both")


@dataclass(frozen=True)
class GridStep:
  t: float
  frame1: torch.Tensor
  frame2: torch.Tensor
  w1: float
  w2: float


def raw_energy(frame: torch.Tensor) -> float:
  """Energy on the un-normalised RD map. Per-frame min-max makes image energy useless."""
  x = frame.detach().float()
  return float(x.pow(2).mean())


def detection_count(frame: torch.Tensor) -> int:
  """Separated peaks on one RD frame. Context and reward for the bandit.

  Cell-averaging CFAR on these maps misses a hand-sized blob: after per-frame
  min-max the target is only a few times the local mean, and it is wider than
  the guard cells, so it contaminates the training ring. Count local peaks
  above half the frame peak instead, and collapse each blob with a small NMS.
  """
  power = rd_power_map(frame.detach().float().cpu().numpy())
  if power.size < 16:
    return 0
  if power.shape[0] >= 2:
    power = power.copy()
    power[:2, :] = 0.0
  peak = float(power.max())
  if peak < 1e-6:
    return 0
  mask = power >= 0.5 * peak
  seen = np.zeros(power.shape, dtype=bool)
  h, w = power.shape
  n = 0
  ys, xs = np.where(mask)
  for y0, x0 in zip(ys.tolist(), xs.tolist()):
    if seen[y0, x0]:
      continue
    stack = [(y0, x0)]
    seen[y0, x0] = True
    while stack:
      y, x = stack.pop()
      for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
          ny, nx = y + dy, x + dx
          if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
            seen[ny, nx] = True
            stack.append((ny, nx))
    n += 1
    if n >= 8:
      break
  return n


def detection_reward(n1: int, n2: int, action: str) -> float:
  """Immediate reward. Sparse scenes pay for one radar. Hits on both pay for fusion.

  Dropping a radar that has peaks is the large negative. Admitting a radar
  with zero peaks is a smaller negative: that frame is an empty token.
  """
  admit1 = action in ("r1", "both")
  admit2 = action in ("r2", "both")
  reward = 0.0
  if n1 > 0 and not admit1:
    reward -= 1.0
  if n2 > 0 and not admit2:
    reward -= 1.0
  if admit1 and n1 == 0:
    reward -= 0.4
  if admit2 and n2 == 0:
    reward -= 0.4
  if (n1 == 0 or admit1) and (n2 == 0 or admit2):
    reward += 1.0
  # One-sided: every hit sits on a single radar. Paying for the empty one is the mistake.
  if (n1 == 0) ^ (n2 == 0) and action != "both":
    reward += 0.3
  if n1 > 0 and n2 > 0 and action == "both":
    reward += 0.3
  return reward


class DetectionBandit:
  """Tabular UCB. Context is clipped detection counts. Reward is known this step."""

  def __init__(self) -> None:
    # Optimistic start: an untried action is preferred until it has been scored.
    self.q = np.ones((COUNT_CAP + 1, COUNT_CAP + 1, len(_ACTIONS)), dtype=np.float64)
    self.visits = np.zeros_like(self.q)
    self.t = 1
    self.last = "init"

  def choose(self, n1: int, n2: int, legal: set[str]) -> tuple[str, int, int]:
    c1 = min(int(n1), COUNT_CAP)
    c2 = min(int(n2), COUNT_CAP)
    best_name = next(iter(legal))
    best_u = -1e9
    for i, name in enumerate(_ACTIONS):
      if name not in legal:
        continue
      # One try per (context, action). The reward does not change, so further
      # exploration only oscillates tied actions.
      bonus = 1.0 if self.visits[c1, c2, i] < 1.0 else 0.0
      utility = float(self.q[c1, c2, i]) + bonus
      if utility > best_u:
        best_u = utility
        best_name = name
    return best_name, c1, c2

  def update(self, c1: int, c2: int, action: str, reward: float) -> None:
    i = _ACTIONS.index(action)
    self.visits[c1, c2, i] += 1.0
    k = self.visits[c1, c2, i]
    self.q[c1, c2, i] += (reward - self.q[c1, c2, i]) / k
    self.t += 1
    self.last = f"n={c1}/{c2} a={action} r={reward:+.1f} q={self.q[c1, c2, i]:.2f}"


class _Stream:
  def __init__(self) -> None:
    self.t: list[float] = []
    self.frames: list[torch.Tensor] = []
    self.energy: list[float] = []

  def push(self, t: float, frame: torch.Tensor, energy: float, *, keep_s: float) -> None:
    self.t.append(float(t))
    self.frames.append(frame.detach().cpu().contiguous())
    self.energy.append(float(energy))
    cutoff = float(t) - keep_s
    while len(self.t) > 2 and self.t[0] < cutoff:
      self.t.pop(0)
      self.frames.pop(0)
      self.energy.pop(0)

  def nearest(self, t: float, max_gap: float) -> tuple[torch.Tensor | None, float, float]:
    """Own-sensor nearest frame. Weight is 1 at dt=0 and 0 at dt=max_gap."""
    n = len(self.t)
    if n == 0:
      return None, 0.0, 0.0
    # Binary search on the sorted arrival times.
    lo, hi = 0, n
    while lo < hi:
      mid = (lo + hi) // 2
      if self.t[mid] < t:
        lo = mid + 1
      else:
        hi = mid
    cands = []
    if lo < n:
      cands.append(lo)
    if lo > 0:
      cands.append(lo - 1)
    best = min(cands, key=lambda i: abs(self.t[i] - t))
    dt = abs(self.t[best] - t)
    if dt > max_gap:
      return None, 0.0, 0.0
    w = 1.0 - dt / max_gap if max_gap > 0 else 1.0
    return self.frames[best], float(w), float(self.energy[best])


class AdaptiveClock:
  """Uniform processing grid over two free-running frame streams."""

  def __init__(
    self,
    fps: float,
    mode: str = "adaptive",
    *,
    max_gap_frames: float = MAX_GAP_FRAMES,
    keep_s: float = 8.0,
  ):
    if mode not in ("async", "cycle", "adaptive"):
      raise ValueError(f"sense mode must be async, cycle, or adaptive, got {mode!r}")
    self.fps = float(fps)
    self.period = 1.0 / max(self.fps, 1e-6)
    self.mode = mode
    self.max_gap = float(max_gap_frames) * self.period
    self.keep_s = float(keep_s)
    self.streams = [_Stream(), _Stream()]
    self.t0: float | None = None
    self.next_k = 0
    self._age = [0, 0]
    self._bandit = DetectionBandit()
    self._last = "waiting"

  @property
  def started(self) -> bool:
    return self.t0 is not None

  def push(self, sensor: int, t: float, frame: torch.Tensor, energy: float) -> None:
    sensor = int(sensor)
    if self.t0 is None:
      self.t0 = float(t)
    # Adaptive context is the CFAR count. Other modes keep raw power, which they do not gate on.
    stored = float(detection_count(frame)) if self.mode == "adaptive" else float(energy)
    self.streams[sensor].push(float(t), frame, stored, keep_s=self.keep_s)

  def pop_due(self, now: float) -> list[GridStep]:
    """Steps whose lookup time is closed (now >= t_k + max_gap)."""
    if self.t0 is None:
      return []
    steps: list[GridStep] = []
    horizon = float(now) - self.max_gap
    while self.t0 + self.next_k * self.period <= horizon:
      gk = self.t0 + self.next_k * self.period
      f1, w1, e1 = self.streams[0].nearest(gk, self.max_gap)
      f2, w2, e2 = self.streams[1].nearest(gk, self.max_gap)
      w1, w2 = self._gate(self.next_k, w1, w2, e1, e2)
      # Cross-attn runs before the weight. A gated-off sensor has to be an empty
      # frame, otherwise the other radar is mixed in and then only partly removed.
      if w1 <= 0:
        f1 = None
      if w2 <= 0:
        f2 = None
      zshape = (3, FRAME_HW[0], FRAME_HW[1])
      step = GridStep(
        t=gk,
        frame1=f1 if f1 is not None else torch.zeros(zshape),
        frame2=f2 if f2 is not None else torch.zeros(zshape),
        w1=w1,
        w2=w2,
      )
      steps.append(step)
      self.next_k += 1
      admit = "both" if w1 > 0 and w2 > 0 else ("r1" if w1 > 0 else ("r2" if w2 > 0 else "hole"))
      extra = f" {self._bandit.last}" if self.mode == "adaptive" else ""
      self._last = f"{self.mode} k={self.next_k} admit={admit} w={w1:.2f}/{w2:.2f}{extra}"
    return steps

  def _gate(self, k: int, w1: float, w2: float, e1: float, e2: float) -> tuple[float, float]:
    if self.mode == "cycle":
      if k % 2 == 0:
        return w1, 0.0
      return 0.0, w2
    if self.mode == "adaptive":
      return self._gate_adaptive(w1, w2, e1, e2)
    return w1, w2

  def _gate_adaptive(self, w1: float, w2: float, n1: float, n2: float) -> tuple[float, float]:
    """UCB over {r1, r2, both} given this step's detection counts. Updates in place."""
    alive1, alive2 = w1 > 0, w2 > 0
    if not alive1 and not alive2:
      return 0.0, 0.0
    c1 = int(n1) if alive1 else 0
    c2 = int(n2) if alive2 else 0
    legal: set[str] = set()
    if alive1:
      legal.add("r1")
    if alive2:
      legal.add("r2")
    if alive1 and alive2:
      legal.add("both")
    # Dwell is a constraint, not a reward. A starved radar cannot be the one left out.
    if alive1 and self._age[0] >= DWELL:
      legal.discard("r2")
    if alive2 and self._age[1] >= DWELL:
      legal.discard("r1")
    if not legal:
      legal.add("both" if alive1 and alive2 else ("r1" if alive1 else "r2"))
    action, b1, b2 = self._bandit.choose(c1, c2, legal)
    reward = detection_reward(c1, c2, action)
    self._bandit.update(b1, b2, action, reward)
    keep1 = action in ("r1", "both") and alive1
    keep2 = action in ("r2", "both") and alive2
    self._mark(0, keep1)
    self._mark(1, keep2)
    return (w1 if keep1 else 0.0), (w2 if keep2 else 0.0)

  def _mark(self, sensor: int, kept: bool) -> None:
    self._age[sensor] = 0 if kept else self._age[sensor] + 1

  def status(self) -> str:
    return self._last


class AsyncRadarPump:
  """One reader thread per BGT so get_next_frame on radar 1 does not stall radar 2."""

  def __init__(self, session, stop_event: threading.Event):
    self.session = session
    # Not named ``stop``: that would hide the stop() method below.
    self._stop_event = stop_event
    self._lock = threading.Lock()
    self._pending: list[tuple[int, float, torch.Tensor, float]] = []
    self.latest: list[torch.Tensor | None] = [None, None]
    self._threads: list[threading.Thread] = []

  def start(self) -> None:
    for idx, slot in enumerate(self.session.slots):
      if not slot.available:
        continue
      th = threading.Thread(target=self._loop, args=(idx,), name=f"bgt-{idx}", daemon=True)
      th.start()
      self._threads.append(th)

  def _loop(self, idx: int) -> None:
    while not self._stop_event.is_set():
      try:
        tensor, fresh = self.session.read_slot(idx)
      except Exception:
        time.sleep(0.02)
        continue
      if tensor is not None:
        with self._lock:
          self.latest[idx] = tensor
      if fresh and tensor is not None:
        t = time.perf_counter()
        energy = raw_energy(tensor)
        with self._lock:
          self._pending.append((idx, t, tensor, energy))
      else:
        time.sleep(0.005)

  def drain(self) -> tuple[list[tuple[int, float, torch.Tensor, float]], list[torch.Tensor | None]]:
    with self._lock:
      items = self._pending
      self._pending = []
      latest = list(self.latest)
    return items, latest

  def stop(self) -> None:
    self._stop_event.set()
