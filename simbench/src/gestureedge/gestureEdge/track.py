"""Hand track per radar and fused track, from range-Doppler maps. numpy only.

The hybrid half of the token model. It needs nothing sensor-specific: any
range-Doppler map with range on one axis and Doppler (zero in the middle) on the
other gives three numbers per frame, in normalised units:

  r  range position of the energy peak, 0..1 of the map's range axis
  d  Doppler centroid, -1..1 of the map's Doppler axis (sign = towards / away)
  q  quality: log(peak / mean). A clear hand is a sharp peak; a blocked or empty
     radar after per-frame min-max is a flat, noisy map with a low ratio.

Per radar, a constant-velocity Kalman filter runs over the frame's real times.
Process noise grows with the time step (Q(dt)), and the measurement noise grows as
quality falls, so a blocked radar ends up with a large covariance on its own.
To fuse, every radar's latest track is projected to the newest time
(F(dt) P F^T + Q(dt), as in Xue et al., Electronics 2026) and the tracks are
combined by covariance intersection, because two radars watching the same hand
do not have independent errors.

Different sensors or mounting: ``SensorGeometry`` maps each radar's normalised
(r, d) into a shared frame with a scale and offset. Identity (the default) fits
two radars of the same type side by side, facing the same way.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TRACK_DIM = 8  # per-token: r, d, r_dot, d_dot, log sd_r, log sd_d, log1p(nis), quality
FUSED_DIM = 8  # fused:     r, d, r_dot, d_dot, log sd_r, log sd_d, log1p(nis mean), used share


@dataclass(frozen=True)
class RDLayout:
  """Which axis is range and which is Doppler, and rows to blank (DC leakage)."""

  range_axis: int = 0  # axis of the (H, W) map that is range
  skip_range_bins: int = 2


@dataclass(frozen=True)
class SensorGeometry:
  r_scale: float = 1.0
  r_offset: float = 0.0
  d_scale: float = 1.0
  d_offset: float = 0.0

  def apply(self, r: float, d: float) -> tuple[float, float]:
    return r * self.r_scale + self.r_offset, d * self.d_scale + self.d_offset


@dataclass(frozen=True)
class TrackParams:
  # Tuned on the BGT clips: range sd 0.10, Doppler centroid sd 0.026 (normalised units).
  accel_r: float = 1.0  # range accel noise, normalised units / s^2
  accel_d: float = 0.3  # Doppler-centroid change noise, normalised units / s^2
  meas_r: float = 0.03  # range measurement sd at reference quality
  meas_d: float = 0.015  # Doppler measurement sd at reference quality
  q_ref: float = 3.5  # log(peak/mean) of a clear hand (about 33x)
  q_floor: float = 1.0
  max_inflate: float = 30.0  # measurement sd may grow at most this much
  init_vel_sd: float = 1.0
  nis_alpha: float = 0.3


# Settings of the checkpoints trained before the values above were tuned (no
# "track_params" in their config). Live must use the values a model was trained with.
LEGACY_PARAMS = TrackParams(accel_r=1.5, accel_d=6.0, meas_r=0.03, meas_d=0.05)


def params_to_dict(p: TrackParams) -> dict:
  return dict(p.__dict__)


def params_from_config(cfg: dict) -> TrackParams:
  """TrackParams stored in a checkpoint config; legacy values if none were stored."""
  d = cfg.get("track_params")
  if not d:
    return LEGACY_PARAMS
  return TrackParams(**{k: float(v) for k, v in d.items() if k in TrackParams.__dataclass_fields__})


def measure(frame: np.ndarray, layout: RDLayout = RDLayout()) -> tuple[float, float, float]:
  """(C,H,W) or (H,W) map -> (r, d, q)."""
  x = np.asarray(frame, dtype=np.float32)
  hw = x.max(axis=0) if x.ndim == 3 else x
  if layout.range_axis == 1:
    hw = hw.T
  hw = np.maximum(hw, 0.0).copy()
  n_r, n_d = hw.shape
  k = min(layout.skip_range_bins, n_r - 1)
  hw[:k, :] = 0.0
  total = float(hw.sum())
  if total <= 1e-9:
    return 0.0, 0.0, 0.0
  # Range: peak row of the range profile, refined by a local centroid.
  prof = hw.sum(axis=1)
  i = int(np.argmax(prof))
  lo, hi = max(0, i - 2), min(n_r, i + 3)
  rows = np.arange(lo, hi, dtype=np.float32)
  r_bin = float((prof[lo:hi] * rows).sum() / (prof[lo:hi].sum() + 1e-9))
  r = r_bin / max(n_r - 1, 1)
  # Doppler: energy centroid around zero speed (the middle column), in the peak's rows.
  band = hw[lo:hi]
  col = band.sum(axis=0)
  mid = (n_d - 1) / 2.0
  bins = (np.arange(n_d, dtype=np.float32) - mid) / max(mid, 1.0)
  d = float((col * bins).sum() / (col.sum() + 1e-9))
  valid = hw[k:]
  q = float(np.log((valid.max() + 1e-6) / (valid.mean() + 1e-6)))
  return r, d, q


def _F(dt: float) -> np.ndarray:
  f = np.eye(4)
  f[0, 2] = dt
  f[1, 3] = dt
  return f


def _Q(dt: float, p: TrackParams) -> np.ndarray:
  q = np.zeros((4, 4))
  for pos, vel, a in ((0, 2, p.accel_r), (1, 3, p.accel_d)):
    s2 = a * a
    q[pos, pos] = s2 * dt**4 / 4
    q[pos, vel] = q[vel, pos] = s2 * dt**3 / 2
    q[vel, vel] = s2 * dt**2
  return q


_H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])


class RadarTrack:
  """State [r, d, r_dot, d_dot] for one radar, updated at that radar's frame times."""

  def __init__(self, params: TrackParams = TrackParams(), geometry: SensorGeometry = SensorGeometry()):
    self.p = params
    self.geo = geometry
    self.x: np.ndarray | None = None
    self.P: np.ndarray | None = None
    self.t: float | None = None
    self.nis = 0.0
    self.quality = 0.0

  def _R(self, q: float) -> np.ndarray:
    # Lower quality -> larger noise, bounded.
    inflate = np.clip(np.exp(self.p.q_ref - max(q, self.p.q_floor)), 1.0, self.p.max_inflate)
    return np.diag([(self.p.meas_r * inflate) ** 2, (self.p.meas_d * inflate) ** 2])

  def update(self, t: float, frame: np.ndarray, layout: RDLayout = RDLayout()) -> np.ndarray:
    r, d, q = measure(frame, layout)
    r, d = self.geo.apply(r, d)
    z = np.array([r, d])
    R = self._R(q)
    self.quality = q
    if self.x is None:
      self.x = np.array([r, d, 0.0, 0.0])
      self.P = np.diag([R[0, 0], R[1, 1], self.p.init_vel_sd**2, self.p.init_vel_sd**2])
      self.t = float(t)
      self.nis = 0.0
      return self.features()
    dt = max(0.0, float(t) - float(self.t))
    F = _F(dt)
    x = F @ self.x
    P = F @ self.P @ F.T + _Q(dt, self.p)
    y = z - _H @ x
    S = _H @ P @ _H.T + R
    S_inv = np.linalg.inv(S)
    K = P @ _H.T @ S_inv
    self.x = x + K @ y
    # Joseph form keeps P symmetric and positive.
    I_KH = np.eye(4) - K @ _H
    self.P = I_KH @ P @ I_KH.T + K @ R @ K.T
    self.t = float(t)
    nis = float(y @ S_inv @ y)
    self.nis = (1 - self.p.nis_alpha) * self.nis + self.p.nis_alpha * nis
    return self.features()

  def features(self) -> np.ndarray:
    """TRACK_DIM vector for the token of the frame just added."""
    if self.x is None:
      return np.zeros(TRACK_DIM, np.float32)
    sd = np.sqrt(np.maximum(np.diag(self.P)[:2], 1e-12))
    return np.array(
      [self.x[0], self.x[1], self.x[2], self.x[3], np.log(sd[0]), np.log(sd[1]), np.log1p(self.nis), self.quality],
      dtype=np.float32,
    )

  def projected(self, t_ref: float) -> tuple[np.ndarray, np.ndarray] | None:
    """State and covariance moved to t_ref (never backwards)."""
    if self.x is None:
      return None
    dt = max(0.0, float(t_ref) - float(self.t))
    F = _F(dt)
    return F @ self.x, F @ self.P @ F.T + _Q(dt, self.p)


def fuse_ci(tracks: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Covariance intersection. Weights ~ 1/trace(P) of the position block. Returns x, P, weights."""
  if not tracks:
    raise ValueError("no tracks")
  tr = np.array([np.trace(P[:2, :2]) for _, P in tracks])
  w = (1.0 / np.maximum(tr, 1e-12))
  w = w / w.sum()
  info = sum(wi * np.linalg.inv(P) for wi, (_, P) in zip(w, tracks))
  P = np.linalg.inv(info)
  x = P @ sum(wi * np.linalg.inv(Pi) @ xi for wi, (xi, Pi) in zip(w, tracks))
  return x, P, w


class TrackBank:
  """One RadarTrack per sensor plus the fused track at a reference time."""

  def __init__(
    self,
    n_sensors: int = 2,
    *,
    params: TrackParams = TrackParams(),
    geometry: list[SensorGeometry] | None = None,
    layout: RDLayout = RDLayout(),
  ):
    geos = geometry or [SensorGeometry()] * n_sensors
    self.tracks = [RadarTrack(params, geos[i]) for i in range(n_sensors)]
    self.layout = layout

  def update(self, sensor: int, t: float, frame: np.ndarray) -> np.ndarray:
    return self.tracks[sensor].update(t, frame, self.layout)

  def fused(self, t_ref: float) -> np.ndarray:
    """FUSED_DIM vector at t_ref. Zeros if no radar has a track."""
    items = [(i, tr.projected(t_ref)) for i, tr in enumerate(self.tracks)]
    items = [(i, pr) for i, pr in items if pr is not None]
    if not items:
      return np.zeros(FUSED_DIM, np.float32)
    x, P, w = fuse_ci([pr for _, pr in items])
    sd = np.sqrt(np.maximum(np.diag(P)[:2], 1e-12))
    nis = float(np.sum([wi * self.tracks[i].nis for wi, (i, _) in zip(w, items)]))
    used = len(items) / len(self.tracks)
    return np.array([x[0], x[1], x[2], x[3], np.log(sd[0]), np.log(sd[1]), np.log1p(nis), used], dtype=np.float32)

  def weights(self, t_ref: float) -> np.ndarray:
    """CI weight per sensor at t_ref (0 for a sensor without a track). For display."""
    out = np.zeros(len(self.tracks))
    items = [(i, tr.projected(t_ref)) for i, tr in enumerate(self.tracks)]
    items = [(i, pr) for i, pr in items if pr is not None]
    if items:
      _, _, w = fuse_ci([pr for _, pr in items])
      for wi, (i, _) in zip(w, items):
        out[i] = wi
    return out


def track_features_for_tokens(
  frames_by_sensor: list,
  sens: np.ndarray,
  idx: np.ndarray,
  times: np.ndarray,
  n_sensors: int,
  **bank_kw,
) -> tuple[np.ndarray, np.ndarray]:
  """Offline: tokens sorted by time -> (N, TRACK_DIM) per-token features, (FUSED_DIM,) at the newest time."""
  bank = TrackBank(n_sensors, **bank_kw)
  out = np.zeros((len(times), TRACK_DIM), np.float32)
  for j, (s, i, t) in enumerate(zip(sens.tolist(), idx.tolist(), times.tolist())):
    f = frames_by_sensor[s][i]
    f = f.numpy() if hasattr(f, "numpy") else np.asarray(f)
    out[j] = bank.update(s, t, f)
  t_ref = float(times[-1]) if len(times) else 0.0
  return out, bank.fused(t_ref)
