"""Per-channel energy normalization (Wang et al. 2017, arXiv:1607.05666).

  M[t] = (1 - s) M[t-1] + s E[t],  M[0] = E[0]
  PCEN = (E / (eps + M)^alpha + delta)^r - delta^r

audio: channel = mel bin, time = STFT hop.
radar: channel = every (antenna, range, Doppler) bin, time = radar frame.
Persistent energy in a channel is normalized to ~const; onsets stand out.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

PCEN_MODES = ("off", "fixed", "learned")
BIN_PCEN_MODES = ("bin_fixed", "bin_learned")
RADAR_PCEN_MODES = PCEN_MODES + BIN_PCEN_MODES
BIN_PCEN_INITS = ("min", "first", "mean")


def smoothing_from_tau(tau: float, step: float) -> float:
  """IIR coefficient for time constant tau at sampling step (same units)."""
  return 1.0 - math.exp(-float(step) / max(float(tau), 1e-6))


def pcen_np(
  energy: np.ndarray,
  *,
  s: float,
  alpha: float = 0.98,
  delta: float = 2.0,
  r: float = 0.5,
  eps: float = 1e-6,
  axis: int = -1,
) -> np.ndarray:
  """energy >= 0, linear (not log). Smoothed along `axis`."""
  e = np.moveaxis(np.asarray(energy, dtype=np.float64), axis, 0)
  m = np.empty_like(e)
  if e.shape[0]:
    m[0] = e[0]
    for t in range(1, e.shape[0]):
      m[t] = (1.0 - s) * m[t - 1] + s * e[t]
  out = (e / (eps + m) ** alpha + delta) ** r - delta**r
  return np.moveaxis(out, 0, axis).astype(np.float32)


class TemporalPCEN(nn.Module):
  """PCEN over dim 1 (time) of x [B, T, C, ...], one state per bin.

  fixed: plain floats, adds no parameters or state_dict keys.
  learned: log-parameterised s, alpha, delta, r per input channel C.
  """

  def __init__(
    self,
    channels: int,
    *,
    mode: str = "fixed",
    s: float = 0.2,
    alpha: float = 0.98,
    delta: float = 2.0,
    r: float = 0.5,
    eps: float = 1e-6,
  ):
    super().__init__()
    if mode not in ("fixed", "learned"):
      raise ValueError(f"TemporalPCEN mode must be fixed or learned, got {mode!r}")
    self.mode = mode
    self.eps = float(eps)
    if mode == "learned":
      shape = (int(channels),)
      self.log_s = nn.Parameter(torch.full(shape, math.log(s)))
      self.log_alpha = nn.Parameter(torch.full(shape, math.log(alpha)))
      self.log_delta = nn.Parameter(torch.full(shape, math.log(delta)))
      self.log_r = nn.Parameter(torch.full(shape, math.log(r)))
    else:
      self.s, self.alpha, self.delta, self.r = float(s), float(alpha), float(delta), float(r)

  def _params(self, x: torch.Tensor):
    if self.mode == "fixed":
      return self.s, self.alpha, self.delta, self.r
    view = (1, -1) + (1,) * (x.dim() - 3)
    s = self.log_s.exp().clamp(1e-4, 1.0).view(view)
    alpha = self.log_alpha.exp().clamp(max=1.0).view(view)
    delta = self.log_delta.exp().view(view)
    r = self.log_r.exp().clamp(max=1.0).view(view)
    return s, alpha, delta, r

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    e = x.clamp_min(0.0)
    s, alpha, delta, r = self._params(e)
    m_t = e[:, 0]
    states = [m_t]
    for t in range(1, e.shape[1]):
      m_t = (1.0 - s) * m_t + s * e[:, t]
      states.append(m_t)
    m = torch.stack(states, dim=1)
    if self.mode == "learned":
      alpha, delta, r = alpha.unsqueeze(1), delta.unsqueeze(1), r.unsqueeze(1)
    return (e / (self.eps + m).pow(alpha) + delta).pow(r) - delta**r

  def extra_repr(self) -> str:
    if self.mode == "fixed":
      return f"mode=fixed, s={self.s:.4f}, alpha={self.alpha}, delta={self.delta}, r={self.r}"
    return "mode=learned"


class BinPCEN(nn.Module):
  """Per-bin PCEN over dim 1 (time) of x [B, T, C, H, W], H = range bins.

  vs TemporalPCEN:
    M starts from a per-bin floor of the window (init="min"), or from m0 when given,
    so a target present at frame 0 does not become the background.
    The normaliser is M[t-1]: the current frame is not part of its own reference.
    alpha=1 cancels any gain that is constant over the window (per-frame min-max clips
    dominated by one strong reflector sit near 0.01), so eps must stay below that floor.
    learned: s, alpha, delta, r, eps per range bin.
    The recursion is one einsum over a [T, T, H] decay matrix (no Python loop, ONNX friendly).
  """

  def __init__(
    self,
    range_bins: int = 32,
    *,
    mode: str = "fixed",
    tau_frames: float = 15.0,
    alpha: float = 1.0,
    delta: float = 1.0,
    r: float = 0.25,
    eps: float = 1e-4,
    init: str = "min",
    lag: bool = True,
  ):
    super().__init__()
    if mode not in ("fixed", "learned"):
      raise ValueError(f"BinPCEN mode must be fixed or learned, got {mode!r}")
    if init not in BIN_PCEN_INITS:
      raise ValueError(f"BinPCEN init must be one of {BIN_PCEN_INITS}, got {init!r}")
    self.mode = mode
    self.range_bins = int(range_bins)
    self.init = init
    self.lag = bool(lag)
    s = smoothing_from_tau(tau_frames, 1.0)
    values = {"s": s, "alpha": alpha, "delta": delta, "r": r, "eps": eps}
    if mode == "learned":
      for name, value in values.items():
        setattr(self, f"log_{name}", nn.Parameter(torch.full((self.range_bins,), math.log(value))))
    else:
      self._fixed = {k: float(v) for k, v in values.items()}

  def _params(self, h: int, ref: torch.Tensor) -> tuple[torch.Tensor, ...]:
    if self.mode == "fixed":
      return tuple(torch.full((h,), self._fixed[k], device=ref.device, dtype=ref.dtype) for k in ("s", "alpha", "delta", "r", "eps"))
    if h != self.range_bins:
      raise ValueError(f"BinPCEN learned for {self.range_bins} range bins, got {h}")
    return (
      self.log_s.exp().clamp(1e-3, 0.5),
      self.log_alpha.exp().clamp(max=1.0),
      self.log_delta.exp(),
      self.log_r.exp().clamp(max=1.0),
      self.log_eps.exp().clamp_min(1e-4),
    )

  def initial_state(self, e: torch.Tensor) -> torch.Tensor:
    if self.init == "first":
      return e[:, 0]
    if self.init == "mean":
      return e.mean(dim=1)
    return e.amin(dim=1)

  def background(self, x: torch.Tensor, m0: torch.Tensor | None = None) -> torch.Tensor:
    """Background M used as the normaliser for every frame, [B, T, C, H, W]."""
    e = x.clamp_min(0.0)
    t_len, h = e.shape[1], e.shape[-2]
    s = self._params(h, e)[0]
    if m0 is None:
      m0 = self.initial_state(e)
    t = torch.arange(t_len, device=e.device, dtype=e.dtype)
    lag = t[:, None] - t[None, :]
    causal = (lag >= 0).to(e.dtype)[..., None]
    w = s * (1.0 - s) ** lag.clamp_min(0.0)[..., None] * causal
    carry = (1.0 - s) ** (t[:, None] + 1.0)
    m = torch.einsum("tkh,bkchw->btchw", w, e) + torch.einsum("th,bchw->btchw", carry, m0)
    if self.lag:
      m = torch.cat([m0.unsqueeze(1), m[:, :-1]], dim=1)
    return m

  def forward(self, x: torch.Tensor, m0: torch.Tensor | None = None) -> torch.Tensor:
    e = x.clamp_min(0.0)
    h = e.shape[-2]
    _s, alpha, delta, r, eps = (p.view(1, 1, 1, h, 1) for p in self._params(h, e))
    m = self.background(e, m0)
    return (e / (eps + m).pow(alpha) + delta).pow(r) - delta.pow(r)

  def extra_repr(self) -> str:
    base = f"mode={self.mode}, range_bins={self.range_bins}, init={self.init}, lag={self.lag}"
    if self.mode == "fixed":
      f = self._fixed
      return f"{base}, s={f['s']:.4f}, alpha={f['alpha']}, delta={f['delta']}, r={f['r']}, eps={f['eps']}"
    return base


class StreamingBinPCEN:
  """Causal per-bin PCEN for live frames [C, H, W]; the background persists across windows.

  freeze_above: bins whose output exceeds it keep their background (no target absorption).
  """

  def __init__(
    self,
    *,
    tau_frames: float = 150.0,
    alpha: float = 1.0,
    delta: float = 1.0,
    r: float = 0.25,
    eps: float = 1e-4,
    freeze_above: float | None = None,
  ):
    self.s = smoothing_from_tau(tau_frames, 1.0)
    self.alpha, self.delta, self.r, self.eps = float(alpha), float(delta), float(r), float(eps)
    self.freeze_above = freeze_above
    self.m: np.ndarray | None = None

  def reset(self, m0: np.ndarray | None = None) -> None:
    self.m = None if m0 is None else np.asarray(m0, dtype=np.float64).copy()

  def __call__(self, frame: np.ndarray) -> np.ndarray:
    e = np.maximum(np.asarray(frame, dtype=np.float64), 0.0)
    if self.m is None:
      self.m = e.copy()
    out = (e / (self.eps + self.m) ** self.alpha + self.delta) ** self.r - self.delta**self.r
    s = self.s if self.freeze_above is None else np.where(out > self.freeze_above, 0.0, self.s)
    self.m = (1.0 - s) * self.m + s * e
    return out.astype(np.float32)
