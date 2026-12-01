"""CNN + LSTM (+ simple dual-radar cross-attn), styled after 4uf04eG/FMCW-gesture-recognition."""

from __future__ import annotations

import torch
import torch.nn as nn


def _presence_weight(present: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
  """(B,) or (B, T) → (B, 1, 1) or (B, T, 1) float, broadcast over feat (B, T, F)."""
  w = present.to(dtype=feat.dtype)
  if w.ndim == 1:
    return w[:, None, None]
  if w.ndim == 2:
    if int(w.shape[1]) != int(feat.shape[1]):
      raise ValueError(f"presence T={w.shape[1]} != frames T={feat.shape[1]}")
    return w[:, :, None]
  raise ValueError(f"presence must be (B,) or (B, T), got {tuple(w.shape)}")


class FrameCNN(nn.Module):
  """Spatial CNN on one RD frame (C,H,W) → feature vector."""

  def __init__(self, in_channels: int = 3, out_features: int = 256):
    super().__init__()
    self.net = nn.Sequential(
      nn.Conv2d(in_channels, 32, 3, padding=1),
      nn.BatchNorm2d(32),
      nn.ReLU(inplace=True),
      nn.MaxPool2d(2),
      nn.Conv2d(32, 64, 3, padding=1),
      nn.BatchNorm2d(64),
      nn.ReLU(inplace=True),
      nn.MaxPool2d(2),
      nn.Conv2d(64, 128, 3, padding=1),
      nn.BatchNorm2d(128),
      nn.ReLU(inplace=True),
      nn.MaxPool2d(2),
      nn.AdaptiveAvgPool2d(1),
    )
    self.fc = nn.Sequential(
      nn.Flatten(),
      nn.Linear(128, out_features),
      nn.ReLU(inplace=True),
      nn.Dropout(0.5),
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.fc(self.net(x))


class GestureEdgeNet(nn.Module):
  """
  Shared CNN → optional simple cross-attn between radar1/radar2 frame feats
  → LSTM over time → FC classes.

  Inputs: radar1/radar2 (B, T, C, H, W), present masks (B,) or per-step weights (B, T).
  """

  def __init__(
    self,
    num_classes: int = 11,
    *,
    in_channels: int = 3,
    cnn_features: int = 256,
    lstm_hidden: int = 256,
    modality_dropout: float = 0.0,
    bin_pcen: str = "off",
    bin_pcen_tau_frames: float = 20.0,
    bin_pcen_alpha: float = 1.0,
    bin_pcen_eps: float = 1e-4,
    bin_pcen_init: str = "min",
  ):
    super().__init__()
    self.num_classes = int(num_classes)
    self.cnn_features = int(cnn_features)
    self.lstm_hidden = int(lstm_hidden)
    self.modality_dropout = float(modality_dropout)

    self.cnn = FrameCNN(in_channels, cnn_features)
    self.cross = nn.MultiheadAttention(cnn_features, num_heads=4, batch_first=True)
    self.cross_norm = nn.LayerNorm(cnn_features)
    self.lstm = nn.LSTM(input_size=cnn_features, hidden_size=lstm_hidden, batch_first=True)
    self.head = nn.Sequential(
      nn.Linear(lstm_hidden, lstm_hidden // 2),
      nn.ReLU(inplace=True),
      nn.Dropout(0.3),
      nn.Linear(lstm_hidden // 2, self.num_classes),
    )
    # Built last so the default (off) model draws the same init RNG as before.
    self.bin_pcen = None
    if bin_pcen not in ("off", "fixed", "learned"):
      raise ValueError(f"bin_pcen must be off, fixed or learned, got {bin_pcen!r}")
    if bin_pcen != "off":
      from pcen import BinPCEN

      self.bin_pcen = BinPCEN(
        32,
        mode=bin_pcen,
        tau_frames=bin_pcen_tau_frames,
        alpha=bin_pcen_alpha,
        eps=bin_pcen_eps,
        init=bin_pcen_init,
      )

  def _drop(self, p1: torch.Tensor, p2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if (not self.training) or self.modality_dropout <= 0:
      return p1, p2
    # Per-step weights (B, T) are an inference-time irregular clock. Dropout stays clip-level.
    if p1.ndim != 1 or p1.dtype != torch.bool:
      return p1, p2
    b = p1.shape[0]
    device = p1.device
    drop = torch.rand(b, device=device) < self.modality_dropout
    drop1 = drop & (torch.rand(b, device=device) < 0.5)
    drop2 = drop & ~drop1
    k1, k2 = p1 & ~drop1, p2 & ~drop2
    none = ~(k1 | k2)
    k1 = torch.where(none, p1, k1)
    k2 = torch.where(none & ~k1, p2, k2)
    return k1, k2

  def encode_frames(self, radar: torch.Tensor) -> torch.Tensor:
    """(B,T,C,H,W) → (B,T,F)."""
    b, t, c, h, w = radar.shape
    flat = radar.reshape(b * t, c, h, w)
    feat = self.cnn(flat).reshape(b, t, -1)
    return feat

  def forward(
    self,
    radar1: torch.Tensor,
    radar2: torch.Tensor | None = None,
    *,
    radar1_present: torch.Tensor | None = None,
    radar2_present: torch.Tensor | None = None,
  ) -> dict[str, torch.Tensor]:
    if radar2 is None:
      radar2 = radar1
    b, t = radar1.shape[:2]
    device = radar1.device
    if radar1_present is None:
      radar1_present = torch.ones(b, dtype=torch.bool, device=device)
    if radar2_present is None:
      radar2_present = torch.ones(b, dtype=torch.bool, device=device)
    radar1_present, radar2_present = self._drop(radar1_present, radar2_present)

    if self.bin_pcen is not None:
      radar1 = self.bin_pcen(radar1)
      radar2 = self.bin_pcen(radar2)
    f1 = self.encode_frames(radar1)
    f2 = self.encode_frames(radar2)

    # Simple dual fuse per timestep: cross-attn then presence-weighted blend.
    # Treat each batch item's time axis as sequence length for MHA over the *two* streams:
    # stack as (B*T, 2, F)
    stacked = torch.stack([f1, f2], dim=2).reshape(b * t, 2, self.cnn_features)
    key_pad = None
    if radar1_present.ndim == 2 and radar2_present.ndim == 2:
      # Hole on this step: that token is not a key and is dropped again by the weight.
      m1 = (radar1_present.to(dtype=torch.float32) <= 0).reshape(b * t)
      m2 = (radar2_present.to(dtype=torch.float32) <= 0).reshape(b * t)
      key_pad = torch.stack([m1, m2], dim=1)
      both = key_pad.all(dim=1)
      key_pad = key_pad.clone()
      key_pad[both, 0] = False
    attn_out, _ = self.cross(stacked, stacked, stacked, need_weights=False, key_padding_mask=key_pad)
    attn_out = self.cross_norm(stacked + attn_out)
    e1 = attn_out[:, 0].reshape(b, t, -1)
    e2 = attn_out[:, 1].reshape(b, t, -1)
    w1 = _presence_weight(radar1_present, e1)
    w2 = _presence_weight(radar2_present, e2)
    fused = (e1 * w1 + e2 * w2) / (w1 + w2).clamp_min(1e-6)

    lstm_out, _ = self.lstm(fused)
    logits = self.head(lstm_out[:, -1])
    a = w1.reshape(w1.shape[0], -1).mean(dim=-1)
    b = w2.reshape(w2.shape[0], -1).mean(dim=-1)
    share = (a + b).clamp_min(1e-6)
    reliance = torch.stack([a / share, b / share], dim=-1)
    return {
      "logits": logits,
      "reliance": reliance,
      "radar1_present": radar1_present,
      "radar2_present": radar2_present,
    }
