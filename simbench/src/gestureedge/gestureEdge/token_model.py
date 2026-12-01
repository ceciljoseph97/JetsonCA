"""Time-aware token model for gestureEdge (no shared processing grid).

Every radar frame is one token: CNN features of the frame + an encoding of its
real time + a sensor embedding. A small transformer attends over all tokens of
the last few seconds from all sensors, and a learned query pools them. Holes are
missing tokens, different frame rates and drift are just different times, and a
sensor's weight comes from what its frames contain, not from when it started.

Time encoding follows multi-time attention (Shukla & Marlin, mTAN, ICLR 2021):
one linear term plus sinusoids with learnable frequencies, started log-spaced
between 0.05 s and 20 s so both Soli (fast frames) and BGT (5 fps) are covered.

The frame CNN is the same ``FrameCNN`` as ``GestureEdgeNet``, so its weights can
be copied from an existing checkpoint (``load_cnn_from``).

Hybrid option (``track_dim > 0``): each token also carries its radar's hand-track
features (range, Doppler, their rates, uncertainties, consistency, quality), and
one extra token holds the fused track at the newest time (``track.py``). Track
inputs are standardised with statistics fitted on the training data
(``set_track_norm``), stored in the checkpoint. ``use_time=False`` zeroes all
times, for the ablation that checks the time encoding is what helps.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn

from .model import FrameCNN


class TimeEncoding(nn.Module):
  """t (seconds, <= 0 relative to the newest token) -> (..., dim)."""

  def __init__(self, dim: int = 32, min_period_s: float = 0.05, max_period_s: float = 20.0):
    super().__init__()
    if dim < 2:
      raise ValueError("time encoding dim must be >= 2")
    n_sin = dim - 1
    periods = torch.logspace(math.log10(min_period_s), math.log10(max_period_s), n_sin)
    self.freq = nn.Parameter(2 * math.pi / periods)
    self.phase = nn.Parameter(torch.zeros(n_sin))
    self.lin_w = nn.Parameter(torch.tensor(1.0 / max_period_s))
    self.lin_b = nn.Parameter(torch.tensor(0.0))

  def forward(self, t: torch.Tensor) -> torch.Tensor:
    t = t.unsqueeze(-1)
    lin = self.lin_w * t + self.lin_b
    per = torch.sin(t * self.freq + self.phase)
    return torch.cat([lin, per], dim=-1)


class TimeTokenNet(nn.Module):
  """frames (B,N,C,H,W), times (B,N) s, sensor (B,N) long, valid (B,N) bool -> logits."""

  def __init__(
    self,
    num_classes: int,
    *,
    in_channels: int = 3,
    cnn_features: int = 256,
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 2,
    ff_dim: int = 256,
    time_dim: int = 32,
    max_sensors: int = 4,
    dropout: float = 0.1,
    track_dim: int = 0,
    fused_dim: int = 0,
    use_time: bool = True,
  ):
    super().__init__()
    self.num_classes = int(num_classes)
    self.track_dim = int(track_dim)
    self.fused_dim = int(fused_dim)
    self.use_time = bool(use_time)
    self.cnn_features = int(cnn_features)
    self.d_model = int(d_model)
    self.max_sensors = int(max_sensors)
    self.cnn = FrameCNN(in_channels, cnn_features)
    self.proj = nn.Linear(cnn_features, d_model)
    self.time = TimeEncoding(time_dim)
    self.time_proj = nn.Linear(time_dim, d_model)
    self.sensor = nn.Embedding(max_sensors, d_model)
    layer = nn.TransformerEncoderLayer(
      d_model,
      n_heads,
      dim_feedforward=ff_dim,
      dropout=dropout,
      batch_first=True,
      norm_first=True,
    )
    self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
    self.query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
    self.pool = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
    self.norm = nn.LayerNorm(d_model)
    self.head = nn.Sequential(
      nn.Linear(d_model, d_model),
      nn.ReLU(inplace=True),
      nn.Dropout(0.3),
      nn.Linear(d_model, self.num_classes),
    )
    if self.track_dim > 0:
      self.track_mlp = nn.Sequential(nn.Linear(self.track_dim, 64), nn.GELU(), nn.Linear(64, d_model))
      self.register_buffer("track_mu", torch.zeros(self.track_dim))
      self.register_buffer("track_sd", torch.ones(self.track_dim))
    if self.fused_dim > 0:
      self.fused_mlp = nn.Sequential(nn.Linear(self.fused_dim, 64), nn.GELU(), nn.Linear(64, d_model))
      self.fused_type = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
      self.register_buffer("fused_mu", torch.zeros(self.fused_dim))
      self.register_buffer("fused_sd", torch.ones(self.fused_dim))

  @torch.no_grad()
  def set_track_norm(self, track_mu, track_sd, fused_mu=None, fused_sd=None) -> None:
    if self.track_dim > 0:
      self.track_mu.copy_(torch.as_tensor(track_mu, dtype=self.track_mu.dtype))
      self.track_sd.copy_(torch.as_tensor(track_sd, dtype=self.track_sd.dtype).clamp_min(1e-3))
    if self.fused_dim > 0 and fused_mu is not None:
      self.fused_mu.copy_(torch.as_tensor(fused_mu, dtype=self.fused_mu.dtype))
      self.fused_sd.copy_(torch.as_tensor(fused_sd, dtype=self.fused_sd.dtype).clamp_min(1e-3))

  # ---- frames -> per-token features (live code caches these, one CNN pass per frame)
  def encode_frames(self, frames: torch.Tensor) -> torch.Tensor:
    """(B,N,C,H,W) -> (B,N,F). Also works on (N,C,H,W) -> (N,F)."""
    if frames.ndim == 4:
      return self.cnn(frames)
    b, n = frames.shape[:2]
    return self.cnn(frames.reshape(b * n, *frames.shape[2:])).reshape(b, n, -1)

  def forward_features(
    self,
    feats: torch.Tensor,
    times: torch.Tensor,
    sensor: torch.Tensor,
    valid: torch.Tensor,
    track: torch.Tensor | None = None,
    fused: torch.Tensor | None = None,
  ) -> dict[str, torch.Tensor]:
    b, n = feats.shape[:2]
    if not self.use_time:
      times = torch.zeros_like(times)
    valid = valid.to(torch.bool)
    # A row with no token at all would make attention NaN. Keep one zero token alive.
    empty = ~valid.any(dim=1)
    if bool(empty.any()):
      valid = valid.clone()
      valid[empty, 0] = True
      feats = feats.clone()
      feats[empty, 0] = 0.0
    sensor = sensor.clamp(0, self.max_sensors - 1)
    x = self.proj(feats) + self.time_proj(self.time(times)) + self.sensor(sensor)
    if self.track_dim > 0:
      if track is None:
        raise ValueError("this model was built with track features: pass track=")
      x = x + self.track_mlp((track - self.track_mu) / self.track_sd)
    pad = ~valid
    n_extra = 0
    if self.fused_dim > 0:
      if fused is None:
        raise ValueError("this model was built with a fused track: pass fused=")
      # Fused track lives at the reference time (0 s, the newest token).
      t0 = self.time_proj(self.time(torch.zeros(b, 1, device=feats.device, dtype=feats.dtype)))
      ft = self.fused_mlp((fused - self.fused_mu) / self.fused_sd).unsqueeze(1) + self.fused_type + t0
      x = torch.cat([ft, x], dim=1)
      pad = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=pad.device), pad], dim=1)
      n_extra = 1
    x = self.encoder(x, src_key_padding_mask=pad)
    q = self.query.expand(b, 1, self.d_model)
    pooled, attn = self.pool(q, x, x, key_padding_mask=pad, need_weights=True)
    logits = self.head(self.norm(pooled[:, 0]))
    # Share of the pooling attention that went to each sensor (comparable to GestureEdgeNet's reliance).
    attn = attn[:, 0, :]
    track_share = attn[:, :n_extra].sum(dim=1) if n_extra else torch.zeros(b, device=feats.device)
    w = attn[:, n_extra:] * valid.to(attn.dtype)
    rel = torch.zeros(b, self.max_sensors, device=feats.device, dtype=w.dtype)
    rel.scatter_add_(1, sensor, w)
    rel = rel / rel.sum(dim=1, keepdim=True).clamp_min(1e-6)
    return {"logits": logits, "reliance": rel, "token_weight": w, "track_share": track_share}

  def forward(
    self,
    frames: torch.Tensor,
    times: torch.Tensor,
    sensor: torch.Tensor,
    valid: torch.Tensor,
    track: torch.Tensor | None = None,
    fused: torch.Tensor | None = None,
  ) -> dict[str, torch.Tensor]:
    return self.forward_features(self.encode_frames(frames), times, sensor, valid, track, fused)

  # ---- warm start
  def load_cnn_from(self, ckpt_path: str | Path) -> int:
    """Copy ``cnn.*`` weights from a GestureEdgeNet checkpoint. Returns tensors copied."""
    try:
      blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
      blob = torch.load(ckpt_path, map_location="cpu")
    state = blob.get("model_state", blob) if isinstance(blob, dict) else blob.state_dict()
    own = self.cnn.state_dict()
    n = 0
    for k, v in state.items():
      if not k.startswith("cnn."):
        continue
      kk = k[len("cnn."):]
      if kk in own and own[kk].shape == v.shape:
        own[kk] = v
        n += 1
    self.cnn.load_state_dict(own)
    return n


def model_config(model: TimeTokenNet) -> dict:
  return {
    "arch": "time_token_transformer",
    "num_classes": model.num_classes,
    "cnn_features": model.cnn_features,
    "d_model": model.d_model,
    "max_sensors": model.max_sensors,
    "n_layers": len(model.encoder.layers),
    "track_dim": model.track_dim,
    "fused_dim": model.fused_dim,
    "use_time": model.use_time,
  }


def build_from_config(cfg: dict) -> TimeTokenNet:
  return TimeTokenNet(
    int(cfg["num_classes"]),
    cnn_features=int(cfg.get("cnn_features", 256)),
    d_model=int(cfg.get("d_model", 128)),
    n_layers=int(cfg.get("n_layers", 2)),
    max_sensors=int(cfg.get("max_sensors", 4)),
    track_dim=int(cfg.get("track_dim", 0)),
    fused_dim=int(cfg.get("fused_dim", 0)),
    use_time=bool(cfg.get("use_time", True)),
  )


def load_token_ckpt(path: str | Path, device: str = "cpu") -> tuple[TimeTokenNet, list[str], dict]:
  try:
    blob = torch.load(path, map_location=device, weights_only=False)
  except TypeError:
    blob = torch.load(path, map_location=device)
  cfg = dict(blob["config"])
  model = build_from_config(cfg).to(device)
  model.load_state_dict(blob["model_state"], strict=True)
  model.eval()
  return model, list(blob["labels"]), cfg
