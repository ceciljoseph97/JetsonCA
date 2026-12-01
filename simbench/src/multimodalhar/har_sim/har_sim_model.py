"""Cross-attention HAR model over N sensor streams (radar1, radar2, rgb, depth, thermal): the AI-DISCO multimodal
architecture of model.py (per-modality frame encoder + temporal encoder, reliability gates, cross-attention, modality
dropout, alignment loss) generalised from radar / camera (/ audio) to any set of streams. Depth and thermal replace audio.

Per stream m: frames (B, T, C_m, H, W) -> ConvFrameEncoder -> + time position + modality embedding -> TemporalEncoder.
Radar1 and radar2 share the radar position embedding and are mixed by their reliability weights into one radar stream
(as model.py). Each cross-attention layer: every stream attends to the concatenated tokens of all OTHER present streams
(absent streams masked out), residual + LayerNorm + FFN. Fusion: reliability-weighted mean of the per-stream shared
projections (softmax over the present streams). Heads: activity, human (person present). Alignment: cosine between the
radar and each optical stream's shared embedding (where both are present).
Uses ConvFrameEncoder / TemporalEncoder / FeedForwardBlock from model.py, so the frame encoders match the lab model.

Options (defaults = the first version, 2026-11-27; train_har_sim.py --improved switches them all on):
  gate="post"           fusion weights from the streams AFTER cross-attention (own quality heads); "pre" = from the encoders
  pool="attn"           learned attention pooling over time per stream (keeps which moments matter); "mean" = average
  radar_dropout="each"  radar1 and radar2 dropped independently in training (each must work alone); "group" = together
  age_embed=True        every token gets the age of its frame (time since capture, from the time stamps): held / repeated
                        frames of slower or late streams are recognisable (async clocks)
  optical_encoder="mobilenet"  ImageNet-pretrained MobileNetV3-small for rgb / depth / thermal (radar keeps the light
                        ConvFrameEncoder); "conv" = ConvFrameEncoder for every stream
The forward also returns gate_entropy (entropy of the fusion weights) for a regulariser against collapsing onto one stream."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import ConvFrameEncoder, FeedForwardBlock, TemporalEncoder

STREAMS = {"radar1": 3, "radar2": 3, "rgb": 3, "depth": 1, "thermal": 1}       # input channels


class PretrainedOpticalEncoder(nn.Module):
  """ImageNet-pretrained MobileNetV3-small for one optical stream (torchvision): rgb arrives in [-1, 1], depth / thermal as
  one channel in [0, 1] (repeated to 3); both mapped to [0, 1] and ImageNet-normalised. features -> global average ->
  Linear(576, dim). ~0.93 M parameters per stream; pretrained features depend much less on one room than a small
  conv net trained from scratch on a few hundred simulated clips."""
  def __init__(self, in_channels, hidden_dim, pretrained=True, kind="rgb"):
    super().__init__()
    try:
      from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
    except ImportError as e:
      raise SystemExit(f"--optical-encoder mobilenet needs torchvision ({e})")
    net = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
    self.features = net.features; self.kind = kind; self.in_channels = in_channels
    self.proj = nn.Sequential(nn.Linear(576, hidden_dim), nn.ReLU(inplace=True))
    self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
    self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

  def forward(self, x):
    x = (x + 1.0) / 2.0 if self.kind == "rgb" else x
    if x.shape[1] == 1: x = x.expand(-1, 3, -1, -1)
    x = (x - self.mean) / self.std
    return self.proj(self.features(x).mean((2, 3)))


class StreamCrossAttention(nn.Module):
  def __init__(self, names, dim, num_heads, dropout):
    super().__init__()
    self.names = list(names)
    self.attn = nn.ModuleDict({n: nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True) for n in self.names})
    self.norm = nn.ModuleDict({n: nn.LayerNorm(dim) for n in self.names})
    self.ffn = nn.ModuleDict({n: FeedForwardBlock(dim, dropout=dropout) for n in self.names})

  def forward(self, tokens: dict, present: dict) -> dict:
    out = {}
    for n in self.names:
      others = [m for m in self.names if m != n]
      if not others:
        out[n] = self.ffn[n](self.norm[n](tokens[n])); continue
      ctx_tok = torch.cat([tokens[m] for m in others], dim=1)
      mask = torch.cat([(~present[m])[:, None].expand(-1, tokens[m].shape[1]) for m in others], dim=1)   # True = ignore
      all_masked = mask.all(dim=1)
      safe = mask.clone(); safe[all_masked] = False                       # attention needs one key; zeroed below
      ctx, _ = self.attn[n](tokens[n], ctx_tok, ctx_tok, key_padding_mask=safe, need_weights=False)
      ctx = ctx * (~all_masked)[:, None, None].to(ctx.dtype)
      out[n] = self.ffn[n](self.norm[n](tokens[n] + ctx))
    return out


class MultiSensorCrossAttentionNet(nn.Module):
  def __init__(self, num_classes, streams=("radar1", "radar2", "rgb", "depth", "thermal"), model_dim=128, num_heads=4,
               num_layers=2, dropout=0.1, max_len=64, modality_dropout=0.3, temporal_mode="transformer", enable_human_head=True,
               gate="pre", pool="mean", radar_dropout="group", age_embed=False, optical_encoder="conv", optical_pretrained=True):
    super().__init__()
    self.streams = list(streams); self.modality_dropout = modality_dropout
    self.gate, self.pool, self.radar_dropout, self.age_embed = gate, pool, radar_dropout, bool(age_embed)
    self.radars = [s for s in self.streams if s.startswith("radar")]; self.optical = [s for s in self.streams if not s.startswith("radar")]
    self.optical_encoder = optical_encoder
    enc = lambda s: (PretrainedOpticalEncoder(STREAMS[s], model_dim, optical_pretrained, s)
                     if optical_encoder == "mobilenet" and not s.startswith("radar") else ConvFrameEncoder(STREAMS[s], model_dim))
    self.encoder = nn.ModuleDict({s: enc(s) for s in self.streams})
    self.temporal = nn.ModuleDict({s: TemporalEncoder(model_dim, mode=temporal_mode, dropout=dropout, num_heads=num_heads) for s in self.streams})
    self.pos = nn.ParameterDict({("radar" if s.startswith("radar") else s): nn.Parameter(torch.randn(1, max_len, model_dim) * 0.02)
                                 for s in self.streams})
    self.modality = nn.ParameterDict({("radar" if s.startswith("radar") else s): nn.Parameter(torch.randn(1, 1, model_dim) * 0.02)
                                      for s in self.streams})
    fused_names = (["radar"] if self.radars else []) + self.optical
    self.layers = nn.ModuleList([StreamCrossAttention(fused_names, model_dim, num_heads, dropout) for _ in range(num_layers)])
    self.shared_proj = nn.Sequential(nn.LayerNorm(model_dim), nn.Linear(model_dim, model_dim), nn.GELU(), nn.Dropout(dropout))
    self.quality = nn.ModuleDict({s: nn.Sequential(nn.LayerNorm(model_dim), nn.Linear(model_dim, 1)) for s in self.streams})
    head = lambda k: nn.Sequential(nn.LayerNorm(model_dim), nn.Linear(model_dim, model_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(model_dim, k))
    keys = sorted({("radar" if s.startswith("radar") else s) for s in self.streams})
    if pool == "attn": self.pool_score = nn.ModuleDict({k: nn.Sequential(nn.LayerNorm(model_dim), nn.Linear(model_dim, 1)) for k in fused_names})
    if gate == "post": self.quality_post = nn.ModuleDict({k: nn.Sequential(nn.LayerNorm(model_dim), nn.Linear(model_dim, 1)) for k in fused_names})
    if self.age_embed: self.age_proj = nn.ModuleDict({k: nn.Sequential(nn.Linear(1, model_dim), nn.GELU(), nn.Linear(model_dim, model_dim)) for k in keys})
    self.activity_classifier = head(num_classes)
    self.human_classifier = head(2) if enable_human_head else None

  def _drop(self, present):
    if not self.training or self.modality_dropout <= 0: return present
    keep = {k: v.clone() for k, v in present.items()}
    groups = ((["radar"] if self.radars else []) if self.radar_dropout == "group" else list(self.radars)) + self.optical
    B = next(iter(present.values())).shape[0]; r = torch.rand(B, len(groups), device=next(iter(present.values())).device)
    for j, g in enumerate(groups):
      members = self.radars if g == "radar" else [g]                            # "group": both radars together
      drop = r[:, j] < self.modality_dropout
      for m in members: keep[m] = keep[m] & ~drop
    alive = torch.stack([keep[s] for s in self.streams], 1).any(1)             # never drop everything
    for s in self.streams: keep[s] = torch.where(alive, keep[s], present[s])
    return keep

  def _pool(self, k, v):
    if self.pool != "attn": return v.mean(1)
    a = torch.softmax(self.pool_score[k](v).squeeze(-1), 1); return (a[..., None] * v).sum(1)

  def forward(self, x: dict, present: dict | None = None) -> dict:
    B = next(iter(x.values())).shape[0]; dev = next(iter(x.values())).device
    present = {s: (present or {}).get(s, torch.ones(B, dtype=torch.bool, device=dev)) for s in self.streams}
    present = self._drop(present)
    tok, pre = {}, {}
    for s in self.streams:
      v = x[s]; b, t = v.shape[:2]
      e = self.encoder[s](v.reshape(b * t, *v.shape[2:])).reshape(b, t, -1)
      key = "radar" if s.startswith("radar") else s
      e = e + self.pos[key][:, :t] + self.modality[key]
      if self.age_embed and f"age_{s}" in x:                                   # seconds since this frame was captured
        e = e + self.age_proj[key](torch.log1p(x[f"age_{s}"].clamp_min(0) / 0.05)[..., None].to(e.dtype))
      e = e * present[s][:, None, None].to(e.dtype)
      e = self.temporal[s](e) * present[s][:, None, None].to(e.dtype)
      tok[s] = e; pre[s] = self.shared_proj(e.mean(1))
    q = torch.cat([self.quality[s](pre[s]) for s in self.streams], 1)
    mask = torch.stack([present[s] for s in self.streams], 1)
    w = torch.softmax(q.masked_fill(~mask, -1e9), 1) * mask.to(q.dtype); w = w / w.sum(1, keepdim=True).clamp_min(1e-6)
    W = {s: w[:, i:i + 1] for i, s in enumerate(self.streams)}
    streams, pres = {}, {}
    if self.radars:
      rw = sum(W[r] for r in self.radars).clamp_min(1e-6)
      streams["radar"] = sum((W[r] / rw)[:, :, None] * tok[r] for r in self.radars)
      pres["radar"] = torch.stack([present[r] for r in self.radars], 1).any(1)
    for s in self.optical: streams[s] = tok[s]; pres[s] = present[s]
    for layer in self.layers:
      streams = layer(streams, pres)
      streams = {k: v * pres[k][:, None, None].to(v.dtype) for k, v in streams.items()}
    shared = {k: self.shared_proj(self._pool(k, v)) for k, v in streams.items()}
    if self.gate == "post":                                                    # weights from what each stream knows now
      names = list(shared); qp = torch.cat([self.quality_post[k](shared[k]) for k in names], 1)
      mp = torch.stack([pres[k] for k in names], 1)
      fw = torch.softmax(qp.masked_fill(~mp, -1e9), 1) * mp.to(qp.dtype); fw = fw / fw.sum(1, keepdim=True).clamp_min(1e-6)
      fused = sum(fw[:, i:i + 1] * shared[k] for i, k in enumerate(names))
    else:
      fused = 0.0; fw = w
      if self.radars:                                                          # radar: the cross-attended mixed stream
        fused = sum(W[r] for r in self.radars) * shared["radar"]
      for s in self.optical: fused = fused + W[s] * shared[s]
    ent = -(fw * torch.log(fw.clamp_min(1e-9))).sum(1).mean()
    out = {"logits": self.activity_classifier(fused), "fused": fused, "quality_weights": w, "fusion_weights": fw, "gate_entropy": ent,
           "streams": self.streams}
    if self.human_classifier is not None: out["human_logits"] = self.human_classifier(fused)
    align = []
    if "radar" in shared:
      for s in self.optical:
        m = pres["radar"] & pres[s]
        if m.any(): align.append(1.0 - F.cosine_similarity(shared["radar"][m], shared[s][m], dim=-1).mean())
    out["alignment_loss"] = torch.stack(align).mean() if align else out["logits"].new_tensor(0.0)
    return out
