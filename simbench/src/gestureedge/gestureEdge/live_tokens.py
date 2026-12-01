#!/usr/bin/env python3
"""Live dual-BGT gesture recognition with the time-aware token model (headless).

Each radar is read on its own thread (AsyncRadarPump). Every fresh frame:
  arrival time -> SensorClock (clean time, drops) -> one CNN pass -> token cache.
The classifier runs on all tokens of the last ``--span`` seconds from both radars.
Nothing is placed on a grid, nothing is repeated, a missing radar is just absent.

  python gestureEdge/live_tokens.py --checkpoint artifacts/gesture_edge_tokens/best_token.pt
  python gestureEdge/live_tokens.py --checkpoint ... --frame-rate 5 --device cuda

The model only needs host timestamps, so a different frame rate or a USB hub
with more latency does not need code changes.
"""

from __future__ import annotations

import argparse
import inspect
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
  sys.path.insert(0, str(_ROOT))

from gestureEdge.adaptive_sense import AsyncRadarPump  # noqa: E402
from gestureEdge.preprocess import live_rd_to_frame  # noqa: E402
from gestureEdge.timing import MultiSensorClock  # noqa: E402
from gestureEdge.token_model import load_token_ckpt  # noqa: E402
from gestureEdge.track import TrackBank, params_from_config  # noqa: E402


class TokenRecognizer:
  """Clock + feature cache + classifier. Usable from a GUI as well (no radar code inside)."""

  def __init__(
    self,
    model,
    labels,
    *,
    frame_rate: float,
    span_s: float,
    device: str,
    min_tokens: int = 8,
    cfg: dict | None = None,
  ):
    self.model = model.eval()
    self.labels = list(labels)
    self.device = device
    self.clock = MultiSensorClock(1.0 / float(frame_rate), n_sensors=2, span_s=span_s)
    # Hybrid checkpoints also need each radar's hand track and the fused track.
    self.uses_track = getattr(model, "track_dim", 0) > 0
    # Same track settings as in training (stored in the checkpoint; legacy values for older ones).
    self.tracks = TrackBank(2, params=params_from_config(cfg or {})) if self.uses_track else None
    self.min_tokens = int(min_tokens)
    self._votes: deque[int] = deque(maxlen=3)

  @torch.no_grad()
  def push(self, sensor: int, t_arrival: float, rd_frame) -> None:
    frame_cpu = live_rd_to_frame(rd_frame)
    feat = self.model.encode_frames(frame_cpu.unsqueeze(0).to(self.device))[0].detach()
    tok = self.clock.push(sensor, t_arrival, None)
    trk = None
    if self.uses_track:
      trk = torch.from_numpy(self.tracks.update(sensor, tok.t, frame_cpu.numpy())).to(self.device)
    tok.payload = (feat, trk)

  @torch.no_grad()
  def predict(self) -> dict | None:
    payloads, times, sens = self.clock.window.snapshot()
    if len(payloads) < self.min_tokens:
      return None
    f = torch.stack([p[0] for p in payloads], 0).unsqueeze(0)
    t = torch.from_numpy(times).unsqueeze(0).to(self.device)
    s = torch.from_numpy(sens).unsqueeze(0).to(self.device)
    v = torch.ones_like(s, dtype=torch.bool)
    trk = fused = None
    if self.uses_track:
      trk = torch.stack([p[1] for p in payloads], 0).unsqueeze(0)
      t_ref = max(x.t for x in self.clock.window.tokens)
      fused = torch.from_numpy(self.tracks.fused(t_ref)).unsqueeze(0).to(self.device)
    t0 = time.perf_counter()
    out = self.model.forward_features(f, t, s, v, trk, fused)
    ms = (time.perf_counter() - t0) * 1000
    p = torch.softmax(out["logits"][0], -1).cpu().numpy()
    i = int(p.argmax())
    self._votes.append(i)
    stable = self._votes.count(i) >= 2
    rel = out["reliance"][0].cpu().numpy()
    ci = self.tracks.weights(max(x.t for x in self.clock.window.tokens)) if self.uses_track else None
    return {
      "track_weight": None if ci is None else (float(ci[0]), float(ci[1])),
      "track_share": float(out["track_share"][0]),
      "label": self.labels[i],
      "conf": float(p[i]),
      "stable": stable,
      "probs": p,
      "reliance": (float(rel[0]), float(rel[1])),
      "tokens": len(payloads),
      "per_sensor": np.bincount(sens, minlength=2).tolist(),
      "ms": ms,
      "clock": self.clock.status(),
    }


def _session_kwargs(args) -> dict:
  from radar_utils import DualRadarSession

  kw = {
    "num_rx": 3,
    "profile": args.radar_profile,
    "frame_rate_hz": float(args.frame_rate),
    "radar1_uuid": args.radar1_uuid,
    "radar2_uuid": args.radar2_uuid,
    # No mirroring: a missing radar must stay missing, not become a copy of radar 1.
    "mirror_radar2": False,
  }
  allowed = set(inspect.signature(DualRadarSession.__init__).parameters)
  return {k: v for k, v in kw.items() if k in allowed}


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--checkpoint", type=Path, default=Path("artifacts/gesture_edge_tokens/best_token.pt"))
  p.add_argument("--frame-rate", type=float, default=5.0)
  p.add_argument("--radar-profile", default="gesture")
  p.add_argument("--radar1-uuid", default=None)
  p.add_argument("--radar2-uuid", default=None)
  p.add_argument("--span", type=float, default=None, help="seconds of history (default from ckpt, else 8)")
  p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
  args = p.parse_args()

  model, labels, cfg = load_token_ckpt(args.checkpoint, args.device)
  span = float(args.span if args.span is not None else cfg.get("span_s", 8.0))
  rec = TokenRecognizer(model, labels, frame_rate=args.frame_rate, span_s=span, device=args.device, cfg=cfg)
  print(f"labels={labels} span={span}s fps(nominal)={args.frame_rate} device={args.device}", flush=True)

  from radar_utils import DualRadarSession

  stop = threading.Event()
  with DualRadarSession(**_session_kwargs(args)) as session:
    print(session.status_text, flush=True)
    if not any(s.available for s in session.slots):
      raise SystemExit("no radar available\n" + session.diagnose())
    pump = AsyncRadarPump(session, stop)
    pump.start()
    try:
      while True:
        events, _latest = pump.drain()
        for sensor, t, tensor, _energy in events:
          rec.push(sensor, t, tensor)
        if events:
          r = rec.predict()
          if r is None:
            print(f"warming up  {rec.clock.status()}", end="\r", flush=True)
          else:
            mark = "*" if r["stable"] else " "
            print(
              f"{mark} {r['label']:<10s} {r['conf']:.2f}  rel r1/r2={r['reliance'][0]:.2f}/{r['reliance'][1]:.2f}  "
              f"tokens={r['tokens']} {r['per_sensor']}  {r['ms']:.1f} ms  | {r['clock']}"
              + (f"  track w r1/r2={r['track_weight'][0]:.2f}/{r['track_weight'][1]:.2f}" if r["track_weight"] else ""),
              flush=True,
            )
        else:
          time.sleep(0.005)
    except KeyboardInterrupt:
      pass
    finally:
      pump.stop()
      time.sleep(0.1)


if __name__ == "__main__":
  main()
