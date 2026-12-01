"""gestureEdge benchmark: latency / params / MACs / pipeline / power (radar-only dual).

  python gestureEdge/benchmark.py --checkpoint artifacts/gesture_edge_soli/best_gesture_edge.pt
  python gestureEdge/benchmark.py --device cuda --runs 200 --all-modes
  python gestureEdge/benchmark.py --device cuda --precision fp16 --sustain-s 20
  python gestureEdge/benchmark.py --device cpu --threads 4 --out artifacts/benchmark_gesture_edge_cpu.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
  sys.path.insert(0, str(_ROOT))

import bench_core as bc
from gestureEdge.ckpt import load_ckpt
from gestureEdge.preprocess import SOLI_LABELS

MODES = ("both", "radar1_only", "radar2_only")
IMPLEMENTATION = f"{_ROOT.name}/gestureEdge"


def count_parameters(model: nn.Module) -> dict[str, int]:
  return bc.count_parameters(model)


def weight_memory_mb(model: nn.Module) -> dict[str, float]:
  return bc.weight_memory(model)


def classify_block(name: str) -> str:
  n = name[4:] if name.startswith("net.") else name
  if n.startswith(("cnn", "frame_model")):
    return "frame_encoder"
  if n.startswith("cross"):
    return "cross_attention"
  if n.startswith(("lstm", "temporal_model")):
    return "temporal_rnn"
  return "head"


def _presence(mode: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
  on1, on2 = {"radar1_only": (True, False), "radar2_only": (False, True)}.get(mode, (True, True))
  return torch.tensor([on1], device=device), torch.tensor([on2], device=device)


def estimate_macs(model: nn.Module, r1: torch.Tensor, r2: torch.Tensor) -> dict[str, Any]:
  counter = bc.count_ops(model, lambda: model(r1, r2), classify_block)
  out = counter.summary()
  out["layers"] = counter.records
  return out


def measure_latency(
  model: nn.Module,
  r1: torch.Tensor,
  r2: torch.Tensor,
  p1: torch.Tensor,
  p2: torch.Tensor,
  *,
  warmup: int,
  runs: int,
  device: torch.device,
  precision: str = "fp32",
  min_seconds: float = 0.0,
) -> dict[str, Any]:
  model.eval()
  return bc.measure_callable(
    lambda: model(r1, r2, radar1_present=p1, radar2_present=p2),
    device=device,
    warmup=warmup,
    runs=runs,
    precision=precision,
    min_seconds=min_seconds,
  )


def pipeline_stages(
  model: nn.Module,
  *,
  window: int,
  device: torch.device,
  args: argparse.Namespace,
  model_ms: float | None,
) -> dict[str, Any]:
  """Per new radar frame (both radars): DSP -> live_rd_to_frame -> drive DSP -> window -> forward -> softmax."""
  from gestureEdge.drive_dsp import doppler_centroid, dual_imbalance, energy_ok, hand_present, range_peak
  from gestureEdge.preprocess import live_rd_to_frame

  runs = int(getattr(args, "pipeline_runs", 30))
  stages: dict[str, dict[str, float]] = {}
  errors: dict[str, str] = {}
  rd = torch.rand(3, 32, 32)
  try:
    dsp = bc.radar_dsp_stage(3, int(getattr(args, "dsp_chirps", 32)), int(getattr(args, "dsp_samples", 64)))
    rd = dsp()
    stages["radar_dsp_ms"] = bc.time_stage(dsp, runs=runs)
  except Exception as exc:
    errors["radar_dsp_ms"] = str(exc)
  stages["live_rd_to_frame_ms"] = bc.time_stage(lambda: live_rd_to_frame(rd), runs=runs)
  f1 = live_rd_to_frame(rd)
  f2 = live_rd_to_frame(torch.rand(3, 32, 32))

  def _drive():
    doppler_centroid(f1.numpy())
    range_peak(f1)
    energy_ok(f1)
    hand_present(f1)
    dual_imbalance(f1, f2)

  stages["drive_dsp_ms"] = bc.time_stage(_drive, runs=runs)
  buf1 = [torch.rand(3, 32, 32) for _ in range(window)]
  buf2 = [torch.rand(3, 32, 32) for _ in range(window)]

  def _assemble():
    a = torch.stack(buf1, 0).unsqueeze(0).to(device)
    b = torch.stack(buf2, 0).unsqueeze(0).to(device)
    return a, b

  stages["window_assemble_ms"] = bc.time_stage(_assemble, runs=runs, device=device)
  logits = torch.randn(1, int(getattr(model, "num_classes", 7)), device=device)
  stages["postprocess_ms"] = bc.time_stage(
    lambda: F.softmax(logits[0].float().cpu(), -1).numpy().argmax(), runs=runs, device=device
  )
  counts = {
    "radar_dsp_ms": 2,
    "live_rd_to_frame_ms": 2,
    "drive_dsp_ms": 1,
    "window_assemble_ms": 1,
    "postprocess_ms": 1,
  }
  out = bc.pipeline_totals(stages, counts, model_ms)
  out["dsp_config"] = {
    "num_rx": 3,
    "chirps": int(getattr(args, "dsp_chirps", 32)),
    "samples": int(getattr(args, "dsp_samples", 64)),
  }
  if errors:
    out["errors"] = errors
  return out


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
  device = torch.device(args.device)
  runtime = bc.apply_runtime(args, device)
  precision = runtime["precision"]
  ckpt = Path(args.checkpoint)
  model, labels, cfg = load_ckpt(ckpt, str(device))
  model.eval()
  window = int(getattr(args, "window", None) or cfg.get("window", 40) or 40)
  channels = int(cfg.get("in_channels", 3))
  r1 = torch.randn(1, window, channels, 32, 32, device=device)
  r2 = torch.randn(1, window, channels, 32, 32, device=device)

  params = bc.count_parameters(model)
  weights = bc.weight_memory(model)
  do_mem = bool(getattr(args, "profile_memory", True))
  do_cmp = bool(getattr(args, "profile_compute", True))
  do_res = bool(getattr(args, "profile_resource", False))
  sustain_s = float(getattr(args, "sustain_s", 0.0) or 0.0) if (do_res or do_cmp) else 0.0
  monitor = bc.SystemMonitor(
    enabled=do_res or sustain_s > 0,
    interval_ms=int(getattr(args, "system_monitor_interval_ms", 500)),
    device=device,
  ).start()

  modes = list(MODES) if getattr(args, "all_modes", False) else [str(args.mode)]
  if modes[0] not in MODES:
    modes = ["both"]

  compute = estimate_macs(model, r1, r2) if do_cmp else {"method": "skipped", "total_macs": 0, "total_mops": 0.0, "total_gflops": 0.0}
  profiles = []
  sustained = None
  try:
    monitor.phase("latency")
    for mode in modes:
      p1, p2 = _presence(mode, device)
      lat = (
        measure_latency(
          model,
          r1,
          r2,
          p1,
          p2,
          warmup=int(args.warmup),
          runs=int(args.runs),
          device=device,
          precision=precision,
          min_seconds=float(getattr(args, "min_seconds", 0.0) or 0.0),
        )
        if do_cmp
        else {}
      )
      mean_s = float(lat.get("latency_ms_mean", 0.0) or 0.0) / 1000.0
      macs = float(compute.get("total_macs", 0.0) or 0.0)
      flops = float(compute.get("total_flops", 0.0) or 0.0)
      profiles.append(
        {
          "mode": mode,
          "input": {
            "batch": 1,
            "window": window,
            "shape": [1, window, channels, 32, 32],
            "radar1_present": bool(p1.item()),
            "radar2_present": bool(p2.item()),
          },
          "latency": lat,
          "compute": compute,
          "performance": {
            "achieved_mops_per_s": (macs / 1e6) / mean_s if mean_s else 0.0,
            "achieved_gflops_per_s": (flops / 1e9) / mean_s if mean_s else 0.0,
          },
          "cuda_memory": lat.get("cuda_memory") if do_mem else None,
          "labels": labels,
        }
      )
    if sustain_s > 0:
      p1, p2 = _presence(modes[0], device)
      sustained = bc.sustained_run(
        lambda: model(r1, r2, radar1_present=p1, radar2_present=p2),
        device=device,
        seconds=sustain_s,
        idle_seconds=float(getattr(args, "idle_s", 3.0) or 0.0),
        monitor=monitor,
        precision=precision,
      )
  finally:
    monitor.stop()
  mon = monitor.summary()
  bc.attach_energy(sustained, mon)

  primary = profiles[0]
  pipeline = None
  if bool(getattr(args, "pipeline", True)):
    pipeline = pipeline_stages(
      model, window=window, device=device, args=args, model_ms=primary["latency"].get("latency_ms_mean")
    )

  plat = bc.platform_info(device)
  training = bc.training_summary(ckpt)
  arch = str(cfg.get("arch") or "cnn_lstm_cross_dual")
  impl = getattr(args, "impl_name", None) or IMPLEMENTATION
  summary_by_mode = {
    p["mode"]: bc.build_summary(
      implementation=impl,
      model_family="gestureEdge",
      arch=arch,
      mode=p["mode"],
      checkpoint=ckpt,
      device=device,
      runtime=runtime,
      platform=plat,
      input_desc={"batch": 1, "window": window, "streams": "radar1+radar2 RD 3x32x32"},
      params=params,
      weights=weights,
      compute=compute,
      latency=p["latency"],
      sustained=sustained if p is primary else None,
      pipeline=pipeline if p is primary else None,
      monitor=mon,
      training=training,
    )
    for p in profiles
  }

  report: dict[str, Any] = {
    "schema_version": bc.SCHEMA_VERSION,
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "implementation": impl,
    "model": "gestureEdge",
    "arch": arch,
    "checkpoint": str(ckpt.resolve()),
    "checkpoint_mb": bc.file_mb(ckpt),
    "device": str(device),
    "runtime": runtime,
    "labels": labels or list(SOLI_LABELS),
    "config": cfg,
    "benchmark_source": "synthetic",
    "parameters": params,
    "parameters_millions": round(params["total"] / 1e6, 4),
    "weight_memory": weights if do_mem else None,
    "buffer_memory_estimate": {
      "mb": (2 * window * channels * 32 * 32 * 4) / (1024.0 ** 2),
      "note": "2 radars x window x float32 RD frames",
    }
    if do_mem
    else None,
    "profiling": {"memory": do_mem, "resource": do_res, "compute": do_cmp},
    "platform": plat,
    "deployment": {"profile": "gesture_edge_dual_radar", "n_radars": 2, "n_cameras": 0, "n_audio": 0},
    "system_monitor": mon,
    "sustained": sustained,
    "pipeline": pipeline,
    "training": training,
    "profiles": profiles,
    "summary": summary_by_mode[primary["mode"]],
    "summary_by_mode": summary_by_mode,
    "notes": [
      "FLOPs = 2 * MACs; counts conv/linear/attention/LSTM (bench_core.OpCounter).",
      "radar*_only modes still run both CNN branches (presence mask only) -> same MACs.",
      "latency = model forward only; pipeline.step_compute_ms adds DSP/preproc per new frame.",
    ],
  }

  out = Path(args.out)
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
  report["wrote"] = str(out.resolve())
  return report


def format_profile_report(report: dict[str, Any]) -> str:
  flags = report.get("profiling") or {}
  plat = report.get("platform") or {}
  lines = [
    f"impl        {report.get('implementation')}",
    f"model       gestureEdge ({report.get('arch') or 'cnn_lstm_cross_dual'})",
    f"checkpoint  {report.get('checkpoint')}",
    f"device      {report.get('device')}  gpu={plat.get('gpu_name') or 'cpu'}",
    f"platform    {plat.get('hostname')}  {plat.get('os')}",
    f"params      {report['parameters']['total']:,}  ({report.get('parameters_millions')} M)",
    f"labels      {', '.join(report.get('labels') or [])}",
  ]
  if flags.get("memory", True):
    wm = report.get("weight_memory") or {}
    bm = report.get("buffer_memory_estimate") or {}
    lines.append("- memory -")
    lines.append(f"  weights    {wm.get('mb', 0):.3f} MB  (fp16 est {wm.get('fp16_mb_est', 0):.3f} MB)")
    lines.append(f"  input buf  {bm.get('mb', 0):.3f} MB")
    for profile in report.get("profiles") or []:
      cuda = profile.get("cuda_memory") or (profile.get("latency") or {}).get("cuda_memory")
      if cuda:
        lines.append(f"  cuda peak [{profile['mode']}]  alloc={cuda.get('peak_allocated_mb', 0):.1f} MB")
  if flags.get("compute", True):
    lines.append("- compute -")
    c = (report.get("profiles") or [{}])[0].get("compute") or {}
    if c.get("total_macs"):
      lines.append(
        f"  {c.get('total_gflops', 0):.4f} GFLOPs/inf  {c.get('total_mops', 0):.2f} MMACs/inf  ({c.get('method')})"
      )
      shares = c.get("share_by_block") or {}
      lines.append("  blocks  " + "  ".join(f"{k}={100 * v:.1f}%" for k, v in sorted(shares.items())))
    for profile in report.get("profiles") or []:
      lat = profile.get("latency") or {}
      perf = profile.get("performance") or {}
      lines.append(
        f"  [{profile.get('mode')}] mean={lat.get('latency_ms_mean', 0):.3f} ms  "
        f"p50={lat.get('latency_ms_p50', 0):.3f}  p95={lat.get('latency_ms_p95', 0):.3f}  "
        f"p99={lat.get('latency_ms_p99', 0):.3f}  fps={lat.get('throughput_fps', 0):.1f}  "
        f"achieved={perf.get('achieved_gflops_per_s', 0):.2f} GFLOP/s"
      )
  lines.extend(bc.format_extras(report))
  if report.get("wrote"):
    lines.append(f"\nwrote {report['wrote']}")
  return "\n".join(lines)


def parse_args():
  p = argparse.ArgumentParser(description="gestureEdge latency / params / MACs / pipeline / power")
  p.add_argument("--checkpoint", type=Path, default=Path("artifacts/gesture_edge_soli/best_gesture_edge.pt"))
  p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
  p.add_argument("--window", type=int, default=None)
  p.add_argument("--warmup", type=int, default=20)
  p.add_argument("--runs", type=int, default=200)
  p.add_argument("--mode", choices=MODES, default="both")
  p.add_argument("--all-modes", action="store_true")
  p.add_argument("--out", type=Path, default=Path("artifacts/benchmark_gesture_edge.json"))
  p.add_argument("--profile-memory", action="store_true", default=True)
  p.add_argument("--no-profile-memory", action="store_false", dest="profile_memory")
  p.add_argument("--profile-compute", action="store_true", default=True)
  p.add_argument("--no-profile-compute", action="store_false", dest="profile_compute")
  p.add_argument("--profile-resource", action="store_true", default=True)
  p.add_argument("--no-profile-resource", action="store_false", dest="profile_resource")
  p.add_argument("--system-monitor-interval-ms", type=int, default=250)
  bc.add_common_args(p)
  return p.parse_args()


def main():
  args = parse_args()
  report = run_benchmark(args)
  print(format_profile_report(report))


if __name__ == "__main__":
  main()
