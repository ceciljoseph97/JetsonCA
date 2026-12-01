"""Shared benchmark core for all AI-DISCO implementations.

Used by:
  benchmark.py              (Crossattention / JetsonCA multimodal cam+radar2[+audio])
  gestureEdge/benchmark.py  (Crossattention / JetsonCA radar-only dual gesture net)

Keep this file byte-identical in Crossattention/ and JetsonCA/ so reports compare 1:1.

Provides:
  - OpCounter: hook MAC counter (Conv1/2/3d, Linear, MultiheadAttention with real Tq/Tk,
    TransformerEncoderLayer analytic (fast-path safe), LSTM/GRU/RNN incl. bidirectional/layers)
  - measure_callable: warmup + timed runs, inference_mode, autocast precision, CUDA sync
  - SystemMonitor: psutil + tegrastats (rails/temps/GR3D/EMC/RAM) + nvidia-smi (power/util/temp)
    + Linux RAPL CPU energy, tagged by phase (latency / idle / sustained)
  - sustained_run + attach_energy: sustained FPS, W, mJ/inference, dynamic mJ over idle
  - platform_info, training_summary, build_summary (flat cross-implementation schema)
"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

SCHEMA_VERSION = 2

# Shared deployment gate used by compare_benchmarks.py for all 4 implementations.
EDGE_KPI_TARGETS: dict[str, float] = {
  "latency_ms_mean_max": 100.0,
  "latency_ms_p95_max": 150.0,
  "throughput_fps_min": 8.0,
  "weights_mb_max": 32.0,
  "params_max": 5_000_000,
  "gflops_max": 15.0,
}


# ---------------------------------------------------------------------------
# device / runtime
# ---------------------------------------------------------------------------


def sync(device: torch.device) -> None:
  if device.type == "cuda" and torch.cuda.is_available():
    torch.cuda.synchronize(device)


def reset_cuda_peak(device: torch.device) -> None:
  if device.type == "cuda" and torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats(int(device.index or 0))


def cuda_mem(device: torch.device) -> dict[str, float] | None:
  if device.type != "cuda" or not torch.cuda.is_available():
    return None
  idx = int(device.index or 0)
  mb = 1024.0 ** 2
  return {
    "allocated_mb": float(torch.cuda.memory_allocated(idx)) / mb,
    "reserved_mb": float(torch.cuda.memory_reserved(idx)) / mb,
    "peak_allocated_mb": float(torch.cuda.max_memory_allocated(idx)) / mb,
    "peak_reserved_mb": float(torch.cuda.max_memory_reserved(idx)) / mb,
  }


def resolve_precision(device: torch.device, precision: str | None) -> str:
  p = str(precision or "fp32").lower()
  if p not in ("fp32", "fp16", "bf16"):
    raise ValueError(f"unknown precision {precision!r}")
  if device.type == "cpu" and p == "fp16":
    return "bf16"  # CPU autocast has no fp16 path
  return p


def autocast_ctx(device: torch.device, precision: str):
  if precision == "fp32":
    return nullcontext()
  dtype = torch.float16 if precision == "fp16" else torch.bfloat16
  return torch.autocast(device_type=device.type, dtype=dtype)


def inference_ctx():
  return torch.inference_mode() if hasattr(torch, "inference_mode") else torch.no_grad()


def apply_runtime(args: Any, device: torch.device) -> dict[str, Any]:
  seed = int(getattr(args, "seed", 0) or 0)
  torch.manual_seed(seed)
  np.random.seed(seed)
  threads = getattr(args, "threads", None)
  if threads:
    torch.set_num_threads(int(threads))
  cudnn_bench = bool(getattr(args, "cudnn_benchmark", True))
  if device.type == "cuda":
    torch.backends.cudnn.benchmark = cudnn_bench
  return {
    "seed": seed,
    "torch_threads": int(torch.get_num_threads()),
    "cudnn_benchmark": cudnn_bench if device.type == "cuda" else None,
    "precision": resolve_precision(device, getattr(args, "precision", "fp32")),
  }


def add_common_args(parser) -> None:
  g = parser.add_argument_group("common bench (bench_core)")
  g.add_argument("--impl-name", type=str, default=None, help="Label used by compare_benchmarks.py")
  g.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32", help="autocast precision")
  g.add_argument("--threads", type=int, default=None, help="torch.set_num_threads (CPU runs)")
  g.add_argument("--seed", type=int, default=0)
  g.add_argument("--cudnn-benchmark", action="store_true", dest="cudnn_benchmark")
  g.add_argument("--no-cudnn-benchmark", action="store_false", dest="cudnn_benchmark")
  g.add_argument("--min-seconds", type=float, default=0.0, help="Keep timing until runs AND this many seconds")
  g.add_argument("--sustain-s", type=float, default=10.0, help="Sustained phase for FPS/power/energy (0=off)")
  g.add_argument("--idle-s", type=float, default=3.0, help="Idle baseline before sustained phase (power)")
  g.add_argument("--no-pipeline", action="store_false", dest="pipeline", help="Skip synthetic DSP/preproc stage timing")
  g.add_argument("--pipeline-runs", type=int, default=30)
  g.add_argument("--dsp-chirps", type=int, default=32, help="Synthetic raw frame chirps (match live cfg)")
  g.add_argument("--dsp-samples", type=int, default=64, help="Synthetic raw frame samples/chirp (match live cfg)")
  parser.set_defaults(cudnn_benchmark=True, pipeline=True)


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------


def latency_stats(times_ms: list[float]) -> dict[str, float]:
  arr = np.asarray(times_ms, dtype=np.float64)
  if arr.size == 0:
    return {}
  mean = float(arr.mean())
  std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
  p25, p50, p75, p90, p95, p99 = (float(np.percentile(arr, q)) for q in (25, 50, 75, 90, 95, 99))
  return {
    "latency_ms_mean": mean,
    "latency_ms_std": std,
    "latency_ms_min": float(arr.min()),
    "latency_ms_max": float(arr.max()),
    "latency_ms_p50": p50,
    "latency_ms_p90": p90,
    "latency_ms_p95": p95,
    "latency_ms_p99": p99,
    "latency_ms_iqr": p75 - p25,
    "latency_ms_ci95": 1.96 * std / math.sqrt(arr.size) if arr.size > 1 else 0.0,
    "jitter_ms_p99_minus_p50": p99 - p50,
    "throughput_fps": 1000.0 / max(mean, 1e-9),
    "throughput_fps_p50": 1000.0 / max(p50, 1e-9),
  }


def series_stats(values_ms: list[float]) -> dict[str, float]:
  arr = np.asarray(values_ms, dtype=np.float64)
  if arr.size == 0:
    return {"count": 0.0}
  return {
    "count": float(arr.size),
    "mean_ms": float(arr.mean()),
    "std_ms": float(arr.std()),
    "min_ms": float(arr.min()),
    "max_ms": float(arr.max()),
    "p50_ms": float(np.percentile(arr, 50)),
    "p95_ms": float(np.percentile(arr, 95)),
    "p99_ms": float(np.percentile(arr, 99)),
  }


def _mean_max(values: list[float]) -> dict[str, float] | None:
  vals = [float(v) for v in values if v is not None and np.isfinite(v)]
  if not vals:
    return None
  arr = np.asarray(vals, dtype=np.float64)
  return {"count": float(arr.size), "mean": float(arr.mean()), "max": float(arr.max()), "min": float(arr.min())}


# ---------------------------------------------------------------------------
# timing
# ---------------------------------------------------------------------------


def measure_callable(
  fn: Callable[[], Any],
  *,
  device: torch.device,
  warmup: int,
  runs: int,
  precision: str = "fp32",
  min_seconds: float = 0.0,
) -> dict[str, Any]:
  """Model-forward latency. Sync before/after each call so async CUDA is fully counted."""
  reset_cuda_peak(device)
  times: list[float] = []
  with inference_ctx(), autocast_ctx(device, precision):
    for _ in range(max(0, int(warmup))):
      fn()
    sync(device)
    t_start = time.perf_counter()
    while len(times) < int(runs) or (time.perf_counter() - t_start) < float(min_seconds):
      sync(device)
      t0 = time.perf_counter()
      fn()
      sync(device)
      times.append((time.perf_counter() - t0) * 1000.0)
  out: dict[str, Any] = {"runs": float(len(times)), "warmup": float(warmup), "precision": precision}
  out.update(latency_stats(times))
  mem = cuda_mem(device)
  if mem is not None:
    out["cuda_memory"] = mem
  return out


def time_stage(
  fn: Callable[[], Any],
  *,
  runs: int = 30,
  warmup: int = 3,
  device: torch.device | None = None,
) -> dict[str, float]:
  for _ in range(max(0, warmup)):
    fn()
  if device is not None:
    sync(device)
  vals: list[float] = []
  for _ in range(max(1, runs)):
    t0 = time.perf_counter()
    fn()
    if device is not None:
      sync(device)
    vals.append((time.perf_counter() - t0) * 1000.0)
  return series_stats(vals)


def radar_dsp_stage(num_rx: int, n_chirps: int, n_samples: int, *, seed: int = 0) -> Callable[[], torch.Tensor]:
  """Raw FMCW frame (num_rx, chirps, samples) -> (3,32,32) RD tensor, same path as live DualRadarSession."""
  from preprocessing import do_inference_processing
  from range_doppler import DopplerAlgo

  rng = np.random.default_rng(seed)
  frames = [rng.random((num_rx, n_chirps, n_samples), dtype=np.float64) for _ in range(4)]
  algo = DopplerAlgo({"num_chirps_per_frame": n_chirps, "num_samples_per_chirp": n_samples}, num_rx)
  state = {"i": 0}

  def _step() -> torch.Tensor:
    raw = frames[state["i"] % len(frames)]
    state["i"] += 1
    maps = [algo.compute_doppler_map(raw[i], i) for i in range(num_rx)]
    return do_inference_processing(maps).squeeze(0).cpu()

  return _step


# ---------------------------------------------------------------------------
# op counting
# ---------------------------------------------------------------------------


def _tokens(x: torch.Tensor, batch_first: bool) -> tuple[int, int, int]:
  """(B, T, E) from MHA/RNN input, handling batch_first and unbatched 2D."""
  shape = tuple(int(s) for s in x.shape)
  if len(shape) == 2:
    return 1, shape[0], shape[1]
  if batch_first:
    return shape[0], shape[1], shape[2]
  return shape[1], shape[0], shape[2]


def mha_macs(module: nn.MultiheadAttention, q: torch.Tensor, k: torch.Tensor | None = None) -> int:
  bf = bool(getattr(module, "batch_first", False))
  b, tq, e = _tokens(q, bf)
  tk = _tokens(k, bf)[1] if k is not None else tq
  kdim = int(getattr(module, "kdim", e) or e)
  vdim = int(getattr(module, "vdim", e) or e)
  proj = b * tq * e * e + b * tk * kdim * e + b * tk * vdim * e
  attn = 2 * b * tq * tk * e  # QK^T + A·V summed over heads
  out = b * tq * e * e
  return int(proj + attn + out)


def rnn_macs(module: nn.RNNBase, x: torch.Tensor) -> int:
  if not isinstance(x, torch.Tensor):
    return 0
  b, t, _ = _tokens(x, bool(module.batch_first))
  gates = {"LSTM": 4, "GRU": 3}.get(module.mode, 1)
  h = int(module.hidden_size)
  p = int(getattr(module, "proj_size", 0) or 0)
  r = p if p > 0 else h
  dirs = 2 if module.bidirectional else 1
  total = 0
  for layer in range(int(module.num_layers)):
    in_l = int(module.input_size) if layer == 0 else r * dirs
    per_step = gates * h * (in_l + r) + (h * p if p > 0 else 0)
    total += b * t * dirs * per_step
  return int(total)


def top_block(name: str) -> str:
  return (name or "root").split(".")[0]


class OpCounter:
  """Forward-hook MAC counter. FLOPs = 2 * MACs.

  Counts matmul-class ops only (conv / linear / attention / recurrent). Norm, activation,
  pooling and softmax are excluded (<1-2 % for these nets). TransformerEncoderLayer is counted
  analytically at the layer so PyTorch's fused fast path cannot hide its children.
  """

  def __init__(self, model: nn.Module, classify: Callable[[str], str] | None = None):
    self.model = model
    self.classify = classify or top_block
    self.records: list[dict[str, Any]] = []
    self._handles: list[Any] = []
    self._names = {id(m): n for n, m in model.named_modules()}

  def _rec(self, op: str, name: str, macs: int, **extra: Any) -> None:
    self.records.append(
      {"op": op, "block": self.classify(name), "name": name, "macs": int(macs), "flops": int(macs) * 2, **extra}
    )

  def __enter__(self) -> "OpCounter":
    self.records.clear()
    covered: set[int] = set()
    for m in self.model.modules():
      if isinstance(m, (nn.MultiheadAttention, nn.TransformerEncoderLayer)):
        covered.update(id(c) for c in m.modules() if c is not m)
    for m in self.model.modules():
      if id(m) in covered:
        continue
      hook = self._hook_for(m)
      if hook is not None:
        self._handles.append(m.register_forward_hook(hook))
    return self

  def __exit__(self, exc_type, exc, tb) -> None:
    for h in self._handles:
      h.remove()
    self._handles.clear()

  def _hook_for(self, m: nn.Module):
    name = self._names.get(id(m), m.__class__.__name__)
    if isinstance(m, nn.TransformerEncoderLayer):

      def tel_hook(mod, inputs, output):
        x = inputs[0]
        b, t, e = _tokens(x, bool(mod.self_attn.batch_first))
        dff = int(mod.linear1.out_features)
        self._rec("multihead_attention", f"{name}.self_attn", mha_macs(mod.self_attn, x, x), in_shape=list(x.shape))
        self._rec("linear", f"{name}.linear1", b * t * e * dff, in_shape=[b, t, e], out_shape=[b, t, dff])
        self._rec("linear", f"{name}.linear2", b * t * dff * e, in_shape=[b, t, dff], out_shape=[b, t, e])

      return tel_hook
    if isinstance(m, nn.MultiheadAttention):

      def mha_hook(mod, inputs, output):
        q = inputs[0]
        k = inputs[1] if len(inputs) > 1 else q
        self._rec("multihead_attention", name, mha_macs(mod, q, k), in_shape=list(q.shape), kv_shape=list(k.shape))

      return mha_hook
    if isinstance(m, nn.RNNBase):

      def rnn_hook(mod, inputs, output):
        x = inputs[0]
        self._rec(mod.mode.lower(), name, rnn_macs(mod, x), in_shape=list(getattr(x, "shape", [])))

      return rnn_hook
    if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):

      def conv_hook(mod, inputs, output):
        k = int(np.prod(mod.kernel_size))
        macs = int(output.numel()) * (int(mod.in_channels) // int(mod.groups)) * k
        self._rec(
          f"conv{len(mod.kernel_size)}d",
          name,
          macs,
          in_shape=list(inputs[0].shape),
          out_shape=list(output.shape),
          kernel=list(mod.kernel_size),
        )

      return conv_hook
    if isinstance(m, nn.Linear):

      def linear_hook(mod, inputs, output):
        macs = int(output.numel()) * int(mod.in_features)
        self._rec("linear", name, macs, in_shape=list(inputs[0].shape), out_shape=list(output.shape))

      return linear_hook
    return None

  def summary(self) -> dict[str, Any]:
    by_op: dict[str, int] = defaultdict(int)
    by_block: dict[str, int] = defaultdict(int)
    for r in self.records:
      by_op[r["op"]] += r["macs"]
      by_block[r["block"]] += r["macs"]
    total = int(sum(by_op.values()))
    return {
      "method": "hooks",
      "total_macs": total,
      "total_flops": total * 2,
      "total_mops": total / 1e6,
      "total_gflops": total * 2 / 1e9,
      "macs_by_op": {k: int(v) for k, v in by_op.items()},
      "flops_by_op": {k: int(v) * 2 for k, v in by_op.items()},
      "mops_by_op": {k: v / 1e6 for k, v in by_op.items()},
      "mmacs_by_block": {k: v / 1e6 for k, v in by_block.items()},
      "share_by_block": {k: (v / total if total else 0.0) for k, v in by_block.items()},
      "counted": "conv1d/2d/3d, linear, multihead_attention (Tq,Tk), transformer_encoder_layer, lstm/gru/rnn",
      "excluded": "norm, activation, pooling, softmax, elementwise",
    }


def count_ops(model: nn.Module, forward: Callable[[], Any], classify: Callable[[str], str] | None = None):
  with OpCounter(model, classify) as counter:
    with inference_ctx():
      forward()
  return counter


# ---------------------------------------------------------------------------
# model footprint
# ---------------------------------------------------------------------------


def count_parameters(model: nn.Module) -> dict[str, int]:
  total = sum(p.numel() for p in model.parameters())
  trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
  return {"total": int(total), "trainable": int(trainable)}


def weight_memory(model: nn.Module) -> dict[str, float]:
  p_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
  b_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
  n = p_bytes + b_bytes
  return {
    "bytes": float(n),
    "kb": n / 1024.0,
    "mb": n / (1024.0 ** 2),
    "param_mb": p_bytes / (1024.0 ** 2),
    "buffer_mb": b_bytes / (1024.0 ** 2),
    "fp16_mb_est": n / 2 / (1024.0 ** 2),
    "int8_mb_est": n / 4 / (1024.0 ** 2),
  }


def file_mb(path: Path | str) -> float | None:
  try:
    return Path(path).stat().st_size / (1024.0 ** 2)
  except OSError:
    return None


def training_summary(checkpoint: Path | str) -> dict[str, Any] | None:
  """Best row (by val_acc) of history.json next to the checkpoint."""
  hist = Path(checkpoint).parent / "history.json"
  if not hist.exists():
    return None
  try:
    rows = json.loads(hist.read_text(encoding="utf-8"))
  except Exception as exc:
    return {"history": str(hist), "error": str(exc)}
  if not isinstance(rows, list) or not rows:
    return {"history": str(hist), "error": "empty or not a list"}
  metric = "selection_score" if any("selection_score" in r for r in rows) else "val_acc"
  best = max(rows, key=lambda r: (float(r.get(metric, -1.0) or -1.0), -float(r.get("val_loss", 0.0) or 0.0)))
  out: dict[str, Any] = {
    "history": str(hist),
    "epochs": len(rows),
    "selected_by": metric,
    "best_epoch": int(best.get("epoch", 0) or 0),
    "best_val_acc": float(best.get("val_acc", 0.0) or 0.0),
    "best_train_acc": float(best.get("train_acc", 0.0) or 0.0),
    "note": "metrics of the best epoch in history.json (validation split, not a held-out test)",
  }
  for k, v in best.items():
    if k.startswith("val_") and isinstance(v, (int, float)):
      out[k] = float(v)
  return out


# ---------------------------------------------------------------------------
# platform
# ---------------------------------------------------------------------------


def _read_text(path: str) -> str | None:
  try:
    return Path(path).read_text(encoding="utf-8", errors="ignore").replace("\x00", "").strip()
  except OSError:
    return None


def _run(cmd: list[str], timeout: float = 3.0) -> str | None:
  if shutil.which(cmd[0]) is None:
    return None
  try:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
  except Exception:
    return None


def platform_info(device: torch.device) -> dict[str, Any]:
  info: dict[str, Any] = {
    "hostname": platform.node(),
    "os": platform.platform(),
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "torch_cuda": getattr(torch.version, "cuda", None),
    "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
    "device": str(device),
    "cuda_available": bool(torch.cuda.is_available()),
    "machine": platform.machine(),
    "processor": platform.processor(),
    "cpu_count_logical": os.cpu_count(),
    "torch_threads": int(torch.get_num_threads()),
  }
  try:
    import psutil  # type: ignore

    info["cpu_count_physical"] = psutil.cpu_count(logical=False)
    info["ram_total_mb"] = round(psutil.virtual_memory().total / (1024 ** 2), 1)
  except Exception:
    pass
  if device.type == "cuda" and torch.cuda.is_available():
    props = torch.cuda.get_device_properties(int(device.index or 0))
    info["gpu_name"] = props.name
    info["gpu_total_memory_mb"] = round(props.total_memory / (1024 ** 2), 1)
    info["gpu_capability"] = f"{props.major}.{props.minor}"
    info["gpu_sm_count"] = int(props.multi_processor_count)
  else:
    info["gpu_name"] = None
  tegra = _read_text("/etc/nv_tegra_release")
  model = _read_text("/proc/device-tree/model")
  info["jetson_like"] = bool(tegra) or "tegra" in str(info.get("gpu_name") or "").lower() or "orin" in str(
    info.get("gpu_name") or ""
  ).lower()
  if info["jetson_like"]:
    info["jetson_model"] = model
    info["l4t_release"] = (tegra or "").splitlines()[0] if tegra else None
    nvp = _run(["nvpmodel", "-q"])
    if nvp:
      info["nvpmodel"] = " | ".join(line.strip() for line in nvp.splitlines() if line.strip())
  return info


# ---------------------------------------------------------------------------
# system monitor
# ---------------------------------------------------------------------------

_RAIL_RE = re.compile(r"\b((?:VDD|POM|VIN|VDDQ)_[A-Z0-9_]+)\s+(\d+)(?:mW)?/(\d+)(?:mW)?")
_TEMP_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_]*)@(-?\d+(?:\.\d+)?)C\b")
_BOARD_RAILS = ("VDD_IN", "POM_5V_IN", "VIN_SYS_5V0", "VDD_SYS_5V0")


def parse_tegrastats_line(line: str) -> dict[str, float]:
  stats: dict[str, float] = {}
  ram = re.search(r"RAM (\d+)/(\d+)MB", line)
  if ram:
    stats["ram_used_mb"] = float(ram.group(1))
    stats["ram_total_mb"] = float(ram.group(2))
  swap = re.search(r"SWAP (\d+)/(\d+)MB", line)
  if swap:
    stats["swap_used_mb"] = float(swap.group(1))
  emc = re.search(r"EMC_FREQ (\d+)%(?:@(\d+))?", line)
  if emc:
    stats["emc_util_percent"] = float(emc.group(1))
    if emc.group(2):
      stats["emc_freq_mhz"] = float(emc.group(2))
  gr3d = re.search(r"GR3D_FREQ (\d+)%(?:@\[?(\d+))?", line)
  if gr3d:
    stats["gr3d_util_percent"] = float(gr3d.group(1))
    if gr3d.group(2):
      stats["gr3d_freq_mhz"] = float(gr3d.group(2))
  cpu = re.search(r"CPU \[(.*?)\]", line)
  if cpu:
    vals = [float(m.group(1)) for m in re.finditer(r"(\d+)%", cpu.group(1))]
    if vals:
      stats["cpu_avg_percent"] = float(np.mean(vals))
      stats["cpu_peak_percent"] = float(np.max(vals))
  rails = {m.group(1): float(m.group(2)) for m in _RAIL_RE.finditer(line)}
  for rail, mw in rails.items():
    stats[f"rail_{rail.lower()}_mw"] = mw
  board = next((rails[r] for r in _BOARD_RAILS if r in rails), None)
  if board is None and rails:
    board = float(sum(rails.values()))
    stats["power_board_summed_rails"] = 1.0
  if board is not None:
    stats["power_board_w"] = board / 1000.0
  temps = [float(m.group(2)) for m in _TEMP_RE.finditer(line) if not m.group(1).upper().startswith("PMIC")]
  for m in _TEMP_RE.finditer(line):
    stats[f"temp_{m.group(1).lower()}_c"] = float(m.group(2))
  if temps:
    stats["temp_max_c"] = float(max(temps))
  return stats


def _float_or_none(s: str) -> float | None:
  try:
    return float(s.strip())
  except (TypeError, ValueError):
    return None


class _Rapl:
  """Linux powercap package energy (CPU). Often root-only; silently disabled otherwise."""

  def __init__(self):
    self.path = None
    self.max_uj = None
    for cand in ("/sys/class/powercap/intel-rapl:0", "/sys/class/powercap/intel-rapl/intel-rapl:0"):
      p = Path(cand) / "energy_uj"
      try:
        int(p.read_text())
        self.path = p
        rng = Path(cand) / "max_energy_range_uj"
        self.max_uj = int(rng.read_text()) if rng.exists() else None
        break
      except Exception:
        continue

  def read(self) -> int | None:
    if self.path is None:
      return None
    try:
      return int(self.path.read_text())
    except Exception:
      return None


class SystemMonitor:
  """Background sampler; every sample is tagged with the active phase."""

  def __init__(self, *, enabled: bool, interval_ms: int = 500, device: torch.device | None = None):
    self.enabled = bool(enabled)
    self.interval_s = max(float(interval_ms) / 1000.0, 0.1)
    self.device = device
    self._stop = threading.Event()
    self._threads: list[threading.Thread] = []
    self._procs: list[subprocess.Popen] = []
    self._psutil = None
    self._process = None
    self._phase = "setup"
    self._phase_t: dict[str, list[float]] = {}
    self._rapl = _Rapl()
    self._rapl_marks: list[tuple[str, float, int]] = []
    self.samples: list[dict[str, Any]] = []
    self.tegrastats_samples: list[dict[str, Any]] = []
    self.nvsmi_samples: list[dict[str, Any]] = []
    self.notes: list[str] = []

  # -- lifecycle --------------------------------------------------------------

  def start(self) -> "SystemMonitor":
    if not self.enabled:
      return self
    try:
      import psutil  # type: ignore

      self._psutil = psutil
      self._process = psutil.Process()
      psutil.cpu_percent(interval=None, percpu=True)
      self._process.cpu_percent(interval=None)
      self._spawn(self._psutil_loop)
    except Exception as exc:
      self.notes.append(f"psutil unavailable: {exc}")

    ms = str(int(self.interval_s * 1000))
    teg = shutil.which("tegrastats")
    if teg is not None:
      self._stream([teg, "--interval", ms], self._on_tegrastats, "tegrastats")
    elif self.device is not None and self.device.type == "cuda" and shutil.which("nvidia-smi"):
      idx = str(int(self.device.index or 0))
      query = "power.draw,utilization.gpu,utilization.memory,memory.used,temperature.gpu,clocks.sm"
      self._stream(
        ["nvidia-smi", "-i", idx, f"--query-gpu={query}", "--format=csv,noheader,nounits", "-lms", ms],
        self._on_nvsmi,
        "nvidia-smi",
      )
    if self._rapl.path is None:
      self.notes.append("RAPL CPU energy unavailable (non-Linux, AMD w/o powercap, or needs root)")
    self.phase("start")
    return self

  def _spawn(self, target) -> None:
    t = threading.Thread(target=target, daemon=True)
    t.start()
    self._threads.append(t)

  def _stream(self, cmd: list[str], on_line, label: str) -> None:
    try:
      proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    except Exception as exc:
      self.notes.append(f"{label} failed to start: {exc}")
      return
    self._procs.append(proc)

    def _reader():
      assert proc.stdout is not None
      for line in proc.stdout:
        if self._stop.is_set():
          break
        try:
          on_line(line.strip())
        except Exception:
          pass

    self._spawn(_reader)

  def phase(self, name: str) -> None:
    now = time.perf_counter()
    if self._phase in self._phase_t and len(self._phase_t[self._phase]) == 1:
      self._phase_t[self._phase].append(now)
    self._phase = name
    self._phase_t[name] = [now]
    e = self._rapl.read()
    if e is not None:
      self._rapl_marks.append((name, now, e))

  def stop(self) -> None:
    if not self.enabled:
      return
    self.phase("end")
    self._stop.set()
    for proc in self._procs:
      try:
        proc.terminate()
        proc.wait(timeout=2.0)
      except Exception:
        try:
          proc.kill()
        except Exception:
          pass
    for t in self._threads:
      t.join(timeout=2.0)

  # -- samplers ---------------------------------------------------------------

  def _psutil_loop(self) -> None:
    ps, proc = self._psutil, self._process
    while not self._stop.wait(self.interval_s):
      try:
        cores = ps.cpu_percent(interval=None, percpu=True)
        vm = ps.virtual_memory()
        s: dict[str, Any] = {
          "phase": self._phase,
          "system_cpu_avg_percent": float(np.mean(cores)) if cores else 0.0,
          "system_cpu_peak_percent": float(np.max(cores)) if cores else 0.0,
          "system_ram_used_mb": float(vm.used) / (1024.0 ** 2),
          "process_cpu_percent": float(proc.cpu_percent(interval=None)),
          "process_rss_mb": float(proc.memory_info().rss) / (1024.0 ** 2),
          "process_threads": float(proc.num_threads()),
        }
        if self.device is not None and self.device.type == "cuda" and torch.cuda.is_available():
          idx = int(self.device.index or 0)
          s["cuda_allocated_mb"] = float(torch.cuda.memory_allocated(idx)) / (1024.0 ** 2)
          s["cuda_reserved_mb"] = float(torch.cuda.memory_reserved(idx)) / (1024.0 ** 2)
        self.samples.append(s)
      except Exception:
        pass

  def _on_tegrastats(self, line: str) -> None:
    parsed = parse_tegrastats_line(line)
    if parsed:
      parsed["phase"] = self._phase
      self.tegrastats_samples.append(parsed)

  def _on_nvsmi(self, line: str) -> None:
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 6:
      return
    keys = ("gpu_power_w", "gpu_util_percent", "gpu_mem_util_percent", "gpu_mem_used_mb", "gpu_temp_c", "gpu_sm_mhz")
    s: dict[str, Any] = {"phase": self._phase}
    for k, v in zip(keys, parts):
      f = _float_or_none(v)
      if f is not None:
        s[k] = f
    if len(s) > 1:
      self.nvsmi_samples.append(s)

  # -- summary ----------------------------------------------------------------

  @staticmethod
  def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = sorted({k for r in rows for k, v in r.items() if k != "phase" and isinstance(v, (int, float))})
    return {k: _mean_max([r[k] for r in rows if k in r]) for k in keys}

  def _phase_seconds(self, name: str) -> float | None:
    span = self._phase_t.get(name)
    if span and len(span) == 2:
      return span[1] - span[0]
    return None

  def rapl_watts(self) -> dict[str, float]:
    out: dict[str, float] = {}
    marks = self._rapl_marks
    for (name, t0, e0), (_n, t1, e1) in zip(marks, marks[1:]):
      de = e1 - e0
      if de < 0 and self._rapl.max_uj:
        de += self._rapl.max_uj
      if t1 > t0 and de >= 0:
        out[name] = (de / 1e6) / (t1 - t0)
    return out

  def summary(self) -> dict[str, Any]:
    ps = self.samples
    teg = self.tegrastats_samples
    col = lambda rows, k: _mean_max([r[k] for r in rows if k in r])  # noqa: E731
    phases = sorted({r["phase"] for r in ps + teg + self.nvsmi_samples})
    by_phase: dict[str, Any] = {}
    for ph in phases:
      entry: dict[str, Any] = {"seconds": self._phase_seconds(ph)}
      rows = [r for r in ps if r["phase"] == ph]
      if rows:
        entry["psutil"] = self._agg(rows)
      rows = [r for r in teg if r["phase"] == ph]
      if rows:
        entry["tegrastats"] = self._agg(rows)
      rows = [r for r in self.nvsmi_samples if r["phase"] == ph]
      if rows:
        entry["nvidia_smi"] = self._agg(rows)
      by_phase[ph] = entry
    out: dict[str, Any] = {
      "enabled": self.enabled,
      "sample_interval_ms": float(self.interval_s * 1000.0),
      "process_cpu_percent": col(ps, "process_cpu_percent"),
      "process_rss_mb": col(ps, "process_rss_mb"),
      "system_cpu_avg_percent": col(ps, "system_cpu_avg_percent"),
      "system_cpu_peak_percent": col(ps, "system_cpu_peak_percent"),
      "system_ram_used_mb": col(ps, "system_ram_used_mb"),
      "cuda_allocated_mb": col(ps, "cuda_allocated_mb"),
      "cuda_reserved_mb": col(ps, "cuda_reserved_mb"),
      "tegrastats_gr3d_util_percent": col(teg, "gr3d_util_percent"),
      "tegrastats_emc_util_percent": col(teg, "emc_util_percent"),
      "tegrastats_power_board_w": col(teg, "power_board_w"),
      "tegrastats_ram_used_mb": col(teg, "ram_used_mb"),
      "tegrastats_temp_max_c": col(teg, "temp_max_c"),
      "nvsmi_gpu_power_w": col(self.nvsmi_samples, "gpu_power_w"),
      "nvsmi_gpu_util_percent": col(self.nvsmi_samples, "gpu_util_percent"),
      "nvsmi_gpu_temp_c": col(self.nvsmi_samples, "gpu_temp_c"),
      "rapl_cpu_w_by_phase": self.rapl_watts() or None,
      "psutil_samples": float(len(ps)),
      "tegrastats_samples": float(len(teg)),
      "nvsmi_samples": float(len(self.nvsmi_samples)),
      "by_phase": by_phase,
    }
    if self.notes:
      out["notes"] = self.notes
    return out


# ---------------------------------------------------------------------------
# sustained load + energy
# ---------------------------------------------------------------------------


def sustained_run(
  fn: Callable[[], Any],
  *,
  device: torch.device,
  seconds: float,
  idle_seconds: float,
  monitor: SystemMonitor,
  precision: str = "fp32",
) -> dict[str, Any] | None:
  """Back-to-back inference for `seconds` (thermal/clock steady state, power, sustained FPS)."""
  if seconds <= 0:
    return None
  sync(device)
  if monitor.enabled and idle_seconds > 0:
    monitor.phase("idle")
    time.sleep(float(idle_seconds))
  monitor.phase("sustained")
  times: list[float] = []
  with inference_ctx(), autocast_ctx(device, precision):
    t_start = time.perf_counter()
    while time.perf_counter() - t_start < float(seconds):
      t0 = time.perf_counter()
      fn()
      sync(device)
      times.append((time.perf_counter() - t0) * 1000.0)
    wall = time.perf_counter() - t_start
  monitor.phase("post")
  n = len(times)
  first = times[: max(1, n // 10)]
  last = times[-max(1, n // 10) :]
  return {
    "seconds": wall,
    "idle_seconds": float(idle_seconds) if monitor.enabled else 0.0,
    "iterations": n,
    "throughput_fps": n / wall if wall > 0 else 0.0,
    "latency": latency_stats(times),
    "thermal_drift_pct": 100.0 * (float(np.mean(last)) / max(float(np.mean(first)), 1e-9) - 1.0),
    "note": "thermal_drift_pct = mean latency of last 10% vs first 10% of sustained run",
  }


def _phase_metric(mon: dict[str, Any], phase: str, src: str, key: str) -> float | None:
  entry = ((mon.get("by_phase") or {}).get(phase) or {}).get(src) or {}
  stat = entry.get(key)
  return float(stat["mean"]) if stat else None


def attach_energy(sustained: dict[str, Any] | None, mon: dict[str, Any]) -> None:
  """Power/energy per inference from phase-tagged monitor samples."""
  if not sustained:
    return
  sources = [
    ("tegrastats", "power_board_w", "jetson_board_VDD_IN"),
    ("nvidia_smi", "gpu_power_w", "nvidia_smi_gpu_only"),
  ]
  load = idle = None
  label = None
  for src, key, name in sources:
    load = _phase_metric(mon, "sustained", src, key)
    if load is not None:
      idle = _phase_metric(mon, "idle", src, key)
      label = name
      break
  rapl = mon.get("rapl_cpu_w_by_phase") or {}
  if load is None and "sustained" in rapl:
    load, idle, label = rapl.get("sustained"), rapl.get("idle"), "rapl_cpu_package"
  n = int(sustained.get("iterations") or 0)
  wall = float(sustained.get("seconds") or 0.0)
  per_inf_s = wall / n if n else None
  energy: dict[str, Any] = {"source": label, "power_w_load": load, "power_w_idle": idle}
  if load is not None and per_inf_s:
    energy["energy_mj_per_inference"] = load * per_inf_s * 1000.0
    energy["inferences_per_joule"] = 1.0 / (load * per_inf_s) if load > 0 else None
    if idle is not None:
      energy["dynamic_power_w"] = load - idle
      energy["dynamic_energy_mj_per_inference"] = (load - idle) * per_inf_s * 1000.0
  if label == "nvidia_smi_gpu_only" and "sustained" in rapl:
    energy["cpu_package_w_load"] = rapl.get("sustained")
  for src, key in (("psutil", "process_cpu_percent"), ("tegrastats", "gr3d_util_percent"), ("nvidia_smi", "gpu_util_percent")):
    v = _phase_metric(mon, "sustained", src, key)
    if v is not None:
      energy[f"sustained_{key}"] = v
  for src, key in (("tegrastats", "temp_max_c"), ("nvidia_smi", "gpu_temp_c")):
    entry = (((mon.get("by_phase") or {}).get("sustained") or {}).get(src) or {}).get(key)
    if entry:
      energy[f"sustained_{key}_max"] = float(entry["max"])
  if label is None:
    energy["note"] = "no power source (need tegrastats, nvidia-smi, or readable RAPL)"
  sustained["energy"] = energy


# ---------------------------------------------------------------------------
# cross-implementation summary
# ---------------------------------------------------------------------------


def build_summary(
  *,
  implementation: str,
  model_family: str,
  arch: str,
  mode: str,
  checkpoint: Path | str,
  device: torch.device,
  runtime: dict[str, Any],
  platform: dict[str, Any],
  input_desc: dict[str, Any],
  params: dict[str, int],
  weights: dict[str, float],
  compute: dict[str, Any],
  latency: dict[str, Any],
  sustained: dict[str, Any] | None = None,
  pipeline: dict[str, Any] | None = None,
  monitor: dict[str, Any] | None = None,
  training: dict[str, Any] | None = None,
) -> dict[str, Any]:
  mon = monitor or {}
  cuda = latency.get("cuda_memory") or {}
  energy = (sustained or {}).get("energy") or {}
  rss = mon.get("process_rss_mb") or {}
  return {
    "schema_version": SCHEMA_VERSION,
    "implementation": implementation,
    "model_family": model_family,
    "arch": arch,
    "mode": mode,
    "checkpoint": str(checkpoint),
    "device": str(device),
    "gpu_name": platform.get("gpu_name"),
    "hostname": platform.get("hostname"),
    "jetson_model": platform.get("jetson_model"),
    "nvpmodel": platform.get("nvpmodel"),
    "torch": platform.get("torch"),
    "precision": runtime.get("precision"),
    "torch_threads": runtime.get("torch_threads"),
    "batch": input_desc.get("batch", 1),
    "window": input_desc.get("window"),
    "inputs": input_desc.get("streams"),
    "params_total": int(params["total"]),
    "params_m": params["total"] / 1e6,
    "weights_mb": float(weights["mb"]),
    "weights_fp16_mb_est": float(weights.get("fp16_mb_est", weights["mb"] / 2)),
    "checkpoint_mb": file_mb(checkpoint),
    "mmacs": float(compute.get("total_mops", 0.0) or 0.0),
    "gflops": float(compute.get("total_gflops", 0.0) or 0.0),
    "latency_ms_mean": latency.get("latency_ms_mean"),
    "latency_ms_std": latency.get("latency_ms_std"),
    "latency_ms_p50": latency.get("latency_ms_p50"),
    "latency_ms_p95": latency.get("latency_ms_p95"),
    "latency_ms_p99": latency.get("latency_ms_p99"),
    "latency_ms_ci95": latency.get("latency_ms_ci95"),
    "throughput_fps": latency.get("throughput_fps"),
    "achieved_gflops_per_s": (
      float(compute.get("total_gflops", 0.0) or 0.0) / (latency["latency_ms_mean"] / 1000.0)
      if latency.get("latency_ms_mean")
      else None
    ),
    "cuda_peak_allocated_mb": cuda.get("peak_allocated_mb"),
    "cuda_peak_reserved_mb": cuda.get("peak_reserved_mb"),
    "process_rss_peak_mb": rss.get("max"),
    "sustained_fps": (sustained or {}).get("throughput_fps"),
    "sustained_latency_ms_p99": ((sustained or {}).get("latency") or {}).get("latency_ms_p99"),
    "thermal_drift_pct": (sustained or {}).get("thermal_drift_pct"),
    "power_source": energy.get("source"),
    "power_w_load": energy.get("power_w_load"),
    "power_w_idle": energy.get("power_w_idle"),
    "energy_mj_per_inference": energy.get("energy_mj_per_inference"),
    "dynamic_energy_mj_per_inference": energy.get("dynamic_energy_mj_per_inference"),
    "sustained_process_cpu_percent": energy.get("sustained_process_cpu_percent"),
    "sustained_gpu_util_percent": energy.get("sustained_gr3d_util_percent", energy.get("sustained_gpu_util_percent")),
    "sustained_temp_max_c": energy.get("sustained_temp_max_c_max", energy.get("sustained_gpu_temp_c_max")),
    "pipeline_step_ms": (pipeline or {}).get("step_compute_ms"),
    "pipeline_fps_bound": (pipeline or {}).get("compute_bound_fps"),
    "best_val_acc": (training or {}).get("best_val_acc"),
    "best_epoch": (training or {}).get("best_epoch"),
  }


def format_extras(report: dict[str, Any]) -> list[str]:
  """Text lines for training / pipeline / sustained+energy (shared by all CLIs and GUIs)."""
  lines: list[str] = []
  rt = report.get("runtime") or {}
  if rt:
    lines.append(
      f"runtime     precision={rt.get('precision')}  threads={rt.get('torch_threads')}  "
      f"cudnn_benchmark={rt.get('cudnn_benchmark')}"
    )
  tr = report.get("training") or {}
  if tr.get("best_val_acc") is not None:
    lines.append(f"train       best val_acc={tr['best_val_acc']:.4f} @ epoch {tr.get('best_epoch')} / {tr.get('epochs')}")
  pipe = report.get("pipeline") or {}
  if pipe:
    lines.append("- pipeline (synthetic compute per new frame) -")
    for k, v in (pipe.get("per_step_ms") or {}).items():
      lines.append(f"  {k:22s} {v:9.3f} ms")
    lines.append(
      f"  {'step total':22s} {pipe.get('step_compute_ms', 0):9.3f} ms  -> {pipe.get('compute_bound_fps') or 0:.1f} FPS bound"
    )
    for k, v in (pipe.get("errors") or {}).items():
      lines.append(f"  {k} skipped: {v}")
  sus = report.get("sustained") or {}
  if sus:
    en = sus.get("energy") or {}
    lat = sus.get("latency") or {}
    lines.append("- sustained -")
    lines.append(
      f"  {sus.get('seconds', 0):.1f} s  {sus.get('iterations')} it  fps={sus.get('throughput_fps', 0):.1f}  "
      f"p99={lat.get('latency_ms_p99', 0):.2f} ms  drift={sus.get('thermal_drift_pct', 0):+.1f}%"
    )
    if en.get("power_w_load") is not None:
      lines.append(
        f"  power {en['power_w_load']:.2f} W (idle {en.get('power_w_idle') or 0:.2f} W)  "
        f"{en.get('energy_mj_per_inference', 0):.2f} mJ/inf  "
        f"dynamic {en.get('dynamic_energy_mj_per_inference') or 0:.2f} mJ/inf  [{en.get('source')}]"
      )
    elif en.get("note"):
      lines.append(f"  {en['note']}")
    for key in ("sustained_temp_max_c_max", "sustained_gpu_temp_c_max"):
      if en.get(key) is not None:
        lines.append(f"  temp max {en[key]:.1f} C")
  return lines


def pipeline_totals(stages: dict[str, dict[str, float]], counts: dict[str, int], model_ms: float | None) -> dict[str, Any]:
  """Per new sensor frame: sum(stage_mean * count) + model forward."""
  parts: dict[str, float] = {}
  for key, n in counts.items():
    st = stages.get(key) or {}
    if st.get("mean_ms") is not None:
      parts[key] = float(st["mean_ms"]) * int(n)
  if model_ms is not None:
    parts["model_forward_ms"] = float(model_ms)
  total = float(sum(parts.values()))
  return {
    "stages": stages,
    "per_step_ms": parts,
    "step_compute_ms": total,
    "compute_bound_fps": 1000.0 / total if total > 0 else None,
    "note": (
      "Synthetic, compute only: DSP/preproc/window-assembly/forward per new frame. "
      "Excludes sensor capture wait (radar frame period, camera exposure) — use --live for that."
    ),
  }
