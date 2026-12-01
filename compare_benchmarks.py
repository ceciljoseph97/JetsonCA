#!/usr/bin/env python3
"""Compare benchmark JSONs from all 4 implementations side by side.

Inputs are benchmark.py / gestureEdge/benchmark.py outputs (new schema via report["summary"],
legacy reports are derived from profiles[]). Optional LABEL=path; otherwise label = implementation.

  python compare_benchmarks.py \
    PC-MM=artifacts/bench_pc_mm.json PC-GE=artifacts/bench_pc_ge.json \
    JET-MM=../JetsonCA/artifacts/bench_jet_mm.json JET-GE=../JetsonCA/artifacts/bench_jet_ge.json \
    --baseline PC-MM --md artifacts/compare.md --csv artifacts/compare.csv

  python compare_benchmarks.py "artifacts/bench_*.json" --mode both
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from pathlib import Path
from typing import Any

try:
  from bench_core import EDGE_KPI_TARGETS
except Exception:
  EDGE_KPI_TARGETS = {
    "latency_ms_mean_max": 100.0,
    "latency_ms_p95_max": 150.0,
    "throughput_fps_min": 8.0,
    "weights_mb_max": 32.0,
    "params_max": 5_000_000,
    "gflops_max": 15.0,
  }

# key, header, format, better ("low" | "high" | None)
COLUMNS: list[tuple[str, str, str, str | None]] = [
  ("label", "impl", "s", None),
  ("device_name", "device", "s", None),
  ("precision", "prec", "s", None),
  ("mode", "mode", "s", None),
  ("window", "T", "d", None),
  ("params_m", "params M", ".3f", "low"),
  ("weights_mb", "weights MB", ".2f", "low"),
  ("gflops", "GFLOPs/inf", ".3f", "low"),
  ("latency_ms_mean", "lat mean ms", ".2f", "low"),
  ("latency_ms_p50", "p50 ms", ".2f", "low"),
  ("latency_ms_p95", "p95 ms", ".2f", "low"),
  ("latency_ms_p99", "p99 ms", ".2f", "low"),
  ("throughput_fps", "FPS", ".1f", "high"),
  ("sustained_fps", "sust FPS", ".1f", "high"),
  ("thermal_drift_pct", "drift %", "+.1f", "low"),
  ("pipeline_step_ms", "pipe ms/frame", ".2f", "low"),
  ("achieved_gflops_per_s", "GFLOP/s", ".1f", "high"),
  ("cuda_peak_allocated_mb", "CUDA peak MB", ".1f", "low"),
  ("process_rss_peak_mb", "RSS peak MB", ".0f", "low"),
  ("power_w_load", "power W", ".2f", "low"),
  ("energy_mj_per_inference", "mJ/inf", ".2f", "low"),
  ("dynamic_energy_mj_per_inference", "dyn mJ/inf", ".2f", "low"),
  ("best_val_acc", "val acc", ".4f", "high"),
  ("kpi", "edge KPI", "s", None),
]

RATIO_KEYS = (
  ("latency_ms_mean", "latency"),
  ("latency_ms_p99", "p99"),
  ("gflops", "GFLOPs"),
  ("weights_mb", "weights"),
  ("energy_mj_per_inference", "energy/inf"),
  ("pipeline_step_ms", "pipeline"),
)

MODE_ALIASES = {"both": ("both", "live_both"), "radar_only": ("radar_only", "radar1_only")}


def _num(v: Any) -> float | None:
  try:
    f = float(v)
  except (TypeError, ValueError):
    return None
  return f if math.isfinite(f) else None


def legacy_summary(report: dict[str, Any], mode: str | None) -> dict[str, Any]:
  profiles = report.get("profiles") or [{}]
  prof = next((p for p in profiles if mode and p.get("mode") in MODE_ALIASES.get(mode, (mode,))), profiles[0])
  lat = prof.get("latency") or {}
  comp = prof.get("compute") or {}
  plat = report.get("platform") or {}
  wm = report.get("weight_memory") or {}
  mon = report.get("system_monitor") or {}
  cuda = lat.get("cuda_memory") or prof.get("cuda_memory") or {}
  mean = _num(lat.get("latency_ms_mean"))
  gflops = _num(comp.get("total_gflops")) or 0.0
  return {
    "implementation": report.get("implementation") or report.get("model") or "multimodal",
    "mode": prof.get("mode"),
    "device": report.get("device"),
    "gpu_name": plat.get("gpu_name"),
    "hostname": plat.get("hostname"),
    "precision": "fp32",
    "window": (prof.get("input") or {}).get("window"),
    "params_total": (report.get("parameters") or {}).get("total"),
    "params_m": ((report.get("parameters") or {}).get("total") or 0) / 1e6,
    "weights_mb": wm.get("mb"),
    "gflops": gflops or None,
    "mmacs": _num(comp.get("total_mops")),
    "latency_ms_mean": mean,
    "latency_ms_p50": _num(lat.get("latency_ms_p50")),
    "latency_ms_p95": _num(lat.get("latency_ms_p95")),
    "latency_ms_p99": _num(lat.get("latency_ms_p99")),
    "throughput_fps": _num(lat.get("throughput_fps")),
    "achieved_gflops_per_s": gflops / (mean / 1000.0) if (mean and gflops) else None,
    "cuda_peak_allocated_mb": cuda.get("peak_allocated_mb"),
    "process_rss_peak_mb": (mon.get("process_rss_mb") or {}).get("max"),
    "legacy": True,
  }


def load_row(label: str | None, path: Path, mode: str | None) -> dict[str, Any]:
  report = json.loads(path.read_text(encoding="utf-8"))
  by_mode = report.get("summary_by_mode") or {}
  row = None
  if mode:
    for m in MODE_ALIASES.get(mode, (mode,)):
      if m in by_mode:
        row = dict(by_mode[m])
        break
  if row is None:
    row = dict(report["summary"]) if report.get("summary") else legacy_summary(report, mode)
  row["label"] = label or row.get("implementation") or path.stem
  row["file"] = str(path)
  row["source"] = report.get("benchmark_source", "synthetic")
  dev = str(row.get("device") or "")
  row["device_name"] = f"{row.get('gpu_name') or 'cpu'}" if dev.startswith("cuda") else f"cpu@{row.get('hostname') or '?'}"
  row["kpi"] = kpi_string(row)
  return row


def kpi_checks(row: dict[str, Any]) -> dict[str, bool | None]:
  t = EDGE_KPI_TARGETS

  def lt(k, lim):
    v = _num(row.get(k))
    return None if v is None else v < lim

  fps = _num(row.get("throughput_fps"))
  return {
    "lat_mean": lt("latency_ms_mean", t["latency_ms_mean_max"]),
    "lat_p95": lt("latency_ms_p95", t["latency_ms_p95_max"]),
    "fps": None if fps is None else fps >= t["throughput_fps_min"],
    "weights": lt("weights_mb", t["weights_mb_max"]),
    "params": lt("params_total", t["params_max"]),
    "gflops": lt("gflops", t["gflops_max"]),
  }


def kpi_string(row: dict[str, Any]) -> str:
  checks = kpi_checks(row)
  known = [v for v in checks.values() if v is not None]
  failed = [k for k, v in checks.items() if v is False]
  return f"{sum(known)}/{len(known)}" + (f" ({','.join(failed)})" if failed else "")


def fmt(v: Any, spec: str) -> str:
  if v is None or v == "":
    return "-"
  if spec == "s":
    return str(v)
  if spec == "d":
    try:
      return str(int(v))
    except (TypeError, ValueError):
      return str(v)
  f = _num(v)
  return "-" if f is None else format(f, spec)


def best_marks(rows: list[dict[str, Any]]) -> dict[str, set[int]]:
  marks: dict[str, set[int]] = {}
  for key, _h, _f, better in COLUMNS:
    if better is None:
      continue
    vals = [(i, _num(r.get(key))) for i, r in enumerate(rows)]
    vals = [(i, v) for i, v in vals if v is not None]
    if len(vals) < 2:
      continue
    target = min(v for _, v in vals) if better == "low" else max(v for _, v in vals)
    marks[key] = {i for i, v in vals if v == target}
  return marks


def markdown_table(rows: list[dict[str, Any]], cols: list[tuple[str, str, str, str | None]]) -> str:
  marks = best_marks(rows)
  head = "| " + " | ".join(h for _, h, _, _ in cols) + " |"
  sep = "|" + "|".join("---" if f == "s" else "---:" for _, _, f, _ in cols) + "|"
  body = []
  for i, r in enumerate(rows):
    cells = []
    for key, _h, spec, _b in cols:
      text = fmt(r.get(key), spec)
      if i in marks.get(key, set()):
        text = f"**{text}**"
      cells.append(text)
    body.append("| " + " | ".join(cells) + " |")
  return "\n".join([head, sep, *body])


def ratio_table(rows: list[dict[str, Any]], baseline: dict[str, Any]) -> str:
  head = "| impl | " + " | ".join(f"{name} x" for _, name in RATIO_KEYS) + " |"
  sep = "|---|" + "|".join("---:" for _ in RATIO_KEYS) + "|"
  body = []
  for r in rows:
    cells = []
    for key, _name in RATIO_KEYS:
      a, b = _num(r.get(key)), _num(baseline.get(key))
      cells.append("-" if (a is None or not b) else f"{a / b:.2f}")
    body.append(f"| {r['label']} | " + " | ".join(cells) + " |")
  return "\n".join([head, sep, *body])


def drop_empty(rows: list[dict[str, Any]]) -> list[tuple[str, str, str, str | None]]:
  return [c for c in COLUMNS if any(r.get(c[0]) not in (None, "") for r in rows)]


def parse_inputs(items: list[str]) -> list[tuple[str | None, Path]]:
  out: list[tuple[str | None, Path]] = []
  for item in items:
    label, _, rest = item.partition("=")
    if rest and not Path(item).exists():
      paths, lab = [rest], label
    else:
      paths, lab = [item], None
    for pat in paths:
      hits = sorted(glob.glob(pat)) or [pat]
      for h in hits:
        out.append((lab if len(hits) == 1 else None, Path(h)))
  return out


def main():
  ap = argparse.ArgumentParser(description="Compare AI-DISCO benchmark JSONs")
  ap.add_argument("inputs", nargs="+", help="LABEL=path.json, path.json, or glob")
  ap.add_argument("--mode", default="both", help="Mode row to compare (both / radar_only / camera_only ...)")
  ap.add_argument("--baseline", default=None, help="Label for ratio table (default: first input)")
  ap.add_argument("--md", type=Path, default=None, help="Write markdown")
  ap.add_argument("--csv", type=Path, default=None, help="Write CSV (all summary fields)")
  ap.add_argument("--json", type=Path, default=None, help="Write merged rows JSON")
  args = ap.parse_args()

  rows = [load_row(label, path, args.mode) for label, path in parse_inputs(args.inputs)]
  if not rows:
    raise SystemExit("no inputs")
  cols = drop_empty(rows)
  base = next((r for r in rows if r["label"] == args.baseline), rows[0])

  parts = [
    f"## Benchmark comparison (mode={args.mode}; bold = best)",
    "",
    markdown_table(rows, cols),
    "",
    f"## Ratios vs `{base['label']}` (<1 = lower than baseline)",
    "",
    ratio_table(rows, base),
    "",
    "Edge KPI: " + ", ".join(f"{k}={v:g}" for k, v in EDGE_KPI_TARGETS.items()),
  ]
  legacy = [r["label"] for r in rows if r.get("legacy")]
  if legacy:
    parts.append(f"Legacy reports (no sustained/energy/pipeline, fp32 assumed): {', '.join(legacy)}")
  live = [r["label"] for r in rows if r.get("source") == "live"]
  if live:
    parts.append(f"Live-sensor reports (latency still model-forward only): {', '.join(live)}")
  text = "\n".join(parts)
  print(text)

  if args.md:
    args.md.parent.mkdir(parents=True, exist_ok=True)
    args.md.write_text(text + "\n", encoding="utf-8")
  if args.csv:
    keys = sorted({k for r in rows for k in r})
    lead = [c[0] for c in COLUMNS if c[0] in keys]
    fields = lead + [k for k in keys if k not in lead]
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="", encoding="utf-8") as fh:
      w = csv.DictWriter(fh, fieldnames=fields)
      w.writeheader()
      for r in rows:
        w.writerow({k: r.get(k) for k in fields})
  if args.json:
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
  main()
