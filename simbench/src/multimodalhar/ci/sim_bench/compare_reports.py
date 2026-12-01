"""Side-by-side table of several sim bench reports:  python ci/sim_bench/compare_reports.py sim_bench_out/*/latest/report.json"""
import json, sys
from pathlib import Path


def dig(d, p):
    for k in p.split("."):
        d = d.get(k) if isinstance(d, dict) else None
    return d


ROWS = [("status", "status"), ("checkpoint", "model.checkpoint"), ("audio", "model.audio"), ("camera rendered", "camera.rendered"),
        ("activity acc steady", "har.activity_acc_steady"), ("presence acc steady", "har.presence_acc_steady"),
        ("walking: activity / presence", ("har.per_class.walking.activity_acc", "har.per_class.walking.presence_acc")),
        ("still: activity / presence", ("har.per_class.still.activity_acc", "har.per_class.still.presence_acc")),
        ("empty: activity / presence", ("har.per_class.empty.activity_acc", "har.per_class.empty.presence_acc")),
        ("detect mean walking / still / empty", ("har.per_class.walking.detect_mean", "har.per_class.still.detect_mean", "har.per_class.empty.detect_mean")),
        ("reliance camera / radar / audio", ("model_loop.reliance_mean.camera", "model_loop.reliance_mean.radar", "model_loop.reliance_mean.audio")),
        ("inference p50 / p95 ms", ("model_loop.latency_ms.p50", "model_loop.latency_ms.p95")), ("sim RTF", "sim_profile.rtf_sim_only")]


def main(paths):
    reps = [(Path(p), json.loads(Path(p).read_text())) for p in paths]
    head = "| | " + " | ".join(p.parent.parent.name for p, _ in reps) + " |"
    lines = [head, "|---" * (len(reps) + 1) + "|"]
    for name, key in ROWS:
        cells = []
        for _, r in reps:
            v = " / ".join(str(dig(r, k)) for k in key) if isinstance(key, tuple) else str(dig(r, key))
            cells.append(Path(v).parent.name if name == "checkpoint" and v != "None" else v)
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    out = "\n".join(lines)
    print(out)
    return out


if __name__ == "__main__":
    txt = main(sys.argv[1:])
    if len(sys.argv) > 1:
        Path(sys.argv[1]).parents[2].joinpath("compare.md").write_text(txt + "\n")
