"""Infineon data-set generation jobs: the tools/ifx_clips command line from a set of options (no Qt), shared by the GUI
dialog (gui/dataset_dialog.py) and scripts, so the GUI and the command line always produce the same data.

    from discosim.tools.ifx_jobs import Options, shard_args, command_line, estimate
"""
from __future__ import annotations
import sys
from dataclasses import dataclass, field, asdict

CLASSES = ["Push", "SwipeLeft", "SwipeRight", "SwipeUp", "SwipeDown", "Background"]
MODALITIES = ["rgb", "depth", "thermal"]
# measured on the 2026-11-23 proof-of-concept set (radar only, radar1 raw IF float16, maps float16): MB per take and clock
MB_MAPS = {"sync": 0.75, "async": 1.2}          # radar1 + radar2 range-Doppler (+ radar2_stream, timestamps in async)
MB_RAW_PER_RADAR = 1.4                           # one radar's raw IF, float16 (float32: x2)
MB_CAMERA = {"rgb": 9.0, "depth": 6.0, "thermal": 2.5}   # rough, compressed, 100 frames (scene dependent)


@dataclass
class Options:
    out: str = "outputs/ifx/sim"
    classes: list = field(default_factory=lambda: CLASSES[:5])
    characters: str = "all"                     # "all" or comma list
    reps: int = 3
    clocks: list = field(default_factory=lambda: ["sync", "async"])
    modalities: list = field(default_factory=list)          # [] = radar only
    raw_reps: str = "all"                       # "all", "" (none) or "0,1"
    raw_radars: list = field(default_factory=lambda: ["radar1"])
    raw_clocks: list = field(default_factory=lambda: ["sync", "async"])
    raw_dtype: str = "float16"
    map_dtype: str = "float16"
    seed0: int = 0
    shards: int = 1                             # parallel processes (each takes every n-th take)
    prefix: str = ""

    def to_dict(self): return asdict(self)


def base_args(o: Options) -> list[str]:
    a = ["--out", o.out, "--reps", str(int(o.reps)), "--classes", ",".join(o.classes), "--characters", o.characters or "all",
         "--modalities", ",".join(o.modalities) if o.modalities else "none", "--clocks", ",".join(o.clocks),
         "--raw-reps", o.raw_reps.strip() or "none", "--raw-radars", ",".join(o.raw_radars) or "radar1",
         "--raw-clocks", ",".join(c for c in o.raw_clocks if c in o.clocks) or "sync",
         "--raw-dtype", o.raw_dtype, "--map-dtype", o.map_dtype, "--seed0", str(int(o.seed0))]
    if o.prefix: a += ["--prefix", o.prefix]
    return a


def shard_args(o: Options) -> list[list[str]]:
    """one argument list per parallel process (python -m discosim.tools.ifx_clips <args>)"""
    n = max(1, int(o.shards)); b = base_args(o)
    return [b + ["--shard", f"{i}/{n}"] for i in range(n)]


def _ps_quote(s: str) -> str:
    return '""' if s == "" else (f'"{s}"' if any(ch in s for ch in ' ;,&()') else s)


def command_line(o: Options, shell: str = "powershell") -> str:
    """what the GUI runs, as text to copy (PowerShell: one loop over the shards; bash: background jobs)"""
    b = [_ps_quote(x) for x in base_args(o)]
    if shell == "powershell":                  # shards one after the other (the GUI runs them in parallel)
        body = "python -m discosim.tools.ifx_clips " + " ".join(b)
        n = max(1, int(o.shards))
        return body if n == 1 else f'foreach ($i in 0..{n - 1}) {{ {body} --shard "$i/{n}" }}'
    q = lambda s: "''" if s == "" else (f"'{s}'" if any(ch in s for ch in " ;&()") else s)
    body = "python -m discosim.tools.ifx_clips " + " ".join(q(x) for x in base_args(o))
    n = max(1, int(o.shards))
    return body if n == 1 else f"for i in $(seq 0 {n - 1}); do {body} --shard $i/{n} & done; wait"


def n_takes(o: Options, n_chars: int) -> int:
    return len(o.classes) * max(0, n_chars) * max(0, int(o.reps))


def estimate(o: Options, n_chars: int) -> dict:
    """takes, files and a rough size (MB) - radar part from the measured proof-of-concept set, cameras rough"""
    t = n_takes(o, n_chars)
    raw_share = 1.0 if o.raw_reps.strip() == "all" else (0.0 if not o.raw_reps.strip() else
                                                          len([r for r in o.raw_reps.split(",") if r.strip()]) / max(1, int(o.reps)))
    per = 0.0
    for ck in o.clocks:
        per += MB_MAPS.get(ck, 1.0)
        if ck in o.raw_clocks: per += raw_share * MB_RAW_PER_RADAR * len(o.raw_radars) * (2 if o.raw_dtype == "float32" else 1)
        per += sum(MB_CAMERA.get(m, 5.0) for m in o.modalities)
    if o.map_dtype == "float32": per *= 1.3
    return {"takes": t, "files": t * len(o.clocks), "mb": t * per, "mb_per_take": per}


def python() -> str:
    return sys.executable
