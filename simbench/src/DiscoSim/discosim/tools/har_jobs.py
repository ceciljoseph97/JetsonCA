"""Simulated HAR data-set jobs: the tools/har_clips command line from a set of options (no Qt), shared by the GUI dialog
(gui/har_dialog.py) and scripts, so the GUI and the command line always produce the same data.

    from discosim.tools.har_jobs import Options, shard_args, check_args, command_line, estimate
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict

ACTIVITIES = ["walk_slow", "walk_fast", "sit_floor", "stand_up", "wave", "exercise", "stand_idle"]
MODALITIES = ["rgb", "depth", "thermal"]
SCENES = ["raum241", "lab_room", "har_room_a", "har_room_b"]  # tools/har_clips.SCENES
RADAR_PRESETS = ["", "bgt60tr13c_safe", "bgt60tr13c_balanced", "bgt60tr13c_live_20hz"]      # "" = the scene config's radars
MB_FRAME = {"rgb": 0.15, "depth": 0.10, "thermal": 0.04}     # per optical frame, uncompressed npy (224 / 224 / 160 px)
MB_RADAR_PER_TAKE = 1.5                                       # 2 radars, rd32 + full rd + raw IF at 3-5 Hz, 12 s


@dataclass
class Options:
    out: str = "outputs/har_sim"
    activities: list = field(default_factory=lambda: list(ACTIVITIES))
    characters: str = "all"
    reps: int = 2
    clocks: list = field(default_factory=lambda: ["sync", "async"])
    modalities: list = field(default_factory=lambda: list(MODALITIES))
    duration: float = 12.0
    camera_fps: float = 6.0
    radar_preset: str = ""
    seed0: int = 0
    shards: int = 1
    hdf5: bool = False
    bundle: bool = True
    scenes: list = field(default_factory=lambda: list(SCENES[:2]))
    vary: bool = True
    rig_jitter: float = 1.0
    occluder_p: float = 0.35

    def to_dict(self): return asdict(self)


def base_args(o: Options) -> list[str]:
    a = ["--out", o.out, "--reps", str(int(o.reps)), "--activities", ",".join(o.activities), "--characters", o.characters or "all",
         "--modalities", ",".join(o.modalities) if o.modalities else "none", "--clocks", ",".join(o.clocks),
         "--duration", f"{float(o.duration):g}", "--camera-fps", f"{float(o.camera_fps):g}", "--seed0", str(int(o.seed0))]
    a += ["--scenes", ",".join(o.scenes or SCENES)]
    a += ["--rig-jitter", f"{float(o.rig_jitter):g}", "--occluder-p", f"{float(o.occluder_p):g}"] if o.vary else ["--no-vary"]
    if o.radar_preset: a += ["--radar-preset", o.radar_preset]
    if o.hdf5: a += ["--hdf5"]
    if not o.bundle: a += ["--no-bundle"]
    return a


def shard_args(o: Options) -> list[list[str]]:
    n = max(1, int(o.shards)); b = base_args(o)
    return [b + ["--shard", f"{i}/{n}"] for i in range(n)] if n > 1 else [b]


def check_args(o: Options) -> list[str]:
    """the verification run (motions of 2 male + 2 female characters, sheets + numbers, no data)"""
    return [a for a in base_args(o) if a not in ("--hdf5", "--no-bundle")] + ["--check"]


def _ps_quote(s: str) -> str:
    return '""' if s == "" else (f'"{s}"' if any(ch in s for ch in ' ;,&()') else s)


def command_line(o: Options, check: bool = False) -> str:
    """PowerShell text of what the GUI runs (shards one after the other; the GUI runs them in parallel)"""
    body = "python -m discosim.tools.har_clips " + " ".join(_ps_quote(x) for x in (check_args(o) if check else base_args(o)))
    n = max(1, int(o.shards))
    return body if n == 1 or check else f'foreach ($i in 0..{n - 1}) {{ {body} --shard "$i/{n}" }}'


def n_takes(o: Options, n_chars: int) -> int:
    return len(o.activities) * max(0, n_chars) * max(0, int(o.reps))


def estimate(o: Options, n_chars: int) -> dict:
    t = n_takes(o, n_chars); frames = float(o.duration) * float(o.camera_fps)
    per = len(o.clocks) * (MB_RADAR_PER_TAKE + frames * sum(MB_FRAME.get(m, 0.1) for m in o.modalities)) * (1.6 if o.bundle else 1.0) * (1.9 if o.hdf5 else 1.0)
    return {"takes": t, "files": t * len(o.clocks), "mb": t * per, "mb_per_take": per}
