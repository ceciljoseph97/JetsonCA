"""Resumable gesture-clip batch: seeds x characters in parallel lanes (one gesture_clips process per seed).

    python -m discosim.tools.gesture_batch --out <root> --plan "dad_bod:0-9" --lanes 4 \
        -- --reps 25 --idle 25 --modalities all
    python -m discosim.tools.gesture_batch --out <root> --characters rocketbox --seeds-per 3 --first-seed 20 --lanes 4 -- ...
    add --dry-run to see the plan and what is already done.

Each seed goes to <root>/seedNN (same layout as before); finished seeds (manifest.json with the full count) are skipped,
half-written ones are redone (same seed -> same file names, overwritten). A seed folder made with another character is
never touched. Logs: <root>/logs/seedNN.log. Everything after `--` goes to discosim.tools.gesture_clips unchanged.
"""
from __future__ import annotations
import argparse, json, subprocess, sys, time, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from discosim import ROOT


def parse_plan(plan):
    """'a:0-9,b:10-12,c:15' -> [(seed, name)]"""
    out = []
    for part in [p for p in plan.split(",") if p.strip()]:
        name, rng = part.strip().rsplit(":", 1)
        if "-" in rng: a, b = map(int, rng.split("-")); out += [(s, name) for s in range(a, b + 1)]
        else: out.append((int(rng), name))
    return out


def expected(passthrough):
    ap = argparse.ArgumentParser(add_help=False); ap.add_argument("--classes", default="Push,Pull,Hold")
    ap.add_argument("--reps", type=int, default=5); ap.add_argument("--idle", type=int, default=0)
    a, _ = ap.parse_known_args(passthrough)
    return a.reps * len([c for c in a.classes.split(",") if c]) + a.idle


def status(folder, name, n_exp):
    """-> 'done' | 'partial' | 'new' | 'other:<character>'"""
    folder = Path(folder)
    if not folder.exists() or not any(folder.rglob("*.npz")): return "new"
    first = next(iter(sorted(folder.rglob("*.npz"))))
    try:
        import numpy as np
        ch = json.loads(str(np.load(first, allow_pickle=True)["meta"])).get("character", "")
    except Exception: ch = ""
    from discosim.avatar import characters
    if ch and characters.name_of(ch.replace("\\", "/")) != name: return f"other:{characters.name_of(ch.replace(chr(92), '/'))}"
    man = folder / "manifest.json"
    if man.exists():
        mf = json.loads(man.read_text())
        if sum(mf.values()) >= n_exp and all(len(list((folder / c).glob("*.npz"))) >= k for c, k in mf.items()): return "done"
    return "partial"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    passthrough = argv[argv.index("--") + 1:] if "--" in argv else []; argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="root folder: seeds go to <out>/seedNN")
    ap.add_argument("--plan", default="", help="'name:first-last,...' character per seed range")
    ap.add_argument("--characters", default="", help="comma list, or 'rocketbox' = every rb_* character (with --seeds-per)")
    ap.add_argument("--seeds-per", type=int, default=3); ap.add_argument("--first-seed", type=int, default=20)
    ap.add_argument("--lanes", type=int, default=4, help="parallel gesture_clips processes")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    from discosim.avatar import characters
    jobs = parse_plan(a.plan)
    if a.characters:
        names = [c["name"] for c in characters.available() if c["kind"] == "rocketbox"] if a.characters == "rocketbox" else a.characters.split(",")
        s = a.first_seed
        for n in names:
            jobs += [(s + k, n) for k in range(a.seeds_per)]; s += a.seeds_per
    if not jobs: raise SystemExit("nothing to do: give --plan and / or --characters")
    known = {c["name"] for c in characters.available(include_hidden=True)}
    bad = sorted({n for _, n in jobs if n not in known})
    if bad: raise SystemExit(f"unknown character(s) {bad}; have {sorted(known)}")
    seeds = [s for s, _ in jobs]
    if len(set(seeds)) != len(seeds): raise SystemExit("a seed appears twice in the plan")
    root = Path(a.out); n_exp = expected(passthrough)
    todo = []
    print(f"{len(jobs)} seeds, {n_exp} clips each, lanes {a.lanes}; gesture_clips args: {' '.join(passthrough) or '(defaults)'}")
    for s, n in sorted(jobs):
        st = status(root / f"seed{s:02d}", n, n_exp)
        print(f"  seed{s:02d}  {n:24s} {st}")
        if st in ("new", "partial"): todo.append((s, n))
    print(f"to run: {len(todo)}  (done {sum(1 for s, n in jobs if (s, n) not in todo)} / skipped other-character folders shown above)")
    if a.dry_run or not todo: return
    (root / "logs").mkdir(parents=True, exist_ok=True); lock = threading.Lock(); t0 = time.time(); done = []

    def run(job):
        s, n = job; log = root / "logs" / f"seed{s:02d}.log"
        cmd = [sys.executable, "-m", "discosim.tools.gesture_clips", "--seed", str(s), "--character", n,
               "--out", str(root / f"seed{s:02d}"), *passthrough]
        with lock: print(f"[{time.strftime('%H:%M:%S')}] start seed{s:02d} {n}", flush=True)
        ts = time.time()
        with open(log, "w", encoding="utf-8") as f:
            f.write(" ".join(cmd) + "\n\n"); f.flush()
            rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        st = status(root / f"seed{s:02d}", n, n_exp) if rc == 0 else "FAILED"
        with lock:
            done.append(st == "done")
            print(f"[{time.strftime('%H:%M:%S')}] seed{s:02d} {n}: {st if rc == 0 else f'FAILED (exit {rc}), see {log}'} "
                  f"in {(time.time() - ts) / 60:.0f} min  [{len(done)}/{len(todo)}, {(time.time() - t0) / 60:.0f} min total]", flush=True)

    with ThreadPoolExecutor(a.lanes) as ex: list(ex.map(run, todo))
    print(f"finished: {sum(done)}/{len(todo)} seeds complete in {(time.time() - t0) / 60:.0f} min")
    sys.exit(0 if all(done) else 1)


if __name__ == "__main__":
    main()
