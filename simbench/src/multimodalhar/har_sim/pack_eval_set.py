"""Build the CI evaluation set(s) of the simulated-HAR model once, on a PC that has the data, and upload them to this
project's GitLab package registry (the CI job fetches them; no GitHub Actions or DiscoSim release needed).

Simulated set = the checkpoint's held-out people in the room it never trained on (model_card.json eval_set), both clocks:
    python har_sim/pack_eval_set.py sim --from <AI-DISCO/5_data/HAR/Simulated/har_sim_v3>     # exact: the clips of the reference
    python har_sim/pack_eval_set.py sim --generate --discosim <DiscoSim>                       # no har_sim_v3 here: regenerate them
        (DiscoSim working tree with tools/har_clips.py; then person_boxes.py for the detector crop -> torchvision needed)
Real set = the real recordings (only the streams the model reads; the fine-tuning clips stay in, eval_har_sim.py skips them):
    python har_sim/pack_eval_set.py real --from <Crossattention/data> [--labels walking,waving]
Then upload (prints the exact command; token: GitLab > Preferences > Access tokens, scope api):
    python har_sim/pack_eval_set.py upload dist-har/har_sim_eval_<version>.tar.gz --token <token>
and commit har_sim/eval_sets.json (name, version, sha256, size, how it was made), which the CI job reads.

Packed per clip: radar1, radar2, camera, depth, thermal, meta, person_boxes, labels (raw IF, bundles, ground truth dropped)."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import pickle
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KEEP = ("radar1", "radar2", "camera", "depth", "thermal", "meta", "person_boxes", "labels")
SETS = HERE / "eval_sets.json"
DEFAULT_CKPT = ROOT / "artifacts" / "har_sim_v3_Cdet_s2" / "best_har_sim.pt"


def ckpt_config(path):
    """config of a checkpoint without torch (zip + pickle; tensors skipped)"""
    z = zipfile.ZipFile(path); name = next(n for n in z.namelist() if n.endswith("data.pkl"))
    class U(pickle.Unpickler):
        def find_class(self, mod, nm):
            if nm == "OrderedDict":
                import collections; return collections.OrderedDict
            if mod.startswith("torch"):
                return lambda *a, **k: None
            return super().find_class(mod, nm)
        def persistent_load(self, pid):
            return None
    return U(io.BytesIO(z.read(name))).load()["config"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tar_dirs(dirs, base, out_tgz, arc_root):
    """clip folders (only KEEP sub-folders) -> tar.gz under arc_root/<relative path>"""
    n = 0; raw = 0
    with tarfile.open(out_tgz, "w:gz", compresslevel=6) as tf:
        for d in dirs:
            rel = d.relative_to(base)
            for sub in KEEP:
                if (d / sub).is_dir():
                    for f in sorted((d / sub).iterdir()):
                        if f.is_file():
                            tf.add(f, arcname=f"{arc_root}/{rel}/{sub}/{f.name}"); n += 1; raw += f.stat().st_size
    return n, raw


def record(entry):
    sets = json.loads(SETS.read_text()) if SETS.is_file() else {}
    sets[entry["kind"]] = entry
    SETS.write_text(json.dumps(sets, indent=1) + "\n")


def cmd_sim(a):
    cfg = ckpt_config(a.checkpoint); card = json.loads((HERE / "model_card.json").read_text())
    people = sorted(c for c, v in cfg["split"].items() if v == "test")
    if a.people:
        fem = [p for p in people if "female" in p]; mal = [p for p in people if "female" not in p]
        people = sorted(fem[:(a.people + 1) // 2] + mal[:a.people // 2])
    scenes = card["eval_set"]["scenes"]; clocks = a.clocks.split(",")
    work = Path(a.work)
    if a.generate:
        ds = Path(a.discosim).resolve(); src = work / "generated"
        cmd = [a.python, "-m", "discosim.tools.har_clips", "--out", str(src), "--scenes", "raum241,lab_room", "--reps", "2", "--seed0", "0",
               "--clocks", ",".join(clocks), "--no-bundle", "--only-characters", ",".join(people), "--only-scenes", ",".join(scenes)]
        print("+", " ".join(cmd), flush=True); subprocess.run(cmd, cwd=ds, check=True)
        how = f"regenerated with DiscoSim har_clips (commit {git(ds)}); close to, not bit-identical with, the reference clips"
    else:
        src = Path(getattr(a, "from")).resolve(); how = f"copied from {src.name} (the clips of the reference numbers)"
    dirs = sorted(d for ck in clocks for d in (src / ck).glob("*/*") if d.is_dir() and d.name.partition("@")[0] in people
                  and (d.name.partition("@")[2] or "default") in scenes)
    if not dirs:
        raise SystemExit(f"no clip folders for {people} @ {scenes} under {src}/<clock>/<activity>/")
    missing_boxes = [d for d in dirs if not (d / "person_boxes").is_dir()]
    if missing_boxes:
        print(f"{len(missing_boxes)} clip folders without detector boxes: running person_boxes.py (torchvision) ...", flush=True)
        subprocess.run([a.box_python, str(HERE / "person_boxes.py"), "--data", str(src)], check=True)
    takes = len({(d.parent.parent.name, d.parent.name, d.name) for d in dirs})
    version = a.version or time.strftime("%Y%m%d"); name = f"har_sim_eval_{version}"
    out = Path(a.dist); out.mkdir(parents=True, exist_ok=True); tgz = out / f"{name}.tar.gz"
    n, raw = tar_dirs(dirs, src, tgz, name)
    entry = {"kind": "sim", "name": name, "version": version, "file": tgz.name, "sha256": sha256(tgz), "bytes": tgz.stat().st_size,
             "files": n, "clip_folders": len(dirs), "people": people, "scenes": scenes, "clocks": clocks, "made": how,
             "checkpoint": card["name"], "date": time.strftime("%Y-%m-%d")}
    record(entry)
    print(f"{tgz}: {len(dirs)} clip folders ({takes} folder names), {n} files, {raw / 2**20:.0f} MB -> {entry['bytes'] / 2**20:.0f} MB; "
          f"recorded in {SETS.relative_to(ROOT)}\nnext: python har_sim/pack_eval_set.py upload {tgz} --token <token>")


def cmd_real(a):
    src = Path(getattr(a, "from")).resolve(); labels = a.labels.split(",")
    dirs = sorted(d for lab in labels for d in (src / lab).glob("*") if (d / "meta").is_dir())
    if not dirs:
        raise SystemExit(f"no sessions for {labels} under {src}")
    nob = [d for d in dirs if not (d / "person_boxes").is_dir()]
    if nob:
        raise SystemExit(f"no detector boxes in {nob[0]}: run python har_sim/person_boxes.py --data {src} first")
    version = a.version or time.strftime("%Y%m%d"); name = f"har_real_eval_{version}"
    out = Path(a.dist); out.mkdir(parents=True, exist_ok=True); tgz = out / f"{name}.tar.gz"
    n, raw = tar_dirs(dirs, src, tgz, name)
    entry = {"kind": "real", "name": name, "version": version, "file": tgz.name, "sha256": sha256(tgz), "bytes": tgz.stat().st_size,
             "files": n, "sessions": [str(d.relative_to(src)) for d in dirs], "labels": labels, "made": f"copied from {src}",
             "date": time.strftime("%Y-%m-%d")}
    record(entry)
    print(f"{tgz}: {len(dirs)} sessions, {n} files, {raw / 2**20:.0f} MB -> {entry['bytes'] / 2**20:.0f} MB; recorded in {SETS.relative_to(ROOT)}\n"
          f"next: python har_sim/pack_eval_set.py upload {tgz} --token <token>")


def project_api(a):
    base = a.gitlab.rstrip("/") + "/api/v4/projects/" + a.project.replace("/", "%2F")
    return base


def cmd_upload(a):
    f = Path(a.file); sets = json.loads(SETS.read_text()); entry = next((e for e in sets.values() if e["file"] == f.name), None)
    if entry is None:
        raise SystemExit(f"{f.name} is not in {SETS} (pack it with this script first)")
    if sha256(f) != entry["sha256"]:
        raise SystemExit(f"{f.name}: sha256 differs from {SETS} - repack")
    token = a.token or os.environ.get("GITLAB_TOKEN")
    if not token:
        raise SystemExit("give --token or set GITLAB_TOKEN (GitLab > Preferences > Access tokens, scope api)")
    pkg = "har_sim_eval" if entry["kind"] == "sim" else "har_real_eval"
    url = f"{project_api(a)}/packages/generic/{pkg}/{entry['version']}/{f.name}"
    print(f"uploading {f.name} ({entry['bytes'] / 2**20:.0f} MB) -> {url}", flush=True)
    with open(f, "rb") as fh:
        req = urllib.request.Request(url, data=fh, method="PUT", headers={"PRIVATE-TOKEN": token, "Content-Length": str(entry["bytes"])})
        with urllib.request.urlopen(req, timeout=3600) as r:
            print(r.status, r.read()[:200].decode(errors="replace"))
    print(f"done. Commit {SETS.relative_to(ROOT)} so the CI job fetches this version.")


def git(d):
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=d, capture_output=True, text=True).stdout.strip() + \
            ("+changes" if subprocess.run(["git", "status", "--porcelain"], cwd=d, capture_output=True, text=True).stdout.strip() else "")
    except Exception:
        return "?"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("sim", help="simulated evaluation set")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--from", help="existing har_sim_v3 folder"); g.add_argument("--generate", action="store_true", help="regenerate with DiscoSim")
    s.add_argument("--discosim", default=str(ROOT.parent / "DiscoSim")); s.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    s.add_argument("--python", default=sys.executable, help="Python of the DiscoSim environment (for --generate)")
    s.add_argument("--box-python", default=sys.executable, help="Python with torch + torchvision (detector boxes)")
    s.add_argument("--clocks", default="sync,async"); s.add_argument("--people", type=int, default=0, help="only N held-out people (half female); 0 = all")
    s.add_argument("--work", default=str(ROOT / "dist-har" / "work")); s.add_argument("--dist", default=str(ROOT / "dist-har")); s.add_argument("--version", default="")
    r = sp.add_parser("real", help="real evaluation set")
    r.add_argument("--from", required=True); r.add_argument("--labels", default="walking,waving")
    r.add_argument("--dist", default=str(ROOT / "dist-har")); r.add_argument("--version", default="")
    u = sp.add_parser("upload", help="upload a packed set to the GitLab generic package registry")
    u.add_argument("file"); u.add_argument("--token", default=None)
    u.add_argument("--gitlab", default="https://git.ihp-microelectronics.com"); u.add_argument("--project", default="josepcec/multimodalhar")
    a = ap.parse_args(argv)
    {"sim": cmd_sim, "real": cmd_real, "upload": cmd_upload}[a.cmd](a)


if __name__ == "__main__":
    main()
