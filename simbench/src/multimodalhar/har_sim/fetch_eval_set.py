"""Fetch an evaluation set listed in har_sim/eval_sets.json from this project's GitLab package registry, check its
sha256 and unpack it (CI: JOB-TOKEN; locally: GITLAB_TOKEN / --token). Already unpacked -> nothing to do.

    python har_sim/fetch_eval_set.py sim [--dest .cache/har_sim]      # prints the unpacked folder (last line)
    python har_sim/fetch_eval_set.py real
Exit codes: 0 ok, 1 error (download / checksum), 77 no such set recorded yet (CI: skipped)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SETS = HERE / "eval_sets.json"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=["sim", "real"]); ap.add_argument("--dest", default=str(ROOT / ".cache" / "har_sim"))
    ap.add_argument("--token", default=None); ap.add_argument("--url", default=None, help="override the download URL")
    a = ap.parse_args(argv)
    sets = json.loads(SETS.read_text()) if SETS.is_file() else {}
    e = sets.get(a.kind)
    if not e:
        print(f"no '{a.kind}' evaluation set in {SETS.relative_to(ROOT)} yet (pack + upload it: har_sim/pack_eval_set.py)", file=sys.stderr)
        return 77
    dest = Path(a.dest); folder = dest / e["name"]; ok = dest / f"{e['name']}.ok"
    if folder.is_dir() and ok.is_file() and ok.read_text().strip() == e["sha256"]:
        print(f"cached: {folder}"); print(folder); return 0
    dest.mkdir(parents=True, exist_ok=True); tgz = dest / e["file"]
    api = os.environ.get("CI_API_V4_URL", "https://git.ihp-microelectronics.com/api/v4")
    proj = os.environ.get("CI_PROJECT_ID") or os.environ.get("HAR_SIM_PROJECT", "josepcec/multimodalhar").replace("/", "%2F")
    pkg = "har_sim_eval" if a.kind == "sim" else "har_real_eval"
    url = a.url or f"{api}/projects/{proj}/packages/generic/{pkg}/{e['version']}/{e['file']}"
    headers = {"JOB-TOKEN": os.environ["CI_JOB_TOKEN"]} if os.environ.get("CI_JOB_TOKEN") and not a.token else {}
    tok = a.token or os.environ.get("GITLAB_TOKEN")
    if tok:
        headers = {"PRIVATE-TOKEN": tok}
    if not (tgz.is_file() and sha256(tgz) == e["sha256"]):
        print(f"downloading {e['file']} ({e['bytes'] / 2**20:.0f} MB) from {url}", flush=True)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=600) as r, open(tgz, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
        except Exception as ex:
            print(f"download failed: {ex}", file=sys.stderr); return 1
        if sha256(tgz) != e["sha256"]:
            print(f"{e['file']}: sha256 mismatch (expected {e['sha256']})", file=sys.stderr); tgz.unlink(missing_ok=True); return 1
    shutil.rmtree(folder, ignore_errors=True)
    with tarfile.open(tgz) as tf:
        root = Path(dest).resolve()
        for m in tf.getmembers():                                        # no absolute paths / .. escapes
            if not (root / m.name).resolve().is_relative_to(root) or m.issym() or m.islnk():
                print(f"refusing unsafe archive member {m.name}", file=sys.stderr); return 1
        tf.extractall(dest)
    tgz.unlink(); ok.write_text(e["sha256"])
    print(f"unpacked {e['files']} files: {folder}"); print(folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
