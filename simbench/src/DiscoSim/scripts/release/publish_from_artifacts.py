"""Attach release bundles that a workflow run already built to a GitHub release, from your own machine (GitHub API via the
GitHub CLI; no Actions minutes). Use it when the bundles were built but the run's publish job did not run.

    gh auth login                                                           # once
    python scripts/release/publish_from_artifacts.py --tag v0.16.0 --dry-run    # download + check, upload nothing
    python scripts/release/publish_from_artifacts.py --tag v0.16.0              # download + check + upload
    python scripts/release/publish_from_artifacts.py --tag v0.16.0 --run 1234567890 --dir dist-0.16.0
    python scripts/release/publish_from_artifacts.py --tag v0.16.0 --delete-artifacts      # upload, then free the Actions storage
    python scripts/release/publish_from_artifacts.py --list-artifacts                       # what uses Actions storage
    python scripts/release/publish_from_artifacts.py --delete-artifacts-of <run id> [<run id> ...]

Steps: find the latest "DiscoSim release binaries" run of that tag (or --run), download its artifacts (kept 14 days),
check every archive against its .sha256 (split parts: the joined archive), write SHA256SUMS.txt and BUILDS.json,
upload all of it to the release with --clobber (the release must exist). Bundles whose version is not the tag's are refused.
Artifacts count against the account's Actions storage (averaged over the month); release assets do not. --delete-artifacts
deletes the run's artifacts after a successful upload.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

WORKFLOW = "release-binaries.yml"


def gh(*args, capture=True):
    try:
        r = subprocess.run(["gh", *args], check=True, capture_output=capture, text=True)
    except FileNotFoundError:
        sys.exit("the GitHub CLI 'gh' is needed: https://cli.github.com (then: gh auth login)")
    except subprocess.CalledProcessError as ex:
        sys.exit(f"gh {' '.join(args)} failed:\n{(ex.stderr or ex.stdout or '').strip()}")
    return r.stdout if capture else ""


def sha256_of(paths):
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
    return h.hexdigest()


def find_run(repo, tag):
    runs = json.loads(gh("run", "list", "-R", repo, "--workflow", WORKFLOW, "--limit", "30",
                         "--json", "databaseId,headBranch,event,conclusion,createdAt,displayTitle"))
    for r in runs:                                     # release runs carry the tag as headBranch
        if r["headBranch"] == tag:
            return r
    sys.exit(f"no '{WORKFLOW}' run for {tag} in the last 30 runs; pass --run <id> (gh run list --workflow {WORKFLOW})")


def artifacts(repo):
    out = gh("api", "--paginate", f"repos/{repo}/actions/artifacts?per_page=100",
             "-q", ".artifacts[] | [.id, .name, .size_in_bytes, .workflow_run.id, .expired] | @tsv")
    return [dict(zip(("id", "name", "bytes", "run", "expired"), l.split("\t"))) for l in out.splitlines() if l.strip()]


def delete_artifacts(repo, run_ids):
    run_ids = {str(r) for r in run_ids}; n = 0; mb = 0.0
    for x in artifacts(repo):
        if x["run"] in run_ids and x["expired"] != "true":
            gh("api", "-X", "DELETE", f"repos/{repo}/actions/artifacts/{x['id']}"); n += 1; mb += int(x["bytes"]) / 2 ** 20
    print(f"deleted {n} artifacts ({mb:.0f} MB) of run(s) {', '.join(sorted(run_ids))}")


def collect(d, version):
    """-> {archive name: {"files": [paths], "sha256": expected, "record": json or None}} from a download folder."""
    found = {}
    for f in sorted(d.rglob("*.sha256")):
        want, name = f.read_text().split()[:2]
        if f"-{version}-" not in name:
            sys.exit(f"{name}: not a {version} bundle (wrong run?)")
        whole = f.with_name(name)
        parts = sorted(f.parent.glob(name + ".part*"))
        files = [whole] if whole.is_file() else parts
        if not files:
            sys.exit(f"{name}: neither the archive nor its parts are in {f.parent}")
        rec = f.with_name(name.split(".zip")[0].split(".tar.gz")[0] + ".json")
        found[name] = {"files": files, "sha256": want, "record": json.loads(rec.read_text()) if rec.is_file() else None}
    if not found:
        sys.exit(f"no bundles (*.sha256) under {d}")
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", help="release tag, e.g. v0.16.0")
    ap.add_argument("--repo", default="ceciljoseph97/DiscoSim")
    ap.add_argument("--run", help="workflow run id (default: the latest release-binaries run of the tag)")
    ap.add_argument("--dir", help="download folder (default dist-<version>); an existing folder is reused, not downloaded again")
    ap.add_argument("--dry-run", action="store_true", help="download and check only")
    ap.add_argument("--delete-artifacts", action="store_true", help="after a successful upload: delete the run's artifacts")
    ap.add_argument("--list-artifacts", action="store_true", help="list the repository's artifacts (Actions storage) and exit")
    ap.add_argument("--delete-artifacts-of", nargs="+", metavar="RUN_ID", help="delete these runs' artifacts and exit")
    a = ap.parse_args()
    if a.list_artifacts:
        xs = [x for x in artifacts(a.repo) if x["expired"] != "true"]
        by = {}
        for x in xs: by.setdefault(x["run"], []).append(x)
        for run, l in by.items():
            print(f"run {run}: {len(l)} artifacts, {sum(int(x['bytes']) for x in l) / 2 ** 20:.0f} MB  ({l[0]['name']} ...)")
        print(f"total {sum(int(x['bytes']) for x in xs) / 2 ** 30:.2f} GB in {len(xs)} artifacts"); return 0
    if a.delete_artifacts_of:
        delete_artifacts(a.repo, a.delete_artifacts_of); return 0
    if not a.tag:
        ap.error("--tag is required (or --list-artifacts / --delete-artifacts-of)")
    version = a.tag.lstrip("v")
    d = Path(a.dir or f"dist-{version}")
    run = a.run
    if not d.is_dir() or not any(d.rglob("*.sha256")):
        run = run or str(find_run(a.repo, a.tag)["databaseId"])
        print(f"downloading the artifacts of run {run} -> {d} (about 8 GB for all 16 bundles)", flush=True)
        d.mkdir(parents=True, exist_ok=True)
        gh("run", "download", run, "-R", a.repo, "-D", str(d), capture=False)
    else:
        print(f"using the bundles already in {d}")

    bundles = collect(d, version)
    upload, sums, records, bad = [], [], [], []
    for name, b in sorted(bundles.items()):
        got = sha256_of(b["files"])
        ok = got == b["sha256"]
        mb = sum(p.stat().st_size for p in b["files"]) / 2 ** 20
        n = len(b["files"])
        print(f"  {'ok ' if ok else 'BAD'} {name:62s} {mb:7.0f} MB" + (f" ({n} parts)" if n > 1 else ""))
        if not ok:
            bad.append(name); continue
        upload += b["files"]; sums.append(f"{b['sha256']}  {name}")
        if b["record"]:
            records.append(b["record"])
    if bad:
        sys.exit(f"checksum mismatch for {', '.join(bad)}: download again (delete {d}) - nothing uploaded")
    out = d / "_release"; out.mkdir(exist_ok=True)
    (out / "SHA256SUMS.txt").write_text("\n".join(sorted(sums, key=lambda s: s.split()[1])) + "\n")
    (out / "BUILDS.json").write_text(json.dumps(sorted(records, key=lambda r: r["name"]), indent=1))
    upload += [out / "SHA256SUMS.txt", out / "BUILDS.json"]
    print(f"{len(bundles)} bundles checked; SHA256SUMS.txt + BUILDS.json written to {out}")
    if a.dry_run:
        print("dry run: nothing uploaded"); return 0
    gh("release", "view", a.tag, "-R", a.repo, "--json", "tagName")      # fails clearly if the release does not exist
    print(f"uploading {len(upload)} files to release {a.tag} (replaces assets with the same name) ...", flush=True)
    gh("release", "upload", a.tag, "-R", a.repo, "--clobber", *map(str, upload), capture=False)
    print(f"done: https://github.com/{a.repo}/releases/tag/{a.tag}")
    if a.delete_artifacts:
        delete_artifacts(a.repo, [run or find_run(a.repo, a.tag)["databaseId"]])
    return 0


if __name__ == "__main__":
    sys.exit(main())
