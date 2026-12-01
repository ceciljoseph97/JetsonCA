"""Publish files (install-free bundles, DiscoSim bundles, ...) to this GitLab project: upload them to the generic package
registry and attach them to a GitLab release (created if missing), with a SHA256SUMS.txt. Works from a PC (token) and in
CI (CI_JOB_TOKEN); no GitHub Actions involved.

    python ci/sim_bench/gitlab_release.py --tag v0.1.0 dist/*.zip dist/*.tar.gz --token <token>
    python ci/sim_bench/gitlab_release.py --tag v0.1.0 --package discosim --version 0.16.0 <DiscoSim bundles> --token <token>
    python ci/sim_bench/gitlab_release.py --list --token <token>                  # releases and package files of this project
Options: --project josepcec/<repo> (default: this checkout's origin), --gitlab https://git.ihp-microelectronics.com,
--package simbench (registry name), --version (default: the tag without v), --ref (branch / commit for a new tag; default
the current commit), --no-release (registry only), --dry-run.
Token: GitLab > Preferences > Access tokens (scope api), or GITLAB_TOKEN. The tag is created by the release when it does
not exist yet (from --ref)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*a):
    try:
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def origin_project():
    u = git("remote", "get-url", "origin")
    if not u:
        return None
    path = u.split(":", 1)[1] if u.startswith("git@") else urllib.parse.urlparse(u).path
    return path.strip("/").removesuffix(".git")


class GitLab:
    def __init__(self, base, project, token, job_token=None, dry=False):
        self.api = base.rstrip("/") + "/api/v4"; self.pid = urllib.parse.quote(project, safe="")
        self.h = {"PRIVATE-TOKEN": token} if token else {"JOB-TOKEN": job_token}; self.dry = dry
        self.web = base.rstrip("/") + "/" + project

    def req(self, method, path, data=None, body=None, ctype="application/json"):
        url = f"{self.api}/projects/{self.pid}{path}"
        if self.dry and method != "GET":
            print(f"  [dry run] {method} {url}"); return 200, {}
        headers = dict(self.h)
        if body is not None:
            data = json.dumps(body).encode(); headers["Content-Type"] = ctype
        r = urllib.request.Request(url, data=data, method=method, headers=headers)
        if hasattr(data, "read"):
            r.add_header("Content-Length", str(os.fstat(data.fileno()).st_size))
        try:
            with urllib.request.urlopen(r, timeout=3600) as resp:
                raw = resp.read(); return resp.status, (json.loads(raw) if raw[:1] in (b"{", b"[") else {})
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                return e.code, json.loads(raw)
            except Exception:
                return e.code, {"message": raw[:300].decode(errors="replace")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*"); ap.add_argument("--tag"); ap.add_argument("--package", default="simbench")
    ap.add_argument("--version", default=None); ap.add_argument("--name", default=None); ap.add_argument("--description", default=None)
    ap.add_argument("--ref", default=None); ap.add_argument("--project", default=None)
    ap.add_argument("--gitlab", default=os.environ.get("CI_SERVER_URL", "https://git.ihp-microelectronics.com"))
    ap.add_argument("--token", default=os.environ.get("GITLAB_TOKEN")); ap.add_argument("--no-release", action="store_true")
    ap.add_argument("--list", action="store_true"); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    project = a.project or os.environ.get("CI_PROJECT_PATH") or origin_project()
    if not project:
        sys.exit("cannot tell the GitLab project: give --project <group>/<repo>")
    job = os.environ.get("CI_JOB_TOKEN")
    if not (a.token or job):
        sys.exit("give --token (GitLab > Preferences > Access tokens, scope api) or set GITLAB_TOKEN")
    gl = GitLab(a.gitlab, project, a.token, job, a.dry_run)
    if a.list:
        st, rel = gl.req("GET", "/releases?per_page=20")
        print(f"{project}: {len(rel) if isinstance(rel, list) else 0} releases")
        for r in rel if isinstance(rel, list) else []:
            print(f"  {r['tag_name']:12s} {r.get('released_at', '')[:10]}  " + ", ".join(l["name"] for l in r.get("assets", {}).get("links", [])))
        st, pk = gl.req("GET", "/packages?package_type=generic&per_page=50")
        for p in pk if isinstance(pk, list) else []:
            print(f"  package {p['name']} {p['version']}")
        return 0
    if not a.tag or not a.files:
        ap.error("give --tag and the files to publish (or --list)")
    files = [Path(f) for f in a.files]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        sys.exit(f"not found: {missing}")
    version = a.version or a.tag.lstrip("v")
    sums = files[0].parent / f"SHA256SUMS-{a.package}-{version}.txt"
    entries = {}
    try:                                                                  # keep the checksums of files published earlier
        r = urllib.request.Request(f"{gl.api}/projects/{gl.pid}/packages/generic/{urllib.parse.quote(a.package)}/{urllib.parse.quote(version)}/"
                                   f"{urllib.parse.quote(sums.name)}", headers=gl.h)
        with urllib.request.urlopen(r, timeout=60) as resp:
            for line in resp.read().decode().splitlines():
                if line.strip():
                    h, n = line.split(None, 1); entries[n.strip()] = h
    except Exception:
        pass
    entries.update({f.name: sha256(f) for f in files})
    sums.write_text("".join(f"{h}  {n}\n" for n, h in sorted(entries.items())))
    links = []
    for f in files + [sums]:
        path = f"/packages/generic/{urllib.parse.quote(a.package)}/{urllib.parse.quote(version)}/{urllib.parse.quote(f.name)}"
        print(f"upload {f.name} ({f.stat().st_size / 2**20:.0f} MB) -> package {a.package} {version}", flush=True)
        with open(f, "rb") as fh:
            st, js = gl.req("PUT", path, data=fh)
        if st not in (200, 201):
            sys.exit(f"upload of {f.name} failed: HTTP {st} {js}")
        links.append({"name": f.name, "url": f"{gl.api}/projects/{gl.pid}{path}", "link_type": "package" if f != sums else "other"})
    if a.no_release:
        print("registry only (--no-release)"); return 0
    st, rel = gl.req("GET", f"/releases/{urllib.parse.quote(a.tag, safe='')}")
    if st == 404 or a.dry_run and st != 200:
        body = {"tag_name": a.tag, "name": a.name or a.tag, "description": a.description or
                f"{project.split('/')[-1]} {a.tag}: files in the package registry ({a.package} {version}); check them against {sums.name}.",
                "assets": {"links": links}}
        tags = gl.req("GET", f"/repository/tags/{urllib.parse.quote(a.tag, safe='')}")[0]
        if tags == 404:
            body["ref"] = a.ref or os.environ.get("CI_COMMIT_SHA") or git("rev-parse", "HEAD")
            print(f"tag {a.tag} does not exist yet: the release creates it at {body['ref'][:12]} (that commit must be pushed)")
        st, js = gl.req("POST", "/releases", body=body)
        if st not in (200, 201):
            sys.exit(f"creating release {a.tag} failed: HTTP {st} {js}")
        print(f"release {a.tag} created with {len(links)} files: {gl.web}/-/releases/{a.tag}")
        return 0
    if st != 200:
        sys.exit(f"reading release {a.tag} failed: HTTP {st} {rel}")
    have = {l["name"] for l in rel.get("assets", {}).get("links", [])}
    for l in links:
        if l["name"] in have:
            print(f"  {l['name']}: already linked (the package file was replaced)"); continue
        st, js = gl.req("POST", f"/releases/{urllib.parse.quote(a.tag, safe='')}/assets/links", body=l)
        if st not in (200, 201):
            sys.exit(f"linking {l['name']} failed: HTTP {st} {js}")
    print(f"release {a.tag} updated: {gl.web}/-/releases/{a.tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
