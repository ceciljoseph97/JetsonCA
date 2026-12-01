"""Build DiscoSim runtime images on this machine and push them to any registry (e.g. a GitLab project's container
registry), so CI uses images built here and nothing from GitHub. Needs Docker (Docker Desktop on Windows) and git.

    python scripts/release/build_runtime_image.py --list-scopes
    python scripts/release/build_runtime_image.py --scope multimodal                          # build + self-test, local only
    python scripts/release/build_runtime_image.py --scope multimodal \\
        --registry <registry host>/josepcec/multimodalhar --push                                # + push for GitLab CI
    python scripts/release/build_runtime_image.py --scope gesture multimodal --ref HEAD           # several scopes, another commit

The image is built from a git commit (default: the tag v<version of this checkout>), exported with `git archive`, so it
never contains uncommitted work, the local .venv, outputs or bundles: the same commit always gives the same image.
Tag: <registry>/discosim-runtime:<version at that commit>-<scope>[-cuda]. The scene assets are fetched inside the build.
Self-test after the build: `discosim features` + `discosim verify` in the image (skip with --no-test).
Log in first: docker login <registry host>   (GitLab: username + an access token with read_registry / write_registry).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TORCH = {"cpu": "https://download.pytorch.org/whl/cpu", "cuda": "https://download.pytorch.org/whl/cu124"}


def run(cmd, **k):
    print("+", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(cmd, **k)


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def version_at(ref):
    src = git("show", f"{ref}:discosim/__init__.py")
    return re.search(r'__version__\s*=\s*"([^"]+)"', src).group(1)


def scopes_at(ref):
    try:
        names = git("ls-tree", "--name-only", f"{ref}:packaging/presets").split()
    except subprocess.CalledProcessError:
        return []
    return sorted(n[:-5] for n in names if n.endswith(".json"))


def build(ref, scope, flavour, tag):
    """git archive <ref> | docker build -f docker/runtime/Dockerfile - (Python pipe: binary safe on Windows too)."""
    arc = subprocess.Popen(["git", "archive", "--format=tar", ref], cwd=ROOT, stdout=subprocess.PIPE)
    cmd = ["docker", "build", "--progress=plain", "-f", "docker/runtime/Dockerfile",
           "--build-arg", f"TORCH_INDEX={TORCH[flavour]}", "--build-arg", f"SCOPE={scope}",
           "--label", f"org.opencontainers.image.revision={git('rev-parse', ref + '^{commit}')}", "-t", tag, "-"]
    print(f"+ git archive {ref} | " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, stdin=arc.stdout)
    arc.stdout.close(); arc.wait()
    if arc.returncode or r.returncode:
        sys.exit(f"build of {tag} failed (git archive {arc.returncode}, docker build {r.returncode})")


def self_test(tag, scope):
    for cmd, limit in ((["python", "-m", "discosim", "features"], 300),
                       (["python", "-m", "discosim", "verify", "--out", "/tmp/verify"], 1500)):
        try:
            r = run(["docker", "run", "--rm", "-w", "/opt/DiscoSim", tag, *cmd], timeout=limit)
        except subprocess.TimeoutExpired:
            sys.exit(f"{tag}: '{' '.join(cmd)}' did not finish in {limit} s (container left running? docker ps)")
        if r.returncode:
            sys.exit(f"{tag}: '{' '.join(cmd)}' failed (exit {r.returncode}); not pushed")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scope", nargs="+", default=[], help="full | gesture | multimodal | radar-only (several allowed)")
    ap.add_argument("--ref", default=None, help="git commit / tag to build (default: v<version of this checkout>)")
    ap.add_argument("--registry", default="local", help="image repository prefix, e.g. registry.example.org/group/project")
    ap.add_argument("--cuda", action="store_true", help="CUDA torch instead of CPU (images of several GB)")
    ap.add_argument("--push", action="store_true", help="push after a passing self-test")
    ap.add_argument("--no-test", action="store_true", help="skip the self-test in the image")
    ap.add_argument("--list-scopes", action="store_true")
    a = ap.parse_args()
    if not shutil.which("docker"):
        sys.exit("docker not found: install Docker Desktop (Windows) / Docker Engine (Linux) and start it")
    if run(["docker", "info"], capture_output=True).returncode:
        sys.exit("Docker is installed but not running: start Docker Desktop and try again")
    ref = a.ref or "v" + re.search(r'__version__\s*=\s*"([^"]+)"', (ROOT / "discosim" / "__init__.py").read_text()).group(1)
    try:
        commit = git("rev-parse", ref + "^{commit}")
    except subprocess.CalledProcessError:
        sys.exit(f"git ref {ref!r} not found (git fetch --tags? or --ref HEAD)")
    ver, have = version_at(ref), scopes_at(ref)
    if a.list_scopes or not a.scope:
        print(f"{ref} = {commit[:10]}, DiscoSim {ver}; scopes: {', '.join(have) or '(none: older than 0.16)'}")
        return 0
    bad = [s for s in a.scope if s not in have]
    if bad:
        sys.exit(f"scope(s) {bad} not in {ref} (has: {', '.join(have)})")
    if a.push and a.registry == "local":
        sys.exit("--push needs --registry <host>/<group>/<project>")
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty and ref == "HEAD":
        print("note: uncommitted changes are NOT in the image (it is built from the commit)", flush=True)
    flavour = "cuda" if a.cuda else "cpu"; done = []
    for scope in a.scope:
        tag = f"{a.registry.rstrip('/')}/discosim-runtime:{ver}-{scope}{'-cuda' if a.cuda else ''}"
        t0 = time.time(); print(f"\n=== {tag} from {ref} ({commit[:10]})", flush=True)
        build(ref, scope, flavour, tag)
        if not a.no_test:
            self_test(tag, scope)
        if a.push:
            if run(["docker", "push", tag]).returncode:
                sys.exit(f"push of {tag} failed: docker login <registry host> first (token with write_registry)")
        size = run(["docker", "image", "inspect", tag, "--format", "{{.Size}}"], capture_output=True, text=True).stdout.strip()
        done.append({"image": tag, "ref": ref, "commit": commit, "scope": scope, "flavour": flavour,
                     "size_mb": round(int(size or 0) / 2 ** 20), "pushed": a.push, "minutes": round((time.time() - t0) / 60, 1)})
    print("\n" + json.dumps(done, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
