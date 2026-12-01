"""Build a DiscoSim pack on this machine: the DiscoSim code of one git commit + the configs and scene assets of one build
scope + that scope's headless profile, as one archive. Pure Python (no binaries inside), so a pack built on Windows runs
on Linux CI runners too. Downstream GitLab CI (multimodalhar, gestureedge) uploads it to its package registry and installs
it in a stock python image: no Docker image, no GitHub release.

    python scripts/release/build_pack.py --list-scopes
    python scripts/release/build_pack.py --scope multimodal                     # from HEAD -> dist/discosim-pack-<v>-<scope>-<commit>.tar.gz
    python scripts/release/build_pack.py --scope multimodal --verify            # + self-test of the unpacked pack in this Python
    python scripts/release/build_pack.py --scope gesture --ref v0.16.1          # another commit / tag

Contents (prefix <name>/): discosim/ (code + package data, no tests), pyproject.toml, packaging/presets, README / CREDITS,
configs/ (the scope's presets; model configs only with model attachment), assets/ (motion data, props, the scope's
characters, the CC0 textures of the scope's scenes), discosim/_profile.json (headless profile of the scope),
discosim/_build_info.json, PACK.json (what it is, file count). The code comes from `git archive <ref>`, so uncommitted
work is never in a pack; only the CC0 textures (not in git) come from assets/polyhaven of this checkout (fetched first).
Install (what CI does):  tar -xzf <pack> && pip install -e "<name>[render]"   (torch first, from the CPU or CUDA index)
Output next to the archive: .sha256 and .json (name, file, sha256, bytes, version, scope, commit) for the downstream record.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_CFG = ("model_config.yaml", "model_config_onnx.yaml", "model_config_torchscript.yaml")


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def export(ref, dest):
    """git archive <ref> -> dest (binary safe on Windows: Python pipe, no shell)."""
    p = subprocess.run(["git", "archive", "--format=tar", ref], cwd=ROOT, capture_output=True, check=True)
    with tarfile.open(fileobj=io.BytesIO(p.stdout)) as t:
        t.extractall(dest, filter="data") if sys.version_info >= (3, 12) else t.extractall(dest)


def resolved_profile(src, scope):
    """The scope's headless profile, computed by the exported commit's own features module (not this checkout's)."""
    code = ("import json, sys; sys.path.insert(0, sys.argv[1]); from discosim.core import features as f; "
            "p = f.load_preset(sys.argv[2], False); print(json.dumps(p))")
    r = subprocess.run([sys.executable, "-c", code, str(src), scope], capture_output=True, text=True, cwd=src,
                       env={**os.environ, "DISCOSIM_PROFILE": "", "DISCOSIM_FEATURES": ""})
    if r.returncode:
        sys.exit(f"cannot resolve scope {scope!r} at this commit:\n{r.stderr.strip()[-1500:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def polyhaven_ids(src, scenes):
    have = {p.name for p in (ROOT / "assets" / "polyhaven").iterdir() if p.is_dir()} if (ROOT / "assets" / "polyhaven").is_dir() else set()
    used = set()
    def walk(x):
        if isinstance(x, dict): [walk(v) for v in x.values()]
        elif isinstance(x, list): [walk(v) for v in x]
        elif isinstance(x, str) and x in have: used.add(x)
    for s in scenes:
        walk(json.loads((src / "discosim" / "env" / "specs" / f"{s}.json").read_text(encoding="utf-8")))
    return sorted(used)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scope", default="multimodal"); ap.add_argument("--ref", default="HEAD")
    ap.add_argument("--out", default=str(ROOT / "dist")); ap.add_argument("--skip-assets", action="store_true")
    ap.add_argument("--verify", action="store_true", help="unpack the pack and run its `discosim verify --no-render` here")
    ap.add_argument("--list-scopes", action="store_true")
    a = ap.parse_args()
    commit = git("rev-parse", f"{a.ref}^{{commit}}")
    if a.list_scopes:
        print("\n".join(n[:-5] for n in git("ls-tree", "--name-only", f"{commit}:packaging/presets").split() if n.endswith(".json"))); return 0
    if git("status", "--porcelain", "--untracked-files=no") and a.ref == "HEAD":
        print("note: uncommitted changes in this checkout are NOT in the pack (it is built from the commit)", flush=True)
    version = re.search(r'__version__\s*=\s*"([^"]+)"', git("show", f"{commit}:discosim/__init__.py")).group(1)
    name = f"discosim-pack-{version}-{a.scope}-{commit[:8]}"
    work = Path(tempfile.mkdtemp(prefix="discosim-pack-"))
    try:
        src = work / "src"; export(commit, src)
        prof = resolved_profile(src, a.scope); C = prof["content"]; feats = set(prof["features"])
        scenes = C["scenes"] or sorted(p.stem for p in (src / "discosim" / "env" / "specs").glob("*.json"))
        if not a.skip_assets:
            for env in scenes:                       # CC0 textures are not in git: fetch into this checkout (cached)
                subprocess.run([sys.executable, "-m", "discosim.env.assets", env], cwd=ROOT, check=True)
        ph = polyhaven_ids(src, scenes)
        missing = [i for i in ph if not any(p.suffix in (".jpg", ".png", ".bin", ".gltf") for p in (ROOT / "assets" / "polyhaven" / i).rglob("*"))]
        if missing:
            sys.exit(f"CC0 textures missing for {missing}: run without --skip-assets (needs internet once)")

        members = []                                 # (path on disk, path in the pack)
        def add_tree(base, rel, keep=lambda p: True):
            for p in sorted((base / rel).rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc" and keep(p):
                    members.append((p, p.relative_to(base).as_posix()))
        add_tree(src, "discosim", lambda p: "tests" not in p.relative_to(src / "discosim").parts[:1])
        add_tree(src, "packaging/presets")
        for f in ("pyproject.toml", "README.md", "CREDITS.md", "LICENSE", "LICENSE.md"):
            if (src / f).is_file():
                members.append((src / f, f))
        for p in sorted((src / "configs").rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(src)
            if len(rel.parts) > 2 and rel.parts[1] == "presets" and C["presets"] is not None and p.stem not in C["presets"]:
                continue
            if p.name in MODEL_CFG and "models" not in feats:
                continue
            members.append((p, rel.as_posix()))
        for sub in ("dad_bod", "mocap_cmu", "props"):
            if (src / "assets" / sub).is_dir():
                add_tree(src, f"assets/{sub}")
        for d in sorted((src / "assets" / "characters").iterdir()) if (src / "assets" / "characters").is_dir() else []:
            if d.is_dir() and (C["characters"] is None or d.name in C["characters"]):
                add_tree(src, f"assets/characters/{d.name}")
        for i in ph:
            add_tree(ROOT, f"assets/polyhaven/{i}")
        if (ROOT / "assets" / "polyhaven" / "README.txt").is_file():
            members.append((ROOT / "assets" / "polyhaven" / "README.txt", "assets/polyhaven/README.txt"))

        built = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        info = {"version": version, "commit": commit, "tag": None, "dirty": False, "built": built, "kind": "pack",
                "scope": a.scope, "window": False, "name": name, "builder": platform.node(), "platform": "any (pure Python)"}
        try:
            info["tag"] = git("describe", "--tags", "--exact-match", commit)
        except subprocess.CalledProcessError:
            pass
        generated = {
            "discosim/_profile.json": {k: prof[k] for k in ("scope", "window", "features", "content", "verify", "default_config")},
            "discosim/_build_info.json": info,
            "PACK.json": {**info, "files": len(members) + 3, "scenes": scenes, "polyhaven": ph, "features": sorted(feats),
                          "install": f'pip install -e "{name}[render]" (torch first, CPU or CUDA index)'},
        }
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        arc = out / f"{name}.tar.gz"
        with tarfile.open(arc, "w:gz", compresslevel=6) as t:
            for disk, rel in members:
                t.add(disk, arcname=f"{name}/{rel}", recursive=False)
            for rel, obj in generated.items():
                data = json.dumps(obj, indent=1).encode()
                ti = tarfile.TarInfo(f"{name}/{rel}"); ti.size = len(data); ti.mtime = int(time.time())
                t.addfile(ti, io.BytesIO(data))
            vi = tarfile.TarInfo(f"{name}/VERSION"); vb = version.encode(); vi.size = len(vb); vi.mtime = int(time.time())
            t.addfile(vi, io.BytesIO(vb))
        digest = sha256(arc); size = arc.stat().st_size
        (out / f"{name}.tar.gz.sha256").write_text(f"{digest}  {arc.name}\n")
        rec = {"name": name, "file": arc.name, "sha256": digest, "bytes": size, "version": version, "scope": a.scope,
               "commit": commit, "tag": info["tag"], "built": built, "features": sorted(feats), "scenes": scenes}
        (out / f"{name}.json").write_text(json.dumps(rec, indent=1))
        print(f"{arc} ({size / 2 ** 20:.0f} MB, {len(members) + 4} files) sha256 {digest}", flush=True)

        if a.verify:
            chk = work / "verify"; chk.mkdir()
            with tarfile.open(arc) as t:
                t.extractall(chk, filter="data") if sys.version_info >= (3, 12) else t.extractall(chk)
            root = chk / name
            env = {**os.environ, "PYTHONPATH": str(root), "DISCOSIM_PROFILE": "", "DISCOSIM_ROOT": str(root)}
            env.pop("DISCOSIM_PROFILE")
            r = subprocess.run([sys.executable, "-m", "discosim", "verify", "--no-render", "--out", str(chk / "out")], cwd=root, env=env)
            if r.returncode:
                sys.exit(f"pack self-test failed (exit {r.returncode}); the archive is in {arc} but should not be used")
            print("pack self-test passed (discosim verify --no-render in the unpacked pack)")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
