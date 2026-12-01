"""Build a DiscoSim release bundle for this OS (Windows or Linux; PyInstaller cannot cross-build):

    python scripts/release/build_release.py --scope full --window          # DiscoSim-<ver>-full-gui-<os>-x64.{zip|tar.gz}
    python scripts/release/build_release.py --scope gesture --headless     # DiscoSim-<ver>-gesture-<os>-x64...
    python scripts/release/build_release.py --scope multimodal --window --cuda --verify
    python scripts/release/build_release.py --list                         # scopes and what they contain

Scopes are packaging/presets/<scope>.json (features, scenes, presets, sensors, characters, excludes, verify run).
--window adds the GUI executable DiscoSim(.exe) (Qt); --headless ships only discosim-cli(.exe) and no Qt.
Default: the scope's window_default. --cuda: the environment has CUDA torch; the name gets -cuda and an archive
over 1.9 GB is split into parts (join: see docs/RELEASES.md).

Steps: resolve the profile, fetch the scope's CC0 scene assets, bake discosim/_profile.json + _build_info.json, run
PyInstaller (scripts/release/discosim.spec reads the profile), check no excluded library was bundled, optionally run
`discosim-cli verify`, archive, SHA-256, a size record (<name>.json). The baked files are removed afterwards so the
checkout stays a full development tree.
Environment: uv sync --extra cpu|cu124 --extra gui --extra har --extra release (or requirements-release.txt)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PART = 1900 * 2 ** 20                       # GitHub release assets must stay below 2 GiB
FORBIDDEN = {                               # feature -> files / folders that must not be in a bundle without it
    "gui": ["PySide6", "shiboken6", "pyvistaqt", "pyqtgraph"],
    "render": ["pyvista", "vtkmodules"],
    "models": ["onnxruntime"],
    "sionna": ["sionna", "mitsuba", "drjit"],
}


def sh(cmd, **k):
    print("+", " ".join(map(str, cmd)), flush=True); return subprocess.run(cmd, check=True, **k)


def git(*a):
    try:
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def scope_scenes(prof):
    specs = ROOT / "discosim" / "env" / "specs"
    return prof["content"]["scenes"] or sorted(p.stem for p in specs.glob("*.json"))


def polyhaven_ids(scenes):
    """CC0 asset folders the scope's scenes use (every string in the spec that names an assets/polyhaven/<id> folder)."""
    ph = ROOT / "assets" / "polyhaven"; have = {p.name for p in ph.iterdir() if p.is_dir()} if ph.is_dir() else set()
    used = set()
    def walk(x):
        if isinstance(x, dict): [walk(v) for v in x.values()]
        elif isinstance(x, list): [walk(v) for v in x]
        elif isinstance(x, str) and x in have: used.add(x)
    for s in scenes:
        walk(json.loads((ROOT / "discosim" / "env" / "specs" / f"{s}.json").read_text()))
    return sorted(used)


def bundled_forbidden(folder, feats):
    """-> paths of excluded libraries found in the bundle (top-level packages / their DLL folders)."""
    hits = []
    names = {n: f for f, ns in FORBIDDEN.items() if f not in feats for n in ns}
    for p in folder.rglob("*"):
        if p.is_dir() and p.name in names and "discosim" not in p.relative_to(folder).parts:
            hits.append(f"{p.relative_to(folder)} ({names[p.name]} is not in this build)")
    return sorted(set(hits))


def split(arc):
    parts = []
    with open(arc, "rb") as f:
        i = 0
        while chunk := f.read(PART):
            q = Path(f"{arc}.part{i:02d}"); q.write_bytes(chunk); parts.append(q); i += 1
    arc.unlink()
    return parts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scope", default="full", help="full | gesture | multimodal | radar-only (packaging/presets/<scope>.json)")
    w = ap.add_mutually_exclusive_group()
    w.add_argument("--window", dest="window", action="store_true", default=None, help="with the GUI executable (Qt)")
    w.add_argument("--headless", dest="window", action="store_false", help="CLI only, no Qt")
    ap.add_argument("--cuda", action="store_true", help="CUDA torch build (-cuda name, split archive parts)")
    ap.add_argument("--out", default=str(ROOT / "dist")); ap.add_argument("--verify", action="store_true")
    ap.add_argument("--skip-assets", action="store_true"); ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    import discosim
    from discosim.core import features
    if a.list:
        for p in sorted(features.PRESETS_DIR.glob("*.json")):
            d = json.loads(p.read_text())
            print(f"{d['scope']:11s} window default {'on ' if d.get('window_default') else 'off'}  features {','.join(d['features']) or '-'}\n"
                  f"            {d['description']}")
        return 0
    prof = features.load_preset(a.scope, a.window); feats = set(prof["features"])
    try:
        import torch; tv, tcuda = torch.__version__, torch.version.cuda
    except ImportError:
        sys.exit("torch is required in every DiscoSim build (accelerator performance)")
    if a.cuda != bool(tcuda):
        sys.exit(f"--cuda {'given' if a.cuda else 'not given'} but this environment has torch {tv} (CUDA {tcuda}); "
                 "use uv sync --extra cu124 for CUDA, --extra cpu otherwise")
    missing = {n: features.missing(n) for n in feats if features.missing(n) and n != "webcam"}
    if missing:
        sys.exit(f"the {a.scope} build needs libraries that are not installed: {missing}")
    if "webcam" in feats and features.missing("webcam"):
        prof["features"] = sorted(feats - {"webcam"}); feats.discard("webcam")
        print("note: mediapipe not installed -> webcam hand-gesture control left out", flush=True)

    ver = discosim.__version__
    osname = {"Windows": "windows", "Linux": "linux", "Darwin": "macos"}[platform.system()]
    arch = {"AMD64": "x64", "x86_64": "x64", "arm64": "arm64", "aarch64": "arm64"}.get(platform.machine(), platform.machine())
    name = f"DiscoSim-{ver}-{a.scope}{'-gui' if prof['window'] else ''}-{osname}-{arch}{'-cuda' if a.cuda else ''}"
    scenes = scope_scenes(prof)
    if not a.skip_assets:
        for env in scenes:
            sh([sys.executable, "-m", "discosim.env.assets", env], cwd=ROOT)

    info = {"version": ver, "commit": git("rev-parse", "HEAD"), "tag": git("describe", "--tags", "--exact-match"),
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no")), "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "platform": f"{osname}-{arch}", "python": platform.python_version(), "torch": tv, "cuda": tcuda,
            "scope": a.scope, "window": prof["window"], "name": name,
            "builder": "github-actions" if os.environ.get("GITHUB_ACTIONS") else platform.node()}
    baked = {"profile": ROOT / "discosim" / "_profile.json", "info": ROOT / "discosim" / "_build_info.json"}
    build_profile = {**prof, "polyhaven": polyhaven_ids(scenes), "scenes_resolved": scenes,
                     "exclude": json.loads((features.PRESETS_DIR / f"{a.scope}.json").read_text()).get("exclude", {})}
    work = ROOT / "build" / "pyinstaller" / name; work.mkdir(parents=True, exist_ok=True)
    (work / "build_profile.json").write_text(json.dumps(build_profile, indent=1))
    print(f"building {name}: features {sorted(feats) or '-'}, scenes {scenes}", flush=True)
    out = Path(a.out); pyi_dist = out / "_pyi"
    try:
        baked["profile"].write_text(json.dumps({k: prof[k] for k in ("scope", "window", "features", "content", "verify", "default_config")}, indent=1))
        baked["info"].write_text(json.dumps(info, indent=1))
        sh([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--distpath", str(pyi_dist), "--workpath", str(work),
            str(ROOT / "scripts" / "release" / "discosim.spec")], env={**os.environ, "DISCOSIM_BUILD_PROFILE": str(work / "build_profile.json")})
    finally:
        for p in baked.values():                   # the checkout stays a full development tree
            p.unlink(missing_ok=True)
    folder = out / name
    if folder.exists():
        shutil.rmtree(folder)
    shutil.move(str(pyi_dist / "DiscoSim"), str(folder)); shutil.rmtree(pyi_dist, ignore_errors=True)

    bad = bundled_forbidden(folder, feats)
    if bad:
        sys.exit("excluded libraries ended up in the bundle (fix the spec excludes / imports):\n  " + "\n  ".join(bad[:30]))
    exe = ".exe" if osname == "windows" else ""
    (folder / "README.txt").write_text(
        f"DiscoSim {ver}, build {a.scope}{' with window' if prof['window'] else ' headless'} ({osname}-{arch}{', CUDA ' + tcuda if tcuda else ''}), "
        f"commit {info['commit']}\n{prof['description']}\n\n"
        + (f"  DiscoSim{exe}                     simulator GUI\n" if prof["window"] else "")
        + f"  discosim-cli{exe} verify          self-test of this bundle (exit 0 = OK)\n"
          f"  discosim-cli{exe} features        what this build contains\n"
          f"  discosim-cli{exe} --help          all tools (seed, smoke, gesture-clips, timing-check, ...)\n\n"
          "Reports and caches: ./outputs.  Verify the download: SHA256SUMS.txt / docs/RELEASES.md in the DiscoSim repository.\n"
        + ("Linux without a desktop: run under xvfb-run for the camera / GUI.\n" if osname == "linux" else ""))
    if a.verify:
        cmd = [str(folder / f"discosim-cli{exe}"), "verify"]
        if osname == "linux" and shutil.which("xvfb-run") and not os.environ.get("DISPLAY"):
            cmd = ["xvfb-run", "-a"] + cmd
        sh(cmd)
        shutil.rmtree(folder / "outputs", ignore_errors=True)                 # do not ship the self-test output
    folder_mb = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) / 2 ** 20
    arc = Path(shutil.make_archive(str(out / name), "zip" if osname == "windows" else "gztar", root_dir=out, base_dir=name))
    digest = sha256(arc); size = arc.stat().st_size
    preset = json.loads((features.PRESETS_DIR / f"{a.scope}.json").read_text())
    budget = None if a.cuda else (preset.get("size_budget_mb", {}).get("gui" if prof["window"] else "headless", {}).get(osname))
    Path(str(arc) + ".sha256").write_text(f"{digest}  {arc.name}\n")
    parts = split(arc) if size > PART else []
    rec = {"name": name, "archive": arc.name, "sha256": digest, "archive_mb": round(size / 2 ** 20, 1), "folder_mb": round(folder_mb, 1),
           "parts": [p.name for p in parts], "budget_mb": budget, "scope": a.scope, "window": prof["window"], "cuda": tcuda, "features": sorted(feats),
           "scenes": scenes, "build": info}
    (out / f"{name}.json").write_text(json.dumps(rec, indent=1))
    print(f"{name}: archive {rec['archive_mb']:.0f} MB (unpacked {folder_mb:.0f} MB) sha256 {digest}"
          + (f", split into {len(parts)} parts" if parts else "") + (f", limit {budget} MB" if budget else ""), flush=True)
    if budget and size / 2 ** 20 > budget:
        sys.exit(f"{name}: archive {size / 2 ** 20:.0f} MB is over the {a.scope} size limit of {budget} MB "
                 f"(packaging/presets/{a.scope}.json size_budget_mb). Find what grew (a library pulled in by an import, "
                 f"assets); raise the limit only on purpose.")


if __name__ == "__main__":
    sys.exit(main())
