"""Install-free bundle of the simulation benchmark (PyInstaller, one folder): the Python runtime, torch, this repo's GUI /
model code, DiscoSim (code, configs, scene assets) and the checkpoint(s) in one directory with an executable.

    ci/sim_bench/sim_bench.cmd --bundle            Windows  -> dist/<repo>-simbench-windows-x64/  (+ .zip)
    ci/sim_bench/sim_bench.sh  --bundle            Linux    -> dist/<repo>-simbench-linux-x64/    (+ .tar.gz)
    python ci/sim_bench/build_bundle.py --discosim-root <DiscoSim>      (inside an environment with pyinstaller)

PyInstaller cannot cross-compile: build on each target OS. The Linux bundle needs a glibc at least as new as the build
machine's (CI builds on Debian 12 / glibc 2.36: Ubuntu 22.04+, Debian 12+, RHEL 9+). Run it like the script:
    <bundle>/sim_bench(.exe) --minutes 3        reports in <bundle>/sim_bench_out/latest/index.html
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEP = os.pathsep


def profile():
    if (ROOT / "gestureEdge" / "gui.py").is_file():
        ifx = [f"artifacts/ifx_poc/pretrain/sync_raw_mti_{k}_s{i}.pt" for k in ("cnn", "tcn") for i in range(5)]
        return {"name": "gestureedge", "data": ["artifacts/gesture_edge_bgt/best_gesture_edge.pt", "artifacts/gesture_edge_bgt/infer_calibrate.pt",
                                                 # --bench tokens: the hybrid token model; --bench ifx: Infineon POC models + judge
                                                 "artifacts/gesture_edge_tokens_idle/best_token_hybrid.pt", *ifx,
                                                 "artifacts/ifx_poc/judge/judge.pt", "artifacts/ifx_poc/judge/judge.json"],
                # DiscoSim's Infineon take model reads its calibration next to discosim/ifx/takes.py
                "ds_data": [("discosim/ifx/calibration.json", "discosim/ifx")], "assets": ["characters"],
                "hidden": ["sim_bench", "token_bench", "ifx_bench"],
                "packages": ["gestureEdge"], "envs": ["gesture_table", "ifx_meeting_room"], "extra_collect": [], "scope": "gesture"}
    if (ROOT / "gui_app.py").is_file():
        return {"name": "multimodalhar", "data": ["artifacts/walking_bg_audio_v1/best_multimodal_crossattention.pt",
                                                   "artifacts/walking_bg_audio_v1_A/best_multimodal_crossattention.pt",
                                                   "artifacts/har_sim_v3_Cdet_s2/best_har_sim.pt"],
                # simulated-HAR model (--bench har_sim): model card next to the checkpoint, its code, Rocketbox people, detector
                "data_map": [("har_sim/model_card.json", "artifacts/har_sim_v3_Cdet_s2")],
                "har_sim": True, "assets": ["characters"],
                "packages": [], "envs": ["raum241_sample", "lab_room"], "extra_collect": ["pyvista", "vtkmodules"], "scope": "multimodal"}
    raise SystemExit(f"unknown repo layout at {ROOT}")


def detector_weights():
    """the pretrained person detector's weights (torchvision Faster R-CNN MobileNetV3-large FPN, as in training), downloaded
    once into the torch hub cache and bundled, so the executable needs no internet (the bench sets TORCH_HOME to the bundle)"""
    try:
        import torch
        from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights as W
        f = Path(torch.hub.get_dir()) / "checkpoints" / Path(W.DEFAULT.url).name
        if not f.is_file():
            print(f"downloading the person detector weights ({W.DEFAULT.url})", flush=True)
            W.DEFAULT.get_state_dict(progress=True)
        return f if f.is_file() else None
    except Exception as ex:
        print(f"warning: person detector weights not bundled ({type(ex).__name__}: {ex}); the har_sim bench downloads them on first run")
        return None


def bake_profile(ds, scope, work):
    """DiscoSim >= 0.16: the headless profile of this repo's scope (packaging/presets/<scope>.json) as discosim/_profile.json
    in the bundle, so it behaves like the CI runtime image <version>-<scope>. Older DiscoSim: nothing to bake."""
    if not (ds / "packaging" / "presets" / f"{scope}.json").is_file():
        print(f"note: DiscoSim at {ds} has no build scopes (< 0.16): bundle not scoped")
        return None
    sys.path.insert(0, str(ds))
    from discosim.core import features
    prof = features.load_preset(scope, False)
    work.mkdir(parents=True, exist_ok=True); out = work / "_profile.json"
    out.write_text(json.dumps({k: prof[k] for k in ("scope", "window", "features", "content", "verify", "default_config")}, indent=1))
    print(f"DiscoSim profile: scope {scope}, features {prof['features']}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--discosim-root", default=os.environ.get("DISCOSIM_ROOT"))
    ap.add_argument("--out", default=None, help="bundle folder root (default: dist/ of the repo; on Windows with a deep repo "
                    "path a short folder, %%USERPROFILE%%\\simbench, because torch's files exceed the 260-character path limit)")
    ap.add_argument("--no-archive", action="store_true")
    a = ap.parse_args()
    repo_dist = ROOT / "dist"
    if a.out is None:
        a.out = str(repo_dist)
        if platform.system() == "Windows" and len(str(ROOT)) > 50:      # torch's deepest file adds ~190 characters
            a.out = os.environ.get("SIM_BENCH_BUILD_DIR", str(Path.home() / "simbench"))
            print(f"note: repo path is {len(str(ROOT))} characters deep; building in {a.out} (Windows 260-character path limit). "
                  f"The archive is copied to {repo_dist}.", flush=True)
    work_root = Path(a.out) / "_build" if Path(a.out) != repo_dist else ROOT / "build"
    ds = Path(a.discosim_root or ROOT.parent / "DiscoSim").resolve()
    if not (ds / "discosim" / "__init__.py").is_file():
        raise SystemExit(f"DiscoSim not found at {ds} (--discosim-root)")
    P = profile()
    osname = {"Windows": "windows", "Linux": "linux", "Darwin": "macos"}[platform.system()]
    arch = {"AMD64": "x64", "x86_64": "x64", "arm64": "arm64", "aarch64": "arm64"}.get(platform.machine(), platform.machine())
    name = f"{P['name']}-simbench-{osname}-{arch}"
    for env in P["envs"]:                                   # scene assets must be present to be bundled
        missing = [d for d in (ds / "assets" / "polyhaven").glob("*") if d.is_dir() and not any(p.suffix in (".png", ".jpg", ".glb", ".gltf", ".bin") for p in d.rglob("*"))]
        if missing:
            print(f"warning: Poly Haven folders without textures ({len(missing)}): run 'python -m discosim.env.assets {env}' in {ds}")
    data = [(ds / "discosim" / "sensors" / "registry.json", "discosim/sensors"), (ds / "discosim" / "env" / "specs", "discosim/env/specs"),
            (ds / "configs", "configs")]
    for sub in ("dad_bod", "mocap_cmu", "polyhaven", "props", *P.get("assets", [])):
        if (ds / "assets" / sub).is_dir():
            data.append((ds / "assets" / sub, f"assets/{sub}"))
    for f in P["data"]:
        if (ROOT / f).is_file():
            data.append((ROOT / f, str(Path(f).parent)))
        else:
            print(f"warning: {f} missing, not bundled")
    for f, dest in P.get("data_map", []):
        if (ROOT / f).is_file():
            data.append((ROOT / f, dest))
        else:
            print(f"warning: {f} missing, not bundled")
    for f, dest in P.get("ds_data", []):
        if (ds / f).is_file():
            data.append((ds / f, dest))
        else:
            print(f"warning: DiscoSim {f} missing, not bundled")
    if P.get("har_sim"):
        w = detector_weights()
        if w:
            data.append((w, "torch_hub/checkpoints"))
    baked = bake_profile(ds, P["scope"], ROOT / "build" / name)
    if baked:
        data.append((baked, "discosim"))
    args = ["--noconfirm", "--clean", "--onedir", "--console", "--name", "sim_bench",
            "--distpath", str(Path(a.out) / name), "--workpath", str(work_root / name), "--specpath", str(work_root),
            "--paths", str(ROOT), "--paths", str(HERE), "--paths", str(ds),
            "--collect-submodules", "discosim", "--hidden-import", "sim_source", "--hidden-import", "snapshots"]
    for pkg in P["packages"]:
        args += ["--collect-submodules", pkg]
    if P.get("har_sim"):                                  # --bench har_sim: the bench, the model code, torchvision's detector
        args += ["--paths", str(ROOT / "har_sim"), "--hidden-import", "har_sim_bench", "--hidden-import", "sim_bench"]
        for m in ("eval_har_sim", "train_har_sim", "har_sim_model", "person_boxes"):
            args += ["--hidden-import", m]
        import importlib.util
        if importlib.util.find_spec("torchvision"):
            args += ["--collect-submodules", "torchvision"]
        else:
            print("warning: torchvision not installed -> the har_sim benchmark (person detector) will not run in this bundle")
    for m in P.get("hidden", []):
        args += ["--hidden-import", m]
    for m in sorted(p.stem for p in ROOT.glob("*.py")):     # repo top-level modules (GUI, radar path, model)
        args += ["--hidden-import", m]
    import importlib.util
    for pkg in P["extra_collect"]:
        if importlib.util.find_spec(pkg) is None:          # e.g. no VTK wheel on this platform: radar-only bundle
            print(f"warning: {pkg} not installed -> not bundled; run the bundle with --camera off")
            continue
        args += ["--collect-all", pkg]
    for src, dst in data:
        args += ["--add-data", f"{src}{SEP}{dst}"]
    # ifxradarsdk: real-radar SDK, never used on simulated frames; its native libs break the frozen import (Jetson)
    for mod in ("ifxradarsdk", "sionna", "mitsuba", "drjit", "PySide6", "pyvistaqt", "pyqtgraph", "onnx", "tensorboard", "IPython", "jupyter", "notebook"):
        args += ["--exclude-module", mod]
    args.append(str(HERE / "sim_bench.py"))
    print("PyInstaller", " ".join(args[:12]), "...")
    import PyInstaller.__main__
    PyInstaller.__main__.run(args)
    out = Path(a.out) / name / "sim_bench"
    (out / "README.txt").write_text(f"{P['name']} simulation benchmark ({osname}-{arch}), DiscoSim {ds.name}\n\n"
                                    f"  {'sim_bench.exe' if osname == 'windows' else './sim_bench'} --minutes 3      (all benchmarks; --bench <name> for one)\n\n"
                                    "Reports: sim_bench_out/latest/index.html.  Options: --help.\n"
                                    + ("Headless Linux: run under xvfb-run for the RGB camera (or --camera off).\n" if P["name"] == "multimodalhar" else ""))
    if not a.no_archive:
        arc = shutil.make_archive(str(Path(a.out) / name), "zip" if osname == "windows" else "gztar", root_dir=out.parent, base_dir=out.name)
        if Path(a.out).resolve() != repo_dist.resolve():                 # short build folder: the archive also goes to dist/
            repo_dist.mkdir(parents=True, exist_ok=True)
            arc = shutil.copy2(arc, repo_dist / Path(arc).name)
        print("archive", arc)
    print("bundle", out)


if __name__ == "__main__":
    main()
