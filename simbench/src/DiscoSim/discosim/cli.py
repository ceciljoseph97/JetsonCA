"""DiscoSim command line: `discosim <command>` (installed script), `python -m discosim <command>`, and the release
bundle's executables (DiscoSim(.exe) = GUI, discosim-cli(.exe) = this CLI).

    discosim <command> ...               headless tools:
        version                          version + build info (commit, date, platform, torch) + build scope / features
        features                         this build: scope (full | gesture | multimodal | radar-only), window, features, content
        verify [--no-render] [--gui]     self-test of exactly what this build contains: libraries per feature, registry,
                                         one radar frame per radar preset, a short simulation (camera render when the
                                         build has optical sensors), forbidden libraries absent, optional GUI self-test
        gui [GUI options]                the simulator GUI (needs the 'gui' extra; also: discosim-gui, python main.py)
        seed | smoke | gesture-clips | timing-check | assets | model-session   the DiscoSim tools (--help each)
        -m <module> [args]               run any discosim module (used by the GUI for its helper processes)
Reports go to outputs/ (repository) or next to the executable (bundle)."""
from __future__ import annotations

import json
import multiprocessing
import os
import runpy
import sys
from pathlib import Path

TOOLS = {"seed": "discosim.ci.seed", "smoke": "discosim.ci.smoke", "gesture-clips": "discosim.tools.gesture_clips",
         "timing-check": "discosim.tools.timing_check", "assets": "discosim.env.assets", "model-session": "discosim.har.session_app"}
SCRIPTS = {"model_session.py": "discosim.har.session_app", "main.py": "discosim.gui.main_window"}


def _out_dir():
    from discosim import OUTPUTS                  # repository outputs/ or, in a bundle, next to the executable
    return Path(OUTPUTS)


def _fix_stdio():
    """Windowed executable: no console. Use inherited pipes if a parent passed them (GUI helper processes), else a log."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    for fd, name in ((1, "stdout"), (2, "stderr")):
        if getattr(sys, name) is None:
            try:
                os.fstat(fd); setattr(sys, name, open(fd, "w", buffering=1, closefd=False, encoding="utf-8", errors="replace"))
            except OSError:
                log = Path(sys.executable).resolve().parent / "outputs" / "discosim.log"; log.parent.mkdir(parents=True, exist_ok=True)
                setattr(sys, name, open(log, "a", buffering=1, encoding="utf-8", errors="replace"))


def build_info():
    import discosim
    info = {"version": discosim.__version__}
    p = Path(discosim.__file__).resolve().parent / "_build_info.json"
    if p.is_file():
        info.update(json.loads(p.read_text()))
    elif not getattr(sys, "frozen", False):          # dev install: describe the checkout
        import platform
        import subprocess
        def git(*a):
            try:
                return subprocess.run(["git", *a], cwd=discosim.ROOT, capture_output=True, text=True, timeout=10).stdout.strip() or None
            except Exception:
                return None
        info.update(commit=git("rev-parse", "HEAD"), branch=git("rev-parse", "--abbrev-ref", "HEAD"),
                    dirty=bool(git("status", "--porcelain", "--untracked-files=no")), build="dev (editable install)",
                    platform=f"{sys.platform}-{platform.machine().lower()}")
    return info


GATED = {"discosim.gui.main_window": ("gui", "the DiscoSim GUI"), "discosim.har.session_app": ("models", "model session"),
         "discosim.har.session": ("models", "model session"), "discosim.sionna.sim_radar": ("sionna", "Sionna RT")}


def run_module(mod, args, prog=None):
    sys.argv = [prog or mod] + list(args)
    if mod in GATED:                              # features this build may not have (scope / headless / extra missing)
        from discosim.core import features
        try:
            features.require(*GATED[mod])
        except features.FeatureDisabled as ex:
            print(ex, file=sys.stderr); return 3
    if mod == "discosim.gui.main_window":
        from discosim.gui.main_window import main
        return main()
    try:
        runpy.run_module(mod, run_name="__main__", alter_sys=True)
    except SystemExit as ex:
        return ex.code if isinstance(ex.code, int) else (0 if ex.code is None else 1)
    return 0


def verify(args):
    import argparse
    import time
    ap = argparse.ArgumentParser(prog="discosim verify", description="self-test of this DiscoSim installation / bundle")
    ap.add_argument("--no-render", action="store_true", help="skip the camera render (no OpenGL available)")
    ap.add_argument("--gui", action="store_true", help="also run the GUI self-test (needs a display)")
    ap.add_argument("--out", default=str(_out_dir() / "verify"))
    a = ap.parse_args(args)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rep = {"build": build_info(), "platform": sys.platform, "executable": sys.executable, "checks": {}, "status": "pass",
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    b = rep["build"]
    print(f"DiscoSim {b.get('version')} ({(b.get('commit') or '?')[:10]}{' +changes' if b.get('dirty') else ''}, {b.get('platform', sys.platform)})", flush=True)

    def check(name, fn):
        t0 = time.time(); print(f"== {name}", flush=True)
        try:
            code = fn(); ok = code in (0, None)
        except Exception as ex:
            code, ok = f"{type(ex).__name__}: {ex}", False
        rep["checks"][name] = {"ok": ok, "code": code, "s": round(time.time() - t0, 1)}
        print(f"   {'OK' if ok else 'FAIL'} {name} ({rep['checks'][name]['s']} s){'' if ok else ' -> ' + str(code)}", flush=True)

    from discosim.core import features
    prof = features.profile(); rep["profile"] = features.summary(); want = set(prof["features"])
    print(f"build scope {prof['scope']}, {'window' if prof['window'] else 'headless'}, features: {', '.join(sorted(want)) or 'radar core only'}", flush=True)

    def imports():
        import numpy, scipy, cv2, yaml, torch  # noqa: F401  (torch: every build, accelerator performance)
        rep["versions"] = {"numpy": numpy.__version__, "torch": torch.__version__, "opencv": cv2.__version__,
                           "cuda": torch.cuda.is_available()}
        bad = {n: features.missing(n) for n in sorted(want & {"render", "gui", "webcam"}) if features.missing(n)}
        if bad:
            return "libraries missing for this build's features: " + "; ".join(f"{n}: {', '.join(m)}" for n, m in bad.items())
        if "render" in want:
            import pyvista; rep["versions"]["pyvista"] = pyvista.__version__
        if "gui" in want:
            import PySide6; rep["versions"]["pyside6"] = PySide6.__version__
    check("imports (torch + this build's feature libraries)", imports)

    def absent():                                # a trimmed bundle must not carry what its profile excludes
        if not getattr(sys, "frozen", False):
            return None                          # development install: extras may be installed for other work
        import importlib.util
        groups = {"gui": ["PySide6", "pyvistaqt", "pyqtgraph"], "render": ["pyvista", "vtkmodules"], "models": ["onnxruntime"],
                  "sionna": ["sionna", "mitsuba"]}
        found = [m for f, mods in groups.items() if f not in want for m in mods if importlib.util.find_spec(m) is not None]
        return f"bundle carries libraries outside its profile: {', '.join(found)}" if found else None
    check("excluded libraries absent", absent)
    check("seed (registry + one radar frame per radar preset of this build)",
          lambda: run_module("discosim.ci.seed", ["--tests", "none", "--out", str(out / "seed")]))
    v = prof.get("verify") or {}
    preset = v.get("preset") or "configs/presets/241randomwalk.yaml"
    render = "off" if (a.no_render or "optical" not in want) else "require"
    check(f"smoke ({Path(preset).stem}, {v.get('seconds', 4)} s{', camera render' if render == 'require' else ', radar only'})",
          lambda: run_module("discosim.ci.smoke", ["--preset", preset, "--seconds", str(v.get("seconds", 4)), "--model", "off",
                                                    "--scenario", v.get("scenario", "random_walk"),
                                                    "--render", render, "--out", str(out / "smoke"), "--timeout", "600"]))
    if a.gui:      # the GUI self-test needs a window build and a display
        if "gui" not in want:
            rep["checks"]["GUI self-test"] = {"ok": False, "code": "headless build: no GUI", "s": 0}; print("   FAIL GUI self-test: headless build")
        else:
            check("GUI self-test", lambda: run_module("discosim.gui.main_window", ["--selftest", str(out / "gui_selftest.png")]))
    rep["status"] = "pass" if all(c["ok"] for c in rep["checks"].values()) else "fail"
    (out / "verify_report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(f"VERIFY {rep['status'].upper()} -> {out / 'verify_report.json'}", flush=True)
    return 0 if rep["status"] == "pass" else 1


def gui_main():
    """`discosim-gui` script: the simulator GUI."""
    multiprocessing.freeze_support()
    return run_module("discosim.gui.main_window", sys.argv[1:], prog="discosim-gui")


def main(argv=None):
    multiprocessing.freeze_support()            # the GUI spawns sensor processes
    _fix_stdio()
    args = list(sys.argv[1:] if argv is None else argv)
    gui_exe = getattr(sys, "frozen", False) and Path(sys.executable).stem.lower() == "discosim"
    if args[:1] == ["-m"] and len(args) >= 2:                       # GUI helper processes: sys.executable -m discosim.tools.x
        return run_module(args[1], args[2:])
    if args and Path(args[0]).name in SCRIPTS and Path(args[0]).suffix == ".py":     # GUI: sys.executable model_session.py ...
        return run_module(SCRIPTS[Path(args[0]).name], args[1:], prog=args[0])
    cmd = args[0] if args else ("gui" if gui_exe else "help")
    if cmd in ("help", "-h", "--help"):
        print(__doc__); return 0
    if cmd in ("version", "--version"):
        from discosim.core import features
        print(json.dumps({**build_info(), "profile": features.summary()}, indent=1)); return 0
    if cmd == "features":
        from discosim.core import features
        print(json.dumps(features.summary(), indent=1)); return 0
    if cmd == "verify":
        return verify(args[1:])
    if cmd == "gui":
        return run_module("discosim.gui.main_window", args[1:], prog="DiscoSim")
    if cmd in TOOLS:
        return run_module(TOOLS[cmd], args[1:], prog=f"discosim {cmd}")
    if gui_exe and cmd.startswith("-"):                               # DiscoSim.exe --config x.yaml
        return run_module("discosim.gui.main_window", args, prog="DiscoSim")
    print(f"unknown command {cmd!r}\n"); print(__doc__); return 2


if __name__ == "__main__":
    sys.exit(main())
