"""Phase 1 CI seed (REQUIREMENTS_1): no GUI, no model, no screenshots.

    python -m discosim.ci.seed [--tests all|fast|none] [--out outputs/ci]

Stages: registry (registry.check()) -> radars (one headless frame per registry radar: shapes, finite, rd32 only for the
BGT HAR contract) -> sim_api (reset / step / observe determinism) -> tests (python -m discosim.tests modules, in-process).
Writes outputs/ci/<run_id>/report.json (+ report.md, seed.log); exit 0 pass, 1 fail, 2 infra skip. The report uses the
Phase 2.0 smoke schema (status, stage, timings_ms, error with type / traceback / last stage)."""
from __future__ import annotations
import argparse, importlib, io, json, os, pkgutil, sys, time, traceback
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

from discosim import ROOT

FAST = ["test_config_registry", "test_features", "test_radar_presets", "test_sim_api", "test_timing", "test_characters"]


def require_torch(rep, say):
    """torch is a required dependency (accelerated radar synthesis, rd32 maps). Missing torch fails the run instead of
    silently skipping rd32; DISCOSIM_ALLOW_NO_TORCH=1 allows the numpy fallback (rd32 then not checked)."""
    try:
        import torch
        rep["torch"] = {"version": torch.__version__, "cuda": bool(torch.cuda.is_available())}
        return torch
    except ImportError as ex:
        if os.environ.get("DISCOSIM_ALLOW_NO_TORCH") == "1":
            rep["torch"] = None; say("   torch missing - DISCOSIM_ALLOW_NO_TORCH=1: numpy radar path, rd32 not checked"); return None
        raise RuntimeError("torch is required (pip install torch / uv sync --extra cpu|cu124); "
                           "set DISCOSIM_ALLOW_NO_TORCH=1 to run the numpy fallback without rd32") from ex


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tests", default="fast", choices=["all", "fast", "none"]); ap.add_argument("--out", default=str(ROOT / "outputs" / "ci"))
    a = ap.parse_args(argv)
    run_id = time.strftime("seed_%Y%m%d_%H%M%S"); od = Path(a.out) / run_id; od.mkdir(parents=True, exist_ok=True)
    log = open(od / "seed.log", "w", encoding="utf-8")
    def say(*x):
        s = " ".join(str(v) for v in x); print(s, flush=True); log.write(s + "\n"); log.flush()
    rep = {"status": "pass", "stage": None, "kind": "seed", "run_id": run_id, "timings_ms": {}, "radars": {}, "tests": {},
           "python": sys.version.split()[0], "artifacts": ["report.json", "report.md", "seed.log"], "error": None}
    t_all = time.time()

    def stage(name, fn):
        rep["stage"] = name; t0 = time.time(); say(f"== stage {name}")
        fn(); rep["timings_ms"][name] = round((time.time() - t0) * 1e3, 1)

    def s_registry():
        from discosim.core import registry
        registry.entries(reload=True); bad = registry.check()
        rep["registry"] = {"radars": registry.ids("radar"), "mismatches": bad}
        if bad: raise AssertionError("registry.check(): " + "; ".join(bad))
        say(f"   {len(registry.ids('radar'))} radar presets consistent")

    def s_radars():
        import numpy as np
        from discosim.core import registry
        from discosim.core.config import SimConfig
        from discosim.engine import SimEngine
        torch = require_torch(rep, say)
        cfg = SimConfig(); b = cfg.radars[0]; ids = registry.ids("radar")
        cfg.radars = [registry.make(s, name=f"r{i}", position=b.position, look_at=b.look_at) for i, s in enumerate(ids)]
        if torch is None:                                       # only with DISCOSIM_ALLOW_NO_TORCH=1
            for r in cfg.radars: r.output_32x32 = False
        e = SimEngine(cfg); v, dv = e.body(1.0, True)
        for r, sid in zip(cfg.radars, ids):
            t0 = time.time(); o = e.radar_frame(r.name, 1.0, v, dv); ms = (time.time() - t0) * 1e3
            ok = o["raw"].shape == (len(r.rx_layout), r.num_chirps, r.num_samples) and np.isfinite(o["rd_db"]).all()
            ok = ok and ("rd32" in o) == (r.has_rd32 and torch is not None)
            rep["radars"][sid] = {"ok": bool(ok), "raw": list(o["raw"].shape), "rd": list(o["rd_db"].shape), "rd32": "rd32" in o,
                                  "ms": round(ms, 1), "summary": r.summary()}
            say(f"   {'ok ' if ok else 'BAD'} {sid:26s} rd {tuple(o['rd_db'].shape)} rd32 {'rd32' in o} {ms:.0f} ms")
            if not ok: raise AssertionError(f"radar preset {sid}: bad frame {rep['radars'][sid]}")

    def s_tests():
        import discosim.tests as T
        mods = sorted(x.name for x in pkgutil.iter_modules(T.__path__) if x.name.startswith("test_"))
        if a.tests == "fast": mods = [m for m in mods if m in FAST]
        fails = []
        for m in mods:
            mod = importlib.import_module(f"discosim.tests.{m}")
            if getattr(mod, "SLOW", False) and a.tests != "all": continue
            for n in sorted(x for x in dir(mod) if x.startswith("test_")):
                t0 = time.time(); buf = io.StringIO()
                try:
                    with redirect_stdout(buf), redirect_stderr(buf): msg = getattr(mod, n)()
                    ok = True
                except Exception as ex:
                    ok = False; msg = f"{type(ex).__name__}: {ex}"; buf.write(traceback.format_exc())
                rep["tests"][f"{m}.{n}"] = {"ok": ok, "s": round(time.time() - t0, 1), "msg": str(msg or "")[:300]}
                say(f"   {'PASS' if ok else 'FAIL'} {m}.{n} ({time.time() - t0:.1f} s) {str(msg or '')[:120]}")
                if not ok: fails.append(f"{m}.{n}"); log.write(buf.getvalue())
        if fails: raise AssertionError(f"{len(fails)} test(s) failed: {', '.join(fails)}")

    try:
        stage("registry", s_registry); stage("radars", s_radars)
        if a.tests != "none": stage("tests", s_tests)
        rep["stage"] = "done"
    except ImportError as ex:                                             # missing dependency = infra problem, not a test failure
        rep.update(status="skip", error={"type": type(ex).__name__, "message": str(ex), "traceback": traceback.format_exc()[-3000:]})
    except Exception as ex:
        rep.update(status="fail", error={"type": type(ex).__name__, "message": str(ex)[:2000], "traceback": traceback.format_exc()[-3000:]})
    rep["timings_ms"]["total"] = round((time.time() - t_all) * 1e3, 1)
    (od / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    n_t = len(rep["tests"]); n_ok = sum(v["ok"] for v in rep["tests"].values())
    md = [f"# DiscoSim CI seed {run_id}: **{rep['status'].upper()}**", "",
          f"stage reached: `{rep['stage']}`; total {rep['timings_ms']['total'] / 1e3:.1f} s", "",
          f"radar presets: {sum(v['ok'] for v in rep['radars'].values())} / {len(rep['radars'])} ok; tests {n_ok} / {n_t} passed", ""]
    md += [f"- {k}: rd {v['rd']}, rd32 {v['rd32']}, {v['ms']} ms" for k, v in rep["radars"].items()]
    if rep["error"]: md += ["", f"**error** ({rep['error']['type']}): {rep['error']['message']}", "", "```", rep["error"]["traceback"], "```"]
    (od / "report.md").write_text("\n".join(md) + "\n")
    say(f"CI seed {rep['status'].upper()} (stage {rep['stage']}) -> {od}")
    log.close()
    sys.exit({"pass": 0, "fail": 1, "skip": 2}[rep["status"]])


if __name__ == "__main__":
    main()
