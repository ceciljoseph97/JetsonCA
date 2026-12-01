"""CI / CD smoke run (REQUIREMENTS_1 Phase 2.0): boot -> preset -> sim -> model -> bench -> capture -> report, headless.

    python -m discosim.ci.smoke [--preset configs/presets/241randomwalk.yaml] [--scenario random_walk|preset] [--seconds 6]
                                [--model auto|require|off] [--render auto|require|off] [--timeout 900] [--out outputs/ci]
    run_ci_smoke.bat ...            (Windows, conda env)        DiscoSimSmoke.exe ...   (frozen build, scripts/ci/build_smoke_exe.bat)

Exit codes: 0 pass, 1 fail (assert / exception / timeout), 2 infrastructure skip (a required part is missing: --model require
without weights, --render require without OpenGL, missing package). Artifacts in outputs/ci/smoke_<time>/ (kept on failure):
report.json (schema below), report.md, smoke.log, scene.png (top view: room, path, radars), rd_<radar>.png, rgb.png.
--model auto: missing weights / no rd32 source -> model "skip" (run still passes); require (or CI=1 + DISCOSIM_REQUIRE_MODEL=1)
-> exit 2. --render auto: no OpenGL -> rgb "skip"; require -> exit 2. --inject-failure <stage>: deliberate failure (CI check).

report.json: {status, stage, preset, scenario, seed, timings_ms {boot, preset, sim, model, bench, capture, total},
cpu {rss_mb, sim_fps_eq, step_ms, radar_ms {...}}, gpu (null | {name, mem_alloc_mb, mem_peak_mb, util_pct}), model {backend,
latency_ms, ok, status, top, ...}, artifacts [...], error (null | {type, message, traceback, stage}), versions {...}}"""
from __future__ import annotations
import argparse, json, os, platform, sys, threading, time, traceback
from pathlib import Path

STAGES = ("boot", "preset", "sim", "model", "bench", "capture")


class Skip(Exception):
    """a required part of the environment is missing -> exit 2"""


def _default_out():
    if getattr(sys, "frozen", False): return Path(sys.executable).resolve().parent / "outputs" / "ci"    # next to DiscoSimSmoke.exe
    from discosim import ROOT
    return ROOT / "outputs" / "ci"


def _rss_mb():
    try:
        import psutil; return round(psutil.Process().memory_info().rss / 2 ** 20, 1)
    except Exception:
        try:
            import resource; return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)      # Linux: kB
        except Exception: return None


def _gpu():
    out = None
    try:
        import torch
        if torch.cuda.is_available():
            out = {"name": torch.cuda.get_device_name(0), "mem_alloc_mb": round(torch.cuda.memory_allocated() / 2 ** 20, 1),
                   "mem_peak_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1), "util_pct": None}
    except Exception: pass
    try:
        import pynvml; pynvml.nvmlInit(); h = pynvml.nvmlDeviceGetHandleByIndex(0)
        out = out or {"name": pynvml.nvmlDeviceGetName(h), "mem_alloc_mb": None, "mem_peak_mb": None}
        out["util_pct"] = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
    except Exception: pass
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--preset", default="configs/presets/241randomwalk.yaml")
    ap.add_argument("--scenario", default="random_walk", choices=["random_walk", "preset"])
    ap.add_argument("--seconds", type=float, default=15.0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-unseen", action="store_true", help="do not fail when no radar ever sees the body")
    ap.add_argument("--model", default="auto", choices=["auto", "require", "off"]); ap.add_argument("--model-config", default="configs/model_config.yaml")
    ap.add_argument("--render", default="auto", choices=["auto", "require", "off"])
    ap.add_argument("--timeout", type=float, default=900.0, help="hard limit in s (fail with the last stage)")
    ap.add_argument("--out", default=None); ap.add_argument("--inject-failure", default=None, choices=STAGES)
    a = ap.parse_args(argv)
    if os.environ.get("CI") == "1" and os.environ.get("DISCOSIM_REQUIRE_MODEL") == "1": a.model = "require"
    run_id = time.strftime("smoke_%Y%m%d_%H%M%S"); od = Path(a.out or _default_out()) / run_id; od.mkdir(parents=True, exist_ok=True)
    log = open(od / "smoke.log", "w", encoding="utf-8"); lock = threading.Lock()
    def say(*x):
        s = " ".join(str(v) for v in x)
        with lock: print(s, flush=True); log.write(s + "\n"); log.flush()
    rep = {"status": "pass", "stage": "boot", "kind": "smoke", "run_id": run_id, "preset": a.preset, "scenario": a.scenario, "seed": a.seed,
           "seconds": a.seconds, "timings_ms": {}, "cpu": {}, "gpu": None, "model": {"status": "pending"}, "capture": {}, "artifacts": [],
           "error": None, "versions": {"python": sys.version.split()[0], "os": platform.platform(), "frozen": bool(getattr(sys, "frozen", False))}}
    t_all = time.time(); done = threading.Event()

    def write():
        rep["timings_ms"]["total"] = round((time.time() - t_all) * 1e3, 1)
        rep["artifacts"] = sorted(p.name for p in od.iterdir() if p.is_file() and p.name not in ("report.json", "report.md")) + ["report.json", "report.md"]
        (od / "report.json").write_text(json.dumps(rep, indent=1, default=str))
        m = rep["model"]; c = rep["cpu"]
        md = [f"# DiscoSim CI smoke {run_id}: **{rep['status'].upper()}**", "",
              f"preset `{rep['preset']}`, scenario `{rep['scenario']}` (seed {rep['seed']}), {rep['seconds']:g} s simulated; last stage `{rep['stage']}`", "",
              "| stage | ms |", "|---|---|"] + [f"| {k} | {v} |" for k, v in rep["timings_ms"].items()] + ["",
              f"CPU: RSS {c.get('rss_mb')} MB, step {c.get('step_ms')} ms, sim speed {c.get('sim_fps_eq')} x real time, radar {c.get('radar_ms')}",
              f"GPU: {rep['gpu'] or 'none'}", f"Model: {m.get('status')} - {m.get('backend', '')} {m.get('reason', '')} latency {m.get('latency_ms')} ms "
              f"top {m.get('top')}", f"Capture: {rep['capture']}", "", "Artifacts: " + ", ".join(rep["artifacts"])]
        if rep["error"]: md += ["", f"**error at stage `{rep['error']['stage']}`** ({rep['error']['type']}): {rep['error']['message']}", "", "```", rep["error"]["traceback"], "```"]
        (od / "report.md").write_text("\n".join(md) + "\n")

    def watchdog():
        if not done.wait(a.timeout):
            rep.update(status="fail", error={"type": "Timeout", "message": f"no result after {a.timeout:.0f} s", "traceback": "", "stage": rep["stage"]})
            say(f"TIMEOUT at stage {rep['stage']} after {a.timeout:.0f} s"); write(); log.close(); os._exit(1)
    threading.Thread(target=watchdog, daemon=True).start()

    def stage(name):
        rep["stage"] = name; say(f"== {name}")
        if a.inject_failure == name: raise RuntimeError(f"injected failure at stage '{name}' (--inject-failure)")
    S = {}
    try:
        # ---------------------------------------------------------------- boot
        t0 = time.time(); stage("boot")
        import numpy as np, discosim
        from discosim.core.config import SimConfig
        from discosim.engine import SimEngine
        rep["versions"].update(discosim=discosim.__version__, numpy=np.__version__)
        try:
            import torch; rep["versions"]["torch"] = torch.__version__; rep["versions"]["cuda"] = torch.cuda.is_available()
        except Exception: rep["versions"]["torch"] = None
        try:
            from discosim.core.devices import summary
            rep["devices"] = summary(None, gl=False, sionna=False)
        except Exception as ex: rep["devices"] = [f"probe failed: {ex}"]
        rep["timings_ms"]["boot"] = round((time.time() - t0) * 1e3, 1); say("  ", rep["versions"])
        # ---------------------------------------------------------------- preset + scenario
        t0 = time.time(); stage("preset")
        from discosim import resolve
        pp = resolve(a.preset)
        if not Path(pp).exists(): raise FileNotFoundError(f"preset {a.preset} not found")
        cfg = SimConfig.load(pp)
        from discosim.ci.seed import require_torch
        if require_torch(rep, say) is None:                           # only with DISCOSIM_ALLOW_NO_TORCH=1
            for r in cfg.radars: r.output_32x32 = False
        e = SimEngine(cfg)
        if a.scenario == "random_walk":
            from discosim.scenarios.random_walk import random_walk_spec
            spec = random_walk_spec(e.env, np.random.default_rng(a.seed), radar_xy=cfg.radars[0].position[:2])
        else:
            spec = cfg.scenario
            if not spec: raise ValueError(f"{a.preset} has no scenario (use --scenario random_walk)")
        scn = e.set_scenario(spec); a.seconds = min(a.seconds, scn.duration)
        rep["preset_info"] = {"environment": e.env.name, "radars": [f"{r.name}:{r.sensor_id}" for r in cfg.radars],
                              "character": cfg.character_glb, "scenario_s": round(scn.duration, 2), "labels": sorted({l["label"] for l in scn.labels()})}
        rep["timings_ms"]["preset"] = round((time.time() - t0) * 1e3, 1); say("  ", rep["preset_info"])
        # ---------------------------------------------------------------- sim (discrete contract)
        t0 = time.time(); stage("sim")
        e.reset(seed=a.seed); dt = 1.0 / max(r.frame_rate_hz for r in cfg.radars); n = max(1, int(round(a.seconds / dt)))
        names = [r.name for r in cfg.radars]; rd32 = {k: [] for k in names}; last = {}; step_ms = []; radar_ms = {k: [] for k in names}; labels = []
        seen = {k: 0 for k in names}; best = {}
        for _ in range(n):
            ts = time.perf_counter(); e.step(dt=dt); v, dv = e.body(e.t, True)
            for nm in names:
                tr = time.perf_counter(); o = e.radar_frame(nm, e.t, v, dv); radar_ms[nm].append((time.perf_counter() - tr) * 1e3)
                if not np.isfinite(o["rd_db"]).all(): raise AssertionError(f"{nm}: non-finite range-Doppler at t={e.t:.2f}")
                if o.get("rd32") is not None: rd32[nm].append(o["rd32"])
                last[nm] = o; seen[nm] += o["n_scatterers"] > 0
                if _ >= 3 and o["n_scatterers"] >= best.get(nm, ({}, -1, ""))[1]: best[nm] = (o, o["n_scatterers"], e.labels_at(e.t))
            labels.append(e.labels_at(e.t)); step_ms.append((time.perf_counter() - ts) * 1e3)
        sim_s = time.time() - t0
        S.update(e=e, names=names, rd32=rd32, last=last, labels=labels, n=n, dt=dt, best=best)
        rep["radar_body_seen_frac"] = {k: round(seen[k] / n, 2) for k in names}
        if not any(seen.values()) and not a.allow_unseen:
            raise AssertionError(f"no radar saw the body in {n} frames (radar poses vs scenario?) - --allow-unseen to accept")
        rep["cpu"].update(step_ms=round(float(np.mean(step_ms)), 1), sim_fps_eq=round(n * dt / max(sim_s, 1e-9), 2),
                          radar_ms={k: round(float(np.mean(v)), 1) for k, v in radar_ms.items()}, frames=n)
        rep["timings_ms"]["sim"] = round(sim_s * 1e3, 1); say(f"   {n} steps of {dt * 1e3:.0f} ms, {rep['cpu']['sim_fps_eq']} x real time, labels {sorted(set(labels))}, "
                                                               f"body seen by {rep['radar_body_seen_frac']}")
        # ---------------------------------------------------------------- model
        t0 = time.time(); stage("model")
        rep["model"] = _model(a, S, say)
        if rep["model"]["status"] == "skip" and a.model == "require": raise Skip(f"model required but skipped: {rep['model'].get('reason')}")
        if rep["model"]["status"] == "fail": raise AssertionError(f"model: {rep['model'].get('reason')}")
        rep["timings_ms"]["model"] = round((time.time() - t0) * 1e3, 1)
        # ---------------------------------------------------------------- bench
        t0 = time.time(); stage("bench")
        rep["cpu"]["rss_mb"] = _rss_mb(); rep["cpu"]["threads"] = os.cpu_count(); rep["gpu"] = _gpu()
        rep["timings_ms"]["bench"] = round((time.time() - t0) * 1e3, 1); say("  ", rep["cpu"], "GPU", rep["gpu"])
        # ---------------------------------------------------------------- capture
        t0 = time.time(); stage("capture")
        rep["capture"] = _capture(a, S, od, say)
        if rep["capture"].get("rgb", "").startswith("skip") and a.render == "require": raise Skip(f"render required: {rep['capture']['rgb']}")
        rep["timings_ms"]["capture"] = round((time.time() - t0) * 1e3, 1)
        rep["stage"] = "done"
    except Skip as ex:
        rep.update(status="skip", error={"type": "Skip", "message": str(ex), "traceback": "", "stage": rep["stage"]})
    except ImportError as ex:
        rep.update(status="skip", error={"type": type(ex).__name__, "message": str(ex), "traceback": traceback.format_exc()[-4000:], "stage": rep["stage"]})
    except Exception as ex:
        rep.update(status="fail", error={"type": type(ex).__name__, "message": str(ex)[:2000], "traceback": traceback.format_exc()[-4000:], "stage": rep["stage"]})
    done.set()
    if rep["error"]: say(f"ERROR at {rep['error']['stage']}: {rep['error']['type']}: {rep['error']['message']}")
    write(); say(f"SMOKE {rep['status'].upper()} -> {od}"); log.close()
    return {"pass": 0, "fail": 1, "skip": 2}[rep["status"]]


def _model(a, S, say):
    import numpy as np
    from discosim import resolve
    if a.model == "off": return {"status": "skip", "reason": "--model off"}
    from discosim.core import features
    if not features.has("models"):                                   # trimmed build: no model attachment
        if a.model == "require": raise features.FeatureDisabled(features.why_not("models"))
        return {"status": "skip", "reason": features.why_not("models")}
    try:
        from discosim.har.session import load_model_config, HarSession
        mc = load_model_config(resolve(a.model_config))
    except Exception as ex:
        return {"status": "skip", "reason": f"model config: {ex}"}
    mp = resolve(mc["model_path"]); out = {"backend": mc.get("framework"), "name": mc.get("name"), "model_path": str(mc["model_path"])}
    if not Path(mp).exists(): return {**out, "status": "skip", "reason": f"weights not found: {mc['model_path']}"}
    rd_bind = [b for b in mc["inputs"] if b["kind"] == "rd32"]
    src = rd_bind[0].get("source") if rd_bind else None
    if not rd_bind or not S["rd32"].get(src): return {**out, "status": "skip", "reason": f"no rd32 frames from '{src}' (non-BGT radar or no torch)"}
    try:
        sess = HarSession(mc)
    except Exception as ex:
        return {**out, "status": "fail", "reason": f"load: {type(ex).__name__}: {ex}"}
    frames = S["rd32"][src]; seq = sess.seq; padded = len(frames) < seq
    if padded: frames = [frames[0]] * (seq - len(frames)) + frames             # short smoke run: repeat the first frame
    cam_note = None; lat = []; probs = None
    for i, f in enumerate(frames):
        sample = {}
        for b in sess.inputs:
            if b["kind"] == "rd32": sample[b["name"]] = f
            elif b["kind"] == "rgb": sample[b["name"]] = np.zeros((112, 112, 3), np.uint8); cam_note = "camera input zeros (smoke)"
            elif b["kind"] == "thermal": sample[b["name"]] = np.full((112, 112), 21.0, np.float32)
            else: sample[b["name"]] = np.zeros((112, 112), np.float32)
        t0 = time.perf_counter(); p = sess.push(sample); dtm = (time.perf_counter() - t0) * 1e3
        if p is not None: probs = p; lat.append(dtm)
    if probs is None or not np.isfinite(probs).all(): return {**out, "status": "fail", "reason": "no finite output"}
    k = int(np.argmax(probs))
    say(f"   {mc.get('framework')} on {sess.device}: top {sess.labels[k]} ({probs[k]:.2f}), latency {np.median(lat):.1f} ms")
    return {**out, "status": "pass", "ok": True, "device": sess.device, "latency_ms": round(float(np.median(lat)), 2), "inferences": len(lat),
            "window": seq, "window_padded": padded, "top": sess.labels[k], "p_top": round(float(probs[k]), 3),
            "classes": list(sess.labels), "note": cam_note}


def _capture(a, S, od, say):
    import numpy as np
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    e = S["e"]; out = {}
    for nm in S["names"]:
        o, nsc, lab = S["best"].get(nm, (S["last"][nm], 0, S["labels"][-1])); fig, ax = plt.subplots(figsize=(4, 3.4))
        ra, va = e.dsp[nm].range_axis, e.dsp[nm].vel_axis
        ax.imshow(o["rd_db"], aspect="auto", origin="lower", extent=[va[0], va[-1], ra[0], ra[-1]], cmap="magma", vmin=o["rd_db"].max() - 40)
        ax.set_xlabel("velocity (m/s)"); ax.set_ylabel("range (m)"); ax.set_title(f"{nm} t={o['t']:.1f}s [{lab}] {nsc} body facets seen", fontsize=9)
        fig.tight_layout(); fig.savefig(od / f"rd_{nm}.png", dpi=90); plt.close(fig)
    out["rd"] = f"{len(S['names'])} png"
    try:                                                                    # top view of the scene (no OpenGL needed)
        fig, ax = plt.subplots(figsize=(5, 5))
        for ob in e.env.objects:
            if ob.bounds is None or ob.room in ("ceiling",): continue
            lo, hi = np.asarray(ob.bounds[0]), np.asarray(ob.bounds[1])
            ax.add_patch(plt.Rectangle(lo[:2], *(hi - lo)[:2], fill=ob.room == "floor", alpha=0.15 if ob.room == "floor" else 0.6, lw=0.6,
                                       ec="k", fc="#ccc" if ob.room == "floor" else "#8899aa"))
        P = e.source.path_points(0.1) if hasattr(e.source, "path_points") else None
        if P is not None and len(P): ax.plot(P[:, 0], P[:, 1], "C1-", lw=1.5, label="path")
        for r in e.cfg.radars:
            ax.plot(*r.position[:2], "r^"); ax.annotate(r.name, r.position[:2], fontsize=7)
        ax.set_aspect("equal"); ax.autoscale(); ax.set_title(f"{e.env.name}: scenario + radars", fontsize=9)
        fig.tight_layout(); fig.savefig(od / "scene.png", dpi=90); plt.close(fig); out["scene"] = "png"
    except Exception as ex: out["scene"] = f"skip: {ex}"
    if a.render == "off": out["rgb"] = "skip: --render off"; return out
    try:
        img = e.render_camera(t=e.t)
        from PIL import Image
        Image.fromarray(np.asarray(img, np.uint8)).save(od / "rgb.png"); out["rgb"] = f"png {np.asarray(img).shape}"
        if float(np.asarray(img).std()) < 1.0: out["rgb"] += " (warning: flat image)"
    except Exception as ex:
        out["rgb"] = f"skip: no OpenGL rendering ({type(ex).__name__}: {str(ex)[:150]})"; say("   rgb", out["rgb"])
    return out


if __name__ == "__main__":
    sys.exit(main())
