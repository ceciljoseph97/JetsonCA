"""Per-component accelerator benchmark (also on a Jetson / a PC without GPU / a model-only box).

    python -m discosim.tools.bench_devices                 # everything this machine can run
    python -m discosim.tools.bench_devices --only model    # model sessions only (no OpenGL / Sionna needed, e.g. Jetson)
    python -m discosim.tools.bench_devices --sionna        # + a short Sionna RT export per Dr.Jit backend (slow)
Measures each component on every device it can use (median / p90 over --reps), then checks the real-time budget of the
current simulation config (radars x frame rate, camera monitor, model at its trigger rate).
Writes outputs/bench/devices_<host>_<date>.json and .md."""
from __future__ import annotations
import argparse, json, subprocess, sys, time
from pathlib import Path
import numpy as np

from discosim import ROOT, CONFIGS, resolve as rpath
from discosim.core.devices import probe, resolve


def timeit(fn, reps, warm=2, sync=None):
    for _ in range(warm): fn()
    if sync: sync()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn()
        if sync: sync()
        ts.append((time.perf_counter() - t0) * 1e3)
    return {"median_ms": round(float(np.median(ts)), 2), "p90_ms": round(float(np.percentile(ts, 90)), 2), "n": reps}


def cuda_sync():
    try:
        import torch
        if torch.cuda.is_available(): torch.cuda.synchronize()
    except Exception:
        pass


def bench_sim(cfg, reps, gl):
    from discosim.engine import SimEngine
    from discosim.sensors.radar.fast import FastRadar
    from discosim.sensors.radar.dsp import RadarDSP
    e = SimEngine(cfg)
    e.set_scenario({"start": {"pos": [3.4, 0.15], "heading_deg": 180.0}, "steps": [{"action": "walk_slow", "target": [1.5, 0.2]}], "pad_end_s": 0.5})
    out = {}
    ts = np.linspace(0.3, e.duration - 0.3, reps + 2)
    k = iter(range(10 ** 9))
    out["pose (CPU)"] = timeit(lambda: e.body(float(ts[next(k) % len(ts)]), True), reps)
    v, dv = e.body(1.0, True); r = e.cfg.radars[0]
    devs = ["cpu"] + (["cuda"] if (probe(False).get("torch") or {}).get("cuda") else [])
    for d in devs:
        fr = FastRadar(r, e.avatar.tris, e.static_facets, planes=e.env.planes(r.multipath_planes), occluders=e.env.occluders(), device=d)
        fr.frame(v, dv)                                                    # static room cube once
        out[f"radar frame, 1 radar ({d})"] = timeit(lambda: fr.frame(v, dv), reps, sync=cuda_sync if d == "cuda" else None)
        sc = fr.scatterers(v, dv)
        out[f"  of which IF synthesis ({d})"] = timeit(lambda: fr._synth(sc["tau"], sc["a"], sc["fd"]), reps, sync=cuda_sync if d == "cuda" else None)
    raw, _ = e.radars[r.name].frame(v, dv); dsp = RadarDSP(r)
    out["radar DSP: RD + 32x32 + points (CPU)"] = timeit(lambda: dsp.process(raw, want_points=True), reps)
    if gl:
        g = (probe(True).get("opengl") or {}).get("renderer", "?")
        for kind, c in (("rgb", cfg.camera), ("depth", cfg.depth), ("thermal", cfg.thermal)):
            if kind != "rgb" and not c.enabled: continue
            out[f"render {kind} {c.width}x{c.height} (OpenGL: {g})"] = timeit(lambda: e.render_camera(verts=v, kind=kind), reps)
    return out


def bench_sionna(cfg, backends):
    """Short Sionna RT export (3 radar frames) per backend in a subprocess; -> ms per frame."""
    from discosim.engine import SimEngine
    out = {}
    for b in backends:
        cfg.devices = {**(cfg.devices or {}), "sionna": b}; e = SimEngine(cfg)
        e.set_scenario({"start": {"pos": [3.4, 0.15], "heading_deg": 180.0}, "steps": [{"action": "walk_slow", "target": [2.6, 0.2]}], "pad_end_s": 0.2})
        dst = ROOT / "outputs" / "bench" / f"sionna_{b}"; t0 = time.time()
        try:
            e.export_sionna(dst, 0, duration=1.0, label=f"bench_{b}", rays=3e5, wait=True)
            n = sum(int(np.floor(1.0 * r.frame_rate_hz + 1e-9)) for r in cfg.radars) // len(cfg.radars)
            out[f"Sionna RT export, per frame, {len(cfg.radars)} radars ({b})"] = {"median_ms": round((time.time() - t0) * 1e3 / max(n, 1), 1),
                                                                             "note": f"{n} frames incl. scene load"}
        except Exception as ex:
            out[f"Sionna RT export ({b})"] = {"error": str(ex).splitlines()[-1][:160]}
    return out


def bench_models(reps, window=None):
    """Every model file in models/pretrained + the configured checkpoint, on every device / provider available."""
    from discosim.har.session import HarSession, load_model_config
    import copy, torch
    base = load_model_config(CONFIGS / "model_config.yaml"); out = {}
    cands = [("crossattention", base["model_path"])]
    for p in sorted((ROOT / "models" / "pretrained").glob("*")):
        if p.suffix == ".onnx": cands.append(("onnx", str(p)))
        elif p.name.endswith(".ts.pt"): cands.append(("torchscript", str(p)))
    devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    ref = None
    for fw, path in cands:
        for d in devs:
            c = copy.deepcopy(base); c["framework"] = fw; c["model_path"] = path; c["device"] = d
            if fw != "crossattention":
                c["output_classes"] = c.get("output_classes") or ["snapping", "walking", "waving"]
            try:
                s = HarSession(c)
            except Exception as ex:
                out[f"model {fw} ({d})"] = {"error": str(ex).splitlines()[0][:160]}; continue
            if ref is None: ref = s
            rng = np.random.default_rng(0)
            def sample():
                smp = {}
                for b in s.inputs:
                    if b["kind"] == "rd32": smp[b["name"]] = rng.random((3, 32, 32)).astype(np.float32)
                    elif b["kind"] == "rgb": smp[b["name"]] = (rng.random((224, 224, 3)) * 255).astype(np.uint8)
                    else: smp[b["name"]] = rng.random((120, 160)).astype(np.float32) * 20 + 15
                return smp
            key = f"model {s.name} [{fw}] window {s.seq} ({s.device})"
            try:
                for _ in range(s.seq): s.push(sample())                   # fill the window
                out[key] = timeit(lambda: s.push(sample()), reps, sync=cuda_sync if s.device == "cuda" else None)
            except Exception as ex:                                       # e.g. a TorchScript traced on CUDA run on CPU
                msg = str(ex).strip().splitlines()[-1][:140]
                out[key] = {"error": msg + (" (TorchScript traced on CUDA: re-export on this device, or use ONNX)" if fw == "torchscript" else "")}
    return out


def budget(cfg, res, model_key=None):
    """Real-time check for the current config: share of one second each component needs."""
    rows = []; rad_rate = sum(r.frame_rate_hz for r in cfg.radars)
    def get(prefix):
        ks = [k for k in res if k.startswith(prefix) and "median_ms" in res[k]]
        return {k: res[k]["median_ms"] for k in ks}
    for k, ms in get("radar frame").items():
        rows.append((f"{len(cfg.radars)} radars x {cfg.radars[0].frame_rate_hz:g} Hz, {k.split('(')[-1].rstrip(')')}", ms, rad_rate))
    for k, ms in get("radar DSP").items(): rows.append(("DSP for all radars", ms, rad_rate))
    for k, ms in get("pose").items(): rows.append(("pose at the radar frames", ms, rad_rate))
    for k, ms in get("render rgb").items(): rows.append(("RGB monitor at 30 fps", ms, 30.0))
    for k, ms in get("render thermal").items(): rows.append(("thermal monitor at 30 fps", ms, 30.0))
    for k, ms in get("model").items(): rows.append((f"{k} at {cfg.radars[0].frame_rate_hz:g} Hz", ms, cfg.radars[0].frame_rate_hz))
    return [{"what": w, "ms": ms, "rate_hz": hz, "load_percent": round(ms * hz / 10, 1), "real_time": ms * hz < 1000} for w, ms, hz in rows]


def recommend(info, res, cfg, bud):
    """Calibration result: which device to use per component on this machine, and what to change if not real time."""
    rec = []
    def med(k): return res[k]["median_ms"] if k in res and "median_ms" in res[k] else None
    rc, rg = med("radar frame, 1 radar (cpu)"), med("radar frame, 1 radar (cuda)")
    if rc is not None:
        best = "cuda" if rg is not None and rg < rc else "cpu"
        rec.append(f"radar fast model: devices.radar = {best}  (cpu {rc} ms, cuda {rg if rg is not None else '-'} ms per radar frame)")
        per = min(x for x in (rc, rg) if x is not None)
        rate = cfg.radars[0].frame_rate_hz if cfg.radars else 3.0
        rec.append(f"  -> about {int(1000 / (per * rate))} radars at {rate:g} Hz fit in real time on one process (now {len(cfg.radars)})")
    og = info.get("opengl") or {}
    if og.get("software"): rec.append(f"render: OpenGL is software ({og.get('renderer')}) - expect slow camera monitors; lower monitor size / 3D view Hz")
    elif og.get("renderer"): rec.append(f"render: OpenGL on {og.get('renderer')}" + ("" if og.get("same_gpu_as_cuda", True) else " (integrated GPU, not the CUDA one: set the NVIDIA GPU for python.exe in the OS graphics settings)"))
    rgb = next((v["median_ms"] for k, v in res.items() if k.startswith("render rgb") and "median_ms" in v), None)
    if rgb: rec.append(f"  -> RGB monitor up to ~{int(1000 / rgb)} fps from its render process; recording RGB costs {rgb} ms per frame")
    models = {k: v["median_ms"] for k, v in res.items() if k.startswith("model ") and "median_ms" in v}
    if models:
        k = min(models, key=models.get); rec.append(f"model session: fastest here is {k}: {models[k]} ms per decision")
        rate = cfg.radars[0].frame_rate_hz if cfg.radars else 3.0
        if models[k] * rate > 800: rec.append(f"  -> too slow for {rate:g} Hz: set inference_every > 1 in the model config or use a faster backend")
    dj = info.get("drjit") or {}
    if "error" in dj: rec.append("Sionna RT export: not available here (fast model only)")
    else: rec.append(f"Sionna RT export: devices.sionna = {'cuda' if dj.get('cuda') else 'llvm' if dj.get('llvm') else 'unavailable'}")
    if info.get("jetson"):
        rec.append(f"Jetson ({info['jetson']}): run the model session here (python model_session.py --host <simulator PC>); prefer "
                   f"onnxruntime with TensorrtExecutionProvider / CUDAExecutionProvider if listed: {((info.get('onnxruntime') or {}).get('providers'))}")
    slow = [b for b in bud if not b["real_time"]]
    rec.append("real-time budget: OK for the current config" if not slow else
               "real-time budget: too slow -> " + "; ".join(b["what"] for b in slow))
    return rec


def main():
    ap = argparse.ArgumentParser(description="DiscoSim per-component accelerator benchmark")
    ap.add_argument("--config", default=None); ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--only", choices=["sim", "model"], default=None); ap.add_argument("--no-gl", action="store_true")
    ap.add_argument("--sionna", action="store_true", help="also time a short Sionna RT export per Dr.Jit backend")
    a = ap.parse_args()
    from discosim.core.config import SimConfig
    cfg = SimConfig.load(a.config or CONFIGS / "simulation_config.yaml")
    gl = not a.no_gl and a.only != "model"
    info = probe(gl); res = {}
    print("machine:", json.dumps({k: info[k] for k in info if k in ("host", "os", "machine", "jetson", "cpu", "cpu_threads", "ram_gb")}), flush=True)
    for k in ("torch", "onnxruntime", "tensorrt", "drjit", "opengl"):
        if k in info: print(f"  {k}: {info[k]}", flush=True)
    if a.only in (None, "sim"):
        res.update(bench_sim(cfg, a.reps, gl))
        if a.sionna:
            dj = info.get("drjit") or {}
            res.update(bench_sionna(cfg, [b for b in ("cuda", "llvm") if dj.get(b)] or ["cuda"]))
    if a.only in (None, "model"):
        res.update(bench_models(a.reps))
    w = max(len(k) for k in res) + 2
    print("\ncomponent".ljust(w + 1) + "median ms   p90 ms", flush=True)
    for k, v in res.items():
        print(k.ljust(w) + (f"{v['median_ms']:9.2f}  {v.get('p90_ms', float('nan')):7.2f}" if "median_ms" in v else f"  {v.get('error')}"), flush=True)
    bud = budget(cfg, res)
    print("\nreal-time budget for", a.config or "configs/simulation_config.yaml", flush=True)
    for b in bud: print(f"  {b['what']:<70s} {b['ms']:8.2f} ms x {b['rate_hz']:5.1f} /s = {b['load_percent']:6.1f} % of one core/device  {'OK' if b['real_time'] else 'TOO SLOW'}", flush=True)
    rec = recommend(info, res, cfg, bud)
    print("\nrecommendations (calibration for this machine)", flush=True)
    for r_ in rec: print("  " + r_, flush=True)
    d = ROOT / "outputs" / "bench"; d.mkdir(parents=True, exist_ok=True)
    stem = f"devices_{info['host']}_{time.strftime('%Y%m%d_%H%M')}"
    (d / f"{stem}.json").write_text(json.dumps({"machine": info, "results": res, "budget": bud, "recommendations": rec}, indent=1, default=str))
    md = [f"# DiscoSim device benchmark - {info['host']} ({time.strftime('%Y-%m-%d %H:%M')})", "",
          f"{info['os']}, {info['cpu']} ({info['cpu_threads']} threads)" + (f", Jetson: {info['jetson']}" if info.get("jetson") else ""),
          f"torch {info.get('torch')}", f"OpenGL {info.get('opengl')}", f"onnxruntime {info.get('onnxruntime')}", f"Dr.Jit {info.get('drjit')}", "",
          "| component | median ms | p90 ms |", "| --- | --- | --- |"]
    md += [f"| {k} | {v.get('median_ms', '-')} | {v.get('p90_ms', '-')} |" if "median_ms" in v else f"| {k} | error: {v.get('error')} | |" for k, v in res.items()]
    md += ["", "| real-time load | ms | rate /s | load % | real time |", "| --- | --- | --- | --- | --- |"]
    md += [f"| {b['what']} | {b['ms']} | {b['rate_hz']} | {b['load_percent']} | {'yes' if b['real_time'] else 'no'} |" for b in bud]
    md += ["", "## Recommendations", ""] + [f"- {r_}" for r_ in rec]
    (d / f"{stem}.md").write_text("\n".join(md)); print(f"\nwritten {d / stem}.json / .md", flush=True)


if __name__ == "__main__":
    main()
