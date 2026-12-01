"""Hardware inventory and per-component device selection.

Components and what they can run on:
  radar   fast FMCW model (IF synthesis GEMM)          torch: cuda | cpu            (numpy geometry always CPU)
  dsp     range-Doppler / MTI / 32x32 maps             CPU (numpy)
  pose    avatar skinning, mocap, foot IK              CPU (numpy)
  render  3D view, RGB / depth / thermal cameras       OpenGL (whichever GPU the OS gives the process; Mesa = CPU)
  sionna  ray-traced radar export (Mitsuba / Dr.Jit)   cuda | llvm (CPU, needs the LLVM shared library)
  model   attached model session (model_config.yaml)   torch cuda | cpu, onnxruntime providers (CPU / CUDA / TensorRT)
Config: `devices: {radar: auto|cuda|cpu, sionna: auto|cuda|llvm}` in the simulation config; the model device is in the
model config (`device:`), because model sessions run in their own process, possibly on another machine (e.g. Jetson)."""
from __future__ import annotations
import os, platform, socket
from functools import lru_cache
from pathlib import Path


def is_jetson():
    for p in ("/proc/device-tree/model", "/etc/nv_tegra_release"):
        try:
            txt = Path(p).read_text(errors="ignore").strip("\x00\n ")
            if txt: return txt if "nvidia" in txt.lower() or "tegra" in txt.lower() or "jetson" in txt.lower() else None
        except Exception:
            pass
    return None


@lru_cache(maxsize=None)
def probe(gl=True, drjit=True):
    """-> dict describing the machine. Every part is optional (missing packages are reported, not raised).
    drjit=False skips Dr.Jit / Mitsuba (only Sionna needs them; importing drjit prints 'jitc_llvm_init() ... failed'
    on machines without an LLVM library, once per process)."""
    info = {"host": socket.gethostname(), "os": platform.platform(), "machine": platform.machine(), "jetson": is_jetson(),
            "cpu": platform.processor() or platform.machine(), "cpu_threads": os.cpu_count()}
    try:
        import psutil; info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        pass
    try:
        import torch
        t = {"version": torch.__version__, "cuda": torch.cuda.is_available(), "cuda_version": torch.version.cuda}
        if t["cuda"]:
            pr = torch.cuda.get_device_properties(0)
            t.update(device=torch.cuda.get_device_name(0), capability=f"{pr.major}.{pr.minor}", memory_gb=round(pr.total_memory / 1e9, 1))
        info["torch"] = t
    except Exception as ex:
        info["torch"] = {"error": str(ex)}
    try:
        import onnxruntime as ort; info["onnxruntime"] = {"version": ort.__version__, "providers": ort.get_available_providers()}
    except Exception:
        info["onnxruntime"] = None
    try:
        import tensorrt; info["tensorrt"] = tensorrt.__version__
    except Exception:
        info["tensorrt"] = None
    if not drjit:
        info["drjit"] = {"skipped": True}
    else:
      try:
        import drjit as dr, mitsuba as mi
        info["drjit"] = {"version": dr.__version__, "cuda": bool(dr.has_backend(dr.JitBackend.CUDA)),
                         "llvm": bool(dr.has_backend(dr.JitBackend.LLVM)), "mitsuba": mi.__version__}
      except Exception as ex:
        info["drjit"] = {"error": str(ex).splitlines()[0][:120]}
    if gl:
        try:
            import pyvista as pv
            g = pv.GPUInfo(); info["opengl"] = {"renderer": g.renderer, "vendor": g.vendor, "version": g.version}
            r = (g.renderer or "").lower()
            info["opengl"]["software"] = any(k in r for k in ("llvmpipe", "softpipe", "swrast", "mesa offscreen"))
            nv = (info.get("torch") or {}).get("device", "")
            info["opengl"]["same_gpu_as_cuda"] = bool(nv) and ("nvidia" in (g.vendor or "").lower())
        except Exception as ex:
            info["opengl"] = {"error": str(ex)[:120]}
    return info


def resolve(component, want="auto"):
    """-> (device, note). component: radar | sionna | model. want: auto | cuda | cpu | llvm."""
    want = (want or "auto").lower(); p = probe(gl=False, drjit=component == "sionna")
    cuda_torch = bool((p.get("torch") or {}).get("cuda"))
    if component in ("radar", "model"):
        if want in ("auto", "cuda"):
            if cuda_torch: return "cuda", (p["torch"].get("device") or "cuda")
            return "cpu", ("no CUDA -> CPU" if want == "cuda" else "CPU (no CUDA)")
        return "cpu", "CPU (requested)"
    if component == "sionna":
        dj = p.get("drjit") or {}
        if "error" in dj: return None, f"Sionna RT not available ({dj['error']})"
        if want in ("auto", "cuda") and dj.get("cuda"): return "cuda", "Dr.Jit CUDA"
        if want in ("auto", "llvm", "cpu") and dj.get("llvm"): return "llvm", "Dr.Jit LLVM (CPU)"
        return None, ("no CUDA and no LLVM backend for Dr.Jit (install LLVM and set DRJIT_LIBLLVM_PATH)" if not dj.get("cuda")
                      else f"'{want}' backend unavailable (LLVM shared library missing; set DRJIT_LIBLLVM_PATH)")
    raise ValueError(component)


def summary(cfg_devices=None, gl=True, sionna=True):
    """One line per component for the console / docs. sionna=False: don't load Dr.Jit (GUI start-up)."""
    d = cfg_devices or {}; p = probe(gl, drjit=False)
    rd, rn = resolve("radar", d.get("radar"))
    sd, sn = resolve("sionna", d.get("sionna")) if sionna else ("checked when used", "Resources > System check")
    og = p.get("opengl") or {}
    lines = [f"radar fast model: {rd} ({rn})", "pose / DSP: CPU",
             f"render (OpenGL): {og.get('renderer', '?')}" + (" [software]" if og.get("software") else "")
             + ("" if og.get("same_gpu_as_cuda", True) or not (p.get('torch') or {}).get('cuda') else " [not the CUDA GPU]"),
             f"Sionna RT export: {sd or 'unavailable'} ({sn})"]
    if p.get("jetson"): lines.insert(0, f"Jetson: {p['jetson']}")
    return lines
