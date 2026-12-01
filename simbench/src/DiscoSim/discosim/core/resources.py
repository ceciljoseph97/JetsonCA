"""Live resource monitor (no GUI): per-component processes (CPU %, RAM, GPU memory) and the accelerators (GPU load,
memory, temperature, power; Jetson: GR3D load + rails). Samples in a background thread once per second.

Sources: psutil (processes, CPU, RAM), nvidia-smi (desktop NVIDIA GPU, per-process memory where the driver reports it),
/sys/devices/gpu.0/load + tegrastats-like sysfs (Jetson), torch.cuda (memory of the calling process)."""
from __future__ import annotations
import os, shutil, subprocess, threading, time
from pathlib import Path


def _nvidia_smi(args, timeout=2.0):
    exe = shutil.which("nvidia-smi")
    if not exe: return None
    try:
        r = subprocess.run([exe, *args, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=timeout,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return [l.split(", ") for l in r.stdout.strip().splitlines() if l.strip()] if r.returncode == 0 else None
    except Exception:
        return None


def gpu_status():
    """-> list of {name, util_percent, mem_used_mb, mem_total_mb, temp_c, power_w, source} (empty without a known GPU)."""
    rows = _nvidia_smi(["--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"])
    out = []
    for r in rows or []:
        def f(x):
            try: return float(x)
            except Exception: return None
        out.append({"name": r[0], "util_percent": f(r[1]), "mem_used_mb": f(r[2]), "mem_total_mb": f(r[3]), "temp_c": f(r[4]),
                    "power_w": f(r[5]), "source": "nvidia-smi"})
    if not out:                                                          # Jetson (integrated GPU, shared memory)
        load = Path("/sys/devices/gpu.0/load")
        if not load.exists():
            cand = list(Path("/sys/devices/platform").glob("*gpu*/load")) + list(Path("/sys/devices").glob("*.gpu/load"))
            load = cand[0] if cand else None
        if load is not None and load.exists():
            try:
                util = int(load.read_text().strip()) / 10.0                # per mille
                temp = None
                for z in Path("/sys/devices/virtual/thermal").glob("thermal_zone*"):
                    if "gpu" in (z / "type").read_text().lower(): temp = int((z / "temp").read_text()) / 1000.0; break
                out.append({"name": "Jetson integrated GPU", "util_percent": util, "mem_used_mb": None, "mem_total_mb": None,
                            "temp_c": temp, "power_w": None, "source": str(load)})
            except Exception:
                pass
    return out


def gpu_process_memory():
    """pid -> GPU memory MB (nvidia-smi; Windows WDDM drivers often do not report it -> empty)."""
    rows = _nvidia_smi(["--query-compute-apps=pid,used_memory"]) or []
    out = {}
    for r in rows:
        try: out[int(r[0])] = float(r[1])
        except Exception: pass
    return out


class ResourceMonitor:
    """components: callable -> {component name: {"pid": int | None, "device": str, "timing_ms": float | None,
    "rate_hz": float | None, "note": str}}. snapshot() -> latest sample (thread-safe copy). history: last 120 samples."""
    def __init__(self, components, period_s=1.0, gpu=True):
        import psutil
        self.psutil = psutil; self.components = components; self.period = period_s; self.gpu = gpu
        self.running = True; self._lock = threading.Lock(); self._procs = {}; self.latest = {}; self.history = []
        psutil.cpu_percent(None)
        self.th = threading.Thread(target=self._run, daemon=True, name="resource-monitor"); self.th.start()

    def _proc(self, pid):
        p = self._procs.get(pid)
        if p is None or not p.is_running():
            try: p = self.psutil.Process(pid); p.cpu_percent(None); self._procs[pid] = p
            except Exception: return None
        return p

    def _run(self):
        while self.running:
            t0 = time.time(); comps = {}
            try: comps = self.components() or {}
            except Exception: pass
            gpm = gpu_process_memory() if self.gpu else {}
            rows = {}
            for name, c in comps.items():
                row = dict(c); pid = c.get("pid")
                p = self._proc(pid) if pid else None
                if p is not None:
                    try:
                        with p.oneshot():
                            row["cpu_percent"] = p.cpu_percent(None); row["ram_mb"] = p.memory_info().rss / 1e6
                            row["threads"] = p.num_threads()
                    except Exception:
                        row["cpu_percent"] = None
                    row["gpu_mem_mb"] = gpm.get(pid)
                if row.get("timing_ms") and row.get("rate_hz"):
                    row["load_percent"] = row["timing_ms"] * row["rate_hz"] / 10.0      # % of one core / device
                rows[name] = row
            vm = self.psutil.virtual_memory()
            snap = {"t": t0, "cpu_percent": self.psutil.cpu_percent(None), "cpu_per_core": self.psutil.cpu_percent(None, percpu=True),
                    "ram_used_gb": (vm.total - vm.available) / 1e9, "ram_total_gb": vm.total / 1e9,
                    "gpus": gpu_status() if self.gpu else [], "components": rows}
            with self._lock:
                self.latest = snap; self.history.append(snap); self.history = self.history[-120:]
            time.sleep(max(0.05, self.period - (time.time() - t0)))

    def snapshot(self):
        with self._lock: return dict(self.latest), list(self.history)

    def stop(self):
        self.running = False
