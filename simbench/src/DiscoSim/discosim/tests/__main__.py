import importlib, pkgutil, subprocess, sys, time, traceback
from pathlib import Path
import discosim.tests as T
from discosim import ROOT

slow = "--slow" in sys.argv; results = []
for m in sorted(x.name for x in pkgutil.iter_modules(T.__path__) if x.name.startswith("test_")):
    mod = importlib.import_module(f"discosim.tests.{m}")
    if getattr(mod, "SLOW", False) and not slow: continue
    for name in sorted(n for n in dir(mod) if n.startswith("test_")):
        t0 = time.time()
        try:
            msg = getattr(mod, name)(); ok = True
        except Exception as e:
            ok = False; msg = f"{type(e).__name__}: {e}"; traceback.print_exc()
        results.append((ok, f"{m}.{name}", time.time() - t0, msg or ""))
        print(f"{'PASS' if ok else 'FAIL'}  {m}.{name}  ({time.time() - t0:.1f} s)  {msg or ''}", flush=True)
if slow:
    for tool in ("discosim.tools.check_depth", "discosim.tools.export_har_model"):
        t0 = time.time(); r = subprocess.run([sys.executable, "-m", tool], cwd=ROOT, capture_output=True, text=True)
        tail = " | ".join(l for l in r.stdout.strip().splitlines()[-3:])
        results.append((r.returncode == 0, tool, time.time() - t0, tail))
        print(f"{'PASS' if r.returncode == 0 else 'FAIL'}  {tool}  ({time.time() - t0:.1f} s)  {tail}", flush=True)
n = sum(ok for ok, *_ in results); print(f"SUMMARY {n} / {len(results)} passed"); sys.exit(0 if n == len(results) else 1)
