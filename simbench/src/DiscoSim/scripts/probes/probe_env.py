import time, json, sys
out = {}
import mitsuba as mi
out["variants"] = mi.variants()
for v in ["cuda_ad_mono_polarized", "llvm_ad_mono_polarized"]:
    try:
        mi.set_variant(v); out["variant_ok"] = v; break
    except Exception as e:
        out["err_"+v] = str(e)[:200]
import sionna.rt as rt
from sionna.rt import load_scene, PlanarArray, Transmitter, Receiver, PathSolver
t = time.time()
scene = load_scene(rt.scene.simple_street_canyon)
scene.frequency = 28e9
scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
scene.rx_array = scene.tx_array
scene.add(Transmitter("tx", position=[0,0,10]))
scene.add(Receiver("rx", position=[0.01,0,10]))
p = PathSolver()(scene, max_depth=2, samples_per_src=10**5)
a, tau = p.cir(out_type="numpy")
out["solve_s"] = round(time.time()-t, 2); out["n_paths"] = int(tau.shape[-1])
out["rt_members"] = [m for m in dir(rt) if not m.startswith("_")]
# SDK chirp config from metrics (no device needed?)
try:
    from ifxradarsdk.fmcw import DeviceFmcw
    import ifxradarsdk.fmcw as f
    out["sdk"] = [m for m in dir(f) if not m.startswith("_")]
    out["devs"] = str(DeviceFmcw.get_list())
except Exception as e:
    out["sdk_err"] = repr(e)[:300]
print(json.dumps(out, indent=1, default=str))
