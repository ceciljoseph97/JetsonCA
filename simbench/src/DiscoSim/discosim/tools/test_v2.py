import sys, time, json; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from PIL import Image
from discosim import SIM_DIR, DATA, INSPECT
from discosim.engine import SimEngine
from discosim.sensors.render import colorize
e = SimEngine()
scn = e.set_scenario({"start": {"pos": [4.2, 0.2], "heading_deg": 180}, "steps": [{"action": "wave", "target": [2.3, 0.3], "face": "radar"}], "pad_end_s": 0.5})
print("footlock", e.footlock.stats() if e.footlock else None, "duration", round(scn.duration, 1))
t = 3.0; v, dv = e.body(t, True)
imgs = {}
for k in ("rgb", "depth", "thermal"):
    t0 = time.time(); im = e.render_camera(verts=v, kind=k); dt = (time.time() - t0) * 1e3
    imgs[k] = im; print(f"{k}: {im.shape} {im.dtype} range [{np.nanmin(im):.2f}, {np.nanmax(im):.2f}] {dt:.0f} ms")
t0 = time.time(); [e.render_camera(verts=v, kind=k) for k in ("rgb", "depth", "thermal")]; print(f"all three again {(time.time()-t0)*1e3:.0f} ms")
row = [imgs["rgb"], colorize(imgs["depth"], "depth", e.cfg.depth)]
th = colorize(imgs["thermal"], "thermal", e.cfg.thermal); th = np.array(Image.fromarray(th).resize((224, 168)))
th = np.pad(th, ((28, 28), (0, 0), (0, 0)))
Image.fromarray(np.concatenate(row + [th], 1)).save(INSPECT / "v2_modalities.png")
hp = e.avatar.index["Head"]; print("thermal person max", round(float(imgs["thermal"].max()), 1), "| background median", round(float(np.median(imgs["thermal"])), 1))
for mp in (False, True):
    for r in e.cfg.radars: r.multipath = mp
    e.rebuild_radars(); e.radar_frame("radar1", 2.9, v, dv)
    o = e.radar_frame("radar1", t, v, dv)
    sc = o["sc"]; print(f"multipath={mp}: scatterers {o['n_scatterers']}, kinds {np.unique(sc['kind'], return_counts=True)}, {o['compute_ms']:.1f} ms; keys",
                        [k for k in o if k.endswith("_db")])
for r in e.cfg.radars: r.multipath = False
e.rebuild_radars()
t0 = time.time(); out, stem = e.record(DATA / "har_sim/v2_test", 0, duration=6.0, label="v2_test", camera=True)
print(f"record 6 s with rgb+depth+thermal: {time.time()-t0:.1f} s ->", out)
import h5py
with h5py.File(out / "h5" / f"clip_{stem}.h5") as h:
    def show(name, obj):
        if hasattr(obj, "shape"): print("  h5", name, obj.shape, obj.dtype)
    h.visititems(show)
lab = json.loads((out / "labels" / f"{stem}.json").read_text()); print("bbox sample", lab["frames"][10], lab["camera_intrinsics"]["fx"])
