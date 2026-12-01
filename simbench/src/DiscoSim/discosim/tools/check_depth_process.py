"""Depth through the real GUI path: sensor render process, after RGB and thermal renders in the same process."""
import multiprocessing as mp, queue, time
import numpy as np
from discosim import CONFIGS, INSPECT
from discosim.core.config import SimConfig
from discosim.engine_process import serve
from discosim.sensors.render import colorize

if __name__ == "__main__":
    cfg = SimConfig.load(CONFIGS / "simulation_config.yaml"); d = cfg.to_dict()
    d["_spec"] = {"start": {"pos": [2.6, 0.1], "heading_deg": 180.0}, "steps": [{"action": "walk", "target": [2.2, 0.1]}], "pad_end_s": 0.6}
    ctx = mp.get_context("spawn"); rq, sq = ctx.Queue(), ctx.Queue(); clock = ctx.Value("d", 0.0, lock=False)
    p = ctx.Process(target=serve, args=(d, rq, sq, True, clock), daemon=True); p.start()
    print("ready:", sq.get(timeout=120)[0])
    out = {}
    for i, kind in enumerate(["depth", "rgb", "thermal", "depth", "rgb_fast", "depth"]):
        rq.put(("render", f"t{i}", kind, 0.5)); m = sq.get(timeout=60)
        if m[0] != "frame": print(m); break
        img = m[4]; out[f"{i}_{kind}"] = img
        if kind == "depth":
            v = img[img > 0]
            print(f"#{i} depth: valid {v.size}/{img.size}, min {v.min() if v.size else 0:.3f} m, median {np.median(v) if v.size else 0:.3f} m, "
                  f"max {img.max():.3f} m, center {img[112, 112]:.3f} m")
    # the auto (monitor) path
    rq.put(("auto", "depth")); clock.value = 0.7; m = sq.get(timeout=60); img = m[4]
    print(f"auto depth: center {img[112,112]:.3f} m, median {np.median(img[img>0]):.3f} m")
    disp = colorize(img, "depth", cfg.depth)
    print("display colours", len(np.unique(disp.reshape(-1, 3), axis=0)), "frac red-ish", float(((disp[..., 0] > 150) & (disp[..., 1] < 80)).mean()))
    rq.put(None); p.join(5)
