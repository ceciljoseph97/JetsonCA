"""Side-by-side: real vs simulated walking (RD frames, range-time, Doppler-time)."""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--real", default="../Crossattention/data/walking/gen")      # run from the repository root
ap.add_argument("--sim", default="../Crossattention/data/walking_sim/gen")
ap.add_argument("--real-idx", type=int, default=0)
ap.add_argument("--sim-idx", type=int, default=0)
ap.add_argument("--out", default="outputs/inspect/compare.png")
a = ap.parse_args()

real = np.load(f"{a.real}/radar1/{a.real_idx:02d}.npy")
s1 = np.load(f"{a.sim}/radar1/{a.sim_idx:02d}.npy")
s2 = np.load(f"{a.sim}/radar2/{a.sim_idx:02d}.npy")
rows = [("real radar1", real), ("sim radar1", s1), ("sim radar2 (side)", s2)]
fr = np.linspace(0, 29, 8).astype(int)
fig = plt.figure(figsize=(16, 9.5))
gs = fig.add_gridspec(3, 10, wspace=0.25, hspace=0.35)
for r, (name, x) in enumerate(rows):
    for j, f in enumerate(fr):
        ax = fig.add_subplot(gs[r, j]); ax.imshow(x[f, 0], cmap="magma", origin="lower", aspect="auto")
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0: ax.set_title(f"t={f/3:.1f}s", fontsize=9)
        if j == 0: ax.set_ylabel(f"{name}\nrange bin ->", fontsize=9)
    ax = fig.add_subplot(gs[r, 8]); ax.imshow(x[:, 0].mean(2).T, origin="lower", aspect="auto", cmap="viridis")
    ax.set_title("range-time" if r == 0 else "", fontsize=9); ax.set_xlabel("frame", fontsize=8); ax.set_yticks([])
    ax = fig.add_subplot(gs[r, 9]); ax.imshow(x[:, 0].mean(1).T, origin="lower", aspect="auto", cmap="viridis")
    ax.set_title("Doppler-time" if r == 0 else "", fontsize=9); ax.set_xlabel("frame", fontsize=8); ax.set_yticks([])
fig.suptitle("Walking: real BGT60TR13C (clip %02d) vs Sionna RT simulation, 'safe' profile, 3 Hz, channel RX1 (x: Doppler, y: range)" % a.real_idx, fontsize=11)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(a.out, dpi=110, bbox_inches="tight")

def stats(x):
    v = x[:, 0]
    rng_peak = v.mean(2).argmax(1)
    return dict(mean=float(v.mean()), p99=float(np.percentile(v, 99)), frac_gt_0p3=float((v > 0.3).mean()),
                range_peak_bin_min=int(rng_peak.min()), range_peak_bin_max=int(rng_peak.max()))
print(json.dumps({n: stats(x) for n, x in rows}, indent=1))
