"""Contact sheet of gesture clips (tools/gesture_clips.py output) for checking by eye: per clip one PNG with every
`step`-th frame - RGB with the hand box (green) and body box (orange), depth, thermal, both radars' 32 x 32 maps -
and the palm target distance over time.

  python -m discosim.tools.clip_sheet <clip folder> [--step 5] [--out <folder>]     (default out: <folder>/_sheets)"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np


def sheet(f, out, step=5):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    z = np.load(f); m = json.loads(str(z["meta"])); idx = list(range(0, len(z["t"]), step))
    rows = [k for k in ("rgb", "depth", "thermal") if k in z.files] + ["radar1", "radar2"]
    fig, ax = plt.subplots(len(rows) + 1, len(idx), figsize=(1.9 * len(idx), 1.9 * (len(rows) + 1) + 0.4), squeeze=False)
    for j, i in enumerate(idx):
        for r, k in enumerate(rows):
            a = ax[r, j]; a.set_xticks([]); a.set_yticks([])
            if k == "rgb": a.imshow(z["rgb"][i])
            elif k == "depth": a.imshow(np.where(z["depth"][i] > 0, z["depth"][i], np.nan), cmap="viridis")
            elif k == "thermal": a.imshow(z["thermal"][i].astype(np.float32), cmap="inferno")
            else: a.imshow(z[k][i].max(0), origin="lower", cmap="magma", aspect="auto"); a.axvline(15.5, color="w", lw=0.4)
            if k == "rgb":
                for key, c in (("body_bbox", "orange"), ("hand_bbox", "lime")):
                    if key in z.files and not np.isnan(z[key][i][0]):
                        x, y, w, h = z[key][i]; a.add_patch(Rectangle((x, y), w, h, fill=False, ec=c, lw=1))
            if j == 0: a.set_ylabel(k, fontsize=8)
            if r == 0: a.set_title(f"t={z['t'][i]:.1f}s", fontsize=7)
        ax[-1, j].axis("off")
    g = fig.add_subplot(len(rows) + 1, 1, len(rows) + 1)
    if "palm_target" in z.files:
        d = z["palm_target"][:, 0] - 0.05; g.plot(z["t"], d * 100, ".-"); g.set_ylabel("palm x from radars (cm)", fontsize=7)
    g.set_xlabel("t (s)", fontsize=7); g.tick_params(labelsize=7)
    tk = m.get("take", {}); fig.suptitle(f"{Path(f).parent.name}/{Path(f).name}  label {tk.get('label')}  stroke {tk.get('stroke')}", fontsize=9)
    fig.tight_layout(); p = Path(out) / f"{Path(f).parent.name}_{Path(f).stem}.png"; fig.savefig(p, dpi=90); plt.close(fig); return p


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("folder"); ap.add_argument("--step", type=int, default=5); ap.add_argument("--out", default=None)
    a = ap.parse_args(argv); out = Path(a.out or Path(a.folder) / "_sheets"); out.mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(a.folder).rglob("*.npz")):
        if f.parent.name.startswith("_"): continue
        print("->", sheet(f, out, a.step))


if __name__ == "__main__":
    main()
