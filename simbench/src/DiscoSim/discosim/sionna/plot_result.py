"""Summary figure for one simulated clip: top view of the whole scene (walls, furniture, every radar with its field of view,
path, actions), and per radar a row of RD frames + range-time + Doppler-time; camera frames if recorded.
Axes follow the scene, the sensors and the path (any environment, any number of radars)."""
import argparse, json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Wedge
import matplotlib.patches

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", required=True); ap.add_argument("--index", type=int, default=0)
ap.add_argument("--scene", default="scenes/lab_walk_char"); ap.add_argument("--png", required=True)
a = ap.parse_args()
HERE = Path(__file__).resolve().parents[2]              # repository root
d = Path(a.out_dir); stem = f"{a.index:02d}"
meta = json.loads((d / "meta" / f"{stem}.json").read_text())
gt = json.loads((d / "gt" / f"{stem}.json").read_text())
scene = Path(a.scene) if Path(a.scene).is_absolute() else HERE / a.scene
rig = json.loads((scene / "rig.json").read_text())
names = [n for n in (meta.get("radars") or list(meta["rig"])) if (d / n / f"{stem}.npy").exists()]
if not names: names = [n for n in ("radar1", "radar2") if (d / n / f"{stem}.npy").exists()]
X = {n: np.load(d / n / f"{stem}.npy") for n in names}
nfr = len(next(iter(X.values())))
cam = d / "camera" / f"{stem}.npy"; rows = len(names) + int(cam.exists())
PALETTE = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
cols = {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(meta["rig"])}

fig = plt.figure(figsize=(17, max(6.0, 2.9 * rows + 0.8)), facecolor="white")
gs = fig.add_gridspec(rows, 9, width_ratios=[1.6, 1.6, 1.6, 1, 1, 1, 1, 1.2, 1.2], hspace=0.45, wspace=0.3)
ax = fig.add_subplot(gs[:, :3]); ax.set_aspect("equal"); ax.set_title(f"Top view: {rig.get('environment', scene.name)} (world x, y)", fontsize=10)
pts = []; slab_names = set()
for n, c, s, yaw, m in rig.get("slabs", []):                 # walls / doors / boxes as their real (rotated) pieces
    if c[2] - s[2] / 2 > 2.0: continue                         # lintels above doors
    slab_names.add(n); t = math.radians(yaw); R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    Q = np.array([R @ (np.array([sx, sy]) * np.array(s[:2]) / 2) + c[:2] for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
    ax.add_patch(matplotlib.patches.Polygon(Q, closed=True, color="#789" if m == "metal" else "#9aa", alpha=0.75, lw=0)); pts += list(Q)
for k, r in rig["room"].items():
    if k in slab_names or k in ("floor", "ceiling") or k.startswith("ceiling") or r["lo"][2] > 2.0: continue     # floor / ceiling / lights
    lo, hi = r["lo"], r["hi"]; pts += [lo[:2], hi[:2]]
    ax.add_patch(Rectangle((lo[0], lo[1]), hi[0] - lo[0], hi[1] - lo[1], color="#789" if r["material"] == "metal" else "#9aa",
                           alpha=0.6, lw=0))
for name, r in meta["rig"].items():
    p, la = np.array(r["position"]), np.array(r["look_at"]); c = cols[name]; pts.append(p[:2])
    yaw = math.degrees(math.atan2(la[1] - p[1], la[0] - p[0]))
    ax.add_patch(Wedge(p[:2], meta.get("max_range_m", 4.8), yaw - 40, yaw + 40, color=c, alpha=0.09))
    ax.plot(*p[:2], "s", color=c, ms=8); ax.annotate(name, p[:2], xytext=(5, 5), textcoords="offset points", fontsize=9, color=c)
P = np.array([g["pelvis_xyz"] for g in gt]); pts += list(P[:, :2])
ax.plot(P[:, 0], P[:, 1], "-", color="#333", lw=1.4); ax.plot(P[0, 0], P[0, 1], "o", color="green", ms=8)
sc = meta.get("scenario") or {}; fr_hz = meta.get("radar_frame_rate_hz", 3)
prev = None
for seg in sc.get("_labels", []):
    if seg["label"] == prev: continue                          # label action changes only
    prev = seg["label"]; k = min(int(seg["t0"] * fr_hz), len(P) - 1)
    ax.annotate(seg["label"], P[k, :2], fontsize=8, color="#a50", xytext=(4, 4), textcoords="offset points")
for p in meta.get("props", []):
    ax.add_patch(Rectangle((p["pos"][0] - 0.22, p["pos"][1] - 0.22), 0.44, 0.44, color="#a0522d", alpha=0.8))
pts = np.array(pts); lo, hi = pts.min(0) - 0.4, pts.max(0) + 0.4
ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.grid(alpha=0.2)
fr = np.linspace(0, nfr - 1, 4).astype(int)
for row, name in enumerate(names):
    x = X[name]
    for j, f in enumerate(fr):
        b = fig.add_subplot(gs[row, 3 + j]); b.imshow(x[f, 0], cmap="magma", origin="lower", aspect="auto")
        b.set_xticks([]); b.set_yticks([]); b.set_title(f"{name} t={f / fr_hz:.1f}s", fontsize=8, color=cols.get(name, "k"))
    b = fig.add_subplot(gs[row, 7]); b.imshow(x[:, 0].mean(2).T, origin="lower", aspect="auto", cmap="viridis")
    b.set_title(f"{name} range-time", fontsize=8); b.set_xlabel("frame", fontsize=7); b.set_yticks([])
    b = fig.add_subplot(gs[row, 8]); b.imshow(x[:, 0].mean(1).T, origin="lower", aspect="auto", cmap="viridis")
    b.set_title(f"{name} Doppler-time", fontsize=8); b.set_xlabel("frame", fontsize=7); b.set_yticks([])
if cam.exists():
    c = np.load(cam, mmap_mode="r"); idx = np.linspace(0, len(c) - 1, 6).astype(int)
    for j, i in enumerate(idx[:6]):
        b = fig.add_subplot(gs[rows - 1, 3 + j]); b.imshow(c[i]); b.set_xticks([]); b.set_yticks([])
missing = [n for n in meta["rig"] if n not in names]
fig.suptitle(f"DiscoSim - {d.name} #{stem} - {nfr} radar frames @{fr_hz:g} Hz, {len(names)} radar(s) {names}"
             + (f" (no data for {missing}: exported before every radar was saved)" if missing else ""), fontsize=11)
fig.savefig(a.png, dpi=90, bbox_inches="tight"); print("saved", a.png)
