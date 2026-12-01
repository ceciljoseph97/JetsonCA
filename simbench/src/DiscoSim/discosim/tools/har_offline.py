"""Run the trained real-data HAR model over recorded simulated clips (data/har_sim/<label>/): sim-to-real check."""
import sys, json, argparse; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from discosim import DATA
from discosim.har.classifier import LiveHAR
ap = argparse.ArgumentParser(); ap.add_argument("dirs", nargs="+"); ap.add_argument("--ckpt", default=None)
ap.add_argument("--model-config", default=None); a = ap.parse_args()
har = LiveHAR(a.ckpt, a.model_config)
print("model labels", har.labels)
for d in a.dirs:
    d = Path(d) if Path(d).is_absolute() else DATA / d
    for mp in sorted((d / "meta").glob("*.json")):
        m = json.loads(mp.read_text()); stem = mp.stem
        r = np.load(d / "radar1" / f"{stem}.npy"); cam = np.load(d / "camera" / f"{stem}.npy") if (d / "camera" / f"{stem}.npy").exists() else None
        if cam is None: continue
        ct = np.array(m["camera_timestamps_s"]); rt = np.array(m["radar_timestamps_s"]["radar1"])
        har.reset(); preds = []
        for i, t in enumerate(rt):
            p = har.push(r[i], cam[int(np.argmin(np.abs(ct - t)))])
            if p is not None: preds.append(((m.get("frame_labels") or ["walk"] * len(rt))[i], har.labels[int(p.argmax())], float(p.max())))
        gt = sorted({g for g, _, _ in preds}); pr = {}
        for g, q, _ in preds: pr.setdefault(q, 0); pr[q] += 1
        print(f"{d.name}/{stem}: frames {len(rt)}, window={har.seq}, gt {gt}, predicted counts {pr}")
