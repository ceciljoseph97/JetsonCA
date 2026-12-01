"""Stand-in simulator for model sessions: serves the model link and publishes `sample/<trigger>` messages from a
recorded DiscoSim clip (bundle npz: radar1_rd32 + camera) or random data. Lets a model session be tested without the GUI.

    python -m discosim.tools.replay_link [--clip <out_root>/<label>/bundle/clip_00.npz] [--seconds 30] [--port 5556]"""
import argparse, json, time
import numpy as np
from discosim.io.model_link import ModelLinkServer
from discosim.io.streaming import Publisher

ap = argparse.ArgumentParser(); ap.add_argument("--clip", default=None); ap.add_argument("--seconds", type=float, default=30)
ap.add_argument("--port", type=int, default=5556); ap.add_argument("--rate", type=float, default=3.0)
a = ap.parse_args()
events = []
srv = ModelLinkServer(a.port + 1, a.port, lambda: {"radars": ["radar1", "radar2"], "optical": {"rgb": "camera_rgb"}},
                      lambda *e: (events.append(e), print("[link]", e[0], e[1], {k: v for k, v in e[2].items() if k in ("name", "pred", "t", "reason")}, flush=True)),
                      "replay")
pub = Publisher(a.port)
if a.clip:
    z = np.load(a.clip, allow_pickle=True); rd = z["radar1_rd32"]; cam = z["camera"]; rt = z["radar1_t"]; ct = z["camera_t"]
    labels = list(z["labels"]); print(f"replaying {a.clip}: {len(rd)} radar frames, {len(cam)} camera frames", flush=True)
else:
    rd = np.random.rand(90, 3, 32, 32).astype(np.float32); cam = np.random.randint(0, 255, (90, 224, 224, 3), np.uint8)
    rt = np.arange(90) / a.rate; ct = rt; labels = ["walk"] * 90
t0 = time.time(); k = 0
while time.time() - t0 < a.seconds:
    i = k % len(rd); j = int(np.argmin(np.abs(ct - rt[i])))
    pub.send("sample/radar1", {"t": float(rt[i]), "gt": str(labels[i]), "epoch": k // len(rd), "trigger": "radar1"},
             {"rd32@radar1": rd[i].astype(np.float32), "rgb@camera_rgb": cam[j]})
    k += 1; time.sleep(1.0 / a.rate)
print(f"sent {k} samples, {sum(e[0] == 'result' for e in events)} results back", flush=True)
srv.stop(); pub.close()
