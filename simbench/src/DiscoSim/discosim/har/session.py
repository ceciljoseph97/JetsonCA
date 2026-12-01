"""Config-driven HAR model session (configs/model_config.yaml). No model path or class is hard-coded in DiscoSim.

framework: crossattention  AI-DISCO multimodal cross-attention checkpoint (.pt); needs `code_path` (folder with
                           realtime_multimodal.py = model class + loader). Inputs: one radar + one camera binding.
           torchscript     torch.jit model; called with one tensor per input binding, in order, each [1, T, ...].
           onnx            onnxruntime session; one feed per input binding (ONNX input name = binding `name`).
Input bindings (inputs: [...]):
  kind rd32     radar 3x32x32 min-max map of `source` (radar name)             -> [T, 3, 32, 32]
  kind rgb      RGB of `source` camera, resized to `size`, normalize minus1_1 | zero1 -> [T, 3, S, S]
  kind thermal  thermal deg C, (t - t_min) / (t_max - t_min), resized          -> [T, 1, S, S]
  kind depth    depth m / max_range_m, resized                                 -> [T, 1, S, S]
The `trigger` stream (a radar) defines the time steps; optical inputs are the frames rendered at those times."""
from __future__ import annotations
import sys
from collections import deque
from pathlib import Path
import numpy as np

from discosim import resolve, CONFIGS

OPTICAL = ("rgb", "thermal", "depth")


def load_model_config(path=None):
    import yaml
    p = resolve(path or CONFIGS / "model_config.yaml")
    cfg = yaml.safe_load(Path(p).read_text()); cfg["_path"] = str(p)
    return cfg


class HarSession:
    def __init__(self, cfg=None):
        import torch, cv2
        self.torch, self.cv2 = torch, cv2
        self.cfg = cfg if isinstance(cfg, dict) else load_model_config(cfg)
        c = self.cfg; self.framework = c.get("framework", "crossattention")
        dev = c.get("device", "cuda"); self.device = dev if (dev != "cuda" or torch.cuda.is_available()) else "cpu"
        self.inputs = list(c["inputs"]); self.trigger = c.get("trigger") or next(b["source"] for b in self.inputs if b["kind"] == "rd32")
        self.every = int(c.get("inference_every", 1)); self.name = c.get("name", Path(c["model_path"]).stem)
        self.model_path = resolve(c["model_path"]); self.label_map = dict(c.get("label_map") or {})
        getattr(self, f"_load_{self.framework}")()
        self.labels = list(c.get("output_classes") or self.labels)
        self.seq = int(c.get("window") or self.seq)
        self.buf = {b["name"]: deque(maxlen=self.seq) for b in self.inputs}
        self.probs = np.zeros(len(self.labels), np.float32); self.hits = 0; self.scored = 0; self._n = 0

    # ---------------------------------------------------------------- backends
    def _load_crossattention(self):
        code = resolve(self.cfg.get("code_path", "../Crossattention"))
        if str(code) not in sys.path: sys.path.append(str(code))
        import realtime_multimodal as rm
        self.model, self.labels, mcfg = rm.load_checkpoint(self.model_path, self.device)
        self.seq = int(mcfg.get("seq_len", 30)); self.model_cfg = mcfg
        for b in self.inputs:                                    # the checkpoint knows its image size
            if b["kind"] == "rgb": b.setdefault("size", int(mcfg.get("image_size", 112)))

    def _load_torchscript(self):
        self.model = self.torch.jit.load(str(self.model_path), map_location=self.device).eval()
        self.labels = []; self.seq = 30

    def _load_onnx(self):
        import onnxruntime as ort
        prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if self.device == "cuda" else ["CPUExecutionProvider"]
        prov = [p for p in prov if p in ort.get_available_providers()]
        self.model = ort.InferenceSession(str(self.model_path), providers=prov)
        self.device = "cuda" if "CUDAExecutionProvider" in self.model.get_providers() else "cpu"      # what actually runs
        self.onnx_inputs = [i.name for i in self.model.get_inputs()]
        self.labels = []; self.seq = 30

    # ---------------------------------------------------------------- inputs
    def needs(self):
        """Optical frames the session wants at each trigger time: [(binding name, kind, source)]."""
        return [(b["name"], b["kind"], b.get("source")) for b in self.inputs if b["kind"] in OPTICAL]

    def _prep(self, b, x, sim_cfg=None):
        cv2 = self.cv2; k = b["kind"]
        if k == "rd32":
            return np.asarray(x, np.float32)
        s = int(b.get("size", 112)); img = cv2.resize(np.asarray(x, np.float32), (s, s), interpolation=cv2.INTER_AREA)
        if k == "rgb":
            img = img / 255.0
            if b.get("normalize", "minus1_1") == "minus1_1": img = (img - 0.5) / 0.5
            return img.transpose(2, 0, 1).astype(np.float32)
        if k == "thermal":
            lo, hi = b.get("t_range", [15.0, 40.0]); return ((img - lo) / (hi - lo))[None].astype(np.float32)
        if k == "depth":
            return (img / float(b.get("max_range_m", 8.0)))[None].astype(np.float32)
        raise ValueError(f"unknown input kind {k}")

    def reset(self):
        for q in self.buf.values(): q.clear()
        self.probs[:] = 0; self._n = 0

    @property
    def fill(self): return min(len(q) for q in self.buf.values())

    def push(self, sample):
        """sample: {binding name: raw array (rd32 / rgb uint8 / thermal C / depth m)} for one trigger time.
        Returns class probabilities once the window is full (every `inference_every` pushes), else None."""
        for b in self.inputs: self.buf[b["name"]].append(self._prep(b, sample[b["name"]]))
        self._n += 1
        if self.fill < self.seq or (self._n % self.every): return None
        X = {k: np.stack(list(q))[None] for k, q in self.buf.items()}            # [1, T, ...]
        self.probs = self._infer(X); return self.probs

    def _infer(self, X):
        torch = self.torch
        if self.framework == "onnx":
            feed = {n: X[b["name"]] for n, b in zip(self.onnx_inputs, self.inputs)}
            logits = np.asarray(self.model.run(None, feed)[0])[0]
        else:
            T = [torch.from_numpy(X[b["name"]]).to(self.device) for b in self.inputs]
            with torch.no_grad():
                if self.framework == "crossattention":
                    rad = next(t for t, b in zip(T, self.inputs) if b["kind"] == "rd32")
                    cam = next((t for t, b in zip(T, self.inputs) if b["kind"] == "rgb"), None)
                    out = self.model(rad, cam if cam is not None else torch.zeros(1, self.seq, 3, 112, 112, device=self.device),
                                     radar_present=torch.tensor([True], device=self.device),
                                     camera_present=torch.tensor([cam is not None], device=self.device))
                else:
                    out = self.model(*T)
                logits = (out["logits"] if isinstance(out, dict) else out)[0].float().cpu().numpy()
        e = np.exp(logits - logits.max()); return (e / e.sum()).astype(np.float32)

    def score(self, gt_action):
        """Running accuracy against the simulator's ground-truth action (only actions mapped to a model class)."""
        want = self.label_map.get(gt_action)
        if want is None or want not in self.labels or not self.probs.any(): return None
        self.scored += 1; self.hits += int(self.labels[int(self.probs.argmax())] == want)
        return self.hits / self.scored
