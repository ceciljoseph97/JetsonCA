"""Export the configured cross-attention HAR checkpoint to TorchScript and ONNX (models/pretrained/) and check that
all three HarSession backends give the same probabilities on the same input window.
python -m discosim.tools.export_har_model [--model-config configs/model_config.yaml]"""
import argparse, copy, sys, time
import numpy as np
import torch, yaml

from discosim import MODELS, CONFIGS, ROOT
from discosim.har.session import HarSession, load_model_config

ap = argparse.ArgumentParser(); ap.add_argument("--model-config", default=None); a = ap.parse_args()
base = load_model_config(a.model_config)
ref = HarSession(copy.deepcopy(base)); T = ref.seq; S = next(b["size"] for b in ref.inputs if b["kind"] == "rgb")
print(f"reference: {ref.name} ({ref.framework}, {ref.device}), labels {ref.labels}, window {T}, image {S}px")


class Wrapper(torch.nn.Module):                     # fixed modality flags -> plain (radar, camera) -> logits
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, radar, camera):
        ones = torch.ones(radar.shape[0], dtype=torch.bool, device=radar.device)
        return self.m(radar, camera, radar_present=ones, camera_present=ones)["logits"]


dev = ref.device; w = Wrapper(ref.model).eval()
ex = (torch.rand(1, T, 3, 32, 32, device=dev), torch.rand(1, T, 3, S, S, device=dev) * 2 - 1)
out = MODELS / "pretrained"; out.mkdir(parents=True, exist_ok=True)
ts_path = out / f"{ref.name}.ts.pt"; onnx_path = out / f"{ref.name}.onnx"
with torch.no_grad():
    ts = torch.jit.trace(w, ex, check_trace=False); ts.save(str(ts_path)); print("torchscript ->", ts_path.relative_to(ROOT))
try:
    torch.onnx.export(w.cpu(), tuple(x.cpu() for x in ex), str(onnx_path), input_names=["radar", "camera"], output_names=["logits"],
                      opset_version=17, dynamo=False)
    print("onnx        ->", onnx_path.relative_to(ROOT)); w.to(dev)
except Exception as e:
    print("onnx export failed:", repr(e)[:300]); onnx_path = None

cfgs = {"crossattention": base}
for fw, path in (("torchscript", ts_path), ("onnx", onnx_path)):
    if path is None: continue
    c = copy.deepcopy(base); c.update(framework=fw, model_path=str(path.relative_to(ROOT)), output_classes=ref.labels, window=T, name=f"{ref.name}_{fw}")
    for b in c["inputs"]:
        if b["kind"] == "rgb": b["size"] = S
    c.pop("code_path", None); cfgs[fw] = c
    (CONFIGS / "examples" / f"model_config_{fw}.yaml").write_text(
        f"# {fw} export of {ref.name} (python -m discosim.tools.export_har_model); same inputs / labels as configs/model_config.yaml\n"
        + yaml.safe_dump({k: v for k, v in c.items() if not k.startswith("_")}, sort_keys=False))

rng = np.random.default_rng(0)
seq = [{"radar": rng.random((3, 32, 32), dtype=np.float32), "camera": rng.integers(0, 255, (112, 112, 3), dtype=np.uint8)} for _ in range(T)]
probs = {}
for fw, c in cfgs.items():
    s = HarSession(copy.deepcopy(c)); t0 = time.perf_counter(); p = None
    for x in seq: p = s.push(x)
    probs[fw] = p; print(f"{fw:15s} probs {np.round(p, 4).tolist()}  ({1e3 * (time.perf_counter() - t0) / T:.1f} ms / push, device {s.device})")
diff = {fw: float(np.abs(p - probs["crossattention"]).max()) for fw, p in probs.items()}
print("max |p - p_ref|:", diff)
sys.exit(0 if all(v < 1e-3 for v in diff.values()) and len(probs) == 3 else 1)
