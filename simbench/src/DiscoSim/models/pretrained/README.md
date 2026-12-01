# Model weights

Weights are not tracked in git. Point `configs/model_config.yaml` at a file here or anywhere else:

| framework | file | notes |
| --- | --- | --- |
| `crossattention` | `.pt` checkpoint from AI-DISCO/4_code/Crossattention | needs `code_path` (model class + loader) |
| `torchscript` | `.ts.pt` (`torch.jit.save`) | one tensor per input binding, `[1, T, ...]` |
| `onnx` | `.onnx` | onnxruntime, input names = binding names |

`python -m discosim.tools.export_har_model` converts the cross-attention checkpoint into the TorchScript and ONNX files
here and checks that all three backends give the same probabilities.
