"""Compatibility wrapper: LiveHAR(push(rd32, rgb)) on top of the config-driven HarSession (har/session.py)."""
from __future__ import annotations
from discosim.har.session import HarSession, load_model_config


class LiveHAR(HarSession):
    """Two-input (radar + camera) session; `ckpt` overrides model_path of configs/model_config.yaml."""
    def __init__(self, ckpt=None, config=None):
        cfg = load_model_config(config)
        if ckpt: cfg["model_path"] = str(ckpt)
        super().__init__(cfg)
        self._radar = next(b["name"] for b in self.inputs if b["kind"] == "rd32")
        self._cam = next((b["name"] for b in self.inputs if b["kind"] == "rgb"), None)

    def push(self, rd32, rgb=None):
        return super().push({self._radar: rd32, **({self._cam: rgb} if self._cam else {})})


def sim_to_model(config=None):
    return dict(load_model_config(config).get("label_map") or {})
