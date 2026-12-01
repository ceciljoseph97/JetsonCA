"""Model link protocol without GUI or model: hello / reject / samples / results / heartbeat timeout."""
import time
import numpy as np
from discosim.io.model_link import ModelLinkServer, ModelLinkClient
from discosim.io.streaming import Publisher


def test_model_link_roundtrip():
    events = []; port = 5641
    sensors = lambda: {"radars": ["radar1", "radar2"], "optical": {"rgb": "camera_rgb", "thermal": "thermal"}}
    srv = ModelLinkServer(port + 1, port, sensors, lambda *e: events.append(e), "test"); pub = Publisher(port)
    bad = ModelLinkClient("localhost", port, {"name": "bad", "trigger": "radar9", "inputs": []})
    ok = ModelLinkClient("localhost", port, {"name": "m", "framework": "onnx", "labels": ["a", "b"], "window": 3,
                                             "trigger": "radar1", "inputs": [{"kind": "rd32", "source": "radar1"},
                                                                             {"kind": "rgb", "source": "camera_rgb"}]})
    t0 = time.time()
    while (ok.welcome is None or bad.reject is None) and time.time() - t0 < 5:
        ok.service(); bad.service(); time.sleep(0.02)
    assert ok.welcome and "radar1" in ok.welcome["radars"], "no welcome"
    assert bad.reject and "radar9" in bad.reject, "bad trigger not rejected"
    assert srv.needs() == {"radar1": [("rd32", "radar1"), ("rgb", "camera_rgb")]}, srv.needs()
    time.sleep(0.3)                                                     # SUB join
    rd = np.random.rand(3, 32, 32).astype(np.float32); img = np.random.randint(0, 255, (224, 224, 3), np.uint8)
    pub.send("sample/radar1", {"t": 1.25, "gt": "walk", "epoch": 7, "trigger": "radar1"}, {"rd32@radar1": rd, "rgb@camera_rgb": img})
    pub.send("sample/radar2", {"t": 1.25}, {"rd32@radar2": rd})          # other trigger: must not arrive
    m = ok.recv_sample(2000); assert m is not None, "no sample"
    topic, hdr, arrs = m
    assert topic == "sample/radar1" and hdr["epoch"] == 7 and np.array_equal(arrs["rd32@radar1"], rd) and np.array_equal(arrs["rgb@camera_rgb"], img)
    assert ok.recv_sample(300) is None, "received a sample of another trigger"
    ok.result(t=1.25, epoch=7, probs=[0.2, 0.8], labels=["a", "b"], gt="walk", pred="b")
    t0 = time.time()
    while not any(e[0] == "result" for e in events) and time.time() - t0 < 3: ok.service(); time.sleep(0.02)
    res = [e for e in events if e[0] == "result"]; assert res and res[0][2]["probs"] == [0.2, 0.8], events
    srv.TIMEOUT_S = 1.0; t0 = time.time()                               # stop beating -> session expires
    while srv.snapshot() and time.time() - t0 < 4: time.sleep(0.1)
    assert not srv.snapshot() and any(e[0] == "gone" for e in events), "session did not expire"
    ok.close(); bad.close(); pub.close(); srv.stop()
    return f"welcome, reject ({bad.reject[:40]}...), sample decoded bit-exact, result back, heartbeat expiry"
