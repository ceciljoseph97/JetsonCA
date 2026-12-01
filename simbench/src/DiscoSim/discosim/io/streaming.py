"""ZeroMQ publisher used by the simulator. Message = [topic, json header, array bytes...]; the header lists every
array as {name, dtype, shape} in the order of the byte frames. decode() turns a received message back into
(topic, header, {name: ndarray})."""
import json
import numpy as np


class Publisher:
    def __init__(self, port=5556):
        import zmq
        self.ctx = zmq.Context.instance(); self.sock = self.ctx.socket(zmq.PUB)
        self.sock.setsockopt(zmq.SNDHWM, 200); self.sock.bind(f"tcp://*:{port}"); self.port = port

    def send(self, topic, header, arrays):
        hdr = dict(header); hdr["arrays"] = [{"name": k, "dtype": str(v.dtype), "shape": list(v.shape)} for k, v in arrays.items()]
        self.sock.send_multipart([topic.encode(), json.dumps(hdr, default=float).encode()] +
                                 [np.ascontiguousarray(v).tobytes() for v in arrays.values()], copy=False)

    def close(self):
        self.sock.close(0)


def decode(parts):
    hdr = json.loads(parts[1])
    arrs = {a["name"]: np.frombuffer(b, dtype=a["dtype"]).reshape(a["shape"]) for a, b in zip(hdr.get("arrays", []), parts[2:])}
    return parts[0].decode(), hdr, arrs


def subscribe_example(port=5556, host="localhost"):
    """python -c "from discosim.io.streaming import subscribe_example as s; s()" -> prints incoming messages."""
    import zmq
    s = zmq.Context.instance().socket(zmq.SUB); s.connect(f"tcp://{host}:{port}"); s.setsockopt(zmq.SUBSCRIBE, b"")
    while True:
        topic, hdr, arrs = decode(s.recv_multipart())
        print(topic, hdr.get("t"), {k: v.shape for k, v in arrs.items()})


TOPICS = {
    "radar/<name>": "header {t, label, compute_ms}; arrays rd_db [range,doppler] f32, rd32 [3,32,32] f32, points [N,6] f32 (x,y,z,v,snr_db,R)",
    "camera/rgb": "header {t}; arrays image [H,W,3] u8",
    "camera/depth": "header {t}; arrays depth [H,W] f32 metres (0 = no return)",
    "camera/thermal": "header {t}; arrays thermal [h,w] f32 deg C",
    "sample/<trigger>": "model-link sample (io/model_link.py): header {t, gt, epoch, trigger}; arrays '<kind>@<source>' "
                        "(rd32@radar1 [3,32,32] f32, rgb@camera_rgb [H,W,3] u8, thermal@thermal [h,w] f32 C, depth@depth [H,W] f32 m)",
}
