"""Model link: protocol between the simulator and external, config-driven model sessions (ZeroMQ).

The simulator never loads a model. A model session (har/session_app.py, any process / machine) connects, says which
sensor products it needs, and gets synchronized samples; it may send its outputs back for display and logging.

  data     PUB    tcp://*:<port>       topic "sample/<trigger>"   header {t, gt, epoch, trigger}
                                       arrays "<kind>@<source>": rd32@radar1 [3,32,32] f32 | rgb@camera_rgb [H,W,3] u8 |
                                       thermal@thermal [h,w] f32 deg C | depth@depth [H,W] f32 m
  control  ROUTER tcp://*:<port + 1>   JSON from sessions (DEALER):
           hello  {session, name, framework, device, labels, window, trigger, inputs: [{kind, source}]}
           beat   {session}                                    (every second; sessions expire after 5 s of silence)
           result {session, t, epoch, probs, labels, gt, fill, infer_ms}
           bye    {session}
           replies: welcome {simulator, version, data_port, radars, optical} | reject {reason}
           server -> session: detach {reason}   (the simulator detaches the model; the session closes)
`epoch` changes whenever the simulator timeline jumps (scrub, loop, scenario edit): sessions clear their window.
`gt` is the simulator's ground-truth action at t (for scoring only)."""
from __future__ import annotations
import json, threading, time, uuid

KINDS = ("rd32", "rgb", "thermal", "depth")


class ModelLinkServer:
    """Simulator side. on_event(kind, session_id, payload) is called from the link thread
    (kind: 'hello' | 'result' | 'gone'); sensors() -> {"radars": [...], "optical": {"rgb": "camera_rgb", ...}}."""
    TIMEOUT_S = 5.0

    def __init__(self, port, data_port, sensors, on_event, version=""):
        self.port, self.data_port, self.sensors, self.on_event, self.version = port, data_port, sensors, on_event, version
        self.sessions = {}; self.running = True; self.error = None; self._lock = threading.Lock(); self._out = []
        import zmq                                                        # bind here: a busy port raises in the caller
        self.sock = zmq.Context.instance().socket(zmq.ROUTER); self.sock.setsockopt(zmq.LINGER, 0)
        try:
            self.sock.bind(f"tcp://*:{port}")
        except Exception:
            self.sock.close(0); raise
        self.th = threading.Thread(target=self._run, daemon=True, name="model-link"); self.th.start()

    def detach(self, sid, reason="detached by the simulator"):
        with self._lock:
            s = self.sessions.get(sid)
            if s: self._out.append((s["ident"], {"op": "detach", "reason": reason}))
        return s is not None

    def needs(self):
        """{trigger radar: sorted [(kind, source)]} over all live sessions."""
        out = {}
        with self._lock:
            for s in self.sessions.values():
                for b in s["inputs"]: out.setdefault(s["trigger"], set()).add((b["kind"], b["source"]))
        return {k: sorted(v) for k, v in out.items()}

    def snapshot(self):
        with self._lock: return {k: dict(v) for k, v in self.sessions.items()}

    def _validate(self, h):
        sens = self.sensors(); radars = set(sens["radars"]); optical = sens["optical"]
        if h.get("trigger") not in radars: return f"trigger radar '{h.get('trigger')}' not in the scene {sorted(radars)}"
        for b in h.get("inputs", []):
            k, src = b.get("kind"), b.get("source")
            if k not in KINDS: return f"unknown input kind '{k}' (known: {KINDS})"
            if k == "rd32" and src not in radars: return f"radar '{src}' not in the scene"
            if k != "rd32" and optical.get(k) != src: return f"no enabled {k} sensor named '{src}' (have {optical})"
        return None

    def _run(self):
        import zmq
        sock = self.sock
        poller = zmq.Poller(); poller.register(sock, zmq.POLLIN)
        while self.running:
            with self._lock: out, self._out = self._out, []
            for ident, msg in out: sock.send_multipart([ident, json.dumps(msg).encode()])
            if poller.poll(100):
                ident, raw = sock.recv_multipart()[:2]
                try: m = json.loads(raw)
                except Exception: continue
                sid, op = m.get("session", ""), m.get("op")
                if op == "hello":
                    why = self._validate(m)
                    if why:
                        sock.send_multipart([ident, json.dumps({"op": "reject", "reason": why}).encode()])
                        self.on_event("reject", sid, {"name": m.get("name"), "reason": why}); continue
                    sens = self.sensors()
                    with self._lock: self.sessions[sid] = {**m, "seen": time.time(), "ident": ident, "results": 0}
                    sock.send_multipart([ident, json.dumps({"op": "welcome", "simulator": "DiscoSim", "version": self.version,
                                                            "data_port": self.data_port, **sens}).encode()])
                    self.on_event("hello", sid, m)
                elif sid in self.sessions:
                    with self._lock:
                        self.sessions[sid]["seen"] = time.time()
                        if op == "result": self.sessions[sid]["results"] += 1
                    if op == "result": self.on_event("result", sid, m)
                    elif op == "bye":
                        with self._lock: self.sessions.pop(sid, None)
                        self.on_event("gone", sid, {"reason": "closed"})
                elif op in ("beat", "result"):                       # unknown session (simulator restarted): ask to re-hello
                    sock.send_multipart([ident, json.dumps({"op": "rehello"}).encode()])
            now = time.time()
            for sid in [k for k, v in self.snapshot().items() if now - v["seen"] > self.TIMEOUT_S]:
                with self._lock: self.sessions.pop(sid, None)
                self.on_event("gone", sid, {"reason": f"no heartbeat for {self.TIMEOUT_S:g} s"})
        sock.close(0)

    def stop(self):
        self.running = False; self.th.join(1.0)


class ModelLinkClient:
    """Session side: hello / heartbeat / results on the control socket, samples from the data socket."""
    def __init__(self, host, data_port, hello, control_port=None):
        import zmq
        self.zmq = zmq; self.host = host; self.data_port = data_port; self.control_port = control_port or data_port + 1
        self.id = hello.get("session") or uuid.uuid4().hex[:8]; self.hello_msg = {**hello, "op": "hello", "session": self.id}
        ctx = zmq.Context.instance()
        self.ctl = ctx.socket(zmq.DEALER); self.ctl.setsockopt(zmq.LINGER, 0); self.ctl.connect(f"tcp://{host}:{self.control_port}")
        self.sub = ctx.socket(zmq.SUB); self.sub.setsockopt(zmq.RCVHWM, 1000); self.sub.connect(f"tcp://{host}:{data_port}")
        self.sub.setsockopt(zmq.SUBSCRIBE, f"sample/{hello['trigger']}".encode())
        self.welcome = None; self.reject = None; self.detached = None; self._last_beat = 0.0; self._last_hello = 0.0

    def _send(self, m): self.ctl.send(json.dumps({**m, "session": self.id}, default=float).encode())

    def service(self):
        """Call often: (re)sends hello until welcomed, heartbeats, reads control replies. Returns 'welcome' | 'reject' | None."""
        now = time.time(); ev = None
        if self.welcome is None and now - self._last_hello > 2.0:
            self._send(self.hello_msg); self._last_hello = now
        elif self.welcome is not None and now - self._last_beat > 1.0:
            self._send({"op": "beat"}); self._last_beat = now
        while self.ctl.poll(0):
            m = json.loads(self.ctl.recv())
            if m["op"] == "welcome": self.welcome = m; self.reject = None; ev = "welcome"
            elif m["op"] == "reject": self.reject = m["reason"]; ev = "reject"
            elif m["op"] == "rehello": self.welcome = None; self._last_hello = 0.0
            elif m["op"] == "detach": self.detached = m.get("reason", "detached"); ev = "detach"
        return ev

    def recv_sample(self, timeout_ms=100):
        from discosim.io.streaming import decode
        if not self.sub.poll(timeout_ms): return None
        return decode(self.sub.recv_multipart())

    def result(self, **m): self._send({"op": "result", **m})

    def close(self):
        try: self._send({"op": "bye"})
        except Exception: pass
        self.ctl.close(0); self.sub.close(0)
