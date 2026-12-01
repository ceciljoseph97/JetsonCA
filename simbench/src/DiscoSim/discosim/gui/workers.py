"""Background workers. The GUI thread only posts small requests and receives results through Qt signals:
  RadarWorker   QThread scheduler + radar process: fast radar model + DSP for every radar at its own frame rate
  SensorBridge  QThread + render process: RGB / depth / thermal images (the process poses the avatar itself)
  ZmqWorker     QThread: ZeroMQ PUB socket fed from a bounded queue (never blocks the GUI)
Every process holds its own engine copy; the GUI keeps them in sync with ("config" | "scenario" | "env") messages."""
from __future__ import annotations
import multiprocessing as mp, queue, time
import numpy as np
from PySide6 import QtCore

from discosim.engine_process import serve


class _Proc:
    def __init__(self, cfg_dict, name, return_verts=False):
        ctx = mp.get_context("spawn"); self.req = ctx.Queue(); self.res = ctx.Queue()
        self.clock = ctx.Value("d", 0.0, lock=False)                     # shared sim time (lock-free double)
        self.proc = ctx.Process(target=serve, args=(cfg_dict, self.req, self.res, return_verts, self.clock), daemon=True, name=name)
        self.name = name

    def start(self): self.proc.start()
    def control(self, *msg): self.req.put(tuple(msg))

    def stop(self):
        try: self.req.put(None); self.proc.join(2.0)
        except Exception: pass
        if self.proc.is_alive(): self.proc.terminate()


class RadarWorker(QtCore.QThread):
    frame = QtCore.Signal(str, object)
    status = QtCore.Signal(str)

    def __init__(self, engine, cfg_dict):
        super().__init__(); self.engine = engine
        self.p = _Proc(cfg_dict, "discosim-radar")
        self.sim_t = 0.0; self.live = False; self.running = True; self.next_t = {}; self._reset = False; self.gen = 0
        self.drops = {}; self.count = {}; self.ready = False; self.ms = 0.0

    def control(self, *msg): self.p.control(*msg)

    def resync(self, t, reset_dsp=True):
        # bump the generation first: a batch already in flight belongs to the old timeline and is discarded,
        # so it can't write its stale next_t back over this reset (that stalled radar until sim time caught up)
        self.gen += 1; self.next_t = {r.name: t for r in self.engine.cfg.radars}; self._reset = self._reset or reset_dsp

    def run(self):
        self.p.start(); t_start = time.time()
        while self.running and not self.ready:
            try: m = self.p.res.get(timeout=0.2)
            except queue.Empty: continue
            if m[0] == "ready": self.ready = True; self.status.emit(f"radar process ready in {time.time() - t_start:.1f} s (pid {self.p.proc.pid})")
            elif m[0] == "error": self.status.emit("radar process error: " + m[1][-600:]); return
        while self.running:
            if not self.live:
                self.msleep(20); continue
            if self._reset: self._reset = False; self.p.control("reset_dsp")
            gen0 = self.gen; t = self.sim_t
            rates = {r.name: r.frame_rate_hz for r in self.engine.cfg.radars}
            for n in rates: self.next_t.setdefault(n, t)
            due = sorted((nt, n) for n, nt in self.next_t.items() if nt <= t and n in rates)
            if not due:
                self.msleep(3); continue
            nt = due[0][0]; batch = [n for tt, n in due if abs(tt - nt) < 1e-6]
            self.p.req.put(("radar", "live", batch, nt))
            try:
                m = self.p.res.get(timeout=5.0)
            except queue.Empty:
                self.status.emit("radar process timeout"); continue
            if m[0] == "error":
                self.status.emit("radar process error: " + m[1][-600:]); continue
            _, _, tt, outs, label, ms = m; self.ms = ms
            if self.gen != gen0: continue            # timeline jumped while this batch rendered: drop it
            for n in batch:
                nxt = nt + 1.0 / rates[n]
                if nxt < self.sim_t - 0.5:
                    self.drops[n] = self.drops.get(n, 0) + int((self.sim_t - nxt) * rates[n]); nxt = self.sim_t
                self.next_t[n] = nxt; self.count[n] = self.count.get(n, 0) + 1
            for n, o in outs.items():
                o["label"] = label; o["lag_s"] = self.sim_t - tt; self.frame.emit(n, o)

    def stop(self):
        self.running = False; self.wait(2000); self.p.stop()


class SensorBridge(QtCore.QThread):
    """Render process for one channel ('monitor' or 'samples').
    monitor: set `auto` to a kind and `sim_t`; the process renders by itself whenever the shared clock moves.
    samples: request(tag, kind, t) for model-link samples; newest request per tag wins, one in flight per tag."""
    frame = QtCore.Signal(str, str, float, object, float, object)     # tag, kind, t, image, render ms, verts | None
    status = QtCore.Signal(str)

    def __init__(self, cfg_dict, channel="monitor", return_verts=False):
        super().__init__(); self.channel = channel
        self.p = _Proc(cfg_dict, f"discosim-render-{channel}", return_verts)
        self.pending = {}; self.inflight = set(); self.running = True; self.ready = False
        self.served = 0; self.skipped = 0; self.render_ms = 0.0; self._auto = None

    @property
    def sim_t(self): return self.p.clock.value
    @sim_t.setter
    def sim_t(self, t): self.p.clock.value = float(t)

    @property
    def auto(self): return self._auto
    @auto.setter
    def auto(self, kind):
        if kind != self._auto: self._auto = kind; self.p.control("auto", kind)

    def request(self, tag, kind, t):
        if tag in self.pending: self.skipped += 1
        self.pending[tag] = ("render", tag, kind, float(t))

    def poke(self): self.p.control("poke")
    def control(self, *msg): self.p.control(*msg)

    def run(self):
        self.p.start(); t0 = time.time()
        while self.running:
            for tag in list(self.pending):
                if self.ready and tag not in self.inflight:
                    self.p.req.put(self.pending.pop(tag)); self.inflight.add(tag)
            try:
                m = self.p.res.get(timeout=0.01)
            except queue.Empty:
                if not self.p.proc.is_alive() and self.ready:
                    self.status.emit(f"render process '{self.channel}' exited (code {self.p.proc.exitcode})"); self.ready = False
                continue
            if m[0] == "ready":
                self.ready = True; self.gl = m[1].get("gl") or "OpenGL"
                self.status.emit(f"render process '{self.channel}' ready in {time.time() - t0:.1f} s (pid {self.p.proc.pid}, OpenGL: {self.gl})")
            elif m[0] == "frame":
                _, tag, kind, t, img, ms, verts = m
                self.inflight.discard(tag); self.served += 1; self.render_ms = ms
                self.frame.emit(tag, kind, t, img, ms, verts)
            elif m[0] == "error":
                self.inflight.clear(); self.status.emit(f"render process '{self.channel}' error: {m[1][-600:]}")

    def stop(self):
        self.running = False; self.wait(1000); self.p.stop()


class ZmqWorker(QtCore.QThread):
    status = QtCore.Signal(str)

    def __init__(self, port=5556, maxq=200):
        super().__init__(); self.port = port; self.q = queue.Queue(maxq); self.running = True
        self.sent = 0; self.dropped = 0

    def publish(self, topic, header, arrays):
        try: self.q.put_nowait((topic, header, arrays))
        except queue.Full: self.dropped += 1

    def run(self):
        from discosim.io.streaming import Publisher
        try:
            pub = Publisher(self.port)
        except Exception as ex:
            self.status.emit(f"ZeroMQ bind failed on {self.port}: {ex}"); return
        self.status.emit(f"ZeroMQ publishing on tcp://*:{self.port} (topics: radar/<name>, camera/<kind>, sample/<trigger>, model/<session>)")
        while self.running:
            try: topic, hdr, arrs = self.q.get(timeout=0.1)
            except queue.Empty: continue
            try: pub.send(topic, hdr, arrs); self.sent += 1
            except Exception as ex: self.status.emit(f"zmq send failed: {ex}")
        pub.close()

    def stop(self):
        self.running = False; self.wait(1500)
