"""External real-time model session (config-driven). Runs OUTSIDE the simulator - its own process, any machine.

    python model_session.py [--config configs/model_config.yaml] [--host localhost] [--port 5556] [--headless]

Loads the model described by the model config (har/session.py: crossattention | torchscript | onnx), connects to a
running DiscoSim over the model link (io/model_link.py), announces the inputs it needs, receives synchronized samples,
runs the model and sends its class probabilities back. GUI: confidence bars, probability history, ground truth vs
prediction, running accuracy, latency. --headless prints one line per decision (scripts, Jetson, CI)."""
from __future__ import annotations
import argparse, csv, sys, threading, time
from collections import deque
from pathlib import Path
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from discosim.har.session import HarSession, load_model_config
from discosim.io.model_link import ModelLinkClient


class SessionRunner:
    """Model + link, no GUI. callback(event, dict) for: status, decision, filling."""
    def __init__(self, config, host="localhost", port=5556, callback=None, csv_path=None, session_id=None, loop_refill=None):
        self.cfg = load_model_config(config); self.cb = callback or (lambda *a: None)
        # loop wrap (t goes back, same epoch): True -> clear and refill the window, False -> keep filling across the wrap
        self.loop_refill = bool(self.cfg.get("loop_refill", False) if loop_refill is None else loop_refill); self.last_t = None; self.loops = 0
        self.cb("status", {"text": f"loading model '{self.cfg.get('name')}' ({self.cfg.get('framework')})..."})
        t0 = time.time(); self.har = HarSession(self.cfg); self.load_s = time.time() - t0
        h = self.har
        import os, socket
        hello = {"session": session_id, "config": str(self.cfg["_path"]), "pid": os.getpid(), "host": socket.gethostname(), "name": h.name, "framework": h.framework, "device": h.device, "labels": h.labels, "window": h.seq,
                 "trigger": h.trigger, "inputs": [{"kind": b["kind"], "source": b["source"]} for b in h.inputs]}
        self.link = ModelLinkClient(host, port, hello); self.host, self.port = host, port
        self.running = True; self.epoch = None; self.samples = 0; self.decisions = 0; self.infer_ms = 0.0
        self.last_sample_wall = 0.0; self.csv = None
        if csv_path:
            self.csv_f = open(csv_path, "w", newline=""); self.csv = csv.writer(self.csv_f)
            self.csv.writerow(["t", "epoch", "gt", "pred", "p_max", *h.labels, "infer_ms"])

    def run(self, max_seconds=None):
        h = self.har; t_end = time.time() + max_seconds if max_seconds else None
        self.cb("status", {"text": f"model loaded in {self.load_s:.1f} s; connecting to DiscoSim at {self.host}:{self.port} (control {self.port + 1})..."})
        while self.running and (t_end is None or time.time() < t_end):
            ev = self.link.service()
            if ev == "welcome":
                w = self.link.welcome
                self.cb("status", {"text": f"connected to {w['simulator']} {w['version']}: radars {w['radars']}, optical {w['optical']}",
                                   "connected": True})
            elif ev == "detach":
                self.cb("status", {"text": f"detached by the simulator ({self.link.detached}); closing", "connected": False}); break
            elif ev == "reject":
                self.cb("status", {"text": f"rejected by the simulator: {self.link.reject}", "connected": False})
            if self.link.welcome is None:
                time.sleep(0.05); continue
            m = self.link.recv_sample(100)
            if m is None:
                if self.last_sample_wall and time.time() - self.last_sample_wall > 3:
                    self.cb("status", {"text": "connected, no samples (simulator paused?)", "connected": True}); self.last_sample_wall = 0
                continue
            topic, hdr, arrs = m; self.samples += 1; self.last_sample_wall = time.time()
            if hdr.get("epoch") != self.epoch:                      # simulator timeline jumped -> new window
                self.epoch = hdr.get("epoch"); h.reset(); self.cb("epoch", {"epoch": self.epoch, "t": hdr["t"]})
            elif self.last_t is not None and hdr["t"] < self.last_t - 0.5:    # loop wrap: same epoch, time went back (not a reordered sample)
                self.loops += 1; kept = h.fill
                if self.loop_refill: h.reset()
                self.cb("loop", {"t": hdr["t"], "prev_t": self.last_t, "refill": self.loop_refill, "kept": 0 if self.loop_refill else kept, "window": h.seq})
                self.cb("status", {"text": f"loop {self.loops}: " + ("window cleared, refilling" if self.loop_refill
                                   else f"window kept ({kept}/{h.seq}), continuing"), "connected": True})
            self.last_t = hdr["t"]
            try:
                sample = {b["name"]: arrs[f"{b['kind']}@{b['source']}"] for b in h.inputs}
            except KeyError as ex:
                self.cb("status", {"text": f"sample without {ex} (simulator did not render it yet)"}); continue
            t0 = time.perf_counter(); p = h.push(sample); ms = (time.perf_counter() - t0) * 1e3
            if p is None:
                self.cb("filling", {"fill": h.fill, "window": h.seq, "t": hdr["t"]}); continue
            self.decisions += 1; self.infer_ms = ms
            acc = h.score(hdr.get("gt")); top = h.labels[int(p.argmax())]
            self.link.result(t=hdr["t"], epoch=self.epoch, probs=p.tolist(), labels=h.labels, gt=hdr.get("gt"), fill=h.fill,
                             infer_ms=ms, pred=top)
            if self.csv: self.csv.writerow([f"{hdr['t']:.3f}", self.epoch, hdr.get("gt"), top, f"{p.max():.4f}", *[f"{x:.4f}" for x in p], f"{ms:.1f}"])
            self.cb("decision", {"t": hdr["t"], "probs": p, "pred": top, "gt": hdr.get("gt"), "acc": acc, "scored": h.scored,
                                 "ms": ms, "mapped_gt": h.label_map.get(hdr.get("gt"))})
        self.link.close()
        if self.csv: self.csv_f.close()


def _acc(x):
    return "-" if x is None else f"{x:.2f}"


def run_headless(a):
    def cb(ev, d):
        if ev == "status": print("[status]", d["text"], flush=True)
        elif ev == "decision":
            print(f"t={d['t']:6.2f}s  gt={d['gt']!s:12s} pred={d['pred']:10s} p={d['probs'].max():.2f}  "
                  f"acc={_acc(d['acc'])}  {d['ms']:.0f} ms", flush=True)
    r = SessionRunner(a.config, a.host, a.port, cb, a.csv, a.session, a.loop_refill)
    print(f"[status] loop wrap: {'refill window' if r.loop_refill else 'keep window'}", flush=True)
    print(f"[status] session '{r.har.name}' inputs {[(b['kind'], b['source']) for b in r.har.inputs]} labels {r.har.labels}", flush=True)
    r.run(a.max_seconds)
    print(f"[status] done: {r.samples} samples, {r.decisions} decisions, accuracy "
          f"{(r.har.hits / r.har.scored) if r.har.scored else float('nan'):.2f} ({r.har.scored} scored)", flush=True)


def run_gui(a):
    from PySide6 import QtCore, QtWidgets
    import pyqtgraph as pg

    class Bus(QtCore.QObject):
        ev = QtCore.Signal(str, object)

    app = QtWidgets.QApplication(sys.argv); bus = Bus()
    w = QtWidgets.QWidget(); w.resize(760, 560); lay = QtWidgets.QVBoxLayout(w)
    title = QtWidgets.QLabel("loading..."); title.setStyleSheet("font-weight:bold;font-size:13px"); lay.addWidget(title)
    status = QtWidgets.QLabel(""); status.setWordWrap(True); lay.addWidget(status)
    info = QtWidgets.QLabel(""); info.setStyleSheet("font-family:Consolas,monospace;font-size:11px"); info.setWordWrap(True); lay.addWidget(info)
    bars_box = QtWidgets.QGroupBox("class probabilities"); bars_l = QtWidgets.QVBoxLayout(bars_box); lay.addWidget(bars_box)
    plot = pg.PlotWidget(background="w"); plot.setYRange(0, 1); plot.setLabel("bottom", "sim time", "s"); plot.addLegend(offset=(5, 5))
    plot.setMinimumHeight(200); lay.addWidget(plot, 1)
    row = QtWidgets.QHBoxLayout(); lay.addLayout(row)
    b_reset = QtWidgets.QPushButton("Reset window"); row.addWidget(b_reset)
    loop_chk = QtWidgets.QCheckBox("Refill window on loop"); row.addWidget(loop_chk); row.addStretch(1)
    loop_chk.setToolTip("When the simulator loops back to 0 s:\n on  - clear the window and fill it again from the loop start\n"
                        " off - keep the window and continue (end of the loop followed by its start)")
    state = {"bars": {}, "curves": {}, "hist": deque(maxlen=300)}

    def build(r):
        h = r.har
        w.setWindowTitle(f"DiscoSim model session - {h.name}"); loop_chk.setChecked(r.loop_refill)
        title.setText(f"{h.name}   ({h.framework}, {h.device}, window {h.seq} frames, trigger {h.trigger})")
        info.setText(f"config {r.cfg['_path']}\ninputs  {[(b['name'], b['kind'], b['source']) for b in h.inputs]}\n"
                     f"labels  {h.labels}\nlink    data tcp://{a.host}:{a.port}, control tcp://{a.host}:{a.port + 1}")
        cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]
        for i, l in enumerate(h.labels):
            bar = QtWidgets.QProgressBar(); bar.setRange(0, 100); bar.setFormat(f"{l}  %p%"); bars_l.addWidget(bar); state["bars"][l] = bar
            state["curves"][l] = plot.plot([], [], pen=pg.mkPen(cols[i % len(cols)], width=2), name=l)
        state["res"] = QtWidgets.QLabel("waiting for samples"); bars_l.addWidget(state["res"])

    def on_ev(ev, d):
        r = state.get("runner")
        if ev == "quit":
            if a.screenshot: w.grab().save(a.screenshot)
            app.quit(); return
        if ev == "ready": build(d); return
        if ev == "status": status.setText(d["text"]); return
        if ev == "epoch":                                               # timeline jumped: new history (no line back in time)
            state["hist"].clear(); state["t_off"] = 0.0
            for c in state["curves"].values(): c.setData([], [])
            return
        if ev == "loop":                                                # loop wrap: refill -> new plot; keep -> plot continues
            if d["refill"]:
                state["hist"].clear(); state["t_off"] = 0.0
                for c in state["curves"].values(): c.setData([], [])
                state["res"].setText(f"loop: refilling window 0/{d['window']}")
            else:
                state["t_off"] = state.get("t_off", 0.0) + d["prev_t"] - d["t"] + 1.0 / 3   # continuous time axis
            return
        if ev == "filling": state["res"].setText(f"filling window {d['fill']}/{d['window']}  (t={d['t']:.1f} s)"); return
        if ev == "decision":
            for l, p in zip(r.har.labels, d["probs"]): state["bars"][l].setValue(int(100 * p))
            state["hist"].append((d["t"] + state.get("t_off", 0.0), d["probs"]))
            T = np.array([x[0] for x in state["hist"]]); P = np.array([x[1] for x in state["hist"]])
            for i, l in enumerate(r.har.labels): state["curves"][l].setData(T, P[:, i])
            ok = "" if d["mapped_gt"] is None else ("  OK" if d["mapped_gt"] == d["pred"] else f"  (expected {d['mapped_gt']})")
            state["res"].setText(f"t={d['t']:.1f} s   GT {d['gt']}  ->  pred {d['pred']} ({d['probs'].max():.2f}){ok}   |   "
                                 f"running acc {_acc(d['acc'])} ({d['scored']})   |   "
                                 f"inference {d['ms']:.0f} ms   |   {r.samples} samples")
    bus.ev.connect(on_ev)

    def work():
        r = SessionRunner(a.config, a.host, a.port, lambda e, d: bus.ev.emit(e, d), a.csv, a.session, a.loop_refill)
        state["runner"] = r; bus.ev.emit("ready", r); r.run(a.max_seconds)
        if a.max_seconds or r.link.detached: bus.ev.emit("quit", None)
    th = threading.Thread(target=work, daemon=True); th.start()
    b_reset.clicked.connect(lambda: state.get("runner") and state["runner"].har.reset())
    loop_chk.toggled.connect(lambda on: state.get("runner") and setattr(state["runner"], "loop_refill", on))
    w.show(); rc = app.exec()
    if state.get("runner"): state["runner"].running = False
    th.join(2.0); sys.exit(rc)


def main():
    ap = argparse.ArgumentParser(description="DiscoSim external model session")
    ap.add_argument("--config", default=None, help="model config YAML (default configs/model_config.yaml)")
    ap.add_argument("--host", default="localhost"); ap.add_argument("--port", type=int, default=5556, help="simulator data port (control = port + 1)")
    ap.add_argument("--headless", action="store_true"); ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--csv", default=None, help="write every decision to this CSV")
    ap.add_argument("--screenshot", default=None, help="GUI: save the window when --max-seconds ends")
    ap.add_argument("--loop-refill", dest="loop_refill", action="store_true", default=None,
                    help="clear and refill the window when the simulator loops (default: model config loop_refill, else keep)")
    ap.add_argument("--keep-on-loop", dest="loop_refill", action="store_false", help="keep the window across a loop wrap")
    ap.add_argument("--session", default=None, help="session id (set by the simulator when it attaches the model)")
    a = ap.parse_args()
    (run_headless if a.headless else run_gui)(a)


if __name__ == "__main__":
    main()
