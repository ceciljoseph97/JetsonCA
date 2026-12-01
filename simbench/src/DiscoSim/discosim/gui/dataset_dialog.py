"""Run > Generate Infineon data set...: every tools/ifx_clips option in one dialog, run as parallel background processes
with progress, stop / resume, and the equivalent command line to copy (another PC gives the same data from the same
options and seeds). The options <-> arguments mapping lives in tools/ifx_jobs.py (no Qt), shared with scripts."""
from __future__ import annotations
import json, os, re, sys
from pathlib import Path
from PySide6 import QtCore, QtGui, QtWidgets

from discosim.tools.ifx_jobs import Options, CLASSES, MODALITIES, shard_args, command_line, estimate

PROGRESS = re.compile(r"^(\d+)/(\d+) ")
SELECTED = re.compile(r"^(\d+) takes selected, (\d+) to do")
TIPS = {
    "sync": "every sensor on one system clock: radar1, radar2 and the cameras at the same 100 instants (33.3 Hz)",
    "async": "every sensor on its own clock as on the real bench (drift, jitter, latency, drops); frames rendered at their "
             "true capture time, aligned to radar1 by host arrival (*_miss flags repeats); radar2 keeps its own stream",
    "raw": "raw IF (3 RX x 32 chirps x 64 samples per frame) for waveform models; float16 stores raw / rms (scale kept)",
    "shards": "parallel processes; each takes every n-th take. Stop any time: Start again continues with the missing takes",
}


def _checks(names, checked, tips=None):
    w = QtWidgets.QWidget(); l = QtWidgets.QHBoxLayout(w); l.setContentsMargins(0, 0, 0, 0); boxes = {}
    for n in names:
        c = QtWidgets.QCheckBox(n); c.setChecked(n in checked)
        if tips and n in tips: c.setToolTip(tips[n])
        l.addWidget(c); boxes[n] = c
    l.addStretch(1); return w, boxes


class DatasetDialog(QtWidgets.QDialog):
    def __init__(self, parent, root: Path, log=print):
        super().__init__(parent); self.root = Path(root); self.log = log; self.procs = []; self.state = {}
        self.setWindowTitle("Generate Infineon data set (tools/ifx_clips)"); self.setModal(False)
        self.settings = QtCore.QSettings("DiscoSim", "DiscoSim")
        try: o = Options(**json.loads(self.settings.value("dataset/options", "{}") or "{}"))
        except Exception: o = Options()
        try:
            from discosim.avatar import characters as chs
            self.all_chars = [c["name"] for c in chs.available()]
        except Exception as e:
            self.all_chars = []; self.log(f"data set: character list unavailable ({e})")
        outer = QtWidgets.QVBoxLayout(self)
        sc = QtWidgets.QScrollArea(); sc.setWidgetResizable(True); sc.setFrameShape(QtWidgets.QFrame.NoFrame)
        body = QtWidgets.QWidget(); f = QtWidgets.QFormLayout(body); sc.setWidget(body); outer.addWidget(sc, 1)
        # output
        row = QtWidgets.QHBoxLayout(); self.out = QtWidgets.QLineEdit(o.out); b = QtWidgets.QPushButton("Browse...")
        b.clicked.connect(self._browse); row.addWidget(self.out, 1); row.addWidget(b); f.addRow("output folder", row)
        # what
        w, self.cls = _checks(CLASSES, o.classes); f.addRow("classes", w)
        row = QtWidgets.QHBoxLayout(); self.chars = QtWidgets.QLineEdit(o.characters)
        self.chars.setToolTip("all, or a comma list of character names")
        self.chars_lbl = QtWidgets.QLabel(""); row.addWidget(self.chars, 1); row.addWidget(self.chars_lbl); f.addRow("characters", row)
        self.reps = QtWidgets.QSpinBox(); self.reps.setRange(1, 100); self.reps.setValue(int(o.reps))
        self.reps.setToolTip("takes per class and character (each with its own seed)"); f.addRow("repetitions", self.reps)
        self.seed0 = QtWidgets.QSpinBox(); self.seed0.setRange(0, 10_000_000); self.seed0.setValue(int(o.seed0))
        self.seed0.setToolTip("seed offset: the same options and seed give the same takes on any PC"); f.addRow("seed offset", self.seed0)
        # clocks + sensors
        w, self.clk = _checks(["sync", "async"], o.clocks, TIPS); f.addRow("clocks", w)
        w, self.mod = _checks(MODALITIES, o.modalities); f.addRow("cameras (radar always)", w)
        try:
            from discosim.core import features
            if not features.has("render"):
                for c in self.mod.values(): c.setChecked(False); c.setEnabled(False); c.setToolTip(features.why_not("render") or "")
        except Exception: pass
        # raw IF
        self.raw_reps = QtWidgets.QComboBox(); self.raw_reps.addItems(["all", "first rep only", "none"]); self.raw_reps.setToolTip(TIPS["raw"])
        self.raw_reps.setCurrentText({"all": "all", "0": "first rep only", "": "none", "none": "none"}.get(o.raw_reps, "all")); f.addRow("raw IF for", self.raw_reps)
        w, self.raw_rad = _checks(["radar1", "radar2"], o.raw_radars); f.addRow("raw IF radars", w)
        w, self.raw_clk = _checks(["sync", "async"], o.raw_clocks); f.addRow("raw IF clocks", w)
        self.raw_dtype = QtWidgets.QComboBox(); self.raw_dtype.addItems(["float16", "float32"]); self.raw_dtype.setCurrentText(o.raw_dtype)
        f.addRow("raw IF storage", self.raw_dtype)
        self.map_dtype = QtWidgets.QComboBox(); self.map_dtype.addItems(["float16", "float32"]); self.map_dtype.setCurrentText(o.map_dtype)
        f.addRow("map storage", self.map_dtype)
        self.shards = QtWidgets.QSpinBox(); self.shards.setRange(1, max(1, os.cpu_count() or 1)); self.shards.setValue(int(o.shards))
        self.shards.setToolTip(TIPS["shards"]); f.addRow("parallel processes", self.shards)
        self.info_chk = QtWidgets.QCheckBox("write README + config next to the data when done (tools/ifx_info)"); self.info_chk.setChecked(True)
        f.addRow(self.info_chk)
        self.preset_lbl = QtWidgets.QLabel(self._preset_text()); self.preset_lbl.setWordWrap(True)
        self.preset_lbl.setStyleSheet("color:#8a929c"); f.addRow("radar preset", self.preset_lbl)
        self.est = QtWidgets.QLabel(""); self.est.setStyleSheet("font-weight:600"); f.addRow("size", self.est)
        self.cmd = QtWidgets.QPlainTextEdit(); self.cmd.setReadOnly(True); self.cmd.setMaximumHeight(90)
        self.cmd.setStyleSheet("font-family:Consolas,monospace;font-size:11px"); f.addRow("command (PowerShell)", self.cmd)
        # run
        self.bar = QtWidgets.QProgressBar(); self.bar.setRange(0, 1); self.bar.setValue(0); outer.addWidget(self.bar)
        self.status = QtWidgets.QLabel("Stop any time; Start again continues with the missing takes."); self.status.setWordWrap(True)
        outer.addWidget(self.status)
        btns = QtWidgets.QHBoxLayout(); outer.addLayout(btns)
        self.copy_btn = QtWidgets.QPushButton("Copy command"); self.copy_btn.clicked.connect(self._copy); btns.addWidget(self.copy_btn)
        btns.addStretch(1)
        self.start_btn = QtWidgets.QPushButton("Start"); self.start_btn.clicked.connect(self.start); btns.addWidget(self.start_btn)
        self.stop_btn = QtWidgets.QPushButton("Stop"); self.stop_btn.clicked.connect(self.stop); self.stop_btn.setEnabled(False); btns.addWidget(self.stop_btn)
        b = QtWidgets.QPushButton("Close"); b.clicked.connect(self.close); btns.addWidget(b)
        for wd in (self.out, self.chars):
            wd.textChanged.connect(self._update)
        for wd in (self.reps, self.seed0, self.shards): wd.valueChanged.connect(self._update)
        for wd in (self.raw_reps, self.raw_dtype, self.map_dtype): wd.currentTextChanged.connect(self._update)
        for d in (self.cls, self.clk, self.mod, self.raw_rad, self.raw_clk):
            for c in d.values(): c.toggled.connect(self._update)
        g = (parent.screen() if parent else QtGui.QGuiApplication.primaryScreen()).availableGeometry()
        self.resize(min(760, int(g.width() * 0.6)), min(820, int(g.height() * 0.85)))
        self._update()

    # ------------------------------------------------------------------ options
    def options(self) -> Options:
        sel = lambda d: [k for k, c in d.items() if c.isChecked()]
        return Options(out=self.out.text().strip() or "outputs/ifx/sim", classes=sel(self.cls), characters=self.chars.text().strip() or "all",
                       reps=self.reps.value(), clocks=sel(self.clk), modalities=sel(self.mod),
                       raw_reps={"all": "all", "first rep only": "0", "none": "none"}[self.raw_reps.currentText()],
                       raw_radars=sel(self.raw_rad), raw_clocks=sel(self.raw_clk), raw_dtype=self.raw_dtype.currentText(),
                       map_dtype=self.map_dtype.currentText(), seed0=self.seed0.value(), shards=self.shards.value())

    def _n_chars(self, o):
        if o.characters.strip() == "all": return len(self.all_chars)
        names = [c.strip() for c in o.characters.split(",") if c.strip()]
        unknown = [c for c in names if self.all_chars and c not in self.all_chars]
        self.chars_lbl.setText(f"unknown: {', '.join(unknown)}" if unknown else f"{len(names)} selected")
        return len(names)

    def _problems(self, o):
        p = []
        if not o.classes: p.append("pick at least one class")
        if not o.clocks: p.append("pick at least one clock")
        if o.raw_reps != "none" and not o.raw_radars: p.append("pick a radar for the raw IF (or raw IF for: none)")
        if o.raw_reps != "none" and not [c for c in o.raw_clocks if c in o.clocks]: p.append("raw IF clocks must include a recorded clock")
        return p

    def _update(self, *_):
        o = self.options(); n = self._n_chars(o)
        if o.characters.strip() == "all": self.chars_lbl.setText(f"{n} characters")
        e = estimate(o, n); p = self._problems(o)
        self.est.setText(f"{e['takes']:,} takes, {e['files']:,} files, about {e['mb'] / 1024:.1f} GB "
                         f"({e['mb_per_take']:.1f} MB per take; cameras rough)" + (f"  -  {'; '.join(p)}" if p else ""))
        self.cmd.setPlainText(command_line(o)); self.start_btn.setEnabled(not p and not self.procs)

    def _preset_text(self):
        try:
            from discosim.core import registry
            r = registry.make("bgt60tr13c_ifx_gesture")
            lay = " · ".join(f"RX{i + 1} ({x * 1e3:+.1f}, {y * 1e3:+.1f}) mm" for i, (x, y) in enumerate(r.rx_layout))
            return (f"bgt60tr13c_ifx_gesture: 58.5-62.5 GHz, 64 samples, 32 chirps, 33.3 Hz; RX layout {lay}; noise, leakage and "
                    f"hand gain calibrated (configs/sensors/bgt60tr13c_ifx_gesture.json). Edit radars in the Inspector.")
        except Exception as e:
            return f"bgt60tr13c_ifx_gesture preset not found ({e}); run tools/ifx_calibrate --write first"

    def _browse(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Output folder", str(self.root / self.out.text()))
        if d: self.out.setText(d)

    def _copy(self):
        QtGui.QGuiApplication.clipboard().setText(self.cmd.toPlainText()); self.status.setText("Command copied.")

    # ------------------------------------------------------------------ run
    def _proc(self, args, tag):
        p = QtCore.QProcess(self); p.setWorkingDirectory(str(self.root))
        env = QtCore.QProcessEnvironment.systemEnvironment(); env.insert("PYTHONUNBUFFERED", "1"); p.setProcessEnvironment(env)
        p.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        p.readyReadStandardOutput.connect(lambda p=p, t=tag: self._read(p, t))
        p.finished.connect(lambda code, _st, t=tag: self._finished(t, code))
        p.start(sys.executable, ["-u", "-m", *args]); return p

    def start(self):
        o = self.options()
        if self._problems(o): return
        self.settings.setValue("dataset/options", json.dumps(o.to_dict()))
        self.state = {i: {"done": 0, "todo": None, "rc": None} for i in range(o.shards)}
        self.procs = [self._proc(["discosim.tools.ifx_clips", *a], i) for i, a in enumerate(shard_args(o))]
        self._opts = o; self.start_btn.setEnabled(False); self.stop_btn.setEnabled(True); self.bar.setRange(0, 0)
        self.status.setText(f"running {o.shards} process(es) -> {o.out}"); self.log(f"data set: started -> {o.out}  ({command_line(o)})")

    def _read(self, p, tag):
        for line in bytes(p.readAllStandardOutput()).decode(errors="replace").splitlines():
            line = line.strip()
            if not line: continue
            m = SELECTED.match(line); st = self.state.get(tag)
            if m and st is not None: st["todo"] = int(m.group(2))
            m = PROGRESS.match(line)
            if m and st is not None: st["done"] = int(m.group(1)); st["todo"] = int(m.group(2))
            if m is None or int(m.group(1)) % 10 == 0 or "Error" in line or "Traceback" in line:
                self.log(f"[data set {tag}] {line}")
        self._progress()

    def _progress(self):
        todo = [s["todo"] for s in self.state.values()]
        if any(t is None for t in todo): return
        tot = sum(todo); done = sum(s["done"] for s in self.state.values())
        self.bar.setRange(0, max(1, tot)); self.bar.setValue(done)
        self.status.setText(f"{done} / {tot} takes" + ("" if tot else " (nothing to do: all takes exist)"))

    def _finished(self, tag, code):
        if tag == "info":
            self.log(f"data set: README / config written ({'ok' if code == 0 else f'exit {code}'})"); return
        self.state[tag]["rc"] = code
        if any(s["rc"] is None for s in self.state.values()): return
        ok = all(s["rc"] == 0 for s in self.state.values())
        self.procs = []; self.stop_btn.setEnabled(False); self.bar.setRange(0, 1); self.bar.setValue(1 if ok else 0)
        self.status.setText("done" if ok else "stopped or failed (see the console); Start again continues with the missing takes")
        self.log(f"data set: {'done' if ok else 'stopped / failed'} -> {self._opts.out}")
        if ok and self.info_chk.isChecked():
            out = Path(self._opts.out); root = out.parent if out.name in ("sim", "sync", "async") else out
            self._info = self._proc(["discosim.tools.ifx_info", "--out", str(root), "--reps", str(self._opts.reps)], "info")
        self._update()

    def stop(self):
        for p in self.procs:
            if p.state() != QtCore.QProcess.NotRunning:
                p.terminate()
                if not p.waitForFinished(3000): p.kill()
        self.status.setText("stopped; Start again continues with the missing takes")

    def closeEvent(self, e):
        if self.procs and any(p.state() != QtCore.QProcess.NotRunning for p in self.procs):
            r = QtWidgets.QMessageBox.question(self, "Data set running", "Generation is still running. Keep it running in the background?",
                                               QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No | QtWidgets.QMessageBox.Cancel)
            if r == QtWidgets.QMessageBox.Cancel: e.ignore(); return
            if r == QtWidgets.QMessageBox.No: self.stop()
            else: self.hide(); e.ignore(); return
        super().closeEvent(e)
