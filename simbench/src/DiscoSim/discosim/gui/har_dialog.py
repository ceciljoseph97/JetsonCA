"""Run > Generate HAR data set...: every tools/har_clips option in one dialog (activities, characters, repeats, sync /
async clocks, modalities, duration, camera rate, radar preset), a "Verify motions" run first (one sheet per activity and
the numbers per take, tools/har_clips --check), then generation as parallel background processes with progress, stop /
resume and the command line to copy. Options <-> arguments: tools/har_jobs.py (no Qt). Same run machinery as the
Infineon dialog (gui/dataset_dialog.py)."""
from __future__ import annotations
import json, os
from pathlib import Path
from PySide6 import QtCore, QtGui, QtWidgets

from discosim.gui.dataset_dialog import DatasetDialog, _checks
from discosim.tools.har_jobs import Options, ACTIVITIES, MODALITIES, RADAR_PRESETS, SCENES, shard_args, check_args, command_line, estimate

TIPS = {"sync": "every sensor on one system clock: radars at their frame rate, cameras at the camera rate, same instants",
        "async": "every sensor on its own clock as on the real bench: BGT60 USB radars (radar2 not locked to radar1), USB webcam, "
                 "depth with RGB, thermal core at 8.7 Hz; host and true time stamps in meta.timing",
        "walk_slow": "slow walk through random waypoints in front of the sensors", "walk_fast": "normal-to-brisk walk",
        "sit_floor": "sits down on the floor and stretches, stays seated", "stand_up": "seated on the floor, gets up, stands",
        "wave": "waves twice, then stands", "exercise": "jumping jacks, side twists, squats",
        "stand_idle": "stands facing the sensors: breathing, sway, weight shifts, looking around",
        "raum241": "Raum 241 sample: sensor desk at the partition wall (configs/simulation_config.yaml)",
        "lab_room": "AI-DISCO lab room, other rig (configs/lab_room.yaml)",
        "har_room_a": "variety room A: small office, couch, warm walls (tools/make_har_rooms.py)",
        "har_room_b": "variety room B: large room, cabinets, cool walls, dark tiles (tools/make_har_rooms.py)"}


class HarDialog(DatasetDialog):
    def __init__(self, parent, root: Path, log=print):
        QtWidgets.QDialog.__init__(self, parent); self.root = Path(root); self.log = log; self.procs = []; self.state = {}
        self.setWindowTitle("Generate HAR data set (tools/har_clips)"); self.setModal(False)
        self.settings = QtCore.QSettings("DiscoSim", "DiscoSim")
        try: o = Options(**json.loads(self.settings.value("har/options", "{}") or "{}"))
        except Exception: o = Options()
        try:
            from discosim.avatar import characters as chs
            self.all_chars = [c["name"] for c in chs.available()]
        except Exception as e:
            self.all_chars = []; self.log(f"HAR set: character list unavailable ({e})")
        outer = QtWidgets.QVBoxLayout(self)
        sc = QtWidgets.QScrollArea(); sc.setWidgetResizable(True); sc.setFrameShape(QtWidgets.QFrame.NoFrame)
        body = QtWidgets.QWidget(); f = QtWidgets.QFormLayout(body); sc.setWidget(body); outer.addWidget(sc, 1)
        row = QtWidgets.QHBoxLayout(); self.out = QtWidgets.QLineEdit(o.out); b = QtWidgets.QPushButton("Browse...")
        b.clicked.connect(self._browse); row.addWidget(self.out, 1); row.addWidget(b); f.addRow("output folder", row)
        w, self.act = _checks(ACTIVITIES[:4], o.activities, TIPS); f.addRow("activities", w)
        w, act2 = _checks(ACTIVITIES[4:], o.activities, TIPS); self.act.update(act2); f.addRow("", w)
        row = QtWidgets.QHBoxLayout(); self.chars = QtWidgets.QLineEdit(o.characters)
        self.chars.setToolTip("all (male / female alternating), or a comma list of character names")
        self.chars_lbl = QtWidgets.QLabel(""); row.addWidget(self.chars, 1); row.addWidget(self.chars_lbl); f.addRow("characters", row)
        self.reps = QtWidgets.QSpinBox(); self.reps.setRange(1, 100); self.reps.setValue(int(o.reps)); f.addRow("repetitions", self.reps)
        self.seed0 = QtWidgets.QSpinBox(); self.seed0.setRange(0, 10_000_000); self.seed0.setValue(int(o.seed0)); f.addRow("seed offset", self.seed0)
        w, self.scn = _checks(SCENES, o.scenes, TIPS); f.addRow("scenes (rooms)", w)
        self.vary = QtWidgets.QCheckBox("vary every take: rig pose jitter + occluding boxes"); self.vary.setChecked(o.vary); f.addRow(self.vary)
        self.jit = QtWidgets.QDoubleSpinBox(); self.jit.setRange(0, 3); self.jit.setDecimals(2); self.jit.setValue(float(o.rig_jitter))
        self.jit.setToolTip("1 = sensor rig moved by up to +-0.35 m sideways, +-0.15 m height, +-12 deg yaw per take"); f.addRow("rig jitter", self.jit)
        self.occ = QtWidgets.QDoubleSpinBox(); self.occ.setRange(0, 1); self.occ.setDecimals(2); self.occ.setSingleStep(0.05); self.occ.setValue(float(o.occluder_p))
        self.occ.setToolTip("probability of a box between the sensors and the person (partial occlusion)"); f.addRow("occluder probability", self.occ)
        w, self.clk = _checks(["sync", "async"], o.clocks, TIPS); f.addRow("clocks", w)
        w, self.mod = _checks(MODALITIES, o.modalities); f.addRow("cameras (radars always)", w)
        self.dur = QtWidgets.QDoubleSpinBox(); self.dur.setRange(4, 120); self.dur.setDecimals(1); self.dur.setSuffix(" s"); self.dur.setValue(float(o.duration))
        self.dur.setToolTip("seconds per take; the HAR model window is 30 radar frames (10 s at 3 Hz)"); f.addRow("take length", self.dur)
        self.fps = QtWidgets.QDoubleSpinBox(); self.fps.setRange(1, 30); self.fps.setDecimals(1); self.fps.setSuffix(" Hz"); self.fps.setValue(float(o.camera_fps))
        self.fps.setToolTip("RGB / depth rate (thermal: 8.7 Hz in async); the model uses one optical frame per radar step"); f.addRow("camera rate", self.fps)
        self.preset = QtWidgets.QComboBox(); self.preset.addItems([p or "scene config (bgt60tr13c_safe, 3 Hz)" for p in RADAR_PRESETS])
        self.preset.setCurrentIndex(max(0, RADAR_PRESETS.index(o.radar_preset) if o.radar_preset in RADAR_PRESETS else 0)); f.addRow("radar preset", self.preset)
        self.shards = QtWidgets.QSpinBox(); self.shards.setRange(1, max(1, os.cpu_count() or 1)); self.shards.setValue(int(o.shards)); f.addRow("parallel processes", self.shards)
        self.h5 = QtWidgets.QCheckBox("also write HDF5 (h5/clip_NN.h5)"); self.h5.setChecked(o.hdf5); f.addRow(self.h5)
        self.bun = QtWidgets.QCheckBox("compressed bundle per clip (bundle/clip_NN.npz)"); self.bun.setChecked(o.bundle); f.addRow(self.bun)
        self.est = QtWidgets.QLabel(""); self.est.setStyleSheet("font-weight:600"); f.addRow("size", self.est)
        self.cmd = QtWidgets.QPlainTextEdit(); self.cmd.setReadOnly(True); self.cmd.setMaximumHeight(90)
        self.cmd.setStyleSheet("font-family:Consolas,monospace;font-size:11px"); f.addRow("command (PowerShell)", self.cmd)
        self.bar = QtWidgets.QProgressBar(); self.bar.setRange(0, 1); self.bar.setValue(0); outer.addWidget(self.bar)
        self.status = QtWidgets.QLabel("Verify the motions first (sheets in <output>/check); Start continues with missing takes after a stop.")
        self.status.setWordWrap(True); outer.addWidget(self.status)
        btns = QtWidgets.QHBoxLayout(); outer.addLayout(btns)
        self.copy_btn = QtWidgets.QPushButton("Copy command"); self.copy_btn.clicked.connect(self._copy); btns.addWidget(self.copy_btn)
        self.check_btn = QtWidgets.QPushButton("Verify motions"); self.check_btn.clicked.connect(self.verify); btns.addWidget(self.check_btn)
        self.open_btn = QtWidgets.QPushButton("Open check folder"); self.open_btn.clicked.connect(self._open_check); btns.addWidget(self.open_btn)
        btns.addStretch(1)
        self.start_btn = QtWidgets.QPushButton("Start"); self.start_btn.clicked.connect(self.start); btns.addWidget(self.start_btn)
        self.stop_btn = QtWidgets.QPushButton("Stop"); self.stop_btn.clicked.connect(self.stop); self.stop_btn.setEnabled(False); btns.addWidget(self.stop_btn)
        b = QtWidgets.QPushButton("Close"); b.clicked.connect(self.close); btns.addWidget(b)
        for wd in (self.out, self.chars): wd.textChanged.connect(self._update)
        for wd in (self.reps, self.seed0, self.shards, self.dur, self.fps, self.jit, self.occ): wd.valueChanged.connect(self._update)
        self.preset.currentIndexChanged.connect(self._update)
        for d in (self.act, self.clk, self.mod, self.scn):
            for c in d.values(): c.toggled.connect(self._update)
        for c in (self.h5, self.bun, self.vary): c.toggled.connect(self._update)
        g = (parent.screen() if parent else QtGui.QGuiApplication.primaryScreen()).availableGeometry()
        self.resize(min(760, int(g.width() * 0.6)), min(760, int(g.height() * 0.85)))
        self._update()

    def options(self) -> Options:
        sel = lambda d: [k for k, c in d.items() if c.isChecked()]
        return Options(out=self.out.text().strip() or "outputs/har_sim", activities=[a for a in ACTIVITIES if a in sel(self.act)],
                       characters=self.chars.text().strip() or "all", reps=self.reps.value(), clocks=sel(self.clk), modalities=sel(self.mod),
                       duration=self.dur.value(), camera_fps=self.fps.value(), radar_preset=RADAR_PRESETS[self.preset.currentIndex()],
                       seed0=self.seed0.value(), shards=self.shards.value(), hdf5=self.h5.isChecked(), bundle=self.bun.isChecked(),
                       scenes=[x for x in SCENES if x in sel(self.scn)], vary=self.vary.isChecked(), rig_jitter=self.jit.value(), occluder_p=self.occ.value())

    def _problems(self, o):
        return (["pick at least one activity"] if not o.activities else []) + (["pick at least one clock"] if not o.clocks else []) + \
               (["pick at least one scene"] if not o.scenes else [])

    def _update(self, *_):
        o = self.options(); n = self._n_chars(o)
        if o.characters.strip() == "all": self.chars_lbl.setText(f"{n} characters")
        e = estimate(o, n); p = self._problems(o)
        self.est.setText(f"{e['takes']:,} takes, {e['files']:,} recordings, about {e['mb'] / 1024:.1f} GB ({e['mb_per_take']:.0f} MB per take)"
                         + (f"  -  {'; '.join(p)}" if p else ""))
        self.cmd.setPlainText(command_line(o)); busy = bool(self.procs)
        self.start_btn.setEnabled(not p and not busy); self.check_btn.setEnabled(not p and not busy)

    def verify(self):
        o = self.options(); self.settings.setValue("har/options", json.dumps(o.to_dict()))
        self.state = {"check": {"done": 0, "todo": None, "rc": None}}; self._opts = o
        self.procs = [self._proc(["discosim.tools.har_clips", *check_args(o)], "check")]
        self.start_btn.setEnabled(False); self.check_btn.setEnabled(False); self.stop_btn.setEnabled(True); self.bar.setRange(0, 0)
        self.status.setText("verifying the motions (2 male + 2 female characters per scene)..."); self.log(f"HAR set: verify -> {o.out}/check")

    def _open_check(self):
        d = Path(self.out.text().strip() or "outputs/har_sim"); d = d if d.is_absolute() else self.root / d
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(d / "check")))

    def start(self):
        o = self.options()
        if self._problems(o): return
        self.settings.setValue("har/options", json.dumps(o.to_dict()))
        args = shard_args(o); self.state = {i: {"done": 0, "todo": None, "rc": None} for i in range(len(args))}
        self.procs = [self._proc(["discosim.tools.har_clips", *a], i) for i, a in enumerate(args)]
        self._opts = o; self.start_btn.setEnabled(False); self.check_btn.setEnabled(False); self.stop_btn.setEnabled(True); self.bar.setRange(0, 0)
        self.status.setText(f"running {len(args)} process(es) -> {o.out}"); self.log(f"HAR set: started -> {o.out}  ({command_line(o)})")

    def _finished(self, tag, code):
        self.state[tag]["rc"] = code
        if any(s["rc"] is None for s in self.state.values()): return
        ok = all(s["rc"] == 0 for s in self.state.values())
        self.procs = []; self.stop_btn.setEnabled(False); self.bar.setRange(0, 1); self.bar.setValue(1 if ok else 0)
        if tag == "check":
            self.status.setText("verification done: look at the sheets (Open check folder) and the ISSUES lines in the console" if ok
                                else "verification failed (see the console)")
        else:
            self.status.setText("done" if ok else "stopped or failed (see the console); Start again continues with the missing takes")
        self.log(f"HAR set: {tag if tag == 'check' else 'generation'} {'done' if ok else 'stopped / failed'}")
        self._update()
