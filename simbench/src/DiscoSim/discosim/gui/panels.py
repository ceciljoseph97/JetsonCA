"""Scene tree + contextual inspector pages (only the parameters of the selected node) + run box."""
from __future__ import annotations
from PySide6 import QtCore, QtWidgets

from discosim.core.config import BGT60_PROFILES
from discosim.env.environment import KAPPA, TEMPERATURE
from discosim.avatar import motion as mocap


def dspin(lo, hi, dec=2, step=0.1, val=0.0, suffix=""):
    w = QtWidgets.QDoubleSpinBox(); w.setRange(lo, hi); w.setDecimals(dec); w.setSingleStep(step); w.setValue(val)
    if suffix: w.setSuffix(" " + suffix)
    return w


def xyz_row(vals, cb, lo=-10, hi=10):
    row = QtWidgets.QHBoxLayout(); ws = []
    for v in vals:
        w = dspin(lo, hi, 2, 0.05, v); w.editingFinished.connect(cb); row.addWidget(w); ws.append(w)
    return row, ws


class SceneTree(QtWidgets.QTreeWidget):
    selected = QtCore.Signal(str, str)                 # kind, name

    def __init__(self, engine):
        super().__init__(); self.e = engine; self.setHeaderHidden(True); self.setMaximumHeight(210)
        self.itemClicked.connect(lambda it, _c: self.selected.emit(*it.data(0, QtCore.Qt.UserRole)))
        self.rebuild()

    def rebuild(self):
        self.clear(); self.items = {}
        def add(parent, text, kind, name):
            it = QtWidgets.QTreeWidgetItem([text]); it.setData(0, QtCore.Qt.UserRole, (kind, name))
            (parent.addChild(it) if parent else self.addTopLevelItem(it)); self.items[(kind, name)] = it; return it
        add(None, "Scenario / avatar", "scenario", "")
        s = add(None, "Sensors", "group", "sensors")
        for r in self.e.cfg.radars: add(s, f"{r.name}  ({r.model} {r.profile})", "radar", r.name)
        add(s, "camera_rgb", "camera", "camera_rgb")
        add(s, "depth" + ("" if self.e.cfg.depth.enabled else "  (off)"), "camera", "depth")
        add(s, "thermal" + ("" if self.e.cfg.thermal.enabled else "  (off)"), "camera", "thermal")
        en = add(None, f"Environment: {self.e.env.name}", "group", "env")
        for o in self.e.env.objects: add(en, f"{o.name}  [{o.radio_material}]", "env", o.name)
        self.expandAll()

    def mark(self, kind, name):
        it = self.items.get((kind, name))
        if it: self.blockSignals(True); self.setCurrentItem(it); self.blockSignals(False)


class ScenarioPage(QtWidgets.QWidget):
    def __init__(self, win):
        super().__init__(); self.w = win; f = QtWidgets.QFormLayout(self)
        row = QtWidgets.QHBoxLayout(); self.char = QtWidgets.QComboBox(); self.char.setMinimumWidth(170)
        self.char.setToolTip("the body: Rocketbox avatars (rb_*), auto-rigged models, dad_bod; Character menu: height, import")
        self.char.activated.connect(lambda i: win.set_character(self.char.itemData(i)))
        row.addWidget(self.char, 1)
        b = QtWidgets.QPushButton("Drive (F)"); b.setToolTip("keyboard control: W/S A/D, Shift run, V camera, F/Esc stop")
        b.clicked.connect(lambda: win.toggle_drive()); row.addWidget(b)
        b = QtWidgets.QPushButton("Import..."); b.clicked.connect(lambda: win.import_character()); row.addWidget(b)
        f.addRow("Character", row); self.fill_characters()
        row = QtWidgets.QHBoxLayout()
        self.sx, self.sy, self.sh = dspin(-50, 50, 2, 0.1, 4.2), dspin(-50, 50, 2, 0.1, 0.2), dspin(-360, 360, 1, 5, 180)
        for wd in (self.sx, self.sy, self.sh): wd.valueChanged.connect(win.on_start_changed); row.addWidget(wd)
        b = QtWidgets.QPushButton("Pick"); b.clicked.connect(lambda: win.set_pick("start")); row.addWidget(b)
        f.addRow("Start x / y / heading", row)
        self.action = QtWidgets.QComboBox()
        labels = sorted({r["label"] for r in mocap.clip_index().values()} - {"walk", "jog"})
        self.action.addItems(["walk", "jog"] + labels + ["gestures"]); self.action.setCurrentText("wave"); f.addRow("Action at point", self.action)
        self.action.setToolTip("gestures: right-hand gesture takes towards the radars where the person is (after a seated step); "
                               "classes / reps / seed in the step's 'gestures' block of the config")
        row = QtWidgets.QHBoxLayout(); self.walk = QtWidgets.QRadioButton("walk"); self.jog = QtWidgets.QRadioButton("jog")
        self.walk.setChecked(True); self.face = QtWidgets.QCheckBox("face radar1"); self.face.setChecked(True)
        for wd in (self.walk, self.jog, self.face): row.addWidget(wd)
        f.addRow("Get there by", row)
        self.add = QtWidgets.QPushButton("Add steps: RIGHT-click the floor"); self.add.setCheckable(True)
        self.add.toggled.connect(lambda on: win.set_pick("step" if on else None)); f.addRow(self.add)
        self.list = QtWidgets.QListWidget(); self.list.setMaximumHeight(130); f.addRow(self.list)
        row = QtWidgets.QHBoxLayout()
        for t, fn in (("Remove", win.remove_step), ("Clear", win.clear_steps), ("Demo", win.demo_steps), ("Random walk", lambda: win.random_walk())):            # clicked(bool) must not reach random_walk
            b = QtWidgets.QPushButton(t); b.clicked.connect(fn); row.addWidget(b)
        f.addRow(row)
        self.ik = QtWidgets.QCheckBox("foot locking (leg IK)"); self.ik.setChecked(win.engine.cfg.foot_ik)
        self.ik.toggled.connect(win.on_ik_toggled); f.addRow(self.ik)
        self.info = QtWidgets.QLabel(""); self.info.setWordWrap(True); f.addRow(self.info)


def _fill_characters(page):
    from discosim.avatar import characters
    cur = characters.name_of(page.w.engine.cfg.character_glb); c = page.char
    c.blockSignals(True); c.clear()
    for ch in characters.available():
        c.addItem(f"{ch['name']}  ({ch['height_m']:.2f} m)", ch["name"])
        if ch["name"] == cur: c.setCurrentIndex(c.count() - 1)
    c.blockSignals(False)


ScenarioPage.fill_characters = _fill_characters


class ClockBox(QtWidgets.QGroupBox):
    """Per-sensor clock (core/timing.py): own free-running clock (default; random phase / drift unless set), synced to the
    system clock, or (depth / thermal) triggered with camera_rgb; own sampling rate for depth / thermal."""
    RANDOM = -1.0

    def __init__(self, win):
        super().__init__("clock / sampling (recordings; Record tab: global capture sync)"); self.w = win; self.name = None
        f = QtWidgets.QFormLayout(self)
        self.sync = QtWidgets.QCheckBox("sync to system clock (no phase offset, no drift)"); f.addRow(self.sync)
        self.trig = QtWidgets.QCheckBox("triggered with camera_rgb (same capture instants)"); f.addRow(self.trig)
        self.rate = dspin(0.0, 120.0, 2, 0.5, 0.0, "Hz"); self.rate.setSpecialValueText("same as camera_rgb"); f.addRow("sampling rate", self.rate)
        self.offset = dspin(-1.0, 10000.0, 1, 5.0, -1.0, "ms"); self.offset.setSpecialValueText("random phase"); f.addRow("start offset", self.offset)
        self.drift = dspin(-10001.0, 10000.0, 0, 10.0, -10001.0, "ppm"); self.drift.setSpecialValueText("random spread"); f.addRow("clock drift", self.drift)
        self.info = QtWidgets.QLabel(""); self.info.setWordWrap(True); self.info.setStyleSheet("color:#888"); f.addRow(self.info)
        for wd in (self.sync, self.trig): wd.toggled.connect(self.apply)
        for wd in (self.rate, self.offset, self.drift): wd.editingFinished.connect(self.apply)

    def load(self, name):
        from discosim.core.timing import TimingModel, CLOCK_SD_PPM
        self.name = name; tm = TimingModel(self.w.engine.cfg.timing); u = tm.user(name); kind = tm.kind(name)
        opt = kind in ("depth", "thermal")
        for wd in (self.sync, self.trig, self.rate, self.offset, self.drift): wd.blockSignals(True)
        lockable = tm.can_trigger(name); radar = kind == "radar"
        self.trig.setText(f"locked to {tm.leader(name)} (bench pair: same frame clock, arrives with it)" if radar
                          else "triggered with camera_rgb (same capture instants)")
        self.sync.setChecked(bool(u.get("sync", False))); self.trig.setChecked(bool(u.get("trigger", tm.trigger_default(name, u))))
        self.rate.setValue(float(u.get("rate_hz", 0.0) or 0.0))
        self.offset.setValue(float(u["offset_ms"]) if "offset_ms" in u else self.RANDOM)
        self.drift.setValue(float(u["drift_ppm"]) if "drift_ppm" in u else -10001.0)
        for wd in (self.sync, self.trig, self.rate, self.offset, self.drift): wd.blockSignals(False)
        self.trig.setVisible(lockable); self.rate.setVisible(opt); self.layout().labelForField(self.rate).setVisible(opt)
        g = tm.global_sync; synced = g or self.sync.isChecked(); trig = lockable and self.trig.isChecked() and not synced
        self.sync.setEnabled(not g); self.trig.setEnabled(not synced); self.offset.setEnabled(not synced and not trig)
        self.drift.setEnabled(not synced and not trig); self.rate.setEnabled(not trig)
        st = tm.spec(name)
        self.info.setText("global capture sync is on (Record tab): on the system clock" if g else
                          "on the system clock" if synced else (f"locked to {tm.leader(name)}" if radar else "captured with camera_rgb (RGB-D rig)")
                          + (f"; transport: {st.preset}" if st.preset else "") if trig else
                          f"own clock: {'random start phase' if 'offset_ms' not in u else f'{st.offset_ms:g} ms offset'}, "
                          f"{f'drift random (sigma {CLOCK_SD_PPM[kind]:g} ppm)' if 'drift_ppm' not in u else f'drift {st.drift_ppm:+g} ppm'}"
                          + (f"; transport: {st.preset}" if st.preset else ""))

    def apply(self):
        if self.name is None: return
        from discosim.core.timing import TimingModel
        tm = TimingModel(self.w.engine.cfg.timing); kind = tm.kind(self.name); u = tm.user(self.name)
        for k in ("sync", "trigger", "rate_hz", "offset_ms", "drift_ppm"): u.pop(k, None)
        if self.sync.isChecked(): u["sync"] = True
        if kind in ("depth", "thermal") and self.rate.value() > 0: u["rate_hz"] = round(self.rate.value(), 3)
        if self.offset.value() > self.RANDOM: u["offset_ms"] = round(self.offset.value(), 2)
        if self.drift.value() > -10001.0: u["drift_ppm"] = round(self.drift.value(), 1)
        if tm.can_trigger(self.name) and self.trig.isChecked() != tm.trigger_default(self.name, u): u["trigger"] = self.trig.isChecked()
        self.w.set_sensor_timing(self.name, u); self.load(self.name)


class RadarPage(QtWidgets.QWidget):
    SPEC = [("f0_hz", "f start", 1e9, 1, 300, 3, "GHz"), ("f1_hz", "f stop", 1e9, 1, 300, 3, "GHz"),
            ("num_chirps", "chirps / frame", 1, 1, 1024, 0, ""), ("num_samples", "samples / chirp", 1, 8, 2048, 0, ""),
            ("sample_rate_hz", "ADC rate", 1e6, 0.1, 50, 3, "MHz"), ("chirp_rep_s", "chirp period", 1e-6, 10, 5000, 1, "us"),
            ("frame_rate_hz", "frame rate", 1, 0.5, 100, 2, "Hz"), ("tx_power_dbm", "TX power", 1, -20, 30, 1, "dBm"),
            ("nf_db", "eff. noise figure", 1, 0, 60, 1, "dB"), ("fov_deg", "FoV (beam)", 1, 10, 180, 0, "deg"),
            ("multipath_gamma", "multipath gamma", 1, 0, 1, 2, ""), ("clutter_scale", "clutter scale", 1, 0, 10, 2, ""),
            ("clutter_flicker", "clutter flicker", 1, 0, 1, 3, ""),
            ("snr_cap_db", "SNR cap (vs moving)", 1, 0, 80, 1, "dB"), ("leak_db", "TX-RX leakage", 1, -120, 0, 1, "dB"),
            ("chirp_jitter", "chirp jitter", 1, 0, 0.2, 4, ""), ("chirp_jitter_rho", "chirp jitter corr.", 1, 0, 0.999, 3, ""),
            ("noise_frame_rho", "noise frame corr.", 1, 0, 0.95, 3, ""), ("hand_gain", "hand reflectivity", 1, 0.1, 20, 2, "x")]
    TIPS = {"snr_cap_db": "noise floor tied to the moving-target power (dynamic range limit)",
            "leak_db": "constant TX-RX coupling at 3 cm; with chirp jitter it leaves a near-range residue after MTI",
            "chirp_jitter": "slow-time amplitude jitter per chirp (oscillator phase noise / supply ripple): Doppler skirt around zero and "
                            "near-range floor of real BGT60 maps; 0 = off",
            "chirp_jitter_rho": "chirp-to-chirp correlation of the jitter (higher = skirt closer to zero Doppler)",
            "noise_frame_rho": "frame-to-frame correlation of the noise floor; 0 = white per frame",
            "hand_gain": "reflectivity of forearm + hand facets relative to the body (palm towards the radar); 1 = uniform body",
            "nf_db": "effective noise figure (thermal floor)"}

    def __init__(self, win):
        super().__init__(); self.w = win; self.name = None; f = QtWidgets.QFormLayout(self)
        self.title = QtWidgets.QLabel(""); self.title.setStyleSheet("font-weight:bold"); f.addRow(self.title)
        self.preset = QtWidgets.QComboBox(); self._fill_presets()
        self.preset.setToolTip("sensor knowledge base (discosim/sensors/registry.json + configs/sensors/*.json): chirp, antennas, "
                               "IF mode; position / look-at / multipath stay. rd32 (BGT HAR tensor) only for BGT60TR13C presets.")
        self.preset.activated.connect(self.on_preset); f.addRow("sensor preset", self.preset)
        self.fields = {}
        for key, lab, sc, lo, hi, dec, suf in self.SPEC:
            wd = dspin(lo, hi, dec, 10 ** -dec if dec else 1, 0, suf); wd.scale = sc; wd.editingFinished.connect(self.apply)
            if key in self.TIPS: wd.setToolTip(self.TIPS[key])
            self.fields[key] = wd; f.addRow(lab, wd)
        self.mp = QtWidgets.QCheckBox("first-order multipath (fast model)"); self.mp.toggled.connect(self.apply); f.addRow(self.mp)
        self.planes = QtWidgets.QLineEdit(); self.planes.editingFinished.connect(self.apply); f.addRow("multipath planes", self.planes)
        r1, self.pos = xyz_row([0, 0, 0], self.apply); r2, self.look = xyz_row([0, 0, 0], self.apply)
        f.addRow("position xyz", r1); f.addRow("look-at xyz", r2)
        self.rx = QtWidgets.QComboBox(); self.rx.addItems([lab for lab, _ in self.RX_LAYOUTS] + ["custom"])
        self.rx.setToolTip("receive-antenna positions in the board plane (x right, y up, seen from the front). Which RX sits where "
                           "decides on which antenna pair a left/right or up/down movement shows and with which sign; it must match "
                           "the real board for simulated data to transfer. BGT60TR13C (measured on the Infineon data set): RX2 below, "
                           "RX3 left of RX1 - the default of every BGT60TR13C preset since 0.17")
        self.rx.activated.connect(self.on_rx); self.rx_lbl = QtWidgets.QLabel(""); self.rx_lbl.setStyleSheet("color:#8a929c")
        f.addRow("RX antenna layout", self.rx); f.addRow("", self.rx_lbl)
        self.rxph = QtWidgets.QLineEdit(); self.rxph.setPlaceholderText("0, 0, 0")
        self.rxph.setToolTip("fixed phase offset per receive channel in rad (RX1, RX2, RX3), added to the IF phase of that channel. "
                             "The boards in the Infineon data set: 0, -0.65, +1.11 (fitted by tools/ifx_calibrate). Empty = none")
        self.rxph.editingFinished.connect(self.on_rx_phase); f.addRow("RX phase offsets (rad)", self.rxph)
        self.summary = QtWidgets.QLabel(""); self.summary.setWordWrap(True); f.addRow(self.summary)
        self.clock = ClockBox(win); f.addRow(self.clock)

    # 3-RX L layouts in units of the RX spacing d (half a wavelength)
    RX_LAYOUTS = [("BGT60TR13C: RX2 below, RX3 left of RX1 (measured, default)", [[0, 0], [0, -1], [-1, 0]]),
                  ("old DiscoSim layout: RX2 right, RX3 up (before 0.17)", [[0, 0], [1, 0], [0, 1]])]

    @staticmethod
    def _rx_spacing(r):
        d = max((abs(v) for pt in (r.rx_layout or []) for v in pt), default=0.0)
        return d if d > 0 else 0.002467

    def _load_rx(self, r):
        lay = r.rx_layout or []; d = self._rx_spacing(r); idx = len(self.RX_LAYOUTS)
        for i, (_, unit) in enumerate(self.RX_LAYOUTS):
            if len(lay) == 3 and all(abs(a - b * d) < 1e-6 for p, q in zip(lay, unit) for a, b in zip(p, q)): idx = i
        self.rx.blockSignals(True); self.rx.setCurrentIndex(idx); self.rx.setEnabled(len(lay) == 3); self.rx.blockSignals(False)
        self.rx_lbl.setText("  ".join(f"RX{i + 1} ({x * 1e3:+.2f}, {y * 1e3:+.2f}) mm" for i, (x, y) in enumerate(lay))
                            + ("" if len(lay) == 3 else "  (layout from the preset)"))

    def on_rx_phase(self):
        if self.name is None: return
        r = self.w.radar(self.name); txt = self.rxph.text().strip()
        try: vals = [float(x) for x in txt.replace(";", ",").split(",") if x.strip()] if txt else []
        except ValueError: self.load(r.name); return
        if vals and len(vals) != len(r.rx_layout or []): self.load(r.name); return
        r.rx_phase_rad = vals if any(abs(v) > 1e-9 for v in vals) else []
        self.w.radar_changed(r); self.load(r.name)

    def on_rx(self, i):
        if i >= len(self.RX_LAYOUTS) or self.name is None: return
        r = self.w.radar(self.name); d = self._rx_spacing(r)
        r.rx_layout = [[float(a * d), float(b * d)] for a, b in self.RX_LAYOUTS[i][1]]
        self.w.radar_changed(r); self.load(r.name)

    def load(self, name):
        self.name = name; r = self.w.radar(name); self.title.setText(f"{r.name}: {r.model}")
        self._load_rx(r)
        ph = list(getattr(r, "rx_phase_rad", None) or [])
        self.rxph.blockSignals(True); self.rxph.setText(", ".join(f"{v:+.3f}" for v in ph)); self.rxph.blockSignals(False)
        for k, wd in self.fields.items():
            wd.blockSignals(True); wd.setValue(getattr(r, k) / wd.scale); wd.blockSignals(False)
        self.mp.blockSignals(True); self.mp.setChecked(r.multipath); self.mp.blockSignals(False)
        self.planes.setText(", ".join(r.multipath_planes))
        for ws, v in ((self.pos, r.position), (self.look, r.look_at)):
            for wd, x in zip(ws, v): wd.blockSignals(True); wd.setValue(x); wd.blockSignals(False)
        i = self.preset.findData(r.sensor_id if self._matches(r) else "custom"); self.preset.setCurrentIndex(max(i, 0))
        msgs = r.check()
        prod = "products: " + ("rd32 + rd" if r.has_rd32 else "rd (full range-Doppler; no rd32 - not the BGT HAR contract)")
        self.summary.setText(r.summary() + "\n" + prod + ("\n! " + "; ".join(msgs) if msgs else ""))
        self.clock.load(name)

    def apply(self):
        r = self.w.radar(self.name)
        for k, wd in self.fields.items():
            v = wd.value() * wd.scale; setattr(r, k, int(round(v)) if k in ("num_chirps", "num_samples") else v)
        r.multipath = self.mp.isChecked(); r.multipath_planes = [x.strip() for x in self.planes.text().split(",") if x.strip()]
        r.position = [w.value() for w in self.pos]; r.look_at = [w.value() for w in self.look]
        if not self._matches(r): r.profile = "custom"
        self.w.radar_changed(r); self.load(r.name)

    CHIRP = ("f0_hz", "f1_hz", "num_chirps", "chirp_rep_s", "num_samples", "sample_rate_hz", "frame_rate_hz")
    KEEP = ("name", "position", "look_at", "multipath", "multipath_gamma", "multipath_planes", "clutter_scale", "clutter_flicker")

    def _fill_presets(self):
        from discosim.core import registry
        self.preset.clear()
        for sid in registry.ids("radar"):
            s = registry.get(sid); self.preset.addItem(f"{sid}  ({s.get('manufacturer', '')} {s.get('model', '')})", sid)
        self.preset.addItem("custom", "custom")

    def _matches(self, r):
        """the radar still has its registry preset's chirp (else: custom)"""
        from discosim.core import registry
        try: p = registry.get(r.sensor_id)["params"]
        except KeyError: return False
        return all(abs(getattr(r, k) - p[k]) <= 1e-9 * max(1, abs(p[k])) for k in self.CHIRP if k in p)

    def on_preset(self, *_):
        sid = self.preset.currentData()
        if sid in (None, "custom"): return
        from discosim.core import registry
        r = self.w.radar(self.name); new = registry.make(sid)
        for k in new.__dataclass_fields__:
            if k not in self.KEEP: setattr(r, k, getattr(new, k))
        self.w.radar_changed(r); self.load(r.name)


class CameraPage(QtWidgets.QWidget):
    def __init__(self, win):
        super().__init__(); self.w = win; self.kind = None; f = QtWidgets.QFormLayout(self); self.f = f
        self.title = QtWidgets.QLabel(""); self.title.setStyleSheet("font-weight:bold"); f.addRow(self.title)
        self.enabled = QtWidgets.QCheckBox("enabled"); self.enabled.toggled.connect(self.apply); f.addRow(self.enabled)
        self.wd = {}
        for key, lab, lo, hi, dec in (("width", "width px", 16, 4096, 0), ("height", "height px", 16, 4096, 0), ("hfov_deg", "horizontal FoV deg", 5, 170, 1),
                                      ("fps", "frame rate Hz", 0.5, 120, 1), ("max_range_m", "max range m", 0.5, 50, 1), ("noise_k", "depth noise k (sigma=k z^2)", 0, 0.05, 4),
                                      ("netd_k", "NETD K", 0, 1, 3), ("blur_px", "blur px", 0, 5, 2), ("t_min_c", "display min C", -20, 60, 1), ("t_max_c", "display max C", -20, 80, 1)):
            w = dspin(lo, hi, dec, 1 if dec == 0 else 10 ** -dec); w.editingFinished.connect(self.apply); self.wd[key] = w; f.addRow(lab, w)
        self.follow = QtWidgets.QCheckBox("pose follows camera_rgb (co-located rig)"); self.follow.toggled.connect(self.apply); f.addRow(self.follow)
        r1, self.pos = xyz_row([0, 0, 0], self.apply); r2, self.look = xyz_row([0, 0, 0], self.apply)
        f.addRow("position xyz", r1); f.addRow("look-at xyz", r2)
        self.intr = QtWidgets.QLabel(""); self.intr.setWordWrap(True); f.addRow(self.intr)
        self.clock = ClockBox(win); f.addRow(self.clock)

    def cfg(self):
        return {"camera_rgb": self.w.engine.cfg.camera, "depth": self.w.engine.cfg.depth, "thermal": self.w.engine.cfg.thermal}[self.kind]

    def load(self, kind):
        self.kind = kind; c = self.cfg(); cam = self.w.engine.cfg.camera
        self.title.setText({"camera_rgb": "RGB camera", "depth": "Depth camera", "thermal": "Thermal camera (LWIR, radiometric)"}[kind])
        self.enabled.setVisible(kind != "camera_rgb"); self.follow.setVisible(kind != "camera_rgb"); self.clock.load(kind)
        for k, w in self.wd.items():
            has = hasattr(c, k); w.setVisible(has); self.f.labelForField(w).setVisible(has)
            if has: w.blockSignals(True); w.setValue(getattr(c, k)); w.blockSignals(False)
        for wd in (self.enabled, self.follow): wd.blockSignals(True)
        self.enabled.setChecked(getattr(c, "enabled", True)); self.follow.setChecked(getattr(c, "position", None) is None and kind != "camera_rgb")
        for wd in (self.enabled, self.follow): wd.blockSignals(False)
        pos = c.position if getattr(c, "position", None) is not None else cam.position
        la = c.look_at if getattr(c, "look_at", None) is not None else cam.look_at
        for ws, v in ((self.pos, pos), (self.look, la)):
            for wd, x in zip(ws, v): wd.blockSignals(True); wd.setValue(x); wd.blockSignals(False)
        import math
        fx = (c.width / 2) / math.tan(math.radians(c.hfov_deg) / 2)
        self.intr.setText(f"intrinsics K: fx = fy = {fx:.1f} px, cx = {c.width / 2:.1f}, cy = {c.height / 2:.1f}; "
                          f"vertical FoV {math.degrees(2 * math.atan(c.height / 2 / fx)):.1f} deg")

    def apply(self):
        c = self.cfg()
        for k, w in self.wd.items():
            if hasattr(c, k): setattr(c, k, int(w.value()) if k in ("width", "height") else w.value())
        if hasattr(c, "enabled"): c.enabled = self.enabled.isChecked()
        if self.kind == "camera_rgb" or not self.follow.isChecked():
            c.position = [w.value() for w in self.pos]; c.look_at = [w.value() for w in self.look]
        else:
            c.position = None; c.look_at = None
        self.w.camera_changed(self.kind); self.load(self.kind)


def ed_removed(spec):
    from discosim.env.editing import removed_room_walls
    return removed_room_walls(spec)


class EnvPage(QtWidgets.QWidget):
    """Environment object inspector + scene editor controls: transform (live with the gizmo), radio material / kappa /
    temperature, doors of a wall, room size, duplicate / delete."""
    def __init__(self, win):
        super().__init__(); self.w = win; self.name = None; f = QtWidgets.QFormLayout(self); self.f = f
        self.title = QtWidgets.QLabel(""); self.title.setStyleSheet("font-weight:bold"); f.addRow(self.title)
        self.info = QtWidgets.QLabel(""); self.info.setWordWrap(True); f.addRow(self.info)
        self.tf = QtWidgets.QGroupBox("transform (gizmo: arrows move, yellow ring yaw, cubes scale)"); tl = QtWidgets.QFormLayout(self.tf)
        r1, self.pos = xyz_row([0, 0, 0], self.apply_frame, -50, 50); tl.addRow("centre x y z [m]", r1)
        self.yaw = dspin(-360, 360, 1, 5, 0, "deg"); self.yaw.editingFinished.connect(self.apply_frame); tl.addRow("yaw", self.yaw)
        r2, self.size = xyz_row([1, 1, 1], self.apply_frame, 0.01, 50); tl.addRow("size x y z [m]", r2)
        f.addRow(self.tf)
        self.mat = QtWidgets.QComboBox(); self.mat.addItems(sorted(KAPPA)); f.addRow("radio material", self.mat)
        self.kappa = dspin(0, 5, 3, 0.05); f.addRow("backscatter kappa (fast model)", self.kappa)
        self.temp = dspin(-20, 80, 1, 0.5, 21, "C"); f.addRow("surface temperature", self.temp)
        b = QtWidgets.QPushButton("Apply material / kappa / temperature"); b.clicked.connect(self.apply_props); f.addRow(b)
        # doors (walls only)
        self.dg = QtWidgets.QGroupBox("doors in this wall"); dl = QtWidgets.QFormLayout(self.dg)
        self.doors = QtWidgets.QListWidget(); self.doors.setMaximumHeight(80); self.doors.currentRowChanged.connect(self.load_door); dl.addRow(self.doors)
        row = QtWidgets.QHBoxLayout()
        for t, fn in (("Add door", lambda: self.w.add_door_to(self.name)), ("Remove door", self.remove_door)):
            bb = QtWidgets.QPushButton(t); bb.clicked.connect(fn); row.addWidget(bb)
        dl.addRow(row)
        self.d_off, self.d_w, self.d_h, self.d_open = dspin(0, 50, 2, 0.05), dspin(0.3, 5, 2, 0.05, 0.9), dspin(0.5, 5, 2, 0.05, 2.05), dspin(-180, 180, 0, 10)
        for lab, wd in (("offset along wall [m]", self.d_off), ("width [m]", self.d_w), ("height [m]", self.d_h), ("open [deg]", self.d_open)):
            wd.editingFinished.connect(self.apply_door); dl.addRow(lab, wd)
        f.addRow(self.dg)
        # room
        self.rg = QtWidgets.QGroupBox("room (origin = front-right inner corner stays fixed)"); rl = QtWidgets.QFormLayout(self.rg)
        r3, self.room = xyz_row([7, 6, 3], lambda: None, 2, 100); rl.addRow("length x width x height [m]", r3)
        bb = QtWidgets.QPushButton("Apply room size"); bb.clicked.connect(self.apply_room); rl.addRow(bb)
        self.b_restore = QtWidgets.QPushButton("Restore removed room walls"); self.b_restore.clicked.connect(lambda: self.w.restore_room_walls())
        self.b_restore.setToolTip("a room wall is removed with Delete (opens that side, e.g. towards an extension)"); rl.addRow(self.b_restore)
        self.grid = QtWidgets.QCheckBox("floor grid (1 m)"); self.grid.setChecked(True); self.grid.toggled.connect(self.w.toggle_grid); rl.addRow(self.grid)
        f.addRow(self.rg)
        row = QtWidgets.QHBoxLayout()
        for t, fn in (("Duplicate", lambda: self.w.duplicate_object(self.name)), ("Delete", lambda: self.w.delete_object(self.name))):
            bb = QtWidgets.QPushButton(t); bb.clicked.connect(fn); row.addWidget(bb); setattr(self, f"b_{t.lower()}", bb)
        f.addRow(row)

    def _obj(self):
        return next((x for x in self.w.engine.env.objects if x.name == self.name), None)

    def load(self, name):
        from discosim.env import editing as ed
        self.name = name; o = self._obj(); spec = self.w.engine.env.spec; os_, where = ed.find(spec, name)
        if o is None or os_ is None: self.title.setText(f"{name}: not found"); return
        self.title.setText(f"{o.name} ({os_['type']}{', room ' + where if where not in ('objects', None) else ''})")
        b = o.bounds; tris = 0 if o.radio_F is None else len(o.radio_F)
        self.info.setText(f"bounds lo {[round(float(v), 2) for v in b[0]]} hi {[round(float(v), 2) for v in b[1]]}, radio triangles {tris}, "
                          f"radar occluder slabs {len(o.occ)}, asset {os_.get('asset', os_.get('file', os_.get('visual', {}).get('texture', '-')))}"
                          if b else "visual only")
        self.fr = ed.frame(os_, o); self.set_frame_fields(self.fr["center"], self.fr["yaw"], self.fr["size"])
        for wd in (*self.pos, self.yaw, *self.size): wd.setEnabled(bool(self.fr["can_move"] or self.fr["can_scale"]))
        self.yaw.setEnabled(self.fr["can_yaw"])
        for wd in self.size: wd.setEnabled(self.fr["can_scale"])
        for wd in self.pos: wd.setEnabled(self.fr["can_move"])
        self.mat.setCurrentText(o.radio_material if o.radio_material in KAPPA else "concrete")
        self.kappa.setValue(o.kappa if o.kappa is not None else KAPPA.get(o.radio_material, 0.25)); self.temp.setValue(o.temperature_c)
        self.dg.setVisible(os_["type"] == "wall"); self.doors.blockSignals(True); self.doors.clear()
        for d in (os_.get("doors") or []):
            self.doors.addItem(f"door @ {d['offset']:.2f} m, {d.get('width', 0.9):.2f} x {d.get('height', 2.05):.2f} m, open {d.get('open_deg', 0):.0f} deg")
        self.doors.blockSignals(False)
        if self.doors.count(): self.doors.setCurrentRow(0); self.load_door(0)
        self.rg.setVisible(bool(spec.get("room")) and where not in ("objects", None))
        if spec.get("room"):
            for wd, x in zip(self.room, spec["room"]["size"]): wd.blockSignals(True); wd.setValue(x); wd.blockSignals(False)
        self.b_duplicate.setEnabled(where == "objects"); self.b_delete.setEnabled(where == "objects" or where in ("front", "back", "left", "right"))
        self.b_delete.setText("Remove room wall" if where in ("front", "back", "left", "right") else "Delete")
        gone = ed_removed(spec); self.b_restore.setEnabled(bool(gone)); self.b_restore.setText(
            f"Restore removed room walls ({', '.join(gone)})" if gone else "Restore removed room walls (none removed)")

    def set_frame_fields(self, c, yaw, size):
        for ws, vals in ((self.pos, c), (self.size, size)):
            for wd, x in zip(ws, vals): wd.blockSignals(True); wd.setValue(float(x)); wd.blockSignals(False)
        self.yaw.blockSignals(True); self.yaw.setValue(float(yaw)); self.yaw.blockSignals(False)

    def apply_frame(self):
        self.w.set_object_frame(self.name, [w.value() for w in self.pos], self.yaw.value(), [w.value() for w in self.size], self.fr)

    def apply_props(self):
        self.w.set_object_props(self.name, self.mat.currentText(), self.kappa.value(), self.temp.value())

    def load_door(self, i):
        from discosim.env import editing as ed
        ds = ed.doors_of(self.w.engine.env.spec, self.name) or []
        if not (0 <= i < len(ds)): return
        d = ds[i]
        for wd, x in ((self.d_off, d["offset"]), (self.d_w, d.get("width", 0.9)), (self.d_h, d.get("height", 2.05)), (self.d_open, d.get("open_deg", 0))):
            wd.blockSignals(True); wd.setValue(x); wd.blockSignals(False)

    def apply_door(self):
        i = self.doors.currentRow()
        if i >= 0: self.w.edit_door(self.name, i, offset=self.d_off.value(), width=self.d_w.value(), height=self.d_h.value(), open_deg=self.d_open.value())

    def remove_door(self):
        i = self.doors.currentRow()
        if i >= 0: self.w.edit_door(self.name, i, remove=True)

    def apply_room(self):
        self.w.set_room_size(*[w.value() for w in self.room])


class RunBox(QtWidgets.QGroupBox):
    def __init__(self, win):
        super().__init__("Record / stream"); f = QtWidgets.QFormLayout(self)
        self.label = QtWidgets.QLineEdit("scenario"); f.addRow("label / folder", self.label)
        row = QtWidgets.QHBoxLayout(); self.cam = {}
        for k in ("rgb", "depth", "thermal"):
            c = QtWidgets.QCheckBox(k); c.setChecked(True); row.addWidget(c); self.cam[k] = c
        self.h5 = QtWidgets.QCheckBox("HDF5"); self.h5.setChecked(True); row.addWidget(self.h5); f.addRow("record", row)
        tcfg = win.engine.cfg.timing or {}; row = QtWidgets.QHBoxLayout()
        self.gsync = QtWidgets.QCheckBox("global capture sync (all sensors on the system clock)"); self.gsync.setChecked(bool(tcfg.get("global_sync")))
        self.gsync.setToolTip("off (default): every sensor has its own free-running clock and sampling time - own start phase and drift,\n"
                              "set per sensor in the Inspector (clock / sampling: sync to system clock, offset, drift, rate).\n"
                              "on: every sensor captures on the system clock (exact k / rate grid with ideal transport)")
        self.gsync.toggled.connect(lambda on: win.set_timing(global_sync=on)); row.addWidget(self.gsync)
        self.timing = QtWidgets.QComboBox(); self.timing.addItems(["ideal", "synced", "realistic"])
        self.timing.setToolTip("transport = what the host sees (independent of the clocks):\n ideal - no latency, nothing lost\n"
                               " synced - small latency (5 ms + 2 ms jitter)\n realistic - USB latency + spikes, drops, thermal freezes, per sensor kind")
        tp = tcfg.get("profile", "ideal"); self.timing.setCurrentText(tp if tp in ("ideal", "synced", "realistic") else "realistic")
        self.timing.currentTextChanged.connect(lambda p: win.set_timing(profile=p)); row.addWidget(QtWidgets.QLabel("transport")); row.addWidget(self.timing)
        f.addRow("timing", row)
        row = QtWidgets.QHBoxLayout()
        self.rec_btn = QtWidgets.QPushButton("\u25cf  Start recording"); self.rec_btn.setCheckable(True)
        self.rec_btn.setToolTip("records what you play or drive from now until you stop: radar, cameras, ground truth, labels and a\n"
                                "session/ folder with the full config, world geometry, sensor poses, motion and per-frame world state\n"
                                "(outputs/recordings/<label>_<time>/)")
        self.rec_btn.setStyleSheet("QPushButton:checked { background:#b3261e; color:white; font-weight:600; }")
        self.rec_btn.clicked.connect(lambda on: win.toggle_session_record(on)); row.addWidget(self.rec_btn, 2)
        b = QtWidgets.QPushButton("Record whole timeline"); b.setToolTip("the classic clip: the full scenario / drive from t = 0")
        b.clicked.connect(win.record_fast); row.addWidget(b, 1)
        b = QtWidgets.QPushButton("Open folder"); b.clicked.connect(win.open_recordings); row.addWidget(b)
        f.addRow(row)
        row = QtWidgets.QHBoxLayout()
        self.zmq = QtWidgets.QCheckBox("Publish live on ZeroMQ  tcp://*:"); self.zmq.toggled.connect(win.toggle_zmq); row.addWidget(self.zmq)
        self.port = QtWidgets.QSpinBox(); self.port.setRange(1024, 65535); self.port.setValue(5556); row.addWidget(self.port)
        row.addWidget(QtWidgets.QLabel("(ROS 2: io/ros2_bridge.py)")); row.addStretch(1); f.addRow(row)
        row = QtWidgets.QHBoxLayout()
        for t, fn in (("Load config", win.load_config), ("Save config", win.save_config),
                      ("Load scenario", win.load_scenario), ("Save scenario", win.save_scenario)):
            b = QtWidgets.QPushButton(t); b.clicked.connect(fn); row.addWidget(b)
        f.addRow(row)
