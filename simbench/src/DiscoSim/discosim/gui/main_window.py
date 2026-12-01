"""DiscoSim GUI v2 (PySide6 + PyVista): scene graph + contextual inspector, 3D selection and transform gizmo,
live RGB / depth / thermal + radar monitors, raw-trace diagnostics, scatterer/ray overlay, console, and the model link:
external model sessions (model_session.py) receive synchronized samples and send their outputs back - no model in here.

  python main.py [--config configs/simulation_config.yaml] [--character rb_business_male_01] [--selftest out.png]   (or python -m discosim)
"""
from __future__ import annotations
import argparse, copy, json, math, sys, threading, time
from pathlib import Path
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from matplotlib import cm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import discosim
from discosim import PKG as APP, ROOT as SIM, SCRATCH, INSPECT, CONFIGS, resolve
from discosim.engine import SimEngine
from discosim.core.config import SimConfig
from discosim.sensors.render import colorize
from discosim.gui.viewport import Viewport, COL
from discosim.gui.panels import SceneTree, ScenarioPage, RadarPage, CameraPage, EnvPage, RunBox
from discosim.gui.diagnostics import Diagnostics
from discosim.gui.workers import RadarWorker, SensorBridge, ZmqWorker
from discosim.io.model_link import ModelLinkServer
from discosim.env import editing as ed
from discosim.gui.resources_panel import ResourcesPanel
from discosim.gui.state_panel import StatePanel, keep_joint
from discosim.gui.view_toolbar import ViewToolbar
from discosim.gui.gesture_panel import GesturePanel
from discosim.control import hand_gestures as hg
from discosim.avatar import interact as ia
from discosim.core.config import bgt60


def to_qimage(arr):
    arr = np.ascontiguousarray(arr)
    if arr.ndim == 2:
        lo, hi = np.percentile(arr, 5), arr.max(); x = np.clip((arr - lo) / max(hi - lo, 1e-9), 0, 1)
        arr = (cm.magma(x)[:, :, :3] * 255).astype(np.uint8)
    h, w, _ = arr.shape
    return QtGui.QImage(np.ascontiguousarray(arr).data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()


# ====================================================================== main window
class Prof:
    def __init__(self): self.acc = {}; self.n = {}
    def __call__(self, key):
        prof = self
        class _T:
            def __enter__(s): s.t = time.perf_counter()
            def __exit__(s, *a):
                dt = time.perf_counter() - s.t; prof.acc[key] = prof.acc.get(key, 0) + dt; prof.n[key] = prof.n.get(key, 0) + 1
        return _T()
    def report(self):
        return {k: f"{1e3 * v / self.n[k]:.1f}ms x{self.n[k]}" for k, v in sorted(self.acc.items(), key=lambda x: -x[1])}


class _LinkBus(QtCore.QObject):
    ev = QtCore.Signal(str, str, object)          # model-link thread -> GUI thread


class ViewEvents(QtCore.QObject):
    """All mouse / keyboard handling on the 3D view (VTK's own camera style is off):
    left click = pick / place, left drag = orbit (turntable, z up), right drag = look around (camera turns in place),
    middle / Shift+left drag = pan, wheel = zoom towards the cursor, double-click = orbit around that point,
    right click = context menu, W A S D = move (horizontal), Q / E = down / up, Shift = 3x faster.
    Gizmo handles and START / step spheres take the left button first."""
    DRAG_PX = 4
    FLY_KEYS = {QtCore.Qt.Key_W: (1, 0, 0), QtCore.Qt.Key_S: (-1, 0, 0), QtCore.Qt.Key_D: (0, 1, 0), QtCore.Qt.Key_A: (0, -1, 0),
                QtCore.Qt.Key_E: (0, 0, 1), QtCore.Qt.Key_Q: (0, 0, -1),
                QtCore.Qt.Key_Up: (1, 0, 0), QtCore.Qt.Key_Down: (-1, 0, 0), QtCore.Qt.Key_Right: (0, 1, 0), QtCore.Qt.Key_Left: (0, -1, 0)}
    FLY_SPEED = 2.0            # m/s (Shift: x3)
    ACTION_KEYS = {QtCore.Qt.Key_1: "wave", QtCore.Qt.Key_2: "drink", QtCore.Qt.Key_3: "pick_up", QtCore.Qt.Key_4: "point",
                   QtCore.Qt.Key_5: "exercise", QtCore.Qt.Key_6: "fall", QtCore.Qt.Key_7: "sit_floor"}

    def __init__(self, win):
        super().__init__(); self.w = win; self.drag = None; self.gizmo = False; self.ogizmo = False; self.hover = None
        self.nav = None            # {"mode": orbit|pan|look, "btn", "press": (x, y), "last": (x, y), "moved": bool}
        self.keys = set(); self.fly_t = None
        self.fly_timer = QtCore.QTimer(self); self.fly_timer.setTimerType(QtCore.Qt.PreciseTimer); self.fly_timer.setInterval(16)
        self.fly_timer.timeout.connect(self._fly_tick)

    def _fly_tick(self):
        if not self.keys or self.w.drive is not None: self.fly_timer.stop(); self.fly_t = None; return
        now = time.perf_counter(); dt = min(now - (self.fly_t or now), 0.1); self.fly_t = now
        fast = 3.0 if QtWidgets.QApplication.keyboardModifiers() & QtCore.Qt.ShiftModifier else 1.0
        v = np.sum([self.FLY_KEYS[k] for k in self.keys], axis=0)
        self.w.view.fly(float(v[0]), float(v[1]), float(v[2]), self.FLY_SPEED * fast * dt)

    def _start_nav(self, mode, btn, pos):
        self.nav = {"mode": mode, "btn": btn, "press": (pos.x(), pos.y()), "last": (pos.x(), pos.y()), "moved": False}

    def eventFilter(self, obj, ev):
        t = ev.type(); E = QtCore.QEvent; v = self.w.view; Qt = QtCore.Qt
        if t in (E.KeyPress, E.KeyRelease):
            k = ev.key()
            if t == E.KeyPress and not ev.isAutoRepeat() and not ev.modifiers() & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier):
                if k == Qt.Key_F: self.w.toggle_drive(); return True                      # drive the character
                if k == Qt.Key_Space and self.w.drive is None: self.w.cycle_gizmo(); return True  # move / rotate / scale
                if k == Qt.Key_V and self.w.drive is not None: self.w.cycle_drive_cam(); return True
                if k == Qt.Key_Escape and self.w.drive is not None: self.w.stop_drive(); return True
                if self.w.drive is not None and k == Qt.Key_E: self.w.drive_sit_or_stand(); return True
                if self.w.drive is not None and k == Qt.Key_Tab: self.w.drive_menu(); return True
                if self.w.drive is not None and k == Qt.Key_G: self.w.hand_menu(); return True
                if self.w.drive is not None and k in self.ACTION_KEYS: self.w.drive_action(self.ACTION_KEYS[k]); return True
            if self.w.drive is not None and k in (Qt.Key_E, Qt.Key_Q, Qt.Key_G, *self.ACTION_KEYS): return True
            if k not in self.FLY_KEYS or ev.modifiers() & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier): return False
            if ev.isAutoRepeat(): return True
            if t == E.KeyPress:
                self.keys.add(k)
                if self.w.drive is None and not self.fly_timer.isActive(): self.fly_t = time.perf_counter(); self.fly_timer.start()
            else: self.keys.discard(k)
            return True
        if t == E.FocusOut: self.keys.clear(); return False
        if t == E.MouseButtonPress:
            pos = ev.position(); b = ev.button(); v.widget.setFocus(Qt.MouseFocusReason)   # WASD needs the view focused
            if b == Qt.LeftButton:
                h = v.gizmo_hit(pos.x(), pos.y())
                if h: v.gizmo_begin(h, pos.x(), pos.y()); self.gizmo = True; return True
                h = v.ogz_hit(pos.x(), pos.y())
                if h: v.ogz_begin(h, pos.x(), pos.y()); self.ogizmo = True; return True
                hit, _ = v.pick(pos.x(), pos.y())
                if hit and hit[0] == "marker": self.drag = hit[1]; return True
                self._start_nav("pan" if ev.modifiers() & (Qt.ShiftModifier | Qt.ControlModifier) else "orbit", b, pos); return True
            if b == Qt.RightButton: self._start_nav("look", b, pos); return True
            if b == Qt.MiddleButton: self._start_nav("pan", b, pos); return True
            return True
        if t == E.MouseMove:
            pos = ev.position()
            if self.gizmo: v.gizmo_update(pos.x(), pos.y()); return True
            if self.ogizmo: v.ogz_update(pos.x(), pos.y()); return True
            if self.drag is not None:
                p = v.floor_point(pos.x(), pos.y())
                if p is not None: self.w.drag_marker(self.drag, p, final=False)
                return True
            n = self.nav
            if n is not None:
                if not n["moved"] and abs(pos.x() - n["press"][0]) + abs(pos.y() - n["press"][1]) < self.DRAG_PX: return True
                dx, dy = pos.x() - n["last"][0], pos.y() - n["last"][1]; n["last"] = (pos.x(), pos.y()); n["moved"] = True
                if self.w.drive is not None and self.w.drive_cam != "free": self.w.drive_orbit(dx, dy); return True
                {"orbit": v.orbit, "pan": v.pan, "look": v.look}[n["mode"]](dx, dy); return True
            if self.w.pick_mode == "wall_end": self.w.wall_preview(pos.x(), pos.y())
            elif not ev.buttons():                                    # gizmo hover highlight + cursor
                h = v.gizmo_hover(pos.x(), pos.y())
                if h != self.hover:
                    self.hover = h
                    v.widget.setCursor(Qt.ArrowCursor if h is None else Qt.SizeAllCursor if h in ("c", "xy") else Qt.PointingHandCursor)
            return True
        if t == E.MouseButtonRelease:
            pos = ev.position(); b = ev.button()
            if b == Qt.LeftButton and self.gizmo: self.gizmo = False; v.gizmo_update(pos.x(), pos.y(), final=True); return True
            if b == Qt.LeftButton and self.ogizmo: self.ogizmo = False; v.ogz_update(pos.x(), pos.y(), final=True); return True
            if b == Qt.LeftButton and self.drag is not None:
                p = v.floor_point(pos.x(), pos.y()); i = self.drag; self.drag = None
                self.w.drag_marker(i, p, final=True); return True
            n = self.nav
            if n is not None and n["btn"] == b:
                self.nav = None
                if not n["moved"]:                                   # a click, not a drag
                    if b == Qt.LeftButton:
                        QtCore.QTimer.singleShot(0, lambda x=pos.x(), y=pos.y(): self.w.on_click(x, y))
                    elif b == Qt.RightButton:
                        gp = ev.globalPosition().toPoint()
                        QtCore.QTimer.singleShot(0, lambda x=pos.x(), y=pos.y(), g=gp: self.w.on_context(x, y, g))
            return True
        if t == E.MouseButtonDblClick:
            if ev.button() == Qt.LeftButton and not self.w.pick_mode:
                pos = ev.position()
                if v.focus(pos.x(), pos.y()): self.w.status.setText("orbit centre set (double-click)")
            return True
        if t == E.Wheel:
            dy = ev.angleDelta().y()
            if dy and self.w.drive is not None and self.w.drive_cam == "third": self.w.drive_zoom(dy / 120.0); return True
            if dy: pos = ev.position(); v.zoom(dy / 120.0, pos.x(), pos.y())
            return True
        return False


class MainWindow(QtWidgets.QMainWindow):
    MONITOR_HZ = 30.0

    def __init__(self, cfg: SimConfig):
        super().__init__(); self.prof = Prof()
        self.setWindowTitle(f"DiscoSim {discosim.__version__} - radar / camera / depth / thermal HAR simulator")
        self._fit_to_screen()                                               # final sizes once shown (_initial_layout)
        self.lock = threading.RLock(); self.engine = SimEngine(cfg)
        sc = cfg.scenario or {}
        self.steps = list(sc.get("steps", [])); self.start = sc.get("start", {"pos": [4.2, 0.2], "heading_deg": 180.0})
        self.sim_t = 0.0; self.playing = False; self.pick_mode = None; self.sel = ("scenario", "")
        self._rec = None
        self.drive = None; self.drive_cam = "third"; self._goto = None; self._zones = []; self.gestures = None
        self.gesture_cfg = hg.load_config(CONFIGS / "gesture_control.json")
        self.last_frames = {}; self.zmq = None; self.sionna_proc = None
        self.env_hist = ed.History(); self.env_dirty = False; self._wall_start = None
        self.samples_bridge = None; self.model_hist = {}; self.sessions = {}; self.epoch = 0; self._pending_samples = {}
        self.samples_sent = 0; self.samples_dropped = 0; self.attached = {}     # sid -> {proc, config, headless}
        self.cam_frames = 0; self.cam_ms = 0.0; self._stats_t = time.time(); self._last_count = {}; self.gizmo_live_n = 0
        self._build()
        self._mon_verts = None; self._pending_mon = {}; self._pending_radar = {}
        self.worker = RadarWorker(self.engine, self.proc_cfg()); self.worker.frame.connect(self.on_radar_frame)
        self.worker.status.connect(self.log); self.worker.start()
        self.cam_bridge = self._new_bridge("monitor", return_verts=True); self.cam_bridge.frame.connect(self.on_sensor_frame)
        self.cam_mode.currentTextChanged.connect(lambda *_: self.refresh_pose(force=True))
        self.link_bus = _LinkBus(); self.link_bus.ev.connect(self.on_link_event)
        self.run.port.setValue(int((cfg.gui or {}).get("zmq_port", self.run.port.value())))
        self.link = self._open_link(self.run.port.value()); dp = self.run.port.value()
        self.log(f"model link: sessions connect to control tcp://*:{dp + 1}, samples on tcp://*:{dp} "
                 f"(python model_session.py --config {self.engine.cfg.model_config})")
        self.timer = QtCore.QTimer(self); self.timer.setTimerType(QtCore.Qt.PreciseTimer)    # coarse timers snap to ~16 ms steps on Windows
        self.timer.timeout.connect(self.tick); self.timer.start(15)
        self.stats_timer = QtCore.QTimer(self); self.stats_timer.timeout.connect(self.stats); self.stats_timer.start(1000)
        self._last_wall = time.time(); self._ready = True
        sp = self.pages["scenario"]
        for wd, v in ((sp.sx, self.start["pos"][0]), (sp.sy, self.start["pos"][1]), (sp.sh, self.start["heading_deg"])):
            wd.blockSignals(True); wd.setValue(v); wd.blockSignals(False)
        self.apply_gui_state(cfg.gui or {})
        self.update_scenario(); self.select("scenario", "")
        self.log(f"DiscoSim {discosim.__version__}: environment '{self.engine.env.name}', radars "
                 f"{[r.name for r in self.engine.cfg.radars]}, foot IK {'on' if cfg.foot_ik else 'off'}; "
                 f"camera / depth / thermal render in a separate process")
        from discosim.core.devices import summary
        self.gl_renderer = self._gl_renderer()
        for line in summary(cfg.devices, gl=False, sionna=False): self.log(f"device: {line}")
        self.log(f"device: render (OpenGL, this window): {self.gl_renderer}")
        self._start_resources()
        QtCore.QTimer.singleShot(0, self._initial_layout)
        QtCore.QTimer.singleShot(1500, self._check_fits_screen)

    LAYOUT_VERSION = 3                      # bump when docks are added / renamed: an older saved layout is then ignored

    def _fit_to_screen(self, only_if_outside=False):
        """window inside the screen's available area (logical pixels, so display scaling is respected), centred"""
        scr = self.screen() if self.isVisible() else QtGui.QGuiApplication.primaryScreen()
        g = scr.availableGeometry()
        if only_if_outside and g.contains(self.frameGeometry()): return
        w, h = min(1800, int(g.width() * 0.94)), min(1120, int(g.height() * 0.92))
        self.resize(w, h); self.move(g.x() + (g.width() - w) // 2, g.y() + max(0, (g.height() - h) // 2 - 10))

    def _default_dock_sizes(self):
        """the 3D view gets most of the window: right panels ~25 % of the width, bottom panels ~27 % of the height"""
        W, H = self.width(), self.height()
        right = max(360, min(480, int(W * 0.25))); bottom = max(170, min(340, int(H * 0.27)))
        self.resizeDocks([self.dock_scene], [right], QtCore.Qt.Horizontal)
        self.resizeDocks([self.dock_mon, self.dock_diag], [bottom, bottom], QtCore.Qt.Vertical)
        vw = max(400, W - right); self.resizeDocks([self.dock_mon, self.dock_diag], [int(vw * 0.55), int(vw * 0.45)], QtCore.Qt.Horizontal)

    def _initial_layout(self):
        """default dock sizes (kept for View > Reset window layout), then the layout saved at the last close, if any"""
        self._default_dock_sizes(); self._default_state = self.saveState(self.LAYOUT_VERSION)
        st = QtCore.QSettings("DiscoSim", "DiscoSim")
        if getattr(self, "_no_saved_layout", False): return
        geom, state = st.value("main/geometry"), st.value("main/state")
        if geom is not None and self.restoreGeometry(geom): self._fit_to_screen(only_if_outside=True)
        if state is not None and not self.restoreState(state, self.LAYOUT_VERSION): self._default_dock_sizes()

    def reset_layout(self):
        """View > Reset window layout: default dock positions and sizes, window fitted to the screen; forget the saved layout"""
        st = QtCore.QSettings("DiscoSim", "DiscoSim"); st.remove("main/geometry"); st.remove("main/state")
        for d in self.findChildren(QtWidgets.QDockWidget):
            if d.isFloating() and d is not self.dock_mon: d.setFloating(False)
        if self.isMaximized(): self.showNormal()
        self._fit_to_screen()
        if getattr(self, "_default_state", None) is not None: self.restoreState(self._default_state, self.LAYOUT_VERSION)
        QtCore.QTimer.singleShot(0, self._default_dock_sizes); self.log("window layout reset to the default")

    def _save_layout(self):
        if getattr(self, "_no_saved_layout", False): return
        try:
            st = QtCore.QSettings("DiscoSim", "DiscoSim")
            st.setValue("main/geometry", self.saveGeometry()); st.setValue("main/state", self.saveState(self.LAYOUT_VERSION))
        except Exception as e: print("layout not saved:", e)

    @staticmethod
    def _scroll(w):
        """dock content in a scroll area: its minimum size no longer forces the dock (and the window) to grow"""
        sc = QtWidgets.QScrollArea(); sc.setWidgetResizable(True); sc.setFrameShape(QtWidgets.QFrame.NoFrame); sc.setWidget(w)
        sc.setMinimumSize(0, 0); return sc

    def open_har_dialog(self):
        """Run > Generate HAR data set...: tools/har_clips (activities x characters, sync + async, all modalities), verify first"""
        from discosim.gui.har_dialog import HarDialog
        if getattr(self, "_har_dlg", None) is None: self._har_dlg = HarDialog(self, SIM, self.log)
        self._har_dlg.show(); self._har_dlg.raise_(); self._har_dlg.activateWindow()

    def open_dataset_dialog(self):
        """Run > Generate Infineon data set...: tools/ifx_clips with every option, in background processes"""
        from discosim.gui.dataset_dialog import DatasetDialog
        if getattr(self, "_dataset_dlg", None) is None: self._dataset_dlg = DatasetDialog(self, SIM, self.log)
        self._dataset_dlg.show(); self._dataset_dlg.raise_(); self._dataset_dlg.activateWindow()

    def _check_fits_screen(self):
        """Log which panel forces the window wider / taller than the screen (Qt then warns 'Unable to set geometry')."""
        g = self.screen().availableGeometry(); m = self.minimumSizeHint()
        if m.width() <= g.width() and m.height() <= g.height(): return
        docks = sorted(((d.minimumSizeHint().width(), d.windowTitle()) for d in self.findChildren(QtWidgets.QDockWidget) if d.isVisible()), reverse=True)
        self.log(f"WARNING window minimum {m.width()}x{m.height()} > screen {g.width()}x{g.height()}; widest panels: "
                 + ", ".join(f"{t} {w} px" for w, t in docks[:4]) + f"; toolbar {self.findChild(QtWidgets.QToolBar).minimumSizeHint().width()} px")

    def _open_link(self, port, tries=10):
        """Data port + control port (+1) for this simulator instance. Another DiscoSim already running holds the default
        pair, so take the next free pair instead of silently sharing (sessions would attach to the other instance)."""
        import zmq
        for k in range(tries):
            dp = port + 2 * k
            try:
                probe = zmq.Context.instance().socket(zmq.PUB); probe.setsockopt(zmq.LINGER, 0); probe.bind(f"tcp://*:{dp}"); probe.close(0)
                link = ModelLinkServer(dp + 1, dp, self.link_sensors, lambda *e: self.link_bus.ev.emit(*e), discosim.__version__)
            except Exception:
                continue
            if dp != port:
                self.log(f"ports {port}/{port + 1} are in use (another DiscoSim running?): this instance uses {dp}/{dp + 1}")
            self.run.port.setValue(dp); return link
        raise RuntimeError(f"no free model-link ports from {port}")

    def resync(self, t, new_epoch=True):
        """Timeline discontinuity: radar scheduling and DSP restart at t. With new_epoch (scrub, step, jump, edits)
        model sessions also get a new epoch and clear their windows. Pause/resume and the loop wrap pass
        new_epoch=False; a session sees the wrap as t going back in the same epoch and refills only if its loop_refill is on: playback is continuous, so sessions keep filling the window they have."""
        if getattr(self, "_ready", False) and self.vis_log_chk.isChecked(): QtCore.QTimer.singleShot(0, lambda: self.check_sensors(log=True))
        self.worker.resync(t, reset_dsp=new_epoch)           # loop wrap / resume: MTI keeps running (no clutter spike)
        if new_epoch: self.epoch += 1; self._pending_samples.clear()

    def proc_cfg(self):
        d = self.engine.cfg.to_dict(); d["_spec"] = getattr(self, "_spec_cache", None) or self.spec(); return d

    def _new_bridge(self, channel, return_verts=False):
        b = SensorBridge(self.proc_cfg(), channel, return_verts); b.status.connect(self.log); b.start()
        return b

    def bridges(self):
        return [b for b in (getattr(self, "cam_bridge", None), self.samples_bridge) if b is not None]

    def procs(self):
        """Every sensor process (radar + render) - each keeps its own engine copy in sync with these messages."""
        return [p for p in (getattr(self, "worker", None), *self.bridges()) if p is not None]

    def push_sensor_config(self):
        for p in self.procs(): p.control("config", self.engine.cfg.to_dict())

    # ------------------------------------------------------------------ layout
    def _build(self):
        self.view = Viewport(self, self.engine)
        central = QtWidgets.QWidget(); cl = QtWidgets.QVBoxLayout(central); cl.setContentsMargins(0, 0, 0, 0); cl.setSpacing(0)
        self.viewbar = ViewToolbar(self); cl.addWidget(self.viewbar)
        self.view.on_mode = self.viewbar.set_mode
        cl.addWidget(self.view.widget, 1); self.setCentralWidget(central)
        self.events = ViewEvents(self); self.view.widget.installEventFilter(self.events)
        self.view.widget.setFocusPolicy(QtCore.Qt.StrongFocus)
        for key, name in (("Home", "home"), ("0", "home"), ("7", "top"), ("1", "front"), ("3", "side"), ("9", "back")):
            sc = QtGui.QShortcut(QtGui.QKeySequence(key), self.view.widget, lambda n=name: self.view.view_preset(n))
            sc.setContext(QtCore.Qt.WidgetShortcut)                    # only while the 3D view has focus (not in spin boxes)
        try: self.view.p.iren.clear_key_event_callbacks()              # pyvista's r / v / f keys: reset to FOV outlines, roll
        except Exception: pass
        # toolbar
        tb = self.addToolBar("timeline"); tb.setMovable(False); tb.setObjectName("toolbar_timeline")
        self.play_btn = QtWidgets.QPushButton("Play"); self.play_btn.clicked.connect(self.toggle_play); tb.addWidget(self.play_btn)
        for txt, d in (("|<", None), ("<", -1), (">", +1)):
            b = QtWidgets.QPushButton(txt); b.setMaximumWidth(30)
            b.clicked.connect((lambda: self.jump_to(0.0)) if d is None else (lambda _=False, d=d: self.step_frame(d))); tb.addWidget(b)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.slider.setRange(0, 1000); self.slider.setMinimumWidth(240)
        self.slider.sliderMoved.connect(self.on_slider); self.slider.sliderReleased.connect(lambda: self.inspect_state())
        tb.addWidget(self.slider)
        self.time_lbl = QtWidgets.QLabel(" 0.0 / 0.0 s "); self.time_lbl.setFixedWidth(230)    # fixed: no toolbar relayout per tick
        self.time_lbl.setStyleSheet("font-family:Consolas,monospace"); tb.addWidget(self.time_lbl)
        self.loop_chk = QtWidgets.QCheckBox("Loop"); tb.addWidget(self.loop_chk)
        tb.addWidget(QtWidgets.QLabel(" 3D view Hz ")); self.view_hz = QtWidgets.QSpinBox(); self.view_hz.setRange(2, 60)
        self.view_hz.setValue(int(self.VIEW_HZ)); self.view_hz.setToolTip("3D view redraw rate while playing (lower = smoother monitors on slow GPUs)")
        self.view_hz.valueChanged.connect(lambda v: setattr(self, "VIEW_HZ", float(v))); tb.addWidget(self.view_hz)
        self.live_chk = QtWidgets.QCheckBox("Live radar"); self.live_chk.setChecked(True)
        self.live_chk.toggled.connect(lambda v: setattr(self.worker, "live", v and self.playing)); tb.addWidget(self.live_chk)
        self.cam_chk = QtWidgets.QCheckBox("Live camera"); self.cam_chk.setChecked(True); tb.addWidget(self.cam_chk)
        self.dbg_chk = QtWidgets.QCheckBox("Scatterers / rays"); self.dbg_chk.toggled.connect(self.toggle_debug); tb.addWidget(self.dbg_chk)
        self.gt_chk = QtWidgets.QCheckBox("Skeleton / 3D box"); self.gt_chk.toggled.connect(lambda on: self.refresh_pose(force=True)); tb.addWidget(self.gt_chk)
        # right dock: sensor buttons + tree + inspector + run box
        # right side: three tabbed views (like Diagnostics / State / Console): Scene, Inspector, Record / export / stream.
        # The selected tab gets the full height; selecting something in the scene or the 3D view raises the Inspector.
        right = QtWidgets.QWidget(); rl = QtWidgets.QVBoxLayout(right)
        row = QtWidgets.QHBoxLayout()
        add = QtWidgets.QToolButton(); add.setText("[+] Add sensor"); add.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        menu = QtWidgets.QMenu(add)
        menu.addAction("Radar (BGT60TR13C)", lambda: self.add_radar())
        menu.addAction("Depth camera", lambda: self.enable_optical("depth", True))
        menu.addAction("Thermal camera", lambda: self.enable_optical("thermal", True))
        menu.addSeparator()
        for k, lab in (("camera_rgb", "RGB camera"), ("depth", "depth camera"), ("thermal", "thermal camera")):
            menu.addAction(f"Place {lab}: click the floor", lambda k=k: self.set_pick(f"camera:{k}"))
        add.setMenu(menu); row.addWidget(add)
        rm = QtWidgets.QPushButton("[-] Delete selected"); rm.clicked.connect(self.delete_selected); row.addWidget(rm)
        addo = QtWidgets.QToolButton(); addo.setText("[+] Add object"); addo.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        addo.setMenu(self._object_menu(addo)); row.addWidget(addo)
        row.addStretch(1); rl.addLayout(row)
        self.tree = SceneTree(self.engine); self.tree.selected.connect(self.select); self.tree.setMaximumHeight(16777215)
        rl.addWidget(self.tree, 1)
        self.stack = QtWidgets.QStackedWidget()
        self.pages = {"scenario": ScenarioPage(self), "radar": RadarPage(self), "camera": CameraPage(self), "env": EnvPage(self)}
        for pg in self.pages.values():
            sc = QtWidgets.QScrollArea(); sc.setWidgetResizable(True); sc.setWidget(pg); self.stack.addWidget(sc); pg.scroll = sc
        self.run = RunBox(self); run_sc = QtWidgets.QScrollArea(); run_sc.setWidgetResizable(True); run_sc.setWidget(self.run)
        ds = QtWidgets.QDockWidget("Scene", self); ds.setWidget(right); ds.setMinimumWidth(360)
        di = QtWidgets.QDockWidget("Inspector", self); di.setWidget(self.stack); di.setMinimumWidth(360)
        dr = QtWidgets.QDockWidget("Record / export / stream", self); dr.setWidget(run_sc); dr.setMinimumWidth(360)
        for dk in (ds, di, dr): self.addDockWidget(QtCore.Qt.RightDockWidgetArea, dk)
        self.tabifyDockWidget(ds, di); self.tabifyDockWidget(di, dr); ds.raise_()
        self.dock_scene, self.dock_insp, self.dock_run = ds, di, dr
        # monitors dock
        mon = QtWidgets.QWidget(); self.mon_layout = QtWidgets.QHBoxLayout(mon)
        box = QtWidgets.QGroupBox("camera"); bl = QtWidgets.QVBoxLayout(box); self.cam_box = box
        self.cam_mode = QtWidgets.QComboBox(); self.cam_mode.addItems(["rgb", "depth", "thermal"]); bl.addWidget(self.cam_mode)
        self.cam_lbl = QtWidgets.QLabel(); self.cam_lbl.setMinimumSize(160, 120); self.cam_lbl.setAlignment(QtCore.Qt.AlignCenter)
        self.cam_lbl.setStyleSheet("background:#111"); bl.addWidget(self.cam_lbl); self.cam_info = QtWidgets.QLabel("starting render process..."); bl.addWidget(self.cam_info)
        self.cam_lbl.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.cam_info.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self.mon_layout.addWidget(box, 1)
        rcol = QtWidgets.QVBoxLayout(); self.mon_layout.addLayout(rcol, 2); rbar = QtWidgets.QHBoxLayout(); rcol.addLayout(rbar)
        self.mon_radars = None                                            # None = all radars, else a set of names
        self.rd_pick = QtWidgets.QToolButton(); self.rd_pick.setText("Radars: all"); self.rd_pick.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.rd_pick.setToolTip("which radars these monitors show (all of them: the 'All views' tab)")
        self.rd_pick.setMenu(QtWidgets.QMenu(self.rd_pick)); rbar.addWidget(self.rd_pick); rbar.addStretch(1)
        self.rd_row = QtWidgets.QHBoxLayout(); rcol.addLayout(self.rd_row, 1); self.rd_lbl = {}
        box = QtWidgets.QGroupBox("Model sessions (external)"); bl = QtWidgets.QVBoxLayout(box); self.sess_group = box
        self.sess_combo = QtWidgets.QComboBox(); self.sess_combo.addItem("no session connected", ""); bl.addWidget(self.sess_combo)
        self.sess_combo.currentIndexChanged.connect(lambda *_: self._show_session())
        self.sess_info = QtWidgets.QLabel("models run outside the simulator: Launch, or\npython model_session.py [--config ...]")
        self.sess_info.setWordWrap(True); self.sess_info.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self.sess_info.setFixedHeight(64); bl.addWidget(self.sess_info)
        self.sess_bars_w = QtWidgets.QWidget(); self.sess_bars_l = QtWidgets.QVBoxLayout(self.sess_bars_w); self.sess_bars_l.setContentsMargins(0, 0, 0, 0)
        bl.addWidget(self.sess_bars_w, 1); self.sess_bars = {}
        row = QtWidgets.QHBoxLayout(); bl.addLayout(row)
        b = QtWidgets.QPushButton("Attach model..."); b.clicked.connect(lambda: self.attach_model_dialog()); row.addWidget(b)
        from discosim.core import features
        if not features.has("models"): b.setEnabled(False); b.setToolTip(features.why_not("models") or "")
        b = QtWidgets.QPushButton("Detach"); b.clicked.connect(lambda: self.detach_model(self.sess_combo.currentData() or "")); row.addWidget(b)
        dm = QtWidgets.QDockWidget("Models", self); dm.setWidget(box); dm.setMinimumWidth(300)
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, dm); self.tabifyDockWidget(self.dock_run, dm); self.dock_models = dm
        pw = QtWidgets.QWidget(); pl = QtWidgets.QVBoxLayout(pw)
        self.preset_list = QtWidgets.QListWidget(); self.preset_list.itemDoubleClicked.connect(lambda *_: self.load_preset())
        self.preset_list.currentRowChanged.connect(lambda *_: self._show_preset()); pl.addWidget(self.preset_list, 1)
        self.preset_info = QtWidgets.QLabel(""); self.preset_info.setWordWrap(True); pl.addWidget(self.preset_info)
        row = QtWidgets.QHBoxLayout(); pl.addLayout(row)
        for t, fn in (("Load preset", lambda: self.load_preset()), ("Save current as preset...", lambda: self.save_preset()),
                      ("Refresh", lambda: self.refresh_presets())):
            b = QtWidgets.QPushButton(t); b.clicked.connect(fn); row.addWidget(b)
        dp = QtWidgets.QDockWidget("Presets", self); dp.setWidget(pw); dp.setMinimumWidth(300)
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, dp); self.tabifyDockWidget(dm, dp); self.dock_presets = dp
        self.refresh_presets()
        self.dock_scene.raise_()
        self.setCorner(QtCore.Qt.BottomRightCorner, QtCore.Qt.RightDockWidgetArea)   # right panels full height; bottom only under the view
        d = QtWidgets.QDockWidget("Monitors", self); d.setWidget(mon); self.addDockWidget(QtCore.Qt.BottomDockWidgetArea, d); self.dock_mon = d
        d.topLevelChanged.connect(lambda fl: self.log(f"monitors {'in their own window (fast path)' if fl else 'docked'}"))
        # All views: every enabled camera kind + every radar in one grid (tab next to Monitors)
        self.all_w = QtWidgets.QWidget(); self.all_grid = QtWidgets.QGridLayout(self.all_w); self.all_lbl = {}; self._all_visible = False
        dav = QtWidgets.QDockWidget("All views", self); dav.setWidget(self.all_w); self.addDockWidget(QtCore.Qt.BottomDockWidgetArea, dav)
        self.tabifyDockWidget(d, dav); d.raise_(); self.dock_all = dav
        dav.visibilityChanged.connect(self._all_views_visible)
        self.rebuild_rd_monitors()
        # diagnostics + state + console (tabbed)
        self.diag = Diagnostics(); dd = QtWidgets.QDockWidget("Diagnostics (selected radar)", self); dd.setWidget(self._scroll(self.diag))
        self.addDockWidget(QtCore.Qt.BottomDockWidgetArea, dd)
        self.state = StatePanel(); self.state.step.connect(self.step_frame); self.state.jump.connect(self.jump_to)
        self.state.overlay.toggled.connect(lambda on: self.gt_chk.setChecked(on))
        ds = QtWidgets.QDockWidget("State @ t_k", self); ds.setWidget(self._scroll(self.state)); self.addDockWidget(QtCore.Qt.BottomDockWidgetArea, ds)
        con = QtWidgets.QWidget(); cl = QtWidgets.QVBoxLayout(con)
        self.stats_lbl = QtWidgets.QLabel(""); self.stats_lbl.setStyleSheet("font-family:Consolas,monospace;font-size:11px"); cl.addWidget(self.stats_lbl)
        self.vis_log_chk = QtWidgets.QCheckBox("log sensor visibility (which sensor sees the person; changes only)")
        self.vis_log_chk.setToolTip("line of sight through walls / doors / boxes + field of view, checked after edits, on pause and every second while playing")
        self.vis_log_chk.toggled.connect(lambda on: (setattr(self, "_vis_logged", {}), on and self.check_sensors(log=True))); cl.addWidget(self.vis_log_chk)
        self.console = QtWidgets.QPlainTextEdit(); self.console.setReadOnly(True); self.console.setMaximumBlockCount(3000)
        self.console.setStyleSheet("font-family:Consolas,monospace;font-size:11px"); cl.addWidget(self.console)
        dc = QtWidgets.QDockWidget("Console / trace log", self); dc.setWidget(self._scroll(con)); self.addDockWidget(QtCore.Qt.BottomDockWidgetArea, dc)
        self.resources = ResourcesPanel(); self.resources.run_check.connect(self.run_system_check)
        self.resources.run_timing.connect(self.run_timing_check)
        dres = QtWidgets.QDockWidget("Resources", self); dres.setWidget(self._scroll(self.resources)); self.addDockWidget(QtCore.Qt.BottomDockWidgetArea, dres)
        self.gesture_panel = GesturePanel(); self.gesture_panel.action.connect(self._pad_cmd)
        dg = QtWidgets.QDockWidget("Actions", self); dg.setWidget(self._scroll(self.gesture_panel)); self.addDockWidget(QtCore.Qt.BottomDockWidgetArea, dg)
        self.tabifyDockWidget(dd, ds); self.tabifyDockWidget(ds, dc); self.tabifyDockWidget(dc, dres); self.tabifyDockWidget(dres, dg); dd.raise_()
        dg.visibilityChanged.connect(lambda vis: self.viewbar.sync_gestures(vis))
        self.dock_diag, self.dock_state, self.dock_con, self.dock_res, self.dock_gest = dd, ds, dc, dres, dg
        for nm, dk in (("scene", self.dock_scene), ("inspector", self.dock_insp), ("run", self.dock_run), ("models", self.dock_models),
                       ("presets", self.dock_presets), ("monitors", self.dock_mon), ("all_views", self.dock_all), ("diagnostics", dd),
                       ("state", ds), ("console", dc), ("resources", dres), ("actions", dg)):
            dk.setObjectName(f"dock_{nm}")                                   # saveState / restoreState identify docks by name
        em = self.menuBar().addMenu("Edit")
        for txt, key, fn in (("Undo scene edit", "Ctrl+Z", self.undo_env), ("Redo scene edit", "Ctrl+Y", self.redo_env),
                             ("Delete selected", "Del", self.delete_selected), ("Duplicate object", "Ctrl+D", lambda: self.duplicate_object(self.sel[1])),
                             ("Copy object / radar", "Ctrl+C", lambda: self.copy_selected()), ("Cut object / radar", "Ctrl+X", lambda: self.copy_selected(cut=True)),
                             ("Paste (under the mouse in the 3D view)", "Ctrl+V", self.paste_clip)):
            a = em.addAction(txt, fn); a.setShortcut(QtGui.QKeySequence(key)); a.setShortcutContext(QtCore.Qt.ApplicationShortcut)
        a = em.addAction("Cancel placing / stop driving", lambda: (self.stop_drive(), self.set_pick(None), self.view.p.remove_actor("wall_preview"), self.view.render()))
        a.setShortcut(QtGui.QKeySequence("Esc"))
        em.addSeparator(); em.addMenu(self._object_menu(em, "Add object"))
        em.addAction("Room size...", lambda: self.select("env", "floor"))
        em.addSeparator()
        em.addAction("Save environment as...", lambda: self.save_environment()); em.addAction("Load environment...", lambda: self.load_environment())
        rm = self.menuBar().addMenu("Run")
        rm.addAction("Attach model (configs/model_config.yaml)", lambda: self.attach_model())
        rm.addAction("Attach model from config...", lambda: self.attach_model_dialog())
        rm.addAction("Attach model from config, headless...", lambda: self.attach_model_dialog(headless=True))
        rm.addSeparator()
        rm.addAction("Detach selected model", lambda: self.detach_model(self.sess_combo.currentData() or ""))
        rm.addAction("Detach all models", lambda: [self.detach_model(s) for s in list(self.sessions) + list(self.attached)])
        from discosim.core import features
        if not features.has("models"):                                 # keep the menu, but say why it is disabled
            for act in rm.actions()[:3]:
                act.setEnabled(False); act.setToolTip(features.why_not("models") or "")
        rm.addSeparator()
        rm.addAction("Generate Infineon data set...  (tools/ifx_clips, all options)", self.open_dataset_dialog)
        rm.addAction("Generate HAR data set...  (tools/har_clips: activities, sync + async, verify first)", self.open_har_dialog)
        rm.addAction("One calibrated Infineon take (random gesture)", lambda: self.ifx_take(None))
        rm.addSeparator()
        rm.addAction("Play / pause", self.toggle_play)
        self.char_menu = self.menuBar().addMenu("Character")
        self.char_menu.aboutToShow.connect(self._fill_character_menu)
        vm = self.menuBar().addMenu("View")
        self.act_detach = vm.addAction("Monitors in own window (smooth 30 fps; docked monitors share the 3D view's GL compositing)")
        self.act_detach.setCheckable(True); self.act_detach.toggled.connect(self.detach_monitors); vm.addSeparator()
        for txt, n in (("View: home (fit room)", "home"), ("View: top", "top"), ("View: front", "front"), ("View: side", "side"), ("View: back", "back")):
            vm.addAction(txt, lambda n=n: self.view.view_preset(n))
        vm.addSeparator()
        for m in ("all", "move", "rotate", "scale"):
            vm.addAction(f"Gizmo: {m}  (Space cycles, Ctrl snaps)", lambda m=m: self.cycle_gizmo(m))
        vm.addSeparator()
        for dock in (self.dock_scene, self.dock_insp, self.dock_run, self.dock_models, self.dock_presets, self.dock_mon, self.dock_all, self.dock_diag, self.dock_state, self.dock_con, self.dock_res, self.dock_gest):
            vm.addAction(dock.toggleViewAction())
        vm.addSeparator(); vm.addAction("Reset window layout (default sizes, fit to screen)", self.reset_layout)
        self.status = QtWidgets.QLabel(""); self.statusBar().addWidget(self.status, 1)
        self.view.on_status = self.status.setText
        self.status.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)

    def detach_monitors(self, on):
        d = self.dock_mon
        if on:
            g = self.geometry(); d.setFloating(True); d.resize(g.width() - 480, 300); d.move(g.x(), g.y() + g.height() - 300)
        else:
            d.setFloating(False)

    def rebuild_rd_monitors(self):
        while self.rd_row.count():
            it = self.rd_row.takeAt(0)
            if it.widget(): it.widget().deleteLater()
        self.rd_lbl = {}; names = [r.name for r in self.engine.cfg.radars]
        if self.mon_radars is not None:
            self.mon_radars &= set(names)
            if not self.mon_radars: self.mon_radars = None
        shown = names if self.mon_radars is None else [n for n in names if n in self.mon_radars]
        m = self.rd_pick.menu(); m.clear()
        a = m.addAction("All radars"); a.setCheckable(True); a.setChecked(self.mon_radars is None); a.triggered.connect(lambda: self.set_mon_radars(None))
        m.addSeparator()
        for n in names:
            a = m.addAction(n); a.setCheckable(True); a.setChecked(n in shown); a.triggered.connect(lambda on, n=n: self.toggle_mon_radar(n, on))
        m.addSeparator(); m.addAction("Open 'All views' tab", lambda: (self.dock_all.show(), self.dock_all.raise_()))
        self.rd_pick.setText("Radars: all" if self.mon_radars is None else f"Radars: {', '.join(shown)}")
        for r in self.engine.cfg.radars:
            if r.name not in shown: continue
            box = QtWidgets.QGroupBox(f"{r.name} range-Doppler (dB)"); bl = QtWidgets.QVBoxLayout(box)
            l = QtWidgets.QLabel(); l.setMinimumSize(120, 120); l.setStyleSheet("background:#111"); bl.addWidget(l)
            l.info = QtWidgets.QLabel(""); l.info.setStyleSheet("font-size:10px"); bl.addWidget(l.info); self.rd_lbl[r.name] = l
            l.box, l.title0 = box, f"{r.name} range-Doppler (dB)"
            l.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)       # pixmap / text updates never resize docks
            l.info.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
            self.rd_row.addWidget(box, 1)
        self.rebuild_all_views()

    def set_mon_radars(self, names):
        self.mon_radars = None if names is None else set(names); self.rebuild_rd_monitors()
        for n, o in self.last_frames.items():
            if n in self.rd_lbl: self.show_radar(n, o)

    def toggle_mon_radar(self, name, on):
        cur = set(r.name for r in self.engine.cfg.radars) if self.mon_radars is None else set(self.mon_radars)
        cur = cur | {name} if on else cur - {name}
        if not cur: self.status.setText("at least one radar monitor stays visible"); return self.rebuild_rd_monitors()
        self.set_mon_radars(None if cur == {r.name for r in self.engine.cfg.radars} else cur)

    def optical_kinds(self):
        return ["rgb"] + [k for k in ("depth", "thermal") if getattr(self.engine.cfg, k).enabled]

    def rebuild_all_views(self):
        """'All views' tab: one tile per enabled camera kind and per radar, in a near-square grid."""
        while self.all_grid.count():
            it = self.all_grid.takeAt(0)
            if it.widget(): it.widget().deleteLater()
        self.all_lbl = {}
        tiles = [("cam", k, {"rgb": "camera_rgb (RGB)", "depth": "depth (m)", "thermal": "thermal (C)"}[k]) for k in self.optical_kinds()]
        tiles += [("radar", r.name, f"{r.name} range-Doppler (dB)") for r in self.engine.cfg.radars]
        cols = max(1, math.ceil(math.sqrt(len(tiles) * 1.6)))           # wide dock: more columns than rows
        for i, (kind, name, title) in enumerate(tiles):
            box = QtWidgets.QGroupBox(title); bl = QtWidgets.QVBoxLayout(box); bl.setContentsMargins(3, 3, 3, 3)
            l = QtWidgets.QLabel(); l.setStyleSheet("background:#111"); l.setAlignment(QtCore.Qt.AlignCenter); l.setMinimumSize(120, 90)
            l.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored); bl.addWidget(l, 1)
            l.info = QtWidgets.QLabel(""); l.info.setStyleSheet("font-size:10px"); l.info.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
            bl.addWidget(l.info); self.all_lbl[(kind, name)] = l; self.all_grid.addWidget(box, i // cols, i % cols)
            l.box, l.title0 = box, title
        for n, o in self.last_frames.items(): self._paint_all_radar(n, o)
        if hasattr(self, "cam_bridge"): self.refresh_pose(force=True)

    # ------------------------------------------------------------------ sensor check (log only, Console tab option)
    def check_sensors(self, log=True):
        """Line of sight (walls, doors, boxes) + field of view from every sensor to the person's hips and head.
        Monitors only show what the sensors see; with 'log sensor visibility' ticked (Console tab) changes go to the log."""
        from discosim.core.visibility import check_sensors
        try:
            _, p = self.engine.avatar.pose_source(self.engine.source, self.sim_t); ix = self.engine.avatar.index
            hips = np.asarray(p[ix["Hips"]], float); head = np.asarray(p[ix["Head"]], float) if "Head" in ix else hips + [0, 0, 0.6]
            res = check_sensors(self.view.sensor_poses(), [hips, head], self.engine.env.occluders())
        except Exception as ex:
            if log: self.log(f"sensor check failed: {ex!r}")
            return {}
        self._vis = res
        if log and getattr(self, "vis_log_chk", None) is not None and self.vis_log_chk.isChecked():
            done = getattr(self, "_vis_logged", {})
            for n, r in res.items():
                if done.get(n) == r["text"]: continue
                self.log(f"sensor check @ t={self.sim_t:.1f} s: {n}: {r['text']}"); done[n] = r["text"]
            self._vis_logged = done
        return res

    def place_camera(self, kind, fp):
        """Right-click 'Place ... camera here': at the clicked floor point (current height), looking at the person."""
        _, p = self.engine.avatar.pose_source(self.engine.source, self.sim_t)
        tgt = np.asarray(p[self.engine.avatar.index["Hips"]], float).copy(); tgt[2] = 1.1
        rgb = self.engine.cfg.camera
        if kind == "camera_rgb":
            self.on_gizmo_move("camera_rgb", [float(fp[0]), float(fp[1]), float(rgb.position[2])], tgt.tolist())
            self.view.draw_sensors(); self.view.render(); self.select("camera", "camera_rgb"); return
        c = getattr(self.engine.cfg, kind); z = float((c.position or rgb.position)[2])
        c.position = [float(fp[0]), float(fp[1]), z]; c.look_at = tgt.tolist()          # own pose: no longer follows camera_rgb
        if not c.enabled: self.enable_optical(kind, True)
        else: self.on_gizmo_move(kind, c.position, c.look_at)
        self.view.draw_sensors(); self.view.render(); self.select("camera", kind)
        self.log(f"{kind} placed at {np.round(c.position, 2).tolist()} looking at the person")

    def _all_views_visible(self, vis):
        self._all_visible = bool(vis)
        if vis:
            for n, o in self.last_frames.items(): self._paint_all_radar(n, o)
        if hasattr(self, "cam_bridge"): self.refresh_pose(force=True)   # monitor process: render every kind while visible

    def _paint_all_radar(self, name, o, at_tk=False):
        l = self.all_lbl.get(("radar", name))
        if l is None or not self._all_visible: return
        l.setPixmap(QtGui.QPixmap.fromImage(to_qimage(o["rd_db"][::-1])).scaled(l.size(), QtCore.Qt.IgnoreAspectRatio))
        l.info.setText(f"{'t_k' if at_tk else 't'}={o['t']:.2f}s [{o.get('label', '')}] {len(o['points'])} pts")

    def log(self, msg):
        self.console.appendPlainText(f"[{time.strftime('%H:%M:%S')} sim {self.sim_t:6.2f}s] {msg}")

    # ------------------------------------------------------------------ selection / picking
    def select(self, kind, name):
        if kind == "group": return
        self.sel = (kind, name); self.tree.mark(kind, name)
        page = {"scenario": "scenario", "radar": "radar", "camera": "camera", "env": "env"}[kind]
        if kind == "radar": self.pages["radar"].load(name)
        if kind == "camera": self.pages["camera"].load(name)
        if kind == "env": self.pages["env"].load(name)
        self.stack.setCurrentWidget(self.pages[page].scroll)
        self.dock_insp.setWindowTitle(f"Inspector: {name or 'scenario / avatar'}")
        if getattr(self, "_ready", False): self.dock_insp.raise_()           # the selected thing gets the full view
        self.view.select(name if kind in ("radar", "camera") else None, on_move=self.on_gizmo_move, on_live=self.on_gizmo_live)
        if kind == "env":
            fr = getattr(self.pages["env"], "fr", None)
            if fr and (fr["can_move"] or fr["can_scale"] or fr["can_yaw"]):
                self.view.select_object(name, fr, on_move=self.on_obj_move, on_live=self.on_obj_live)
        if kind == "radar": self.dock_diag.setWindowTitle(f"Diagnostics ({name})")
        self.status.setText(f"selected {kind} {name}".strip())

    @staticmethod
    def _sensor_kind(name):
        return "radar" if name.startswith("radar") else "camera"

    def on_click(self, x, y):
        if self.drive is not None:                                            # drive: click a zone label / ring = use it
            k = self.view.zone_at(x, y)
            if k == "__up": self.drive_sit_or_stand(); return
            if isinstance(k, int) and k < len(self._zones): self.interact(self._zones[k]); return
        hit, world = self.view.pick(x, y)
        if self.pick_mode and (hit is None or hit[0] in ("env", "avatar", "prop")):
            fp = self.view.floor_point(x, y)
            if fp is not None: return self.floor_action(self.pick_mode, fp)
        if hit is None: return
        k, n = hit
        if k == "sensor": self.select(self._sensor_kind(n), n)
        elif k in ("avatar", "prop", "marker"): self.select("scenario", "")
        elif k == "env": self.select("env", n)

    def on_context(self, x, y, gpos):
        if self.drive is not None: self.drive_menu(gpos); return
        fp = self.view.floor_point(x, y)
        hit, _ = self.view.pick(x, y)
        menu = QtWidgets.QMenu(self)
        if hit and hit[0] == "sensor":
            n = hit[1]; menu.addAction(f"Select {n}", lambda: self.select(self._sensor_kind(n), n))
            if n.startswith("radar") or n in ("depth", "thermal"):
                menu.addAction(f"Delete {n}", lambda: self.delete_sensor(n))
        if hit and hit[0] == "avatar":
            menu.addAction("Drive this character (keyboard: F)" if self.drive is None else "Stop driving (F / Esc)", self.toggle_drive)
            cm = menu.addMenu("Change character"); self._character_actions(cm)
            menu.addAction("Import character...", self.import_character); menu.addSeparator()
        if hit and hit[0] == "marker" and hit[1] > 0:
            i = hit[1] - 1; menu.addAction(f"Remove step {i + 1}", lambda: (self.steps.pop(i), self.update_scenario()))
        if fp is not None:
            act = self.pages["scenario"].action.currentText()
            menu.addAction(f"Set START here ({fp[0]:.2f}, {fp[1]:.2f})", lambda: self.floor_action("start", fp))
            menu.addAction(f"Add step '{act}' here", lambda: self.floor_action("step", fp))
            menu.addAction("Add radar here (looking at the person)", lambda: self.add_radar(at=fp))
            cm = menu.addMenu("Place camera here (looking at the person)")
            for k, lab in (("camera_rgb", "RGB camera (camera_rgb)"), ("depth", "Depth camera"), ("thermal", "Thermal camera")):
                cm.addAction(lab + ("" if k == "camera_rgb" or getattr(self.engine.cfg, k).enabled else "  (enables it)"),
                             lambda k=k: self.place_camera(k, fp))
            if self.sel[0] in ("radar", "camera") and self.sel[1]:
                menu.addAction(f"Move {self.sel[1]} here (keep height)", lambda: self.move_sensor_xy(self.sel[1], fp))
            menu.addSeparator(); menu.addMenu(self._object_menu(menu, "Add object here", at=fp))
            nw = ed.nearest_wall(self.engine.env.spec, fp)
            if nw and nw[2] < 0.8: menu.addAction(f"Add door to {nw[0]} here", lambda: self.place_door(fp))
            menu.addAction("Start a wall here (click its end)", lambda: (setattr(self, "_wall_start", fp), self.set_pick("wall_end")))
        if hit and hit[0] == "env" and ed.find(self.engine.env.spec, hit[1])[1] in ("front", "back", "left", "right"):
            n = hit[1]; menu.addSeparator(); menu.addAction(f"Select {n}", lambda: self.select("env", n))
            menu.addAction(f"Remove room wall {n} (open this side)", lambda: self.delete_object(n))
        if hit and hit[0] == "env" and ed.find(self.engine.env.spec, hit[1])[1] == "objects":
            n = hit[1]; menu.addSeparator()
            menu.addAction(f"Select {n}", lambda: self.select("env", n)); menu.addAction(f"Duplicate {n}", lambda: self.duplicate_object(n))
            menu.addAction(f"Delete {n}", lambda: self.delete_object(n))
            menu.addAction(f"Copy {n}  (Ctrl+C)", lambda: (self.select("env", n), self.copy_selected()))
            menu.addAction(f"Cut {n}  (Ctrl+X)", lambda: (self.select("env", n), self.copy_selected(cut=True)))
        if hit and hit[0] == "sensor" and hit[1].startswith("radar"):
            n = hit[1]; menu.addAction(f"Copy {n}  (Ctrl+C)", lambda: (self.select("radar", n), self.copy_selected()))
        if fp is not None and getattr(self, "_clip", None):
            c = self._clip; lab = c["spec"]["name"] if c["kind"] == "env" else c["cfg"].name
            menu.addAction(f"Paste {lab} here  (Ctrl+V)", lambda: self.paste_clip(at=fp))
        if not menu.isEmpty(): menu.exec(gpos)

    def floor_action(self, mode, fp):
        if mode == "wall_start":
            self._wall_start = fp; self.set_pick("wall_end"); return
        if mode == "wall_end":
            s = self._wall_start; self.view.p.remove_actor("wall_preview", render=False); self.set_pick(None)
            if np.hypot(fp[0] - s[0], fp[1] - s[1]) < 0.1: self.status.setText("wall too short"); return
            spec = self.env_spec(); o = ed.add_wall(spec, s, fp); return self.commit_env(spec, f"add wall {o['name']}", select=o["name"])
        if mode == "door":
            self.set_pick(None); return self.place_door(fp)
        if mode.startswith("place:"):
            self.set_pick(None); return self.place_object(mode[6:], fp)
        if mode.startswith("camera:"):
            self.set_pick(None); return self.place_camera(mode[7:], fp)
        x, y = self.walk_clip(fp); sp = self.pages["scenario"]
        if mode == "start":
            r1 = self.engine.cfg.radars[0].position
            for w, v in ((sp.sx, x), (sp.sy, y), (sp.sh, math.degrees(math.atan2(r1[1] - y, r1[0] - x)))):
                w.blockSignals(True); w.setValue(v); w.blockSignals(False)
            self.set_pick(None); self.on_start_changed(); self.log(f"START set to ({x:.2f}, {y:.2f})")
        else:
            self.steps.append({"action": sp.action.currentText(), "loco": "jog" if sp.jog.isChecked() else "walk",
                               "x": x, "y": y, "face_radar": sp.face.isChecked()})
            self.update_scenario(); self.log(f"step {len(self.steps)} '{self.steps[-1]['action']}' at ({x:.2f}, {y:.2f})")

    def walk_clip(self, p):
        """START / step position: anywhere on the walkable floor (room walk area + floor areas), else clamped to the room."""
        if self.engine.env.on_floor(p)[0]: return float(p[0]), float(p[1])
        wa = self.engine.env.walk_area; return float(np.clip(p[0], *wa["x"])), float(np.clip(p[1], *wa["y"]))

    def drag_marker(self, i, p, final):
        if p is None: return
        x, y = self.walk_clip(p)
        if not final:
            self.view.move_marker(i, x, y); self.status.setText(f"{'START' if i == 0 else f'step {i}'} -> ({x:.2f}, {y:.2f})"); return
        if i == 0:
            sp = self.pages["scenario"]
            for w, v in ((sp.sx, x), (sp.sy, y)): w.blockSignals(True); w.setValue(v); w.blockSignals(False)
            self.start = {"pos": [x, y], "heading_deg": sp.sh.value()}
        else:
            self.steps[i - 1]["x"], self.steps[i - 1]["y"] = x, y
        self.log(f"{'START' if i == 0 else f'step {i}'} dragged to ({x:.2f}, {y:.2f})"); self.update_scenario()

    def cycle_gizmo(self, mode=None):
        """Space / View menu: gizmo mode move -> rotate -> scale (scale only for scene objects)."""
        m = self.view.set_gizmo_mode(mode)
        self.status.setText(f"gizmo: {m}   (Space: next mode, Ctrl while dragging or the toolbar snap buttons: snap)" if m else
                            f"gizmo mode {mode or ''} n.a. - select a sensor or an object first" if mode is None or mode == "scale" else f"gizmo: {mode}")
        return m

    def on_gizmo_live(self, name, pos, look_at):
        self.gizmo_live_n += 1
        pg = self.pages["radar"] if name.startswith("radar") else self.pages["camera"]
        if getattr(pg, "name", None) == name or getattr(pg, "kind", None) == name:
            for ws, v in ((pg.pos, pos), (pg.look, look_at)):
                for wd, x in zip(ws, v): wd.blockSignals(True); wd.setValue(x); wd.blockSignals(False)
        self.status.setText(f"{name}: position {np.round(pos, 2).tolist()}  look-at {np.round(look_at, 2).tolist()}")

    def on_gizmo_move(self, name, pos, look_at):
        with self.lock:
            if name.startswith("radar"):
                r = self.radar(name); r.position, r.look_at = pos, look_at; self.engine.set_radar(r)
            elif name == "camera_rgb":
                self.engine.cfg.camera.position, self.engine.cfg.camera.look_at = pos, look_at; self._reset_cameras("camera_rgb")
            else:
                c = getattr(self.engine.cfg, name); c.position, c.look_at = pos, look_at; self._reset_cameras(name)
        self.push_sensor_config()
        self.log(f"{name} moved to {np.round(pos, 2).tolist()} looking at {np.round(look_at, 2).tolist()}")
        self.resync(self.sim_t); self.select(*self.sel)

    def move_sensor_xy(self, name, fp):
        poses = self.view.sensor_poses(); _, pos, la, *_ = poses[name]
        d = np.array(fp[:2]) - np.array(pos[:2]); new = [float(fp[0]), float(fp[1]), float(pos[2])]
        self.on_gizmo_move(name, new, [la[0] + d[0], la[1] + d[1], la[2]])

    def radar(self, name):
        return next(r for r in self.engine.cfg.radars if r.name == name)

    def radar_changed(self, r):
        with self.lock: self.engine.set_radar(r)
        self.push_sensor_config()
        self.view.select(self.sel[1] if self.sel[0] in ("radar", "camera") else None, on_move=self.on_gizmo_move, on_live=self.on_gizmo_live)
        self.resync(self.sim_t); self.log(f"{r.name}: {r.summary()}")
        for msg in r.check(): self.log(f"WARNING {r.name}: {msg}")

    def _reset_cameras(self, kind):
        e = self.engine
        if kind == "camera_rgb" and e._camera is not None: e._camera.close(); e._camera = None
        for k in list(e._renderers):
            if k == kind or kind == "camera_rgb": e._renderers.pop(k).close()

    def camera_changed(self, kind):
        with self.lock: self._reset_cameras(kind)
        self.push_sensor_config()
        self.view.select(self.sel[1] if self.sel[0] in ("radar", "camera") else None, on_move=self.on_gizmo_move, on_live=self.on_gizmo_live)
        self.tree.rebuild(); self.tree.mark("camera", kind); self.log(f"{kind} reconfigured"); self.refresh_pose(force=True)

    def env_changed(self, o):
        with self.lock:
            self.engine.static_facets = self.engine.env.radar_facets(); self.engine.rebuild_radars()
            if "thermal" in self.engine._renderers: self.engine._renderers.pop("thermal").close()
        for p in self.procs(): p.control("env", o.name, o.radio_material, o.kappa, o.temperature_c)
        self.tree.rebuild(); self.resync(self.sim_t)
        self.log(f"{o.name}: material={o.radio_material} kappa={o.kappa} T={o.temperature_c} C (clutter + thermal rebuilt)")

    # ------------------------------------------------------------------ add / remove sensors
    def sensors_changed(self, select=None):
        with self.lock: self.engine.rebuild_radars()
        self.tree.rebuild(); self.rebuild_rd_monitors(); self.push_sensor_config()
        self.resync(self.sim_t)
        if select: self.select(*select)
        else: self.select("scenario", "")

    def add_radar(self, at=None, profile="safe"):
        names = {r.name for r in self.engine.cfg.radars}; k = 1
        while f"radar{k}" in names: k += 1
        name = f"radar{k}"
        R, p = self.engine.avatar.pose_source(self.engine.source, self.sim_t); tgt = p[self.engine.avatar.index["Hips"]].copy(); tgt[2] = 1.0
        if at is None:
            wa = self.engine.env.walk_area; (x0, x1), (y0, y1) = wa["x"], wa["y"]
            corners = [[x1, y1], [x1, y0], [x0, y1], [x0, y0]]
            used = [r.position[:2] for r in self.engine.cfg.radars]
            at = max(corners, key=lambda c: min(np.linalg.norm(np.array(c) - np.array(u)) for u in used))
        r = bgt60(name, profile, position=[float(at[0]), float(at[1]), 0.9], look_at=[float(x) for x in tgt])
        self.engine.cfg.radars.append(r); self.sensors_changed(("radar", name))
        self.log(f"added {name} ({r.model} {profile}) at {np.round(r.position, 2).tolist()}")

    def enable_optical(self, kind, on):
        getattr(self.engine.cfg, kind).enabled = on; self._reset_cameras(kind)
        self.sensors_changed(("camera", kind) if on else None); self.view.draw_sensors(); self.view.render()
        self.log(f"{kind} camera {'added' if on else 'removed'}")

    def delete_selected(self):
        k, n = self.sel
        if k == "env": return self.delete_object(n)
        if k in ("radar", "camera") and n: self.delete_sensor(n)
        else: self.status.setText("select a radar, depth or thermal sensor first")

    def delete_sensor(self, name):
        if name == "camera_rgb":
            self.log("camera_rgb is the reference camera (HAR / labels) and cannot be deleted; untick 'Live camera' to stop it"); return
        if name in ("depth", "thermal"): return self.enable_optical(name, False)
        if len(self.engine.cfg.radars) <= 1: self.log("at least one radar is required"); return
        with self.lock:
            self.engine.cfg.radars = [r for r in self.engine.cfg.radars if r.name != name]
        self.last_frames.pop(name, None); self.sensors_changed(None); self.view.draw_sensors(); self.view.render()
        self.log(f"deleted {name}")

    # ------------------------------------------------------------------ scenario
    def set_pick(self, mode):
        self.pick_mode = mode; sp = self.pages["scenario"]
        if mode != "step" and sp.add.isChecked(): sp.add.setChecked(False)
        self.status.setText({"start": "click the floor to set START", "step": "click the floor to add steps (right-click for menu)",
                             "wall_start": "click the floor where the wall starts", "wall_end": "click the floor where the wall ends (Esc: cancel)",
                             "door": "click the floor next to a wall to put a door there"}.get(mode, f"click the floor to place: {mode.split(':', 1)[1]}"
                                                                                              if mode and ":" in mode else ""))

    def on_start_changed(self, *_):
        sp = self.pages["scenario"]; self.start = {"pos": [sp.sx.value(), sp.sy.value()], "heading_deg": sp.sh.value()}
        if getattr(self, "_ready", False): self.update_scenario()

    def on_ik_toggled(self, on):
        self.engine.cfg.foot_ik = on; self.push_sensor_config(); self.update_scenario(); self.log(f"foot IK {'on' if on else 'off'}")

    def remove_step(self):
        i = self.pages["scenario"].list.currentRow()
        if 0 <= i < len(self.steps): self.steps.pop(i); self.update_scenario()

    def clear_steps(self):
        self.steps = []; self.update_scenario()

    def demo_steps(self):
        self.steps = [{"action": "wave", "loco": "walk", "x": 2.5, "y": 0.5, "face_radar": True},
                      {"action": "sit_stand", "loco": "walk", "x": 3.5, "y": -1.2, "face_radar": True},
                      {"action": "fall", "loco": "jog", "x": 1.6, "y": 0.9, "face_radar": True}]
        self.update_scenario()

    def random_walk(self, waypoints=4, seed=None, gait="walk_slow"):
        """Scenario page 'Random walk': walk from a random start to random free positions (scenarios/random_walk.py)."""
        from discosim.scenarios.random_walk import random_walk_spec
        self._rw_seed = (getattr(self, "_rw_seed", -1) + 1) if seed is None else seed
        try:
            sp = random_walk_spec(self.engine.env, np.random.default_rng(self._rw_seed), waypoints, gait=gait)
        except RuntimeError as ex:
            self.log(f"random walk: {ex}"); return
        self.start = sp["start"]; pg = self.pages["scenario"]
        for wd, v in ((pg.sx, self.start["pos"][0]), (pg.sy, self.start["pos"][1]), (pg.sh, self.start["heading_deg"])):
            wd.blockSignals(True); wd.setValue(v); wd.blockSignals(False)
        self.steps = [{"action": gait, "loco": "walk", "x": s["target"][0], "y": s["target"][1], "face_radar": False} for s in sp["steps"]]
        self.update_scenario(); self.log(f"random walk (seed {self._rw_seed}): {[s['target'] for s in sp['steps']]}")

    def spec(self):
        """Scenario for the engine. The character has no physics, so every leg is planned: around furniture, through
        doors (scenarios/random_walk.Planner); a step inside an object / wall moves to the nearest free spot."""
        from discosim.scenarios.random_walk import Planner
        try: pl = Planner(self.engine.env)
        except Exception as ex: pl = None; self.log(f"path planner unavailable ({ex!r}): straight legs")
        out = []; pos = np.array(self.start["pos"], float); notes = []; start = dict(self.start)
        if pl is not None and not pl.is_free(pos):
            pos = pl.free(pos); start["pos"] = [round(float(pos[0]), 3), round(float(pos[1]), 3)]
            notes.append(f"START moved out of an obstacle to ({pos[0]:.2f}, {pos[1]:.2f})")
        for i, s in enumerate(self.steps):
            if s["action"] == "gestures":                     # hand gestures where the body is (seated): no walking
                out.append({"action": "gestures", "target": None, "gestures": dict(s.get("gestures") or {})}); continue
            tgt = np.array([s["x"], s["y"]], float); face = float(s["face_deg"]) if s.get("face_deg") is not None else "radar" if s["face_radar"] else "keep"
            loco = s["action"] if s["action"] in ("walk", "walk_slow", "jog") else ("jog" if s["loco"] == "jog" else "walk")
            if pl is not None:
                fixed = pl.free(tgt)
                if np.linalg.norm(fixed - tgt) > 1e-6: notes.append(f"step {i + 1} moved out of an obstacle to ({fixed[0]:.2f}, {fixed[1]:.2f})")
                tgt = fixed; legs = pl.route(pos, tgt)
                if legs is None: notes.append(f"step {i + 1}: no free path from ({pos[0]:.2f}, {pos[1]:.2f}) - walked straight"); legs = [tgt]
                for v in legs[:-1]: out.append({"action": loco, "target": [round(float(v[0]), 3), round(float(v[1]), 3)]})
            t = [round(float(tgt[0]), 3), round(float(tgt[1]), 3)]
            if s["action"] in ("walk", "walk_slow", "jog"): out.append({"action": s["action"], "target": t})
            elif s["loco"] == "jog": out += [{"action": "jog", "target": t}, {"action": s["action"], "target": None, "face": face}]
            else: out.append({"action": s["action"], "target": t, "face": face})
            if out[-1]["action"] == s["action"]:                              # cut a long clip / start part-way into it
                for k in ("play_s", "from_s"):
                    if s.get(k) is not None: out[-1][k] = float(s[k])
            pos = tgt
        if not out: out = [{"action": "walk", "target": [start["pos"][0] - 0.3, start["pos"][1]]}]
        if notes and notes != getattr(self, "_plan_notes", None): self.log("path planning: " + "; ".join(notes))
        self._plan_notes = notes
        return {"start": start, "steps": out, "pad_end_s": 0.6}

    def update_scenario(self):
        t0 = time.time()
        if self.drive is not None:
            self._drive_timer.stop(); self.drive = None; self.view.p.actors["avatar"].SetVisibility(True)
        try:
            with self.lock:
                self.engine.footlock = None; self.engine.avatar._locks = {}
                self._spec_cache = self.spec(); scn = self.engine.set_scenario(self._spec_cache)
        except Exception as ex:
            self.status.setText(f"scenario error: {ex}"); self.log(f"scenario error: {ex}"); return
        sp = self.pages["scenario"]; sp.list.clear()
        for i, s in enumerate(self.steps):
            if s["action"] == "gestures":
                g = s.get("gestures") or {}; from discosim.avatar.gesture import CLASSES
                sp.list.addItem(f"{i + 1}. gestures: {len(g.get('classes') or CLASSES)} classes x {g.get('reps', 2)} (seed {g.get('seed', 0)})"); continue
            lab = s["action"] if s["action"] in ("walk", "walk_slow", "jog") else f'{s["loco"]} -> {s["action"]}'
            sp.list.addItem(f"{i + 1}. {lab} @ ({s['x']:.1f}, {s['y']:.1f})")
        fl = self.engine.footlock.stats() if self.engine.footlock else "off"
        sp.info.setText(f"duration {scn.duration:.1f} s: " + ", ".join(l["label"] for l in scn.labels()) + f" | foot contacts {fl}")
        self.view.set_scenario_visuals(scn, self.start, self.steps)
        for p in self.procs(): p.control("scenario", self._spec_cache)
        self.sim_t = min(self.sim_t, scn.duration); self.model_hist = {}
        if hasattr(self, "worker"): self.resync(self.sim_t)
        self.log(f"scenario rebuilt in {time.time() - t0:.2f} s ({scn.duration:.1f} s, foot contacts {fl})")
        self.refresh_pose(force=True)

    # ------------------------------------------------------------------ playback / timeline
    def toggle_play(self):
        if not self.playing and self.sim_t >= self.engine.duration - 1e-3: self.sim_t = 0.0
        self.playing = not self.playing; self.play_btn.setText("Pause" if self.playing else "Play")
        self._last_wall = time.time(); self.resync(self.sim_t, new_epoch=False); self.worker.live = self.playing and self.live_chk.isChecked()
        if not self.playing: self.inspect_state()

    def pause(self):
        if self.playing: self.toggle_play()

    def on_slider(self, v):
        self.pause(); self.sim_t = v / 1000 * self.engine.duration; self.resync(self.sim_t); self.refresh_pose(force=True)

    def jump_to(self, t):
        self.pause(); self.sim_t = float(np.clip(t, 0, self.engine.duration)); self.resync(self.sim_t)
        self.refresh_pose(force=True); self.inspect_state()

    def step_frame(self, d):
        r = self.radar(self.sel[1]) if self.sel[0] == "radar" else self.engine.cfg.radars[0]
        k = round(self.sim_t * r.frame_rate_hz) + d
        self.jump_to(k / r.frame_rate_hz)

    def tick(self):
        with self.prof("tick"): self._tick()
        with self.prof("paint_queued"):
            if getattr(self, "_pending_mon", None): self._paint_monitor()
            pr, self._pending_radar = self._pending_radar, {}
            for n, o in pr.items(): self.show_radar(n, o)

    def _tick(self):
        now = time.time(); dt = now - self._last_wall; self._last_wall = now
        self.prof.acc["loop_gap"] = self.prof.acc.get("loop_gap", 0) + dt; self.prof.n["loop_gap"] = self.prof.n.get("loop_gap", 0) + 1
        self.max_gap = max(getattr(self, "max_gap", 0), dt)
        if self.playing:
            self.sim_t += dt
            if self.sim_t > self.engine.duration:
                if self.loop_chk.isChecked():
                    self.sim_t = 0.0; self.resync(0.0, new_epoch=False)      # same epoch: each session decides (loop_refill)
                    self.log("loop: restart at 0 s")
                else:
                    self.sim_t = self.engine.duration; self.toggle_play(); self.log("end of scenario (tick 'Loop' to repeat)")
            self.refresh_pose(from_worker=True)
        self.worker.sim_t = self.sim_t
        if self.sionna_proc is not None: self.poll_sionna()

    VIEW_HZ = 12.0

    def refresh_pose(self, force=False, from_worker=False):
        """3D view + timeline. Camera monitors are rendered (and the avatar posed) in the render process; while playing
        the 3D view reuses the vertices that process sends back, so the GUI thread does no posing at all."""
        now = time.time(); cb = getattr(self, "cam_bridge", None)
        if cb is not None:
            main = self._monitor_kind(); kinds = (main, *[k for k in self.optical_kinds() if k != main]) if self._all_visible else main
            cb.sim_t = self.sim_t; cb.auto = kinds if self.cam_chk.isChecked() else None
            if force: cb.poke()
        hz = max(self.VIEW_HZ, 30.0) if self.drive is not None else self.VIEW_HZ      # driving: smooth view
        if not force and now - getattr(self, "_last_view", 0) < 1 / hz: return
        lab = self.engine.labels_at(self.sim_t); dur = self.engine.duration     # main-window widgets: only with the 3D view
        self.slider.blockSignals(True); self.slider.setValue(int(1000 * self.sim_t / max(dur, 1e-6))); self.slider.blockSignals(False)
        self.time_lbl.setText(f" {self.sim_t:5.2f} / {dur:.1f} s  [{lab}] ")
        mv = self._mon_verts
        if from_worker and mv is not None and abs(mv[0] - self.sim_t) < 0.25 and self.drive is None:   # driving: pose here
            t_v, verts = mv
        else:
            with self.prof("body"): verts, _ = self.engine.body(self.sim_t); t_v = self.sim_t
        self.view.set_body(verts)
        if self.gt_chk.isChecked():
            with self.prof("gt_overlay"):
                R, p = self.engine.avatar.pose_source(self.engine.source, t_v)
                keep = [keep_joint(n) for n in self.engine.avatar.base]
                self.view.set_state_overlay(p, self.engine.avatar.jparent, keep, (verts.min(0), verts.max(0)))
        else:
            self.view.set_state_overlay(None)
        self._drive_camera(t_v)
        with self.prof("view_render"): self.view.render()
        self._last_view = now

    def _monitor_kind(self):
        kind = self.cam_mode.currentText()
        return kind if kind == "rgb" or getattr(self.engine.cfg, kind).enabled else "rgb"

    @QtCore.Slot(str, str, float, object, float, object)
    def on_sensor_frame(self, tag, kind, t, img, ms, verts):
        with self.prof(f"slot_{tag}"): self._on_sensor_frame(tag, kind, t, img, ms, verts)

    def _on_sensor_frame(self, tag, kind, t, img, ms, verts):
        if verts is not None: self._mon_verts = (t, verts)
        self._pending_mon[kind] = (t, img, ms)        # painted in the next tick: one window recomposition per tick
        if self.zmq: self.zmq.publish(f"camera/{kind}", {"t": t}, {("image" if kind == "rgb" else kind): img})

    def _paint_monitor(self):
        pend, self._pending_mon = self._pending_mon, {}; main = self._monitor_kind()
        for kind, (t, img, ms) in pend.items():
            cfg = getattr(self.engine.cfg, kind) if kind != "rgb" else None; disp = None
            l = self.all_lbl.get(("cam", kind))
            if l is not None and self._all_visible:
                disp = colorize(img, kind, cfg)
                l.setPixmap(QtGui.QPixmap.fromImage(to_qimage(disp)).scaled(l.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.FastTransformation))
                l.info.setText(f"t={t:.2f}s ({ms:.0f} ms)")
            if kind == main: self._paint_main_monitor(kind, t, img, ms, cfg, disp)

    def _paint_main_monitor(self, kind, t, img, ms, cfg, disp=None):
        disp = colorize(img, kind, cfg) if disp is None else disp; self.cam_frames += 1; self.cam_ms = ms
        self.cam_lbl.setPixmap(QtGui.QPixmap.fromImage(to_qimage(disp)).scaled(self.cam_lbl.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.FastTransformation))
        lag = self.sim_t - t
        if kind == "thermal": self.cam_info.setText(f"thermal t={t:.2f}s: max {img.max():.1f} C, min {img.min():.1f} C ({ms:.0f} ms)")
        elif kind == "depth":
            v = img[img > 0]
            self.cam_info.setText(f"depth t={t:.2f}s: nearest {v.min() if v.size else 0:.2f} m, farthest {v.max() if v.size else 0:.2f} m "
                                  f"(red near -> blue {cfg.max_range_m:g} m; {ms:.0f} ms)")
        else: self.cam_info.setText(f"rgb {img.shape[1]}x{img.shape[0]} t={t:.2f}s ({ms:.0f} ms)")

    def inspect_state(self):
        """Freeze at t_k: compute ground truth + radar frames exactly at the slider time and show them everywhere."""
        t = self.sim_t; t0 = time.perf_counter()
        with self.lock: s = self.engine.state_at(t)
        hh = None; hist = self.model_hist.get(self.sess_combo.currentData() or "", [])
        if hist:
            j = int(np.argmin([abs(h[0] - t) for h in hist]))
            if abs(hist[j][0] - t) < 1.0: hh = hist[j]
        self.state.show_state(s, hh); self._state = s
        for n, o in s["radar"].items(): self.show_radar(n, o, at_tk=True)
        self.dock_state.raise_() if not self.playing and getattr(self, "_raise_state", True) else None
        self.log(f"state @ t_k={t:.3f} s: {s['label']}, pelvis {np.round(s['pelvis'], 2).tolist()}, "
                 + ", ".join(f"{n} {o['n_scatterers']} scat / {len(o['points'])} det" for n, o in s["radar"].items())
                 + f" ({1e3 * (time.perf_counter() - t0):.0f} ms)")
        if self.vis_log_chk.isChecked(): self.check_sensors(log=True)
        self.refresh_pose(force=True)

    # ------------------------------------------------------------------ radar frames
    def show_radar(self, name, o, at_tk=False):
        lbl = self.rd_lbl.get(name)
        if lbl is not None:
            lbl.setPixmap(QtGui.QPixmap.fromImage(to_qimage(o["rd_db"][::-1])).scaled(lbl.size(), QtCore.Qt.IgnoreAspectRatio))
            lbl.info.setText(f"{'t_k' if at_tk else 't'}={o['t']:.2f}s [{o.get('label', '')}] {o['n_scatterers']} scat, "
                             f"{len(o['points'])} pts, {o['compute_ms']:.0f} ms")
        self._paint_all_radar(name, o, at_tk)
        nb = o.get("no_body"); seen = getattr(self, "_no_body_logged", None)
        if seen is None: seen = self._no_body_logged = set()
        if nb and name not in seen:
            seen.add(name)
            self.log(f"{name}: sees no part of the body (radar at {nb['radar']} looking at {nb['look_at']}; body box "
                     f"{nb['body_lo']} .. {nb['body_hi']}) - check the radar pose / person position")
        elif not nb: seen.discard(name)
        with self.prof("points"): self.view.set_points(name, o["points"])
        target = self.sel[1] if self.sel[0] == "radar" else self.engine.cfg.radars[0].name
        if name == target:
            with self.prof("diag+debug"):
                if not at_tk:
                    self.diag.update_frame(name, o, self.radar(name), self.engine.dsp[name], time.time(),
                                           visible=not self.dock_diag.visibleRegion().isEmpty())
                self.view.set_debug(name, o)

    @QtCore.Slot(str, object)
    def on_radar_frame(self, name, o):
        with self.prof("slot_radar"): self._on_radar_frame(name, o)

    def _on_radar_frame(self, name, o):
        if "error" in o:
            self.log(f"{name} ERROR {o['error']}"); return
        if not any(r.name == name for r in self.engine.cfg.radars): return                 # deleted meanwhile (hidden monitors still get frames: samples, points)
        self.last_frames[name] = o
        self._pending_radar[name] = o                 # painted in the next tick
        if self.link_needs.get(name): self.make_sample(name, o)
        if self.zmq:
            arrs = {"rd_db": o["rd_db"].astype(np.float32), "points": np.asarray(o["points"], np.float32)}
            if o.get("rd32") is not None: arrs["rd32"] = o["rd32"].astype(np.float32)
            self.zmq.publish(f"radar/{name}", {"t": o["t"], "label": o.get("label"), "compute_ms": o["compute_ms"]}, arrs)

    # ------------------------------------------------------------------ scene editor (env/editing.py on the environment spec)
    def _object_menu(self, parent, title="Add object", at=None):
        menu = QtWidgets.QMenu(title, parent)
        def act(label, kind):
            menu.addAction(label, (lambda: self.place_object(kind, at)) if at is not None else (lambda: self.add_object(kind)))
        act("Box", "box"); act("Floor area (2 x 2 m slab, resize with the gizmo)", "floor")
        menu.addAction("Wall segment (click start, click end)", lambda: self.add_object("wall"))
        menu.addAction("Door (click next to a wall)", lambda: self.add_object("door")); menu.addSeparator()
        for k in ed.FURNITURE: act(k.capitalize(), k)
        menu.addSeparator(); menu.addAction("Import mesh (.glb / .gltf / .obj / .stl / .ply)...", lambda: self.import_mesh(at))
        return menu

    def env_spec(self):
        return copy.deepcopy(self.engine.env.spec)

    def commit_env(self, spec, label, select=None):
        self.env_hist.push(self.engine.env.spec, label); self._apply_env(spec, label, select)

    def _apply_env(self, spec, label, select=None):
        t0 = time.time()
        with self.lock: changed, removed = self.engine.set_environment(spec)
        self.view.update_env(changed, removed)
        for p in self.procs(): p.control("env_spec", spec)
        self.tree.rebuild(); self.env_dirty = True
        names = {o.name for o in self.engine.env.objects}
        if select in names: self.select("env", select)
        elif self.sel[0] == "env" and self.sel[1] not in names: self.select("scenario", "")
        elif self.sel[0] == "env": self.select(*self.sel)
        if self.steps: self.update_scenario()                                # re-plan the walk around the changed scene
        self.resync(self.sim_t); self.refresh_pose(force=True)
        self.log(f"scene: {label} (rebuilt {', '.join(changed) or 'nothing'}{'; removed ' + ', '.join(removed) if removed else ''}; "
                 f"{time.time() - t0:.2f} s; sensor processes update in the background)")

    def undo_env(self):
        spec, label = self.env_hist.undo(self.engine.env.spec)
        if spec is None: self.status.setText("nothing to undo"); return
        self._apply_env(spec, f"undo {label}")

    def redo_env(self):
        spec, label = self.env_hist.redo(self.engine.env.spec)
        if spec is None: self.status.setText("nothing to redo"); return
        self._apply_env(spec, f"redo {label}")

    def on_obj_live(self, name, c, yaw, size, fr):
        self.pages["env"].set_frame_fields(c, yaw, size)
        self.status.setText(f"{name}: centre {np.round(c, 2).tolist()}  yaw {yaw:.1f} deg  size {np.round(size, 2).tolist()}")

    def on_obj_move(self, name, c, yaw, size, fr):
        self.set_object_frame(name, c, yaw, size, fr)

    def set_object_frame(self, name, c, yaw, size, fr=None):
        spec = self.env_spec(); o, where = ed.find(spec, name)
        if o is None or where != "objects": return
        fr = fr or ed.frame(o, next(x for x in self.engine.env.objects if x.name == name))
        ed.set_frame(o, c, yaw, size, fr); self.commit_env(spec, f"{name}: transform", select=name)

    def set_object_props(self, name, mat, kappa, temp):
        spec = self.env_spec(); d = ed.editable(spec, name)
        d["radio"] = mat; d["kappa"] = round(float(kappa), 4); d["temperature_c"] = round(float(temp), 2)
        self.commit_env(spec, f"{name}: material {mat}, kappa {kappa:.2f}, {temp:.1f} C", select=name)

    def add_object(self, kind):
        if kind == "wall": return self.set_pick("wall_start")
        if kind == "door":
            if self.sel[0] == "env" and ed.find(self.engine.env.spec, self.sel[1])[0] and ed.find(self.engine.env.spec, self.sel[1])[0]["type"] == "wall":
                return self.add_door_to(self.sel[1])
            return self.set_pick("door")
        self.set_pick(f"place:{kind}")

    def place_object(self, kind, at):
        spec = self.env_spec(); at = [float(at[0]), float(at[1])]
        o = ed.add_box(spec, at) if kind == "box" else ed.add_floor(spec, at) if kind == "floor" else ed.add_furniture(spec, kind, at, yaw_deg=0.0)
        self.commit_env(spec, f"add {kind} {o['name']} at ({at[0]:.2f}, {at[1]:.2f})", select=o["name"])

    def import_mesh(self, at=None):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Import mesh", str(SIM), "Meshes (*.glb *.gltf *.obj *.stl *.ply)")
        if not p: return
        spec = self.env_spec(); at = at if at is not None else self._room_centre()
        o = ed.add_mesh(spec, p, at, copy_to=SIM / "assets" / "user")
        o["file"] = str(Path(o["file"]).resolve().relative_to(SIM)).replace("\\", "/")
        self.commit_env(spec, f"import {Path(p).name} as {o['name']}", select=o["name"])

    def _room_centre(self):
        from discosim.env.geometry import room_inner
        sp = self.engine.env.spec
        if sp.get("room"): lo, hi = room_inner(sp["room"]); return [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2]
        return [2.0, 0.0]

    def place_door(self, fp):
        nw = ed.nearest_wall(self.engine.env.spec, fp)
        if not nw or nw[2] > 1.0: self.status.setText("no wall within 1 m of that point"); return
        spec = self.env_spec()
        try: ed.add_door(spec, nw[0], nw[1])
        except ValueError as ex: self.status.setText(str(ex)); return
        self.commit_env(spec, f"door in {nw[0]} at {nw[1]:.2f} m", select=nw[0])

    def add_door_to(self, wall):
        o, _ = ed.find(self.engine.env.spec, wall)
        if o is None or o["type"] != "wall": return
        from discosim.env.geometry import wall_frame
        spec = self.env_spec()
        try: ed.add_door(spec, wall, wall_frame(o)[2] / 2)
        except ValueError as ex: self.status.setText(str(ex)); return
        self.commit_env(spec, f"door in {wall}", select=wall)

    def edit_door(self, wall, i, remove=False, **kw):
        spec = self.env_spec(); ds = ed.doors_of(spec, wall)
        if ds is None or not (0 <= i < len(ds)): return
        if remove: ds.pop(i)
        else: ds[i].update({k: round(float(v), 4) for k, v in kw.items()})
        self.commit_env(spec, f"{wall}: door {i + 1} {'removed' if remove else 'edited'}", select=wall)

    def set_room_size(self, L, W, H):
        spec = self.env_spec()
        if not spec.get("room"): self.status.setText("this environment has no room block"); return
        ed.set_room_size(spec, L, W, H); self.commit_env(spec, f"room size {L:.2f} x {W:.2f} x {H:.2f} m", select=self.sel[1] if self.sel[0] == "env" else None)

    def delete_object(self, name):
        spec = self.env_spec()
        where = ed.find(spec, name)[1]
        if not ed.delete(spec, name): self.status.setText(f"{name} cannot be deleted (floor / ceiling: resize the room instead)"); return
        if where in ("front", "back", "left", "right"):
            self.commit_env(spec, f"remove room wall {name} (side open; Restore in the room inspector or Ctrl+Z)", select="floor"); return
        self.commit_env(spec, f"delete {name}")

    def restore_room_walls(self):
        spec = self.env_spec(); gone = ed.removed_room_walls(spec)
        if not gone: self.status.setText("no room wall removed"); return
        ed.restore_room_walls(spec); self.commit_env(spec, f"restore room walls {gone}", select="floor")

    def duplicate_object(self, name):
        spec = self.env_spec(); c = ed.duplicate(spec, name)
        if c is None: self.status.setText(f"{name} cannot be duplicated"); return
        self.commit_env(spec, f"duplicate {name} -> {c['name']}", select=c["name"])

    # ------------------------------------------------------------------ clipboard (scene objects and radars)
    def _cursor_floor(self):
        """Floor point under the mouse if the mouse is over the 3D view (paste target), else None."""
        wd = self.view.widget; q = wd.mapFromGlobal(QtGui.QCursor.pos())
        return self.view.floor_point(q.x(), q.y()) if wd.rect().contains(q) else None

    def copy_selected(self, cut=False):
        k, n = self.sel
        if k == "env" and n:
            c = ed.copyable(self.engine.env.spec, n)
            if c is None: self.status.setText(f"{n} cannot be copied (room parts: resize the room instead)"); return
            self._clip = {"kind": "env", "spec": c}
            QtWidgets.QApplication.clipboard().setText(json.dumps(c, indent=1))         # also as JSON (paste into a spec file)
        elif k == "radar" and n:
            self._clip = {"kind": "radar", "cfg": copy.deepcopy(self.radar(n))}
        else:
            self.status.setText("select a scene object or a radar to copy"); return
        self._paste_n = 0; self.status.setText(f"{'cut' if cut else 'copied'} {n}  (Ctrl+V: paste under the mouse)")
        if cut: self.delete_object(n) if k == "env" else self.delete_sensor(n)

    def paste_clip(self, at=None):
        c = getattr(self, "_clip", None)
        if not c: self.status.setText("clipboard is empty (Ctrl+C on a selected object or radar)"); return
        at = at if at is not None else self._cursor_floor()
        if at is None: self._paste_n += 1
        off = (0.4 * self._paste_n, 0.4 * self._paste_n)
        if c["kind"] == "env":
            spec = self.env_spec(); o = ed.paste(spec, c["spec"], at=at, offset=off)
            self.commit_env(spec, f"paste {o['name']}" + (f" at ({at[0]:.2f}, {at[1]:.2f})" if at is not None else ""), select=o["name"])
            return
        r = copy.deepcopy(c["cfg"]); names = {x.name for x in self.engine.cfg.radars}; k = 1
        while f"radar{k}" in names: k += 1
        r.name = f"radar{k}"; p0 = np.array(r.position, float)
        d = np.array([at[0] - p0[0], at[1] - p0[1], 0.0]) if at is not None else np.array([off[0], off[1], 0.0])
        r.position = (p0 + d).tolist(); r.look_at = (np.array(r.look_at, float) + d).tolist()
        self.engine.cfg.radars.append(r); self.sensors_changed(("radar", r.name)); self.view.draw_sensors(); self.view.render()
        self.log(f"pasted {r.name} (copy of {c['cfg'].name}) at {np.round(r.position, 2).tolist()}")

    def toggle_grid(self, on):
        self.view.grid_on = on; self.view.draw_grid(); self.view.render()

    def wall_preview(self, qx, qy):
        fp = self.view.floor_point(qx, qy)
        if fp is None or getattr(self, "_wall_start", None) is None: return
        import pyvista as pv
        s = self._wall_start
        self.view.p.add_mesh(pv.Line([s[0], s[1], 0.02], [fp[0], fp[1], 0.02]), color="#ff00aa", line_width=5, name="wall_preview",
                             render=False, pickable=False)
        self.status.setText(f"wall from ({s[0]:.2f}, {s[1]:.2f}) to ({fp[0]:.2f}, {fp[1]:.2f}): {np.hypot(fp[0] - s[0], fp[1] - s[1]):.2f} m")
        self.view.render()

    def save_environment(self, path=None):
        p = path or QtWidgets.QFileDialog.getSaveFileName(self, "Save environment", str(CONFIGS / "environments"), "Environment (*.json)")[0]
        if not p: return None
        p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); spec = self.env_spec(); spec["name"] = p.stem
        p.write_text(json.dumps(spec, indent=1)); self.engine.env.spec["name"] = p.stem; self.engine.env.name = p.stem
        try: self.engine.cfg.environment = str(p.resolve().relative_to(SIM)).replace("\\", "/")
        except ValueError: self.engine.cfg.environment = str(p)
        self.env_dirty = False; self.log(f"environment saved: {p} (simulation config now uses environment: {self.engine.cfg.environment})")
        return p

    def load_environment(self, path=None):
        p = path or QtWidgets.QFileDialog.getOpenFileName(self, "Load environment", str(CONFIGS / "environments"), "Environment (*.json)")[0]
        if not p: return
        spec = json.loads(Path(p).read_text()); self.commit_env(spec, f"load environment {Path(p).name}")
        try: self.engine.cfg.environment = str(Path(p).resolve().relative_to(SIM)).replace("\\", "/")
        except ValueError: self.engine.cfg.environment = str(p)
        self.env_dirty = False

    # ------------------------------------------------------------------ model link (external model sessions)
    @property
    def link_needs(self):
        return self.link.needs() if getattr(self, "link", None) else {}

    def link_sensors(self):
        c = self.engine.cfg
        return {"radars": [r.name for r in c.radars],
                "optical": {"rgb": "camera_rgb", **{k: k for k in ("depth", "thermal") if getattr(c, k).enabled}}}

    @QtCore.Slot(str, str, object)
    def on_link_event(self, ev, sid, d):
        if ev == "hello":
            self.sessions[sid] = d; self.model_hist.setdefault(sid, [])
            self.sess_combo.blockSignals(True)
            if self.sess_combo.findData("") >= 0: self.sess_combo.removeItem(self.sess_combo.findData(""))
            tag = "attached" if sid in self.attached else f"remote"
            self.sess_combo.addItem(f"{d.get('name')} ({d.get('framework')}, {tag}, {sid})", sid); self.sess_combo.blockSignals(False)
            self.sess_combo.setCurrentIndex(self.sess_combo.findData(sid)); self._show_session(); self.dock_models.raise_()
            if self.zmq is None: self.run.zmq.setChecked(True)            # samples go out on the data port
            if self.samples_bridge is None and any(b["kind"] != "rd32" for b in d.get("inputs", [])):
                self.samples_bridge = self._new_bridge("samples"); self.samples_bridge.frame.connect(self.on_sample_frame)
            self.log(f"model session '{d.get('name')}' [{sid}] connected: {d.get('framework')} on {d.get('device')}, "
                     f"trigger {d.get('trigger')}, inputs {[(b['kind'], b['source']) for b in d.get('inputs', [])]}, labels {d.get('labels')}")
        elif ev == "result":
            p = np.asarray(d["probs"], np.float32)
            if sid in self.sessions: self.sessions[sid]["infer_ms"] = d.get("infer_ms")
            self.model_hist.setdefault(sid, []).append((d["t"], p, d.get("labels"), d.get("gt")))
            if sid == self.sess_combo.currentData():
                for l, x in zip(d.get("labels", []), p):
                    if l in self.sess_bars: self.sess_bars[l].setValue(int(100 * x))
                self.sess_info.setText(f"t={d['t']:.1f}s  GT {d.get('gt')} -> {d.get('pred')} ({p.max():.2f})\n"
                                       f"inference {d.get('infer_ms', 0):.0f} ms in the session  |  {len(self.model_hist[sid])} outputs")
            if self.zmq: self.zmq.publish(f"model/{sid}", {"t": d["t"], "labels": d.get("labels"), "gt": d.get("gt")}, {"probs": p})
        elif ev == "gone":
            self.log(f"model session [{sid}] disconnected ({d.get('reason')})"); self.sessions.pop(sid, None)
            a = self.attached.get(sid)
            if a and a["proc"].poll() is not None: self.attached.pop(sid, None)
            i = self.sess_combo.findData(sid)
            if i >= 0: self.sess_combo.removeItem(i)
            if self.sess_combo.count() == 0: self.sess_combo.addItem("no session connected", "")
            self._show_session()
        elif ev in ("reject", "error"):
            self.log(f"model link: {d.get('name', '')} {ev}: {d.get('reason')}")

    def _show_session(self):
        sid = self.sess_combo.currentData() or ""; d = self.sessions.get(sid)
        for bar in self.sess_bars.values(): bar.deleteLater()
        self.sess_bars = {}
        if not d:
            self.sess_group.setTitle("Model sessions (external)")
            self.sess_info.setText("models run outside the simulator: Launch, or\npython model_session.py [--config ...]"); return
        self.sess_group.setTitle(f"Model session: {d.get('name')}")
        for l in d.get("labels", []):
            bar = QtWidgets.QProgressBar(); bar.setRange(0, 100); bar.setFormat(f"{l}  %p%"); self.sess_bars_l.addWidget(bar); self.sess_bars[l] = bar
        self.sess_info.setText(f"{d.get('framework')} on {d.get('device')}, window {d.get('window')} x {d.get('trigger')} frames\n"
                               f"waiting for the first output (window fills first)")

    def make_sample(self, name, o):
        """Trigger radar frame -> one synchronized sample for the sessions: radar maps now, optical frames rendered at
        exactly this t by the samples process; published as soon as every product for this t is there."""
        needs = self.link_needs.get(name, [])
        if o.get("rd32") is None or not needs: return
        arrs = {}
        for k, s in needs:
            if k == "rd32":
                src = o if s == name else self.last_frames.get(s)
                if src is None or src.get("rd32") is None: return
                arrs[f"rd32@{s}"] = np.asarray(src["rd32"], np.float32)
        missing = {f"{k}@{s}" for k, s in needs if k != "rd32"}
        if missing and (self.samples_bridge is None or not self.samples_bridge.ready): return      # render process starting
        key = (name, round(o["t"], 6))
        self._pending_samples[key] = {"arrs": arrs, "missing": missing, "hdr": {"t": o["t"], "gt": o.get("label"), "epoch": self.epoch,
                                                                                 "trigger": name}, "wall": time.time()}
        if missing:
            for tag in missing:                                          # unique tag per time: every request is rendered, in order
                self.samples_bridge.request(f"{tag}#{o['t']:.6f}", tag.split("@")[0], o["t"])
        self._flush_samples()

    @QtCore.Slot(str, str, float, object, float, object)
    def on_sample_frame(self, tag, kind, t, img, ms, verts):
        tag = tag.split("#")[0]
        for (trig, tt), p in self._pending_samples.items():
            if abs(tt - t) < 1e-6 and tag in p["missing"]: p["arrs"][tag] = img; p["missing"].discard(tag)
        self._flush_samples()

    def _flush_samples(self):
        now = time.time()
        for key in sorted(self._pending_samples, key=lambda k: k[1]):
            p = self._pending_samples[key]
            if not p["missing"]:
                if self.zmq: self.zmq.publish(f"sample/{key[0]}", p["hdr"], p["arrs"]); self.samples_sent += 1
                del self._pending_samples[key]
            elif now - p["wall"] > 3.0:
                del self._pending_samples[key]; self.samples_dropped += 1

    def attach_model(self, config=None, headless=False, log=None, extra=None):
        """Run > Attach model: start a model session process for this model config and attach it to the simulator.
        The model still runs in its own process (own window unless headless); Detach closes it again.
        Remote sessions (another machine / started by hand) attach themselves over the model link the same way."""
        import subprocess, uuid
        from discosim.core import features
        if not features.has("models"):                                 # trimmed / gesture / multimodal builds: no model attachment
            self.log(features.why_not("models")); self.status.setText("model attachment is not in this build"); return None
        cfg = resolve(config or self.engine.cfg.model_config); sid = "a" + uuid.uuid4().hex[:7]
        cmd = [sys.executable, str(SIM / "model_session.py"), "--config", str(cfg), "--port", str(self.run.port.value()),
               "--session", sid, *(["--headless"] if headless else []), *(extra or [])]
        out = open(log, "w") if log else subprocess.DEVNULL
        proc = subprocess.Popen(cmd, cwd=str(SIM), stdout=out, stderr=subprocess.STDOUT)
        self.attached[sid] = {"proc": proc, "config": str(cfg), "headless": headless}
        self.log(f"attach model [{sid}] {cfg.name}{' (headless)' if headless else ''}: loading in its own process (pid {proc.pid})")
        return sid

    def attach_model_dialog(self, headless=False):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Attach model: model config", str(CONFIGS), "Model config (*.yaml *.yml)")
        if p: self.attach_model(p, headless=headless)

    def detach_model(self, sid):
        if not sid: self.status.setText("no model selected"); return
        a = self.attached.get(sid)
        if self.link.detach(sid):
            self.log(f"detach model [{sid}]: asked the session to close")
        elif a:
            self.log(f"detach model [{sid}]: not connected yet, stopping its process")
        if a:                                                            # make sure the process we started ends
            QtCore.QTimer.singleShot(4000, lambda p=a["proc"]: p.poll() is None and p.terminate())
            self.attached.pop(sid, None)

    def launch_model_session(self, extra=None, log=None):                # compatibility (old self-test / scripts)
        return self.attached[self.attach_model(headless="--headless" in (extra or []), log=log,
                                               extra=[x for x in (extra or []) if x != "--headless"])]["proc"]

    # ------------------------------------------------------------------ debug / stats
    def toggle_debug(self, on):
        self.view.debug = on
        if not on: self.view.set_debug(None, None)
        self.log(f"scatterer / ray overlay {'on' if on else 'off'} (fast model: direct paths + first-order multipath when enabled)")

    def stats(self):
        now = time.time(); dt = now - self._stats_t; self._stats_t = now; lines = []
        for r in self.engine.cfg.radars:
            n = self.worker.count.get(r.name, 0); fps = (n - self._last_count.get(r.name, 0)) / dt; self._last_count[r.name] = n
            o = self.last_frames.get(r.name, {})
            lines.append(f"{r.name}: {fps:5.1f}/{r.frame_rate_hz:g} Hz  drops {self.worker.drops.get(r.name, 0):4d}  "
                         f"compute {o.get('compute_ms', 0):5.1f} ms  lag {1e3 * o.get('lag_s', 0):6.1f} ms  scat {o.get('n_scatterers', 0)}")
        self.cam_fps = self.cam_frames / dt
        lines.append(f"camera monitor: {self.cam_fps:5.1f} fps ({self.cam_mode.currentText()}, render {self.cam_ms:.0f} ms in process, "
                     f"skipped {self.cam_bridge.skipped})   "
                     + (f"zmq sent {self.zmq.sent} dropped {self.zmq.dropped}" if self.zmq else "zmq off") + f"   playing {self.playing}")
        lines.append(f"radar process {self.worker.ms:.0f} ms/batch   3D view <= {self.VIEW_HZ:g} Hz   diagnostics draw {self.diag.draw_ms:.0f} ms   "
                     f"model sessions {len(self.sessions)}, samples sent {self.samples_sent} dropped {self.samples_dropped}")
        self.cam_frames = 0; self.stats_lbl.setText("\n".join(lines))
        if self.playing and self.vis_log_chk.isChecked(): self.check_sensors(log=True)   # logs only when a sensor's view changes
        if self.playing and any(self.worker.drops.values()) and self.worker.drops != getattr(self, "_drops_logged", None):
            self._drops_logged = dict(self.worker.drops); self.log("frame drops: " + str(self.worker.drops))

    def toggle_zmq(self, on):
        if on and self.zmq is None:
            self.zmq = ZmqWorker(self.run.port.value()); self.zmq.status.connect(self.log); self.zmq.start()
        elif not on and self.zmq is not None:
            self.zmq.stop(); self.log(f"ZeroMQ stopped ({self.zmq.sent} messages sent)"); self.zmq = None

    # ------------------------------------------------------------------ record / export / config
    def _out_dir(self):
        return (resolve(self.engine.cfg.out_root) / self.run.label.text().strip()).resolve()

    def _next_index(self, out):
        i = 0
        while (out / "meta" / f"{i:02d}.json").exists(): i += 1
        return i

    def record_fast(self):
        if self.drive is not None: self.stop_drive(keep=True)                 # record the drive so far, not the open-ended live window
        self.pause()
        out = self._out_dir(); idx = self._next_index(out)
        mods = [k for k, c in self.run.cam.items() if c.isChecked() and (k == "rgb" or getattr(self.engine.cfg, k).enabled)]
        def prog(i, n):
            if i % 10 == 0 or i == n: self.status.setText(f"recording {i}/{n} events..."); QtWidgets.QApplication.processEvents()
        t0 = time.time()
        with self.lock:
            out, stem = self.engine.record(out, idx, label=out.name, camera=bool(mods), modalities=mods, progress=prog, hdf5=self.run.h5.isChecked())
        msg = f"recorded {self.engine.duration:.1f} s ({', '.join(mods) or 'radar only'}) in {time.time() - t0:.1f} s -> {out} #{stem}"
        self.status.setText(msg); self.log(msg); self.refresh_pose(force=True)

    # ---- session recording (toolbar REC / Record box): what was played or driven, with everything about it
    def toggle_session_record(self, on=None):
        rec = getattr(self, "_rec", None); on = (rec is None) if on is None else bool(on)
        if on and rec is None:
            self._rec = {"t0": float(self.sim_t), "wall": time.time()}
            if self.loop_chk.isChecked(): self.loop_chk.setChecked(False); self.log("recording: loop switched off")
            if not self.playing: self.toggle_play()
            self._rec_timer = getattr(self, "_rec_timer", None)
            if self._rec_timer is None:
                self._rec_timer = QtCore.QTimer(self); self._rec_timer.setInterval(250); self._rec_timer.timeout.connect(self._rec_tick)
            self._rec_timer.start(); self._rec_tick()
            self.log(f"recording from t = {self.sim_t:.2f} s - play / drive, then press REC again to stop and write")
        elif not on and rec is not None:
            self._rec = None; self._rec_timer.stop(); self.viewbar.sync_rec(False); self.run.rec_btn.setChecked(False)
            self.run.rec_btn.setText("\u25cf  Start recording")
            t0, t1 = rec["t0"], float(self.sim_t); self.pause()
            if t1 - t0 < 0.3: self.log(f"recording too short ({t1 - t0:.2f} s of sim time) - nothing written"); return
            self._write_session(t0, t1, rec)
        else:
            self.viewbar.sync_rec(self._rec is not None); self.run.rec_btn.setChecked(self._rec is not None)

    def _rec_tick(self):
        if self._rec is None: return
        d = max(0.0, self.sim_t - self._rec["t0"]); txt = f"\u25cf REC {int(d // 60):02d}:{d % 60:04.1f}"
        self.viewbar.sync_rec(True, txt); self.run.rec_btn.setChecked(True); self.run.rec_btn.setText(f"\u25a0  Stop recording ({d:.1f} s)")

    def _write_session(self, t0, t1, rec):
        from discosim.io.session import write_session
        label = self.run.label.text().strip() or "session"
        out = SIM / "outputs" / "recordings" / f"{label}_{time.strftime('%Y%m%d_%H%M%S')}"
        mods = [k for k, c in self.run.cam.items() if c.isChecked() and (k == "rgb" or getattr(self.engine.cfg, k).enabled)]
        def prog(i, n):
            if i % 10 == 0 or i == n: self.status.setText(f"writing recording: {i}/{n} sensor frames..."); QtWidgets.QApplication.processEvents()
        w0 = time.time()
        try:
            with self.lock:
                out, stem = self.engine.record(out, 0, duration=t1 - t0, start=t0, label=label, camera=bool(mods), modalities=mods,
                                               progress=prog, hdf5=self.run.h5.isChecked())
                self.status.setText("writing recording: session files..."); QtWidgets.QApplication.processEvents()
                write_session(out, self.engine, t0, t1, {"label": label, "modalities": mods, "wall_clock_recording_s": round(time.time() - rec["wall"], 2),
                                                         "drive": getattr(self.engine.source, "cmds", None) is not None, "gui": self.gui_state()})
        except Exception as ex:
            import traceback; self.log(f"recording failed: {ex}\n{traceback.format_exc()}"); self.status.setText(f"recording failed: {ex}"); return
        self._last_rec = out
        msg = f"recorded {t1 - t0:.1f} s (t = {t0:.1f}-{t1:.1f}; radar{', ' + ', '.join(mods) if mods else ''}, session files) in {time.time() - w0:.1f} s -> {out}"
        self.status.setText(msg); self.log(msg); self.refresh_pose(force=True)

    def open_recordings(self):
        d = getattr(self, "_last_rec", None) or (SIM / "outputs" / "recordings"); d = Path(d); d.mkdir(parents=True, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(d)))

    def export_sionna(self):
        if self.sionna_proc is not None: self.log("Sionna export already running"); return
        if getattr(self.engine.source, "cmds", None) is not None:
            self.log("Sionna export replays scenarios only (not a keyboard drive yet): use Record (fast radar + cameras)"); return
        out = self._out_dir().parent / (self._out_dir().name + "_sionna"); idx = self._next_index(out)
        with self.lock: self.sionna_proc = self.engine.export_sionna(out, idx, label=out.name, wait=False)
        self.sionna_job = (out, idx, time.time()); self.log(f"Sionna RT export started -> {out} #{idx:02d}")

    def poll_sionna(self):
        if self.sionna_proc.poll() is None: return
        out, idx, t0 = self.sionna_job; rc = self.sionna_proc.returncode; self.sionna_proc = None
        if rc != 0: self.log(f"Sionna export failed (outputs/_scratch/sionna_{out.name}_{idx:02d}.log)"); return
        import subprocess
        png = INSPECT / f"app_{out.name}_{idx:02d}.png"
        subprocess.run([sys.executable, "-m", "discosim.sionna.plot_result", "--out-dir", str(out), "--index", str(idx),
                        "--scene", self.engine.sionna_scene_dir(), "--png", str(png)], cwd=str(SIM))
        self.log(f"Sionna export done in {time.time() - t0:.0f} s -> {out} #{idx:02d}")
        if png.exists():
            dlg = QtWidgets.QDialog(self); dlg.setWindowTitle("Sionna RT result"); v = QtWidgets.QVBoxLayout(dlg)
            l = QtWidgets.QLabel(); l.setPixmap(QtGui.QPixmap(str(png)).scaledToWidth(1400, QtCore.Qt.SmoothTransformation)); v.addWidget(l); dlg.show()

    def gui_state(self):
        cam = self.view.p.camera_position
        return {"view_camera": [list(map(float, x)) for x in cam], "monitor": self.cam_mode.currentText(), "loop": self.loop_chk.isChecked(),
                "monitor_radars": None if self.mon_radars is None else sorted(self.mon_radars),
                "monitors_detached": self.dock_mon.isFloating(), "view_hz": self.view_hz.value(),
                "zmq_port": self.run.port.value(), "overlay": self.dbg_chk.isChecked(), "skeleton": self.gt_chk.isChecked(),
                "log_visibility": self.vis_log_chk.isChecked(),
                "record": {"label": self.run.label.text(), "modalities": [k for k, c in self.run.cam.items() if c.isChecked()],
                           "hdf5": self.run.h5.isChecked(), "out_dir": str(self._out_dir())}}

    def apply_gui_state(self, g):
        if not g: return
        if "view_camera" in g: self.view.set_cam(g["view_camera"][0], g["view_camera"][1])   # levelled: saved views may be rolled
        if "monitor" in g: self.cam_mode.setCurrentText(g["monitor"])
        if g.get("monitor_radars"): self.set_mon_radars(g["monitor_radars"])
        if "monitors_detached" in g: self.act_detach.setChecked(bool(g["monitors_detached"]))
        if "view_hz" in g: self.view_hz.setValue(int(g["view_hz"]))
        self.loop_chk.setChecked(g.get("loop", False)); (None if hasattr(self, "link") else self.run.port.setValue(int(g.get("zmq_port", 5556))))
        self.dbg_chk.setChecked(g.get("overlay", False)); self.gt_chk.setChecked(g.get("skeleton", False))
        self.vis_log_chk.setChecked(bool(g.get("log_visibility", False)))
        rec = g.get("record") or {}                                         # Record tab: label / folder, modalities, HDF5
        if "label" in rec: self.run.label.setText(rec["label"])
        if "modalities" in rec:
            for k, c in self.run.cam.items(): c.setChecked(k in rec["modalities"])
        if "hdf5" in rec: self.run.h5.setChecked(bool(rec["hdf5"]))

    def current_config(self):
        cfg = copy.deepcopy(self.engine.cfg)
        cfg.scenario = {"start": copy.deepcopy(self.start), "steps": copy.deepcopy(self.steps)}; cfg.gui = self.gui_state()
        sc = getattr(self, "_spec_cache", None)
        if sc: cfg.scenario["planned"] = {"start": sc["start"], "steps": sc["steps"],              # path actually walked (for reference;
                                          "note": "derived from steps + environment by the path planner; not read on load"}
        cfg.models = [str(Path(a["config"]).resolve().relative_to(SIM)) if Path(a["config"]).resolve().is_relative_to(SIM) else a["config"]
                      for a in self.attached.values()]
        return cfg

    CFG_FILTER = "Simulation config (*.yaml *.yml *.json)"

    def save_config(self, path=None):
        """Everything needed to reproduce the session: sensors (incl. depth / thermal enabled, poses, radar settings), sensor
        timing, environment (an edited scene is saved next to the config), scenario (START, steps, planned path), devices,
        output folder, attached models, GUI state."""
        p = path or QtWidgets.QFileDialog.getSaveFileName(self, "Save config", str(CONFIGS), self.CFG_FILTER)[0]
        if p:
            Path(p).parent.mkdir(parents=True, exist_ok=True)
            if self.env_dirty:                                           # edited scene goes next to the config
                self.save_environment(CONFIGS / "environments" / f"{Path(p).stem}_env.json")
            cfg = self.current_config(); cfg.save(p)
            c = cfg
            self.log(f"saved config {p}: environment {c.environment}; radars {[r.name for r in c.radars]}; camera_rgb + "
                     f"depth {'on' if c.depth.enabled else 'off'} + thermal {'on' if c.thermal.enabled else 'off'}; "
                     f"{len(self.steps)} steps (START {self.start['pos']}); timing "
                     f"{'global sync' if (c.timing or {}).get('global_sync') else 'own clocks'} / {(c.timing or {}).get('profile', 'ideal')}"
                     f"{', ' + str(len((c.timing or {}).get('sensors') or {})) + ' sensor clocks set' if (c.timing or {}).get('sensors') else ''}; GUI state")
        return p

    # ------------------------------------------------------------------ character (core/characters.py registry)
    def _fill_character_menu(self):
        m = self.char_menu; m.clear()
        m.addAction("Drive the character (F in the 3D view)" if self.drive is None else "Stop driving (F / Esc)", self.toggle_drive)
        if self.drive is not None:
            m.addAction(f"Drive camera: {self.drive_cam} (V cycles first person / third person / free)", self.cycle_drive_cam)
            am = m.addMenu("Action (keys 1-7, E)")
            am.addAction("Sit / stand up (E)", self.drive_sit_or_stand)
            for i, (key, lab) in enumerate((("wave", "Wave"), ("drink", "Drink"), ("pick_up", "Pick up"), ("point", "Point"),
                                            ("exercise", "Exercise"), ("fall", "Fall"), ("sit_floor", "Sit on the floor"))):
                am.addAction(f"{lab} ({i + 1})", lambda k=key: self.drive_action(k))
        im = dict(self.engine.cfg.idle_motion or {}); on = bool(im.get("enabled", True)); sc = float(im.get("scale", 1.0))
        a = m.addAction("Natural idle motion (breathing, sway, weight shifts, looking around)"); a.setCheckable(True); a.setChecked(on)
        a.toggled.connect(lambda v: self.set_idle_motion(enabled=v))
        sm = m.addMenu(f"Idle motion strength: {sc:g}x")
        for v in (0.5, 1.0, 1.5, 2.0, 3.0):
            b = sm.addAction(f"{v:g}x" + ("  (default)" if v == 1.0 else "")); b.setCheckable(True); b.setChecked(abs(v - sc) < 1e-6)
            b.triggered.connect(lambda _=False, v=v: self.set_idle_motion(scale=v))
        m.addSeparator()
        m.addAction("Save drive as...", self.save_drive).setEnabled(getattr(self.engine.source, "cmds", None) is not None)
        m.addAction("Load drive...", self.load_drive)
        m.addAction("Import character (Rocketbox folder or rigged / scanned model)...", self.import_character)
        self._character_actions(m)

    def _character_actions(self, m):
        from discosim.avatar import characters
        grp = QtGui.QActionGroup(m); grp.setExclusive(True)
        cur = characters.name_of(self.engine.cfg.character_glb)
        groups = [("Rocketbox (MIT)", lambda c: c["kind"] == "rocketbox"), ("Other", lambda c: c["kind"] != "rocketbox")]
        chars = characters.available()
        for title, pick in groups:
            sel = [c for c in chars if pick(c)]
            if not sel: continue
            m.addSection(title)
            for c in sel:
                a = m.addAction(f"{c['name']}  ({c['height_m']:.2f} m)"); a.setCheckable(True); a.setChecked(c["name"] == cur)
                a.setToolTip(c["credit"]); grp.addAction(a)
                a.triggered.connect(lambda _=False, n=c["name"]: self.set_character(n))
        m.addSeparator()
        m.addAction(f"Height: {self.engine.cfg.character_height_m:.2f} m ...", self._character_height_dialog)

    # ------------------------------------------------------------------ import a character (runs the converter in the background)
    def import_character(self):
        from discosim.avatar import rocketbox
        box = QtWidgets.QMessageBox(self); box.setWindowTitle("Import character")
        box.setText("Rocketbox avatar (folder with Export/*.fbx, keeps its own rig: recommended)\n"
                    "or a static model / scan (GLB, auto-rigged: clothing may deform)?")
        rb = box.addButton("Rocketbox folder...", QtWidgets.QMessageBox.AcceptRole)
        sc = box.addButton("Model / scan file...", QtWidgets.QMessageBox.AcceptRole); box.addButton(QtWidgets.QMessageBox.Cancel)
        box.exec(); b = box.clickedButton()
        if b is rb:
            d = QtWidgets.QFileDialog.getExistingDirectory(self, "Rocketbox avatar folder (one avatar, or Assets/Avatars for several)")
            if not d: return
            fs = rocketbox.find_avatars(d)
            if not fs: self.log(f"import: no Rocketbox avatar (Export/*.fbx) under {d}"); return
            if len(fs) > 1 and QtWidgets.QMessageBox.question(self, "Import character", f"{len(fs)} avatars under this folder: convert all (~0.5 MB each)?") != QtWidgets.QMessageBox.Yes:
                return
            args = ["-m", "discosim.avatar.rocketbox", d] + (["--all"] if len(fs) > 1 else [])
            new = rocketbox.default_name(fs[0]) if len(fs) == 1 else None
        elif b is sc:
            f = QtWidgets.QFileDialog.getOpenFileName(self, "Static human model (GLB)", "", "glTF binary (*.glb)")[0]
            if not f: return
            name, ok = QtWidgets.QInputDialog.getText(self, "Import character", "character name", text=Path(f).stem.lower().replace(" ", "_"))
            if not ok or not name: return
            args = ["-m", "discosim.avatar.autorig", f, "--out", str(SIM / "assets" / "characters" / name / "rig.npz")]; new = name
        else: return
        p = QtCore.QProcess(self); p.setWorkingDirectory(str(SIM)); p.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        p.readyReadStandardOutput.connect(lambda: [self.log("import: " + l) for l in bytes(p.readAllStandardOutput()).decode(errors="replace").splitlines() if l.strip()])
        def done(code, _st):
            self.log(f"import finished (exit {code})" + (f"; switching to {new}" if code == 0 and new else ""))
            if code == 0 and new: self.set_character(new)
            self._refresh_character_combo()
        p.finished.connect(done); self._import_proc = p
        self.log("import: " + " ".join(args[1:])); p.start(sys.executable, args)

    # ------------------------------------------------------------------ drive mode (avatar/teleop.py): keyboard control + POV
    DRIVE_V = {"walk": 1.25, "run": 2.6, "back": -0.7}; DRIVE_TURN = 1.8          # m/s, rad/s

    def toggle_drive(self):
        self.stop_drive() if self.drive is not None else self.start_drive()

    def start_drive(self):
        from discosim.scenarios.random_walk import Planner
        self.pause()
        with self.lock:
            R, p = self.engine.avatar.pose_source(self.engine.source, self.sim_t); av = self.engine.avatar; i = av.index["Hips"]
            fwd = R[i] @ av.R_rest[i].T @ av.F0[:, 0]; xy = p[i][:2].copy()
            self.drive = self.engine.start_drive(xy, math.atan2(fwd[1], fwd[0]), 0.0)
        self._drive_planner = Planner(self.engine.env, margin=0.22)
        for pr in self.procs(): pr.control("drive", self.drive.to_dict())
        self.sim_t = 0.0; self.resync(0.0); self.loop_chk.setChecked(False)
        if getattr(self, "_drive_timer", None) is None:
            self._drive_timer = QtCore.QTimer(self); self._drive_timer.setInterval(33); self._drive_timer.timeout.connect(self._drive_tick)
        self._drive_timer.start()
        self._drive_saved_cam = self.view.p.camera_position
        from discosim.avatar.teleop import seats
        from discosim.scenarios.random_walk import obstacles
        self._seats = seats(self.engine.env); self._zones = ia.zones(self.engine.env, self._seats); self._goto = None
        self._cam_obs = [(n, np.asarray(c[:2], float), np.asarray(sz[:2], float) / 2 + 0.05, math.radians(yaw))
                         for n, c, sz, yaw, mat in self.engine.env.occluders() if sz[2] > 1.5]
        self._dcam = {"aim": float(self.drive.state(0.0)[2]), "pitch": 0.32, "dist": 2.4, "pos": None, "foc": None, "t": None}
        self._hud_txt = None; self._tick_t = time.perf_counter()
        self.toggle_play(); self.view.widget.setFocus()
        self.log("DRIVE: W / Up forward, S / Down back, A D / Left Right turn, Shift run; E sit on the nearest chair / couch (E again: "
                 "stand up); 1 wave 2 drink 3 pick up 4 point 5 exercise 6 fall 7 sit on the floor (E / W: get up); V camera (third "
                 "person: drag = orbit, wheel = distance; first person: drag = look; free); F or Esc stop. "
                 f"{len(self._seats)} seats, {len(self._zones) - len(self._seats)} tables / shelves in this room: their zones show when "
                 "near - E or click the label (walks there first), Tab = action menu"
                 + ", G = hand gestures (fist, point, victory, thumb up, push, swipe ...), action pad: toolbar 'Actions'"
                 + ". Radars and cameras see the driven body (tick 'live' for radar while playing).")
        self.viewbar.sync_drive()

    def stop_drive(self, keep=True):
        """keep=True: the drive stays the motion (timeline / Record replay it, duration = the drive); else back to the scenario."""
        if self.drive is None: return
        self._drive_timer.stop(); self.pause(); self.view.p.actors["avatar"].SetVisibility(True)
        self.view.p.remove_actor("drive_hud"); self._hud_txt = None; self._goto = None; self.view.set_zones([])
        tp = self.drive; self.drive = None; self.viewbar.sync_drive(); self.gesture_panel.set_driving(False); self._pad_status = None
        if keep:
            with self.lock: tp.freeze(self.sim_t)
            for pr in self.procs(): pr.control("drive", tp.to_dict())
            self.log(f"drive stopped: {tp.duration:.1f} s kept as the motion ({', '.join(sorted({l['label'] for l in tp.labels()}))}); "
                     "Record now records it; editing the scenario returns to the scenario")
            self.sim_t = min(self.sim_t, tp.duration); self.resync(self.sim_t)
        else:
            self.update_scenario()
        if getattr(self, "_drive_saved_cam", None) is not None: self.view.p.camera_position = self._drive_saved_cam
        self.refresh_pose(force=True)

    def save_drive(self, path=None):
        src = self.engine.source
        if getattr(src, "cmds", None) is None: self.log("no drive to save (drive the character first: F)"); return
        p = path or QtWidgets.QFileDialog.getSaveFileName(self, "Save drive", str(CONFIGS / "drives" / "drive.json"), "Drive (*.json)")[0]
        if not p: return
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        d = src.to_dict(); d.pop("ground", None); d.update(character=self.engine.cfg.character_glb, environment=self.engine.cfg.environment)
        if self.drive is not None: d["live"] = False; d["duration"] = self.sim_t + 1.0
        Path(p).write_text(json.dumps(d, indent=1)); self.log(f"drive saved: {p} ({len(d['commands'])} commands, {d['duration']:.1f} s)")

    def load_drive(self, path=None):
        """Replay a saved drive (on the current character; positions are in room coordinates)."""
        p = path or QtWidgets.QFileDialog.getOpenFileName(self, "Load drive", str(CONFIGS / "drives"), "Drive (*.json)")[0]
        if not p: return
        if self.drive is not None: self.stop_drive(keep=False)
        d = json.loads(Path(p).read_text()); d["live"] = False; d["ground"] = {}; d["hip_h"] = self.engine.avatar.hips_h
        self.pause()
        with self.lock: tp = self.engine.set_drive(d)
        for pr in self.procs(): pr.control("drive", tp.to_dict())
        self.sim_t = 0.0; self.resync(0.0); self.refresh_pose(force=True)
        self.log(f"drive loaded: {Path(p).name} ({tp.duration:.1f} s; recorded on {Path(str(d.get('character', '?'))).parent.name or d.get('character')}); Play / Record use it")

    def cycle_drive_cam(self):
        order = ["third", "first", "free"]; self.drive_cam = order[(order.index(self.drive_cam) + 1) % 3]
        if hasattr(self, "_dcam"): self._dcam.update(pitch=0.32, pos=None)
        self.view.p.actors["avatar"].SetVisibility(self.drive_cam != "first"); self.log(f"drive camera: {self.drive_cam}")
        if self.drive is not None: self._drive_hud(); self.refresh_pose(force=True)

    def _drive_tick(self):
        if self.drive is None: return
        g = self.gestures if (self.gestures is not None and self.gestures.running) else None
        if g is not None:
            for ev in g.pop_events(): self._gesture_cmd(self.gesture_cfg["map"].get(ev, "none"), ev)
        self._drive_hud()
        if self.drive is None or not self.playing: return
        K = self.events.keys; Qt = QtCore.Qt
        tp = self.drive
        if tp.busy(self.sim_t):                                           # an action plays / is held: no steering
            if tp.held(self.sim_t) is not None and (Qt.Key_W in K or Qt.Key_Up in K): self.drive_sit_or_stand()
            return
        run = bool(QtWidgets.QApplication.keyboardModifiers() & Qt.ShiftModifier)
        fwd = (Qt.Key_W in K or Qt.Key_Up in K) - (Qt.Key_S in K or Qt.Key_Down in K)
        turn = (Qt.Key_A in K or Qt.Key_Left in K) - (Qt.Key_D in K or Qt.Key_Right in K)
        now = time.perf_counter(); dt = min(0.1, now - getattr(self, "_tick_t", now)); self._tick_t = now
        gturn = 0.0
        if g is not None:                                                     # webcam: point = walk, finger tilt = turn
            st, _ = g.snapshot()
            if self.gesture_cfg["map"].get(st["stable"]) == "walk":
                fwd = max(fwd, 1); gturn = -float(st["px"]) * float(self.gesture_cfg.get("turn_gain", 1.6))
                if abs(gturn) < 0.25: gturn = 0.0
        d = self._dcam
        if self._goto is not None and (fwd or turn):
            self._goto = None; self.log("drive: walk-to cancelled")
        if self._goto is not None:                                            # click-to-go: follow the route, then act
            with self.lock:
                x, y, h, *_ = tp.state(self.sim_t); v, w, done = self._goto.step(x, y, h, dt)
            d["aim"] = float(h)
            if done or self._goto.stuck:
                gt = self._goto; self._goto = None
                if done: self._zone_act(gt.zone, gt.action)
                else: self.log(f"drive: could not reach {gt.zone['name']}")
                v = w = 0.0
                if done: return
            with self.lock:
                if v:
                    ahead = np.array([x, y]) + 0.4 * np.array([math.cos(h), math.sin(h)])
                    if not self._drive_planner.is_free(ahead): v = 0.0
                cmd = tp.steer(self.sim_t, v, w, dt=max(dt, 0.01), accel=3.0, turn_accel=12.0)
            if cmd is not None:
                for pr in self.procs(): pr.control("drive_cmd", cmd)
            return
        d["aim"] += (turn + gturn) * self.DRIVE_TURN * dt                    # A / D turn the aim (the mouse drags it too)
        v = self.DRIVE_V["run" if run else "walk"] if fwd > 0 else self.DRIVE_V["back"] if fwd < 0 else 0.0
        h_now = tp.state(self.sim_t)[2]; dpsi = (d["aim"] - h_now + math.pi) % (2 * math.pi) - math.pi
        # the body turns towards where the camera / mouse points: while moving, or on the spot when it looks well away
        w = float(np.clip(3.0 * dpsi, -2.5, 2.5)) if (fwd != 0 or abs(dpsi) > 0.6) else 0.0
        tp = self.drive
        with self.lock:
            x, y, h, *_ = tp.state(self.sim_t)
            if v:                                                             # stop before walls / furniture / off the floor
                ahead = np.array([x, y]) + np.sign(v) * 0.45 * np.array([math.cos(h), math.sin(h)])
                if not self._drive_planner.is_free(ahead): v = 0.0
            cmd = tp.steer(self.sim_t, v, w, dt=max(dt, 0.01), accel=3.0, turn_accel=12.0)
        if cmd is not None:
            for pr in self.procs(): pr.control("drive_cmd", cmd)

    def drive_orbit(self, dx, dy):
        """mouse drag: aim (= forward for W) and camera pitch"""
        d = self._dcam; d["aim"] -= 0.005 * dx; d["pitch"] = float(np.clip(d["pitch"] + 0.004 * dy, -0.35, 1.3))

    def drive_zoom(self, steps):
        d = self._dcam; d["dist"] = float(np.clip(d["dist"] * 0.88 ** steps, 0.7, 7.0))

    def _drive_camera(self, t):
        """Third person: behind the head at yaw / pitch / distance (drag / wheel), pulled in before walls, smoothed.
        First person: at the eyes, looking where the head looks (drag = look around)."""
        if self.drive is None or self.drive_cam == "free": return
        av = self.engine.avatar
        try:
            R, p = av.pose_source(self.engine.source, t); head = p[av.index["Head"]]
            fh = R[av.index["Hips"]] @ av.R_rest[av.index["Hips"]].T @ av.F0[:, 0]; h = math.atan2(fh[1], fh[0])
        except Exception:
            x, y, h, *_ = self.drive.state(t); head = np.array([x, y, av.p_rest[av.index["Head"]][2]])
        d = self._dcam; yaw = d["aim"]; f = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        eye = np.asarray(head, float) + [0, 0, 0.07]
        if self.drive_cam == "first":
            look = np.array([math.cos(yaw) * math.cos(d["pitch"] - 0.32), math.sin(yaw) * math.cos(d["pitch"] - 0.32), -math.sin(d["pitch"] - 0.32)])
            pos, foc = eye + 0.14 * f, eye + 0.14 * f + 2.0 * look
            d["pos"] = None
        else:
            cp = math.cos(d["pitch"]); want = eye - d["dist"] * cp * f + [0, 0, d["dist"] * math.sin(d["pitch"])]
            pos = self._cam_clear(eye, want); foc = eye + 0.6 * f - [0, 0, 0.15]
            now = time.perf_counter(); dtc = min(0.2, now - (d.get("t") or now)); d["t"] = now
            if d["pos"] is not None and np.linalg.norm(pos - d["pos"]) < 3.0:      # time-based smoothing (frame-rate independent)
                k = 1.0 - math.exp(-dtc / 0.08); pos = d["pos"] + k * (pos - d["pos"]); foc = d["foc"] + k * (foc - d["foc"])
            d["pos"], d["foc"] = pos, foc
        self.view.set_cam(pos, foc, render=False)

    def _cam_clear(self, eye, want, n=24):
        """last point on eye -> want inside the room (0.15 m off walls / ceiling) and outside tall obstacles"""
        from discosim.scenarios.random_walk import blocked
        lo, hi = map(lambda a: np.asarray(a, float), self.view.scene_bounds())
        room = self.engine.env.spec.get("room") or {}
        ztop = float(room.get("size", [0, 0, hi[2] if hi[2] > 0.5 else 2.6])[2]) - 0.15
        best = eye.copy()
        for u in np.linspace(0, 1, n)[1:]:
            q = eye + u * (want - eye)
            if (q[:2] < lo[:2] + 0.15).any() or (q[:2] > hi[:2] - 0.15).any() or q[2] > ztop or q[2] < 0.2: break
            if self._cam_obs and blocked(q[:2][None], self._cam_obs)[0]: break
            best = q
        return best

    def _drive_hud(self):
        """bottom-left help line + interaction zones (floor rings and prompt labels) around chairs, couches and tables"""
        tp = self.drive; t = self.sim_t; held = tp.held(t); busy = tp.busy(t)
        x, y, *_ = tp.state(t); items = []; near = None
        if held is not None:
            av = self.engine.avatar
            items.append({"key": "__up", "center": None, "anchor": np.array([x, y, 1.45]), "state": "hot",
                          "label": f"Stand up   [E]  [W]  [open palm]"})
            seat = f"E / W: get up ({held['label']})"
        elif busy:
            a = next((q for q in reversed(tp.acts) if q["t0"] <= t), None); seat = f"playing: {a['label'] if a else 'action'}"
        else:
            cand = []
            for i, z in enumerate(self._zones):
                sp = ia.spot(z, (x, y))
                if sp["dist"] <= ia.SHOW: cand.append((sp["dist"], i, z, sp))
            cand.sort(key=lambda c: c[0]); cand = cand[:6]
            goto_i = None if self._goto is None else next((i for _, i, z, _ in cand if z is self._goto.zone), None)
            for dist, i, z, sp in cand:
                ok = dist <= ia.reach(z); first = near is None and ok
                if first: near = (z, sp)
                act = ia.ACTION_LABEL[z["actions"][0]]
                if i == goto_i: lab, stt = f"walking to {z['name']}...   (any key cancels)", "hot"
                elif first and z["kind"] == "seat": lab, stt = f"{act}   [E]  [click]  [fist]", "hot"
                elif first: lab, stt = "Pick up [E / 3]    Drink [2]    [thumb up]", "hot"
                elif ok: lab, stt = f"{act}  -  {z['name']}", "near"
                else: lab, stt = f"{act}  -  {z['name']}   (click: walk there)", "far"
                items.append({"key": i, "center": np.r_[sp["stand"], 0.012], "r": 0.32 if z["kind"] == "seat" else 0.26,
                              "anchor": sp["anchor"], "state": stt, "label": lab})
            seat = (f"E: {ia.ACTION_LABEL[near[0]['actions'][0]].lower()} ({near[0]['name']})" if near else
                    "walk to a zone or click its label (7: sit on the floor)")
        self.view.set_zones(items)
        if getattr(self, "_pad_status", None) != seat: self._pad_status = seat; self.gesture_panel.set_driving(True, seat)
        gs = "  |  gestures on" if self.gestures is not None and self.gestures.running else ""
        txt = (f"DRIVE  [{self.drive_cam} person - V]   {seat}{gs}\nmouse drag = look / forward, W/S walk, A/D turn, Shift run | "
               f"1 wave 2 drink 3 pick up 4 point 5 exercise 6 fall 7 floor | G hand gestures | Tab: actions | F / Esc stop")
        if txt != self._hud_txt:
            self.view.p.add_text(txt, position="lower_left", font_size=9, color="black", name="drive_hud"); self._hud_txt = txt

    # ---- interaction zones / click-to-go / gestures
    def _near_zone(self, kinds=("seat", "surface"), within=None):
        """nearest zone (by the distance to its standing spot) -> (zone, spot) or None"""
        if self.drive is None: return None
        x, y, *_ = self.drive.state(self.sim_t); best = None
        for z in self._zones:
            if z["kind"] not in kinds: continue
            sp = ia.spot(z, (x, y)); lim = ia.reach(z) if within == "reach" else (within or ia.SHOW)
            if sp["dist"] <= lim and (best is None or sp["dist"] < best[1]["dist"]): best = (z, sp)
        return best

    def interact(self, z):
        """use a zone: from within reach directly, else walk there (planner route) and then use it"""
        tp = self.drive
        if tp is None or tp.busy(self.sim_t): return
        x, y, *_ = tp.state(self.sim_t); sp = ia.spot(z, (x, y))
        if sp["dist"] <= ia.reach(z): self._zone_act(z, z["actions"][0]); return
        tgt = self._drive_planner.free(sp["approach"]); a = np.array([x, y])
        try: path = self._drive_planner.route(a, tgt)
        except Exception: path = None
        path = [np.asarray(q, float) for q in (path if path is not None else [tgt]) if np.linalg.norm(np.asarray(q, float)[:2] - a) > 0.05]
        if not path or np.linalg.norm(path[-1] - tgt) > 0.05: path.append(np.asarray(tgt, float))
        self._goto = ia.Goto(path, sp["face"], z, z["actions"][0], v_walk=self.DRIVE_V["walk"])
        if not self.playing: self.toggle_play()
        self.log(f"drive: walking to {z['name']} ({sp['dist']:.1f} m) to {ia.ACTION_LABEL[z['actions'][0]].lower()}")

    def _zone_act(self, z, action):
        if z["kind"] == "seat": self.sit_on(z["seat"])
        else:
            x, y, *_ = self.drive.state(self.sim_t); self.drive_action(action, heading=ia.spot(z, (x, y))["face"])

    def _gesture_cmd(self, cmd, gesture=""):
        tp = self.drive
        if tp is None or cmd in (None, "none", "walk"): return
        held = tp.held(self.sim_t) is not None
        if gesture: self.status.setText(f"gesture: {hg.LABEL.get(gesture, gesture)} -> {cmd}")
        if cmd == "stand":
            if held: self.drive_sit_or_stand()
            elif self._goto is not None: self._goto = None; self.log("drive: stopped")
            else: self.status.setText("already standing")
        elif cmd in ("sit", "sit_stand"):
            if held: (self.drive_sit_or_stand() if cmd == "sit_stand" else None); return
            n = self._near_zone(("seat",))
            if n is None: self.log("drive: no chair / couch nearby for the sit gesture"); return
            self.interact(n[0])
        elif cmd == "interact":
            if held: self.drive_sit_or_stand(); return
            n = self._near_zone()
            if n is None: self.log("drive: no interaction zone nearby"); return
            self.interact(n[0])
        else: self.drive_action(cmd)

    def drive_menu(self, gpos=None):
        """Tab / right-click while driving: actions + nearby zones"""
        if self.drive is None: return
        m = QtWidgets.QMenu(self); held = self.drive.held(self.sim_t) is not None
        m.addSection("Interact")
        m.addAction("Stand up  (E)" if held else "Sit / use nearest  (E)", self.drive_sit_or_stand)
        x, y, *_ = self.drive.state(self.sim_t)
        for z in sorted(self._zones, key=lambda z: ia.spot(z, (x, y))["dist"])[:6]:
            d = ia.spot(z, (x, y))["dist"]
            if d > ia.SHOW: break
            m.addAction(f"{ia.ACTION_LABEL[z['actions'][0]]}: {z['name']}  ({d:.1f} m)", lambda z=z: self.interact(z))
        m.addSection("Actions")
        for i, (key, lab) in enumerate((("wave", "Wave"), ("drink", "Drink"), ("pick_up", "Pick up"), ("point", "Point"),
                                        ("exercise", "Exercise"), ("fall", "Fall"), ("sit_floor", "Sit on the floor"))):
            m.addAction(f"{lab}  ({i + 1})", lambda k=key: self.drive_action(k))
        hm = m.addMenu("Hand gestures  (G)"); self._fill_hand_menu(hm)
        m.addSection("Camera")
        m.addAction(f"Camera: {self.drive_cam}  (V)", self.cycle_drive_cam)
        m.addAction("Stop driving  (F)", self.stop_drive)
        m.exec(gpos or QtGui.QCursor.pos())

    def show_actions_panel(self, on=True):
        """toolbar 'Actions': the Actions dock (body + hand-gesture pads, control table)"""
        if on: self.dock_gest.show(); self.dock_gest.raise_()
        else: self.dock_gest.hide()
        self.viewbar.sync_gestures(on)

    def _pad_cmd(self, cmd):
        """action pad / toolbar ACTIONS buttons: same as the drive keys; starts driving first when needed"""
        if cmd == "ifx_dataset": self.open_dataset_dialog(); return             # dialog: whole data set (tools/ifx_clips)
        if cmd == "har_dataset": self.open_har_dialog(); return                 # dialog: simulated HAR set (tools/har_clips)
        if cmd.startswith("ifx:"): self.ifx_take(cmd[4:] or None); return      # not a drive action: a whole scene + take
        if cmd == "stop": self.toggle_drive(); self.viewbar.sync_drive(); return
        if self.drive is None:
            self.start_drive(); QtCore.QTimer.singleShot(250, lambda c=cmd: self._pad_cmd(c)); return
        self.view.widget.setFocus()
        if cmd == "sit_stand": self.drive_sit_or_stand()
        elif cmd == "menu": self.drive_menu()
        elif cmd == "camera": self.cycle_drive_cam()
        elif cmd in ("sit", "stand", "interact"): self._gesture_cmd(cmd, "")
        else: self.drive_action(cmd)

    def ifx_take(self, gesture=None, seed=None):
        """One calibrated take of the Infineon gesture data set, exactly as tools/ifx_clips generates it: scene ifx_meeting_room,
        radar1 / radar2 = BGT60TR13C with the calibrated preset at the sampled poses, camera on radar1, person placement,
        gesture and timing from ifx/takes.py (ifx/calibration.json), on the current character. The 3 s take becomes the
        motion (timeline, Record and the live radar use it); editing the scenario returns to the scenario."""
        import random
        from discosim.ifx import takes
        from discosim.ifx.dataset import CLASSES
        from discosim.core import registry
        from discosim.env.environment import SPECS
        from discosim.tools.ifx_clips import provenance
        if self.drive is not None: self.stop_drive(keep=False)
        self.pause()
        g = gesture or random.choice(CLASSES + ["Background"]); seed = int(seed if seed is not None else random.randrange(1_000_000))
        if Path(str(self.engine.cfg.environment)).stem != "ifx_meeting_room":
            self.commit_env(json.loads((SPECS / "ifx_meeting_room.json").read_text()), "Infineon take: ifx_meeting_room")
            self.engine.cfg.environment = "ifx_meeting_room"
        with self.lock:
            tk = takes.sample(g, seed); tk["character"] = Path(str(self.engine.cfg.character_glb)).parent.name
            src, r1, r2, cam = takes.build(tk, self.engine.avatar)
            radars = []
            for name, (pos, la) in (("radar1", r1), ("radar2", r2)):
                r = registry.make("bgt60tr13c_ifx_gesture", name=name); r.position = [float(x) for x in pos]; r.look_at = [float(x) for x in la]
                radars.append(r)
            self.engine.cfg.radars = radars
            self.engine.cfg.camera.position = [float(x) for x in cam[0]]; self.engine.cfg.camera.look_at = [float(x) for x in cam[1]]
            self._reset_cameras("camera_rgb")
            src.live = False; src.duration = 3.0
            self.engine.cfg.foot_ik = False                                   # as tools/ifx_clips (generator engines run without foot IK)
            self.engine.cfg.idle_motion = dict(tk["idle"]); self.engine.set_idle_motion(tk["idle"])   # this take's micro-motion, in every process
            self.engine.footlock = None; self.engine.set_drive(src)
        self.sensors_changed()
        for pr in self.procs(): pr.control("drive", src.to_dict())
        self.view.draw_sensors(); self.sim_t = 0.0; self.resync(0.0); self.refresh_pose(force=True)
        si = takes.stroke_interval(tk); pv = provenance()
        self.log(f"Infineon take: {g} seed {seed}, {tk['character']}, {tk['distance_m']:.2f} m at {tk['angle_deg']:+.0f} deg, radar "
                 f"{tk['radar_height_m']:.2f} m high" + (f", stroke {si[0]:.2f}-{si[1]:.2f} s" if si else "") +
                 f"; {pv['motion_source']}" + (f" (calibration {pv['calibration']['sha1']})" if pv["calibration"] else "") +
                 ". Space = play; Record saves it; the same seed in tools/ifx_clips gives the same take.")
        return tk

    def _fill_hand_menu(self, m):
        from discosim.gui.gesture_panel import HAND
        m.addSection("Hand shapes")
        for i, (cmd, txt) in enumerate(HAND):
            if i == 7: m.addSection("Radar gestures (open palm)")
            m.addAction(txt, lambda c=cmd: self._pad_cmd(c))

    def hand_menu(self, gpos=None):
        """G while driving: the hand-gesture menu"""
        m = QtWidgets.QMenu(self); self._fill_hand_menu(m); m.exec(gpos or QtGui.QCursor.pos())

    def set_gesture_control(self, on):
        """webcam hand-gesture control (control/hand_gestures.py) - not wired into the GUI in this version; kept for later"""
        return

    def drive_action(self, name, heading=None):
        tp = self.drive
        if tp is None: return
        if tp.held(self.sim_t) is not None: self.drive_sit_or_stand(); return     # any action key gets up first
        if tp.busy(self.sim_t): self.log(f"drive: {name} ignored - an action is still playing"); return
        if not self.playing: self.toggle_play()
        self._goto = None
        with self.lock: a = tp.action(self.sim_t, name) if heading is None else tp.action(self.sim_t, name, heading=heading)
        if a is None: self.log(f"drive: {name} not possible now"); return
        for pr in self.procs(): pr.control("drive_act", a)
        self.log(f"drive: {a['label']} ({a['t1'] - a['t0']:.1f} s)" + (" - E / W to get up" if a["hold"] else ""))

    def drive_sit_or_stand(self):
        """E: stand up when seated / on the floor; else use the nearest zone in reach (sit on a chair / couch, pick up at a table)"""
        tp = self.drive
        if tp is None: return
        t = self.sim_t
        if tp.held(t) is not None:
            with self.lock: a = tp.action(t, "up")
            if a is not None:
                for pr in self.procs(): pr.control("drive_act", a)
            return
        if tp.busy(t): return
        n = self._near_zone(within="reach")
        if n is None: self.log("drive: no chair / couch / table in reach - walk up to a zone or click its label (7 sits on the floor)"); return
        self._zone_act(n[0], n[0]["actions"][0])

    def sit_on(self, st):
        from discosim.avatar.teleop import seat_spot, sit_start
        tp = self.drive
        if tp is None or tp.busy(self.sim_t): return
        t = self.sim_t; x, y, *_ = tp.state(t); pt, hd, dist = seat_spot(st, (x, y))
        if not np.isfinite(dist): dist = float(np.linalg.norm(np.array([x, y]) - pt))
        if not self.playing: self.toggle_play()
        self._goto = None
        with self.lock: a = tp.action(t, "sit", pos=sit_start(tp.th, pt, hd), heading=hd, blend_in=0.6 + 0.5 * min(dist, 1.6))
        if a is None: self.log(f"drive: cannot sit on {st['name']} now"); return
        self.log(f"drive: sitting on {st['name']}")
        for pr in self.procs(): pr.control("drive_act", a)

    def set_idle_motion(self, **kw):
        """Character menu: idle micro-motion on / off, strength (engine.set_idle_motion; synced to every sensor process)"""
        cfg = dict(self.engine.cfg.idle_motion or {}); cfg.update(kw)
        with self.lock: im = self.engine.set_idle_motion(cfg)
        self.push_sensor_config(); self.refresh_pose(force=True)
        p = im.params()
        self.log(f"idle motion {'on' if im.enabled else 'off'} x{im.scale:g}: breathing {p['breath_rate_bpm']:.1f} /min "
                 f"({p['breath_spine_deg']:.2f} deg chest), heart {p['heart_rate_bpm']:.0f} /min, sway {p['sway_rms_deg']:.2f} deg RMS, "
                 f"weight shifts {p['shift_deg']:.1f} deg, looking around (avatar/idle.py)")

    def _character_height_dialog(self):
        h, ok = QtWidgets.QInputDialog.getDouble(self, "Character height", "height in m (scales the whole body)",
                                                 self.engine.cfg.character_height_m, 1.0, 2.2, 2)
        if ok: self.set_character(self.engine.cfg.character_glb, h)

    def set_character(self, name, height_m=None, rescenario=True):
        """Swap the body everywhere: engine, 3D view, every sensor process; the scenario is re-planned on the new body."""
        from discosim.avatar import characters
        t0 = time.time(); playing = getattr(self, "playing", False); self.pause()
        try:
            with self.lock:
                self.engine.set_character(name, height_m, rescenario=not self.steps)    # with steps: update_scenario re-plans once
        except Exception as ex:
            self.log(f"character switch failed ({name}): {ex}"); self.status.setText(f"character switch failed: {ex}"); return False
        c = self.engine.cfg; self._mon_verts = None
        self.view.set_avatar(self.engine.avatar)
        for p in self.procs(): p.control("character", c.character_glb, c.character_height_m, not self.steps)
        if rescenario and self.steps: self.update_scenario()
        else: self.refresh_pose(force=True)
        self.log(f"character: {characters.name_of(c.character_glb)} ({c.character_height_m:.2f} m, {len(self.engine.avatar.v_rest)} vertices) "
                 f"in {time.time() - t0:.2f} s; sensor processes switch in the background")
        self._refresh_character_combo()
        if playing: self.toggle_play()
        return True

    def _refresh_character_combo(self):
        sp = self.pages.get("scenario") if hasattr(self, "pages") else None
        if sp is not None and hasattr(sp, "char"): sp.fill_characters()

    def load_config(self, path=None):
        p = path or QtWidgets.QFileDialog.getOpenFileName(self, "Load config", str(CONFIGS), self.CFG_FILTER)[0]
        if not p: return
        cfg = SimConfig.load(p); self.pause()
        if cfg.environment and (cfg.environment != self.engine.cfg.environment or self.env_dirty):   # also drops unsaved scene edits
            from discosim.env.environment import Environment
            try:
                self.commit_env(Environment.load(cfg.environment, fetch=False).spec, f"environment from config: {cfg.environment}")
                self.engine.cfg.environment = cfg.environment; self.env_dirty = False
            except Exception as ex:
                self.log(f"WARNING environment '{cfg.environment}' of {Path(p).name} not loadable ({ex}); keeping the current scene")
        with self.lock:
            e = self.engine; e.cfg.radars, e.cfg.camera, e.cfg.depth, e.cfg.thermal = cfg.radars, cfg.camera, cfg.depth, cfg.thermal
            e.cfg.foot_ik = cfg.foot_ik; self._reset_cameras("camera_rgb")
            e.cfg.timing = copy.deepcopy(cfg.timing or {}); e.cfg.devices = dict(cfg.devices or e.cfg.devices)
            e.cfg.out_root, e.cfg.model_config = cfg.out_root, cfg.model_config
        if (cfg.character_glb, cfg.character_height_m) != (self.engine.cfg.character_glb, self.engine.cfg.character_height_m):
            self.set_character(cfg.character_glb, cfg.character_height_m, rescenario=False)   # scenario follows below
        t = self.engine.cfg.timing; rb = self.run                              # Record tab widgets follow the loaded timing
        for wd in (rb.gsync, rb.timing): wd.blockSignals(True)
        rb.gsync.setChecked(bool(t.get("global_sync"))); tp = t.get("profile", "ideal")
        rb.timing.setCurrentText(tp if tp in ("ideal", "synced", "realistic") else "realistic")
        for wd in (rb.gsync, rb.timing): wd.blockSignals(False)
        if cfg.scenario:
            self.steps = list(cfg.scenario.get("steps", [])); self.start = cfg.scenario.get("start", self.start)
            sp = self.pages["scenario"]
            for wd, v in ((sp.sx, self.start["pos"][0]), (sp.sy, self.start["pos"][1]), (sp.sh, self.start["heading_deg"])):
                wd.blockSignals(True); wd.setValue(v); wd.blockSignals(False)
        self.apply_gui_state(cfg.gui or {})
        self.sensors_changed(None); self.view.draw_sensors(); self.update_scenario()
        c = self.engine.cfg
        self.log(f"loaded config {p}: environment {c.environment}; radars {[r.name for r in c.radars]}; depth {'on' if c.depth.enabled else 'off'}, "
                 f"thermal {'on' if c.thermal.enabled else 'off'}; {len(self.steps)} steps; timing "
                 f"{'global sync' if c.timing.get('global_sync') else 'own clocks'} / {c.timing.get('profile', 'ideal')}")

    # ------------------------------------------------------------------ presets (configs/presets/*.yaml: full config + title / description)
    PRESETS = CONFIGS / "presets"

    def refresh_presets(self):
        import yaml
        self.preset_list.clear(); self._presets = []
        for p in sorted(list(self.PRESETS.glob("*.yaml")) + list(self.PRESETS.glob("*.yml")) + list(self.PRESETS.glob("*.json"))):
            try:
                d = yaml.safe_load(p.read_text(encoding="utf-8")) if p.suffix != ".json" else json.loads(p.read_text())
                meta = d.get("preset") or {}
            except Exception as ex:
                meta = {"title": p.stem, "description": f"(unreadable: {ex})"}
            self._presets.append((p, meta)); self.preset_list.addItem(meta.get("title", p.stem))
        if self._presets: self.preset_list.setCurrentRow(0)
        self._show_preset()

    def _show_preset(self):
        i = self.preset_list.currentRow()
        if not getattr(self, "_presets", None) or i < 0:
            self.preset_info.setText(f"no presets in {self.PRESETS}"); return
        p, meta = self._presets[i]
        self.preset_info.setText(f"{meta.get('description', '')}\n\nfile: configs/presets/{p.name}")

    def load_preset(self, name=None):
        """Presets tab: load a preset = load its config (environment, sensors, timing, scenario, GUI state)."""
        if name is not None:
            hit = [p for p, m in getattr(self, "_presets", []) if m.get("title") == name or p.stem == name]
            if not hit: self.log(f"no preset '{name}'"); return
            p = hit[0]
        else:
            i = self.preset_list.currentRow()
            if i < 0: return
            p = self._presets[i][0]
        self.load_config(str(p)); self.log(f"preset loaded: {p.stem}")

    def save_preset(self, title=None, description=None):
        """Presets tab: save the current session (environment, sensors, timing, scenario, GUI state) as a preset."""
        if title is None:
            title, ok = QtWidgets.QInputDialog.getText(self, "Save preset", "Preset name:")
            if not ok or not title.strip(): return None
            description, _ = QtWidgets.QInputDialog.getMultiLineText(self, "Save preset", "Description (optional):")
        import re, yaml
        slug = re.sub(r"[^a-z0-9]+", "_", title.strip().lower()).strip("_") or "preset"
        p = self.PRESETS / f"{slug}.yaml"; self.PRESETS.mkdir(parents=True, exist_ok=True)
        if self.env_dirty:                                                   # an edited scene goes with the preset
            self.save_environment(CONFIGS / "environments" / f"preset_{slug}_env.json")
        self.current_config().save(p)
        d = yaml.safe_load(p.read_text(encoding="utf-8"))
        p.write_text("# DiscoSim preset (Presets tab)\n" + yaml.safe_dump({"preset": {"title": title.strip(), "description": description or ""}},
                     sort_keys=False, width=140) + yaml.safe_dump(d, sort_keys=False, width=140), encoding="utf-8")
        self.refresh_presets(); self.log(f"preset saved: {p} ('{title.strip()}')"); return p

    # ------------------------------------------------------------------ scenario files (START + steps only, any environment)
    def save_scenario(self, path=None):
        p = path or QtWidgets.QFileDialog.getSaveFileName(self, "Save scenario", str(CONFIGS / "scenarios"), "Scenario (*.json)")[0]
        if not p: return None
        p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); sc = getattr(self, "_spec_cache", None) or self.spec()
        p.write_text(json.dumps({"start": self.start, "steps": self.steps, "environment": self.engine.cfg.environment,
                                 "planned": {"start": sc["start"], "steps": sc["steps"]}, "duration_s": round(self.engine.duration, 3)}, indent=1))
        self.log(f"scenario saved: {p} ({len(self.steps)} steps, {self.engine.duration:.1f} s, planned path {len(sc['steps'])} legs)"); return p

    def load_scenario(self, path=None):
        p = path or QtWidgets.QFileDialog.getOpenFileName(self, "Load scenario", str(CONFIGS / "scenarios"), "Scenario (*.json)")[0]
        if not p: return
        d = json.loads(Path(p).read_text()); self.pause()
        self.steps = list(d.get("steps", [])); self.start = d.get("start", self.start); sp = self.pages["scenario"]
        for wd, v in ((sp.sx, self.start["pos"][0]), (sp.sy, self.start["pos"][1]), (sp.sh, self.start["heading_deg"])):
            wd.blockSignals(True); wd.setValue(v); wd.blockSignals(False)
        self.update_scenario()
        env = d.get("environment")
        self.log(f"scenario loaded: {p} ({len(self.steps)} steps)" + (f"; it was made in '{env}', current is '{self.engine.cfg.environment}' "
                 f"(path re-planned for this scene)" if env and env != self.engine.cfg.environment else ""))

    # ------------------------------------------------------------------ resources (which device each component uses, live load)
    def resource_components(self):
        """Component -> process, device, last timing and rate (sampled by core/resources.ResourceMonitor in its thread)."""
        import os, socket
        gl = getattr(self, "gl_renderer", "OpenGL"); out = {}
        n = self.prof.n.get("view_render", 0)
        out["GUI + 3D view"] = {"pid": os.getpid(), "process": "main", "device": f"OpenGL: {gl}",
                                "timing_ms": (1e3 * self.prof.acc["view_render"] / n) if n else None, "rate_hz": self.VIEW_HZ,
                                "note": "pose for scrubbing, DSP display, ZeroMQ, model link"}
        rr = max((r.frame_rate_hz for r in self.engine.cfg.radars), default=0)
        out[f"radar model + DSP ({len(self.engine.cfg.radars)} radars)"] = {
            "pid": self.worker.p.proc.pid, "process": "radar", "device": f"{self.engine.radar_device} ({self.engine.radar_device_note}); DSP CPU",
            "timing_ms": self.worker.ms or None, "rate_hz": rr, "note": "IF synthesis on the device, geometry / DSP on CPU"}
        out["camera monitor render"] = {"pid": self.cam_bridge.p.proc.pid, "process": "render", "device": f"OpenGL: {getattr(self.cam_bridge, 'gl', '?')}",
                                        "timing_ms": self.cam_ms or None, "rate_hz": getattr(self, "cam_fps", None), "note": self.cam_mode.currentText()}
        if self.samples_bridge is not None:
            out["model-sample render"] = {"pid": self.samples_bridge.p.proc.pid, "process": "render", "device": f"OpenGL: {getattr(self.samples_bridge, 'gl', '?')}",
                                          "timing_ms": self.samples_bridge.render_ms or None, "rate_hz": rr, "note": "frames for model sessions"}
        host = socket.gethostname()
        for sid, s in self.sessions.items():
            local = s.get("host") in (None, host)
            out[f"model: {s.get('name')} [{sid}]"] = {"pid": s.get("pid") if local else None, "process": "model session" + ("" if local else f" @ {s.get('host')}"),
                                                     "device": f"{s.get('framework')} / {s.get('device')}", "timing_ms": s.get("infer_ms"),
                                                     "rate_hz": rr, "note": "remote: CPU / RAM not visible here" if not local else "attached" if sid in self.attached else "remote (same machine)"}
        if self.sionna_proc is not None and self.sionna_proc.poll() is None:
            out["Sionna RT export"] = {"pid": self.sionna_proc.pid, "process": "sionna", "device": (self.engine.cfg.devices or {}).get("sionna", "auto"),
                                       "timing_ms": None, "rate_hz": None, "note": "offline export running"}
        return out

    def _gl_renderer(self):
        """OpenGL renderer of the 3D view's own window (no extra probe window in the GUI process)."""
        try:
            caps = self.view.p.render_window.ReportCapabilities()
            for line in caps.splitlines():
                if "renderer string" in line.lower(): return line.split(":", 1)[1].strip()
        except Exception:
            pass
        return "OpenGL"

    def _start_resources(self):
        try:
            from discosim.core.resources import ResourceMonitor
            self._res_comps = {}                                         # filled on the GUI thread (widgets are not thread-safe)
            self.res_mon = ResourceMonitor(lambda: self._res_comps)
        except Exception as ex:
            self.res_mon = None; self.log(f"resource monitor unavailable: {ex} (pip install psutil)"); return
        self.res_timer = QtCore.QTimer(self); self.res_timer.timeout.connect(self._update_resources); self.res_timer.start(1000)

    def _update_resources(self):
        if self.res_mon is None: return
        try: self._res_comps = self.resource_components()
        except Exception as ex: self._res_comps = {"error": {"note": str(ex)[:120]}}
        if not self.dock_res.visibleRegion().isEmpty(): self.resources.update_view(*self.res_mon.snapshot())

    def run_system_check(self):
        """Benchmark every component on every device here + real-time budget + recommendations (tools/bench_devices.py)."""
        if getattr(self, "_check_proc", None) is not None: return
        self.pause(); self.resources.report.setPlainText("system check running (playback paused; about 1-2 minutes)...\n")
        p = QtCore.QProcess(self); p.setProgram(sys.executable); p.setArguments(["-m", "discosim.tools.bench_devices", "--reps", "10"])
        p.setWorkingDirectory(str(SIM)); p.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        p.readyReadStandardOutput.connect(lambda: self.resources.report.appendPlainText(bytes(p.readAllStandardOutput()).decode(errors="ignore").rstrip()))
        def done(code, _st):
            self._check_proc = None; self.log(f"system check finished (exit {code}); report in outputs/bench/")
        p.finished.connect(done); p.start(); self._check_proc = p; self.log("system check started (python -m discosim.tools.bench_devices)")

    def run_timing_check(self):
        """System-level timing check of the current sensor stack (tools/timing_check.py): ideal / synced / realistic and the
        config's own timing; numbers in the Resources report, plot of the selected profile in a window."""
        if getattr(self, "_timing_proc", None) is not None: return
        cfg_p = SCRATCH / "timing_check_config.json"; self.engine.cfg.save(cfg_p)
        self.resources.report.setPlainText("timing check running (no rendering, about 10-30 s)...\n")
        p = QtCore.QProcess(self); p.setProgram(sys.executable)
        p.setArguments(["-m", "discosim.tools.timing_check", "--config", str(cfg_p), "--compare", "--duration", "300", "--trials", "3"])
        p.setWorkingDirectory(str(SIM)); p.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        p.readyReadStandardOutput.connect(lambda: self.resources.report.appendPlainText(bytes(p.readAllStandardOutput()).decode(errors="ignore").rstrip()))
        def done(code, _st):
            self._timing_proc = None; self.log(f"timing check finished (exit {code}); report in outputs/timing/")
            png = SIM / "outputs" / "timing" / "timing_check_config_config.png"
            if code == 0 and png.exists():
                dlg = QtWidgets.QDialog(self); dlg.setWindowTitle(f"Timing check: {png.stem}"); v = QtWidgets.QVBoxLayout(dlg)
                l = QtWidgets.QLabel(); g = self.screen().availableGeometry()
                l.setPixmap(QtGui.QPixmap(str(png)).scaled(int(g.width() * 0.8), int(g.height() * 0.8), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
                v.addWidget(l); dlg.show()
            self.dock_res.raise_()
        p.finished.connect(done); p.start(); self._timing_proc = p; self.log("timing check started (python -m discosim.tools.timing_check --compare)")

    def set_timing(self, global_sync=None, profile=None):
        """Record tab: global capture sync (every sensor on the system clock) and transport (ideal / synced / realistic).
        Per-sensor clocks: Inspector 'clock / sampling' (set_sensor_timing)."""
        t = dict(self.engine.cfg.timing or {})
        if global_sync is not None: t["global_sync"] = bool(global_sync)
        if profile is not None: t["profile"] = profile
        self.engine.cfg.timing = t
        self.log(f"sensor timing: {'global capture sync (system clock)' if t.get('global_sync') else 'own clock per sensor'}, "
                 f"transport {t.get('profile', 'ideal')} (recordings; Resources > timing check for numbers)")
        if self.sel[0] in ("radar", "camera") and self.sel[1]: self.select(*self.sel)

    def set_sensor_timing(self, name, spec):
        t = dict(self.engine.cfg.timing or {}); sensors = dict(t.get("sensors") or {})
        if spec: sensors[name] = spec
        else: sensors.pop(name, None)
        t["sensors"] = sensors; self.engine.cfg.timing = t
        from discosim.core.timing import TimingModel
        tm = TimingModel(t); st = tm.spec(name)
        self.log(f"{name} clock: {'system (synced)' if tm.synced(name) else 'triggered with camera_rgb' if st.clock == 'follow' else 'own'}"
                 + (f", {spec}" if spec else ", defaults"))

    def closeEvent(self, e):
        self._save_layout()
        if getattr(self, "res_mon", None): self.res_mon.stop()
        self.worker.stop()
        for sid in list(self.attached): self.link.detach(sid, "simulator closed")
        time.sleep(0.3); self.link.stop()
        for a in self.attached.values():
            if a["proc"].poll() is None: a["proc"].terminate()
        for b in self.bridges(): b.stop()
        if self.zmq: self.zmq.stop()
        if self.engine._camera is not None: self.engine._camera.close()
        for r in self.engine._renderers.values(): r.close()
        self.view.p.close(); super().closeEvent(e)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=None); ap.add_argument("--selftest", default=None)
    ap.add_argument("--attach", action="append", default=[], metavar="MODEL_CONFIG",
                    help="attach a model on start (repeatable); 'default' = configs/model_config.yaml")
    ap.add_argument("--character", default=None, help="character name (python -m discosim.core.characters lists them) or rig path")
    ap.add_argument("--height", type=float, default=None, help="character height in m (default: the character's own)")
    ap.add_argument("--reset-layout", action="store_true", help="start with the default window layout (forget the saved one)")
    a = ap.parse_args()
    from discosim.core import features
    scoped = features.profile().get("default_config")                  # trimmed builds start in their own scene
    default = CONFIGS / "lab_room.yaml" if a.selftest else (resolve(scoped) if scoped else CONFIGS / "simulation_config.yaml")   # self-test: lab room
    path = Path(a.config) if a.config else (default if default.exists() else None)
    cfg = SimConfig.load(path) if path else SimConfig()
    if a.character or a.height:
        from discosim.avatar import characters
        g, h = characters.resolve(a.character or cfg.character_glb)
        cfg.character_glb, cfg.character_height_m = g, float(a.height or (h if a.character else cfg.character_height_m))
    if a.selftest:                                                       # never touch a DiscoSim the user is running
        cfg.gui = {**(cfg.gui or {}), "zmq_port": 5590}
        import faulthandler; faulthandler.enable(all_threads=True)                  # native crash -> Python stacks in the log
        faulthandler.dump_traceback_later(300, repeat=True)                           # full stacks if the test hangs (WATCHDOG lines every 10 s)
    fmt = QtGui.QSurfaceFormat.defaultFormat(); fmt.setSwapInterval(0)       # no vsync wait when Qt recomposites the window
    QtGui.QSurfaceFormat.setDefaultFormat(fmt)
    import os
    # harmless PySide6 / pyqtgraph start-up warning ("QStyleHints ... unique connections require a pointer to member")
    os.environ["QT_LOGGING_RULES"] = ";".join(x for x in (os.environ.get("QT_LOGGING_RULES"), "qt.core.qobject.connect=false") if x)
    app = QtWidgets.QApplication(sys.argv)
    if a.reset_layout or a.selftest:                                     # self-test: always the default layout, never saved
        st = QtCore.QSettings("DiscoSim", "DiscoSim")
        if a.reset_layout: st.remove("main/geometry"); st.remove("main/state")
    w = MainWindow(cfg); w._no_saved_layout = bool(a.selftest); w.show()
    for mc in [*cfg.models, *a.attach]:                                  # Run > Attach model, from config / command line
        w.attach_model(None if mc == "default" else mc)
    if a.selftest:
        from discosim.gui.selftest import run_selftest
        run_selftest(app, w, Path(a.selftest))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
