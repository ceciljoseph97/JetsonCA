"""Viewport toolbar (Unreal-style): view presets, transform-gizmo mode, world / local, snapping, camera, drive and
hand-gesture control. Icons are painted with QPainter (no image files, crisp at any DPI)."""
from __future__ import annotations
import math
from PySide6 import QtCore, QtGui, QtWidgets

FG, ACC = QtGui.QColor("#d8dde6"), QtGui.QColor("#4a9eff")
STYLE = """
QToolBar#viewbar { background:#262a31; border:0; border-bottom:1px solid #1b1e23; spacing:2px; padding:2px 4px; }
QToolBar#viewbar QToolButton { color:#d8dde6; background:transparent; border:1px solid transparent; border-radius:4px;
                               padding:2px 6px; font-size:11px; }
QToolBar#viewbar QToolButton:hover { background:#353a43; border-color:#454b55; }
QToolBar#viewbar QToolButton:checked { background:#2f5d9a; border-color:#4a86d4; color:white; }
QToolBar#viewbar QToolButton:disabled { color:#666; }
QToolBar#viewbar QToolButton::menu-button { border-left:1px solid #3c424c; width:12px; }
QToolBar#viewbar QLabel#grouplabel { color:#7d8590; font-size:10px; padding:0 2px 0 6px; }
QToolBar#viewbar::separator { background:#3a3f48; width:1px; margin:4px 6px; }
"""


def _icon(draw, size=20):
    pm = QtGui.QPixmap(size * 2, size * 2); pm.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pm); p.setRenderHint(QtGui.QPainter.Antialiasing); p.scale(2 * size / 20.0, 2 * size / 20.0)
    pen = QtGui.QPen(FG, 1.6); pen.setCapStyle(QtCore.Qt.RoundCap); pen.setJoinStyle(QtCore.Qt.RoundJoin); p.setPen(pen)
    draw(p); p.end(); pm.setDevicePixelRatio(2.0); return QtGui.QIcon(pm)


def _arrow(p, x0, y0, x1, y1, h=3.0):
    p.drawLine(QtCore.QPointF(x0, y0), QtCore.QPointF(x1, y1)); a = math.atan2(y1 - y0, x1 - x0)
    for s in (-1, 1):
        p.drawLine(QtCore.QPointF(x1, y1), QtCore.QPointF(x1 - h * math.cos(a + s * 0.6), y1 - h * math.sin(a + s * 0.6)))


def ico_move(p):
    for a in (0, 90, 180, 270):
        r = math.radians(a); _arrow(p, 10 + 2 * math.cos(r), 10 + 2 * math.sin(r), 10 + 8 * math.cos(r), 10 + 8 * math.sin(r))


def ico_rotate(p):
    p.drawArc(QtCore.QRectF(3, 3, 14, 14), 40 * 16, 280 * 16); _arrow(p, 14.5, 3.8, 16.4, 5.6, 3.2)


def ico_scale(p):
    p.drawRect(QtCore.QRectF(3, 9, 8, 8)); _arrow(p, 8, 12, 16.5, 3.5); p.drawLine(QtCore.QPointF(12, 3.5), QtCore.QPointF(16.5, 3.5))
    p.drawLine(QtCore.QPointF(16.5, 3.5), QtCore.QPointF(16.5, 8))


def ico_all(p):
    p.drawEllipse(QtCore.QRectF(3.5, 3.5, 13, 13)); _arrow(p, 10, 10, 10, 2.5, 2.5); _arrow(p, 10, 10, 17.5, 10, 2.5)
    p.setBrush(FG); p.drawRect(QtCore.QRectF(3.2, 14.8, 2.6, 2.6))


def ico_world(p):
    p.drawEllipse(QtCore.QRectF(3, 3, 14, 14)); p.drawEllipse(QtCore.QRectF(7, 3, 6, 14)); p.drawLine(3, 10, 17, 10)


def ico_local(p):
    pts = [(4, 7), (10, 4), (16, 7), (16, 14), (10, 17), (4, 14)]
    p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(*q) for q in pts])); p.drawLine(4, 7, 10, 10); p.drawLine(16, 7, 10, 10); p.drawLine(10, 10, 10, 17)


def ico_grid(p):
    for v in (4, 10, 16): p.drawLine(v, 3, v, 17); p.drawLine(3, v, 17, v)


def ico_angle(p):
    p.drawLine(3, 16, 17, 16); p.drawLine(3, 16, 14, 4); p.drawArc(QtCore.QRectF(-3, 10, 12, 12), 0, 50 * 16)


def ico_size(p):
    p.drawRect(QtCore.QRectF(3, 6, 11, 11)); p.drawLine(QtCore.QPointF(6, 3), QtCore.QPointF(17, 3)); p.drawLine(QtCore.QPointF(17, 3), QtCore.QPointF(17, 14))


def ico_camera(p):
    p.drawRoundedRect(QtCore.QRectF(2.5, 6, 11, 9), 1.5, 1.5); p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(13.5, 9), QtCore.QPointF(17.5, 7),
                                                                                           QtCore.QPointF(17.5, 14), QtCore.QPointF(13.5, 12)]))


def ico_view(p):
    p.drawRect(QtCore.QRectF(3, 7, 9, 9)); p.drawLine(3, 7, 7, 3); p.drawLine(12, 7, 16, 3); p.drawLine(12, 16, 16, 12)
    p.drawLine(7, 3, 16, 3); p.drawLine(16, 3, 16, 12)


def ico_person(p):
    p.drawEllipse(QtCore.QRectF(8, 2, 4, 4)); p.drawLine(10, 6.5, 10, 12.5); p.drawLine(10, 12.5, 7, 17.5); p.drawLine(10, 12.5, 13, 17.5)
    p.drawLine(6, 9, 14, 9)


def ico_hand(p):
    for x, top in ((6.5, 6), (9, 3.5), (11.5, 4), (14, 6.5)): p.drawLine(QtCore.QPointF(x, 11), QtCore.QPointF(x, top))
    path = QtGui.QPainterPath(QtCore.QPointF(5.5, 10)); path.lineTo(5.5, 13); path.quadTo(6, 17.5, 10, 17.5); path.quadTo(14.5, 17.5, 15, 13)
    path.lineTo(15, 9); p.drawPath(path); p.drawLine(QtCore.QPointF(5.5, 12), QtCore.QPointF(3, 9))


def ico_help(p):
    p.drawEllipse(QtCore.QRectF(3, 3, 14, 14)); f = p.font(); f.setPixelSize(11); f.setBold(True); p.setFont(f)
    p.drawText(QtCore.QRectF(3, 3, 14, 14), QtCore.Qt.AlignCenter, "?")


HELP = [("3D view", None), ("left drag", "orbit"), ("right drag", "look around"), ("middle / Shift+left drag", "pan"),
        ("wheel", "zoom to cursor"), ("double-click", "orbit around that point"), ("W A S D, Q / E", "fly (Shift: faster)"),
        ("click / right-click", "select / context menu"), ("Ctrl+C / X / V", "copy / cut / paste"),
        ("Gizmo", None), ("Space", "next mode: All / Move / Rotate / Scale"), ("Ctrl while dragging", "snap once"),
        ("arrows, square, ball", "move on an axis / the floor plane"), ("orange / purple ring", "yaw / pitch"),
        ("cubes", "scale one axis; white cube: uniform"),
        ("Drive (F)", None), ("W/S, A/D, mouse", "walk, turn, look"), ("E / click a zone", "sit / stand, use a table"),
        ("1-7", "wave, drink, pick up, point, exercise, fall, sit on floor"), ("G", "hand gestures (fist, point, push, swipe ...)"),
        ("Tab / right-click", "action menu"),
        ("V", "camera: third / first person / free")]


class ViewToolbar(QtWidgets.QToolBar):
    def __init__(self, win):
        super().__init__("3D view"); self.w = win; self.setObjectName("viewbar"); self.setStyleSheet(STYLE)
        self.setMovable(False); self.setFloatable(False); self.setIconSize(QtCore.QSize(18, 18))
        self.setToolButtonStyle(QtCore.Qt.ToolButtonIconOnly)
        v = win.view
        # -- view presets
        self.view_btn = self._menu_button(ico_view, "Perspective", "camera presets (Home / 0, 7, 1, 3, 9)", text=True)
        m = self.view_btn.menu()
        for txt, n, key in (("Home - fit the room", "home", "0"), ("Top", "top", "7"), ("Front (-x)", "front", "1"),
                            ("Side (-y)", "side", "3"), ("Back (+x)", "back", "9")):
            a = m.addAction(f"{txt}\t{key}"); a.triggered.connect(lambda _=False, n=n, t=txt: (v.view_preset(n), self.view_btn.setText(t.split(" ")[0])))
        self.view_btn.clicked.connect(lambda: v.view_preset("home"))
        self.addSeparator()
        self._group = self._edit = []                                    # actions hidden while driving
        # -- gizmo mode (exclusive) + coordinate space
        self._label("TRANSFORM")
        self.gz_btns = {}; grp = QtWidgets.QButtonGroup(self); grp.setExclusive(True)
        for mode, ico, tip in (("all", ico_all, "All handles: move + rotate + scale  (Space cycles)"),
                               ("move", ico_move, "Move: axis arrows, floor-plane square and ball"),
                               ("rotate", ico_rotate, "Rotate: yaw ring (sensors: + pitch ring)"),
                               ("scale", ico_scale, "Scale: per-axis cubes, centre cube = uniform (objects)")):
            b = self._button(ico, tip, checkable=True); grp.addButton(b); self.gz_btns[mode] = b
            b.clicked.connect(lambda _=False, m=mode: win.cycle_gizmo(m))
        self.gz_btns.get(v.gz_mode, self.gz_btns["all"]).setChecked(True)
        self.space_btn = self._button(ico_world, "Coordinate space: World (click for Local = the object's own axes)", checkable=True)
        self.space_btn.toggled.connect(self._space)
        self._group.append(self.addSeparator())
        # -- snapping
        self._label("SNAP")
        self.snap_ui = {}
        for kind, ico, unit, vals, tip in (("move", ico_grid, "m", (0.01, 0.05, 0.1, 0.25, 0.5, 1.0), "Grid snap for moves"),
                                           ("rot", ico_angle, "°", (5.0, 10.0, 15.0, 30.0, 45.0, 90.0), "Angle snap for rotations"),
                                           ("scale", ico_size, "m", (0.01, 0.05, 0.1, 0.25, 0.5), "Size snap for scaling")):
            b = self._menu_button(ico, self._fmt(v.snap[kind][1], unit), f"{tip}: click = on / off, arrow = step. Ctrl while dragging snaps once.",
                                  text=True, checkable=True)
            ag = QtGui.QActionGroup(b); ag.setExclusive(True)
            for val in vals:
                a = b.menu().addAction(self._fmt(val, unit)); a.setCheckable(True); a.setChecked(abs(val - v.snap[kind][1]) < 1e-9); ag.addAction(a)
                a.triggered.connect(lambda _=False, k=kind, val=val, u=unit, bb=b: (v.snap[k].__setitem__(1, val), bb.setText(self._fmt(val, u)),
                                                                                    bb.setChecked(True)))
            b.toggled.connect(lambda on, k=kind: v.snap[k].__setitem__(0, bool(on))); self.snap_ui[kind] = b
        self._group.append(self.addSeparator())
        # -- drive actions (shown instead of TRANSFORM / SNAP while driving)
        self._group = self._drive = []
        self._label("ACTIONS")
        self.act_btns = {}
        for cmd, txt, key in (("sit_stand", "Sit / Stand", "E"), ("wave", "Wave", "1"), ("drink", "Drink", "2"), ("pick_up", "Pick up", "3"),
                              ("point", "Point", "4"), ("exercise", "Exercise", "5"), ("fall", "Fall", "6"), ("sit_floor", "Floor", "7"),
                              ("menu", "More", "Tab")):
            b = QtWidgets.QToolButton(); b.setText(f"{txt} ·{key}"); b.setToolTip(f"{txt}  (key {key})"); b.setAutoRaise(True)
            b.clicked.connect(lambda _=False, c=cmd: win._pad_cmd(c)); self._group.append(self.addWidget(b)); self.act_btns[cmd] = b
        hb = QtWidgets.QToolButton(); hb.setIcon(_icon(ico_hand)); hb.setText("Hand \u00b7G"); hb.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        hb.setToolTip("hand gestures: fist, point, victory, thumb up, rock, push, pull, swipe, circle (key G)"); hb.setAutoRaise(True)
        hb.setMenu(QtWidgets.QMenu(hb)); hb.setPopupMode(QtWidgets.QToolButton.InstantPopup); win._fill_hand_menu(hb.menu())
        self._group.append(self.addWidget(hb)); self.act_btns["hand"] = hb
        self._group.append(self.addSeparator())
        for a in self._drive: a.setVisible(False)
        self._group = []
        # -- camera
        self.cam_btn = self._menu_button(ico_camera, "2 m/s", "Camera: WASD fly speed and field of view", text=True, instant=True)
        cm = self.cam_btn.menu(); cm.addSection("Fly speed (Shift x3)"); ag = QtGui.QActionGroup(self.cam_btn)
        for sp in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
            a = cm.addAction(f"{sp:g} m/s"); a.setCheckable(True); a.setChecked(sp == 2.0); ag.addAction(a)
            a.triggered.connect(lambda _=False, sp=sp: self._speed(sp))
        cm.addSection("Field of view")
        wa = QtWidgets.QWidgetAction(cm); fw = QtWidgets.QWidget(); fl = QtWidgets.QHBoxLayout(fw); fl.setContentsMargins(10, 2, 10, 4)
        self.fov = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.fov.setRange(15, 110); self.fov.setValue(int(round(v.p.camera.view_angle)))
        self.fov_lbl = QtWidgets.QLabel(f"{self.fov.value()}°"); self.fov_lbl.setMinimumWidth(32)
        self.fov.valueChanged.connect(self._fov); fl.addWidget(self.fov, 1); fl.addWidget(self.fov_lbl); wa.setDefaultWidget(fw); cm.addAction(wa)
        cm.addAction("Reset field of view (30°)", lambda: self.fov.setValue(30))
        # -- right side: drive, gestures, help
        sp = QtWidgets.QWidget(); sp.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred); self.addWidget(sp)
        self.rec_btn = QtWidgets.QToolButton(); self.rec_btn.setText("\u25cf REC"); self.rec_btn.setCheckable(True); self.rec_btn.setAutoRaise(True)
        self.rec_btn.setToolTip("Record what you play / drive from now until you press it again (radar, cameras, ground truth, full config,\n"
                                "world geometry, sensor poses, motion) -> outputs/recordings/<label>_<time>/")
        self.rec_btn.setStyleSheet("QToolButton { color:#ff6b6b; font-weight:600; } QToolButton:checked { background:#b3261e; color:white; border-color:#e5534b; }")
        self.rec_btn.clicked.connect(lambda on: win.toggle_session_record(on)); self._add(self.rec_btn)
        self.drive_btn = self._button(ico_person, "Drive the character (F): third / first person, sit, actions", checkable=True, text="Drive")
        self.drive_btn.clicked.connect(lambda: (win.toggle_drive(), self.sync_drive()))
        self.gesture_btn = self._button(ico_hand, "Actions panel: body actions, hand gestures, all drive controls",
                                        checkable=True, text="Actions")
        self.gesture_btn.toggled.connect(win.show_actions_panel)
        hb = self._menu_button(ico_help, "", "Controls", instant=True); hm = hb.menu()
        for k, d in HELP:
            if d is None: hm.addSection(k)
            else: a = hm.addAction(f"{k}\t{d}"); a.setEnabled(False)

    # helpers
    @staticmethod
    def _fmt(val, unit):
        return f"{val * 100:g} cm" if unit == "m" and val < 1 else f"{val:g} {unit}" if unit == "m" else f"{val:g}{unit}"

    _group = None

    def _add(self, w):
        a = self.addWidget(w)
        if self._group is not None: self._group.append(a)
        return a

    def _label(self, txt):
        l = QtWidgets.QLabel(txt); l.setObjectName("grouplabel"); self._add(l)

    def _button(self, ico, tip, checkable=False, text=None):
        b = QtWidgets.QToolButton(); b.setIcon(_icon(ico)); b.setToolTip(tip); b.setCheckable(checkable); b.setAutoRaise(True)
        if text: b.setText(text); b.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self._add(b); return b

    def _menu_button(self, ico, label, tip, text=False, checkable=False, instant=False):
        b = QtWidgets.QToolButton(); b.setIcon(_icon(ico)); b.setToolTip(tip); b.setCheckable(checkable); b.setAutoRaise(True)
        if text and label: b.setText(label); b.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        b.setMenu(QtWidgets.QMenu(b)); b.setPopupMode(QtWidgets.QToolButton.InstantPopup if instant else QtWidgets.QToolButton.MenuButtonPopup)
        self._add(b); return b

    def _space(self, local):
        self.space_btn.setIcon(_icon(ico_local if local else ico_world))
        self.space_btn.setToolTip("Coordinate space: " + ("Local (the object's own axes) - click for World" if local else
                                                         "World - click for Local (the object's own axes)"))
        self.w.view.set_gizmo_local(local)

    def _speed(self, sp):
        self.w.events.FLY_SPEED = float(sp); self.cam_btn.setText(f"{sp:g} m/s")

    def _fov(self, deg):
        self.fov_lbl.setText(f"{deg}°"); self.w.view.p.camera.view_angle = float(deg); self.w.view.render()

    def set_mode(self, m):
        b = self.gz_btns.get(m)
        if b is not None: b.setChecked(True)

    def sync_drive(self):
        on = self.w.drive is not None
        self.drive_btn.blockSignals(True); self.drive_btn.setChecked(on); self.drive_btn.blockSignals(False)
        for a in self._edit: a.setVisible(not on)
        for a in self._drive: a.setVisible(on)

    def sync_rec(self, on, txt=None):
        self.rec_btn.blockSignals(True); self.rec_btn.setChecked(bool(on)); self.rec_btn.blockSignals(False)
        self.rec_btn.setText(txt or "\u25cf REC")

    def sync_gestures(self, on):
        self.gesture_btn.blockSignals(True); self.gesture_btn.setChecked(bool(on)); self.gesture_btn.blockSignals(False)
