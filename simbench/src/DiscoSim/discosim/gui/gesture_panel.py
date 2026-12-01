"""'Actions' dock: body-action pad and hand-gesture pad for drive mode (click = same as the keys; a button starts
driving when needed), and one table with every drive control."""
from __future__ import annotations
from PySide6 import QtCore, QtWidgets

# command, label, keyboard, mouse
ROWS = [("sit", "Sit down (walks to the seat first)", "E  near a seat", "click a seat label / ring"),
        ("stand", "Stand up / stop walking", "E  or  W", "click 'Stand up'"),
        ("interact", "Use the nearest zone (chair, table)", "E  in reach", "click any zone label"),
        ("walk", "Walk / turn / run", "W S, A D, Shift", "drag = look / forward"),
        ("wave", "Wave", "1", ""), ("drink", "Drink", "2", ""), ("pick_up", "Pick up", "3", "click a table label"),
        ("point", "Point (arm)", "4", ""), ("exercise", "Exercise", "5", ""), ("fall", "Fall", "6", ""),
        ("sit_floor", "Sit on the floor", "7", ""),
        ("hand", "Hand gestures (right hand, standing)", "G  = menu", "Hand pad / toolbar Hand"),
        ("ifx", "Calibrated Infineon take (radar data set scene)", "-", "Actions: Infineon buttons"),
        ("ifx_dataset", "Generate an Infineon data set (all options)", "-", "Actions: Data set... / Run menu"),
        ("menu", "Action menu", "Tab", "right-click"), ("camera", "Camera: third / first person / free", "V", "wheel = distance"),
        ("stop", "Start / stop driving", "F  (Esc stops)", "toolbar Drive")]
BODY = [("sit", "Sit", "E"), ("stand", "Stand up", "E / W"), ("interact", "Use nearest", "zone"), ("wave", "Wave", "1"),
        ("drink", "Drink", "2"), ("pick_up", "Pick up", "3"), ("point", "Point", "4"), ("exercise", "Exercise", "5"),
        ("fall", "Fall", "6"), ("sit_floor", "Floor", "7"), ("menu", "Menu", "Tab"), ("camera", "Camera", "V")]
HAND = [("hand:wave", "\U0001f44b Wave"), ("hand:open_palm", "✋ Open palm"), ("hand:fist", "✊ Fist"), ("hand:point", "☝ Point"),
        ("hand:victory", "✌ Victory"), ("hand:thumb_up", "\U0001f44d Thumb up"), ("hand:rock", "\U0001f918 Rock"),
        ("hand:push", "→ Push"), ("hand:pull", "← Pull"), ("hand:swipe_left", "⇠ Swipe left"),
        ("hand:swipe_right", "⇢ Swipe right"), ("hand:circle_cw", "↻ Circle CW"), ("hand:circle_ccw", "↺ Circle CCW")]
IFX = [("ifx:Push", "Push"), ("ifx:SwipeLeft", "Swipe left"), ("ifx:SwipeRight", "Swipe right"), ("ifx:SwipeUp", "Swipe up"),
       ("ifx:SwipeDown", "Swipe down"), ("ifx:Background", "Background"), ("ifx:", "Random"), ("ifx_dataset", "Data set...")]
PAD_CSS = """
QPushButton#pad { background:#2b3038; color:#e6e9ee; border:1px solid #3b414b; border-radius:6px; padding:3px; font-size:12px; }
QPushButton#pad:hover { background:#36404d; border-color:#4a86d4; }
QPushButton#pad:pressed { background:#2f5d9a; }
QPushButton#hand { background:#2a3341; color:#e6e9ee; border:1px solid #3c4a5e; border-radius:6px; padding:3px; font-size:12px; }
QPushButton#hand:hover { background:#34465e; border-color:#4a86d4; }
QPushButton#hand:pressed { background:#2f5d9a; }
"""


class GesturePanel(QtWidgets.QWidget):
    action = QtCore.Signal(str)            # command name ("wave", "hand:fist", ...)

    def __init__(self, *_unused):
        super().__init__(); self.setStyleSheet(PAD_CSS)
        top = QtWidgets.QHBoxLayout(self); top.setContentsMargins(6, 6, 6, 6); top.setSpacing(12)
        left = QtWidgets.QVBoxLayout(); top.addLayout(left)
        self.drive_lbl = QtWidgets.QLabel(); self.drive_lbl.setWordWrap(True); self.drive_lbl.setMaximumWidth(380); left.addWidget(self.drive_lbl)
        self.drive_btn = QtWidgets.QPushButton("Start driving  (F)"); self.drive_btn.setObjectName("pad"); self.drive_btn.setMinimumHeight(28)
        self.drive_btn.clicked.connect(lambda: self.action.emit("stop")); left.addWidget(self.drive_btn)
        left.addWidget(self._title("Body"))
        grid = QtWidgets.QGridLayout(); grid.setSpacing(4); left.addLayout(grid); self.pad = {}
        for i, (cmd, txt, key) in enumerate(BODY):
            b = QtWidgets.QPushButton(f"{txt}\n{key}"); b.setObjectName("pad"); b.setMinimumSize(84, 40)
            b.clicked.connect(lambda _=False, c=cmd: self.action.emit(c)); grid.addWidget(b, i // 4, i % 4); self.pad[cmd] = b
        left.addStretch(1)
        mid = QtWidgets.QVBoxLayout(); top.addLayout(mid)
        mid.addWidget(self._title("Hand gestures  (right hand; key G = menu)"))
        hg = QtWidgets.QGridLayout(); hg.setSpacing(4); mid.addLayout(hg)
        for i, (cmd, txt) in enumerate(HAND):
            b = QtWidgets.QPushButton(txt); b.setObjectName("hand"); b.setMinimumSize(104, 34)
            b.setToolTip("wave beside the head (same as key 1)" if i == 0 else "static hand shape, held ~1.3 s" if i < 7 else "radar gesture with the open palm (gestureEdge class)")
            b.clicked.connect(lambda _=False, c=cmd: self.action.emit(c)); hg.addWidget(b, i // 4, i % 4); self.pad[cmd] = b
        note = QtWidgets.QLabel("The body stops, raises the right hand in front of the chest, makes the gesture and lowers the "
                                "hand; the clip label is hand_<gesture> (recorded like the other actions).")
        note.setWordWrap(True); note.setMaximumWidth(340); note.setStyleSheet("color:#8a929c;font-size:10px"); mid.addWidget(note)
        mid.addWidget(self._title("Calibrated Infineon take  (radar data set)"))
        ig = QtWidgets.QGridLayout(); ig.setSpacing(4); mid.addLayout(ig)
        for i, (cmd, txt) in enumerate(IFX):
            b = QtWidgets.QPushButton(txt); b.setObjectName("hand"); b.setMinimumSize(104, 30)
            b.setToolTip("one 3 s take exactly as tools/ifx_clips generates it: ifx_meeting_room, two BGT60TR13C with the calibrated "
                         "preset, camera on radar1, person / gesture / timing sampled from ifx/calibration.json (current character)")
            if cmd == "ifx_dataset":
                b.setToolTip("generate a whole data set (tools/ifx_clips) with every option: classes, characters, repetitions, "
                             "sync / async clocks, cameras, raw IF; background processes with progress, stop / resume")
            b.clicked.connect(lambda _=False, c=cmd: self.action.emit(c)); ig.addWidget(b, i // 4, i % 4); self.pad[cmd] = b
        mid.addStretch(1)
        right = QtWidgets.QVBoxLayout(); top.addLayout(right, 1)
        right.addWidget(self._title("All drive controls"))
        self.table = QtWidgets.QTableWidget(len(ROWS), 3); self.table.setHorizontalHeaderLabels(["action", "keyboard", "mouse / buttons"])
        self.table.verticalHeader().setVisible(False); self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection); self.table.setAlternatingRowColors(True)
        hh = self.table.horizontalHeader(); hh.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        for c in (1, 2): hh.setSectionResizeMode(c, QtWidgets.QHeaderView.ResizeToContents)
        for r, (cmd, lab, key, mouse) in enumerate(ROWS):
            for c, txt in enumerate((lab, key, mouse or "-")): self.table.setItem(r, c, QtWidgets.QTableWidgetItem(txt))
            self.table.setRowHeight(r, 22)
        right.addWidget(self.table, 1)
        self.set_driving(False)

    @staticmethod
    def _title(t):
        l = QtWidgets.QLabel(t); l.setStyleSheet("font-weight:600;color:#c9d1db;padding-top:2px"); return l

    def set_driving(self, on, status=""):
        self.drive_btn.setText("Stop driving  (F)" if on else "Start driving  (F)")
        self.drive_lbl.setText(f"<b>Driving</b> - {status}" if on else "<b>Not driving.</b> Press F in the 3D view; any button below starts driving too.")
