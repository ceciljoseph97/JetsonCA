"""'State @ t_k' dock: freeze the simulation at one time step and read everything that is true at that instant:
ground-truth action / segment, pelvis, foot contacts, 3D and camera boxes, joint positions, per-radar scatterers and
detections, and the output the selected external model session produced closest to t_k."""
from __future__ import annotations
import numpy as np
from PySide6 import QtCore, QtWidgets

SKIP = ("Index", "Middle", "Ring", "Pinky", "Thumb", "_end", "HeadTop", "ToeBase")


def keep_joint(name):
    return not name.startswith("_") and not any(s in name for s in SKIP)        # _rootJoint sits at the origin


class StatePanel(QtWidgets.QWidget):
    step = QtCore.Signal(int)            # -1 / +1 radar frame
    jump = QtCore.Signal(float)          # absolute time

    def __init__(self):
        super().__init__(); v = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        for txt, d in (("<< frame", -1), ("frame >>", +1)):
            b = QtWidgets.QPushButton(txt); b.clicked.connect(lambda _=False, d=d: self.step.emit(d)); row.addWidget(b)
        self.tk = QtWidgets.QDoubleSpinBox(); self.tk.setRange(0, 3600); self.tk.setDecimals(3); self.tk.setSingleStep(0.1); self.tk.setSuffix(" s")
        self.tk.editingFinished.connect(lambda: self.jump.emit(self.tk.value())); row.addWidget(QtWidgets.QLabel("t_k")); row.addWidget(self.tk)
        self.overlay = QtWidgets.QCheckBox("show skeleton + 3D box"); self.overlay.setChecked(True); row.addWidget(self.overlay)
        row.addStretch(1); v.addLayout(row)
        h = QtWidgets.QHBoxLayout(); v.addLayout(h, 1)
        self.text = QtWidgets.QPlainTextEdit(); self.text.setReadOnly(True)
        self.text.setStyleSheet("font-family:Consolas,monospace;font-size:11px"); h.addWidget(self.text, 3)
        self.table = QtWidgets.QTableWidget(0, 4); self.table.setHorizontalHeaderLabels(["joint", "x", "y", "z"])
        self.table.verticalHeader().setVisible(False); self.table.setStyleSheet("font-size:10px")
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch); h.addWidget(self.table, 2)

    def show_state(self, s, har=None, radar_rates=None):
        self.tk.blockSignals(True); self.tk.setValue(s["t"]); self.tk.blockSignals(False)
        seg = s["segment"] or {}
        L = [f"t_k = {s['t']:.3f} s     ground truth action: {s['label']}",
             f"segment: {seg.get('label', '-')}  [{seg.get('t0', 0):.2f} .. {seg.get('t1', seg.get('t0', 0)):.2f} s]" if seg else "segment: -",
             f"pelvis xyz: {np.round(s['pelvis'], 3).tolist()}   body speed {s['speed']:.2f} m/s",
             f"foot contacts (IK weight): {s['contacts'] or 'none'}",
             f"3D box lo {np.round(s['bbox3d'][0], 2).tolist()}  hi {np.round(s['bbox3d'][1], 2).tolist()}",
             f"camera box xywh px: {np.round(s['bbox2d'], 1).tolist() if s['bbox2d'] else 'not visible'}   visible fraction {s['visible']:.2f}"]
        for n, o in s["radar"].items():
            sc = o.get("sc") or {}; pts = o["points"]
            L.append(f"-- {n}: {o['n_scatterers']} scatterers, {len(pts)} detections, compute {o['compute_ms']:.0f} ms")
            if sc and len(sc.get("amp", [])):
                amp = 20 * np.log10(np.maximum(sc["amp"], 1e-20)); kind = np.asarray(sc["kind"])
                k = np.argsort(-amp)[:3]
                for i in k:
                    L.append(f"     hit {'direct' if kind[i] == 0 else 'multipath'}  R {float(sc['R'][i]):.2f} m  "
                             f"pos {np.round(np.asarray(sc['pos'][i], float), 2).tolist()}  {amp[i] - amp.max():+.1f} dB")
            for p in pts[:4]:
                L.append(f"     det xyz {np.round(np.asarray(p[:3], float), 2).tolist()}  v {float(p[3]):+.2f} m/s  snr {float(p[4]):.1f} dB")
        if har:
            th, probs, labels, gt = har
            L.append(f"-- model session (nearest output at t={th:.2f} s, GT {gt}): " + ", ".join(f"{l} {p:.2f}" for l, p in zip(labels, probs)))
        else:
            L.append("-- model session: no output stored near t_k (connect a session: python model_session.py, then play)")
        self.text.setPlainText("\n".join(L))
        idx = [i for i, n in enumerate(s["names"]) if keep_joint(n)]
        self.table.setRowCount(len(idx))
        for r, i in enumerate(idx):
            for c, val in enumerate([s["names"][i], *[f"{x:.3f}" for x in s["joints"][i]]]):
                self.table.setItem(r, c, QtWidgets.QTableWidgetItem(val))
