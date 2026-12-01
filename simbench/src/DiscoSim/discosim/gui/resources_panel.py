"""Resources tab: which device every component runs on, its process (CPU %, RAM, GPU memory), its last timing and the
share of one core / device it needs at its rate; accelerator load; history plot; system check (benchmark + calibration)."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

COLS = ["component", "CPU %", "RAM MB", "GPU MB", "last ms", "rate /s", "load %", "device", "process (pid)", "note"]   # numbers first: visible without scrolling


class ResourcesPanel(QtWidgets.QWidget):
    run_check = QtCore.Signal()
    run_timing = QtCore.Signal()

    def __init__(self):
        super().__init__(); v = QtWidgets.QVBoxLayout(self)
        self.head = QtWidgets.QLabel("collecting..."); self.head.setStyleSheet("font-family:Consolas,monospace;font-size:11px")
        self.head.setWordWrap(True); v.addWidget(self.head)
        h = QtWidgets.QHBoxLayout(); v.addLayout(h, 1)
        self.table = QtWidgets.QTableWidget(0, len(COLS)); self.table.setHorizontalHeaderLabels(COLS)
        self.table.verticalHeader().setVisible(False); self.table.setStyleSheet("font-size:10px")
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True); h.addWidget(self.table, 3)
        right = QtWidgets.QVBoxLayout(); h.addLayout(right, 2)
        self.plot = pg.PlotWidget(background="w"); self.plot.setYRange(0, 100); self.plot.setLabel("left", "%")
        self.plot.setLabel("bottom", "s"); self.plot.addLegend(offset=(5, 5)); self.plot.setMinimumHeight(140)
        self.c_cpu = self.plot.plot([], [], pen=pg.mkPen("#1f77b4", width=2), name="CPU")
        self.c_gpu = self.plot.plot([], [], pen=pg.mkPen("#2ca02c", width=2), name="GPU")
        self.c_vram = self.plot.plot([], [], pen=pg.mkPen("#ff7f0e", width=1), name="GPU mem")
        right.addWidget(self.plot, 1)
        row = QtWidgets.QHBoxLayout()
        self.b_check = QtWidgets.QPushButton("Run system check (benchmark + calibration)"); self.b_check.clicked.connect(self.run_check.emit)
        row.addWidget(self.b_check)
        self.b_timing = QtWidgets.QPushButton("Run timing check (sensor clocks, latency, sync)"); self.b_timing.clicked.connect(self.run_timing.emit)
        self.b_timing.setToolTip("ideal / synced / realistic timing of the current sensor stack: drops, latency, clock recovery,\n"
                                 "pair misalignment when fusing by timestamps (python -m discosim.tools.timing_check)")
        row.addWidget(self.b_timing); right.addLayout(row)
        self.report = QtWidgets.QPlainTextEdit(); self.report.setReadOnly(True); self.report.setMaximumHeight(160)
        self.report.setStyleSheet("font-family:Consolas,monospace;font-size:10px")
        self.report.setPlainText("System check: measures every component on every device this machine has (CPU, CUDA, OpenGL, "
                                 "ONNX providers, Dr.Jit), checks the real-time budget of the current config and recommends devices.\n"
                                 "Same as: python -m discosim.tools.bench_devices   (Jetson / model-only box: --only model)")
        right.addWidget(self.report)

    def update_view(self, snap, hist):
        if not snap: return
        g = snap.get("gpus") or []
        gl = "  |  ".join(f"GPU {x['name']}: {x['util_percent']:.0f} %" + (f", {x['mem_used_mb']:.0f}/{x['mem_total_mb']:.0f} MB" if x.get("mem_used_mb") is not None else "")
                          + (f", {x['temp_c']:.0f} C" if x.get("temp_c") is not None else "") + (f", {x['power_w']:.0f} W" if x.get("power_w") else "")
                          for x in g if x.get("util_percent") is not None) or "GPU: none reported (CPU-only machine or no nvidia-smi / Jetson sysfs)"
        cores = snap.get("cpu_per_core") or []
        self.head.setText(f"CPU {snap['cpu_percent']:.0f} % ({len(cores)} threads, busiest {max(cores) if cores else 0:.0f} %)   "
                          f"RAM {snap['ram_used_gb']:.1f}/{snap['ram_total_gb']:.1f} GB   |   {gl}")
        comps = snap.get("components", {}); self.table.setRowCount(len(comps))
        for r, (name, c) in enumerate(comps.items()):
            def fmt(x, d=0): return "-" if x is None else f"{x:.{d}f}"
            vals = [name, fmt(c.get("cpu_percent")), fmt(c.get("ram_mb")), fmt(c.get("gpu_mem_mb")), fmt(c.get("timing_ms"), 1),
                    fmt(c.get("rate_hz"), 1), fmt(c.get("load_percent")), c.get("device", "-"), f"{c.get('process', '-')} ({c.get('pid') or '-'})",
                    c.get("note", "")]
            for k, val in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(str(val))
                if k == 6 and c.get("load_percent") is not None and c["load_percent"] > 80: it.setForeground(QtCore.Qt.red)
                self.table.setItem(r, k, it)
        if hist:
            t0 = hist[-1]["t"]; T = np.array([h["t"] - t0 for h in hist])
            self.c_cpu.setData(T, [h["cpu_percent"] for h in hist])
            gu = [(h["gpus"][0].get("util_percent") if h.get("gpus") else None) for h in hist]
            gm = [(100 * h["gpus"][0]["mem_used_mb"] / h["gpus"][0]["mem_total_mb"] if h.get("gpus") and h["gpus"][0].get("mem_total_mb") else None) for h in hist]
            self.c_gpu.setData(T, [np.nan if x is None else x for x in gu]); self.c_vram.setData(T, [np.nan if x is None else x for x in gm])
