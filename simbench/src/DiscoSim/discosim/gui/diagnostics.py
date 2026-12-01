"""Raw-trace diagnostics for the selected radar (pyqtgraph, GPU-friendly and ~ms per update):
raw ADC (chirp 0, every RX), range profile before / after MTI, range-Doppler map, Doppler profile and a scrolling
micro-Doppler spectrogram. Items are created once per radar / config and only their data is replaced."""
from __future__ import annotations
import time
import numpy as np
import pyqtgraph as pg

RX_COL = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]


class Diagnostics(pg.GraphicsLayoutWidget):
    def __init__(self, history=80, max_hz=5.0):
        super().__init__(); self.setBackground("w"); pg.setConfigOptions(antialias=False, imageAxisOrder="row-major")
        self.hist = []; self.history = history; self.name = None; self._last = 0; self._key = None
        self.max_hz = max_hz; self.draw_ms = 0.0

    def _setup(self, name, o, cfg, dsp):
        self.clear(); raw = o["raw"]; R = dsp.range_axis; v = dsp.vel_axis
        tn = np.arange(raw.shape[2]) / cfg.sample_rate_hz * 1e6
        def plot(title, xl, yl=""):
            p = self.addPlot(title=f"<span style='font-size:8pt'>{title}</span>"); p.setLabel("bottom", xl); p.setLabel("left", yl)
            p.showGrid(x=True, y=True, alpha=0.2); return p
        p0 = plot(f"{name} raw ADC, chirp 0", "us"); p0.addLegend(offset=(-5, 5))
        self.c_raw = [p0.plot(tn, np.zeros_like(tn), pen=pg.mkPen(RX_COL[k % 4], width=1), name=f"RX{k + 1}") for k in range(raw.shape[0])]
        p1 = plot("range profile (dB)", "m"); p1.addLegend(offset=(-5, 5))
        self.c_rp = p1.plot(R, np.zeros_like(R), pen=pg.mkPen("#1f77b4", width=1), name="before MTI")
        self.c_mti = p1.plot(R, np.zeros_like(R), pen=pg.mkPen("#ff7f0e", width=1), name="after MTI")
        p2 = plot("range-Doppler (dB)", "m/s", "m"); self.im_rd = pg.ImageItem(np.zeros((len(R), len(v)), np.float32)); p2.addItem(self.im_rd)
        self.im_rd.setColorMap(pg.colormap.get("magma")); self.im_rd.setRect(v[0], R[0], v[-1] - v[0], R[-1] - R[0])
        p3 = plot("Doppler profile (dB)", "m/s"); self.c_dp = p3.plot(v, np.zeros_like(v), pen=pg.mkPen("#1f77b4", width=1))
        p4 = plot("micro-Doppler (last frames)", "s", "m/s"); self.im_md = pg.ImageItem(np.zeros((len(v), self.history), np.float32)); p4.addItem(self.im_md)
        self.im_md.setColorMap(pg.colormap.get("viridis"))
        self.im_md.setRect(-self.history / cfg.frame_rate_hz, v[0], self.history / cfg.frame_rate_hz, v[-1] - v[0])

    def update_frame(self, name, o, cfg, dsp, now, visible=True):
        key = (name, o["raw"].shape, len(dsp.range_axis), len(dsp.vel_axis), cfg.frame_rate_hz)
        if name != self.name: self.hist = []; self.name = name
        self.hist.append(o["doppler_profile_db"]); self.hist = self.hist[-self.history:]
        if not visible or now - self._last < 1.0 / self.max_hz: return
        self._last = now; t0 = time.perf_counter()
        if key != self._key: self._setup(name, o, cfg, dsp); self._key = key
        raw = o["raw"]
        for k, c in enumerate(self.c_raw): c.setData(c.xData, np.real(raw[k, 0] - raw[k, 0].mean()))      # complex IF: I channel
        self.c_rp.setData(self.c_rp.xData, o["range_profile_raw_db"]); self.c_mti.setData(self.c_mti.xData, o["range_profile_mti_db"])
        rd = o["rd_db"]; self.im_rd.setImage(rd, levels=(rd.max() - 40, rd.max()), autoLevels=False)
        self.c_dp.setData(self.c_dp.xData, o["doppler_profile_db"])
        H = np.full((len(self.hist[0]), self.history), np.nan, np.float32); h = np.array(self.hist).T; H[:, -h.shape[1]:] = h
        mx = np.nanmax(H); self.im_md.setImage(np.nan_to_num(H, nan=mx - 35), levels=(mx - 35, mx), autoLevels=False)
        self.draw_ms = (time.perf_counter() - t0) * 1e3
