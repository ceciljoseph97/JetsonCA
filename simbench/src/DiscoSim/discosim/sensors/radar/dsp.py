"""Configurable radar signal processing.

Products (names used by recordings, the model link and docs/ARCHITECTURE.md):
  rd@<radar>    full range-Doppler power map (dB) `rd_db`, every radar
  rd32@<radar>  BGT HAR / gesture tensor 3 x 32 x 32 min-max (preprocessing.do_inference_processing), BGT60 real-IF
                3-RX radars only (RadarConfig.has_rd32)
  points        CFAR-like peaks with angle of arrival (x, y, z, v_radial, snr_db, range)

Real-IF radars (BGT60) run the live BGT pipeline unchanged (DopplerAlgo: MTI + Blackman-Harris + range / Doppler FFT).
Complex-IF radars (TI, if_mode complex1x) run a generic chain: chirp-mean MTI, Blackman-Harris range FFT over all samples
(0 .. fs c / 2S), Blackman-Harris Doppler FFT (fftshift) over the chirps of one TX (TDM: TX1 slots, Phase 1)."""
from __future__ import annotations
import sys, math
from pathlib import Path
import numpy as np

from discosim.sensors.radar.bgt_dsp import DopplerAlgo, do_inference_processing   # live BGT DSP (vendored, identical)

from discosim.core.config import RadarConfig, C0


def radar_frame_axes(cfg: RadarConfig):
    p = np.array(cfg.position, float); f = np.array(cfg.look_at, float) - p; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    return p, f, r, u


class RadarDSP:
    def __init__(self, cfg: RadarConfig):
        self.cfg = cfg
        self.algo = DopplerAlgo({"num_chirps_per_frame": cfg.num_chirps, "num_samples_per_chirp": cfg.num_samples},
                                len(cfg.rx_layout))
        self.range_axis = np.arange(cfg.num_samples) * cfg.max_range_m / cfg.num_samples
        nd = cfg.num_chirps if cfg.complex_if else 2 * cfg.num_chirps        # BGT pipeline zero-pads the Doppler FFT
        self.vel_axis = (np.arange(nd) - nd // 2) * (2 * cfg.v_max_m_s / nd)
        self.angle_sign = -1.0          # IF phase carries -2pi/lambda * u.r_k (conjugate mixing)
        if cfg.complex_if:
            from discosim.sensors.radar.bgt_dsp import _blackmanharris as _bh
            self._wr = np.ravel(_bh(cfg.num_samples)).astype(np.float64); self._wd = np.ravel(_bh(cfg.num_chirps)).astype(np.float64)

    def reset(self):
        self.algo.mti_history[:] = 0

    def _process_complex(self, raw, want_points):
        """Generic complex-IF range-Doppler (TI presets)."""
        cfg = self.cfg; x = np.asarray(raw, np.complex128)                    # (rx, chirps, samples)
        x = x - x.mean(axis=1, keepdims=True)                                   # static (zero-Doppler) removal
        rf = np.fft.fft(x * self._wr[None, None], axis=2) / cfg.num_samples      # range: all bins positive (complex IF)
        A = np.fft.fftshift(np.fft.fft(rf * self._wd[None, :, None], axis=1), axes=1) / cfg.num_chirps
        A = A.transpose(0, 2, 1)                                                  # (rx, range, doppler) like the BGT maps
        power = (np.abs(A) ** 2).sum(0)
        out = {"rd_db": (10 * np.log10(power + 1e-20)).astype(np.float32)}
        r0 = np.fft.fft(np.asarray(raw, np.complex128) * self._wr[None, None], axis=2) / cfg.num_samples
        out["range_profile_raw_db"] = (10 * np.log10((np.abs(r0) ** 2).mean((0, 1)) + 1e-20)).astype(np.float32)
        out["range_profile_mti_db"] = (10 * np.log10(power.sum(1) + 1e-20)).astype(np.float32)
        out["doppler_profile_db"] = (10 * np.log10(power[2:].sum(0) + 1e-20)).astype(np.float32)
        if want_points: out["points"] = self.points(A, power)
        return out

    def process(self, raw, want_points=True):
        cfg = self.cfg
        if cfg.complex_if: return self._process_complex(raw, want_points)
        maps = [self.algo.compute_doppler_map(raw[i].astype(np.float64), i) for i in range(raw.shape[0])]
        A = np.asarray(maps)                              # (rx, range, doppler) complex
        power = (np.abs(A) ** 2).sum(0)
        out = {"rd_db": (10 * np.log10(power + 1e-20)).astype(np.float32)}
        # diagnostics: range profile before / after MTI, Doppler profile (leakage bins excluded)
        x = raw.astype(np.float64); x = x - x.mean(axis=2, keepdims=True)
        rf = 2 * np.fft.fft(x * self.algo.range_window[None], n=2 * cfg.num_samples, axis=2)[:, :, :cfg.num_samples] / cfg.num_samples
        out["range_profile_raw_db"] = (10 * np.log10((np.abs(rf) ** 2).mean((0, 1)) + 1e-20)).astype(np.float32)
        # same units: Parseval over the zero-padded, windowed Doppler FFT -> mean per-chirp range power after MTI
        w2 = float(np.mean(self.algo.doppler_window ** 2)); M = cfg.num_chirps
        out["range_profile_mti_db"] = (10 * np.log10(power.sum(1) * M / (2 * w2 * len(raw)) + 1e-20)).astype(np.float32)
        out["doppler_profile_db"] = (10 * np.log10(power[2:].sum(0) + 1e-20)).astype(np.float32)
        if cfg.has_rd32:
            out["rd32"] = do_inference_processing(maps).squeeze(0).numpy().astype(np.float32)
        if want_points:
            out["points"] = self.points(A, power)
        return out

    def points(self, A, power, k_max=48, thr_db=12.0):
        """CFAR-like peaks: local maxima more than thr_db above the median, with angle-of-arrival."""
        cfg = self.cfg
        P = power.copy(); P[:2] = 0                       # skip leakage bins
        med = np.median(P) + 1e-20
        pad = np.pad(P, 1, mode="edge")
        nb = np.max(np.stack([pad[1 + di:1 + di + P.shape[0], 1 + dj:1 + dj + P.shape[1]]
                              for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0)]), 0)
        peaks = np.argwhere((P > nb) & (P > med * 10 ** (thr_db / 10)))
        if len(peaks) == 0: return np.zeros((0, 6), np.float32)
        peaks = peaks[np.argsort(-P[peaks[:, 0], peaks[:, 1]])][:k_max]
        lam = cfg.wavelength_m; rx = np.array(cfg.rx_layout)
        pos, f, r, u = radar_frame_axes(cfg)
        pts = []
        for ri, di in peaks:
            ph = np.angle(A[:, ri, di])
            sx = sy = 0.0
            if len(rx) >= 2 and abs(rx[1, 0] - rx[0, 0]) > 1e-6:
                sx = self.angle_sign * np.angle(np.exp(1j * (ph[1] - ph[0]))) * lam / (2 * math.pi * (rx[1, 0] - rx[0, 0]))
            if len(rx) >= 3 and abs(rx[2, 1] - rx[0, 1]) > 1e-6:
                sy = self.angle_sign * np.angle(np.exp(1j * (ph[2] - ph[0]))) * lam / (2 * math.pi * (rx[2, 1] - rx[0, 1]))
            sx, sy = float(np.clip(sx, -0.99, 0.99)), float(np.clip(sy, -0.99, 0.99))
            sf = math.sqrt(max(0.0, 1 - sx * sx - sy * sy))
            R = self.range_axis[ri]
            w = pos + R * (sf * f + sx * r + sy * u)
            pts.append([*w, self.vel_axis[di], 10 * math.log10(P[ri, di] / med), R])
        return np.asarray(pts, np.float32)             # x, y, z, v_radial, snr_db, range
