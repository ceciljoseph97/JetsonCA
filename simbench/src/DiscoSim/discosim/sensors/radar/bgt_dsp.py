"""BGT60TR13C live signal processing, vendored from AI-DISCO/4_code/Crossattention so DiscoSim runs standalone.

Sources (identical maths, keep in sync): range_doppler.py (DopplerAlgo: MTI, Blackman-Harris windows, zero-padded
range / Doppler FFTs), preprocessing.py (do_preprocessing / do_inference_processing: |RD| per antenna, min-max,
INTER_AREA resize to 32x32), radar_utils.py (process_raw_frame, rd_power_32). Range gating of the live tool is not
vendored (the simulator always passes max_range_m=None). discosim/tests/test_dsp_parity.py checks equality against
the originals when the Crossattention folder is present."""
from __future__ import annotations
import numpy as np


def _blackmanharris(num_samples: int) -> np.ndarray:
    n = np.arange(num_samples, dtype=np.float64)
    if num_samples == 1:
        return np.ones(1, dtype=np.float64)
    a0, a1, a2, a3 = 0.35875, 0.48829, 0.14128, 0.01168
    fac = n * (2.0 * np.pi / (num_samples - 1))
    return a0 - a1 * np.cos(fac) + a2 * np.cos(2.0 * fac) - a3 * np.cos(3.0 * fac)


class DopplerAlgo:
    """Range-Doppler map for one FMCW frame (per antenna) with a first-order MTI filter."""

    def __init__(self, config: dict, num_ant: int, mti_alpha: float = 0.8):
        self.num_chirps_per_frame = config["num_chirps_per_frame"]
        num_samples_per_chirp = config["num_samples_per_chirp"]
        self.range_window = _blackmanharris(num_samples_per_chirp).reshape(1, num_samples_per_chirp)
        self.doppler_window = _blackmanharris(self.num_chirps_per_frame).reshape(1, self.num_chirps_per_frame)
        self.mti_alpha = mti_alpha
        self.mti_history = np.zeros((self.num_chirps_per_frame, num_samples_per_chirp, num_ant))

    def compute_doppler_map(self, data: np.ndarray, i_ant: int):
        data = data - np.average(data)
        data_mti = data - self.mti_history[:, :, i_ant]
        self.mti_history[:, :, i_ant] = data * self.mti_alpha + self.mti_history[:, :, i_ant] * (1 - self.mti_alpha)
        fft1d = self.fft_spectrum(data_mti, self.range_window)
        fft1d = np.transpose(fft1d)
        fft1d = np.multiply(fft1d, self.doppler_window)
        zp2 = np.pad(fft1d, ((0, 0), (0, self.num_chirps_per_frame)), "constant")
        fft2d = np.fft.fft(zp2) / self.num_chirps_per_frame
        return np.fft.fftshift(fft2d, (1,))

    def fft_spectrum(self, mat, range_window):
        numchirps, chirpsamples = np.shape(mat)
        avgs = np.average(mat, 1).reshape(numchirps, 1)
        mat = mat - avgs
        mat = np.multiply(mat, range_window)
        zp1 = np.pad(mat, ((0, 0), (0, chirpsamples)), "constant")
        range_fft = np.fft.fft(zp1) / chirpsamples
        range_fft = 2 * range_fft[:, range(int(chirpsamples))]
        return range_fft


def do_preprocessing(range_doppler):
    from cv2 import INTER_AREA, resize
    maps = np.asarray(range_doppler)
    if np.iscomplexobj(maps):
        maps = np.abs(maps)
    range_doppler = np.abs(maps.astype(np.float32, copy=False))
    for index, channel in enumerate(range_doppler):
        cmin, cmax = np.min(channel), np.max(channel)
        range_doppler[index] = (channel - cmin) / (cmax - cmin) if cmax > cmin else channel - cmin
    range_doppler = np.transpose(range_doppler, (2, 1, 0))
    range_doppler = resize(range_doppler, dsize=(32, 32), interpolation=INTER_AREA)
    return np.transpose(range_doppler, (2, 1, 0))


def do_inference_processing(range_doppler, **_):
    import torch
    return torch.unsqueeze(torch.from_numpy(do_preprocessing(range_doppler)).float(), 0)


def rd_power_32(antenna_maps) -> np.ndarray:
    import cv2
    power = np.abs(np.asarray(antenna_maps)) ** 2
    power = np.transpose(power, (2, 1, 0)).astype(np.float32)
    power = cv2.resize(power, dsize=(32, 32), interpolation=cv2.INTER_AREA)
    if power.ndim == 2:
        power = power[:, :, None]
    return np.ascontiguousarray(np.transpose(power, (2, 1, 0)))


def process_raw_frame(raw, algo: DopplerAlgo, num_rx: int, *, radar_profile="safe", min_range_m=0.0, max_range_m=None,
                      return_power=False):
    """raw [rx, chirps, samples] -> (3, 32, 32) min-max tensor exactly as the live tool feeds the models."""
    import torch
    if max_range_m is not None:
        raise NotImplementedError("range gating of the live tool is not vendored; pass max_range_m=None")
    antenna_maps = [algo.compute_doppler_map(raw[i, :, :], i) for i in range(num_rx)]
    tensor = do_inference_processing(antenna_maps).squeeze(0).cpu()
    if return_power:
        return tensor, torch.from_numpy(rd_power_32(antenna_maps))
    return tensor
