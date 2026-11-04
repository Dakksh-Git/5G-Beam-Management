"""FMCW radar preprocessing for DeepSense6G (TI AWR2243, Scenario 9 configuration).

Each radar frame on disk is a raw complex ADC cube of shape (4, 256, 128):
4 receive antennas x 256 fast-time samples per chirp x 128 chirps per frame
(1 Tx active, B = 750 MHz, slope 15 MHz/us; max range ~45 m, max speed ~56 km/h).

The maps follow Demirhan & Alkhateeb, "Radar Aided 6G Beam Prediction: Deep Learning
Algorithms and Real-World Demonstration" (arXiv:2111.09676), which used this same
scenario:

- Range-angle:   range FFT over samples, clutter removal (subtract the mean over
  chirps, which removes static reflectors), zero-padded angle FFT over the 4
  antennas, magnitude, summed over chirps (their eq. 12).
- Range-velocity: range FFT over samples, velocity (Doppler) FFT over chirps,
  magnitude, summed over antennas (their eq. 13).

The paper found range-angle maps with a 64-point angle FFT the best radar input.
"""

import numpy as np

NUM_RX, NUM_SAMPLES, NUM_CHIRPS = 4, 256, 128
MAX_RANGE_M = 45.0  # paper, section V-A


def range_angle_map(cube: np.ndarray, angle_fft: int = 64, clutter_removal: bool = True) -> np.ndarray:
    """(4, 256, 128) complex cube -> (256 range bins, angle_fft angle bins) magnitude map.

    Angle bins are fftshifted so the middle bin is boresight and the axis runs
    monotonically in sin(angle).
    """
    x = np.fft.fft(cube, axis=1)  # range FFT over fast-time samples
    if clutter_removal:
        x = x - x.mean(axis=2, keepdims=True)  # static scene removal over chirps
    x = np.fft.fftshift(np.fft.fft(x, n=angle_fft, axis=0), axes=0)  # (angle, range, chirp)
    return np.abs(x).sum(axis=2).T.astype(np.float32)  # (range, angle)


def range_velocity_map(cube: np.ndarray) -> np.ndarray:
    """(4, 256, 128) complex cube -> (256 range bins, 128 velocity bins) magnitude map."""
    x = np.fft.fft(cube, axis=1)
    x = np.fft.fftshift(np.fft.fft(x, axis=2), axes=2)
    return np.abs(x).sum(axis=0).astype(np.float32)


def log_compress(maps: np.ndarray) -> np.ndarray:
    """Magnitude -> dB-like scale; radar returns span orders of magnitude."""
    return 20.0 * np.log10(maps + 1e-6)
