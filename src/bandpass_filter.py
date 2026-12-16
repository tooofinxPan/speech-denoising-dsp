"""Method 1 — Butterworth bandpass filter (baseline).

Telephone-band speech occupies roughly 300-3400 Hz. A bandpass filter removes
noise energy outside that band but, being a fixed LTI filter, cannot remove
noise that overlaps the speech band — which is why it is the baseline.

Design: analog Butterworth prototype |H(jW)|^2 = 1 / (1 + (W/Wc)^(2N)),
mapped to digital by the bilinear transform (scipy.signal.butter does the
frequency pre-warping). A bandpass of prototype order N has order 2N.

Filtering is done forward and backward (filtfilt): the effective response is
|H(e^jw)|^2 with zero phase, so the output is time-aligned with the clean
reference — important for MSE/SNR metrics.
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def design_bandpass(fs: int, low_hz: float = 300.0, high_hz: float = 3400.0,
                    order: int = 4) -> np.ndarray:
    """Return second-order sections (SOS) of a Butterworth bandpass.

    SOS (cascaded biquads) is used instead of (b, a) polynomials because
    high-order IIR filters in direct form are numerically fragile.
    """
    return signal.butter(order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")


def bandpass_denoise(y: np.ndarray, fs: int, low_hz: float = 300.0,
                     high_hz: float = 3400.0, order: int = 4) -> np.ndarray:
    """Zero-phase bandpass filtering of the noisy signal."""
    sos = design_bandpass(fs, low_hz, high_hz, order)
    return signal.sosfiltfilt(sos, y)


def frequency_response(fs: int, n_points: int = 4096, **kw):
    """(f, H) of the single-pass filter; the filtfilt magnitude is |H|^2."""
    sos = design_bandpass(fs, **kw)
    f, H = signal.sosfreqz(sos, worN=n_points, fs=fs)
    return f, H
