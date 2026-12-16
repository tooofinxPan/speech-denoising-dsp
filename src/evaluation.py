"""Objective quality metrics. All compare an estimate x_hat against the clean x
(both time-aligned, same length).

- Output SNR   10 log10( sum x^2 / sum (x - x_hat)^2 );  SNR improvement = out - in.
- Segmental SNR: mean over 32 ms frames of the per-frame SNR, each clipped to
  [-10, 35] dB (standard practice); tracks perceived quality better than global
  SNR because quiet frames count as much as loud ones.
- MSE          (1/N) sum (x - x_hat)^2.
- STOI         Short-Time Objective Intelligibility (Taal et al. 2011), 0..1,
  correlation of short-time 1/3-octave band envelopes; predicts intelligibility.
"""

from __future__ import annotations

import numpy as np
from pystoi import stoi as _stoi

EPS = 1e-12


def snr(x: np.ndarray, x_hat: np.ndarray) -> float:
    return float(10 * np.log10(np.sum(x ** 2) / (np.sum((x - x_hat) ** 2) + EPS)))


def segmental_snr(x: np.ndarray, x_hat: np.ndarray, frame: int = 512, hop: int = 256,
                  lo: float = -10.0, hi: float = 35.0, skip_silence_db: float = -40.0) -> float:
    """Segmental SNR over frames where the clean signal is active.

    Frames whose clean energy is more than |skip_silence_db| below the loudest frame
    are skipped (the SNR of a silent frame is undefined).
    """
    n = (len(x) - frame) // hop + 1
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    X, E = x[idx], (x - x_hat)[idx]
    ex = np.sum(X ** 2, axis=1)
    active = 10 * np.log10(ex / ex.max() + EPS) > skip_silence_db
    seg = 10 * np.log10(ex / (np.sum(E ** 2, axis=1) + EPS) + EPS)
    return float(np.mean(np.clip(seg[active], lo, hi)))


def mse(x: np.ndarray, x_hat: np.ndarray) -> float:
    return float(np.mean((x - x_hat) ** 2))


def stoi(x: np.ndarray, x_hat: np.ndarray, fs: int) -> float:
    return float(_stoi(x, x_hat, fs, extended=False))


def evaluate(x: np.ndarray, x_hat: np.ndarray, y: np.ndarray, fs: int) -> dict[str, float]:
    """All metrics for one enhanced signal; y is the noisy input (for improvements)."""
    in_snr = snr(x, y)
    out_snr = snr(x, x_hat)
    return {
        "snr_in": in_snr,
        "snr_out": out_snr,
        "snr_improvement": out_snr - in_snr,
        "segsnr_in": segmental_snr(x, y),
        "segsnr_out": segmental_snr(x, x_hat),
        "mse": mse(x, x_hat),
        "stoi_in": stoi(x, y, fs),
        "stoi_out": stoi(x, x_hat, fs),
    }
