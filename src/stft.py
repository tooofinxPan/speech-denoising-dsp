"""Short-Time Fourier Transform (STFT) and its inverse, implemented from scratch.

Analysis (frame m, bin k):

    Y[m, k] = sum_{n=0}^{N-1} y[n + mR] w[n] e^{-j 2 pi k n / N}

N = n_fft (frame length), R = hop, w = periodic Hann window.

Synthesis — weighted overlap-add (WOLA): each frame is inverse-FFT'd,
multiplied by the synthesis window w again, overlap-added, and divided by
sum_m w^2[n - mR]. For a Hann window with R = N/2 (or N/4) that sum is
constant, so ISTFT(STFT(y)) = y exactly when the spectrum is unmodified.
When the spectrum *is* modified (denoising gains), the synthesis window
smooths frame-boundary discontinuities.

Only bins k = 0 .. N/2 are kept (real input => conjugate-symmetric spectrum).
"""

from __future__ import annotations

import numpy as np


def hann(n_fft: int) -> np.ndarray:
    """Periodic Hann window w[n] = 0.5 - 0.5 cos(2 pi n / N), n = 0..N-1."""
    n = np.arange(n_fft)
    return 0.5 - 0.5 * np.cos(2 * np.pi * n / n_fft)


def stft(y: np.ndarray, n_fft: int = 512, hop: int = 256) -> np.ndarray:
    """Return complex STFT of shape (n_fft//2 + 1, n_frames).

    The signal is zero-padded by (n_fft - hop) at the start and enough at the
    end so that every input sample is covered by the same number of frames
    (needed for exact reconstruction at the edges).
    """
    pad = n_fft - hop
    n_frames = int(np.ceil((len(y) + pad) / hop))
    total = (n_frames - 1) * hop + n_fft
    yp = np.zeros(total)
    yp[pad:pad + len(y)] = y

    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = yp[idx] * hann(n_fft)[None, :]
    return np.fft.rfft(frames, axis=1).T


def istft(Y: np.ndarray, length: int, n_fft: int = 512, hop: int = 256) -> np.ndarray:
    """Inverse STFT by weighted overlap-add; returns exactly `length` samples."""
    w = hann(n_fft)
    frames = np.fft.irfft(Y.T, n=n_fft, axis=1) * w[None, :]
    n_frames = frames.shape[0]
    total = (n_frames - 1) * hop + n_fft
    out = np.zeros(total)
    wsum = np.zeros(total)
    for m in range(n_frames):
        out[m * hop:m * hop + n_fft] += frames[m]
        wsum[m * hop:m * hop + n_fft] += w ** 2
    out /= np.maximum(wsum, 1e-8)
    pad = n_fft - hop
    return out[pad:pad + length]


def initial_noise_frames(n_samples_noise_only: int, n_fft: int = 512, hop: int = 256) -> slice:
    """Frames that lie entirely inside the first `n_samples_noise_only` input samples.

    Frames overlapping the start-padding are excluded so the noise estimate is
    not biased low by zeros.
    """
    pad = n_fft - hop
    first = int(np.ceil(pad / hop))                     # first frame with no padding
    last = (pad + n_samples_noise_only - n_fft) // hop  # last frame fully inside
    return slice(first, max(last + 1, first + 1))


def noise_psd_from_initial_frames(Y: np.ndarray, noise_only_s: float, fs: int,
                                  n_fft: int = 512, hop: int = 256) -> np.ndarray:
    """Noise power spectrum lambda_d[k] = mean_m |Y[m,k]|^2 over the noise-only lead-in.

    This is the *fixed* noise estimate used by Methods 2 and 3 — it assumes the
    noise is stationary for the rest of the utterance.
    """
    sl = initial_noise_frames(int(noise_only_s * fs), n_fft, hop)
    return np.mean(np.abs(Y[:, sl]) ** 2, axis=1)
