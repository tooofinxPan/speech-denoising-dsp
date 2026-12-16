"""Phase 1 — signal preparation.

Additive noise model used throughout the project:

    y[n] = x[n] + v[n]

x[n] is clean speech, v[n] is background noise scaled so that the
mixture has a prescribed input SNR:

    SNR_dB = 10 log10( sum x[n]^2 / sum v[n]^2 )

Given an unscaled noise segment d[n], the scale factor is

    alpha = sqrt( P_x / (P_d * 10^(SNR_dB/10)) ),   v[n] = alpha * d[n]

where P_x, P_d are the mean powers of x and d.
"""

from __future__ import annotations

import numpy as np
import librosa
import soundfile as sf

FS = 16_000          # project-wide sampling rate (Hz)
EPS = 1e-12


# ---------------------------------------------------------------- I/O
def load_audio(path, fs: int = FS) -> np.ndarray:
    """Load any audio file as mono float64, resampled to `fs`."""
    x, _ = librosa.load(path, sr=fs, mono=True)
    return x.astype(np.float64)


def save_audio(path, x: np.ndarray, fs: int = FS) -> None:
    """Write 16-bit PCM WAV. Caller is responsible for |x| <= 1."""
    sf.write(path, np.asarray(x, dtype=np.float64), fs, subtype="PCM_16")


# ---------------------------------------------------------------- power / SNR
def power(x: np.ndarray) -> float:
    """Mean power (1/N) sum x[n]^2."""
    return float(np.mean(np.square(x)))


def snr_db(clean: np.ndarray, noise: np.ndarray) -> float:
    """SNR of a clean signal relative to an additive error/noise signal."""
    return 10.0 * np.log10(power(clean) / (power(noise) + EPS))


# ---------------------------------------------------------------- noise sources
def white_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Zero-mean, unit-variance Gaussian white noise (flat PSD)."""
    return rng.standard_normal(n)


def noise_segment(noise: np.ndarray, n: int, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Random length-n excerpt of a longer noise recording (tiled if too short).

    Returns the excerpt and its start offset (so the mix is reproducible).
    """
    if len(noise) < n:
        noise = np.tile(noise, int(np.ceil(n / len(noise))) + 1)
    start = int(rng.integers(0, len(noise) - n + 1))
    return noise[start:start + n].copy(), start


# ---------------------------------------------------------------- mixing
def mix_at_snr(clean: np.ndarray, noise: np.ndarray, target_snr_db: float,
               peak_limit: float = 0.99) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale `noise` so that clean+noise has exactly `target_snr_db`.

    If the mixture would clip when saved, clean, noise and mixture are all
    multiplied by the same gain, which leaves the SNR unchanged.

    Returns (noisy, clean, scaled_noise) — all the same length.
    """
    assert len(clean) == len(noise), "clean and noise must have equal length"
    alpha = np.sqrt(power(clean) / (power(noise) * 10 ** (target_snr_db / 10) + EPS))
    v = alpha * noise
    y = clean + v

    peak = np.max(np.abs(y))
    if peak > peak_limit:
        g = peak_limit / peak
        y, clean, v = y * g, clean * g, v * g
    return y, clean.copy(), v


def pad_leading_silence(x: np.ndarray, seconds: float, fs: int = FS) -> np.ndarray:
    """Prepend digital silence to the clean utterance.

    After mixing, this region contains noise only. Methods 2-4 initialise their
    noise PSD from it; Methods 2-3 then keep it fixed, Method 4 keeps tracking.
    """
    return np.concatenate([np.zeros(int(round(seconds * fs))), x])


def apply_level_step(noise: np.ndarray, step_db: float, t_step: int,
                     ramp: int = 800) -> np.ndarray:
    """Controlled non-stationarity: noise level jumps by `step_db` at sample t_step.

    A short raised-cosine ramp (default 50 ms) avoids a click. Simulates e.g. a
    train arriving. The overall SNR is set afterwards by `mix_at_snr`.
    """
    g = np.ones(len(noise))
    hi = 10 ** (step_db / 20)
    r = np.clip((np.arange(len(noise)) - t_step) / ramp, 0, 1)
    g = 1 + (hi - 1) * 0.5 * (1 - np.cos(np.pi * r))
    return noise * g


def normalize_rms(x: np.ndarray, target_dbfs: float = -25.0) -> np.ndarray:
    """Normalize clean speech to a common loudness so files are comparable."""
    rms = np.sqrt(power(x)) + EPS
    return x * (10 ** (target_dbfs / 20) / rms)
