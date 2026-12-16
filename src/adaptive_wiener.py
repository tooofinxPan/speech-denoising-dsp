"""Method 4 — Adaptive Wiener filter.

Identical gain rule to Method 3 (decision-directed Wiener, `wiener_gain_dd`);
the only difference is the noise PSD:

    Method 3: lambda_d[k]      fixed, from the 0.25 s noise-only lead-in
    Method 4: lambda_d[k, m]   initialised the same way, then tracked every
                               frame with the SPP-MMSE estimator

Keeping everything else equal isolates the effect of adaptive noise
estimation (RQ3).

`oracle_noise_wiener` replaces the tracker with the smoothed periodogram of the
true noise — an upper bound on what better noise tracking could achieve.
"""

from __future__ import annotations

import numpy as np

from stft import stft, istft, noise_psd_from_initial_frames
from wiener_filter import wiener_gain_dd
from noise_estimation import spp_mmse_noise_psd, smoothed_periodogram


def adaptive_wiener(y: np.ndarray, fs: int, n_fft: int = 512, hop: int = 256,
                    noise_only_s: float = 0.25, a: float = 0.98, xi_min_db: float = -25.0,
                    g_min: float = 0.0, track_alpha: float = 0.8, xi_h1_db: float = 15.0,
                    alpha_up: float | None = None, floor_frames: int | None = None,
                    floor_bias: float = 1.0, floor_feedback: bool = True,
                    switch_alpha: float | None = None, switch_db: float = 6.0,
                    reset_alpha: float | None = None, reset_db: float = 4.5,
                    return_noise: bool = False):
    """Dual-rate tracking options:
    alpha_up / floor_* : see noise_estimation.spp_mmse_noise_psd.
    switch_alpha       : run a second, fast tracker (smoothing switch_alpha) in
                         parallel. In frames where its BROADBAND power exceeds the
                         slow tracker's by more than switch_db, the noise level is
                         judged to have jumped and the fast estimate is used.
                         Speech rarely raises the estimate across the whole band,
                         so the switch should stay off during speech.
    reset_alpha/_db    : same idea, but the slow tracker is RESET to the fast one
                         when the jump is detected (no fall-back); see
                         noise_estimation.spp_mmse_noise_psd.
    """
    Y = stft(y, n_fft, hop)
    P = np.abs(Y) ** 2
    lam0 = noise_psd_from_initial_frames(Y, noise_only_s, fs, n_fft, hop)
    lam = spp_mmse_noise_psd(P, lam0, alpha=track_alpha, xi_h1_db=xi_h1_db,
                             alpha_up=alpha_up, floor_frames=floor_frames, floor_bias=floor_bias,
                             floor_feedback=floor_feedback,
                             reset_alpha=reset_alpha, reset_db=reset_db)
    if switch_alpha is not None:
        lam_fast = spp_mmse_noise_psd(P, lam0, alpha=switch_alpha, xi_h1_db=xi_h1_db)
        r_db = 10 * np.log10(lam_fast.sum(axis=0) / lam.sum(axis=0))
        jump = r_db > switch_db
        lam = np.where(jump[None, :], lam_fast, lam)
    G = wiener_gain_dd(P, lam, a, xi_min_db, g_min)
    x_hat = istft(G * Y, len(y), n_fft, hop)
    return (x_hat, lam) if return_noise else x_hat


def oracle_noise_wiener(y: np.ndarray, v: np.ndarray, n_fft: int = 512, hop: int = 256,
                        a: float = 0.98, xi_min_db: float = -25.0, g_min: float = 0.0,
                        smooth: float = 0.8) -> np.ndarray:
    """Wiener with the true (smoothed) noise PSD — not realizable, reference only."""
    Y = stft(y, n_fft, hop)
    lam = smoothed_periodogram(stft(v, n_fft, hop), smooth)
    G = wiener_gain_dd(np.abs(Y) ** 2, lam, a, xi_min_db, g_min)
    return istft(G * Y, len(y), n_fft, hop)
