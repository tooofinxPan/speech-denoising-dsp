"""Method 3 — Wiener filter in the STFT domain.

The Wiener filter is the linear MMSE estimator: it minimizes E|X - G Y|^2.
For uncorrelated x and v, per frequency bin,

    G_k = lambda_x[k] / (lambda_x[k] + lambda_d[k]) = xi_k / (1 + xi_k),

where xi_k = lambda_x / lambda_d is the *a priori* SNR. lambda_x is unknown,
so xi is estimated with the decision-directed rule (Ephraim & Malah 1984):

    gamma[m,k] = |Y[m,k]|^2 / lambda_d[k]                        (a posteriori SNR)
    xi[m,k]    = a * |X_hat[m-1,k]|^2 / lambda_d[k]
               + (1 - a) * max(gamma[m,k] - 1, 0)

The first term recycles the previous frame's clean estimate; with a ~ 0.98
xi changes smoothly across frames, which strongly reduces musical noise
compared with spectral subtraction. A gain floor G_min limits speech
distortion in very low-SNR bins.

`wiener_gain_dd` takes the noise PSD as an (n_bins, n_frames) array, so the
same gain rule is reused by Method 4 with a *time-varying* noise estimate.
Method 3 passes a constant one estimated from the noise-only lead-in.
"""

from __future__ import annotations

import numpy as np

from stft import stft, istft, noise_psd_from_initial_frames

EPS = 1e-12


def wiener_gain_dd(P: np.ndarray, lam: np.ndarray, a: float = 0.98,
                   xi_min_db: float = -25.0, g_min: float = 0.0) -> np.ndarray:
    """Decision-directed Wiener gain.

    P   : |Y|^2, shape (K, M)
    lam : noise PSD, shape (K, M) or (K, 1)
    """
    K, M = P.shape
    lam = np.broadcast_to(lam, (K, M))
    xi_min = 10 ** (xi_min_db / 10)
    G = np.empty((K, M))
    X2_prev = np.zeros(K)
    for m in range(M):
        gamma = P[:, m] / (lam[:, m] + EPS)
        xi = a * X2_prev / (lam[:, m] + EPS) + (1 - a) * np.maximum(gamma - 1, 0)
        xi = np.maximum(xi, xi_min)
        G[:, m] = np.maximum(xi / (1 + xi), g_min)
        X2_prev = G[:, m] ** 2 * P[:, m]
    return G


def wiener_filter(y: np.ndarray, fs: int, n_fft: int = 512, hop: int = 256,
                  noise_only_s: float = 0.25, a: float = 0.98,
                  xi_min_db: float = -25.0, g_min: float = 0.0,
                  return_gain: bool = False):
    Y = stft(y, n_fft, hop)
    P = np.abs(Y) ** 2
    lam = noise_psd_from_initial_frames(Y, noise_only_s, fs, n_fft, hop)[:, None]
    G = wiener_gain_dd(P, lam, a, xi_min_db, g_min)
    x_hat = istft(G * Y, len(y), n_fft, hop)
    return (x_hat, G) if return_gain else x_hat
