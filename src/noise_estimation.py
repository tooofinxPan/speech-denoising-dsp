"""Noise power spectral density (PSD) estimation.

Methods 2-3 use a *fixed* estimate from the noise-only lead-in:
    lambda_d[k] = mean_m |Y[m,k]|^2,   m in lead-in frames.
That is optimal for stationary noise but goes stale as soon as the noise
level or spectrum changes (subway announcements, crowd babble).

Method 4 tracks lambda_d[k, m] frame by frame with the SPP-based MMSE
estimator of Gerkmann & Hendriks (2012), "Unbiased MMSE-based noise power
estimation with low complexity and low tracking delay", IEEE TASLP 20(4).

For each frame m and bin k:

 1. A posteriori SNR against the previous estimate:
        gamma = |Y|^2 / lambda[m-1]
 2. Speech presence probability (SPP), using a fixed "typical speech" prior
    SNR xi_H1 (15 dB) and equal priors P(H0) = P(H1):
        P(H1 | Y) = 1 / (1 + (1 + xi_H1) * exp(-gamma * xi_H1 / (1 + xi_H1)))
 3. MMSE estimate of the noise periodogram given the SPP:
        E{|N|^2 | Y} = (1 - P(H1|Y)) |Y|^2 + P(H1|Y) lambda[m-1]
    -> where speech is unlikely, take the observation; where speech is likely,
       keep the old estimate.
 4. Recursive smoothing:
        lambda[m] = alpha * lambda[m-1] + (1 - alpha) * E{|N|^2 | Y}
 5. Stagnation guard: if the time-smoothed SPP stays above 0.99 (e.g. noise
    level jumped up and now looks like "speech" forever), P(H1|Y) is capped
    at 0.99 so the estimate can still climb.

Unlike minimum-statistics trackers, this needs no bias compensation and
reacts within a few frames.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def spp_mmse_noise_psd(P: np.ndarray, lam0: np.ndarray, alpha: float = 0.8,
                       xi_h1_db: float = 15.0, alpha_up: float | None = None,
                       floor_frames: int | None = None, floor_bias: float = 1.0,
                       floor_smooth: float = 0.7, floor_feedback: bool = True,
                       reset_alpha: float | None = None, reset_db: float = 4.5,
                       return_spp: bool = False):
    """Track the noise PSD.

    P    : |Y|^2, shape (K, M)
    lam0 : initial noise PSD, shape (K,)
    Returns lambda of shape (K, M) (and the SPP map if requested).

    Dual-rate options (Phase 3 improvement; both off by default = original method):

    alpha_up     : asymmetric smoothing. Use `alpha_up` (fast) when the new noise
                   periodogram estimate is above the current estimate and `alpha`
                   (slow) otherwise.
    floor_frames : minimum-statistics floor. Keep a smoothed periodogram
                       S[m] = floor_smooth * S[m-1] + (1 - floor_smooth) |Y[m]|^2
                   and its minimum over the last `floor_frames` frames. Speech has
                   pauses, so that minimum is a lower bound on the noise level
                   (biased low; `floor_bias` compensates). Then
                       lambda[m] = max(lambda_SPP[m], floor_bias * min S)
                   -> if the noise level jumps up, lambda follows within
                   ~floor_frames frames instead of crawling up at rate (1-alpha).
    floor_feedback: if True the floored value is also the recursion state; if
                   False the floor only clips the output.
    reset_alpha  : dual-rate with reset. A second, fast tracker (smoothing
                   reset_alpha) runs alongside. When its BROADBAND power exceeds the
                   slow tracker's by more than reset_db, the noise level is judged to
                   have jumped and the slow tracker's state is reset to the fast one
                   (it then continues slowly from the new level, so it cannot fall
                   back to the stale value). Speech rarely raises the estimate across
                   the whole band, so resets should not fire during speech.
    """
    K, M = P.shape
    xi = 10 ** (xi_h1_db / 10)
    c = xi / (1 + xi)
    lam = np.empty((K, M))
    spp = np.empty((K, M))
    prev = np.maximum(lam0.astype(float), EPS)
    p_bar = np.full(K, 0.5)
    if reset_alpha is not None:
        prev_f = prev.copy()
        p_bar_f = p_bar.copy()
        thr = 10 ** (reset_db / 10)
    if floor_frames:
        S = prev.copy()
        hist = np.full((floor_frames, K), np.inf)
    for m in range(M):
        gamma = P[:, m] / prev
        ph1 = 1.0 / (1.0 + (1 + xi) * np.exp(-np.minimum(gamma * c, 700)))
        p_bar = 0.9 * p_bar + 0.1 * ph1
        ph1 = np.where(p_bar > 0.99, np.minimum(ph1, 0.99), ph1)
        n2 = (1 - ph1) * P[:, m] + ph1 * prev
        if alpha_up is None:
            prev = alpha * prev + (1 - alpha) * n2
        else:
            a = np.where(n2 > prev, alpha_up, alpha)
            prev = a * prev + (1 - a) * n2
        if reset_alpha is not None:
            g_f = P[:, m] / prev_f
            ph1_f = 1.0 / (1.0 + (1 + xi) * np.exp(-np.minimum(g_f * c, 700)))
            p_bar_f = 0.9 * p_bar_f + 0.1 * ph1_f
            ph1_f = np.where(p_bar_f > 0.99, np.minimum(ph1_f, 0.99), ph1_f)
            prev_f = reset_alpha * prev_f + (1 - reset_alpha) * ((1 - ph1_f) * P[:, m] + ph1_f * prev_f)
            if prev_f.sum() > thr * prev.sum():
                prev = prev_f.copy()
        if floor_frames:
            S = floor_smooth * S + (1 - floor_smooth) * P[:, m]
            hist[m % floor_frames] = S
            if m >= floor_frames - 1:          # window full
                fl = floor_bias * hist.min(axis=0)
                if floor_feedback:
                    prev = np.maximum(prev, fl)
                    lam[:, m] = prev
                else:
                    lam[:, m] = np.maximum(prev, fl)
            else:
                lam[:, m] = prev
        else:
            lam[:, m] = prev
        spp[:, m] = ph1
    return (lam, spp) if return_spp else lam


def smoothed_periodogram(V: np.ndarray, alpha: float = 0.8) -> np.ndarray:
    """First-order recursive smoothing of |V|^2 along time.

    Applied to the TRUE noise STFT, this gives the 'oracle' time-varying noise
    PSD — the best any tracker could do. Used as an upper bound and as the
    reference for noise-tracking error.
    """
    P = np.abs(V) ** 2
    out = np.empty_like(P)
    out[:, 0] = P[:, 0]
    for m in range(1, P.shape[1]):
        out[:, m] = alpha * out[:, m - 1] + (1 - alpha) * P[:, m]
    return out


def log_error_db(lam_est: np.ndarray, lam_ref: np.ndarray) -> dict[str, float]:
    """Noise-tracking accuracy, split into over- and under-estimation (dB).

    LogErr = mean |10 log10(lam_est / lam_ref)|. Over-estimation suppresses
    speech; under-estimation leaves residual noise.
    """
    d = 10 * np.log10((np.broadcast_to(lam_est, lam_ref.shape) + EPS) / (lam_ref + EPS))
    return {"logerr_db": float(np.mean(np.abs(d))),
            "logerr_over_db": float(np.mean(np.maximum(d, 0))),
            "logerr_under_db": float(np.mean(np.maximum(-d, 0)))}
