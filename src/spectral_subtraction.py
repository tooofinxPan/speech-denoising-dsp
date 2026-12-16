"""Method 2 — Spectral subtraction (Boll 1979; Berouti et al. 1979).

Because x and v are uncorrelated, in each STFT bin

    E|Y|^2 = |X|^2 + lambda_d,   lambda_d[k] = noise power spectrum.

Power spectral subtraction estimates the clean power as

    |X_hat|^2 = |Y|^2 - alpha * lambda_d           if that is > beta * lambda_d
              = beta * lambda_d                     otherwise (spectral floor)

and keeps the noisy phase:  X_hat = |X_hat| e^{j angle(Y)}.

- alpha >= 1 (over-subtraction) removes more noise peaks but distorts speech.
  Berouti's rule makes it depend on the frame's a posteriori SNR:
      alpha = alpha0 - (3/20) * SNR_frame_dB,   clipped to [1, alpha0 + 0.75]
  i.e. subtract more in noise-dominated frames, less in speech frames.
- beta > 0 (floor) fills the "holes" whose random isolated peaks would
  otherwise be heard as musical noise.

The equivalent gain applied to Y is G = sqrt(|X_hat|^2 / |Y|^2).
lambda_d is estimated once from the noise-only lead-in (stationarity assumption).
"""

from __future__ import annotations

import numpy as np

from stft import stft, istft, noise_psd_from_initial_frames

EPS = 1e-12


def spectral_subtraction(y: np.ndarray, fs: int, n_fft: int = 512, hop: int = 256,
                         noise_only_s: float = 0.25, alpha0: float = 4.0,
                         beta: float = 0.01, berouti: bool = True,
                         return_gain: bool = False):
    Y = stft(y, n_fft, hop)
    P = np.abs(Y) ** 2
    lam = noise_psd_from_initial_frames(Y, noise_only_s, fs, n_fft, hop)[:, None]

    if berouti:
        snr_frame = 10 * np.log10(P.sum(axis=0) / (lam.sum() + EPS) + EPS)   # per frame
        alpha = np.clip(alpha0 - 0.15 * snr_frame, 1.0, alpha0 + 0.75)[None, :]
        # SNR -5 dB -> alpha0+0.75 ; SNR 20 dB -> alpha0-3 (=1 for alpha0=4)
    else:
        alpha = alpha0

    Px = np.maximum(P - alpha * lam, beta * lam)
    G = np.sqrt(Px / (P + EPS))
    x_hat = istft(G * Y, len(y), n_fft, hop)
    return (x_hat, G) if return_gain else x_hat
