# Summary tables (test set, tuned parameters)

## SNR improvement (dB), averaged over input SNR

| method | white | subway | crowd | all |
|---|---|---|---|---|
| M1 Bandpass | -0.04 | 2.89 | 1.64 | 1.50 |
| M2 Spectral subtraction | 7.93 | 6.40 | 4.11 | 6.15 |
| M3 Wiener | 8.23 | 7.04 | 4.40 | 6.55 |
| M4 Adaptive Wiener | 7.70 | 6.73 | 4.28 | 6.24 |
| Oracle-noise Wiener | 8.53 | 7.98 | 6.20 | 7.57 |

## Segmental SNR improvement (dB), averaged over input SNR

| method | white | subway | crowd | all |
|---|---|---|---|---|
| M1 Bandpass | -0.03 | 2.28 | 1.47 | 1.24 |
| M2 Spectral subtraction | 6.60 | 5.54 | 3.67 | 5.27 |
| M3 Wiener | 6.97 | 5.92 | 3.88 | 5.59 |
| M4 Adaptive Wiener | 6.40 | 5.69 | 3.75 | 5.28 |
| Oracle-noise Wiener | 7.53 | 6.90 | 5.37 | 6.60 |

## STOI change (enhanced − noisy), averaged over input SNR

| method | white | subway | crowd | all |
|---|---|---|---|---|
| M1 Bandpass | +0.000 | +0.000 | +0.000 | +0.000 |
| M2 Spectral subtraction | +0.013 | +0.010 | -0.019 | +0.001 |
| M3 Wiener | +0.015 | +0.015 | -0.015 | +0.005 |
| M4 Adaptive Wiener | +0.015 | +0.015 | -0.007 | +0.008 |
| Oracle-noise Wiener | +0.024 | +0.027 | +0.006 | +0.019 |

## MSE (×1e-4), averaged over input SNR

| method | white | subway | crowd | all |
|---|---|---|---|---|
| M1 Bandpass | 23.17 | 11.03 | 15.79 | 16.66 |
| M2 Spectral subtraction | 2.48 | 4.19 | 8.40 | 5.02 |
| M3 Wiener | 2.33 | 3.64 | 7.83 | 4.60 |
| M4 Adaptive Wiener | 2.53 | 3.67 | 8.29 | 4.83 |
| Oracle-noise Wiener | 2.11 | 2.69 | 4.57 | 3.12 |

## SNR improvement (dB) by input SNR, averaged over noise types

| method | -5 | 0 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| M1 Bandpass | 2.36 | 2.39 | 2.37 | 1.79 | -1.42 |
| M2 Spectral subtraction | 8.64 | 7.27 | 6.53 | 5.20 | 3.10 |
| M3 Wiener | 9.02 | 7.68 | 6.88 | 5.69 | 3.49 |
| M4 Adaptive Wiener | 8.68 | 7.71 | 6.67 | 5.54 | 2.57 |
| Oracle-noise Wiener | 10.42 | 9.13 | 7.75 | 6.46 | 4.09 |

## STOI by input SNR, averaged over noise types

| method | -5 | 0 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| (noisy input) | 0.616 | 0.732 | 0.830 | 0.894 | 0.967 |
| M1 Bandpass | 0.616 | 0.732 | 0.830 | 0.894 | 0.967 |
| M2 Spectral subtraction | 0.593 | 0.735 | 0.841 | 0.907 | 0.969 |
| M3 Wiener | 0.612 | 0.741 | 0.840 | 0.904 | 0.968 |
| M4 Adaptive Wiener | 0.618 | 0.746 | 0.843 | 0.904 | 0.967 |
| Oracle-noise Wiener | 0.636 | 0.762 | 0.855 | 0.912 | 0.970 |

## RQ2 — STFT parameters: SNR improvement (dB)

| frame / overlap | M2 Spectral subtraction | M3 Wiener | M4 Adaptive Wiener |
|---|---|---|---|
| 16 ms / 50% | 5.67 | 6.41 | 5.26 |
| 16 ms / 75% | 5.96 | 6.36 | 3.28 |
| 32 ms / 50% | 6.15 | 6.55 | 6.24 |
| 32 ms / 75% | 6.51 | 6.69 | 5.98 |
| 64 ms / 50% | 6.05 | 6.13 | 6.29 |
| 64 ms / 75% | 6.48 | 6.36 | 6.37 |

## RQ2 — STFT parameters: STOI change

| frame / overlap | M2 Spectral subtraction | M3 Wiener | M4 Adaptive Wiener |
|---|---|---|---|
| 16 ms / 50% | -0.012 | -0.001 | -0.010 |
| 16 ms / 75% | -0.009 | -0.003 | -0.029 |
| 32 ms / 50% | +0.001 | +0.005 | +0.008 |
| 32 ms / 75% | +0.006 | +0.008 | +0.006 |
| 64 ms / 50% | +0.009 | +0.004 | +0.009 |
| 64 ms / 75% | +0.016 | +0.010 | +0.015 |

## RQ3 — controlled noise-level steps: SNR improvement (dB)

| method | subway +0 dB | subway +6 dB | subway +12 dB | white +0 dB | white +6 dB | white +12 dB |
|---|---|---|---|---|---|---|
| M3 Wiener | 7.23 | 3.88 | 1.06 | 8.50 | 4.36 | 1.11 |
| M4 Adaptive Wiener | 7.18 | 6.09 | 4.69 | 8.21 | 7.55 | 5.76 |
| M4 single-rate (ablation) | 7.19 | 6.08 | 3.34 | 8.21 | 7.55 | 4.17 |
| Oracle-noise Wiener | 8.25 | 8.13 | 8.22 | 8.76 | 8.95 | 9.15 |

## Paired Wilcoxon signed-rank tests (Holm-corrected over all tests)

Pairs = utterance × input SNR. mean_diff = first − second.

| comparison | condition | metric | n_pairs | mean_diff | win_rate | p_holm | significant_0.05 |
|---|---|---|---|---|---|---|---|
| M2_spectral_sub vs M1_bandpass | white | snr_improvement | 50 | 7.97 | 1 | 5.33e-14 | True |
| M3_wiener vs M2_spectral_sub | white | snr_improvement | 50 | 0.293 | 0.92 | 1.1e-10 | True |
| M4_adaptive_wiener vs M3_wiener | white | snr_improvement | 50 | -0.522 | 0.06 | 3.07e-11 | True |
| M2_spectral_sub vs M1_bandpass | white | d_stoi | 50 | 0.0127 | 0.8 | 0.000316 | True |
| M3_wiener vs M2_spectral_sub | white | d_stoi | 50 | 0.00189 | 0.5 | 1 | False |
| M4_adaptive_wiener vs M3_wiener | white | d_stoi | 50 | 0.000125 | 0.5 | 1 | False |
| M2_spectral_sub vs M1_bandpass | subway | snr_improvement | 50 | 3.51 | 1 | 5.33e-14 | True |
| M3_wiener vs M2_spectral_sub | subway | snr_improvement | 50 | 0.642 | 0.98 | 6.96e-13 | True |
| M4_adaptive_wiener vs M3_wiener | subway | snr_improvement | 50 | -0.312 | 0.32 | 0.389 | False |
| M2_spectral_sub vs M1_bandpass | subway | d_stoi | 50 | 0.00962 | 0.84 | 0.000602 | True |
| M3_wiener vs M2_spectral_sub | subway | d_stoi | 50 | 0.0057 | 0.62 | 0.0398 | True |
| M4_adaptive_wiener vs M3_wiener | subway | d_stoi | 50 | -0.000161 | 0.42 | 1 | False |
| M2_spectral_sub vs M1_bandpass | crowd | snr_improvement | 50 | 2.47 | 0.98 | 8.51e-10 | True |
| M3_wiener vs M2_spectral_sub | crowd | snr_improvement | 50 | 0.287 | 0.94 | 1.74e-08 | True |
| M4_adaptive_wiener vs M3_wiener | crowd | snr_improvement | 50 | -0.122 | 0.5 | 1 | False |
| M2_spectral_sub vs M1_bandpass | crowd | d_stoi | 50 | -0.0189 | 0.36 | 0.00536 | True |
| M3_wiener vs M2_spectral_sub | crowd | d_stoi | 50 | 0.00403 | 0.52 | 1 | False |
| M4_adaptive_wiener vs M3_wiener | crowd | d_stoi | 50 | 0.00793 | 0.66 | 0.0306 | True |
| M4_adaptive_wiener vs M3_wiener | subway step +0 dB | snr_improvement | 30 | -0.0524 | 0.433 | 1 | False |
| M4_adaptive_wiener vs M4_single_rate | subway step +0 dB | snr_improvement | 30 | -0.0117 | 0 | 1 | False |
| M4_adaptive_wiener vs M3_wiener | subway step +6 dB | snr_improvement | 30 | 2.21 | 1 | 4.28e-08 | True |
| M4_adaptive_wiener vs M4_single_rate | subway step +6 dB | snr_improvement | 30 | 0.00838 | 0.1 | 1 | False |
| M4_adaptive_wiener vs M3_wiener | subway step +12 dB | snr_improvement | 30 | 3.63 | 1 | 4.28e-08 | True |
| M4_adaptive_wiener vs M4_single_rate | subway step +12 dB | snr_improvement | 30 | 1.35 | 0.967 | 4.36e-05 | True |
| M4_adaptive_wiener vs M3_wiener | white step +0 dB | snr_improvement | 30 | -0.286 | 0.0667 | 2.95e-06 | True |
| M4_adaptive_wiener vs M4_single_rate | white step +0 dB | snr_improvement | 30 | 0 | 0 | 1 | False |
| M4_adaptive_wiener vs M3_wiener | white step +6 dB | snr_improvement | 30 | 3.18 | 1 | 4.28e-08 | True |
| M4_adaptive_wiener vs M4_single_rate | white step +6 dB | snr_improvement | 30 | -0.00055 | 0 | 1 | False |
| M4_adaptive_wiener vs M3_wiener | white step +12 dB | snr_improvement | 30 | 4.66 | 1 | 4.28e-08 | True |
| M4_adaptive_wiener vs M4_single_rate | white step +12 dB | snr_improvement | 30 | 1.59 | 0.967 | 1.77e-07 | True |
