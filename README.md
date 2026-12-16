# Comparative Analysis and Optimization of Speech Denoising Using DSP Techniques

EECS 4810 final project. Four classical (non-deep-learning) speech enhancement methods are
compared under identical conditions:

| # | Method | Role |
|---|--------|------|
| 1 | Bandpass filter | baseline |
| 2 | Spectral subtraction | frequency-domain noise removal |
| 3 | Wiener filter | statistically optimal (MMSE) gain |
| 4 | Adaptive Wiener filter | noise PSD tracked over time (non-stationary noise) |

Research questions
- **RQ1** How do the methods perform under different background noises?
- **RQ2** How do input SNR and STFT parameters affect performance?
- **RQ3** Does adaptive noise estimation improve Wiener filtering under non-stationary noise?

## Setup

Python 3.12 was used.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python unpack_data.py      # unpacks the audio in archives/
```

## Data (Phase 1)

| Data | Source | Location |
|------|--------|----------|
| Clean speech | LibriSpeech test-clean, 10 utterances (5 F / 5 M) | `data/clean/` |
| White noise | Gaussian, generated (seed 4810) | `data/noise/white.wav` |
| Subway noise | DEMAND `PSTATION` (subway station), ch01 | `data/noise/subway.wav` |
| Crowd noise | DEMAND `PCAFETER` (cafeteria), ch01 | `data/noise/crowd.wav` |
| Noisy mixtures | 10 utt × 3 noises × 5 SNRs = 150 files | `data/noisy/<noise>/snr<±dd>/` |

Noise non-stationarity (`results/metrics/noise_stationarity.csv`, first 60 s):

| Noise | Frame-energy std (dB) | PSD variation over 0.5 s blocks (dB) |
|-------|----------------------|--------------------------------------|
| white | 0.39 | 0.37 |
| subway | 2.50 | 1.24 |
| crowd | 2.63 | 2.47 |

The processed audio (clean, noise, noisy and development files) is included as zip files in
`archives/`. After `python unpack_data.py`, tuning, experiments and figures run without any download. To rebuild the dataset from the raw
corpora (LibriSpeech test-clean and two DEMAND recordings, several hundred MB):

```bash
bash download_data.sh
python prepare_data.py
```

Mixing model: `y[n] = x[n] + αd[n]`, with `α = sqrt(P_x / (P_d · 10^(SNR/10)))`.
Each clean utterance is RMS-normalized to −25 dBFS and gets 0.5 s of leading silence,
so every mixture starts with a noise-only segment. `results/metrics/dataset_manifest.csv`
records the noise offset and any anti-clipping gain applied to each mixture.

## Methods (Phase 2)

| Module | Content |
|--------|---------|
| `src/stft.py` | STFT / weighted-overlap-add ISTFT from scratch (Hann, 512/256); reconstruction error ~1e-15 |
| `src/bandpass_filter.py` | M1: 8th-order Butterworth bandpass 300–3400 Hz (SOS), zero-phase `sosfiltfilt` |
| `src/spectral_subtraction.py` | M2: power spectral subtraction, Berouti SNR-dependent over-subtraction α, floor β |
| `src/wiener_filter.py` | M3: STFT Wiener gain ξ/(1+ξ) with decision-directed a priori SNR; gain rule reused by M4 |
| `src/evaluation.py` | SNR, SNR improvement, segmental SNR, MSE, STOI |

Methods 2–3 estimate a fixed noise PSD from the first 0.25 s (noise-only lead-in).
`python main.py` writes the filter response figure, demo audio for one utterance
(`results/audio/`) and `results/metrics/phase2_quick_eval.csv` (default parameters, all 150 files).

## Adaptive method and tuning (Phase 3)

| File | Content |
|------|---------|
| `src/noise_estimation.py` | SPP-based MMSE noise PSD tracker (Gerkmann & Hendriks 2012), oracle smoothed periodogram, tracking log-error |
| `src/adaptive_wiener.py` | M4: same decision-directed Wiener gain as M3, noise PSD tracked per frame; oracle-noise Wiener upper bound |
| `src/methods.py` | uniform `enhance(name, y, fs, **params)` + default / tuned parameter loading |
| `tune.py` | grid search on the **dev set** (4 unseen speakers, `data/dev/`): max SNR improvement s.t. STOI change ≥ 0 → `results/metrics/best_params.json` |
| `experiments.py` | test-set comparison of tuned M1–M4 + oracle (RQ1) and controlled noise-level steps 0/+6/+12 dB (RQ3) |

Selected parameters (dev set): M1 80–7000 Hz order 4; M2 α0 = 4, β = 0.002;
M3 a = 0.9, ξmin = −25 dB; M4 a = 0.9, ξmin = −15 dB, tracking α = 0.95 + dual-rate switch.

**Dual-rate tracking (`tune_dual_rate.py`, dev set).** A single smoothing factor trades
stationary accuracy (α = 0.95) against reaction to level jumps (α = 0.8). Variants tried:
asymmetric up/down smoothing (fails: biases the estimate upward), minimum-statistics floor
(0.5 s window hurts stationary performance because read speech has 1–2 s phrases; 1–1.5 s
windows help only slightly), fast/slow switch with state reset (imports the fast tracker's
errors), and the selected **fast/slow switch**: run a fast (α = 0.8) tracker alongside and use
it in frames where its broadband power exceeds the slow tracker's by > 4.5 dB.
On the test set it adds +1.35 dB (subway) / +1.59 dB (white) SNR improvement for a +12 dB
level step (better in 97% of files) with no loss for stationary noise; a +6 dB step stays
below the switch threshold. `experiments.py` reports `M4_single_rate` as the ablation.

## Experiments and figures (Phase 4)

Full pipeline, in order (total ≈ 2 min on 10 cores):

```bash
python prepare_data.py     # datasets (test + dev); needs bash download_data.sh, can be skipped
python tune_dual_rate.py   # choose M4 dual-rate variant (dev)
python tune.py             # tune M1-M4 parameters (dev)
python experiments.py      # test-set experiments + presentation audio
python make_figures.py     # report figures, tests, tables
```

| Output | Content |
|--------|---------|
| `results/figures/fig1_waveforms.png` … `fig7_nonstationary_steps.png` | report figures (95% CI over utterances) |
| `results/figures/rq3_noise_tracking_step.png`, `tuning_pareto.png` | supporting figures |
| `results/metrics/summary_tables.md` | all report tables (Markdown) |
| `results/metrics/significance_tests.csv` | paired Wilcoxon tests, Holm-corrected |
| `results/audio/presentation/` | clean / noisy / M1–M4 WAVs, 2 speakers × 3 noises × 3 SNRs (+ README with scores) |
| `results/audio/*_step+12dB_snr+05/` | non-stationary demo incl. M4 single- vs dual-rate |

**Results viewer:** `results/index.html` shows all figures and lets you play every audio
comparison (run `python unpack_data.py` first). Browsers block local audio over `file://`, so serve it:

```bash
python -m http.server 8765 --bind 127.0.0.1 --directory results
```

then open http://localhost:8765.

`phase*`-prefixed figures are intermediate outputs (Phase 1 data checks, Phase 2 default
parameters), not final results. `python main.py` also writes `results/audio/phase2_defaults/`.

## Layout

```
archives/    zipped audio, unpack with unpack_data.py
data/        clean/, dev/, noise/, noisy/, raw/ (created by unpack_data.py / download_data.sh)
src/         preprocessing.py (+ one module per method, evaluation.py)
results/     audio/, figures/, metrics/
prepare_data.py   Phase 1 dataset builder
```

## Data sources and licenses

- Speech: [LibriSpeech](https://www.openslr.org/12) test-clean (V. Panayotov et al., 2015),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Utterances were level-normalized,
  given leading silence and mixed with noise.
- Noise: [DEMAND](https://zenodo.org/records/1227121) PSTATION and PCAFETER, channel 1
  (J. Thiemann et al., 2013), [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
  Excerpts were scaled and mixed with speech. Audio here that contains DEMAND noise is shared under
  the same license.
