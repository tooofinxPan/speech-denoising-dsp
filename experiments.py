"""Experiments on the TEST set with the tuned parameters (results/metrics/best_params.json).

  exp_main         : all 4 methods (+ oracle-noise Wiener) x 3 noises x 5 SNRs     (RQ1)
  exp_nonstationary: controlled noise-level steps of 0 / +6 / +12 dB              (RQ3)
  exp_stft         : frame length / overlap sweep for the STFT methods M2-M4      (RQ2)
  save_presentation_audio: clean / noisy / M1-M4 WAVs for the demo

Figures and statistics are produced from the saved CSVs by make_figures.py.

Run:  python experiments.py
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from preprocessing import (FS, load_audio, save_audio, noise_segment, mix_at_snr,  # noqa: E402
                           apply_level_step)
from methods import enhance, load_params                  # noqa: E402
from adaptive_wiener import oracle_noise_wiener, adaptive_wiener  # noqa: E402
from noise_estimation import smoothed_periodogram, log_error_db   # noqa: E402
from stft import stft, noise_psd_from_initial_frames      # noqa: E402
from evaluation import evaluate                           # noqa: E402

MET = ROOT / "results" / "metrics"
FIG = ROOT / "results" / "figures"
AUD = ROOT / "results" / "audio"
METHODS = ["M1_bandpass", "M2_spectral_sub", "M3_wiener", "M4_adaptive_wiener"]
COLORS = {"M1_bandpass": "#0072B2", "M2_spectral_sub": "#D55E00", "M3_wiener": "#009E73",
          "M4_adaptive_wiener": "#CC79A7", "M4_single_rate": "#E69F00",
          "oracle_noise_wiener": "#555555"}
PARAMS = load_params(tuned=True)
P = {m: {k: v for k, v in PARAMS[m].items() if not k.startswith("_")} for m in METHODS}
# ablation: tuned M4 without the dual-rate switch (original single-rate SPP tracker)
P_SINGLE = {k: v for k, v in P["M4_adaptive_wiener"].items() if not k.startswith("switch")}


def run_all(x: np.ndarray, y: np.ndarray, v: np.ndarray) -> list[dict]:
    """Every method on one mixture -> metrics rows (+ noise-tracking error for M3/M4)."""
    rows = []
    for m in METHODS:
        rows.append({"method": m, **evaluate(x, enhance(m, y, FS, **P[m]), y, FS)})
    rows.append({"method": "M4_single_rate",
                 **evaluate(x, enhance("M4_adaptive_wiener", y, FS, **P_SINGLE), y, FS)})
    w = P["M3_wiener"]
    xo = oracle_noise_wiener(y, v, a=w["a"], xi_min_db=w["xi_min_db"], smooth=0.95)
    rows.append({"method": "oracle_noise_wiener", **evaluate(x, xo, y, FS)})

    Y = stft(y)
    ref = smoothed_periodogram(stft(v), 0.95)
    lam3 = noise_psd_from_initial_frames(Y, 0.25, FS)[:, None]
    _, lam4 = adaptive_wiener(y, FS, return_noise=True, **P["M4_adaptive_wiener"])
    rows[2].update(log_error_db(lam3, ref))
    rows[3].update(log_error_db(lam4, ref))
    return rows


# ---------------------------------------------------------------- RQ1: main comparison
def _main_job(r):
    x = load_audio(ROOT / "data" / "clean" / f"{r['utt_id']}.wav") * r["clean_gain"]
    y = load_audio(ROOT / r["path"])
    return [{"utt_id": r["utt_id"], "noise": r["noise"], "snr_in_target": r["target_snr_db"], **row}
            for row in run_all(x, y, y - x)]


def exp_main(pool) -> pd.DataFrame:
    man = pd.read_csv(MET / "dataset_manifest.csv").to_dict("records")
    df = pd.DataFrame([row for rows in pool.map(_main_job, man) for row in rows])
    df.to_csv(MET / "test_main_results.csv", index=False)
    return df


# ---------------------------------------------------------------- RQ3: controlled steps
STEPS_DB = [0, 6, 12]
NS_SNRS = [0, 5, 10]
NS_NOISES = ["white", "subway"]


def _ns_job(args):
    uid, noise_name, step_db, snr_db, seed = args
    rng = np.random.default_rng(seed)
    x = load_audio(ROOT / "data" / "clean" / f"{uid}.wav")
    d = load_audio(ROOT / "data" / "noise" / f"{noise_name}.wav")
    seg, _ = noise_segment(d, len(x), rng)
    # step happens during speech: somewhere between 40% and 60% of the utterance
    t_step = int(rng.uniform(0.4, 0.6) * len(x))
    y, x_s, v = mix_at_snr(x, apply_level_step(seg, step_db, t_step), snr_db)
    return [{"utt_id": uid, "noise": noise_name, "step_db": step_db, "snr_in_target": snr_db, **row}
            for row in run_all(x_s, y, v)]


def exp_nonstationary(pool) -> pd.DataFrame:
    uids = pd.read_csv(MET / "clean_utterances.csv").utt_id.tolist()
    jobs, seed = [], 10_000
    for n in NS_NOISES:
        for s in STEPS_DB:
            for snr in NS_SNRS:
                for u in uids:
                    seed += 1
                    jobs.append((u, n, s, snr, seed))
    df = pd.DataFrame([row for rows in pool.map(_ns_job, jobs) for row in rows])
    df.to_csv(MET / "test_nonstationary_results.csv", index=False)
    return df


def save_step_demo() -> None:
    """One audible example + a figure of the noise-PSD tracks at a +12 dB step."""
    uid = pd.read_csv(MET / "clean_utterances.csv").utt_id.iloc[0]
    rng = np.random.default_rng(1)
    x = load_audio(ROOT / "data" / "clean" / f"{uid}.wav")
    seg, _ = noise_segment(load_audio(ROOT / "data" / "noise" / "subway.wav"), len(x), rng)
    t_step = len(x) // 2
    y, x_s, v = mix_at_snr(x, apply_level_step(seg, 12, t_step), 5)
    out = AUD / f"{uid}_subway_step+12dB_snr+05"
    out.mkdir(parents=True, exist_ok=True)
    save_audio(out / "clean.wav", x_s)
    save_audio(out / "noisy.wav", y)
    for m in ("M3_wiener", "M4_adaptive_wiener"):
        save_audio(out / f"{m}.wav", np.clip(enhance(m, y, FS, **P[m]), -1, 1))
    save_audio(out / "M4_single_rate.wav",
               np.clip(enhance("M4_adaptive_wiener", y, FS, **P_SINGLE), -1, 1))

    Y = stft(y)
    ref = smoothed_periodogram(stft(v), 0.95)
    lam3 = np.broadcast_to(noise_psd_from_initial_frames(Y, 0.25, FS)[:, None], ref.shape)
    _, lam4 = adaptive_wiener(y, FS, return_noise=True, **P["M4_adaptive_wiener"])
    _, lam4s = adaptive_wiener(y, FS, return_noise=True, **P_SINGLE)
    t = np.arange(ref.shape[1]) * 256 / FS
    fig, ax = plt.subplots(figsize=(10, 3.8))
    band = slice(4, 33)                         # 125-1000 Hz, where subway noise lives
    db = lambda L: 10 * np.log10(L[band].mean(axis=0))
    ax.plot(t, db(np.abs(Y) ** 2), color="#BBBBBB", lw=0.8, label="noisy |Y|$^2$")
    ax.plot(t, db(ref), color="k", lw=1.6, label="true noise PSD (smoothed)")
    ax.plot(t, db(lam3), color=COLORS["M3_wiener"], lw=2, ls="--", label="M3: fixed estimate")
    ax.plot(t, db(lam4s), color=COLORS["M4_single_rate"], lw=2, ls=":", label="M4 single-rate (alpha = 0.95)")
    ax.plot(t, db(lam4), color=COLORS["M4_adaptive_wiener"], lw=2, ls="-.", label="M4 dual-rate (final)")
    ax.axvline(t_step / FS, color="k", ls=":", lw=0.8)
    ax.set(xlabel="Time (s)", ylabel="Power, 125-1000 Hz band (dB)",
           title="Noise PSD tracking when subway noise jumps +12 dB mid-utterance (SNR 5 dB)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "rq3_noise_tracking_step.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- RQ2: STFT parameters
# (n_fft, hop): 16 / 32 / 64 ms Hann frames at 50 % and 75 % overlap.
# Method parameters stay at their tuned values (tuned at 512 / 256). Note that the
# recursive smoothers (decision-directed a, tracker alpha) are per FRAME, so their
# time constants scale with the hop - part of what this sweep measures.
STFT_CONFIGS = [(256, 128), (256, 64), (512, 256), (512, 128), (1024, 512), (1024, 256)]
STFT_METHODS = ["M2_spectral_sub", "M3_wiener", "M4_adaptive_wiener"]


def _stft_job(r):
    x = load_audio(ROOT / "data" / "clean" / f"{r['utt_id']}.wav") * r["clean_gain"]
    y = load_audio(ROOT / r["path"])
    rows = []
    for n_fft, hop in STFT_CONFIGS:
        for m in STFT_METHODS:
            xh = enhance(m, y, FS, n_fft=n_fft, hop=hop, **P[m])
            rows.append({"utt_id": r["utt_id"], "noise": r["noise"], "snr_in_target": r["target_snr_db"],
                         "method": m, "n_fft": n_fft, "hop": hop,
                         "frame_ms": 1000 * n_fft / FS, "overlap_pct": 100 * (1 - hop / n_fft),
                         **evaluate(x, xh, y, FS)})
    return rows


def exp_stft(pool) -> pd.DataFrame:
    man = pd.read_csv(MET / "dataset_manifest.csv").to_dict("records")
    df = pd.DataFrame([row for rows in pool.map(_stft_job, man) for row in rows])
    df.to_csv(MET / "test_stft_sweep.csv", index=False)
    return df


# ---------------------------------------------------------------- presentation audio
def save_presentation_audio() -> None:
    """For each noise at -5 / 0 / 5 dB: clean, noisy and M1-M4 (tuned) for one female
    and one male test utterance -> results/audio/presentation/."""
    utt = pd.read_csv(MET / "clean_utterances.csv")
    picks = [utt[utt.gender == "F"].utt_id.iloc[0], utt[utt.gender == "M"].utt_id.iloc[0]]
    base = AUD / "presentation"
    lines = ["# Presentation audio (tuned parameters)", "",
             "Each folder: `clean.wav`, `noisy.wav`, `M1_bandpass.wav`, `M2_spectral_sub.wav`,",
             "`M3_wiener.wav`, `M4_adaptive_wiener.wav`. Output SNR improvement in dB:", "",
             "| folder | M1 | M2 | M3 | M4 |", "|---|---|---|---|---|"]
    for uid in picks:
        x = load_audio(ROOT / "data" / "clean" / f"{uid}.wav")
        for noise in ("white", "subway", "crowd"):
            for snr_db in (-5, 0, 5):
                y = load_audio(ROOT / "data" / "noisy" / noise / f"snr{snr_db:+03d}" / f"{uid}.wav")
                tag = f"{noise}_snr{snr_db:+03d}_{uid}"
                out = base / tag
                out.mkdir(parents=True, exist_ok=True)
                save_audio(out / "clean.wav", x)
                save_audio(out / "noisy.wav", y)
                imp = []
                for m in METHODS:
                    xh = enhance(m, y, FS, **P[m])
                    save_audio(out / f"{m}.wav", np.clip(xh, -1, 1))
                    imp.append(f"{evaluate(x, xh, y, FS)['snr_improvement']:.1f}")
                lines.append(f"| {tag} | " + " | ".join(imp) + " |")
    lines += ["", "Non-stationary demo (subway noise jumping +12 dB mid-utterance): see",
              f"`../{pd.read_csv(MET / 'clean_utterances.csv').utt_id.iloc[0]}_subway_step+12dB_snr+05/`."]
    (base / "README.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    for d in (MET, FIG, AUD):
        d.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    workers = max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(workers) as pool:
        df = exp_main(pool)
        ns = exp_nonstationary(pool)
        st = exp_stft(pool)
    save_step_demo()
    save_presentation_audio()

    for metric in ("snr_improvement", "stoi_out", "logerr_db"):
        print(f"\n=== TEST: mean {metric} ===")
        print(df.pivot_table(index=["noise", "method"], columns="snr_in_target",
                             values=metric).round(3 if "stoi" in metric else 2))
    print("\n=== RQ3 controlled steps: mean over SNRs ===")
    print(ns.pivot_table(index=["noise", "method"], columns="step_db",
                         values=["snr_improvement", "stoi_out", "logerr_db"]).round(3))
    print("\n=== RQ2 STFT sweep: mean over noises and SNRs ===")
    print(st.pivot_table(index=["frame_ms", "overlap_pct"], columns="method",
                         values=["snr_improvement", "stoi_out"]).round(3))


if __name__ == "__main__":
    main()
