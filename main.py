"""Phase 2 driver: run Methods 1-3 with DEFAULT parameters, save demo audio/figures,
quick evaluation. Final (tuned) results: experiments.py + make_figures.py.

Run:  python main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from preprocessing import FS, load_audio, save_audio            # noqa: E402
from bandpass_filter import bandpass_denoise, frequency_response  # noqa: E402
from spectral_subtraction import spectral_subtraction            # noqa: E402
from wiener_filter import wiener_filter                          # noqa: E402
from evaluation import evaluate                                  # noqa: E402
from stft import stft                                            # noqa: E402

FIG = ROOT / "results" / "figures"
AUD = ROOT / "results" / "audio"
MET = ROOT / "results" / "metrics"

METHODS = {
    "M1_bandpass": lambda y: bandpass_denoise(y, FS),
    "M2_spectral_sub": lambda y: spectral_subtraction(y, FS),
    "M3_wiener": lambda y: wiener_filter(y, FS),
}
COLORS = {"noisy": "#7F7F7F", "M1_bandpass": "#0072B2",
          "M2_spectral_sub": "#D55E00", "M3_wiener": "#009E73"}


def plot_bandpass_response() -> None:
    f, H = frequency_response(FS)
    mag_db = 20 * np.log10(np.abs(H) + 1e-12)
    fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax[0].semilogx(f[1:], mag_db[1:], color="#0072B2", label="single pass |H|")
    ax[0].semilogx(f[1:], 2 * mag_db[1:], color="#D55E00", ls="--", label="filtfilt |H|$^2$ (applied)")
    for fc in (300, 3400):
        ax[0].axvline(fc, color="k", lw=0.8, ls=":")
    ax[0].axhline(-3, color="k", lw=0.6, ls=":")
    ax[0].set(ylabel="Magnitude (dB)", ylim=(-80, 5),
              title="Method 1: 8th-order Butterworth bandpass, 300-3400 Hz")
    ax[0].legend()
    ax[1].semilogx(f[1:], np.unwrap(np.angle(H[1:])), color="#0072B2", label="single pass")
    ax[1].semilogx(f[1:], np.zeros(len(f) - 1), color="#D55E00", ls="--", label="filtfilt (zero phase)")
    ax[1].set(xlabel="Frequency (Hz)", ylabel="Phase (rad)", xlim=(20, FS / 2))
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(FIG / "phase2_bandpass_default_response.png", dpi=150)
    plt.close(fig)


def demo(uid: str, noise: str, snr: int) -> None:
    """Enhance one file with every method; save audio + waveform/spectrogram figure."""
    x = load_audio(ROOT / "data" / "clean" / f"{uid}.wav")
    y = load_audio(ROOT / "data" / "noisy" / noise / f"snr{snr:+03d}" / f"{uid}.wav")
    tag = f"{uid}_{noise}_snr{snr:+03d}"
    out = AUD / "phase2_defaults" / tag
    out.mkdir(parents=True, exist_ok=True)
    sigs = {"clean": x, "noisy": y}
    save_audio(out / "clean.wav", x)
    save_audio(out / "noisy.wav", y)
    for name, fn in METHODS.items():
        sigs[name] = fn(y)
        save_audio(out / f"{name}.wav", np.clip(sigs[name], -1, 1))

    t = np.arange(len(x)) / FS
    mags = {k: np.abs(stft(v)) for k, v in sigs.items()}
    ref = max(m.max() for m in mags.values())
    fig, axes = plt.subplots(len(sigs), 2, figsize=(14, 2.2 * len(sigs)), sharex="col",
                             gridspec_kw={"width_ratios": [1, 1.25]})
    for i, (name, s) in enumerate(sigs.items()):
        axes[i, 0].plot(t, s, lw=0.4, color=COLORS.get(name, "k"))
        axes[i, 0].set_ylim(-0.6, 0.6)
        axes[i, 0].set_ylabel(name, rotation=0, ha="right", va="center")
        S = 20 * np.log10(mags[name] / ref + 1e-12)
        im = axes[i, 1].imshow(S, origin="lower", aspect="auto", cmap="magma", vmin=-80, vmax=0,
                               extent=[0, len(x) / FS, 0, FS / 2000])
        axes[i, 1].set_ylabel("kHz")
    axes[0, 0].set_title(f"Waveform — {noise}, input SNR {snr} dB")
    axes[0, 1].set_title("Spectrogram (Hann 512 / hop 256)")
    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")
    fig.colorbar(im, ax=axes[:, 1], format="%+.0f dB", shrink=0.5)
    fig.savefig(FIG / f"phase2_demo_{tag}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def quick_evaluation() -> pd.DataFrame:
    man = pd.read_csv(MET / "dataset_manifest.csv")
    clean = {u: load_audio(ROOT / "data" / "clean" / f"{u}.wav") for u in man.utt_id.unique()}
    rows = []
    for r in man.itertuples():
        x = clean[r.utt_id] * r.clean_gain
        y = load_audio(ROOT / r.path)
        for name, fn in METHODS.items():
            m = evaluate(x, fn(y), y, FS)
            rows.append({"utt_id": r.utt_id, "noise": r.noise, "snr_in_target": r.target_snr_db,
                         "method": name, **m})
    df = pd.DataFrame(rows)
    df.to_csv(MET / "phase2_quick_eval.csv", index=False)
    return df


def main() -> None:
    for d in (FIG, AUD, MET):
        d.mkdir(parents=True, exist_ok=True)
    plot_bandpass_response()
    first_uid = pd.read_csv(MET / "clean_utterances.csv").utt_id.iloc[0]
    for noise in ("white", "subway", "crowd"):
        demo(first_uid, noise, 0)
    print("demo audio -> results/audio/, figures -> results/figures/")

    df = quick_evaluation()
    pd.set_option("display.width", 160)
    for metric in ("snr_improvement", "stoi_out"):
        tab = df.pivot_table(index=["noise", "method"], columns="snr_in_target",
                             values=metric, aggfunc="mean").round(3 if "stoi" in metric else 2)
        print(f"\n=== mean {metric} ===\n{tab}")
    noisy_stoi = df[df.method == "M1_bandpass"].pivot_table(index="noise", columns="snr_in_target",
                                                             values="stoi_in").round(3)
    print(f"\n=== noisy-input STOI (reference) ===\n{noisy_stoi}")


if __name__ == "__main__":
    main()
