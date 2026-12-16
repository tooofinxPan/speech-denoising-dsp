"""Phase 1: build the experimental dataset.

  1. Select 10 LibriSpeech test-clean utterances (5 F / 5 M speakers, 5–10 s).
  2. Prepare 3 noise sources: Gaussian white, subway station (DEMAND PSTATION),
     crowd / cafeteria (DEMAND PCAFETER).
  3. Mix every utterance with every noise at every input SNR.
  4. Verify the realized SNRs and characterize each noise (PSD + stationarity).
  5. Build a separate development set (4 utterances, unseen speakers) used
     only for parameter tuning.

Run:  python prepare_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from preprocessing import (FS, load_audio, save_audio, white_noise, noise_segment,  # noqa: E402
                           mix_at_snr, pad_leading_silence, normalize_rms, snr_db)

RAW = ROOT / "data" / "raw" / "extracted"
LIBRI = RAW / "LibriSpeech"
CLEAN_DIR = ROOT / "data" / "clean"
NOISE_DIR = ROOT / "data" / "noise"
NOISY_DIR = ROOT / "data" / "noisy"
FIG_DIR = ROOT / "results" / "figures"
MET_DIR = ROOT / "results" / "metrics"
DEV_DIR = ROOT / "data" / "dev"

SEED = 4810
N_UTT = 10
N_DEV = 4                              # tuning-only utterances (unseen speakers)
MIN_DUR, MAX_DUR = 5.0, 10.0
LEAD_SILENCE = 0.5                     # s of noise-only lead-in
SNRS_DB = [-5, 0, 5, 10, 20]
NOISE_SOURCES = {                      # name -> DEMAND folder (None = synthetic)
    "white": None,
    "subway": "PSTATION",
    "crowd": "PCAFETER",
}


# ------------------------------------------------------------------ speech
def speaker_genders() -> dict[str, str]:
    g = {}
    for line in (LIBRI / "SPEAKERS.TXT").read_text().splitlines():
        if line.startswith(";"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 3 and parts[2] == "test-clean":
            g[parts[0]] = parts[1]
    return g


def select_utterances(rng: np.random.Generator, n: int = N_UTT,
                      exclude: frozenset = frozenset()) -> list[Path]:
    """n utterances (n/2 female, n/2 male), one per speaker, 5-10 s long."""
    import soundfile as sf
    genders = speaker_genders()
    by_spk: dict[str, list[Path]] = {}
    for f in sorted((LIBRI / "test-clean").rglob("*.flac")):
        dur = sf.info(f).duration
        if MIN_DUR <= dur <= MAX_DUR:
            by_spk.setdefault(f.name.split("-")[0], []).append(f)

    picks = []
    for gender in ("F", "M"):
        spks = sorted(s for s in by_spk if genders.get(s) == gender and s not in exclude)
        for s in rng.choice(spks, size=n // 2, replace=False):
            files = by_spk[s]
            picks.append(files[rng.integers(len(files))])
    return picks


# ------------------------------------------------------------------ noise
def prepare_noises(rng: np.random.Generator) -> dict[str, np.ndarray]:
    NOISE_DIR.mkdir(parents=True, exist_ok=True)
    noises = {}
    for name, folder in NOISE_SOURCES.items():
        if folder is None:
            d = white_noise(60 * FS, rng)
            d = 0.1 * d / np.max(np.abs(d))
        else:
            d = load_audio(RAW / folder / "ch01.wav")   # 16 kHz, 5 min, mic 1
        save_audio(NOISE_DIR / f"{name}.wav", d)
        noises[name] = d
    return noises


def stationarity(d: np.ndarray, n_fft=512, hop=256, block_s=0.5) -> dict[str, float]:
    """Non-stationarity descriptors of a noise recording.

    - energy_std_db : std of short-time (32 ms) frame energy in dB — level fluctuation.
    - psd_variation_db : the PSD is first averaged over `block_s` blocks (Welch-style,
      which removes the ~5.6 dB random scatter of a single periodogram), then the std
      over time of each band's log-PSD is averaged over 8 octave-like bands.
      ~0 dB for stationary noise; larger = the noise *spectrum* changes over time,
      which is what a fixed noise estimate (Methods 2-3) cannot follow.
    """
    _, _, Z = signal.stft(d, fs=FS, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    P = np.abs(Z) ** 2 + 1e-12
    e_db = 10 * np.log10(P.sum(axis=0))

    fpb = int(block_s * FS / hop)                       # frames per block
    nb = P.shape[1] // fpb
    Pb = P[:, : nb * fpb].reshape(P.shape[0], nb, fpb).mean(axis=2)
    edges = np.unique(np.geomspace(2, P.shape[0] - 1, 9).astype(int))   # skip DC
    bands = np.stack([Pb[a:b].mean(axis=0) for a, b in zip(edges[:-1], edges[1:])])
    var_db = np.mean(np.std(10 * np.log10(bands), axis=1))
    return {"energy_std_db": float(e_db.std()), "psd_variation_db": float(var_db)}


def plot_noise_characteristics(noises: dict[str, np.ndarray]) -> None:
    styles = {"white": ("#0072B2", "-"), "subway": ("#D55E00", "--"), "crowd": ("#009E73", ":")}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, d in noises.items():
        c, ls = styles[name]
        d = d[: 60 * FS]
        f, Pxx = signal.welch(d / np.sqrt(np.mean(d ** 2)), fs=FS, nperseg=1024)
        axes[0].semilogx(f[1:], 10 * np.log10(Pxx[1:]), label=name, color=c, ls=ls, lw=1.6)
        frame = 512
        e = d[: len(d) // frame * frame].reshape(-1, frame)
        e_db = 10 * np.log10(np.mean(e ** 2, axis=1) + 1e-12)
        t = np.arange(len(e_db)) * frame / FS
        axes[1].plot(t[t < 10], e_db[t < 10] - e_db.mean(), label=name, color=c, ls=ls, lw=1.0)
    axes[0].set(title="Long-term PSD (Welch, power-normalized)", xlabel="Frequency (Hz)",
                ylabel="PSD (dB/Hz)", xlim=(50, FS / 2))
    axes[1].set(title="Short-time energy (first 10 s, mean removed)", xlabel="Time (s)",
                ylabel="Relative energy (dB)")
    for a in axes:
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "phase1_noise_characteristics.png", dpi=150)
    plt.close(fig)


def plot_example(uid: str) -> None:
    """Clean vs. noisy spectrograms for one utterance at 0 dB."""
    import librosa.display  # noqa: F401
    import librosa
    paths = [CLEAN_DIR / f"{uid}.wav"] + [NOISY_DIR / n / "snr+00" / f"{uid}.wav" for n in NOISE_SOURCES]
    titles = ["Clean"] + [f"{n} @ 0 dB" for n in NOISE_SOURCES]
    mags = [np.abs(librosa.stft(load_audio(p), n_fft=512, hop_length=256)) for p in paths]
    ref = max(m.max() for m in mags)          # one shared 0 dB reference for all panels
    fig, axes = plt.subplots(len(paths), 1, figsize=(10, 10), sharex=True)
    for ax, M, title in zip(axes, mags, titles):
        S = librosa.amplitude_to_db(M, ref=ref, top_db=None)
        img = librosa.display.specshow(S, sr=FS, hop_length=256, x_axis="time", y_axis="hz",
                                       ax=ax, vmin=-80, vmax=0, cmap="magma")
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz)")
        ax.label_outer()
    fig.colorbar(img, ax=axes, format="%+2.0f dB", shrink=0.6)
    fig.savefig(FIG_DIR / "phase1_example_spectrograms.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ dataset builders
def build_clean(utts: list[Path], clean_dir: Path) -> tuple[dict, list]:
    clean_dir.mkdir(parents=True, exist_ok=True)
    genders = speaker_genders()
    clean, rows = {}, []
    for f in utts:
        uid = f.stem
        x = pad_leading_silence(normalize_rms(load_audio(f)), LEAD_SILENCE)
        save_audio(clean_dir / f"{uid}.wav", x)
        clean[uid] = x
        rows.append({"utt_id": uid, "speaker": uid.split("-")[0],
                     "gender": genders[uid.split("-")[0]],
                     "duration_s": round(len(x) / FS, 2), "source": str(f.relative_to(RAW))})
    return clean, rows


def mix_all(clean: dict, noises: dict, noisy_dir: Path, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for nname, d in noises.items():
        for snr in SNRS_DB:
            out = noisy_dir / nname / f"snr{snr:+03d}"
            out.mkdir(parents=True, exist_ok=True)
            for uid, x in clean.items():
                seg, start = noise_segment(d, len(x), rng)
                y, x_s, v = mix_at_snr(x, seg, snr)
                save_audio(out / f"{uid}.wav", y)
                rows.append({"utt_id": uid, "noise": nname, "target_snr_db": snr,
                             "realized_snr_db": snr_db(x_s, v),
                             "clean_gain": float(np.max(np.abs(x_s)) / np.max(np.abs(x))),
                             "noise_offset_samples": start,
                             "path": str((out / f"{uid}.wav").relative_to(ROOT))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def main() -> None:
    rng = np.random.default_rng(SEED)
    for d in (CLEAN_DIR, NOISY_DIR, FIG_DIR, MET_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # 1. clean speech (test set)
    clean, clean_rows = build_clean(select_utterances(rng), CLEAN_DIR)
    pd.DataFrame(clean_rows).to_csv(MET_DIR / "clean_utterances.csv", index=False)
    print(f"[1] {len(clean)} clean utterances -> data/clean/")

    # 2. noise
    noises = prepare_noises(rng)
    stat = pd.DataFrame({n: stationarity(d[: 60 * FS]) for n, d in noises.items()}).T
    stat.to_csv(MET_DIR / "noise_stationarity.csv")
    print("[2] noise sources -> data/noise/\n", stat.round(2))

    # 3. mixtures (test set)
    man = mix_all(clean, noises, NOISY_DIR, rng)
    man.to_csv(MET_DIR / "dataset_manifest.csv", index=False)
    print(f"[3] {len(man)} noisy mixtures -> data/noisy/")

    # 4. verification: SNR measured from the *saved 16-bit files*
    errs = []
    for r in man.itertuples():
        y = load_audio(ROOT / r.path)
        x = clean[r.utt_id] * r.clean_gain
        errs.append(snr_db(x, y - x) - r.target_snr_db)
    errs = np.abs(errs)
    print(f"[4] |realized - target| SNR after 16-bit save: max {errs.max():.3f} dB, mean {errs.mean():.3f} dB")

    plot_noise_characteristics(noises)
    plot_example(next(iter(clean)))
    print("[4] figures -> results/figures/")

    # 5. development set for parameter tuning: different speakers, separate RNG
    #    (so the test set above is unchanged and never used for tuning)
    rng_dev = np.random.default_rng(SEED + 1)
    test_spk = frozenset(r["speaker"] for r in clean_rows)
    dev_clean, dev_rows = build_clean(select_utterances(rng_dev, N_DEV, test_spk), DEV_DIR / "clean")
    pd.DataFrame(dev_rows).to_csv(MET_DIR / "dev_utterances.csv", index=False)
    dev_man = mix_all(dev_clean, noises, DEV_DIR / "noisy", rng_dev)
    dev_man.to_csv(MET_DIR / "dev_manifest.csv", index=False)
    print(f"[5] dev set: {len(dev_clean)} utterances, {len(dev_man)} mixtures -> data/dev/")


if __name__ == "__main__":
    main()
