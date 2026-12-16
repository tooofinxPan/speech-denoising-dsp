"""Phase 4: final report figures, significance tests and summary tables.

Reads the CSVs written by experiments.py / tune.py (run those first) and writes

  results/figures/fig1_waveforms.png            time-domain comparison
  results/figures/fig2_spectrograms.png         spectrogram comparison
  results/figures/fig3_bandpass_response.png    Method 1 magnitude / phase response
  results/figures/fig4_performance_vs_snr.png   dSNR, dSTOI vs input SNR        (RQ1/RQ2)
  results/figures/fig5_noise_types.png          per-noise comparison             (RQ1)
  results/figures/fig6_stft_parameters.png      frame length / overlap sweep     (RQ2)
  results/figures/fig7_nonstationary_steps.png  controlled level steps           (RQ3)
  results/metrics/significance_tests.csv        paired Wilcoxon tests (Holm-corrected)
  results/metrics/summary_tables.md             tables for the report

Error bars: 95 % confidence interval of the mean over the 10 test utterances
(Student t, n = 10). Run:  python make_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from preprocessing import FS, load_audio                       # noqa: E402
from methods import enhance, load_params                       # noqa: E402
from bandpass_filter import frequency_response                 # noqa: E402
from stft import stft                                          # noqa: E402

MET = ROOT / "results" / "metrics"
FIG = ROOT / "results" / "figures"

METHODS = ["M1_bandpass", "M2_spectral_sub", "M3_wiener", "M4_adaptive_wiener"]
LABEL = {"M1_bandpass": "M1 Bandpass", "M2_spectral_sub": "M2 Spectral subtraction",
         "M3_wiener": "M3 Wiener", "M4_adaptive_wiener": "M4 Adaptive Wiener",
         "M4_single_rate": "M4 single-rate (ablation)", "oracle_noise_wiener": "Oracle-noise Wiener"}
COLOR = {"M1_bandpass": "#0072B2", "M2_spectral_sub": "#D55E00", "M3_wiener": "#009E73",
         "M4_adaptive_wiener": "#CC79A7", "M4_single_rate": "#E69F00",
         "oracle_noise_wiener": "#555555", "clean": "#000000", "noisy": "#7F7F7F"}
MARKER = {"M1_bandpass": "s", "M2_spectral_sub": "^", "M3_wiener": "o",
          "M4_adaptive_wiener": "D", "M4_single_rate": "v", "oracle_noise_wiener": "x"}
NOISES = ["white", "subway", "crowd"]          # ordered by measured non-stationarity
PARAMS = {m: {k: v for k, v in p.items() if not k.startswith("_")}
          for m, p in load_params(tuned=True).items()}

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

# `python make_figures.py --report` writes caption-free copies of the figures to
# report/figures/ (the LaTeX captions replace the suptitles).
REPORT = "--report" in sys.argv
if REPORT:
    FIG = ROOT / "report" / "figures"


def _suptitle(fig, text, **kw):
    if not REPORT:
        fig.suptitle(text, **kw)


def ci95(x) -> float:
    x = np.asarray(x, float)
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def per_utt_mean(df: pd.DataFrame, keys: list[str], val: str) -> pd.DataFrame:
    """Average within utterance first (utterance = unit of replication), then mean +- CI."""
    u = df.groupby(keys + ["utt_id"])[val].mean().reset_index()
    return u.groupby(keys)[val].agg(mean="mean", ci=ci95).reset_index()


def load_results():
    main = pd.read_csv(MET / "test_main_results.csv")
    ns = pd.read_csv(MET / "test_nonstationary_results.csv")
    st = pd.read_csv(MET / "test_stft_sweep.csv")
    for d in (main, ns, st):
        d["d_stoi"] = d.stoi_out - d.stoi_in
        d["d_segsnr"] = d.segsnr_out - d.segsnr_in
    return main, ns, st


# ---------------------------------------------------------------- Fig 1-2
def enhanced_example(noise="crowd", snr=0):
    uid = pd.read_csv(MET / "clean_utterances.csv").utt_id.iloc[0]
    x = load_audio(ROOT / "data" / "clean" / f"{uid}.wav")
    y = load_audio(ROOT / "data" / "noisy" / noise / f"snr{snr:+03d}" / f"{uid}.wav")
    sigs = {"clean": x, "noisy": y}
    for m in METHODS:
        sigs[m] = enhance(m, y, FS, **PARAMS[m])
    return uid, sigs


def fig1_fig2(noise="crowd", snr=0) -> None:
    uid, sigs = enhanced_example(noise, snr)
    names = {"clean": "Clean", "noisy": f"Noisy ({noise}, {snr} dB)", **LABEL}
    t = np.arange(len(sigs["clean"])) / FS

    fig, axes = plt.subplots(len(sigs), 1, figsize=(9, 9), sharex=True, sharey=True)
    for ax, (k, s) in zip(axes, sigs.items()):
        ax.plot(t, s, lw=0.35, color=COLOR[k])
        ax.set_title(names[k], loc="left", fontsize=9, pad=2)
        ax.set_ylim(-0.6, 0.6)
    axes[-1].set_xlabel("Time (s)")
    fig.supylabel("Amplitude")
    _suptitle(fig, f"Figure 1: Time-domain waveforms — utterance {uid}", y=0.995)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_waveforms.png", dpi=150)
    plt.close(fig)

    mags = {k: np.abs(stft(s)) for k, s in sigs.items()}
    ref = max(m.max() for m in mags.values())
    fig, axes = plt.subplots(3, 2, figsize=(11, 8.5), sharex=True, sharey=True)
    for ax, (k, M) in zip(axes.T.ravel(), mags.items()):
        im = ax.imshow(20 * np.log10(M / ref + 1e-12), origin="lower", aspect="auto", cmap="magma",
                       vmin=-80, vmax=0, extent=[0, M.shape[1] * 256 / FS, 0, FS / 2000])
        ax.set_title(names[k], loc="left", fontsize=9, pad=2)
        ax.grid(False)
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Frequency (kHz)")
    fig.colorbar(im, ax=axes, format="%+.0f dB", shrink=0.6, label="Magnitude (re. max)")
    _suptitle(fig, f"Figure 2: Spectrograms (Hann 512 / hop 256) — {noise} noise, input SNR {snr} dB")
    fig.savefig(FIG / "fig2_spectrograms.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 3
def fig3() -> None:
    tuned = PARAMS["M1_bandpass"]
    designs = [("Textbook 300-3400 Hz, order 4", dict(low_hz=300.0, high_hz=3400.0, order=4), "--", "#999999"),
               (f"Tuned {tuned['low_hz']:.0f}-{tuned['high_hz']:.0f} Hz, order {tuned['order']} (used)",
                tuned, "-", COLOR["M1_bandpass"])]
    fig, ax = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)
    for name, kw, ls, c in designs:
        f, H = frequency_response(FS, **kw)
        ax[0].semilogx(f[1:], 20 * np.log10(np.abs(H[1:]) + 1e-12), ls=ls, color=c, lw=1.6, label=name)
        ax[1].semilogx(f[1:], np.unwrap(np.angle(H[1:])), ls=ls, color=c, lw=1.6, label=name)
    ax[0].axhline(-3, color="k", lw=0.6, ls=":")
    ax[0].set(ylabel="Magnitude (dB)", ylim=(-80, 5),
              title="" if REPORT else
              "Figure 3: Butterworth bandpass (single pass; applied with filtfilt = |H|$^2$, zero phase)")
    ax[1].set(ylabel="Phase (rad)", xlabel="Frequency (Hz)", xlim=(20, FS / 2))
    ax[0].legend(fontsize=8, loc="lower center")
    ax[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_bandpass_response.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- Fig 4-5
def fig4(main: pd.DataFrame) -> None:
    show = METHODS + ["oracle_noise_wiener"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True, sharey="row")
    for j, noise in enumerate(NOISES):
        d = main[main.noise == noise]
        for i, val in enumerate(["snr_improvement", "d_stoi"]):
            s = per_utt_mean(d, ["method", "snr_in_target"], val)
            for m in show:
                g = s[s.method == m]
                axes[i, j].errorbar(g.snr_in_target, g["mean"], yerr=g.ci, color=COLOR[m],
                                    marker=MARKER[m], ms=5, capsize=3, lw=1.4,
                                    ls=":" if m.startswith("oracle") else "-", label=LABEL[m])
            axes[i, j].axhline(0, color="k", lw=0.8)
        axes[0, j].set_title(f"{noise} noise")
        axes[1, j].set_xlabel("Input SNR (dB)")
    axes[0, 0].set_ylabel("SNR improvement (dB)")
    axes[1, 0].set_ylabel("STOI change (enhanced - noisy)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=9, frameon=False)
    _suptitle(fig, "Figure 4: Performance vs. input SNR (mean ± 95% CI over 10 test utterances)")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / "fig4_performance_vs_snr.png", dpi=150)
    plt.close(fig)


def fig5(main: pd.DataFrame) -> None:
    show = METHODS + ["oracle_noise_wiener"]
    stat = pd.read_csv(MET / "noise_stationarity.csv", index_col=0)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    w = 0.16
    xs = np.arange(len(NOISES))
    for ax, val, ylab in zip(axes, ["snr_improvement", "d_segsnr", "d_stoi"],
                             ["SNR improvement (dB)", "Segmental SNR improvement (dB)", "STOI change"]):
        s = per_utt_mean(main, ["method", "noise"], val)
        for k, m in enumerate(show):
            g = s[s.method == m].set_index("noise").loc[NOISES]
            ax.bar(xs + (k - 2) * w, g["mean"], w, yerr=g.ci, capsize=2, color=COLOR[m],
                   hatch="//" if m.startswith("oracle") else None, edgecolor="white", label=LABEL[m])
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(xs, [f"{n}\n(PSD var. {stat.loc[n, 'psd_variation_db']:.1f} dB)" for n in NOISES])
        ax.set_ylabel(ylab)
        ax.grid(axis="x", visible=False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=9, frameon=False)
    _suptitle(fig, "Figure 5: Noise-type comparison (averaged over input SNR −5…20 dB; mean ± 95% CI)")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "fig5_noise_types.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- Fig 6 (RQ2)
def fig6(st: pd.DataFrame) -> None:
    ms = ["M2_spectral_sub", "M3_wiener", "M4_adaptive_wiener"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True, sharey="row")
    for j, m in enumerate(ms):
        d = st[st.method == m]
        for i, val in enumerate(["snr_improvement", "d_stoi"]):
            s = per_utt_mean(d, ["frame_ms", "overlap_pct"], val)
            for ov, ls, mk in ((50.0, "-", "o"), (75.0, "--", "s")):
                g = s[s.overlap_pct == ov]
                axes[i, j].errorbar(g.frame_ms, g["mean"], yerr=g.ci, color=COLOR[m], ls=ls, marker=mk,
                                    capsize=3, label=f"{ov:.0f}% overlap")
            axes[i, j].axvline(32, color="k", lw=0.6, ls=":")
        axes[0, j].set_title(LABEL[m])
        axes[1, j].set_xlabel("Frame length (ms)  [n_fft = 256 / 512 / 1024]")
        axes[1, j].set_xticks([16, 32, 64])
    axes[0, 0].set_ylabel("SNR improvement (dB)")
    axes[1, 0].set_ylabel("STOI change")
    axes[0, 0].legend(fontsize=8)
    _suptitle(fig, "Figure 6: Effect of STFT frame length and overlap (all noises and SNRs; "
                 "dotted = 32 ms used elsewhere)")
    fig.tight_layout()
    fig.savefig(FIG / "fig6_stft_parameters.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- Fig 7 (RQ3)
def fig7(ns: pd.DataFrame) -> None:
    show = ["M3_wiener", "M4_single_rate", "M4_adaptive_wiener", "oracle_noise_wiener"]
    steps = sorted(ns.step_db.unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    w = 0.2
    xs = np.arange(len(steps))
    for ax, noise in zip(axes, sorted(ns.noise.unique(), reverse=True)):
        s = per_utt_mean(ns[ns.noise == noise], ["method", "step_db"], "snr_improvement")
        for k, m in enumerate(show):
            g = s[s.method == m].set_index("step_db").loc[steps]
            ax.bar(xs + (k - 1.5) * w, g["mean"], w, yerr=g.ci, capsize=2, color=COLOR[m],
                   hatch="//" if m.startswith("oracle") else None, edgecolor="white", label=LABEL[m])
        ax.set_xticks(xs, [f"+{s:.0f} dB" if s else "stationary" for s in steps])
        ax.set_xlabel("Noise-level step in the middle of the utterance")
        ax.set_title(f"{noise} noise")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("SNR improvement (dB)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=9, frameon=False)
    _suptitle(fig, "Figure 7: Controlled non-stationarity (input SNR 0/5/10 dB; mean ± 95% CI)")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "fig7_nonstationary_steps.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- statistics
def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired(df, a, b, val, by: dict) -> dict:
    d = df
    for k, v in by.items():
        d = d[d[k] == v]
    keys = [c for c in ("utt_id", "snr_in_target", "noise", "step_db") if c in d.columns]
    w = d.pivot_table(index=keys, columns="method", values=val)
    diff = (w[a] - w[b]).dropna()
    p = stats.wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
    return {"comparison": f"{a} vs {b}", **{k: v for k, v in by.items()}, "metric": val,
            "n_pairs": len(diff), "mean_diff": diff.mean(), "win_rate": (diff > 0).mean(), "p": p}


def significance(main: pd.DataFrame, ns: pd.DataFrame) -> pd.DataFrame:
    tests = []
    for noise in NOISES:
        for val in ("snr_improvement", "d_stoi"):
            for a, b in (("M2_spectral_sub", "M1_bandpass"), ("M3_wiener", "M2_spectral_sub"),
                         ("M4_adaptive_wiener", "M3_wiener")):
                tests.append(paired(main, a, b, val, {"noise": noise}))
    for noise in sorted(ns.noise.unique()):
        for step in sorted(ns.step_db.unique()):
            for a, b in (("M4_adaptive_wiener", "M3_wiener"), ("M4_adaptive_wiener", "M4_single_rate")):
                tests.append(paired(ns, a, b, "snr_improvement", {"noise": noise, "step_db": step}))
    t = pd.DataFrame(tests)
    t["p_holm"] = holm(t.p.values)
    t["significant_0.05"] = t.p_holm < 0.05
    t.to_csv(MET / "significance_tests.csv", index=False)
    return t


def md_table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join([df.index.name or ""] + cols) + " |",
           "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        out.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(out)


def summary(main, ns, st, sig) -> None:
    show = METHODS + ["oracle_noise_wiener"]
    m = main[main.method.isin(show)].copy()
    m["method"] = m.method.map(LABEL)
    parts = ["# Summary tables (test set, tuned parameters)", ""]

    for val, name, fmt in (("snr_improvement", "SNR improvement (dB)", "{:.2f}"),
                           ("d_segsnr", "Segmental SNR improvement (dB)", "{:.2f}"),
                           ("d_stoi", "STOI change (enhanced − noisy)", "{:+.3f}"),
                           ("mse", "MSE (×1e-4)", "{:.2f}")):
        t = m.assign(mse=m.mse * 1e4).pivot_table(index="method", columns="noise", values=val)[NOISES]
        t["all"] = m.assign(mse=m.mse * 1e4).groupby("method")[val].mean()
        t.index.name = "method"
        parts += [f"## {name}, averaged over input SNR", "", md_table(t.loc[[LABEL[s] for s in show]], fmt), ""]

    t = m.pivot_table(index="method", columns="snr_in_target", values="snr_improvement")
    t.index.name = "method"
    parts += ["## SNR improvement (dB) by input SNR, averaged over noise types", "",
              md_table(t.loc[[LABEL[s] for s in show]]), ""]

    t = m.pivot_table(index="method", columns="snr_in_target", values="stoi_out")
    ref = main[main.method == "M1_bandpass"].groupby("snr_in_target").stoi_in.mean()
    t.loc["(noisy input)"] = ref
    t.index.name = "method"
    parts += ["## STOI by input SNR, averaged over noise types", "",
              md_table(t.loc[["(noisy input)"] + [LABEL[s] for s in show]], "{:.3f}"), ""]

    s2 = st.pivot_table(index=["frame_ms", "overlap_pct"], columns="method", values="snr_improvement")
    s2.index = [f"{int(a)} ms / {int(b)}%" for a, b in s2.index]
    s2.index.name = "frame / overlap"
    s2.columns = [LABEL[c] for c in s2.columns]
    parts += ["## RQ2 — STFT parameters: SNR improvement (dB)", "", md_table(s2), ""]
    s3 = st.pivot_table(index=["frame_ms", "overlap_pct"], columns="method", values="d_stoi")
    s3.index = [f"{int(a)} ms / {int(b)}%" for a, b in s3.index]
    s3.index.name = "frame / overlap"
    s3.columns = [LABEL[c] for c in s3.columns]
    parts += ["## RQ2 — STFT parameters: STOI change", "", md_table(s3, "{:+.3f}"), ""]

    r = ns[ns.method.isin(["M3_wiener", "M4_single_rate", "M4_adaptive_wiener", "oracle_noise_wiener"])]
    t = r.pivot_table(index="method", columns=["noise", "step_db"], values="snr_improvement")
    t.columns = [f"{n} +{int(s)} dB" for n, s in t.columns]
    t.index = t.index.map(LABEL)
    t.index.name = "method"
    parts += ["## RQ3 — controlled noise-level steps: SNR improvement (dB)", "", md_table(t), ""]

    sg = sig.copy()
    sg["condition"] = sg.apply(lambda r: r.noise + ("" if pd.isna(r.get("step_db")) else f" step +{int(r.step_db)} dB"), axis=1)
    sg = sg[["comparison", "condition", "metric", "n_pairs", "mean_diff", "win_rate", "p_holm", "significant_0.05"]]
    sg = sg.set_index("comparison")
    parts += ["## Paired Wilcoxon signed-rank tests (Holm-corrected over all tests)", "",
              "Pairs = utterance × input SNR. mean_diff = first − second.", "",
              md_table(sg, "{:.3g}"), ""]
    (MET / "summary_tables.md").write_text("\n".join(parts))


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    main_df, ns, st = load_results()
    fig1_fig2()
    fig3()
    fig4(main_df)
    fig5(main_df)
    fig6(st)
    fig7(ns)
    if REPORT:
        print(f"report figures -> {FIG}")
        return
    sig = significance(main_df, ns)
    summary(main_df, ns, st, sig)
    pd.set_option("display.width", 200)
    print(sig[["comparison", "noise", "step_db", "metric", "mean_diff", "win_rate", "p_holm"]].round(4).to_string())


if __name__ == "__main__":
    main()
