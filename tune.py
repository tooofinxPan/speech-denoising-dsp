"""Phase 3: parameter optimization on the DEVELOPMENT set (never the test set).

For each method a small grid of parameters is evaluated on all 60 dev mixtures
(4 utterances x 3 noises x 5 SNRs). Selection rule:

    maximize mean SNR improvement
    subject to  mean STOI change >= 0     (denoising must not cost intelligibility)

If no configuration satisfies the constraint, the one with the largest STOI
change is chosen. Results: results/metrics/tuning_results.csv,
results/metrics/best_params.json, results/figures/tuning_*.png.

Run:  python tune.py
"""

from __future__ import annotations

import itertools
import json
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
from preprocessing import FS, load_audio          # noqa: E402
from methods import enhance, BEST_PARAMS_FILE, DEFAULT_PARAMS  # noqa: E402
from evaluation import snr, segmental_snr, stoi   # noqa: E402

MET = ROOT / "results" / "metrics"
FIG = ROOT / "results" / "figures"


def grid(**axes) -> list[dict]:
    keys = list(axes)
    return [dict(zip(keys, vals)) for vals in itertools.product(*axes.values())]


GRIDS = {
    "M1_bandpass": grid(low_hz=[80.0, 150.0, 300.0], high_hz=[3400.0, 5000.0, 7000.0], order=[2, 4]),
    "M2_spectral_sub": grid(alpha0=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], beta=[0.002, 0.01, 0.03, 0.1]),
    "M3_wiener": grid(a=[0.8, 0.9, 0.95, 0.98], xi_min_db=[-25.0, -15.0, -10.0]),
    # switch_* = dual-rate tracking chosen by tune_dual_rate.py (dev set)
    "M4_adaptive_wiener": grid(a=[0.8, 0.9, 0.95, 0.98], xi_min_db=[-25.0, -15.0, -10.0],
                               track_alpha=[0.8, 0.9, 0.95], switch_alpha=[0.8], switch_db=[4.5]),
}

# ---------------------------------------------------------------- worker side
_DATA: list = []


def _init(manifest_rows):
    global _DATA
    clean = {}
    for r in manifest_rows:
        if r["utt_id"] not in clean:
            clean[r["utt_id"]] = load_audio(ROOT / "data" / "dev" / "clean" / f"{r['utt_id']}.wav")
    _DATA = []
    for r in manifest_rows:
        x = clean[r["utt_id"]] * r["clean_gain"]
        y = load_audio(ROOT / r["path"])
        _DATA.append((r, x, y, snr(x, y), stoi(x, y, FS), segmental_snr(x, y)))


def _run(job):
    method, params = job
    out = []
    for r, x, y, snr_in, stoi_in, seg_in in _DATA:
        xh = enhance(method, y, FS, **params)
        out.append({"noise": r["noise"], "snr_in_target": r["target_snr_db"],
                    "d_snr": snr(x, xh) - snr_in,
                    "d_segsnr": segmental_snr(x, xh) - seg_in,
                    "d_stoi": stoi(x, xh, FS) - stoi_in})
    df = pd.DataFrame(out)
    summary = {"method": method, **{f"p_{k}": v for k, v in params.items()},
               "params": json.dumps(params),
               "d_snr": df.d_snr.mean(), "d_segsnr": df.d_segsnr.mean(), "d_stoi": df.d_stoi.mean()}
    for n, g in df.groupby("noise"):
        summary[f"d_snr_{n}"] = g.d_snr.mean()
        summary[f"d_stoi_{n}"] = g.d_stoi.mean()
    return summary


# ---------------------------------------------------------------- selection + plots
def select(df: pd.DataFrame) -> dict:
    best = {}
    for m, g in df.groupby("method"):
        ok = g[g.d_stoi >= 0]
        row = ok.loc[ok.d_snr.idxmax()] if len(ok) else g.loc[g.d_stoi.idxmax()]
        best[m] = json.loads(row.params)
        best[m]["_selection"] = "max dSNR s.t. dSTOI>=0" if len(ok) else "max dSTOI (constraint infeasible)"
    return best


def plot_pareto(df: pd.DataFrame, best: dict) -> None:
    colors = {"M1_bandpass": "#0072B2", "M2_spectral_sub": "#D55E00",
              "M3_wiener": "#009E73", "M4_adaptive_wiener": "#CC79A7"}
    markers = {"M1_bandpass": "s", "M2_spectral_sub": "^", "M3_wiener": "o", "M4_adaptive_wiener": "D"}
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for m, g in df.groupby("method"):
        ax.scatter(g.d_stoi, g.d_snr, s=28, alpha=0.55, color=colors[m], marker=markers[m], label=m)
        bp = {k: v for k, v in best[m].items() if not k.startswith("_")}
        b = g[g.params == json.dumps(bp)]
        ax.scatter(b.d_stoi, b.d_snr, s=170, facecolors="none", edgecolors=colors[m], linewidths=2)
        d = DEFAULT_PARAMS[m]
        dflt = g[g.params.apply(lambda s: all(json.loads(s).get(k) == v for k, v in d.items()))]
        ax.scatter(dflt.d_stoi, dflt.d_snr, s=90, marker="x", color=colors[m], linewidths=2)
    ax.axvline(0, color="k", lw=0.8, ls=":")
    ax.set(xlabel="Mean STOI change (enhanced - noisy)", ylabel="Mean SNR improvement (dB)",
           title="Parameter tuning on dev set: each point = one configuration\n"
                 "circle = selected, x = textbook default")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "tuning_pareto.png", dpi=150)
    plt.close(fig)


def plot_wiener_sensitivity(df: pd.DataFrame) -> None:
    """Effect of decision-directed smoothing `a` (best xi_min per a)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for m, c, ls in (("M3_wiener", "#009E73", "-"), ("M4_adaptive_wiener", "#CC79A7", "--")):
        g = df[df.method == m]
        s = g.groupby("p_a")[["d_snr", "d_stoi"]].max()
        axes[0].plot(s.index, s.d_snr, marker="o", color=c, ls=ls, label=m)
        axes[1].plot(s.index, s.d_stoi, marker="o", color=c, ls=ls, label=m)
    axes[0].set(xlabel="Decision-directed smoothing a", ylabel="Mean SNR improvement (dB)")
    axes[1].set(xlabel="Decision-directed smoothing a", ylabel="Mean STOI change")
    axes[1].axhline(0, color="k", lw=0.8, ls=":")
    for a in axes:
        a.grid(alpha=0.3)
        a.legend()
    fig.suptitle("Wiener sensitivity to a (best xi_min for each a, dev set)")
    fig.tight_layout()
    fig.savefig(FIG / "tuning_wiener_a_sensitivity.png", dpi=150)
    plt.close(fig)


def main() -> None:
    man = pd.read_csv(MET / "dev_manifest.csv").to_dict("records")
    jobs = [(m, p) for m, ps in GRIDS.items() for p in ps]
    print(f"{len(jobs)} configurations x {len(man)} dev files")
    workers = max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(man,)) as ex:
        rows = list(ex.map(_run, jobs, chunksize=1))
    df = pd.DataFrame(rows)
    df.to_csv(MET / "tuning_results.csv", index=False)

    best = select(df)
    BEST_PARAMS_FILE.write_text(json.dumps(best, indent=2))
    plot_pareto(df, best)
    plot_wiener_sensitivity(df)

    pd.set_option("display.width", 200)
    for m, g in df.groupby("method"):
        bp = {k: v for k, v in best[m].items() if not k.startswith("_")}
        sel = g[g.params == json.dumps(bp)].iloc[0]
        d = DEFAULT_PARAMS[m]
        dflt = g[g.params.apply(lambda s: all(json.loads(s).get(k) == v for k, v in d.items()))].iloc[0]
        print(f"\n{m}: selected {bp}  [{best[m]['_selection']}]")
        print(f"   default : dSNR {dflt.d_snr:5.2f}  dSegSNR {dflt.d_segsnr:5.2f}  dSTOI {dflt.d_stoi:+.3f}")
        print(f"   selected: dSNR {sel.d_snr:5.2f}  dSegSNR {sel.d_segsnr:5.2f}  dSTOI {sel.d_stoi:+.3f}")


if __name__ == "__main__":
    main()
