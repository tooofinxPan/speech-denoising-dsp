"""Phase 3 improvement: dual-rate noise tracking for Method 4 (DEV set only).

Problem found in Phase 3: the SPP-MMSE tracker's smoothing factor trades
stationary-noise accuracy (slow, alpha = 0.95) against reaction speed to
noise-level jumps (fast, alpha = 0.8). Variants compared:

  A   baseline           alpha = 0.95                        (tuned M4)
  A'  fast               alpha = 0.8
  B   asymmetric         alpha = 0.95 down, alpha_up up
  C   min-stat floor     alpha = 0.95 + lambda >= B * min_{D frames} S  (D ~ 0.4-0.5 s)
  C2  same, D ~ 1-1.5 s, floor fed back into the recursion or applied to the output only
  D   switch             slow (0.95) and fast (0.8) trackers; use the fast one in frames
                         where its broadband power exceeds the slow one by > switch_db
  E   reset              as D, but the slow tracker's state is reset to the fast one
                         when the jump is detected (fixes D falling back to the stale value)

Each variant runs on the dev utterances x 3 noises x SNR {0,5,10} dB, with the
noise either stationary (step 0 dB) or jumping +12 dB at a random point in the
middle of the utterance. Selection: best mean SNR improvement over both
conditions, subject to losing < 0.1 dB vs. the baseline in the stationary case.

Run:  python tune_dual_rate.py
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from preprocessing import FS, load_audio, noise_segment, mix_at_snr, apply_level_step  # noqa: E402
from adaptive_wiener import adaptive_wiener   # noqa: E402
from evaluation import snr, stoi              # noqa: E402

MET = ROOT / "results" / "metrics"
WIENER = {"a": 0.9, "xi_min_db": -15.0}       # tuned M4 gain parameters

VARIANTS = {"A_baseline_0.95": {"track_alpha": 0.95},
            "A_fast_0.8": {"track_alpha": 0.8}}
for au in (0.5, 0.7, 0.8):
    VARIANTS[f"B_asym_up{au}"] = {"track_alpha": 0.95, "alpha_up": au}
for D in (24, 32):
    for B in (1.0, 1.5, 2.0):
        VARIANTS[f"C_floor_D{D}_B{B}"] = {"track_alpha": 0.95, "floor_frames": D, "floor_bias": B}
# second round: long windows (speech phrases last 1-2 s), with / without feedback
for D in (64, 96):
    for B in (1.0, 1.5):
        for fb in (True, False):
            VARIANTS[f"C2_floor_D{D}_B{B}_{'fb' if fb else 'out'}"] = {
                "track_alpha": 0.95, "floor_frames": D, "floor_bias": B, "floor_feedback": fb}
# switching between a slow and a fast tracker on a broadband level jump
for sd in (2.0, 3.0, 4.5, 6.0):
    VARIANTS[f"D_switch_{sd}dB"] = {"track_alpha": 0.95, "switch_alpha": 0.8, "switch_db": sd}
# third round: switch with state reset (slow tracker jumps to the fast one, no fall-back)
for ra in (0.7, 0.8):
    for rd in (2.0, 3.0, 4.5):
        VARIANTS[f"E_reset_a{ra}_{rd}dB"] = {"track_alpha": 0.95, "reset_alpha": ra, "reset_db": rd}


def make_conditions() -> list[tuple]:
    uids = pd.read_csv(MET / "dev_utterances.csv").utt_id.tolist()
    rng = np.random.default_rng(777)
    conds = []
    for u in uids:
        x = load_audio(ROOT / "data" / "dev" / "clean" / f"{u}.wav")
        for n in ("white", "subway", "crowd"):
            d = load_audio(ROOT / "data" / "noise" / f"{n}.wav")
            for step in (0, 12):
                for s in (0, 5, 10):
                    seg, _ = noise_segment(d, len(x), rng)
                    t_step = int(rng.uniform(0.4, 0.6) * len(x))
                    y, xs, _ = mix_at_snr(x, apply_level_step(seg, step, t_step), s)
                    conds.append((u, n, step, s, xs, y))
    return conds


_C: list = []


def _init():
    global _C
    _C = make_conditions()


def _run(item):
    name, params = item
    rows = []
    for u, n, step, s, x, y in _C:
        xh = adaptive_wiener(y, FS, **WIENER, **params)
        rows.append({"variant": name, "noise": n, "step_db": step, "snr_in": s,
                     "d_snr": snr(x, xh) - snr(x, y), "d_stoi": stoi(x, xh, FS) - stoi(x, y, FS)})
    return rows


def main() -> None:
    workers = max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        rows = [r for rs in ex.map(_run, VARIANTS.items()) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(MET / "dual_rate_dev_results.csv", index=False)

    pd.set_option("display.width", 200)
    tab = df.pivot_table(index="variant", columns="step_db", values=["d_snr", "d_stoi"]).round(3)
    tab[("d_snr_mean", "")] = df.groupby("variant").d_snr.mean().round(3)
    print(tab.sort_values(("d_snr_mean", ""), ascending=False))
    print("\nper noise (d_snr):")
    print(df.pivot_table(index="variant", columns=["step_db", "noise"], values="d_snr").round(2))

    base_stat = tab.loc["A_baseline_0.95", ("d_snr", 0)]
    ok = tab[tab[("d_snr", 0)] >= base_stat - 0.1]
    best = ok[("d_snr_mean", "")].idxmax()
    print(f"\nselected: {best}  {VARIANTS[best]}")
    (MET / "dual_rate_selected.json").write_text(json.dumps({"variant": best, **VARIANTS[best]}, indent=2))


if __name__ == "__main__":
    main()
