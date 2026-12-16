"""Single entry point for the four methods, so every experiment calls them the
same way:  enhance(name, y, fs, **params) -> x_hat.
"""

from __future__ import annotations

import json
from pathlib import Path

from bandpass_filter import bandpass_denoise
from spectral_subtraction import spectral_subtraction
from wiener_filter import wiener_filter
from adaptive_wiener import adaptive_wiener

METHOD_FUNCS = {
    "M1_bandpass": bandpass_denoise,
    "M2_spectral_sub": spectral_subtraction,
    "M3_wiener": wiener_filter,
    "M4_adaptive_wiener": adaptive_wiener,
}

# textbook defaults (Phase 2) — used when no tuned parameters exist
DEFAULT_PARAMS = {
    "M1_bandpass": {"low_hz": 300.0, "high_hz": 3400.0, "order": 4},
    "M2_spectral_sub": {"alpha0": 4.0, "beta": 0.01},
    "M3_wiener": {"a": 0.98, "xi_min_db": -25.0},
    "M4_adaptive_wiener": {"a": 0.98, "xi_min_db": -25.0, "track_alpha": 0.8},
}

BEST_PARAMS_FILE = Path(__file__).resolve().parents[1] / "results" / "metrics" / "best_params.json"


def enhance(name: str, y, fs: int, **params):
    return METHOD_FUNCS[name](y, fs, **params)


def load_params(tuned: bool = True) -> dict:
    if tuned and BEST_PARAMS_FILE.exists():
        return json.loads(BEST_PARAMS_FILE.read_text())
    return {k: dict(v) for k, v in DEFAULT_PARAMS.items()}
