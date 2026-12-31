"""Repeat-level summaries; resampling uses a fixed seed for reproducibility."""
from __future__ import annotations

import numpy as np


def describe(values: list[float | int], *, seed: int = 42, bootstrap_draws: int = 4000) -> dict:
    if not values:
        raise ValueError("at least one measurement is required")
    if bootstrap_draws < 1:
        raise ValueError("bootstrap_draws must be positive")
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = array[rng.integers(0, len(array), size=(bootstrap_draws, len(array)))].mean(axis=1)
    lower, upper = np.percentile(means, [2.5, 97.5])
    return {
        "n": len(array), "mean": float(array.mean()),
        "median": float(np.median(array)),
        "standard_deviation": float(array.std(ddof=1)) if len(array) > 1 else None,
        "p95": float(np.percentile(array, 95)),
        "bootstrap_mean_95_ci": [float(lower), float(upper)],
    }
