"""Speaker bootstrap: reproducible random draws, CIs and p-values.

Speaker-weighted FPR is the mean of per-speaker values, so resampling speakers
means resampling the per-speaker values from speaker_rates or speaker_changes.
"""

from __future__ import annotations

import hashlib

import numpy as np


def rng_for(seed: int, *keys) -> np.random.Generator:
    """Random generator seeded from the config seed plus a group's keys.

    Always pass keys in this order: dataset, model, codec, accent group. The same
    seed and keys always give the same draws, in any run and any order, which is
    what lets RQ4 reproduce RQ2's numbers. Uses SHA-256, not Python's hash(),
    because hash() changes between runs.
    """
    text = "\x1f".join([str(seed), *(str(k) for k in keys)])
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def bootstrap_mean(values, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Resample `values` (one per speaker) with replacement n_samples times.

    Returns the mean of each resample: an array of n_samples draws.
    Pass values in a fixed order (speaker_rates / speaker_changes sort by speaker_id).
    """
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or v.size == 0:
        raise ValueError("values must be a non-empty 1-D array (one value per speaker).")
    if np.isnan(v).any():
        raise ValueError("values contain NaN.")
    idx = rng.integers(0, v.size, size=(n_samples, v.size))
    return v[idx].mean(axis=1)


def ci(draws, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval, e.g. the 2.5th and 97.5th percentiles for 95%."""
    d = np.asarray(draws, dtype=float)
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(d, [tail, 100 - tail])
    return float(low), float(high)


def bootstrap_p(draws) -> float:
    """Two-sided bootstrap p-value for "the true value is 0".

    2 x min(share of draws <= 0, share of draws >= 0), capped at 1.
    With 1,000 draws, the smallest non-zero value is 0.002.
    """
    d = np.asarray(draws, dtype=float)
    p = 2 * min(np.mean(d <= 0), np.mean(d >= 0))
    return float(min(p, 1.0))
