"""Shared pieces of the two RQ4 FPR comparisons: group checks, changes with CIs, agreement.

See README.md in this folder. Proportions are converted to percent / pp here, when
building output rows.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from src.evaluation import bootstrap_mean, ci, speaker_changes, speaker_weighted_fpr, rng_for
except ModuleNotFoundError:  # not installed with `pip install -e .`: fall back to the repo root
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.evaluation import bootstrap_mean, ci, speaker_changes, speaker_weighted_fpr, rng_for

DATASETS = ("globe", "openslr83")
CODECS = ("opus_12k", "g711")


def check_groups(test: pd.DataFrame) -> None:
    """Stop if the accent_shared column can't be trusted. `test` is every test row, mapped or not.

    Errors if no row has an accent_shared value, if a shared group has speakers in
    only one dataset, or if within a dataset one accent maps to more than one
    accent_shared value or is only partly mapped.
    """
    if test["accent_shared"].isna().all():
        raise ValueError("No row has an accent_shared value; check src/data/accent_map.csv and the manifest.")

    for (dataset, accent), values in test.groupby(["dataset", "accent"])["accent_shared"]:
        mapped = values.dropna().unique()
        if len(mapped) > 1:
            raise ValueError(f"{dataset} accent {accent!r} maps to several accent_shared values {sorted(mapped)}.")
        if len(mapped) == 1 and values.isna().any():
            raise ValueError(f"{dataset} accent {accent!r} is only partly mapped to accent_shared.")

    present = test.dropna(subset=["accent_shared"]).groupby("accent_shared")["dataset"].unique()
    for group, datasets in present.items():
        missing = sorted(set(DATASETS) - set(datasets))
        if missing:
            raise ValueError(f"Shared group {group!r} has no speakers in {missing}.")


def eligible_groups(test: pd.DataFrame, min_speakers: int) -> tuple[list[str], dict[str, dict[str, int]]]:
    """Shared groups with at least min_speakers test speakers in BOTH datasets.

    Returns the kept groups and, for the dropped ones, their speaker counts.
    """
    original = test[(test["codec"] == "original") & test["accent_shared"].notna()]
    counts = (
        original.groupby(["accent_shared", "dataset"])["speaker_id"].nunique().unstack("dataset")
        .reindex(columns=list(DATASETS)).fillna(0).astype(int)
    )
    ok = (counts >= min_speakers).all(axis=1)
    dropped = {g: counts.loc[g].to_dict() for g in counts.index[~ok]}
    return sorted(counts.index[ok]), dropped


def group_key(group: pd.DataFrame, accent_shared: str) -> str:
    """The `group` key for rng_for: the accent's name if the shared group is a single
    accent in this dataset (so draws match RQ2), otherwise the accent_shared name."""
    accents = group["accent"].unique()
    return str(accents[0]) if len(accents) == 1 else str(accent_shared)


def change_with_draws(group: pd.DataFrame, codec: str, rng: np.random.Generator, n_samples: int):
    """Per-speaker changes (proportions), and bootstrap draws of their mean.

    `group` is one dataset x model x accent_shared group, flagged, with original
    and `codec` rows.
    """
    changes = speaker_changes(group, codec)
    return changes, bootstrap_mean(changes.to_numpy(), n_samples, rng)


def fpr_original_pct(group: pd.DataFrame) -> float:
    """Speaker-weighted FPR on original audio, in percent."""
    return speaker_weighted_fpr(group[group["codec"] == "original"]) * 100


def ci_pp(draws: np.ndarray, level: float) -> tuple[float, float]:
    low, high = ci(draws, level)
    return low * 100, high * 100


def agreement(change_a: float, ci_a: tuple[float, float], change_b: float, ci_b: tuple[float, float]) -> str:
    """same_direction / opposite / inconclusive, from two changes and their CIs."""
    def excludes_zero(c):
        return c[0] > 0 or c[1] < 0

    if not (excludes_zero(ci_a) and excludes_zero(ci_b)):
        return "inconclusive"
    return "same_direction" if np.sign(change_a) == np.sign(change_b) else "opposite"


def load_test_rows(scores: pd.DataFrame, min_speakers: int):
    """Check the groups on all test rows, then keep mapped rows of the eligible groups."""
    test = scores[scores["split"] == "test"]
    check_groups(test)
    groups, dropped = eligible_groups(test, min_speakers)
    if not groups:
        raise ValueError(f"No shared accent group has {min_speakers}+ test speakers in both datasets.")
    kept = test[test["accent_shared"].isin(groups)].reset_index(drop=True)
    return kept, groups, dropped
