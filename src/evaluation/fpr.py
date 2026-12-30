"""Flagging clips, speaker-weighted FPR, FPR change and threshold calibration.

These functions work in proportions (0-1). Convert to percent / percentage
points only when building an output table.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

# Tolerance for comparing summed weights with the target FPR (floating point).
_TOL = 1e-9


def flag_clips(scores: pd.DataFrame, thresholds: dict[str, float]) -> pd.DataFrame:
    """Add a boolean `flagged` column: score >= that row's model threshold."""
    missing = sorted(set(scores["model"]) - set(thresholds))
    if missing:
        raise ValueError(f"No threshold for model(s) {missing}.")
    out = scores.copy()
    out["flagged"] = out["score"] >= out["model"].map(thresholds)
    return out


def _check_single(df: pd.DataFrame, columns: list[str]) -> None:
    """Make sure a group doesn't mix models or codecs, which would mix up rates."""
    for col in columns:
        if col in df.columns and df[col].nunique() > 1:
            raise ValueError(
                f"Group mixes several {col} values {sorted(df[col].unique())}; "
                f"filter to one {col} first."
            )


def speaker_rates(df: pd.DataFrame) -> pd.Series:
    """Share of each speaker's clips that are flagged, one value per speaker_id.

    `df` should be one group: one dataset, model, codec and accent.
    """
    if "flagged" not in df.columns:
        raise ValueError("df has no 'flagged' column; call flag_clips first.")
    if df.empty:
        raise ValueError("Empty group: no clips to compute rates from.")
    _check_single(df, ["model", "codec"])
    return df.groupby("speaker_id")["flagged"].mean()


def speaker_weighted_fpr(df: pd.DataFrame) -> float:
    """Speaker-weighted FPR: the mean of per-speaker flagged shares."""
    return float(speaker_rates(df).mean())


def speaker_changes(df: pd.DataFrame, codec: str) -> pd.Series:
    """Per speaker: rate(codec) - rate(original). Used by RQ2 and RQ4.

    `df` should be one group (one dataset, model and accent) containing both the
    original and the `codec` rows. Raises an error if any speaker is missing a
    version, or if a speaker's clips differ between the two versions.
    """
    if codec == "original":
        raise ValueError("codec must be a compressed version, not 'original'.")
    if "flagged" not in df.columns:
        raise ValueError("df has no 'flagged' column; call flag_clips first.")
    _check_single(df, ["model"])

    sub = df[df["codec"].isin(["original", codec])]
    for version in ("original", codec):
        if not (sub["codec"] == version).any():
            raise ValueError(f"Group has no {version!r} rows.")

    if "clip_id" in sub.columns:
        clips = sub.groupby("codec")["clip_id"].apply(frozenset)
        if clips["original"] != clips[codec]:
            raise ValueError(f"The original and {codec} versions don't contain the same clips.")

    rates = sub.groupby(["speaker_id", "codec"])["flagged"].mean().unstack("codec")
    incomplete = rates.index[rates[["original", codec]].isna().any(axis=1)]
    if len(incomplete):
        raise ValueError(f"Speaker(s) missing a version: {list(incomplete)[:5]}")
    return rates[codec] - rates["original"]


def fpr_change(df: pd.DataFrame, codec: str) -> float:
    """FPR change after compression for a group: the mean of speaker_changes."""
    return float(speaker_changes(df, codec).mean())


def _pair_versions(df: pd.DataFrame, codec: str) -> pd.DataFrame:
    """One row per clip_id: speaker_id, flagged on original, flagged on `codec`.

    `df` should be one group from one dataset and model, already flagged. Raises
    an error if the two versions don't contain the same clips, if a clip appears
    twice in one version, or if a clip's speaker differs between versions.
    """
    if codec == "original":
        raise ValueError("codec must be a compressed version, not 'original'.")
    if "flagged" not in df.columns:
        raise ValueError("df has no 'flagged' column; call flag_clips first.")
    _check_single(df, ["model", "dataset"])

    parts = {}
    for version in ("original", codec):
        part = df[df["codec"] == version]
        if part.empty:
            raise ValueError(f"Group has no {version!r} rows.")
        if part["clip_id"].duplicated().any():
            raise ValueError(f"Some clips appear more than once in the {version!r} rows.")
        parts[version] = part.set_index("clip_id")[["speaker_id", "flagged"]]

    orig, comp = parts["original"], parts[codec]
    if set(orig.index) != set(comp.index):
        raise ValueError(f"The original and {codec} versions don't contain the same clips.")
    comp = comp.loc[orig.index]
    if not (orig["speaker_id"] == comp["speaker_id"]).all():
        raise ValueError(f"Some clips have a different speaker_id in the original and {codec} rows.")
    return pd.DataFrame({
        "speaker_id": orig["speaker_id"],
        "original": orig["flagged"].astype(bool),
        "compressed": comp["flagged"].astype(bool),
    })


def speaker_flip_rates(df: pd.DataFrame, codec: str) -> pd.Series:
    """Per speaker: share of their originally accepted clips that `codec` flags. Used by RQ3.

    `df` should be one group from one dataset and model, already flagged, with
    the original and `codec` rows. Only speakers with at least one accepted clip
    (not flagged on original audio) get a value; the others are left out, not
    counted as 0. One value per speaker_id, sorted.
    """
    pairs = _pair_versions(df, codec)
    accepted = pairs[~pairs["original"]]
    return accepted.groupby("speaker_id")["compressed"].mean().astype(float).sort_index()


def calibrate_threshold(scores, speaker_ids, target_fpr: float) -> float:
    """The smallest observed score t whose speaker-weighted FPR (score >= t) is at most target_fpr.

    Each clip is weighted 1 / (number of speakers x that speaker's clip count), so
    every speaker counts equally and the weights sum to 1. Clips with equal scores
    are treated as one group. If even the highest score alone is above the target
    (possible with very few speakers), returns a value just above the highest
    score, so nothing is flagged, and warns.
    """
    s = np.asarray(scores, dtype=float)
    spk = np.asarray(speaker_ids)
    if s.shape != spk.shape or s.ndim != 1 or s.size == 0:
        raise ValueError("scores and speaker_ids must be non-empty 1-D arrays of the same length.")
    if np.isnan(s).any():
        raise ValueError("scores contain NaN.")
    if not 0 < target_fpr < 1:
        raise ValueError("target_fpr must be between 0 and 1.")

    _, spk_index, clip_counts = np.unique(spk, return_inverse=True, return_counts=True)
    weights = 1.0 / (len(clip_counts) * clip_counts[spk_index])

    values, value_index = np.unique(s, return_inverse=True)  # ascending, ties merged
    weight_per_value = np.bincount(value_index, weights=weights)
    fpr_at = np.cumsum(weight_per_value[::-1])[::-1]  # FPR if threshold = values[i]

    ok = fpr_at <= target_fpr + _TOL
    if not ok.any():
        warnings.warn(
            "Even the highest score alone gives an FPR above the target; "
            "returning a threshold that flags nothing. The validation set may be too small.",
            stacklevel=2,
        )
        return float(np.nextafter(values[-1], np.inf))
    return float(values[ok][0])
