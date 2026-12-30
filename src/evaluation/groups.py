"""Which accent groups are reported, and what each is compared with."""

from __future__ import annotations

import pandas as pd


def reportable_groups(df: pd.DataFrame, min_speakers: int, group_col: str = "accent") -> tuple[pd.DataFrame, dict]:
    """Drop the dataset x group combinations with fewer than min_speakers speakers.

    Returns the kept rows, and {(dataset, group): n_speakers} for the dropped ones.
    """
    counts = df.groupby(["dataset", group_col])["speaker_id"].nunique()
    small = counts[counts < min_speakers]
    keys = pd.MultiIndex.from_frame(df[["dataset", group_col]])
    return df[~keys.isin(small.index)], {k: int(n) for k, n in small.items()}


def reference_accents(df: pd.DataFrame, config: dict) -> dict[str, str]:
    """{dataset: reference accent} for the datasets in df, from reporting.reference_accent.

    Raises an error if a dataset has no reference in the config, or no rows for it.
    """
    configured = config["reporting"]["reference_accent"]
    out = {}
    for dataset in sorted(df["dataset"].unique()):
        if dataset not in configured:
            raise ValueError(f"No reporting.reference_accent for dataset {dataset!r} in configs/config.yaml.")
        reference = configured[dataset]
        if not ((df["dataset"] == dataset) & (df["accent"] == reference)).any():
            raise ValueError(f"Reference accent {reference!r} has no reportable speakers in {dataset!r}.")
        out[dataset] = reference
    return out
