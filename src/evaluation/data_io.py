"""Reading the shared scores and thresholds, and updating output tables."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import REPO_ROOT

SCORES_PATH = REPO_ROOT / "results" / "scores" / "scores.csv"
THRESHOLDS_PATH = REPO_ROOT / "results" / "tables" / "thresholds.csv"


def load_scores(
    models: list[str],
    codecs: list[str] | None = None,
    split: str | None = None,
    path: str | Path | None = None,
) -> pd.DataFrame:
    """Read the scores table, keeping only the requested models, codecs and split.

    Raises an error if a requested model or codec has no rows, so a missing
    inference run is caught here rather than showing up as an empty result.
    """
    path = Path(path) if path is not None else SCORES_PATH
    if not path.exists():
        raise FileNotFoundError(f"No scores table at {path}. Run src/inference first, or git pull.")
    df = pd.read_csv(path)

    missing = sorted(set(models) - set(df["model"]))
    if missing:
        raise ValueError(f"No scores for model(s) {missing} in {path}.")
    df = df[df["model"].isin(models)]

    if codecs is not None:
        missing = sorted(set(codecs) - set(df["codec"]))
        if missing:
            raise ValueError(f"No scores for codec(s) {missing} in {path}.")
        df = df[df["codec"].isin(codecs)]

    if split is not None:
        df = df[df["split"] == split]
        if df.empty:
            raise ValueError(f"No rows with split == {split!r} in {path}.")

    return df.reset_index(drop=True)


def load_thresholds(models: list[str], path: str | Path | None = None) -> dict[str, float]:
    """Read thresholds.csv and return {model: threshold} for the requested models."""
    path = Path(path) if path is not None else THRESHOLDS_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"No thresholds table at {path}. Run experiments/00_threshold_calibration first, or git pull."
        )
    table = pd.read_csv(path)
    thresholds = dict(zip(table["model"], table["threshold"].astype(float)))
    missing = sorted(set(models) - set(thresholds))
    if missing:
        raise ValueError(
            f"No threshold for model(s) {missing}. Run experiments/00_threshold_calibration "
            f"with --model {missing[0]} first."
        )
    return {m: thresholds[m] for m in models}


def replace_rows(
    path: str | Path,
    new_rows: pd.DataFrame,
    key: dict[str, list],
    sort_by: list[str] | None = None,
) -> pd.DataFrame:
    """Replace the rows matching `key` in the table at `path` with `new_rows`, and save.

    `key` maps column names to the values being replaced, e.g. {"model": ["ssl"]}.
    Rows of other models (or codecs) are kept. Every row in `new_rows` must match
    `key`, otherwise rows could be duplicated. Returns the merged table.
    """
    path = Path(path)

    for col, values in key.items():
        if col not in new_rows.columns:
            raise ValueError(f"new_rows has no column {col!r} from key.")
        outside = ~new_rows[col].isin(values)
        if outside.any():
            raise ValueError(
                f"new_rows contains {col} values {sorted(new_rows.loc[outside, col].unique())} "
                f"outside the key {values}."
            )

    if path.exists():
        existing = pd.read_csv(path)
        match = pd.Series(True, index=existing.index)
        for col, values in key.items():
            match &= existing[col].isin(values)
        kept = existing[~match]
        merged = pd.concat([kept, new_rows], ignore_index=True) if len(kept) else new_rows.copy()
    else:
        merged = new_rows.copy()

    sort_by = sort_by if sort_by is not None else list(key)
    merged = merged.sort_values(sort_by, kind="stable").reset_index(drop=True)

    # Write to a temporary file first, so a crash can't leave a half-written table.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    merged.to_csv(tmp, index=False)
    tmp.replace(path)
    return merged
