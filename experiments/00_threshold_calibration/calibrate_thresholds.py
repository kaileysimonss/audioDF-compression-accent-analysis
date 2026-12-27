"""Threshold calibration: one threshold per model at the target FPR on validation speech.

Reads the validation rows (original audio) of the shared scores table, picks each
model's threshold with src.evaluation.calibrate_threshold, and writes
results/tables/thresholds.csv. See README.md in this folder.

    python experiments/00_threshold_calibration/calibrate_thresholds.py --model all
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd

try:
    from src.evaluation import (
        calibrate_threshold,
        flag_clips,
        load_config,
        load_scores,
        replace_rows,
        select_models,
        speaker_weighted_fpr,
    )
except ModuleNotFoundError:  # not installed with `pip install -e .`: fall back to the repo root
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.evaluation import (
        calibrate_threshold,
        flag_clips,
        load_config,
        load_scores,
        replace_rows,
        select_models,
        speaker_weighted_fpr,
    )
from src.evaluation.data_io import THRESHOLDS_PATH

# Below this many validation speakers the threshold is likely to be unstable.
MIN_SPEAKERS_WARNING = 20

COLUMNS = ["model", "threshold", "target_fpr", "achieved_fpr", "n_speakers", "n_clips", "seed"]


def check_validation_rows(scores: pd.DataFrame, config: dict) -> None:
    """Stop if the validation split isn't what calibration assumes.

    Validation rows must all be GLOBE US English (as set in config["split"]), and
    no validation speaker may also appear in the test split.
    """
    split_cfg = config["split"]
    val = scores[scores["split"] == "validation"]
    if val.empty:
        raise ValueError("The scores table has no validation rows.")

    wrong = val[
        (val["dataset"] != split_cfg["validation_dataset"])
        | (val["accent"] != split_cfg["validation_accent"])
    ]
    if not wrong.empty:
        found = wrong.groupby(["dataset", "accent"]).size().to_dict()
        raise ValueError(
            f"Validation rows must all be {split_cfg['validation_dataset']} / "
            f"{split_cfg['validation_accent']}, but found {found}. Check the manifest from src/data."
        )

    leaked = set(val["speaker_id"]) & set(scores.loc[scores["split"] == "test", "speaker_id"])
    if leaked:
        raise ValueError(
            f"{len(leaked)} speaker(s) are in both validation and test, e.g. {sorted(leaked)[:3]}. "
            "Check the manifest from src/data."
        )


def calibrate_model(val: pd.DataFrame, model: str, target_fpr: float, seed: int) -> dict:
    """Threshold and summary row for one model's validation rows (original audio)."""
    rows = val[val["model"] == model]
    if rows.empty:
        raise ValueError(f"No validation rows on original audio for model {model!r}.")
    if rows["score"].isna().any():
        raise ValueError(f"Model {model!r} has missing scores in the validation rows.")

    threshold = calibrate_threshold(rows["score"], rows["speaker_id"], target_fpr)
    achieved = speaker_weighted_fpr(flag_clips(rows, {model: threshold}))
    n_speakers = rows["speaker_id"].nunique()

    if n_speakers < MIN_SPEAKERS_WARNING:
        warnings.warn(
            f"{model}: only {n_speakers} validation speakers; the threshold may be unstable. "
            "Raise this with the team before running the RQs.",
            stacklevel=2,
        )

    return {
        "model": model,
        "threshold": threshold,
        "target_fpr": target_fpr,
        "achieved_fpr": achieved,
        "n_speakers": n_speakers,
        "n_clips": len(rows),
        "seed": seed,
    }


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="all", help="aasist, ssl or all (default: all models in the config)")
    parser.add_argument("--scores", type=Path, default=None, help="scores table (default: results/scores/scores.csv)")
    parser.add_argument("--out", type=Path, default=THRESHOLDS_PATH, help="output table (default: results/tables/thresholds.csv)")
    parser.add_argument("--config", type=Path, default=None, help="config file (default: configs/config.yaml)")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    models = select_models(args.model, config)
    target_fpr = float(config["threshold"]["target_fpr"])
    seed = int(config["seed"])

    # All splits are loaded once so the validation/test overlap can be checked.
    scores = load_scores(models, codecs=["original"], path=args.scores)
    check_validation_rows(scores, config)
    val = scores[scores["split"] == "validation"]

    new_rows = pd.DataFrame([calibrate_model(val, m, target_fpr, seed) for m in models], columns=COLUMNS)
    merged = replace_rows(args.out, new_rows, {"model": models}, sort_by=["model"])

    print(f"Thresholds at target FPR {target_fpr:.1%} (written to {args.out}):")
    for row in new_rows.itertuples():
        print(
            f"  {row.model}: threshold {row.threshold:.4f}, achieved FPR {row.achieved_fpr:.2%} "
            f"({row.n_speakers} speakers, {row.n_clips} clips)"
        )
    kept = sorted(set(merged["model"]) - set(models))
    if kept:
        print(f"Kept existing rows for: {', '.join(kept)}")
    return merged


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as err:
        sys.exit(f"Error: {err}")
