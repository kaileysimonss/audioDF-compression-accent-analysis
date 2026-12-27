"""RQ4, EXPLORATORY score-shift analysis (added after seeing the scores).

How much does compression move each detector's raw score, for accent groups found
in both datasets? Unlike the FPR analysis, this doesn't depend on the threshold, so
it still shows movement in OpenSLR 83, whose FPRs are near 0% at the GLOBE-based
threshold. See README.md in this folder.

    python experiments/rq4_cross_dataset/exploratory/rq4_score_shift.py --model all

Shift sizes are in each detector's own score units, so they must NOT be compared
between AASIST and SSL.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from src.evaluation import bootstrap_mean, ci, load_config, load_scores, replace_rows, rng_for, select_models
except ModuleNotFoundError:  # not installed with `pip install -e .`: fall back to the repo root
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from src.evaluation import bootstrap_mean, ci, load_config, load_scores, replace_rows, rng_for, select_models
from src.evaluation.config import REPO_ROOT

OUT_PATH = REPO_ROOT / "results" / "tables" / "rq4_exploratory_score_shift.csv"
ANALYSIS_LABEL = "exploratory: added after seeing the scores"
DATASETS = ("globe", "openslr83")
CODECS = ("opus_12k", "g711")

COLUMNS = [
    "analysis", "model", "codec", "accent_shared",
    "n_speakers_globe", "n_speakers_openslr83", "n_clips_globe", "n_clips_openslr83",
    "shift_globe", "shift_globe_ci_low", "shift_globe_ci_high",
    "shift_openslr83", "shift_openslr83_ci_low", "shift_openslr83_ci_high",
    "diff_globe_minus_openslr83", "diff_ci_low", "diff_ci_high",
]


def clip_score_shifts(scores: pd.DataFrame, codec: str) -> pd.DataFrame:
    """One row per model x clip: score(codec) - score(original).

    Clips are paired on model and clip_id. Raises an error if a clip is missing a
    version or appears twice, since the shift would then be wrong.
    """
    keys = ["model", "clip_id"]
    meta = ["speaker_id", "dataset", "accent", "accent_shared"]
    orig = scores[scores["codec"] == "original"]
    comp = scores[scores["codec"] == codec]
    for name, part in (("original", orig), (codec, comp)):
        if part.empty:
            raise ValueError(f"No {name!r} rows to compute score shifts from.")
        dup = part.duplicated(keys)
        if dup.any():
            raise ValueError(f"{dup.sum()} duplicate {name} rows for the same model and clip.")

    paired = orig[keys + meta + ["score"]].merge(
        comp[keys + ["score"]], on=keys, how="outer", suffixes=("_original", "_codec"), indicator=True
    )
    unpaired = paired["_merge"] != "both"
    if unpaired.any():
        examples = paired.loc[unpaired, "clip_id"].head(3).tolist()
        raise ValueError(f"{unpaired.sum()} clip(s) lack an original or {codec} version, e.g. {examples}.")

    paired["shift"] = paired["score_codec"] - paired["score_original"]
    return paired[keys + meta + ["shift"]]


def speaker_shifts(clip_shifts: pd.DataFrame) -> pd.Series:
    """Mean shift per speaker, one value per speaker_id (sorted), for one group."""
    if clip_shifts.empty:
        raise ValueError("Empty group: no clips to compute shifts from.")
    for col in ("model", "dataset"):
        if clip_shifts[col].nunique() > 1:
            raise ValueError(f"Group mixes several {col} values; filter to one first.")
    return clip_shifts.groupby("speaker_id")["shift"].mean()


def group_key(group: pd.DataFrame, accent_shared: str) -> str:
    """The `group` key for rng_for, by the same rule as the RQ4 FPR analysis.

    The single accent's name if the shared group is one accent in this dataset,
    otherwise the accent_shared name (e.g. OpenSLR 83's three England groups).
    """
    accents = group["accent"].unique()
    return str(accents[0]) if len(accents) == 1 else str(accent_shared)


def eligible_groups(test: pd.DataFrame, min_speakers: int) -> tuple[list[str], dict[str, dict[str, int]]]:
    """Shared groups with at least min_speakers test speakers in BOTH datasets.

    Returns the kept groups and, for the dropped ones, their speaker counts.
    """
    counts = (
        test.groupby(["accent_shared", "dataset"])["speaker_id"].nunique().unstack("dataset")
        .reindex(columns=list(DATASETS)).fillna(0).astype(int)
    )
    ok = (counts >= min_speakers).all(axis=1)
    dropped = {g: counts.loc[g].to_dict() for g in counts.index[~ok]}
    return sorted(counts.index[ok]), dropped


def compute_shift_table(scores: pd.DataFrame, models: list[str], config: dict) -> tuple[pd.DataFrame, dict]:
    """The exploratory score-shift table for the given models."""
    test = scores[(scores["split"] == "test") & scores["accent_shared"].notna()]
    if test.empty:
        raise ValueError("No test rows with an accent_shared value; check the manifest from src/data.")

    min_speakers = int(config["reporting"]["min_speakers"])
    groups, dropped = eligible_groups(test[test["codec"] == "original"], min_speakers)
    if not groups:
        raise ValueError(f"No shared accent group has {min_speakers}+ test speakers in both datasets.")

    seed = int(config["seed"])
    n_samples = int(config["bootstrap"]["n_samples"])
    level = float(config["bootstrap"]["ci"])

    rows = []
    for codec in CODECS:
        shifts = clip_score_shifts(test, codec)
        for model in models:
            for shared in groups:
                row = {"analysis": ANALYSIS_LABEL, "model": model, "codec": codec, "accent_shared": shared}
                draws = {}
                for dataset in DATASETS:
                    group = shifts[
                        (shifts["model"] == model) & (shifts["dataset"] == dataset) & (shifts["accent_shared"] == shared)
                    ]
                    per_speaker = speaker_shifts(group)
                    rng = rng_for(seed, dataset, model, codec, group_key(group, shared))
                    draws[dataset] = bootstrap_mean(per_speaker.to_numpy(), n_samples, rng)
                    low, high = ci(draws[dataset], level)
                    row.update({
                        f"n_speakers_{dataset}": len(per_speaker),
                        f"n_clips_{dataset}": len(group),
                        f"shift_{dataset}": float(per_speaker.mean()),
                        f"shift_{dataset}_ci_low": low,
                        f"shift_{dataset}_ci_high": high,
                    })
                diff_draws = draws["globe"] - draws["openslr83"]  # datasets resampled separately
                low, high = ci(diff_draws, level)
                row.update({
                    "diff_globe_minus_openslr83": row["shift_globe"] - row["shift_openslr83"],
                    "diff_ci_low": low,
                    "diff_ci_high": high,
                })
                rows.append(row)
    return pd.DataFrame(rows, columns=COLUMNS), dropped


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="all", help="aasist, ssl or all (default: all models in the config)")
    parser.add_argument("--scores", type=Path, default=None, help="scores table (default: results/scores/scores.csv)")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help=f"output table (default: {OUT_PATH.relative_to(REPO_ROOT)})")
    parser.add_argument("--config", type=Path, default=None, help="config file (default: configs/config.yaml)")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    models = select_models(args.model, config)
    scores = load_scores(models, codecs=["original", *CODECS], split="test", path=args.scores)

    table, dropped = compute_shift_table(scores, models, config)
    merged = replace_rows(args.out, table, {"model": models}, sort_by=["model", "codec", "accent_shared"])

    print(f"EXPLORATORY score shift (compressed minus original), written to {args.out}")
    for group, counts in dropped.items():
        print(f"  Left out {group}: test speakers {counts} (needs {config['reporting']['min_speakers']}+ in both)")
    print("  Shifts are in each detector's own score units: don't compare AASIST with SSL.")
    return merged


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as err:
        sys.exit(f"Error: {err}")
