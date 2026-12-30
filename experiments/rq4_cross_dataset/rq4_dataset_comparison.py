"""RQ4: does the FPR change after compression differ between GLOBE and OpenSLR 83?

    python experiments/rq4_cross_dataset/rq4_dataset_comparison.py --model all    # or aasist / ssl

Writes results/tables/rq4_dataset_comparison.csv. With one model, only that model's
rows are replaced; the Holm values are only final once both models are in the table.
See README.md in this folder.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for rq4_common, from any working directory
from rq4_common import (  # noqa: E402  (also puts the repo root on sys.path if needed)
    CODECS, DATASETS, agreement, change_with_draws, ci_pp, fpr_original_pct, group_key, load_test_rows,
)
from src.evaluation import (  # noqa: E402
    add_corrections, bootstrap_p, flag_clips, load_config, load_scores, load_thresholds, replace_rows,
    rng_for, select_models,
)
from src.evaluation.config import REPO_ROOT  # noqa: E402

OUT_PATH = REPO_ROOT / "results" / "tables" / "rq4_dataset_comparison.csv"
COLUMNS = [
    "model", "codec", "accent_shared",
    "n_speakers_globe", "n_speakers_openslr83",
    "fpr_original_globe", "fpr_original_openslr83",
    "change_globe_pp", "change_globe_ci_low", "change_globe_ci_high",
    "change_openslr83_pp", "change_openslr83_ci_low", "change_openslr83_ci_high",
    "diff_pp", "diff_ci_low", "diff_ci_high", "agreement", "p_value",
]


def compute_table(flagged: pd.DataFrame, groups: list[str], models: list[str], config: dict) -> pd.DataFrame:
    """One row per model x codec x shared group (without Holm columns)."""
    seed = int(config["seed"])
    n_samples = int(config["bootstrap"]["n_samples"])
    level = float(config["bootstrap"]["ci"])

    rows = []
    for model in models:
        for codec in CODECS:
            for shared in groups:
                row = {"model": model, "codec": codec, "accent_shared": shared}
                draws, cis = {}, {}
                for dataset in DATASETS:
                    group = flagged[
                        (flagged["model"] == model) & (flagged["dataset"] == dataset) & (flagged["accent_shared"] == shared)
                    ]
                    rng = rng_for(seed, dataset, model, codec, group_key(group, shared))
                    changes, draws[dataset] = change_with_draws(group, codec, rng, n_samples)
                    cis[dataset] = ci_pp(draws[dataset], level)
                    row.update({
                        f"n_speakers_{dataset}": len(changes),
                        f"fpr_original_{dataset}": fpr_original_pct(group),
                        f"change_{dataset}_pp": float(changes.mean()) * 100,
                        f"change_{dataset}_ci_low": cis[dataset][0],
                        f"change_{dataset}_ci_high": cis[dataset][1],
                    })
                diff_draws = draws["globe"] - draws["openslr83"]  # different speakers: resampled separately
                low, high = ci_pp(diff_draws, level)
                row.update({
                    "diff_pp": row["change_globe_pp"] - row["change_openslr83_pp"],
                    "diff_ci_low": low,
                    "diff_ci_high": high,
                    "agreement": agreement(row["change_globe_pp"], cis["globe"],
                                           row["change_openslr83_pp"], cis["openslr83"]),
                    "p_value": bootstrap_p(diff_draws),
                })
                rows.append(row)
    return pd.DataFrame(rows, columns=COLUMNS)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="all", help="aasist, ssl or all (default: all models in the config)")
    parser.add_argument("--scores", type=Path, default=None, help="scores table (default: results/scores/scores.csv)")
    parser.add_argument("--thresholds", type=Path, default=None, help="thresholds table (default: results/tables/thresholds.csv)")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="output table (default: results/tables/rq4_dataset_comparison.csv)")
    parser.add_argument("--config", type=Path, default=None, help="config file (default: configs/config.yaml)")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    models = select_models(args.model, config)
    thresholds = load_thresholds(models, path=args.thresholds)
    scores = load_scores(models, codecs=["original", *CODECS], path=args.scores)
    min_speakers = int(config["reporting"]["min_speakers"])
    test, groups, dropped = load_test_rows(scores, min_speakers)

    table = compute_table(flag_clips(test, thresholds), groups, models, config)
    merged = replace_rows(args.out, table, {"model": models}, sort_by=["model", "codec", "accent_shared"])
    # Holm across the whole merged table (both models), then save the corrected table.
    corrected = add_corrections(merged.drop(columns=["p_holm", "significant_holm"], errors="ignore"))
    corrected = replace_rows(args.out, corrected, {"model": sorted(corrected["model"].unique())},
                             sort_by=["model", "codec", "accent_shared"])

    print(f"RQ4 dataset comparison written to {args.out}")
    for group, counts in dropped.items():
        print(f"  Left out {group}: test speakers {counts} (needs {min_speakers}+ in both)")
    missing = sorted(set(config["models"]) - set(corrected["model"]))
    if missing:
        print(f"  Holm values aren't final: no rows yet for {missing}.")
    return corrected


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as err:
        sys.exit(f"Error: {err}")
