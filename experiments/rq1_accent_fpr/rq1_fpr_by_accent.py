"""RQ1: speaker-weighted FPR for every accent x model x codec x dataset.

Writes results/tables/rq1_fpr_by_accent.csv. See README.md in this folder.

    python experiments/rq1_accent_fpr/rq1_fpr_by_accent.py --model all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

try:
    from src.evaluation import (
        add_corrections,
        bootstrap_mean,
        bootstrap_p,
        ci,
        flag_clips,
        load_config,
        load_scores,
        load_thresholds,
        reference_accents,
        replace_rows,
        reportable_groups,
        rng_for,
        select_models,
        speaker_rates,
    )
except ModuleNotFoundError:  # not installed with `pip install -e .`: fall back to the repo root
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.evaluation import (
        add_corrections,
        bootstrap_mean,
        bootstrap_p,
        ci,
        flag_clips,
        load_config,
        load_scores,
        load_thresholds,
        reference_accents,
        replace_rows,
        reportable_groups,
        rng_for,
        select_models,
        speaker_rates,
    )
from src.evaluation.config import REPO_ROOT

OUT_PATH = REPO_ROOT / "results" / "tables" / "rq1_fpr_by_accent.csv"
CODECS = ["original", "opus_12k", "g711"]
SORT_BY = ["dataset", "model", "codec", "accent"]

COLUMNS = [
    "dataset", "model", "codec", "accent", "n_speakers", "n_clips",
    "fpr", "ci_low", "ci_high",
    "reference_accent", "diff_pp", "diff_ci_low", "diff_ci_high",
    "p_value", "p_holm", "significant_holm",
]


def compute_table(scores: pd.DataFrame, thresholds: dict, config: dict) -> tuple[pd.DataFrame, dict]:
    """The RQ1 table without the Holm columns, and the accent groups left out for size."""
    test, dropped = reportable_groups(scores[scores["split"] == "test"], int(config["reporting"]["min_speakers"]))
    references = reference_accents(test, config)
    flagged = flag_clips(test, thresholds)

    seed = int(config["seed"])
    n_samples = int(config["bootstrap"]["n_samples"])
    level = float(config["bootstrap"]["ci"])

    rows = []
    for (dataset, model, codec), block in flagged.groupby(["dataset", "model", "codec"]):
        rates = {accent: speaker_rates(group) for accent, group in block.groupby("accent")}
        # One set of draws per accent, reused for its CI and for every difference from it.
        draws = {
            accent: bootstrap_mean(r.to_numpy(), n_samples, rng_for(seed, dataset, model, codec, accent))
            for accent, r in rates.items()
        }
        reference = references[dataset]
        for accent, r in rates.items():
            low, high = ci(draws[accent], level)
            row = {
                "dataset": dataset, "model": model, "codec": codec, "accent": accent,
                "n_speakers": len(r), "n_clips": int((block["accent"] == accent).sum()),
                "fpr": 100 * r.mean(), "ci_low": 100 * low, "ci_high": 100 * high,
                "reference_accent": reference,
                "diff_pp": 0.0, "diff_ci_low": 0.0, "diff_ci_high": 0.0, "p_value": float("nan"),
            }
            if accent != reference:
                diff = draws[accent] - draws[reference]
                low, high = ci(diff, level)
                row.update({
                    "diff_pp": 100 * (r.mean() - rates[reference].mean()),
                    "diff_ci_low": 100 * low, "diff_ci_high": 100 * high,
                    "p_value": bootstrap_p(diff),
                })
            rows.append(row)
    return pd.DataFrame(rows), dropped


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="all", help="aasist, ssl or all (default: all models in the config)")
    parser.add_argument("--scores", type=Path, default=None, help="scores table (default: results/scores/scores.csv)")
    parser.add_argument("--thresholds", type=Path, default=None, help="thresholds table (default: results/tables/thresholds.csv)")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help=f"output table (default: {OUT_PATH.relative_to(REPO_ROOT)})")
    parser.add_argument("--config", type=Path, default=None, help="config file (default: configs/config.yaml)")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    models = select_models(args.model, config)
    thresholds = load_thresholds(models, args.thresholds)
    scores = load_scores(models, codecs=CODECS, split="test", path=args.scores)

    table, dropped = compute_table(scores, thresholds, config)
    merged = replace_rows(args.out, table, {"model": models}, sort_by=SORT_BY)
    # Holm runs over the whole merged table, so m doesn't depend on which model ran last.
    merged = add_corrections(merged)[COLUMNS]
    merged.to_csv(args.out, index=False)

    print(f"Wrote {len(merged)} rows to {args.out}")
    for (dataset, accent), n in dropped.items():
        print(f"  Left out {dataset} {accent}: {n} speakers (needs {config['reporting']['min_speakers']}+)")
    missing = sorted(set(config["models"]) - set(merged["model"]))
    if missing:
        print(f"  No rows yet for {', '.join(missing)}: the Holm values aren't final until every model is in the table.")
    return merged


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as err:
        sys.exit(f"Error: {err}")
