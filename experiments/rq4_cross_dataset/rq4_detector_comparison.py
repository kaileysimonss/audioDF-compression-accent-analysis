"""RQ4: does the FPR change after compression differ between SSL and AASIST?

    python experiments/rq4_cross_dataset/rq4_detector_comparison.py

Needs both detectors at once, so there is no --model option, and the whole table
results/tables/rq4_detector_comparison.csv is rewritten each time. See README.md
in this folder.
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
    add_corrections, bootstrap_mean, bootstrap_p, flag_clips, load_config, load_scores, load_thresholds,
    rng_for,
)
from src.evaluation.config import REPO_ROOT  # noqa: E402

OUT_PATH = REPO_ROOT / "results" / "tables" / "rq4_detector_comparison.csv"
MODELS = ("aasist", "ssl")
DIFF_KEY = "ssl_minus_aasist"
COLUMNS = [
    "dataset", "codec", "accent_shared", "n_speakers",
    "fpr_original_aasist", "fpr_original_ssl",
    "change_aasist_pp", "change_aasist_ci_low", "change_aasist_ci_high",
    "change_ssl_pp", "change_ssl_ci_low", "change_ssl_ci_high",
    "diff_pp", "diff_ci_low", "diff_ci_high", "agreement", "p_value",
]


def check_same_clips(group: pd.DataFrame, codec: str) -> None:
    """Both detectors must score the same clips (original and codec) in a group."""
    sub = group[group["codec"].isin(["original", codec])]
    clips = {m: frozenset(zip(sub.loc[sub["model"] == m, "clip_id"], sub.loc[sub["model"] == m, "codec"]))
             for m in MODELS}
    if clips["aasist"] != clips["ssl"]:
        raise ValueError(f"AASIST and SSL don't cover the same {codec} / original clips in this group.")


def compute_table(flagged: pd.DataFrame, groups: list[str], config: dict) -> pd.DataFrame:
    """One row per dataset x codec x shared group (without Holm columns)."""
    seed = int(config["seed"])
    n_samples = int(config["bootstrap"]["n_samples"])
    level = float(config["bootstrap"]["ci"])

    rows = []
    for dataset in DATASETS:
        for codec in CODECS:
            for shared in groups:
                group = flagged[(flagged["dataset"] == dataset) & (flagged["accent_shared"] == shared)]
                check_same_clips(group, codec)
                key = group_key(group, shared)
                row = {"dataset": dataset, "codec": codec, "accent_shared": shared}
                changes, cis = {}, {}
                for model in MODELS:
                    by_model = group[group["model"] == model]
                    # Same rng keys as the dataset comparison, so these numbers match that table.
                    rng = rng_for(seed, dataset, model, codec, key)
                    changes[model], draws = change_with_draws(by_model, codec, rng, n_samples)
                    cis[model] = ci_pp(draws, level)
                    row.update({
                        f"fpr_original_{model}": fpr_original_pct(by_model),
                        f"change_{model}_pp": float(changes[model].mean()) * 100,
                        f"change_{model}_ci_low": cis[model][0],
                        f"change_{model}_ci_high": cis[model][1],
                    })
                if not changes["aasist"].index.equals(changes["ssl"].index):
                    raise ValueError(f"AASIST and SSL cover different speakers in {dataset} {shared}.")
                per_speaker = changes["ssl"] - changes["aasist"]  # same speakers: paired
                diff_draws = bootstrap_mean(per_speaker.to_numpy(), n_samples,
                                            rng_for(seed, dataset, DIFF_KEY, codec, key))
                low, high = ci_pp(diff_draws, level)
                row.update({
                    "n_speakers": len(per_speaker),
                    "diff_pp": float(per_speaker.mean()) * 100,
                    "diff_ci_low": low,
                    "diff_ci_high": high,
                    "agreement": agreement(row["change_aasist_pp"], cis["aasist"], row["change_ssl_pp"], cis["ssl"]),
                    "p_value": bootstrap_p(diff_draws),
                })
                rows.append(row)
    return pd.DataFrame(rows, columns=COLUMNS)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", type=Path, default=None, help="scores table (default: results/scores/scores.csv)")
    parser.add_argument("--thresholds", type=Path, default=None, help="thresholds table (default: results/tables/thresholds.csv)")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="output table (default: results/tables/rq4_detector_comparison.csv)")
    parser.add_argument("--config", type=Path, default=None, help="config file (default: configs/config.yaml)")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    thresholds = load_thresholds(list(MODELS), path=args.thresholds)
    scores = load_scores(list(MODELS), codecs=["original", *CODECS], path=args.scores)
    min_speakers = int(config["reporting"]["min_speakers"])
    test, groups, dropped = load_test_rows(scores, min_speakers)

    table = add_corrections(compute_table(flag_clips(test, thresholds), groups, config))
    table = table.sort_values(["dataset", "codec", "accent_shared"], kind="stable").reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    table.to_csv(tmp, index=False)
    tmp.replace(args.out)

    print(f"RQ4 detector comparison written to {args.out}")
    for group, counts in dropped.items():
        print(f"  Left out {group}: test speakers {counts} (needs {min_speakers}+ in both)")
    return table


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as err:
        sys.exit(f"Error: {err}")
