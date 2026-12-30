"""RQ3: how often does the same clip flip from accepted to flagged after compression?

    python experiments/rq3_clip_flips/rq3_clip_flips.py --model all    # or aasist / ssl

Writes results/tables/rq3_flip_rates.csv and results/tables/rq3_codec_difference.csv.
With one model, only that model's rows are replaced. The Holm values in the codec
difference table are only final once both models are in it. See README.md in this folder.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from src.evaluation import (
        add_corrections, bootstrap_mean, bootstrap_p, ci, flag_clips, fpr_change, load_config,
        load_scores, load_thresholds, replace_rows, rng_for, select_models, speaker_flip_rates,
    )
except ModuleNotFoundError:  # not installed with `pip install -e .`: fall back to the repo root
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.evaluation import (
        add_corrections, bootstrap_mean, bootstrap_p, ci, flag_clips, fpr_change, load_config,
        load_scores, load_thresholds, replace_rows, rng_for, select_models, speaker_flip_rates,
    )
from src.evaluation.config import REPO_ROOT
from src.evaluation.fpr import _pair_versions

TABLES = REPO_ROOT / "results" / "tables"
FLIP_PATH = TABLES / "rq3_flip_rates.csv"
DIFF_PATH = TABLES / "rq3_codec_difference.csv"
CODECS = ("opus_12k", "g711")
ALL = "all"
DIFF_KEY = "g711_minus_opus_12k"
# newly_flagged - newly_accepted must equal RQ2's fpr_change up to floating-point error.
CHECK_TOL_PP = 1e-9

FLIP_COLUMNS = [
    "dataset", "model", "codec", "accent",
    "n_speakers", "n_clips", "n_speakers_excluded", "n_accepted", "n_flipped",
    "flip_rate", "ci_low", "ci_high", "newly_flagged_pp", "newly_accepted_pp",
]
DIFF_COLUMNS = [
    "dataset", "model", "n_speakers", "flip_rate_opus_12k", "flip_rate_g711",
    "diff_pp", "diff_ci_low", "diff_ci_high", "p_value",
]


def direction_shares(group: pd.DataFrame, codec: str) -> pd.DataFrame:
    """Per speaker, over ALL their clips: share newly flagged and share newly accepted."""
    pairs = _pair_versions(group, codec)
    pairs["newly_flagged"] = ~pairs["original"] & pairs["compressed"]
    pairs["newly_accepted"] = pairs["original"] & ~pairs["compressed"]
    return pairs.groupby("speaker_id")[["newly_flagged", "newly_accepted"]].mean()


def flip_row(group: pd.DataFrame, codec: str, keys: dict, seed: int, n_samples: int, level: float) -> dict:
    """One row of the flip rate table for one dataset x model x codec x accent group.

    `group` holds that group's flagged original and `codec` rows.
    """
    pairs = _pair_versions(group, codec)
    accepted = ~pairs["original"]
    rates = speaker_flip_rates(group, codec)
    shares = direction_shares(group, codec)

    newly_flagged_pp = float(shares["newly_flagged"].mean()) * 100
    newly_accepted_pp = float(shares["newly_accepted"].mean()) * 100
    change_pp = fpr_change(group, codec) * 100
    if abs((newly_flagged_pp - newly_accepted_pp) - change_pp) > CHECK_TOL_PP:
        raise ValueError(
            f"Check against RQ2 failed for {keys}, {codec}: newly flagged - newly accepted = "
            f"{newly_flagged_pp - newly_accepted_pp:.6f} pp, but fpr_change = {change_pp:.6f} pp."
        )

    if rates.empty:  # every clip was flagged on original audio: the flip rate is undefined
        warnings.warn(f"No accepted clips in {keys} ({codec}); flip_rate left empty.", stacklevel=2)
        flip_rate = low = high = np.nan
    else:
        rng = rng_for(seed, keys["dataset"], keys["model"], codec, keys["accent"])
        draws = bootstrap_mean(rates.to_numpy(), n_samples, rng)
        flip_rate = float(rates.mean()) * 100
        low, high = (v * 100 for v in ci(draws, level))

    return {
        **keys, "codec": codec,
        "n_speakers": pairs["speaker_id"].nunique(),
        "n_clips": len(pairs),
        "n_speakers_excluded": pairs["speaker_id"].nunique() - len(rates),
        "n_accepted": int(accepted.sum()),
        "n_flipped": int((accepted & pairs["compressed"]).sum()),
        "flip_rate": flip_rate, "ci_low": low, "ci_high": high,
        "newly_flagged_pp": newly_flagged_pp, "newly_accepted_pp": newly_accepted_pp,
    }


def diff_row(group: pd.DataFrame, keys: dict, seed: int, n_samples: int, level: float) -> dict:
    """G.711 minus Opus flip rate for one dataset x model (all accents), paired by speaker."""
    opus = speaker_flip_rates(group, "opus_12k")
    g711 = speaker_flip_rates(group, "g711")
    # Which clips are accepted depends only on the original audio, so the speakers must match.
    if not opus.index.equals(g711.index):
        raise ValueError(f"Opus and G.711 flip rates cover different speakers in {keys}.")
    row = {**keys, "n_speakers": len(opus)}
    if opus.empty:
        warnings.warn(f"No accepted clips in {keys}; codec difference left empty.", stacklevel=2)
        return {**row, **{c: np.nan for c in DIFF_COLUMNS if c not in row}}

    per_speaker = g711 - opus
    rng = rng_for(seed, keys["dataset"], keys["model"], DIFF_KEY, ALL)
    draws = bootstrap_mean(per_speaker.to_numpy(), n_samples, rng)
    low, high = ci(draws, level)
    return {
        **row,
        "flip_rate_opus_12k": float(opus.mean()) * 100,
        "flip_rate_g711": float(g711.mean()) * 100,
        "diff_pp": float(per_speaker.mean()) * 100,
        "diff_ci_low": low * 100,
        "diff_ci_high": high * 100,
        "p_value": bootstrap_p(draws),
    }


def reportable_accents(original: pd.DataFrame, min_speakers: int) -> tuple[list[str], dict[str, int]]:
    """Accents in one dataset with at least min_speakers test speakers, and the dropped ones' counts."""
    counts = original.groupby("accent")["speaker_id"].nunique()
    kept = sorted(counts.index[counts >= min_speakers])
    dropped = {a: int(n) for a, n in counts.items() if n < min_speakers}
    return kept, dropped


def compute_tables(flagged: pd.DataFrame, models: list[str], config: dict):
    """Both RQ3 tables (diff table without Holm columns) from flagged test rows."""
    seed = int(config["seed"])
    n_samples = int(config["bootstrap"]["n_samples"])
    level = float(config["bootstrap"]["ci"])
    min_speakers = int(config["reporting"]["min_speakers"])

    flip_rows, diff_rows, dropped = [], [], {}
    for dataset in sorted(flagged["dataset"].unique()):
        in_dataset = flagged[flagged["dataset"] == dataset]
        accents, dropped[dataset] = reportable_accents(in_dataset[in_dataset["codec"] == "original"], min_speakers)
        for model in models:
            group_all = in_dataset[in_dataset["model"] == model]
            if group_all.empty:
                raise ValueError(f"No test rows for {dataset}, {model}.")
            for codec in CODECS:
                # `all` averages over every test speaker directly, not over the accent rows.
                flip_rows.append(flip_row(group_all, codec, {"dataset": dataset, "model": model, "accent": ALL},
                                          seed, n_samples, level))
                for accent in accents:
                    group = group_all[group_all["accent"] == accent]
                    flip_rows.append(flip_row(group, codec, {"dataset": dataset, "model": model, "accent": accent},
                                              seed, n_samples, level))
            diff_rows.append(diff_row(group_all, {"dataset": dataset, "model": model}, seed, n_samples, level))

    flips = pd.DataFrame(flip_rows)[FLIP_COLUMNS]
    diffs = pd.DataFrame(diff_rows)[DIFF_COLUMNS]
    return flips, diffs, dropped


def main(argv: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="all", help="aasist, ssl or all (default: all models in the config)")
    parser.add_argument("--scores", type=Path, default=None, help="scores table (default: results/scores/scores.csv)")
    parser.add_argument("--thresholds", type=Path, default=None, help="thresholds table (default: results/tables/thresholds.csv)")
    parser.add_argument("--out-dir", type=Path, default=TABLES, help="folder for both output tables (default: results/tables)")
    parser.add_argument("--config", type=Path, default=None, help="config file (default: configs/config.yaml)")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    models = select_models(args.model, config)
    thresholds = load_thresholds(models, path=args.thresholds)
    scores = load_scores(models, codecs=["original", *CODECS], split="test", path=args.scores)
    flagged = flag_clips(scores, thresholds)

    flips, diffs, dropped = compute_tables(flagged, models, config)

    flip_path = args.out_dir / FLIP_PATH.name
    diff_path = args.out_dir / DIFF_PATH.name
    merged_flips = replace_rows(flip_path, flips, {"model": models}, sort_by=["dataset", "model", "codec", "accent"])
    merged_diffs = replace_rows(diff_path, diffs, {"model": models}, sort_by=["dataset", "model"])
    # Holm across the whole merged table (both models), then save the corrected table.
    corrected = add_corrections(merged_diffs.drop(columns=["p_holm", "significant_holm"], errors="ignore"))
    corrected = replace_rows(diff_path, corrected, {"model": sorted(corrected["model"].unique())},
                             sort_by=["dataset", "model"])

    print(f"RQ3 written to {flip_path} and {diff_path}")
    for dataset, groups in dropped.items():
        for accent, n in groups.items():
            print(f"  No accent row for {dataset} {accent}: {n} test speakers "
                  f"(needs {config['reporting']['min_speakers']}+); still counted in 'all'.")
    missing = sorted(set(config["models"]) - set(corrected["model"]))
    if missing:
        print(f"  Holm values aren't final: no rows yet for {missing}.")
    return merged_flips, corrected


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as err:
        sys.exit(f"Error: {err}")
