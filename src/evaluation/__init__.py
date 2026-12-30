"""Shared evaluation code for threshold calibration and RQ1-RQ4. See README.md."""

from .bootstrap import bootstrap_mean, bootstrap_p, ci, rng_for
from .config import load_config, select_models
from .fpr import (
    calibrate_threshold,
    flag_clips,
    fpr_change,
    speaker_changes,
    speaker_flip_rates,
    speaker_rates,
    speaker_weighted_fpr,
)
from .data_io import load_scores, load_thresholds, replace_rows
from .groups import reference_accents, reportable_groups
from .multiple_testing import add_corrections

__all__ = [
    "add_corrections",
    "bootstrap_mean",
    "bootstrap_p",
    "calibrate_threshold",
    "ci",
    "flag_clips",
    "fpr_change",
    "load_config",
    "load_scores",
    "load_thresholds",
    "reference_accents",
    "replace_rows",
    "reportable_groups",
    "rng_for",
    "select_models",
    "speaker_changes",
    "speaker_flip_rates",
    "speaker_rates",
    "speaker_weighted_fpr",
]
