# Evaluation (shared functions)

**Status: implemented and tested.** Run the tests from the repo root with `pytest src/evaluation`. Import with `from src.evaluation import ...` after the one-time `pip install -e .` (see the main README).

Shared code used by threshold calibration and every RQ script. Nothing here is run on its own. Its job is to make sure **every script calculates things the same way**: one definition of "flagged", of speaker-weighted FPR, of the bootstrap, and of p-values and corrections.

**Rule:** if two scripts need the same calculation, it lives here. RQ scripts should only load data, call these functions, build their table and save it.

## Conventions used everywhere

- **Score direction:** higher score = more likely fake (set in `src/inference/`).
- **Flagged:** a clip is flagged if `score >= threshold` for its model.
- **Speaker-weighted FPR:** for each speaker, the share of their clips that are flagged, then the mean of those shares across speakers. Every speaker counts equally, whatever their number of clips.
- **Units:** FPRs are stored in **percent** (0–100) and differences in **percentage points** (pp), so `fpr = 6.2` means 6.2% and `diff_pp = 1.5` means 1.5 pp. Convert once, when building the output table, not inside the functions below (which work in proportions, 0–1).
- **Bootstrap unit:** speakers, never clips.

## Files and functions

The names below are a suggested layout. What matters is that each calculation exists once.

### `config.py`

| Function | Does |
| --- | --- |
| `load_config(path="configs/config.yaml") -> dict` | Reads the config. |
| `select_models(arg: str, config) -> list[str]` | Turns the `--model` option into a list: `"all"` gives `config["models"]`; any other value must be in that list, otherwise raise an error naming the valid options. Every script uses this. |

### `data_io.py`

| Function | Does |
| --- | --- |
| `load_scores(models, codecs=None, split=None, path=None) -> DataFrame` | Reads `results/scores/scores.csv`, keeping only the requested models, codecs and split. Raises an error if a requested model or codec has no rows. |
| `load_thresholds(models, path=None) -> dict[str, float]` | Reads `results/tables/thresholds.csv`. Raises an error naming any model without a threshold, telling the user to run calibration for it. |
| `replace_rows(path, new_rows, key: dict) -> DataFrame` | Reads the table at `path` if it exists, removes the rows matching `key` (for example `{"model": ["ssl"]}`), adds `new_rows`, sorts and saves. Returns the merged table. This is how `--model` and `--codec` runs update only their own rows. |

### `fpr.py`

| Function | Does |
| --- | --- |
| `flag_clips(scores, thresholds) -> DataFrame` | Adds a boolean `flagged` column using each row's model threshold. |
| `speaker_rates(df) -> Series` | One value per `speaker_id`: the share of that speaker's clips that are flagged. The basis for every FPR and bootstrap. |
| `speaker_weighted_fpr(df) -> float` | `speaker_rates(df).mean()`. |
| `calibrate_threshold(scores, speaker_ids, target_fpr) -> float` | The calibration threshold, defined exactly below. |
| `speaker_changes(df, codec) -> Series` | One value per `speaker_id`: `rate(codec) − rate(original)`, from flagged clips. Raises an error if a speaker is missing either version. |
| `fpr_change(df, codec) -> float` | `speaker_changes(df, codec).mean()`: the FPR change after compression for a group. **RQ2's `change_pp` and RQ4's comparisons both use this function**, so the two RQs can't define "change" differently. |

**Threshold definition** (the precise version of what `experiments/00_threshold_calibration/` describes): give each clip the weight `1 / (number of speakers × that speaker's clip count)`, so the weights sum to 1 and each speaker's clips together weigh the same. The speaker-weighted FPR at a cutoff `t` is then the total weight of clips with `score >= t`. The threshold is the **smallest observed score `t` whose speaker-weighted FPR is at most `target_fpr`**. This keeps the validation FPR at or just under 5%, never over. Handle ties by treating clips with equal scores as one group. Compare against the target with a small tolerance (for example `fpr <= target_fpr + 1e-9`), because summed weights like 20 × 1/20 don't always come out exactly equal to 0.05 in floating point. If even the single highest score is above the target on its own (possible with very few validation speakers), the function returns a value just above the highest score, so nothing is flagged, and prints a warning.

### `groups.py`

| Function | Does |
| --- | --- |
| `reportable_groups(df, min_speakers, group_col="accent") -> (DataFrame, dict)` | Drops each dataset's groups with fewer than `min_speakers` speakers, and returns the dropped ones with their counts. For RQ4, pass `group_col="accent_shared"`; a group must also be left in both datasets. |
| `reference_accents(df, config) -> dict[str, str]` | Each dataset's reference accent, from `reporting.reference_accent`. Raises an error if it has no rows. |

### `plotting.py`

Accent, model and codec names for figures, and the dot-and-CI panel (`draw_panel`, `row_layout`, `add_key`) that the RQ1 and RQ2 figures share. Not imported by `src.evaluation` itself, so scripts that don't plot don't need matplotlib.

### `bootstrap.py`

Because speaker-weighted FPR is the mean of per-speaker rates, resampling speakers means resampling the values from `speaker_rates`. That keeps the bootstrap simple and fast.

| Function | Does |
| --- | --- |
| `rng_for(seed, *keys) -> np.random.Generator` | A random generator seeded from the config seed **plus the group's keys** (for example `dataset, model, codec, accent`), combined with a stable hash such as `hashlib.sha256`. Don't use Python's built-in `hash()`, which changes between runs. This way a group's bootstrap draws are identical whether the script ran one model or both, and in whatever order. **Always pass keys in this order: `dataset, model, codec, accent group`.** RQ4 relies on this to reproduce RQ2's draws. |
| `bootstrap_mean(values, n_samples, rng) -> np.ndarray` | Resamples `values` (one per speaker) with replacement `n_samples` times and returns the mean of each resample: an array of `n_samples` draws. |
| `ci(draws, level=0.95) -> (low, high)` | Percentile interval: the 2.5th and 97.5th percentiles for 95%. |
| `bootstrap_p(draws) -> float` | Two-sided p-value for "the true value is 0": `2 × min(share of draws ≤ 0, share of draws ≥ 0)`, capped at 1. |

**How the RQs combine these:**

- **RQ1, FPR of a group:** `bootstrap_mean(speaker_rates(group))`.
- **RQ1, difference from the reference accent:** draws for the accent minus draws for the reference accent, each from its own `rng_for(...)`. They are different speakers, so they are resampled independently. The reference draws must come from the same `rng_for` keys as the reference accent's own row, so its CI and the differences agree.
- **RQ2, change within an accent (paired):** `bootstrap_mean(speaker_changes(group, codec))`. The mean of per-speaker differences equals the difference in FPRs, and resampling the differences resamples each speaker in both versions at once.
- **RQ2, gap:** change draws for the accent minus change draws for the reference accent, resampled independently, as in RQ1.
- **RQ4, cross-dataset difference:** for each `accent_shared` group, model and codec, compute change draws in GLOBE and in OpenSLR 83 the same way as RQ2, then subtract one from the other. They are different speakers, so they are resampled independently. Where a shared group is the same accent RQ2 already used, the same `rng_for` keys give exactly RQ2's draws, so RQ4's numbers match RQ2's table. Where the shared group merges several accents (for example three England groups into one), it's a new group, keyed on the `accent_shared` name. RQ4 recomputes from the scores rather than reading RQ2's CSV, because it needs the draws, not only the CIs.

### `multiple_testing.py`

| Function | Does |
| --- | --- |
| `add_corrections(table, p_col="p_value", alpha=0.05) -> DataFrame` | Takes every row with a non-empty `p_col` (reference rows are empty) and adds `p_holm` and `significant_holm`, using `statsmodels.stats.multitest.multipletests`. |

Call it on the **whole merged table** returned by `replace_rows`, never only on the rows just computed. Otherwise the number of comparisons depends on which models were run.

Store raw p-values, including 0. Formatting very small values as "< 0.002" (with 1,000 draws) happens only in the write-up.

## Checks

These functions decide every number in the paper, so check them on toy data where the answer can be worked out by hand. A small `src/evaluation/test_evaluation.py`, run with `pytest`, is enough:

1. **Speaker weighting:** speaker A has 4 clips, all flagged; speaker B has 1 clip, not flagged. The speaker-weighted FPR is **50%**, not 80%.
2. **Threshold:** 20 speakers with one clip each, scores 1 to 20, target 5%. The threshold is **20**, flagging exactly 1 of 20 speakers.
3. **Bootstrap with no variation:** every speaker's rate is 0.1. Every draw is 0.1 and the CI is (0.1, 0.1).
4. **p-value:** draws that are all positive give p = 0. Draws centred on 0 give p near 1.
5. **Reproducibility:** `rng_for(42, "globe", "aasist", "g711", "scottish")` gives the same draws in two separate runs.
6. **Correction:** for p-values `[0.01, 0.02, 0.04]`, Holm gives `[0.03, 0.04, 0.04]`.

## Decisions

- **Minimum group size.** Decided: 10 speakers, in `configs/config.yaml` as `reporting.min_speakers`. `reportable_groups` applies it, so RQ1–RQ4 leave out the same groups.
