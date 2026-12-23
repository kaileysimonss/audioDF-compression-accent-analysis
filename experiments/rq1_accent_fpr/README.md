# RQ1: Which accents see more false flags?

**Measure:** false positive rate (FPR) by accent and model, i.e. the share of genuine clips flagged as fake.

## Inputs

- `results/scores/` — the shared scores table (`clip_id, speaker_id, accent, dataset, split, codec, model, score`)
- Per-model thresholds from `results/tables/thresholds.csv`, written by `experiments/00_threshold_calibration/`
- `configs/config.yaml` — seed, bootstrap settings

Use **test-split rows only**. The validation speakers were used to set the thresholds, so they must not be included here.

## Scripts

### `rq1_fpr_by_accent.py`

Computes FPR for every accent × model × codec × dataset.

Choose which models to run with the same option as threshold calibration:

```
python experiments/rq1_accent_fpr/rq1_fpr_by_accent.py --model aasist
python experiments/rq1_accent_fpr/rq1_fpr_by_accent.py --model ssl
python experiments/rq1_accent_fpr/rq1_fpr_by_accent.py --model all    # default
```

- `--model all` (or leaving `--model` out) runs every model listed under `models` in `configs/config.yaml`. Any other value must be one of those names.
- Each selected model needs a row in `results/tables/thresholds.csv`. If one is missing, stop with an error telling the user to run threshold calibration for that model first.
- When run for one model, the script **replaces only that model's rows** in `results/tables/rq1_fpr_by_accent.csv` and keeps the other model's rows.

1. Load the scores table and keep `split == test`.
2. Mark each clip as flagged if its score is on the "fake" side of that model's threshold.
3. **Speaker-weighted FPR:** for each speaker, compute the share of their clips that were flagged. Then average across the speakers in the accent group, so a speaker with 5 clips counts the same as one with 2.
4. **95% CI:** bootstrap speakers within each accent group. Resample speakers with replacement, recompute the speaker-weighted FPR, and repeat `bootstrap.n_samples` times with the config seed. Use the 2.5th and 97.5th percentiles.
5. **Difference from the reference accent:** in each bootstrap round, also compute `FPR(accent) − FPR(reference accent)` in pp. Resample the accent group and the reference group separately, since they are different speakers. The reference accent is US English for GLOBE; for OpenSLR 83 see the decision below. Use the 2.5th and 97.5th percentiles for its CI.
6. **p-value:** from the same bootstrap draws of the difference, take the two-sided bootstrap p-value: `p = 2 × min(share of draws ≤ 0, share of draws ≥ 0)`, capped at 1. With 1,000 draws, the smallest p-value you can get is about 0.002, so report very small values as "< 0.002" rather than 0.
7. **Correct for multiple comparisons:** apply both corrections across all non-reference rows of the table (every accent × model × codec × dataset), using the number of those rows as `m`.
   - **Holm (primary):** sort the p-values from smallest to largest, multiply the k-th smallest by `(m − k + 1)`, make the results non-decreasing, and cap them at 1. A row is `significant_holm` if this is below 0.05.
   - **Bonferroni (stricter check):** `p × m`, capped at 1. A row is `significant_bonferroni` if this is below 0.05.

   Both control the chance of any false positive across the table. Holm always flags at least as many rows as Bonferroni, so use Holm for the main result and report Bonferroni as the stricter check. `statsmodels.stats.multitest.multipletests` (methods `holm` and `bonferroni`) does both.

   **With `--model`:** always apply the corrections to the whole merged table (both models), not only the rows just computed. Otherwise `m` changes depending on which model was run last. Save the uncorrected `p_value` per row, then recompute `p_holm` and `p_bonferroni` over every row after merging. The corrected values are only final once both models are in the table.
8. Include the number of speakers and clips in each row, so small groups are visible.

**Output:** `results/tables/rq1_fpr_by_accent.csv`

| Column | Meaning |
| --- | --- |
| `dataset` | globe / openslr83 |
| `model` | aasist / ssl |
| `codec` | original / opus_12k / g711 |
| `accent` | accent group |
| `n_speakers`, `n_clips` | group size |
| `fpr` | speaker-weighted FPR |
| `ci_low`, `ci_high` | 95% bootstrap CI |
| `reference_accent` | which accent the difference is measured against |
| `diff_pp`, `diff_ci_low`, `diff_ci_high` | FPR minus the reference accent's FPR, in pp, and its 95% CI |
| `p_value` | two-sided bootstrap p-value for `diff_pp` (uncorrected) |
| `p_holm` | Holm-corrected p-value (primary) |
| `significant_holm` | `True` if `p_holm < 0.05` |
| `p_bonferroni` | Bonferroni-corrected p-value (stricter check) |
| `significant_bonferroni` | `True` if `p_bonferroni < 0.05` |

The reference accent's own rows have `diff_pp = 0` and leave the p-value columns empty.

The headline result for RQ1 is the `codec == original` rows. The compressed rows are kept for RQ2 and RQ3.

### `rq1_plot.py`

Reads the table above and plots FPR with CI bars by accent, one panel per model, using original audio. Add a reference line at the 5% target FPR.

Also takes `--model aasist | ssl | all` (default `all`). With one model, it plots only that model's panels.

**Output:** `results/figures/rq1_fpr_by_accent.png`

## Decisions to confirm

- **Score direction.** AASIST and SSL detectors don't always agree on whether a higher score means "real" or "fake". Standardize this once in `src/inference/` (for example, higher = more likely fake) so that "flagged" means the same thing everywhere.
- **Minimum group size.** Accent groups with very few speakers will have very wide CIs. Agree on a minimum (for example, 10 speakers) and either drop smaller groups or mark them in the table and figure. If agreed, add it to `configs/config.yaml`.
- **Accent labels.** GLOBE and OpenSLR 83 name accents differently. Keep each dataset's own labels here. Mapping them to shared groups is RQ4's job.
- **OpenSLR 83 reference accent.** OpenSLR 83 has no US English, so it needs its own reference accent (for example, Southern England English). Use the same choice as RQ2.
- **Multiple comparisons.** The table tests many accent × model × codec × dataset combinations, so a few uncorrected p-values will fall below 0.05 by chance. That's why the significance columns use corrected p-values: Holm as the main result, Bonferroni as a stricter check. The CIs are not corrected, so a CI can exclude 0 while `significant_holm` is `False`. A row that is significant under Bonferroni is significant under Holm too, but not the other way round. When writing up, lead with patterns that repeat across both models and both codecs rather than single significant rows.
- **FPR calculation.** Put the speaker-weighted FPR, bootstrap, p-value, Holm and Bonferroni functions in `src/evaluation/`, not in this script, so RQ2–RQ4 calculate them the same way.
