# RQ2: Does compression widen accent gaps?

**Measure:** the change in FPR from original to compressed audio, in percentage points (pp), for each accent, compared with the change for the reference accent (US English).

For each accent, model and codec:

```
change = FPR(codec) − FPR(original)                   # in pp
gap    = change(accent) − change(reference accent)    # in pp
```

A positive `gap` means compression raised false flags for that accent more than for the reference accent.

## Inputs

- `results/scores/` — the shared scores table
- Per-model thresholds from `results/tables/thresholds.csv`, written by `experiments/00_threshold_calibration/` (the same thresholds for every codec, set on original audio)
- `configs/config.yaml` — seed, bootstrap settings

Use **test-split rows only**, as in RQ1. US English test speakers are the reference. The US English validation speakers are excluded.

## Scripts

### `rq2_fpr_change_by_accent.py`

Choose which models to run with the same option as threshold calibration:

```
python experiments/rq2_compression_gap/rq2_fpr_change_by_accent.py --model aasist
python experiments/rq2_compression_gap/rq2_fpr_change_by_accent.py --model ssl
python experiments/rq2_compression_gap/rq2_fpr_change_by_accent.py --model all    # default
```

- `--model all` (or leaving `--model` out) runs every model listed under `models` in `configs/config.yaml`. Any other value must be one of those names.
- Each selected model needs a row in `results/tables/thresholds.csv`. If one is missing, stop with an error telling the user to run threshold calibration for that model first.
- When run for one model, the script **replaces only that model's rows** in `results/tables/rq2_fpr_change_by_accent.csv` and keeps the other model's rows.

1. Load the scores table and keep `split == test`.
2. Mark clips as flagged with each model's threshold, the same way as RQ1, using the shared functions in `src/evaluation/`.
3. For each accent × model × codec (`opus_12k`, `g711`), compute the speaker-weighted FPR on the original and compressed audio, then `change` and `gap`.
4. **95% CI (paired bootstrap):** every speaker appears in both the original and compressed versions, so resample speakers once per bootstrap round. Compute both FPRs on that same resample. Resample the accent group and the reference group separately, since they are different speakers. Compute `change` and `gap` in each round, and take the 2.5th and 97.5th percentiles.
5. **p-value:** from the same bootstrap draws of `gap`, take the two-sided bootstrap p-value: `p = 2 × min(share of draws ≤ 0, share of draws ≥ 0)`, capped at 1. With 1,000 draws, the smallest p-value you can get is about 0.002, so report very small values as "< 0.002" rather than 0.
6. **Correct for multiple comparisons:** apply both corrections across all non-reference rows of the table (every accent × model × codec × dataset), using the number of those rows as `m`.
   - **Holm (primary):** sort the p-values from smallest to largest, multiply the k-th smallest by `(m − k + 1)`, make the results non-decreasing, and cap them at 1. A row is `significant_holm` if this is below 0.05.
   - **Bonferroni (stricter check):** `p × m`, capped at 1. A row is `significant_bonferroni` if this is below 0.05.

   Both control the chance of any false positive across the table. Holm always flags at least as many rows as Bonferroni, so use Holm for the main result and report Bonferroni as the stricter check. `statsmodels.stats.multitest.multipletests` (methods `holm` and `bonferroni`) does both.

   **With `--model`:** always apply the corrections to the whole merged table (both models), not only the rows just computed. Otherwise `m` changes depending on which model was run last. Save the uncorrected `p_value` per row, then recompute `p_holm` and `p_bonferroni` over every row after merging. The corrected values are only final once both models are in the table.

Use the shared functions in `src/evaluation/` for the bootstrap, p-value, Holm and Bonferroni corrections, so they match RQ1.

**Output:** `results/tables/rq2_fpr_change_by_accent.csv`

| Column | Meaning |
| --- | --- |
| `dataset`, `model`, `codec`, `accent` | grouping (`codec` is opus_12k or g711) |
| `n_speakers` | group size |
| `fpr_original`, `fpr_codec` | speaker-weighted FPRs |
| `change_pp`, `change_ci_low`, `change_ci_high` | FPR change and its 95% CI |
| `gap_pp`, `gap_ci_low`, `gap_ci_high` | change relative to the reference accent, and its 95% CI |
| `reference_accent` | which accent the gap is measured against |
| `p_value` | two-sided bootstrap p-value for `gap_pp` (uncorrected) |
| `p_holm` | Holm-corrected p-value (primary) |
| `significant_holm` | `True` if `p_holm < 0.05` |
| `p_bonferroni` | Bonferroni-corrected p-value (stricter check) |
| `significant_bonferroni` | `True` if `p_bonferroni < 0.05` |

The reference accent's own rows have `gap_pp = 0` and leave the p-value columns empty.

### `rq2_plot.py`

Reads the table above and plots `gap_pp` with CI bars by accent, one panel per model × codec. Add a zero line, since bars that cross zero show no clear difference from the reference accent.

Also takes `--model aasist | ssl | all` (default `all`). With one model, it plots only that model's panels.

**Output:** `results/figures/rq2_fpr_change_by_accent.png`

## Decisions to confirm

- **OpenSLR 83 has no US English.** It only covers UK and Ireland English accents, so there is no US English reference within that dataset. Options:
  1. Use a within-dataset reference for OpenSLR 83 (for example, Southern England English). This is a clean comparison within one dataset, but its reference differs from GLOBE's.
  2. Compare OpenSLR 83 accents against GLOBE's US English change. This keeps one reference, but mixes dataset differences into the gap.

  Option 1 is the safer one, with the `reference_accent` column making the choice visible. Agree on this before writing the script.
- **Thresholds stay fixed.** Do not recalibrate the threshold on compressed audio. The question is what happens to a detector set up for clean audio when it gets compressed audio.
- **Minimum group size.** Use the same rule as RQ1.
- **Multiple comparisons.** The table tests many accent × model × codec × dataset combinations, so a few uncorrected p-values will fall below 0.05 by chance. That's why the significance columns use corrected p-values: Holm as the main result, Bonferroni as a stricter check. The CIs are not corrected, so a CI can exclude 0 while `significant_holm` is `False`. A row that is significant under Bonferroni is significant under Holm too, but not the other way round. When writing up, lead with patterns that repeat across both models and both codecs rather than single significant rows.
- **`change_pp` has no p-value.** It says whether compression changed an accent's FPR at all, which its CI already shows. The significance test is on `gap_pp`, since that is RQ2's question.
