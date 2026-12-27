# RQ4: Do the patterns hold across datasets?

**Measure:** the change in FPR from original to compressed audio, in percentage points (pp), for accent groups found in both datasets, compared across datasets and across detectors.

For each shared accent group and codec:

```
change              = FPR(codec) − FPR(original)              # in pp, the same as RQ2
dataset difference  = change(GLOBE) − change(OpenSLR 83)      # same detector
detector difference = change(SSL) − change(AASIST)            # same dataset
```

A difference near 0 with a narrow CI means the change is similar in both. A result is more convincing if compression moves FPR in the same direction in both datasets and both detectors.

> [!NOTE]
> **Settled with the team** (details under "Decisions")
> - **Shared accent groups:** England, Scottish, Welsh and Irish English, already filled in as `accent_shared` in the scores table.
> - **Minimum group size:** 10 speakers in each dataset. Irish English has only 3 in OpenSLR 83, so RQ4 compares England, Scottish and Welsh English.

## Inputs

- `results/scores/`: the shared scores table, including its `accent_shared` column
- Per-model thresholds from `results/tables/thresholds.csv`, written by `experiments/00_threshold_calibration/` (the same thresholds for both datasets and every codec)
- `configs/config.yaml`: seed, bootstrap settings

Use **test-split rows only**, and only rows where `accent_shared` is filled in. The groups are defined in `src/data/accent_map.csv` during data preparation, not here.

Both comparison scripts check the groups first, and stop with an error if:

- no row has an `accent_shared` value
- a shared group has speakers in only one dataset
- within a dataset, one `accent` maps to more than one `accent_shared` value, or is only partly mapped

## Scripts

### `rq4_dataset_comparison.py`

Compares GLOBE with OpenSLR 83, separately for each detector. Choose which models to run with the same option as threshold calibration:

```
python experiments/rq4_cross_dataset/rq4_dataset_comparison.py --model aasist
python experiments/rq4_cross_dataset/rq4_dataset_comparison.py --model ssl
python experiments/rq4_cross_dataset/rq4_dataset_comparison.py --model all    # default
```

- `--model all` (or leaving `--model` out) runs every model listed under `models` in `configs/config.yaml`. Any other value must be one of those names.
- Each selected model needs a row in `results/tables/thresholds.csv`. If one is missing, stop with an error telling the user to run threshold calibration for that model first.
- When run for one model, the script **replaces only that model's rows** in `results/tables/rq4_dataset_comparison.csv` and keeps the other model's rows.

1. Load the scores table, keep `split == test`, and drop rows with an empty `accent_shared`.
2. Mark clips as flagged with each model's threshold, the same way as RQ1, using `flag_clips`.
3. For each `accent_shared` × model × codec (`opus_12k`, `g711`), compute the change in each dataset with `fpr_change`, the same function RQ2 uses.
4. **95% CI for each change (paired bootstrap):** in each dataset, bootstrap the per-speaker values from `speaker_changes` with `bootstrap_mean`, as in RQ2.

   **Random draws:** use `rng_for(seed, dataset, model, codec, group)`. If the shared group is a single `accent` in that dataset, `group` is that `accent` name, so the draws and CI match RQ2's exactly. If it merges several accents (for example three England groups), `group` is the `accent_shared` name.
5. **Difference between datasets:** subtract the OpenSLR 83 draws from the GLOBE draws. The speakers are different, so each dataset is resampled separately. Use the 2.5th and 97.5th percentiles for its CI.
6. **p-value:** from the same draws of the difference, take the two-sided bootstrap p-value with `bootstrap_p`, as in RQ1 and RQ2.
7. **Agreement:** label each row by comparing the two change CIs:
   - `same_direction`: both CIs exclude 0, and both changes have the same sign
   - `opposite`: both CIs exclude 0, and the changes have different signs
   - `inconclusive`: at least one CI includes 0
8. **Correct for multiple comparisons:** apply a Holm correction with `add_corrections` across all rows of the table (every shared accent × model × codec).

   **With `--model`:** as in RQ1 and RQ2, apply the correction to the whole merged table (both models) returned by `replace_rows`, then save the corrected table. The Holm values are only final once both models are in the table.

**Output:** `results/tables/rq4_dataset_comparison.csv`

| Column | Meaning |
| --- | --- |
| `model`, `codec`, `accent_shared` | grouping (`codec` is opus_12k or g711) |
| `n_speakers_globe`, `n_speakers_openslr83` | group size in each dataset |
| `fpr_original_globe`, `fpr_original_openslr83` | speaker-weighted FPR on original audio |
| `change_globe_pp`, `change_globe_ci_low`, `change_globe_ci_high` | FPR change in GLOBE and its 95% CI |
| `change_openslr83_pp`, `change_openslr83_ci_low`, `change_openslr83_ci_high` | FPR change in OpenSLR 83 and its 95% CI |
| `diff_pp`, `diff_ci_low`, `diff_ci_high` | GLOBE change minus OpenSLR 83 change, and its 95% CI |
| `agreement` | same_direction / opposite / inconclusive |
| `p_value` | two-sided bootstrap p-value for `diff_pp` (uncorrected) |
| `p_holm` | Holm-corrected p-value |
| `significant_holm` | `True` if `p_holm < 0.05` |

### `rq4_detector_comparison.py`

Compares SSL with AASIST, separately for each dataset. It needs both detectors at once, so it has **no `--model` option** and rewrites its whole table each time:

```
python experiments/rq4_cross_dataset/rq4_detector_comparison.py
```

If either model has no scores or no threshold, stop with an error naming it.

1. Load and flag the clips as above, for both models.
2. For each dataset × `accent_shared` × codec, compute each detector's change and CI, with the same functions and `rng_for` keys as `rq4_dataset_comparison.py`, so the numbers match that table.
3. **Difference between detectors (paired bootstrap):** both detectors score the same clips from the same speakers. For each speaker, subtract the AASIST value of `speaker_changes` from the SSL value, matching on `speaker_id`. Stop with an error if the two detectors don't cover the same clips. Bootstrap these per-speaker differences, with `ssl_minus_aasist` as the model key and the same `group` rule as above.
4. Compute the CI, p-value and `agreement` as above, with the two detectors in place of the two datasets.
5. Apply a Holm correction with `add_corrections` across all rows of this table. It is a separate table with a separate question, so it is corrected separately from the dataset comparison.

**Output:** `results/tables/rq4_detector_comparison.csv`

| Column | Meaning |
| --- | --- |
| `dataset`, `codec`, `accent_shared` | grouping (`codec` is opus_12k or g711) |
| `n_speakers` | group size (the same for both detectors) |
| `fpr_original_aasist`, `fpr_original_ssl` | speaker-weighted FPR on original audio |
| `change_aasist_pp`, `change_aasist_ci_low`, `change_aasist_ci_high` | FPR change with AASIST and its 95% CI |
| `change_ssl_pp`, `change_ssl_ci_low`, `change_ssl_ci_high` | FPR change with SSL and its 95% CI |
| `diff_pp`, `diff_ci_low`, `diff_ci_high` | SSL change minus AASIST change, and its 95% CI |
| `agreement` | same_direction / opposite / inconclusive |
| `p_value`, `p_holm`, `significant_holm` | as in the dataset comparison |

### `rq4_plot.py`

Reads the dataset comparison table and plots the GLOBE and OpenSLR 83 changes side by side with CI bars for each shared accent, one panel per model × codec. Add a zero line, and use the same y-axis in every panel so the detectors can be compared by eye.

Also takes `--model aasist | ssl | all` (default `all`). With one model, it plots only that model's panels.

**Output:** `results/figures/rq4_change_by_dataset.png`

## Exploratory: score shift (added after seeing the scores)

> [!IMPORTANT]
> This analysis was **not** in the original plan. It was added after seeing the scores, because OpenSLR 83's FPRs turned out to be near 0% at the GLOBE-based threshold (see "Limitation" below), which leaves the FPR analysis little to measure there. Report it as exploratory, separately from the FPR results above, which stay as specified.

The FPR analysis only notices compression if it pushes clips over the threshold. This analysis measures how far compression moves the detectors' raw scores, whether or not clips cross the threshold, so it still shows movement in OpenSLR 83.

### `exploratory/rq4_score_shift.py`

```
python experiments/rq4_cross_dataset/exploratory/rq4_score_shift.py --model aasist
python experiments/rq4_cross_dataset/exploratory/rq4_score_shift.py --model ssl
python experiments/rq4_cross_dataset/exploratory/rq4_score_shift.py --model all    # default
```

`--model` works as in the other scripts: a single-model run replaces only that model's rows. `--scores`, `--out` and `--config` point it at other files for testing. It doesn't use the thresholds.

1. Load the scores table, keep `split == test`, and keep rows with an `accent_shared` value.
2. **Shift per clip:** for each model and codec (`opus_12k`, `g711`), `shift = score(codec) − score(original)` for the same clip. Positive means compression made the clip look more fake to that detector. Stop with an error if a clip is missing a version or appears twice.
3. **Shift per speaker:** the mean shift over that speaker's clips.
4. **Shift per group:** the mean over speakers, so every speaker counts equally, for each `accent_shared` group in each dataset.
5. **Groups:** only groups with at least `reporting.min_speakers` (10) test speakers in **both** datasets. That gives England, Scottish and Welsh English. Irish English is left out because OpenSLR 83 has only 3 Irish speakers.
6. **95% CIs:** bootstrap speakers with `bootstrap_mean`, using `bootstrap.n_samples` and `bootstrap.ci` from the config. Random draws use `rng_for(seed, dataset, model, codec, group)` with the same `group` rule as the FPR analysis, so each group is resampled the same way in both analyses.
7. **GLOBE minus OpenSLR 83:** subtract the OpenSLR 83 draws from the GLOBE draws. The speakers are different, so each dataset is resampled separately.

No p-values or Holm correction: this is exploratory, and the CIs are what to report.

**Output:** `results/tables/rq4_exploratory_score_shift.csv`, labelled exploratory both in the file name and in its `analysis` column.

| Column | Meaning |
| --- | --- |
| `analysis` | always `exploratory: added after seeing the scores` |
| `model`, `codec`, `accent_shared` | grouping (`codec` is opus_12k or g711) |
| `n_speakers_globe`, `n_speakers_openslr83`, `n_clips_globe`, `n_clips_openslr83` | group size in each dataset |
| `shift_globe`, `shift_globe_ci_low`, `shift_globe_ci_high` | mean score shift in GLOBE and its 95% CI |
| `shift_openslr83`, `shift_openslr83_ci_low`, `shift_openslr83_ci_high` | mean score shift in OpenSLR 83 and its 95% CI |
| `diff_globe_minus_openslr83`, `diff_ci_low`, `diff_ci_high` | GLOBE shift minus OpenSLR 83 shift, and its 95% CI |

Tests: `pytest experiments/rq4_cross_dataset/exploratory`.

**Reading it:**

- **Don't compare shift sizes between AASIST and SSL.** Each detector has its own score scale, so a shift of 3 means different things for the two. Compare datasets or codecs within one detector only. The table has no detector-difference column for this reason.
- **Shifts are in score units, not percentage points.** They say how far scores move, not how many clips get flagged. A large shift can leave the FPR unchanged if the scores start far below the threshold, which is the situation for OpenSLR 83.
- **It doesn't explain why the datasets differ.** As with the FPR analysis, recording conditions, scripts and earlier processing all differ between the datasets.

## Decisions

- **"Not significant" doesn't mean "the same".** A high p-value on `diff_pp` can simply mean there are too few speakers to tell. Don't write that a pattern holds because the difference isn't significant. Base that claim on `agreement` and on how narrow the CI of `diff_pp` is.
- **`same_direction` allows different sizes.** Two changes can both be increases and still differ a lot. Read `agreement` together with `diff_pp`.
- **Shared accent groups.** Decided: OpenSLR 83's Southern (57 speakers), Northern (19) and Midlands (5) accents are merged into one England group, to match GLOBE's label. The region with the most speakers counts the most, and GLOBE's England speakers may have a different regional mix.
- **Small groups.** Decided: at least 10 speakers per `accent_shared` group (`reporting.min_speakers` in `configs/config.yaml`), in **both** datasets. This leaves out Irish English (3 speakers in OpenSLR 83). Counts are in `results/tables/data_speaker_counts.csv`.
- **The datasets differ in more than speakers.** Recording conditions, scripts and earlier processing all differ (see the GLOBE audio processing note in `src/data/README.md`). RQ4 can show whether a pattern repeats, but not why it differs if it doesn't.
- **Limitation: OpenSLR 83's FPRs are near 0% at the GLOBE threshold.** The thresholds come from GLOBE US English speakers, as planned, and genuine GLOBE audio scores much higher (more fake-looking) than OpenSLR 83 audio with both detectors. On the current scores, test speakers in the shared groups give these FPRs on original audio:

  | | England | Scottish | Welsh |
  | --- | --- | --- | --- |
  | GLOBE, AASIST | 5.2% | 3.3% | 4.8% |
  | OpenSLR 83, AASIST | 0.0% | 0.0% | 5.3% |
  | GLOBE, SSL | 4.0% | 3.2% | 2.1% |
  | OpenSLR 83, SSL | 0.0% | 0.0% | 0.0% |

  After compression, OpenSLR 83's England and Scottish groups stay at 0% with both detectors. Only Welsh English moves: with AASIST to 8.4% (Opus) and 10.5% (G.711), with SSL to 2.1% (Opus). With 19 Welsh speakers, each speaker is about 5 pp, and the 5.3% on original audio comes almost entirely from one speaker (4 of their 5 clips flagged, plus one clip from a second speaker). So for OpenSLR 83 the FPR changes are mostly stuck at the floor or decided by one or two speakers, and "no change" there can't be read as "compression has no effect". The exploratory score-shift analysis above is the way to see movement in OpenSLR 83.

  The likely cause of the gap is GLOBE's source: its audio comes from Common Voice, recorded by volunteers on their own devices and distributed as MP3, so even "original" GLOBE audio has already been compressed once (see the GLOBE note in `src/data/README.md`). OpenSLR 83 was collected separately. **This hasn't been tested**, so describe it as a likely explanation, not a finding. Don't recalibrate per dataset: the single threshold is part of the design.
- **No correlation across accents.** There will only be a few shared groups, too few for a meaningful correlation or ranking between datasets. Report each group instead.
- **Changes, not gaps.** RQ4 compares `change`, not RQ2's `gap`, because the two datasets don't have the same reference accent.
