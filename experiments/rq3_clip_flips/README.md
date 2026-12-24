# RQ3: How often does the same clip flip?

**Measure:** flip rate by codec, i.e. the share of originally accepted clips that are flagged as fake after compression.

For each model and codec:

```
accepted  = not flagged on original audio
flipped   = accepted, and flagged on the compressed version of the same clip
flip rate = flipped clips / accepted clips            # per speaker, then averaged across speakers
```

RQ2 measures the **net** change in FPR. If compression makes some clips newly flagged and others newly accepted, the two cancel out there. RQ3 follows each clip, so it shows how many decisions actually changed.

> [!IMPORTANT]
> **To settle with the team** (details under "Decisions to confirm")
> - **Speaker weighting:** this spec weights speakers equally, to match the main README. Confirm that, or report the simple share of clips as well.

## Inputs

- `results/scores/`: the shared scores table
- Per-model thresholds from `results/tables/thresholds.csv`, written by `experiments/00_threshold_calibration/` (the same thresholds for every codec, set on original audio)
- `configs/config.yaml`: seed, bootstrap settings

Use **test-split rows only**, as in RQ1 and RQ2.

## Scripts

### `rq3_clip_flips.py`

Choose which models to run with the same option as threshold calibration:

```
python experiments/rq3_clip_flips/rq3_clip_flips.py --model aasist
python experiments/rq3_clip_flips/rq3_clip_flips.py --model ssl
python experiments/rq3_clip_flips/rq3_clip_flips.py --model all    # default
```

- `--model all` (or leaving `--model` out) runs every model listed under `models` in `configs/config.yaml`. Any other value must be one of those names.
- Each selected model needs a row in `results/tables/thresholds.csv`. If one is missing, stop with an error telling the user to run threshold calibration for that model first.
- When run for one model, the script **replaces only that model's rows** in both output tables and keeps the other model's rows.

1. Load the scores table and keep `split == test`.
2. Mark clips as flagged with each model's threshold, the same way as RQ1, using `flag_clips`.
3. **Pair the versions:** match each clip's original and compressed rows on `clip_id`, within one dataset and model. Stop with an error if the two versions don't contain the same clips.
4. **Speaker-weighted flip rate:** for each speaker, divide their flipped clips by their accepted clips. Then average across speakers. A speaker whose clips were all flagged on original audio has no accepted clips, so their rate is undefined. Leave them out (don't count them as 0) and report how many in `n_speakers_excluded`.
5. Do this for each dataset × model × codec (`opus_12k`, `g711`), first for all accents together (`accent = all`), then for each accent. The `all` rows average over speakers directly, not over the accent rows.
6. **95% CI:** bootstrap the per-speaker flip rates with `bootstrap_mean`, using `rng_for(seed, dataset, model, codec, accent)`, with `all` as the accent for the combined rows. Use the 2.5th and 97.5th percentiles.
7. **Flips in both directions:** also compute, for each speaker, the share of **all** their clips that went from accepted to flagged (`newly_flagged_pp`) and from flagged to accepted (`newly_accepted_pp`). Average each across all speakers in the group, including those left out in step 4.
8. **Check against RQ2:** `newly_flagged_pp − newly_accepted_pp` must equal `fpr_change` for the same group, converted to pp. Stop with an error if it doesn't. For the accent rows, this is also RQ2's `change_pp`.
9. **Compare the codecs:** for each dataset × model, with all accents together, compute `flip rate(g711) − flip rate(opus_12k)` for each speaker and average across speakers. Which clips were accepted depends only on the original audio, so both codecs use the same speakers and the same accepted clips. Bootstrap the **per-speaker differences** (paired), with `g711_minus_opus_12k` as the codec key and `all` as the accent key.
10. **p-value:** from the bootstrap draws of that difference, take the two-sided bootstrap p-value with `bootstrap_p`, as in RQ1 and RQ2.
11. **Correct for multiple comparisons:** apply a Holm correction with `add_corrections` across all rows of the codec difference table (dataset × model, so `m = 4` with both models).

    **With `--model`:** as in RQ1 and RQ2, apply the correction to the whole merged table (both models) returned by `replace_rows`, then save the corrected table. The Holm values are only final once both models are in the table.

**New shared function:** the per-speaker flip rate belongs in `src/evaluation/fpr.py`, next to `speaker_changes`, and doesn't exist yet:

| Function | Does |
| --- | --- |
| `speaker_flip_rates(df, codec) -> Series` | One value per `speaker_id` with at least one accepted clip: the share of their originally accepted clips flagged under `codec`. `df` is one group from one dataset and model, already flagged. Raises an error if the two versions don't contain the same clips. |

Export it from `src/evaluation/__init__.py`, and add this check to `test_evaluation.py`:

| Speaker | Clips | Flagged on original | Flagged on compressed | Flip rate |
| --- | --- | --- | --- | --- |
| A | a1, a2, a3, a4 | a4 | a1 | 1/3 |
| B | b1 | none | b1 | 1 |
| C | c1 | c1 | c1 | undefined, left out |

The flip rate is (1/3 + 1) / 2 = **66.7%**, with 1 speaker excluded. Over all three speakers, newly flagged is (1/4 + 1 + 0) / 3 = 41.7 pp and newly accepted is (1/4 + 0 + 0) / 3 = 8.3 pp. The difference is 33.3 pp, which is what `fpr_change` gives.

**Output 1:** `results/tables/rq3_flip_rates.csv`

| Column | Meaning |
| --- | --- |
| `dataset`, `model`, `codec`, `accent` | grouping (`codec` is opus_12k or g711; `accent` is `all` or one accent group) |
| `n_speakers`, `n_clips` | group size, before leaving anyone out |
| `n_speakers_excluded` | speakers with no accepted clips on original audio |
| `n_accepted`, `n_flipped` | clip counts: accepted on original audio, and flagged after compression |
| `flip_rate` | speaker-weighted flip rate, in percent |
| `ci_low`, `ci_high` | 95% bootstrap CI |
| `newly_flagged_pp`, `newly_accepted_pp` | speaker-weighted shares of all clips that changed in each direction |

`flip_rate` won't equal `n_flipped / n_accepted` exactly, because it weights speakers equally.

The headline result for RQ3 is the `accent == all` rows.

**Output 2:** `results/tables/rq3_codec_difference.csv`

| Column | Meaning |
| --- | --- |
| `dataset`, `model` | grouping |
| `n_speakers` | speakers with at least one accepted clip |
| `flip_rate_opus_12k`, `flip_rate_g711` | flip rates, as in the table above |
| `diff_pp`, `diff_ci_low`, `diff_ci_high` | G.711 minus Opus, in pp, and its 95% CI |
| `p_value` | two-sided bootstrap p-value for `diff_pp` (uncorrected) |
| `p_holm` | Holm-corrected p-value |
| `significant_holm` | `True` if `p_holm < 0.05` |

A positive `diff_pp` means G.711 flips more clips than Opus.

### `rq3_plot.py`

Reads the flip rate table and plots `flip_rate` with CI bars by codec for the `accent == all` rows, one panel per dataset × model.

Also takes `--model aasist | ssl | all` (default `all`). With one model, it plots only that model's panels.

**Output:** `results/figures/rq3_flip_rates.png`

## Decisions to confirm

- **Speaker weighting.** The flip rate averages per-speaker rates, to match the other RQs. A speaker with one accepted clip can only score 0% or 100%, so individual rates are noisy, but the average is still fair to every speaker. The clip counts are in the table so the unweighted share can be checked.
- **What `all` means.** It covers whichever accents each dataset has, in whatever proportions. If most GLOBE test speakers have one accent, the GLOBE `all` rows mostly describe that accent. Don't read a GLOBE vs OpenSLR 83 difference in these rows as a dataset effect; RQ4 makes that comparison within shared accents.
- **Accent rows are descriptive.** They have CIs but no p-values, because RQ2 already tests whether compression affects accents differently.
- **`flip_rate` has no p-value.** It can't be below 0, so testing whether it differs from 0 says nothing useful. The significance test is on the difference between codecs.
- **Groups with no flips.** If no clip flips, every bootstrap draw is 0 and the CI is (0, 0). That doesn't mean the true rate is exactly 0, especially in small groups. Report it with the number of speakers.
- **Borderline clips.** A clip just below the threshold can flip after a tiny score change. The flip rate counts changed decisions, not how far the scores moved, so say this in the write-up.
- **Thresholds stay fixed.** Do not recalibrate the threshold on compressed audio, as in RQ2.
- **Minimum group size.** Decided, as in RQ1: accents with fewer than 10 speakers aren't reported (`reporting.min_speakers` in `configs/config.yaml`). This affects the per-accent rows.
