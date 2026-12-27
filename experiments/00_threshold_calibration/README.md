# 00: Threshold calibration

Sets **one threshold per model** that turns a detector's score into "flagged as fake" or "not flagged". Every RQ uses these thresholds, so run this step before RQ1–RQ4.

The threshold is chosen so that **5% of genuine US English validation speech is flagged** on original audio. It is then frozen and applied unchanged to every accent, both codecs and both datasets.

## Why one threshold, not one per accent

If each accent got its own threshold at 5% FPR, every accent would come out at about 5% by construction, and the accent differences the study is looking for would disappear. The study asks what happens when a detector is tuned on one kind of speech and then used on everyone, as a real deployment would be.

## Inputs

- `results/scores/` — the shared scores table, using only rows with `split == validation` and `codec == original`
- `configs/config.yaml` — `models`, `threshold.target_fpr`, `seed`

The validation rows should be the 20% of GLOBE US English speakers set aside in `data/interim/`. The script checks this at the start and stops with an error if any validation row comes from another dataset or accent, or if any speaker appears in both validation and test. (Validation clips also have compressed versions in the scores table, because `src/codecs` processes every clip; the script simply uses only the original rows.)

## Scripts

### `calibrate_thresholds.py`

Choose which models to calibrate with one option:

```
python experiments/00_threshold_calibration/calibrate_thresholds.py --model aasist
python experiments/00_threshold_calibration/calibrate_thresholds.py --model ssl
python experiments/00_threshold_calibration/calibrate_thresholds.py --model all    # default
```

- `--model all` (or leaving `--model` out) runs every model listed under `models` in `configs/config.yaml`.
- Any other value must be one of the names in that list, or the script stops with an error.
- If a new detector is added later, add its name to `models` in the config. Nothing in the script should change.
- `--scores` and `--out` point the script at a different scores file and output table. Use them to test on a made-up scores file without touching `results/`.
- It warns if a model has fewer than 20 validation speakers, since the threshold would be unstable.

For each selected model:

1. Load the validation rows for that model.
2. **Speaker-weighted threshold:** give each clip the weight `1 / (number of clips from its speaker)`, so every speaker counts equally, as in RQ1–RQ4. The threshold is the weighted `(1 − target_fpr)` quantile of the scores, which is the weighted 95th percentile for a 5% target. This assumes higher score = more likely fake (see below).
3. **Check the result:** recompute the speaker-weighted FPR on the validation rows with the chosen threshold and save it as `achieved_fpr`. It won't be exactly 0.05 when scores are tied or there are few speakers, but it should be close.

**Output:** `results/tables/thresholds.csv`, one row per model:

| Column | Meaning |
| --- | --- |
| `model` | aasist / ssl |
| `threshold` | a clip is flagged if `score ≥ threshold` |
| `target_fpr` | from the config (0.05) |
| `achieved_fpr` | speaker-weighted FPR on validation with this threshold |
| `n_speakers`, `n_clips` | size of the validation set |
| `seed` | config seed, for traceability |

When run with a single model, the script **updates only that model's row** and keeps the others. Re-running `--model ssl` must not delete the AASIST threshold.

RQ1–RQ4 read their thresholds from this file.

## Decisions to confirm

- **Score direction.** This step assumes `src/inference/` has standardized every model's scores so that higher = more likely fake. If a model's raw output works the other way round (for example, a "real" probability), flip it in inference, not here.
- **Don't recalibrate on compressed audio.** The thresholds come from original audio only. RQ2 and RQ3 measure what happens when compressed audio meets a detector tuned for clean audio.
- **Sanity check in RQ1.** US English **test** speakers on original audio should come out near 5% FPR. If they're far off, check the split and the scores before reading any accent results.
- **Validation size.** Check how many US English speakers the 20% split gives. With only a handful, the threshold will be unstable. If so, raise it with the team before running the RQs.
