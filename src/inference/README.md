# Inference

Runs both frozen detectors on every clip in all three versions and writes the **one shared scores table** that calibration and RQ1–RQ4 read. This is the only step that runs the models.

## Inputs

- `data/interim/manifest.csv` from `src/data/`
- `data/processed/<codec>/<clip_id>.wav` from `src/codecs/`
- Pretrained weights in `models/aasist/` and `models/ssl/` (not tracked in git; see below)
- `configs/config.yaml`: `models`

## Models

Both detectors are used exactly as released: no training, no fine-tuning, and always in evaluation mode (`model.eval()` and `torch.no_grad()`).

Fill in this table once the models are chosen, so anyone can get the same weights:

| Model | Code repository | Checkpoint file | Trained on | Expected input |
| --- | --- | --- | --- | --- |
| `aasist` | _to fill_ | _to fill_ | _to fill_ | 16 kHz mono |
| `ssl` | _to fill_ | _to fill_ | _to fill_ | 16 kHz mono |

- **AASIST:** the original authors released code and pretrained weights.
- **SSL-based:** a common choice is a wav2vec 2.0 / XLS-R front end with an AASIST back end, which also has public code and weights. The team should pick one and record it above.

Weights are large and stay out of git. Each person downloads them into `models/<name>/` using the table.

## Script

### `run_inference.py`

Options:

```
--model aasist | ssl | all                    # default all
--codec original | opus_12k | g711 | all      # default all
--device cpu | cuda | mps                     # default: best available
```

For each selected model × codec × clip:

1. Load the WAV and check it is 16 kHz mono.
2. **Fix the clip length** the same way for every clip, matching the model's own evaluation code. Released AASIST-style models usually take a fixed-length input of about 4 seconds (64,600 samples at 16 kHz): longer clips are cut to the first 4 seconds and shorter ones are padded by repeating the audio. Use the same rule for both models, unless a model's own code says otherwise. Because all three versions of a clip are cut the same way, they cover the same audio.
3. Run the model and get its raw output.
4. **Standardize the score** so that **higher = more likely fake** for every model. Most of these models output two values (one for real, one for fake). Use `score = fake_logit − real_logit` rather than a softmax probability. Probabilities bunch up near 0 and 1, which creates ties that make the 5% threshold unstable. Check each model's code for which output is which.
5. Process one clip at a time (batch size 1), so no padding from batching changes any scores.

**Output:** `results/scores/scores.csv`, one row per clip × codec × model:

| Column | Meaning |
| --- | --- |
| `clip_id`, `speaker_id`, `accent`, `accent_shared`, `dataset`, `split` | copied from the manifest |
| `codec` | original / opus_12k / g711 |
| `model` | aasist / ssl |
| `score` | standardized: higher = more likely fake |

When run for one model or codec, the script **replaces only those rows** and keeps the rest, like the other scripts.

**Practical points:**

- **Speed:** AASIST is small and runs fine on a laptop CPU. An XLS-R-based model is much larger, so running it on thousands of clips × 3 versions on CPU can take hours. Use a GPU (for example Google Colab) if possible. Apple `mps` may not support every operation, so fall back to CPU if it errors.
- **Resumable:** save results regularly and skip rows already in the table, so an interrupted run can continue.
- **Check at the end:** every manifest clip should have a score for every selected model × codec, with no missing or infinite values. Also check that the scores actually vary. If a model gives nearly the same score for every clip, it's probably loaded wrong.

## Decisions to confirm

- **Which SSL model and checkpoint.** Fill in the table above.
- **Clip length rule.** Using the first ~4 seconds matches how these models were evaluated, but ignores the rest of longer clips. The alternative is to score several 4-second windows and average them. That's slower but uses the whole clip. Pick one and use it for every model and codec.
- **Score direction.** Confirm for each model which output means "fake" before running everything. Calibration and every RQ assume higher = more likely fake.
