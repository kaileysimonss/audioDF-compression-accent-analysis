# Inference

Runs both frozen detectors on every clip in all three versions and writes the **one shared scores table** that calibration and RQ1–RQ4 read. This is the only step that runs the models.

## Inputs

- `data/interim/manifest.csv` from `src/data/`
- `data/processed/<codec>/<clip_id>.wav` from `src/codecs/`
- Pretrained weights in `models/aasist/` and `models/ssl/` (not tracked in git; see below)
- `configs/config.yaml`: `models`

## Models

Both detectors are used exactly as released: no training, no fine-tuning, and always in evaluation mode (`model.eval()` and `torch.no_grad()`).

The exact versions used, so anyone can get the same code and weights:

| Model | Code repository | Commit | Checkpoint file | Trained on | Expected input | Extra libraries |
| --- | --- | --- | --- | --- | --- | --- |
| `aasist` | [clovaai/aasist](https://github.com/clovaai/aasist) | `a04c9863` | `models/weights/AASIST.pth` from the repository (sha256 `51d2d9cf…`) | ASVspoof 2019 LA | 16 kHz mono, 64,600 samples | none |
| `ssl` | [TakHemlata/SSL_Anti-spoofing](https://github.com/TakHemlata/SSL_Anti-spoofing) (XLS-R 300M + AASIST), run from the ONNX export in [SpeechAntiSpoofingBenchmarks/W2V2-AASIST](https://huggingface.co/SpeechAntiSpoofingBenchmarks/W2V2-AASIST) | `c35ebb46` (Hugging Face) | `w2v2-aasist.onnx`, the authors' LA checkpoint (sha256 `837169de…`) | ASVspoof 2019 LA, with RawBoost augmentation | 16 kHz mono, 64,600 samples | `onnxruntime` |

`python -m src.inference.setup_models` downloads both at these versions and checks the files.

- **Output order:** in both models, output 0 is fake and output 1 is real, so `score = output 0 − output 1`. Both authors' own scripts use output 1 as the "real" score.
- **Why the ONNX export for `ssl`:** the original code needs `fairseq` with Python 3.7 and PyTorch 1.8. The export has the same network and weights without that. It's made by a third party (the Speech Anti-Spoofing Benchmarks project), so the paper should cite both.
- **File names:** the per-model files start with `model_`, because a file called `ssl.py` can hide Python's built-in `ssl` module.

### Where the model code and weights go

Each detector needs two things: the **code** that defines the network, from the model's own repository, and the **weights**, the trained checkpoint file. Both go in that model's folder under `models/`, and neither is committed to git (`.gitignore` already excludes everything in `models/` except the empty folders).

```
models/
  aasist/
    repo/                # the AASIST repository, at the commit in the table
    AASIST.pth           # its pretrained weights
  ssl/
    w2v2-aasist.onnx     # network and weights in one file, so there is no repo/ folder
```

`setup_models` puts them there. Don't edit anything inside `repo/`. If something has to change, do it in `src/inference/` instead, so every change is in this project's git history. If a new detector needs extra libraries, add them to `requirements.txt`.

Keeping the third-party code outside this repository avoids copying other people's code (and their licences) into it. The table makes the exact versions reproducible.

### What `src/inference/` does vs. what comes from the model repositories

- **From each model's repository:** only the network definition (the model class) and its weights. For `ssl`, both are inside the ONNX file.
- **In `src/inference/`:** everything else: finding the model's code under `models/<name>/repo/` (for example by adding that folder to `sys.path`), loading the weights, reading audio, fixing the clip length, getting the raw output, standardizing the score and writing the scores table.

There is one small file per model, `model_aasist.py` and `model_ssl.py`. Each provides the same two functions:

| Function | Does |
| --- | --- |
| `load_model(device) -> model` | Loads the network and weights from `models/<name>/`, in evaluation mode. |
| `score_clip(model, audio) -> float` | Takes one 16 kHz mono clip, already length-fixed, and returns the standardized score (higher = more likely fake). |

`run_inference.py` then picks the file to use from the model name, so adding a new detector later means adding one file and one name in `configs/config.yaml`.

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

## Decisions

The detectors are in the table above, and the score direction was checked on ASVspoof 2019 LA (see [PIPELINE.md](../../PIPELINE.md#what-has-been-checked)). Both detectors score the first 64,600 samples, which matches how they were evaluated but ignores the rest of longer clips.
