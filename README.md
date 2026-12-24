# audioDF-compression-accent-analysis

# When Real Speech Is Flagged as Fake: Evaluating Accent Bias in Audio Deepfake Detectors Under Compression

**Harvard NCRC 2027**

Does compressing audio make deepfake detectors more likely to mistake real voices for AI-generated ones? For example, if someone sends a voice note over WhatsApp, is their voice more likely to be flagged as fake than in the original recording? Does this vary across English accents?

## Study design

| Stage | Plan |
| --- | --- |
| **Inputs** | Use genuine English speech from the GLOBE and [OpenSLR 83](https://www.openslr.org/83/) datasets. Sample up to five clips per speaker and report speaker counts by accent. |
| **Training** | Use two pretrained detectors, AASIST and an SSL-based detector. Freeze both models. No training is needed. |
| **Validation** | Reserve 20% of GLOBE's US English speakers to set one threshold per model, targeting a 5% false positive rate on original audio. |
| **Testing** | Use the remaining GLOBE speakers and OpenSLR 83 speakers. Score each clip in three versions: original, Opus at 12 kbps, and G.711 (codec compression). |

## Research questions and metrics

| Research question | Measure |
| --- | --- |
| Which accents see more false flags? | False positive rate (FPR) by accent and model. |
| Does compression widen accent gaps? | Change in FPR in percentage points by accent, relative to the change for a reference accent (US English in GLOBE, Southern England English in OpenSLR 83). |
| How often does the same clip flip? | Share of originally accepted clips flagged as fake after compression, by codec. |
| Do the patterns hold across datasets? | Compare FPR changes for shared accent groups across both datasets and detectors. |

Weight speakers equally and bootstrap speakers for 95% confidence intervals.

## Team and deadlines

**Dec 23–28:** Kyra and Claire take the lead on implementation, including data preparation, model inference, and evaluation, with Kailey assisting (~10 hours of work needed). Kailey and Rashmi will review progress.

**Dec 28:** Target for preliminary results. If needed, Kailey and Rashmi will step in to complete the implementation given the tight timeline.

**Dec 29:** Submit the 250-word abstract.

## Repo structure

```
configs/       shared settings (paths, codecs, target FPR, seed, bootstrap)
data/          raw/ downloads, interim/ sampled clips + split manifest, processed/ original, opus_12k, g711 (only the manifest is tracked in git)
models/        pretrained AASIST and SSL detector weights (not tracked in git)
src/           shared code: data/, codecs/, inference/, evaluation/
experiments/   00_threshold_calibration/ and one folder per research question (rq1–rq4)
results/       scores/ (one shared scores table), tables/, figures/
```

## How to run

For how steps 1–3 were built, what was checked, and the cluster commands, see [PIPELINE.md](PIPELINE.md).

Setup, once per person: `pip install -r requirements.txt`, then `pip install -e .` (so every script can `import src`), and install ffmpeg (`brew install ffmpeg` on macOS). Check the shared code with `pytest src/evaluation`.

Run the stages in this order:

1. **Prepare data** (`src/data/`): download, sample up to 5 clips per speaker, and make the 20% validation split. Run it once and keep the saved manifest in `data/interim/`. Don't regenerate it, or validation speakers can leak into the test set.
2. **Apply codecs** (`src/codecs/`): write original, Opus 12 kbps and G.711 versions to `data/processed/`.
3. **Run inference** (`src/inference/`): score every clip × codec × model once, into a single table in `results/scores/` with columns `clip_id, speaker_id, accent, accent_shared, dataset, split, codec, model, score`.
4. **Calibrate thresholds** (`experiments/00_threshold_calibration/`): one threshold per model at 5% FPR on original validation audio.
5. **Run the RQ scripts** (`experiments/rq1_…` to `rq4_…`): these only read the scores table and thresholds. They don't re-run the detectors.

**Who runs what:** steps 1–4 are run **once, by one person**, not by everyone. Their outputs are committed to git, so everyone else pulls them instead of re-running:

- `data/interim/manifest.csv`: the clips and the validation split
- `results/scores/scores.csv`: every score
- `results/tables/thresholds.csv`: the thresholds

Re-running these separately could give slightly different results (different ffmpeg versions, different hardware for the detectors), and then the RQs wouldn't be comparable. Only the person running steps 1–3 needs the audio files and model weights. `src/evaluation/` isn't run at all: it's shared code the scripts import, and it arrives with `git pull`. Steps 1–4 only need re-running if the team agrees to change something upstream, and then whoever re-runs them commits the new outputs and tells everyone.

Conventions: all settings come from `configs/config.yaml`. Shared metrics (FPR, speaker bootstrap) live in `src/evaluation/`. Output files start with their RQ, e.g. `results/tables/rq2_fpr_change_by_accent.csv`.
