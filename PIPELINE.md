# How the pipeline works (steps 1–3)

A guide to what was built for data preparation, codecs and inference, why, and what has been checked. The README in each `src/` folder is the original spec; this page describes the code that follows it.

**Status, Dec 24:** steps 1 to 3 have been run in full on the cluster. `manifest.csv`, `data_speaker_counts.csv` and `scores.csv` are committed, so threshold calibration can start.

## Overview

| Step | Command | Reads | Writes |
| --- | --- | --- | --- |
| 1a. Download | `python -m src.data.download` | Hugging Face, OpenSLR | `data/raw/` |
| 1b. Manifest | `python -m src.data.make_manifest` | `data/raw/`, `accent_map.csv` | `data/interim/manifest.csv`, `results/tables/data_speaker_counts.csv` |
| 2. Codecs | `python -m src.codecs.apply_codecs` | the manifest, `data/raw/` | `data/processed/<codec>/<clip_id>.wav` |
| 3a. Get the detectors | `python -m src.inference.setup_models` | GitHub, Hugging Face | `models/` |
| 3b. Score | `python -m src.inference.run_inference` | the manifest, `data/processed/`, `models/` | `results/scores/scores.csv` |

Settings are in `configs/config.yaml`. The download, codec and scoring steps skip finished work, so they can be run again after a crash. The manifest is made **once**; the script refuses to replace it without `--force`.

If you only work on the thresholds or the research questions, you don't need to run any of this. You need the committed manifest and `scores.csv`.

## 1. Data

**Datasets.** GLOBE V3 and OpenSLR 83, at fixed versions. V3 is used because V1 and V2 were speech-enhanced and had missing accents filled in by a model. See [src/data/README.md](src/data/README.md#what-we-found-in-the-data).

**Download.** GLOBE V3 is about 165 GB, so the script reads only its labels first, picks the clips, then saves only those. OpenSLR 83 is downloaded whole.

**Speaker IDs.**
- GLOBE V3 has none. Each clip keeps its Common Voice file name, so the speaker is looked up in Common Voice 21.0's tables. The ID is shortened with a hash.
- In OpenSLR 83, the same speaker number appears in several dialects, so the ID is the dialect code plus the number.

**Accents.** `accent_map.csv` turns each raw label into a clean group. The columns and rules are in [src/data/README.md](src/data/README.md#how-accent_mapcsv-was-filled-in).

**Choosing clips.**
1. Drop speakers with no accent, an unclear accent, or different accents on different clips.
2. Draw up to 5 random clips per speaker, plus 3 spares.
3. Drop clips that can't be read or are under 2 seconds, and use spares in their place.
4. Put 20% of GLOBE's US English speakers in `validation`. The split is by speaker. Everyone else is `test`.

The seed is 42 throughout. The manifest has 43,501 clips from 11,839 speakers.

## 2. Codecs

1. `original`: the raw file converted to 16 kHz mono 16-bit WAV.
2. `opus_12k`: that WAV encoded as Opus at 12 kbps (speech mode), then decoded to 16 kHz.
3. `g711`: that WAV encoded as G.711 μ-law at 8 kHz, then decoded to 16 kHz. This also removes everything above 4 kHz, as a phone call does.

Both codecs start from `original`, so all three versions begin from the same audio. At the end, the script checks that every clip has all its files and that their lengths match within 0.05 s.

## 3. Detectors and scores

Both detectors are used as released, with no training. Exact versions are in the [models table](src/inference/README.md#models).

- **`aasist`**: the authors' code and weights.
- **`ssl`**: XLS-R 300M + AASIST, from the authors' LA weights in ONNX format. A third party made that conversion. The original code needs very old packages.

**Clip length.** Both use the first 64,600 samples (about 4 seconds). Shorter clips are repeated to fill it. This matches both authors' evaluation code.

**Score.** `score = fake output − real output`, so **higher means more likely fake**. Clips are scored one at a time.

**Final check.** Every clip must have a finite score for every model and version, and the scores must vary.

## What has been checked

| Check | Result |
| --- | --- |
| Unit tests (`pytest src`) | 32 pass |
| GLOBE V3 speaker lookup | all 723,532 clips matched |
| Clip choice and split, on the full label lists | works; the full cluster run gave 43,501 clips from 11,839 speakers, none unreadable, 592 candidates under 2 seconds left out |
| Download | complete: every chosen GLOBE clip and all of OpenSLR 83 |
| Codecs | all 43,501 clips have all three versions, lengths match |
| Detector setup from a fresh clone | works |
| Both detectors, all three versions | the full cluster run gave 261,006 scores (43,501 clips × 3 versions × 2 models), all finite, none missing or repeated, labels match the manifest |
| GPU against laptop CPU, 20 clips | original and G.711 agree within 0.06. Opus differs more (up to 3.0 on one clip, median 0.3 to 0.4), probably because the laptop has a different ffmpeg/Opus version. All Opus clips behind `scores.csv` were made on the cluster, so use those |
| Evaluation code (`src/evaluation`) | works on the real `scores.csv`. In a trial calibration (not saved), US English test speakers came out at 4.9% FPR for `aasist` and 4.5% for `ssl` on original audio, close to the 5% target |

**Score direction**, on 150 real and 150 fake clips from ASVspoof 2019 LA (the benchmark both were trained on):

| Model | AUC (1 = perfect) | Equal-error threshold |
| --- | --- | --- |
| `aasist` | 0.9992 | −6.02 |
| `ssl` | 0.9999 | −3.2 |

**Real speech flagged as fake at those benchmark thresholds**, on 180 clips from 180 speakers (60 each US, England, India and South Asia):

| Model | GLOBE V3 | Same clips, raw Common Voice |
| --- | --- | --- |
| `aasist` | 90.0% | 87.8% |
| `ssl` | 35.0% | 33.9% |

These are small pilot numbers, not results. They suggest V3's processing changes little, and that the benchmark thresholds don't suit this data, which is why the study sets its own.

**A limitation to discuss.** With the threshold set so that 5% of the 60 US clips are flagged, `ssl` still caught 84% of the 150 benchmark fakes, but `aasist` caught only 27%. The study has no fake clips, so its results won't show this.

**Cluster GPU:** a test job on `mit_normal_gpu` got an L40S (46 GB) with driver 595.112.07 and CUDA 13.2, and the full scoring run finished on a cluster GPU. The exact package versions are in `cluster/environment.txt`.

## Running it on MIT Engaging

All of this has been run, so it only needs repeating if the data or settings change. Open a shell on the cluster and clone the repo into `~/orcd/scratch`, since the audio is too big for the home folder. Until this work is merged, check out the `claire/data-pipeline` branch. Then, from the repo folder:

```bash
bash cluster/setup.sh                                                    # once: packages, tests, detectors
sbatch cluster/prepare.sbatch                                            # download, manifest, codecs
sbatch cluster/score.sbatch --limit 20 --out results/scores/trial.csv    # trial: check the log first
sbatch cluster/score.sbatch                                              # everything
```

Each job writes a log in the repo folder (`accent_prepare_<job>.log`, `accent_score_<job>.log`). If a job stops early, submit it again.

If the queue is long, `sbatch --partition=mit_normal,mit_preemptable --requeue cluster/prepare.sbatch` can start much sooner (for scoring: `mit_normal_gpu,mit_preemptable`). Jobs on `mit_preemptable` can be stopped partway, but the scripts continue from what is already saved.

Commit afterwards: `data/interim/manifest.csv`, `results/tables/data_speaker_counts.csv`, `results/scores/scores.csv`, and `cluster/environment.txt` (the exact package versions).

## Decisions

Confirmed by Kailey, Dec 23:

- Use GLOBE V3.
- Leave out speakers who only typed their own accent or picked several. Chicano, Asian-American and Hmong-American English count as US English.
- Keep GLOBE and OpenSLR 83 results separate and compare them; don't combine them. Every row in the manifest and `scores.csv` has a `dataset` column, so always group by `dataset` as well as `accent`. Some accent names, such as `irish_english`, appear in both.
- No fake clips for now. They could be added later without redoing anything.

Set in `configs/config.yaml`, no objections raised: 2-second minimum clip length, Opus speech mode, μ-law for G.711, and scoring the first 4 seconds of each clip.

Confirmed by Kailey, Dec 24 (settings under `reporting` in `configs/config.yaml`):

- An accent needs at least 10 speakers to be reported, for now. In OpenSLR 83 this leaves out Irish (3 speakers) and Midlands (5) in RQ1 and RQ2. Every GLOBE accent has more than 10.
- In RQ4, Midlands counts as part of the broad England English group. The manifest's `accent_shared` column already does this: `england_english` has 81 OpenSLR 83 speakers (57 Southern, 19 Northern, 5 Midlands). Irish still has only 3 there.
- OpenSLR 83 accents are compared with Southern England English, since that dataset has no US English.
