# Data preparation

Downloads both datasets, assigns accents, samples clips, makes the validation split and writes one **manifest**: the list of every clip the study uses. Every later step (codecs, inference, calibration, RQs) reads this manifest, so it is made **once** and then left alone.

## Inputs

- **GLOBE:** English speech from many accents, built from Mozilla Common Voice. Get it from the dataset's Hugging Face page and check its card for the licence, sample rate and how accent labels are stored.
- **OpenSLR 83:** UK and Ireland English dialect speech (Irish, Midlands, Northern, Scottish, Southern and Welsh English), from https://www.openslr.org/83/. It comes as one zip per dialect and gender, with a transcript CSV in each.
- `configs/config.yaml`: `seed`, `sampling.max_clips_per_speaker`, `split.*`

Raw downloads go in `data/raw/globe/` and `data/raw/openslr83/` and are never edited.

## Scripts

### `download.py`

Downloads both datasets into `data/raw/`. It should skip files that are already there, so it can be re-run safely.

### `make_manifest.py`

1. **Index every clip.** For each clip, record `dataset`, `speaker_id`, `accent_raw` (the label as the dataset gives it), `source_path` and `duration_s`.
   - GLOBE: speaker and accent come with the dataset's metadata.
   - OpenSLR 83: the accent comes from which zip the clip is in. The speaker ID is part of the file name; check the format on a few files before parsing.
   - Prefix speaker IDs with the dataset (for example `globe_…`, `openslr83_…`), so the two datasets' IDs can never clash.
2. **Clean accent labels into `accent`.** GLOBE's labels come from Common Voice, where speakers describe their own accent, so the same accent can be spelled several ways. Map them to one name each with an explicit table in this folder (`accent_map.csv`: `dataset, accent_raw, accent, accent_shared`). Speakers with no accent or an unclear one are dropped. Keep the raw label too, so the mapping can be checked.
   - **`accent_shared`** is the group name used to compare the two datasets in RQ4, filled in only for accents that exist in both. For example, OpenSLR 83's Southern, Midlands and Northern England groups might all map to one England group, to match GLOBE's label. Accents found in only one dataset leave it empty. Decide this here, during data prep, not later inside RQ4.
3. **One accent per speaker.** If a GLOBE speaker has clips with different accent labels, drop that speaker rather than guess. Report how many were dropped.
4. **Filter clips.** Drop clips that can't be read or are very short. The minimum length is a team decision (see below).
5. **Sample clips.** For each speaker, randomly pick up to `max_clips_per_speaker` (5) clips using the config seed. Speakers with fewer clips keep all of theirs.
6. **Make the split.** Among GLOBE US English speakers, randomly assign `validation_speaker_share` (20%) to `validation`, using the seed. The split is **by speaker**, never by clip, so no speaker appears in both sets. Every other clip is `test`.
7. **Write the outputs** (below) and print a short summary: clips and speakers per dataset, accent and split.

The script should **refuse to overwrite** an existing manifest unless run with `--force`. Regenerating it by accident could move validation speakers into the test set after thresholds were set.

**Outputs:**

`data/interim/manifest.csv`, one row per sampled clip:

| Column | Meaning |
| --- | --- |
| `clip_id` | unique ID, used as the file name in every later step |
| `dataset` | globe / openslr83 |
| `speaker_id` | dataset-prefixed speaker ID |
| `accent` | cleaned accent group |
| `accent_raw` | accent label as given by the dataset |
| `accent_shared` | group for cross-dataset comparison (RQ4); empty if the accent is in only one dataset |
| `split` | validation / test |
| `source_path` | path to the raw file under `data/raw/` |
| `duration_s` | clip length in seconds |
| `gender` | as given by the dataset; may be empty |

The manifest is the one file under `data/` that **is** tracked in git (there's an exception in `.gitignore`), so the whole team uses the same split.

`results/tables/data_speaker_counts.csv`: speakers and clips per dataset × accent × split. The study design asks for speaker counts by accent to be reported, and this is that table.

## What we found in the data

**GLOBE has three versions, and only V3 suits this study.**

| | V1 / V2 | V3 (used here) |
| --- | --- | --- |
| Audio | enhanced with Adobe Podcast; V2 also upsampled to 44.1 kHz | not enhanced, 24 kHz, silence trimmed (0.4 s per clip on average, in 700 clips checked) |
| Accent labels | missing ones filled in by a prediction model, without marking which | the speakers' own Common Voice labels; predictions are in a separate column, which we don't use |
| Speaker ID | included | not included; looked up from the clip's file name in Common Voice 21.0's tables (found for all 723,532 clips) |

Sources: the [V2](https://huggingface.co/datasets/MushanW/GLOBE_V2) and [V3](https://huggingface.co/datasets/MushanW/GLOBE_V3) dataset cards and the [GLOBE paper](https://arxiv.org/abs/2406.14875). V3's audio comes from Common Voice MP3s, so "original" is still audio that was compressed once.

**OpenSLR 83 speaker numbers repeat across dialects.** File names look like `wef_12484_01482829612` (dialect and gender, speaker number, line number). There are only 32 different numbers but 120 speakers, so the speaker ID has to be the code **and** the number: `openslr83_wef_12484`.

**OpenSLR 83 is small:** Irish 3 speakers (all male), Midlands 5, Scottish 17, Northern 19, Welsh 19, Southern 57.

## Raw Common Voice, next to GLOBE (optional, off by default)

With `include_common_voice: false`, the manifest has only GLOBE and OpenSLR 83. Set it to `true` before downloading and making the manifest to add a third dataset, `common_voice`: the raw MP3 of **exactly the clips sampled from GLOBE**. So either answer from the team works without a new sample:

- **Keep GLOBE:** the raw copies show how much GLOBE's own processing changes the scores, on the same people and sentences.
- **Use raw Common Voice instead:** also set `split.validation_dataset: common_voice` before making the manifest. The validation speakers are the same people either way.

GLOBE and Common Voice hold the same people, so the validation speakers' other copy is left out of the test set. The two are also **not independent datasets**: agreement between them isn't evidence for RQ4, which still needs OpenSLR 83. Scoring time roughly doubles.

## How `accent_map.csv` was filled in

It has one row for every accent label in GLOBE V3 and OpenSLR 83 (704 rows). A row is a label, not a speaker.

| Column | Meaning |
| --- | --- |
| `dataset` | `globe` or `openslr83` |
| `accent_raw` | the label exactly as the dataset gives it; for OpenSLR 83, the dialect in the zip name |
| `accent` | the clean group, used for RQ1 and RQ2; **empty means dropped** |
| `accent_shared` | the group used to compare the datasets in RQ4; empty if the other dataset doesn't have it |
| `note` | why the label was kept or dropped; empty for a standard label kept as is |

Two accent columns are needed because OpenSLR 83 splits England into Southern, Midlands and Northern, and GLOBE doesn't. `accent` keeps that detail, and `accent_shared` calls them all `england_english`.

The rules, which drop 749 of the 12,513 GLOBE speakers who gave an accent:

- Common Voice lets speakers pick from a fixed list, add their own words, or both. A speaker is kept if they picked **exactly one** accent from the list.
- Extra words that describe a place or style within that accent are fine ("Scottish English,Glaswegian"). So are local languages and communities of that country or region ("Filipino,Bisaya", "United States English,Chicano English"). Extra words naming an accent or first language from somewhere else, or a speech condition, drop the speaker.
- Speakers who only wrote their own words are dropped (326 labels, 458 speakers). No single one of these groups has more than about 50 speakers (German is the largest).
- One standard label, South Atlantic, is dropped because it has too few speakers.
- Shared groups for RQ4: England (GLOBE England; OpenSLR 83 Southern, Midlands and Northern), Irish, Scottish and Welsh.

## Decisions to confirm

- **Minimum clip length.** Very short clips give detectors little to work with. Something like 2 seconds is a reasonable starting point. If agreed, add it to `configs/config.yaml`.
- **Accent grouping.** Decide which GLOBE labels become which group, which accents count as shared between the datasets (`accent_shared`), and whether to keep only accents with enough speakers (see the minimum group size in RQ1). Recording it in `accent_map.csv` makes the choice reviewable.
- **GLOBE audio processing.** Check the GLOBE paper and dataset card for whether its clips were enhanced or resampled when the corpus was built. If they were, GLOBE "original" audio is already processed audio, which could raise false flags on its own and should be mentioned when comparing it with OpenSLR 83.
- **Gender.** Both datasets may record speaker gender. It isn't part of the RQs, but keeping it in the manifest costs nothing and allows a later check.
