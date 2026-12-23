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

The manifest is the one file under `data/` that **is** tracked in git (there's an exception in `.gitignore`), so the whole team uses the same split.

`results/tables/data_speaker_counts.csv`: speakers and clips per dataset × accent × split. The study design asks for speaker counts by accent to be reported, and this is that table.

## Decisions to confirm

- **Minimum clip length.** Very short clips give detectors little to work with. Something like 2 seconds is a reasonable starting point. If agreed, add it to `configs/config.yaml`.
- **Accent grouping.** Decide which GLOBE labels become which group, which accents count as shared between the datasets (`accent_shared`), and whether to keep only accents with enough speakers (see the minimum group size in RQ1). Recording it in `accent_map.csv` makes the choice reviewable.
- **GLOBE audio processing.** Check the GLOBE paper and dataset card for whether its clips were enhanced or resampled when the corpus was built. If they were, GLOBE "original" audio is already processed audio, which could raise false flags on its own and should be mentioned when comparing it with OpenSLR 83.
- **Gender.** Both datasets may record speaker gender. It isn't part of the RQs, but keeping it in the manifest costs nothing and allows a later check.
