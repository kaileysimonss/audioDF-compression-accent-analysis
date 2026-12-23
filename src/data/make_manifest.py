"""Choose the clips the study uses and make the validation split: data/interim/manifest.csv.

    python -m src.data.make_manifest [--force]

Needs `python -m src.data.download` first. Run it once; see README.md.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from src.data.download import SLR83_ZIPS, clip_file_name
from src.evaluation.config import REPO_ROOT, load_config

ACCENT_MAP = Path(__file__).with_name("accent_map.csv")
COLUMNS = ["clip_id", "dataset", "speaker_id", "accent", "accent_raw", "accent_shared", "split",
           "source_path", "duration_s", "gender"]
# OpenSLR 83 file names: dialect+gender code, speaker number, line number (e.g. wef_12484_01482829612).
# The speaker number repeats across dialects, so only code + number identifies a speaker.
SLR83_NAME = re.compile(r"^([a-z]{2}[fm])_(\d{5})_(\d{11})$")


def index_globe(config: dict) -> pd.DataFrame:
    folder = Path(config["paths"]["raw"]) / "globe"
    d = pd.read_parquet(REPO_ROOT / folder / "labels.parquet").drop_duplicates("common_voice_path")
    d = d[d["client_id"].notna()]
    speaker = d["client_id"].map(lambda c: hashlib.sha256(c.encode()).hexdigest()[:16])
    if speaker.nunique() != d["client_id"].nunique():
        raise RuntimeError("Two speakers share a shortened ID; use more characters.")
    return pd.DataFrame({
        "clip_id": "globe_" + d["common_voice_path"].str.extract(r"(\d+)\.mp3$")[0],
        "dataset": "globe",
        "speaker_id": "globe_" + speaker,
        "accent_raw": d["common_voice_accents"].replace("nan", "").fillna("").str.strip(),
        "source_path": [str(folder / "clips" / clip_file_name(p)) for p in d["common_voice_path"]],
        "gender": d["common_voice_gender"].replace("nan", "").fillna(""),
    })


def index_openslr83(config: dict) -> pd.DataFrame:
    folder, rows = Path(config["paths"]["raw"]) / "openslr83", []
    for name in SLR83_ZIPS:
        files = sorted((REPO_ROOT / folder / name).rglob("*.wav"))
        if not files:
            raise SystemExit(f"No clips in {folder / name}. Run `python -m src.data.download` first.")
        for path in files:
            match = SLR83_NAME.match(path.stem)
            if not match:
                raise ValueError(f"Unexpected OpenSLR 83 file name: {path.name}")
            dialect, gender = name.rsplit("_", 1)
            rows.append({"clip_id": f"openslr83_{path.stem}", "dataset": "openslr83",
                         "speaker_id": f"openslr83_{match[1]}_{match[2]}", "accent_raw": dialect,
                         "source_path": str(path.relative_to(REPO_ROOT)), "gender": gender})
    return pd.DataFrame(rows)


INDEX = {"globe": index_globe, "openslr83": index_openslr83}


def add_common_voice(manifest: pd.DataFrame, config: dict, measure) -> pd.DataFrame:
    """Add the raw Common Voice recording of every sampled GLOBE clip, as dataset common_voice.

    Same speakers, sentences and accents as GLOBE, so any difference between the two comes from
    GLOBE's processing. The speaker IDs differ only in their prefix.
    """
    raw = manifest[manifest["dataset"] == "globe"].copy()
    for column in ("clip_id", "speaker_id"):
        raw[column] = raw[column].str.replace("globe_", "common_voice_", n=1)
    folder = Path(config["paths"]["raw"]) / "common_voice" / "clips"
    raw["source_path"] = [str(folder / (Path(p).stem + ".mp3")) for p in raw["source_path"]]
    raw["dataset"] = "common_voice"
    with ThreadPoolExecutor(16) as pool:
        raw["duration_s"] = list(pool.map(measure, raw["source_path"]))
    if raw["duration_s"].isna().any():
        raise ValueError(f"Unreadable Common Voice clips: {raw.loc[raw['duration_s'].isna(), 'clip_id'].tolist()[:5]}")
    return pd.concat([manifest, raw], ignore_index=True)


def drop_validation_copies(manifest: pd.DataFrame) -> pd.DataFrame:
    """GLOBE and Common Voice hold the same people. Remove the validation speakers' other copy from the test set."""
    person = manifest["speaker_id"].str.replace(r"^(globe|common_voice)_", "", regex=True)
    copies = person.isin(set(person[manifest["split"] == "validation"])) & (manifest["split"] == "test")
    print(f"dropped {copies.sum()} test clips that are other copies of validation speakers")
    return manifest[~copies].reset_index(drop=True)


def load_accent_map(path: Path = ACCENT_MAP) -> pd.DataFrame:
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if table.duplicated(["dataset", "accent_raw"]).any():
        raise ValueError("accent_map.csv lists a label twice.")
    return table


def clean_accents(clips: pd.DataFrame, accent_map: pd.DataFrame) -> pd.DataFrame:
    """Add accent and accent_shared; drop clips with no label or one the map leaves empty, and mixed-label speakers."""
    name = clips["dataset"].iloc[0]
    labelled = clips[clips["accent_raw"] != ""]
    print(f"{name}: {len(clips)} clips from {clips['speaker_id'].nunique()} speakers; "
          f"{labelled['speaker_id'].nunique()} speakers gave an accent")
    unlisted = sorted(set(labelled["accent_raw"]) - set(accent_map.loc[accent_map["dataset"] == name, "accent_raw"]))
    if unlisted:
        raise ValueError(f"{len(unlisted)} {name} labels aren't in accent_map.csv, for example {unlisted[:5]}")
    out = labelled.merge(accent_map[["dataset", "accent_raw", "accent", "accent_shared"]],
                         on=["dataset", "accent_raw"], how="left", validate="many_to_one")
    mixed = out.groupby("speaker_id")["accent"].nunique()
    mixed = set(mixed.index[mixed > 1])
    unclear = out["accent"] == ""
    print(f"{name}: dropped {len(mixed)} speakers with different accents on different clips, and "
          f"{out.loc[unclear, 'speaker_id'].nunique()} with an unclear accent")
    return out[~unclear & ~out["speaker_id"].isin(mixed)]


def candidates(clips: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Each speaker's clips in random order, cut to the number wanted plus a few spares.

    The spares replace clips that turn out to be unreadable or too short, so only these
    clips have to be downloaded. The order doesn't depend on the input order or on other datasets.
    """
    name, wanted = clips["dataset"].iloc[0], config["sampling"]
    rng = np.random.default_rng([config["seed"], int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)])
    clips = clips.sort_values("clip_id").reset_index(drop=True)
    shuffled = clips.iloc[rng.permutation(len(clips))]
    return shuffled.groupby("speaker_id").head(wanted["max_clips_per_speaker"] + wanted["spare_clips_per_speaker"])


def measure(path: str) -> float:
    """Length in seconds, or NaN if the file can't be read."""
    if not (REPO_ROOT / path).exists():
        raise FileNotFoundError(f"{path} is missing. Run `python -m src.data.download` first.")
    try:
        return sf.info(REPO_ROOT / path).duration
    except sf.LibsndfileError:
        return float("nan")


def sample_clips(chosen: pd.DataFrame, config: dict) -> pd.DataFrame:
    """The first max_clips_per_speaker usable candidates of each speaker."""
    name, shortest = chosen["dataset"].iloc[0], config["sampling"]["min_duration_s"]
    unreadable, short = chosen["duration_s"].isna(), chosen["duration_s"] < shortest
    print(f"{name}: of {len(chosen)} candidate clips, {unreadable.sum()} can't be read and {short.sum()} are under {shortest} s")
    picked = chosen[~unreadable & ~short].groupby("speaker_id").head(config["sampling"]["max_clips_per_speaker"])
    return picked.sort_values(["speaker_id", "clip_id"]).reset_index(drop=True)


def assign_split(manifest: pd.DataFrame, settings: dict, seed: int) -> pd.Series:
    """validation for a random share of the reference speakers (all their clips), test for everyone else."""
    pool = (manifest["dataset"] == settings["validation_dataset"]) & (manifest["accent"] == settings["validation_accent"])
    speakers = np.sort(manifest.loc[pool, "speaker_id"].unique())
    n = round(len(speakers) * settings["validation_speaker_share"])
    if n == 0:
        raise ValueError("No validation speakers: check split.* in the config against accent_map.csv.")
    chosen = np.random.default_rng(seed).permutation(speakers)[:n]
    return pd.Series(np.where(manifest["speaker_id"].isin(chosen), "validation", "test"), index=manifest.index)


def build(config: dict, clips: list[pd.DataFrame], accent_map: pd.DataFrame, measure=measure) -> pd.DataFrame:
    parts = []
    for indexed in clips:
        chosen = candidates(clean_accents(indexed, accent_map), config)
        with ThreadPoolExecutor(16) as pool:
            chosen = chosen.assign(duration_s=list(pool.map(measure, chosen["source_path"])))
        parts.append(sample_clips(chosen, config))
    manifest = pd.concat(parts, ignore_index=True)
    if config["include_common_voice"]:
        manifest = add_common_voice(manifest, config, measure)
    manifest["split"] = assign_split(manifest, config["split"], config["seed"])
    if config["include_common_voice"]:
        manifest = drop_validation_copies(manifest)
    if manifest["clip_id"].duplicated().any():
        raise ValueError("clip_id isn't unique.")
    if manifest.groupby("speaker_id")["split"].nunique().max() > 1:
        raise ValueError("A speaker is in both splits.")
    return manifest[COLUMNS]


def count_speakers(manifest: pd.DataFrame) -> pd.DataFrame:
    return (manifest.groupby(["dataset", "accent", "accent_shared", "split"])
            .agg(n_speakers=("speaker_id", "nunique"), n_clips=("clip_id", "size")).reset_index())


def main() -> None:
    config = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="replace an existing manifest (this can change the split!)")
    args = ap.parse_args()
    out = REPO_ROOT / config["paths"]["interim"] / "manifest.csv"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists. Making it again can move validation speakers into the test set; "
                         "use --force only if the team has agreed to it.")
    manifest = build(config, [index(config) for index in INDEX.values()], load_accent_map())
    counts = count_speakers(manifest)
    manifest.to_csv(out, index=False)
    tables = REPO_ROOT / config["paths"]["tables"]
    counts.to_csv(tables / "data_speaker_counts.csv", index=False)
    print(counts.to_string(index=False))
    print(f"{len(manifest)} clips, {manifest['speaker_id'].nunique()} speakers -> {out}")


if __name__ == "__main__":
    main()
