"""Download the study's data into data/raw/. Safe to re-run: finished files are skipped.

    python -m src.data.download [--dataset globe|common_voice|openslr83|all] [--labels-only]

GLOBE V3 is about 165 GB, most of it clips the study can't use (no accent label) or won't sample.
So its labels are read first, each speaker's candidate clips are drawn from them with the config
seed, and only those clips are kept. The same clips are then taken from raw Common Voice
if include_common_voice is on (48 GB of archives, read once and not stored). OpenSLR 83 is downloaded whole (about 7 GB).
"""

from __future__ import annotations

import argparse
import io
import shutil
import tarfile
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from src.data.hub import RemoteFile, list_files, resolve
from src.evaluation.config import REPO_ROOT, load_config

LABEL_COLUMNS = ["common_voice_path", "common_voice_accents", "common_voice_gender", "predicted_accent", "snr"]
CV_TABLES = "transcript/en"
SLR83 = "https://www.openslr.org/resources/83"
SLR83_ZIPS = ["irish_english_male"] + [f"{d}_english_{g}" for d in ("midlands", "northern", "scottish", "southern", "welsh")
                                      for g in ("female", "male")]


def raw_dir(config: dict, name: str) -> Path:
    path = REPO_ROOT / config["paths"]["raw"] / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def clip_file_name(common_voice_path: str) -> str:
    return Path(common_voice_path).stem + ".flac"


# --- GLOBE labels ---------------------------------------------------------------------------

def read_shard_labels(repo: str, revision: str, name: str) -> pd.DataFrame:
    file = pq.ParquetFile(io.BufferedReader(RemoteFile(*resolve(repo, revision, name)), 1 << 16))
    parts = []
    for group in range(file.metadata.num_row_groups):   # the audio column is never read
        part = file.read_row_group(group, columns=LABEL_COLUMNS, use_threads=False).to_pandas()
        part["group"], part["row"] = group, range(len(part))
        parts.append(part)
    return pd.concat(parts, ignore_index=True).assign(shard=name)


def globe_labels(config: dict, workers: int) -> None:
    """labels.parquet: one row per GLOBE clip, with the speaker from Common Voice's own tables.

    GLOBE V3 has no speaker column, but keeps each clip's Common Voice file name.
    """
    globe, cv = config["sources"]["globe"], config["sources"]["common_voice"]
    out = raw_dir(config, "globe") / "labels.parquet"
    if out.exists():
        print(f"{out} exists, skipped")
        return
    shards = list_files(globe["repo"], globe["revision"], ".parquet")
    with ThreadPoolExecutor(workers) as pool:
        labels = pd.concat(pool.map(lambda s: read_shard_labels(globe["repo"], globe["revision"], s), shards), ignore_index=True)

    def table(name: str, columns: list[str]) -> pd.DataFrame:
        url, _ = resolve(cv["repo"], cv["revision"], f"{CV_TABLES}/{name}.tsv")
        return pd.read_csv(url, sep="\t", usecols=columns, quoting=3, dtype=str)

    speakers = pd.concat([table(t, ["client_id", "path"]) for t in ("validated", "invalidated", "other")])
    labels = labels.merge(speakers.drop_duplicates("path"), left_on="common_voice_path", right_on="path", how="left").drop(columns="path")
    print(f"GLOBE: {len(labels)} clips, {labels['client_id'].isna().sum()} without a Common Voice speaker ID")
    labels.to_parquet(out.with_suffix(".tmp"))
    out.with_suffix(".tmp").replace(out)


# --- GLOBE audio ----------------------------------------------------------------------------

def fetch_shard(repo: str, revision: str, shard: str, wanted: pd.DataFrame, folder: str) -> int:
    """Save the wanted clips of one GLOBE file, exactly as stored (24 kHz FLAC)."""
    wanted = wanted[[not (Path(folder) / clip_file_name(p)).exists() for p in wanted["common_voice_path"]]]
    if wanted.empty:
        return 0
    file = pq.ParquetFile(io.BufferedReader(RemoteFile(*resolve(repo, revision, shard)), 1 << 22))
    for group, rows in wanted.groupby("group"):
        table = file.read_row_group(group, columns=["audio", "common_voice_path"])
        for clip in rows.itertuples():
            if table["common_voice_path"][clip.row].as_py() != clip.common_voice_path:
                raise RuntimeError(f"{shard}: row {group}/{clip.row} isn't {clip.common_voice_path}")
            data = table["audio"][clip.row].as_py()["bytes"]
            out = Path(folder) / clip_file_name(clip.common_voice_path)
            out.with_suffix(".tmp").write_bytes(data)
            out.with_suffix(".tmp").replace(out)
    return len(wanted)


def globe_candidates(config: dict) -> pd.DataFrame:
    from src.data.make_manifest import candidates, clean_accents, index_globe, load_accent_map   # it imports this file
    return candidates(clean_accents(index_globe(config), load_accent_map()), config)


def globe_audio(config: dict, workers: int) -> None:
    globe = config["sources"]["globe"]
    chosen = globe_candidates(config)
    names = {Path(p).stem + ".mp3" for p in chosen["source_path"]}
    labels = pd.read_parquet(raw_dir(config, "globe") / "labels.parquet").drop_duplicates("common_voice_path")
    wanted = labels[labels["common_voice_path"].isin(names)]
    folder = raw_dir(config, "globe/clips")
    print(f"GLOBE: {len(wanted)} clips from {wanted['shard'].nunique()} files", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(fetch_shard, globe["repo"], globe["revision"], s, w, str(folder)) for s, w in wanted.groupby("shard")]
        for i, job in enumerate(jobs, 1):
            job.result()
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} files", flush=True)
    missing = [p for p in chosen["source_path"] if not (REPO_ROOT / p).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} GLOBE clips missing, for example {missing[:3]}")


# --- Raw Common Voice -----------------------------------------------------------------------

def fetch_archive(repo: str, revision: str, name: str, wanted: set[str], folder: str) -> int:
    """Read one .tar from start to end, saving only the wanted MP3s, exactly as stored."""
    marker = Path(folder) / f".done_{Path(name).stem}"
    if marker.exists():
        return 0
    saved = 0
    url, _ = resolve(repo, revision, name)
    with urllib.request.urlopen(url, timeout=120) as r, tarfile.open(fileobj=r, mode="r|") as archive:
        for member in archive:
            clip = Path(member.name).name
            if clip in wanted:
                out = Path(folder) / clip
                out.with_suffix(".tmp").write_bytes(archive.extractfile(member).read())
                out.with_suffix(".tmp").replace(out)
                saved += 1
    marker.touch()
    return saved


def common_voice_audio(config: dict, workers: int) -> None:
    """The raw MP3 of every GLOBE candidate clip. All of GLOBE V3 is in the train, dev and test archives."""
    cv, folder = config["sources"]["common_voice"], raw_dir(config, "common_voice/clips")
    wanted = {Path(p).stem + ".mp3" for p in globe_candidates(config)["source_path"]}
    archives = [f for f in list_files(cv["repo"], cv["revision"], ".tar")
                if f.startswith(("audio/en/train/", "audio/en/dev/", "audio/en/test/"))]
    print(f"Common Voice: {len(wanted)} clips from {len(archives)} archives", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(fetch_archive, cv["repo"], cv["revision"], a, wanted, str(folder)) for a in archives]
        for i, job in enumerate(jobs, 1):
            print(f"  {i}/{len(jobs)} archives, {job.result()} clips saved", flush=True)
    missing = [w for w in wanted if not (folder / w).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} Common Voice clips missing, for example {missing[:3]}. "
                         f"If accent_map.csv changed, delete {folder}/.done_* and run again.")


# --- OpenSLR 83 -----------------------------------------------------------------------------

def openslr83(config: dict) -> None:
    root = raw_dir(config, "openslr83")
    for name in SLR83_ZIPS:
        folder = root / name
        if folder.exists():
            continue
        archive, tmp = root / f"{name}.zip", root / f"{name}.tmp"
        if not archive.exists():
            print(f"OpenSLR 83: {name}", flush=True)
            with urllib.request.urlopen(f"{SLR83}/{name}.zip", timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
                if f.tell() != int(r.headers["Content-Length"]):
                    raise RuntimeError(f"{name}.zip is incomplete; run again.")
            tmp.rename(archive)
        unpacked = root / f"{name}.unpacking"
        shutil.rmtree(unpacked, ignore_errors=True)
        with zipfile.ZipFile(archive) as z:
            z.extractall(unpacked)
        unpacked.rename(folder)
        archive.unlink()


def main() -> None:
    config = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["globe", "common_voice", "openslr83", "all"], default="all")
    ap.add_argument("--labels-only", action="store_true", help="GLOBE: stop after the labels")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.dataset != "openslr83":
        globe_labels(config, args.workers)   # Common Voice uses GLOBE's clip list too
    if args.dataset in ("globe", "all") and not args.labels_only:
        globe_audio(config, args.workers)
    wants_raw = args.dataset == "common_voice" or (args.dataset == "all" and config["include_common_voice"])
    if wants_raw and not args.labels_only:
        common_voice_audio(config, args.workers)
    if args.dataset in ("openslr83", "all"):
        openslr83(config)


if __name__ == "__main__":
    main()
