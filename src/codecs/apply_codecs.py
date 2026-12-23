"""Make the original, Opus 12 kbps and G.711 versions of every clip in the manifest.

    python -m src.codecs.apply_codecs [--codec original|opus_12k|g711|all] [--force] [--workers N]

Writes data/processed/<codec>/<clip_id>.wav (16 kHz mono 16-bit). See README.md.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import soundfile as sf

from src.evaluation.config import REPO_ROOT, load_config

RATE = 16000                 # both detectors expect 16 kHz mono
MAX_DURATION_DIFF_S = 0.05   # a decoded clip may differ this much from its original
WAV_OUT = ["-ar", str(RATE), "-ac", "1", "-c:a", "pcm_s16le"]


def ffmpeg_path() -> str:
    path = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if not path:
        raise SystemExit("ffmpeg not found. Install it, or set FFMPEG=/path/to/ffmpeg.")
    encoders = subprocess.run([path, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    missing = [e for e in ("libopus", "pcm_mulaw", "pcm_alaw") if e not in encoders]
    if missing:
        raise SystemExit(f"{path} has no {missing} encoder; install an ffmpeg build with Opus support.")
    return path


def run(ffmpeg: str, *args: str) -> None:
    # bitexact + map_metadata: the same input gives the same bytes on every run
    cmd = [ffmpeg, "-nostdin", "-v", "error", "-y", *args]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(done.stderr.strip()[-400:] or f"ffmpeg exit code {done.returncode}")


def encode_args(settings: dict) -> tuple[list[str], str]:
    """ffmpeg options and temporary file type for one codec entry in config.yaml."""
    codec = settings["codec"]
    args = ["-c:a", codec, "-ac", "1"]
    if "sample_rate" in settings:
        args += ["-ar", str(settings["sample_rate"])]
    if "bitrate" in settings:
        args += ["-b:a", str(settings["bitrate"])]
    if "application" in settings:
        args += ["-application", settings["application"]]
    return args, ".opus" if codec == "libopus" else ".wav"


def make_version(ffmpeg: str, source: Path, out: Path, settings: dict) -> None:
    """Write `out` from `source`; via the codec if `settings` names one."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        final = Path(tmp) / "decoded.wav"
        if settings:
            args, ext = encode_args(settings)
            encoded = Path(tmp) / f"encoded{ext}"
            run(ffmpeg, "-i", str(source), *args, str(encoded))
            source = encoded
        run(ffmpeg, "-i", str(source), "-map_metadata", "-1", "-fflags", "+bitexact", *WAV_OUT, str(final))
        final.replace(out)   # only complete files ever get the final name


def check(manifest: pd.DataFrame, codecs: list[str], processed: Path) -> list[str]:
    """Problems with the finished files: missing, wrong format, or a different length from the original."""
    problems = []
    for clip_id in manifest["clip_id"]:
        lengths = {}
        for codec in ["original", *[c for c in codecs if c != "original"]]:
            path = processed / codec / f"{clip_id}.wav"
            if not path.exists():
                problems.append(f"{codec}/{clip_id}: missing")
                continue
            info = sf.info(path)
            if (info.samplerate, info.channels) != (RATE, 1):
                problems.append(f"{codec}/{clip_id}: {info.samplerate} Hz, {info.channels} channels")
            lengths[codec] = info.frames / info.samplerate
        for codec, seconds in lengths.items():
            if "original" in lengths and abs(seconds - lengths["original"]) > MAX_DURATION_DIFF_S:
                problems.append(f"{codec}/{clip_id}: {seconds:.3f} s, original {lengths['original']:.3f} s")
    return problems


def main() -> None:
    config = load_config()
    names = list(config["codecs"])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--codec", choices=[*names, "all"], default="all")
    ap.add_argument("--force", action="store_true", help="redo files that already exist")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4)))
    ap.add_argument("--manifest", default=REPO_ROOT / config["paths"]["interim"] / "manifest.csv")
    args = ap.parse_args()

    ffmpeg = ffmpeg_path()
    print(subprocess.run([ffmpeg, "-version"], capture_output=True, text=True).stdout.splitlines()[0])
    processed = REPO_ROOT / config["paths"]["processed"]
    manifest = pd.read_csv(args.manifest)
    selected = names if args.codec == "all" else [args.codec]

    errors = []
    # The original comes first: both codecs start from the 16 kHz original, not the raw download.
    for codec in sorted(selected, key=lambda c: c != "original"):
        def job(row, codec=codec):
            out = processed / codec / f"{row.clip_id}.wav"
            if out.exists() and not args.force:
                return "kept"
            source = REPO_ROOT / row.source_path if codec == "original" else processed / "original" / f"{row.clip_id}.wav"
            try:
                make_version(ffmpeg, source, out, config["codecs"][codec])
                return "made"
            except (RuntimeError, OSError) as e:
                errors.append(f"{codec}/{row.clip_id}: {e}")
                return "failed"

        with ThreadPoolExecutor(args.workers) as pool:   # ffmpeg does the work, so threads are enough
            counts = pd.Series(list(pool.map(job, manifest.itertuples()))).value_counts().to_dict()
        print(f"{codec}: {counts}", flush=True)

    problems = errors + check(manifest, selected, processed)
    if problems:
        print(f"{len(problems)} problems, for example:", *problems[:20], sep="\n  ")
        sys.exit(1)
    print(f"All {len(manifest)} clips have {', '.join(selected)}, and lengths match.")


if __name__ == "__main__":
    main()
