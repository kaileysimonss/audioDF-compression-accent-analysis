"""Score every clip x codec x model with the frozen detectors, into results/scores/scores.csv.

    python -m src.inference.run_inference [--model aasist|ssl|all] [--codec original|opus_12k|g711|all]
                                          [--device cpu|cuda|mps] [--limit N --out trial.csv] [--force]

Resumable: scores are saved as they come, and rows already in the table are skipped. See README.md.
"""

from __future__ import annotations

import argparse
import importlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import load_config, replace_rows, select_models
from src.evaluation.config import REPO_ROOT
from src.evaluation.data_io import SCORES_PATH
from src.inference.audio import fix_length, load_clip

FROM_MANIFEST = ["clip_id", "speaker_id", "accent", "accent_shared", "dataset", "split"]
COLUMNS = [*FROM_MANIFEST, "codec", "model", "score"]
SAVE_EVERY = 500


def best_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"   # mps doesn't support every operation these models use


def save(path, rows: list[dict], model: str, codec: str, clip_ids: list[str]) -> None:
    replace_rows(path, pd.DataFrame(rows, columns=COLUMNS),
                 key={"model": [model], "codec": [codec], "clip_id": clip_ids},
                 sort_by=["model", "codec", "clip_id"])


def check(path, manifest: pd.DataFrame, models: list[str], codecs: list[str]) -> list[str]:
    table, problems = pd.read_csv(path), []
    if table.duplicated(["clip_id", "codec", "model"]).any():
        problems.append("duplicate clip x codec x model rows")
    for model in models:
        for codec in codecs:
            got = table[(table["model"] == model) & (table["codec"] == codec)]
            missing = len(set(manifest["clip_id"]) - set(got["clip_id"]))
            extra = len(set(got["clip_id"]) - set(manifest["clip_id"]))
            bad = int((~np.isfinite(got["score"])).sum())
            print(f"{model:8} {codec:9} n={len(got)} median={got['score'].median():.3f} "
                  f"sd={got['score'].std():.3f} min={got['score'].min():.3f} max={got['score'].max():.3f}")
            if missing or extra or bad:
                problems.append(f"{model}/{codec}: {missing} missing, {extra} not in the manifest, {bad} not finite")
            if len(got) > 1 and got["score"].std() < 0.01:
                problems.append(f"{model}/{codec}: scores barely vary; the model is probably loaded wrong")
    return problems


def main() -> None:
    config = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="all")
    ap.add_argument("--codec", choices=[*config["codecs"], "all"], default="all")
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"])
    ap.add_argument("--force", action="store_true", help="score again even if rows exist")
    ap.add_argument("--limit", type=int, help="only the first N clips, for a trial run; needs --out")
    ap.add_argument("--manifest", default=REPO_ROOT / config["paths"]["interim"] / "manifest.csv")
    ap.add_argument("--out", default=SCORES_PATH)
    args = ap.parse_args()
    if args.limit and str(args.out) == str(SCORES_PATH):
        ap.error("--limit is for trial runs: give another --out, so scores.csv only ever holds full runs.")

    models = select_models(args.model, config)
    codecs = list(config["codecs"]) if args.codec == "all" else [args.codec]
    device = args.device or best_device()
    manifest = pd.read_csv(args.manifest, keep_default_na=False)
    if args.limit:
        manifest = manifest.head(args.limit)
    processed = REPO_ROOT / config["paths"]["processed"]

    for name in models:
        detector = importlib.import_module(f"src.inference.model_{name}")
        model = detector.load_model(device)
        for codec in codecs:
            done = set()
            if not args.force and Path(args.out).exists():
                old = pd.read_csv(args.out)
                done = set(old.loc[(old["model"] == name) & (old["codec"] == codec), "clip_id"])
            todo = manifest[~manifest["clip_id"].isin(done)]
            print(f"{name} / {codec} on {device}: {len(todo)} to score, {len(manifest) - len(todo)} already done", flush=True)
            rows, start = [], time.time()
            for i, clip in enumerate(todo.to_dict("records"), 1):
                audio = fix_length(load_clip(processed / codec / f"{clip['clip_id']}.wav"))
                rows.append({**{c: clip[c] for c in FROM_MANIFEST}, "codec": codec, "model": name,
                             "score": detector.score_clip(model, audio)})   # one clip at a time
                if i % SAVE_EVERY == 0 or i == len(todo):
                    save(args.out, rows, name, codec, [r["clip_id"] for r in rows])
                    print(f"  {i}/{len(todo)}  {i / (time.time() - start):.1f} clips/s", flush=True)
                    rows = []

    problems = check(args.out, manifest, models, codecs)
    if problems:
        raise SystemExit("Problems:\n  " + "\n  ".join(problems))
    print("Every clip has a finite score for every selected model and codec.")


if __name__ == "__main__":
    main()
