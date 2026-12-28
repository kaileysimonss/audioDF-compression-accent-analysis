"""RQ2 figure: extra FPR change after compression, compared with the reference accent.

One panel per model x codec, with 95% CI bars. A bar that crosses zero shows no clear difference.

    python experiments/rq2_compression_gap/rq2_plot.py --model all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

try:
    from src.evaluation import load_config, select_models
except ModuleNotFoundError:  # not installed with `pip install -e .`: fall back to the repo root
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.evaluation import load_config, select_models
from src.evaluation.config import REPO_ROOT
from src.evaluation.plotting import CODEC_LABELS, MODEL_LABELS, MUTED, add_key, draw_panel, row_layout

TABLE_PATH = REPO_ROOT / "results" / "tables" / "rq2_fpr_change_by_accent.csv"
OUT_PATH = REPO_ROOT / "results" / "figures" / "rq2_fpr_change_by_accent.png"


CODECS = ["opus_12k", "g711"]


def plot(table: pd.DataFrame, models: list[str]) -> plt.Figure:
    data = table[table["model"].isin(models)]
    layout = row_layout(data, "gap_pp")
    fig, axes = plt.subplots(len(models), 2, figsize=(10.2, 0.6 + 6.0 * len(models)), sharex=True, sharey=True, squeeze=False)
    for row, model in zip(axes, models):
        for ax, codec in zip(row, CODECS):
            rows = data[(data["model"] == model) & (data["codec"] == codec)]
            title = f"{MODEL_LABELS.get(model, model)}, {CODEC_LABELS[codec]}"
            draw_panel(ax, rows, layout, "gap_pp", "gap_ci_low", "gap_ci_high", title)
            ax.axvline(0, color=MUTED, lw=1, zorder=2)
            ax.tick_params(labelbottom=True)
            ax.set_xlabel("Extra rise in false flags vs. reference accent (pp)", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.05 / len(models), 1, 1), h_pad=2)
    add_key(fig)
    return fig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="all", help="aasist, ssl or all (default: all models in the config)")
    parser.add_argument("--table", type=Path, default=TABLE_PATH, help="input table")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="output figure")
    parser.add_argument("--config", type=Path, default=None, help="config file (default: configs/config.yaml)")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    models = select_models(args.model, config)
    if not args.table.exists():
        raise FileNotFoundError(f"No table at {args.table}. Run rq2_fpr_change_by_accent.py first.")
    table = pd.read_csv(args.table)
    missing = sorted(set(models) - set(table["model"]))
    if missing:
        raise ValueError(f"No rows for model(s) {missing} in {args.table}. Run rq2_fpr_change_by_accent.py for them first.")

    fig = plot(table, models)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as err:
        sys.exit(f"Error: {err}")
