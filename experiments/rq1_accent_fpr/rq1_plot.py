"""RQ1 figure: FPR by accent on original audio, with 95% CI bars, one panel per model.

    python experiments/rq1_accent_fpr/rq1_plot.py --model all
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
from src.evaluation.plotting import MODEL_LABELS, MUTED, add_key, draw_panel, row_layout

TABLE_PATH = REPO_ROOT / "results" / "tables" / "rq1_fpr_by_accent.csv"
OUT_PATH = REPO_ROOT / "results" / "figures" / "rq1_fpr_by_accent.png"


def plot(table: pd.DataFrame, models: list[str], target_fpr: float) -> plt.Figure:
    data = table[(table["codec"] == "original") & table["model"].isin(models)]
    layout = row_layout(data, "fpr")
    fig, axes = plt.subplots(1, len(models), figsize=(1.8 + 4.2 * len(models), 6.6), sharex=True, sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models):
        draw_panel(ax, data[data["model"] == model], layout, "fpr", "ci_low", "ci_high", MODEL_LABELS.get(model, model))
        ax.axvline(100 * target_fpr, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=2)
        ax.text(100 * target_fpr + 0.3, -1.05, f"{100 * target_fpr:g}% target", color=MUTED, fontsize=8, va="center")
        ax.set_xlim(left=-0.5)
        ax.set_xlabel("Real speech flagged as fake, original audio (%)", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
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
        raise FileNotFoundError(f"No table at {args.table}. Run rq1_fpr_by_accent.py first.")
    table = pd.read_csv(args.table)
    missing = sorted(set(models) - set(table["model"]))
    if missing:
        raise ValueError(f"No rows for model(s) {missing} in {args.table}. Run rq1_fpr_by_accent.py for them first.")

    fig = plot(table, models, float(config["threshold"]["target_fpr"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as err:
        sys.exit(f"Error: {err}")
