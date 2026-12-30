"""RQ4 figure: FPR change after compression in GLOBE and OpenSLR 83, by shared accent.

    python experiments/rq4_cross_dataset/rq4_plot.py --model all    # or aasist / ssl

Reads results/tables/rq4_dataset_comparison.csv (run rq4_dataset_comparison.py first)
and writes results/figures/rq4_change_by_dataset.png: one panel per model x codec,
the same y-axis in every panel, with a zero line.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

try:
    from src.evaluation import load_config, select_models
except ModuleNotFoundError:  # not installed with `pip install -e .`: fall back to the repo root
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.evaluation import load_config, select_models
from src.evaluation.config import REPO_ROOT  # noqa: E402

TABLE_PATH = REPO_ROOT / "results" / "tables" / "rq4_dataset_comparison.csv"
OUT_PATH = REPO_ROOT / "results" / "figures" / "rq4_change_by_dataset.png"

DATASETS = {"globe": ("GLOBE", "#257de0"), "openslr83": ("OpenSLR 83", "#f47230")}
CODECS = {"opus_12k": "Opus 12 kbps", "g711": "G.711 (8 kHz)"}
MODELS = {"aasist": "AASIST", "ssl": "SSL (XLS-R + AASIST)"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"


def label(group: str) -> str:
    return group.replace("_english", "").replace("_", " ").title()


def draw_panel(ax, rows: pd.DataFrame, groups: list[str]) -> None:
    x = np.arange(len(groups))
    width = 0.36
    for i, (dataset, (name, color)) in enumerate(DATASETS.items()):
        sub = rows.set_index("accent_shared").reindex(groups)
        value = sub[f"change_{dataset}_pp"].to_numpy()
        low = value - sub[f"change_{dataset}_ci_low"].to_numpy()
        high = sub[f"change_{dataset}_ci_high"].to_numpy() - value
        pos = x + (i - 0.5) * (width + 0.02)  # small gap between the two bars
        ax.bar(pos, value, width, color=color, label=name, zorder=2)
        ax.errorbar(pos, value, yerr=[low, high], fmt="none", ecolor=TEXT, elinewidth=1.2, capsize=3, zorder=3)
        for p, v, n in zip(pos, value, sub[f"n_speakers_{dataset}"]):
            ax.annotate(f"n={n}", (p, 0), xytext=(0, -11), textcoords="offset points",
                        ha="center", va="top", fontsize=7, color=TEXT_2)
            if v == 0:  # a zero bar is invisible: say so
                ax.annotate("0", (p, 0), xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.axhline(0, color=TEXT, linewidth=1, zorder=4)
    ax.set_xticks(x, [label(g) for g in groups])
    ax.tick_params(axis="x", length=0, pad=16, colors=TEXT)
    ax.tick_params(axis="y", colors=TEXT_2)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_visible(False)


def plot(table: pd.DataFrame, models: list[str], out: Path) -> Path:
    missing = sorted(set(models) - set(table["model"]))
    if missing:
        raise ValueError(f"No rows for model(s) {missing}; run rq4_dataset_comparison.py for them first.")
    table = table[table["model"].isin(models)]
    groups = sorted(table["accent_shared"].unique())

    lows = table[[f"change_{d}_ci_low" for d in DATASETS]].min().min()
    highs = table[[f"change_{d}_ci_high" for d in DATASETS]].max().max()
    pad = max(0.08 * (highs - min(lows, 0)), 0.5)  # a minimum range, in case every value is 0
    ylim = (min(lows, 0) - pad, highs + pad)

    fig, axes = plt.subplots(len(models), len(CODECS), figsize=(4.2 * len(CODECS), 3.4 * len(models)),
                             sharey=True, squeeze=False)
    for r, model in enumerate(models):
        for c, codec in enumerate(CODECS):
            ax = axes[r, c]
            draw_panel(ax, table[(table["model"] == model) & (table["codec"] == codec)], groups)
            ax.set_ylim(ylim)
            ax.set_title(f"{MODELS.get(model, model)}, {CODECS[codec]}", fontsize=10, color=TEXT, loc="left")
            if c == 0:
                ax.set_ylabel("FPR change (pp)", color=TEXT_2)

    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("FPR change after compression, by dataset (95% CI)", x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.text(0.01, 0.005, "Same detector threshold for both datasets (set on GLOBE US English). "
             "Error bars: speaker bootstrap.", fontsize=7, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="all", help="aasist, ssl or all (default: all models in the config)")
    parser.add_argument("--table", type=Path, default=TABLE_PATH, help="dataset comparison table")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="output figure")
    parser.add_argument("--config", type=Path, default=None, help="config file (default: configs/config.yaml)")
    args = parser.parse_args(argv)

    models = select_models(args.model, load_config(args.config))
    if not args.table.exists():
        raise FileNotFoundError(f"No table at {args.table}. Run rq4_dataset_comparison.py first.")
    out = plot(pd.read_csv(args.table), models, args.out)
    print(f"RQ4 figure written to {out}")
    return out


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as err:
        sys.exit(f"Error: {err}")
