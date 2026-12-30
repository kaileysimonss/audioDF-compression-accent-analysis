"""Shared chart parts for the RQ figures: dots with 95% CI bars, one row per accent."""

from __future__ import annotations

import pandas as pd

MODEL_LABELS = {"aasist": "AASIST", "ssl": "SSL (XLS-R + AASIST)"}
CODEC_LABELS = {"original": "Original", "opus_12k": "Opus 12 kbps", "g711": "G.711"}
DATASET_LABELS = {"globe": "GLOBE V3", "openslr83": "OpenSLR 83"}
_ACCENT_LABELS = {
    "us_english": "US",
    "india_south_asia_english": "India / South Asia",
    "west_indies_bermuda_english": "West Indies / Bermuda",
}

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
SIGNIFICANT, OTHER = "#257de0", "#9c9c9c"


def accent_label(accent: str) -> str:
    """india_south_asia_english -> India / South Asia, southern_england_english -> Southern England."""
    return _ACCENT_LABELS.get(accent, accent.removesuffix("_english").replace("_", " ").title())


def is_significant(column: pd.Series) -> pd.Series:
    """significant_holm as plain booleans (reference rows, which are empty, become False)."""
    return column.map(lambda v: str(v) == "True").astype(bool)


def row_layout(table: pd.DataFrame, value: str) -> list[tuple[str, str]]:
    """(dataset, accent) rows, top to bottom: grouped by dataset, highest mean `value` first.

    The order is shared by every panel, so an accent sits on the same line in each one.
    """
    means = table.groupby(["dataset", "accent"])[value].mean().reset_index()
    means = means.sort_values(["dataset", value, "accent"], ascending=[True, False, True])
    return list(means[["dataset", "accent"]].itertuples(index=False, name=None))


def draw_panel(ax, rows: pd.DataFrame, layout: list, value: str, low: str, high: str, title: str) -> None:
    """One panel: a dot and CI bar per accent. Blue = significant after Holm, grey = not, hollow = reference."""
    datasets = [d for d, _ in layout]
    offset = {d: i * 1.6 for i, d in enumerate(dict.fromkeys(datasets))}  # gap for each dataset's heading
    y = {key: i + offset[key[0]] for i, key in enumerate(layout)}

    for r, significant in zip(rows.to_dict("records"), is_significant(rows["significant_holm"])):
        pos = y[(r["dataset"], r["accent"])]
        reference = r["accent"] == r["reference_accent"]
        color = INK if reference else SIGNIFICANT if significant else OTHER
        ax.plot([r[low], r[high]], [pos, pos], color=color, lw=2, solid_capstyle="round", zorder=3)
        ax.plot(r[value], pos, "o", ms=7, mew=1.6, mec=color, mfc="white" if reference else color, zorder=4)

    ax.set_yticks(list(y.values()), [accent_label(a) for _, a in layout])
    ax.set_ylim(max(y.values()) + 0.7, -1.4)
    for d in offset:
        first = min(pos for (ds, _), pos in y.items() if ds == d)
        ax.text(0, first - 0.75, DATASET_LABELS.get(d, d), transform=ax.get_yaxis_transform(),
                color=MUTED, fontsize=9, fontweight="bold", va="center", zorder=5)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED, labelsize=9)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def add_key(fig, y: float = 0.0) -> None:
    """The key for the dot styles, along the bottom of the figure."""
    from matplotlib.lines import Line2D

    def dot(color, face, label):
        return Line2D([], [], color=color, marker="o", ms=7, mew=1.6, mfc=face, lw=2, label=label)

    fig.legend(
        handles=[
            dot(SIGNIFICANT, SIGNIFICANT, "Differs from reference (Holm p < 0.05)"),
            dot(OTHER, OTHER, "No significant difference"),
            dot(INK, "white", "Reference accent"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, y), ncol=3, frameon=False, fontsize=9, labelcolor=MUTED,
    )
