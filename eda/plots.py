"""Matplotlib charts for the exploratory data analysis."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

PLOT_STYLE: dict[str, object] = {
    "figure.facecolor": "#fcfcfb",
    "axes.facecolor": "#fcfcfb",
    "axes.edgecolor": "#c9c8c2",
    "axes.labelcolor": "#52514e",
    "axes.titlecolor": "#0b0b0b",
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e7e6e1",
    "grid.linewidth": 0.8,
    "xtick.color": "#52514e",
    "ytick.color": "#52514e",
    "text.color": "#0b0b0b",
    "legend.frameon": False,
}

CLASS_COLORS = {0: "#2a78d6", 1: "#eb6834"}
DEFAULT_COLOR = "#2a78d6"


def set_plot_style() -> None:
    """Apply the project chart style to matplotlib's global settings."""
    plt.rcParams.update(PLOT_STYLE)


def plot_target_distribution(df: pd.DataFrame, target: str = "outcome") -> Figure:
    """Horizontal bar chart of target class counts and shares."""
    counts = df[target].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 2.4))
    ax.barh(
        [f"{target} = {k}" for k in counts.index],
        counts.to_numpy(),
        color=[CLASS_COLORS.get(k, DEFAULT_COLOR) for k in counts.index],
        height=0.55,
    )
    for i, value in enumerate(counts.to_numpy()):
        ax.text(
            value + counts.max() * 0.01,
            i,
            f"{value:,}  ({value / counts.sum():.1%})",
            va="center",
            fontsize=9,
        )
    ax.set_xlim(0, counts.max() * 1.3)
    ax.set_xlabel("patients")
    ax.grid(axis="y", visible=False)
    ax.set_title("Target class distribution", loc="left")
    fig.tight_layout()
    return fig
