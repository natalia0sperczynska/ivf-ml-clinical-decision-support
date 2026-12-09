"""Matplotlib charts for the exploratory data analysis."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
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


def plot_log_histogram(
    series: pd.Series, bins_per_decade: int = 8, threshold: float | None = None
) -> Figure:
    """Histogram of the positive values of ``series`` on a log10 axis.

    A log axis shows clusters of values recorded in another unit (a factor of
    10, 100 or 1000 away from the bulk) that a linear axis squeezes into the
    first bar.

    Args:
        series: Values to plot; zeros, negatives and NaN are left out.
        bins_per_decade: Number of bins per power of ten.
        threshold: Optional value to mark with a vertical line.
    """
    values = series[series > 0].dropna()
    low, high = np.floor(np.log10(values.min())), np.ceil(np.log10(values.max()))
    bins = np.logspace(low, high, int((high - low) * bins_per_decade) + 1)
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.hist(values, bins=bins, color=DEFAULT_COLOR)
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=1)
    if threshold is not None:
        ax.axvline(threshold, color=CLASS_COLORS[1], linewidth=1.2)
    ax.set_xlabel(f"{series.name} (log scale)")
    ax.set_ylabel("rows")
    ax.set_title(f"Distribution of {series.name}", loc="left")
    fig.tight_layout()
    return fig


def plot_paired_differences(
    report: pd.DataFrame, metric: str = "ROC-AUC", reference: str = "baseline"
) -> Figure:
    """Mean paired difference to a reference with its interval, one panel per family.

    Args:
        report: Indexed by ``(variant, family)`` with ``mean_diff``, ``ci_low``
            and ``ci_high``; rows without a difference (the reference) are
            left out.
        metric: Name of the score, for the axis label.
        reference: Name of the reference, for the axis label.
    """
    data = report.dropna(subset=["mean_diff"])
    families = list(dict.fromkeys(data.index.get_level_values("family")))
    variants = list(dict.fromkeys(data.index.get_level_values("variant")))
    fig, axes = plt.subplots(
        1,
        len(families),
        figsize=(4.2 * len(families), 0.5 * len(variants) + 1.2),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for ax, family in zip(axes[0], families):
        rows = data.xs(family, level="family").reindex(variants)
        y = np.arange(len(variants))
        ax.axvline(0, color="#52514e", linewidth=1)
        ax.errorbar(
            rows["mean_diff"],
            y,
            xerr=[
                rows["mean_diff"] - rows["ci_low"],
                rows["ci_high"] - rows["mean_diff"],
            ],
            fmt="o",
            color=DEFAULT_COLOR,
            markersize=7,
            elinewidth=2,
            capsize=0,
        )
        ax.set_yticks(y, variants)
        ax.grid(axis="y", visible=False)
        ax.set_title(family, loc="left")
        ax.set_xlabel(f"{metric} difference to {reference}")
    # The y axis is shared, so inverting it once flips every panel.
    axes[0][0].invert_yaxis()
    fig.tight_layout()
    return fig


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
