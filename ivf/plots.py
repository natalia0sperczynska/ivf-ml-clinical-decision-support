"""Figures for the results section.

Every figure follows the project's conventions: the style of
``eda.plots.set_plot_style``, a legend at the bottom, both axes labelled, and
no title text that merely repeats an axis label -- what a figure means belongs
in its caption, not inside the frame.

Marks are drawn filled with a darker outline of the same colour, so bars and
points keep their edges when the figure is printed or scaled down.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from ivf.labels import label, value_label

# Soft fills with a darker outline of the same hue, on white. The palette is
# shared with the interface theme so figures and page read as one design.
BLUE, BLUE_EDGE = "#6f9fd8", "#3d6fa8"
ORANGE, ORANGE_EDGE = "#f0a868", "#c2763a"
GREEN, GREEN_EDGE = "#7fb894", "#4a8a63"
PURPLE, PURPLE_EDGE = "#9d8ec9", "#6b5ba3"
REFERENCE = "#9a9a9a"
INK = "#1a1a1a"
MUTED = "#6b6b6b"

MONO = ["IBM Plex Mono", "DejaVu Sans Mono", "monospace"]

STYLE: dict[str, object] = {
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#e2e2e2",
    "axes.labelcolor": MUTED,
    "axes.labelsize": 10,
    "axes.labelpad": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#f0f0f0",
    "grid.linewidth": 1.0,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "text.color": INK,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "font.family": "monospace",
    "font.monospace": MONO,
}


def set_plot_style() -> None:
    """Apply the project chart style to matplotlib's global settings."""
    plt.rcParams.update(STYLE)


def _legend_below(ax, ncol: int = 3) -> None:
    """Put the legend under the axes, outside the data area.

    ``bbox_to_anchor`` places the legend box relative to the axes: (0.5, -0.28)
    is centred horizontally and below the x-axis label.
    """
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=ncol, frameon=False)


def calibration_plot(
    table: pd.DataFrame, label: str = "model", color: str = BLUE, edge: str = BLUE_EDGE
) -> Figure:
    """Observed against predicted event rate, with the ideal diagonal.

    Args:
        table: Output of ``evaluation.calibration_table``: columns
            ``predicted``, ``observed`` and ``n``.
        label: Name of the model, for the legend.

    Point area is proportional to how many patients fall in the bin, so a bin
    the curve should not be judged on is visibly small.
    """
    set_plot_style()
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], color=REFERENCE, linewidth=1, linestyle="--",
            label="perfect calibration")
    sizes = 30 + 170 * table["n"] / table["n"].max()
    ax.scatter(table["predicted"], table["observed"], s=sizes, c=color,
               edgecolors=edge, linewidths=1.2, zorder=3, label=label)
    ax.plot(table["predicted"], table["observed"], color=color, linewidth=1.2,
            alpha=0.7, zorder=2)
    limit = max(table["predicted"].max(), table["observed"].max()) * 1.1
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel("predicted probability of live birth")
    ax.set_ylabel("observed live birth rate")
    _legend_below(ax, ncol=2)
    fig.tight_layout()
    return fig


def calibration_comparison(tables: dict[str, pd.DataFrame]) -> Figure:
    """Several models' calibration curves on one pair of axes.

    Args:
        tables: Model name -> its calibration table. Two or three entries read
            well; more makes the figure hard to follow.
    """
    set_plot_style()
    palette = [(BLUE, BLUE_EDGE), (ORANGE, ORANGE_EDGE), (GREEN, GREEN_EDGE),
               (PURPLE, PURPLE_EDGE)]
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    ax.plot([0, 1], [0, 1], color=REFERENCE, linewidth=1, linestyle="--",
            label="perfect calibration")
    limit = 0.0
    for (name, table), (color, edge) in zip(tables.items(), palette):
        ax.plot(table["predicted"], table["observed"], color=color, linewidth=1.4,
                zorder=2)
        ax.scatter(table["predicted"], table["observed"], s=55, c=color,
                   edgecolors=edge, linewidths=1.2, zorder=3, label=name)
        limit = max(limit, table["predicted"].max(), table["observed"].max())
    ax.set_xlim(0, limit * 1.1)
    ax.set_ylim(0, limit * 1.1)
    ax.set_xlabel("predicted probability of live birth")
    ax.set_ylabel("observed live birth rate")
    _legend_below(ax, ncol=2)
    fig.tight_layout()
    return fig


def decision_curve_plot(curve: pd.DataFrame, label: str = "model") -> Figure:
    """Net benefit of the model against treating everyone and treating no one.

    Args:
        curve: Output of ``evaluation.decision_curve``.

    The y-axis is clipped a little below zero: once a strategy's net benefit
    turns negative it is worse than doing nothing, and how far below matters
    less than that it crossed.
    """
    set_plot_style()
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.plot(curve["threshold"], curve["treat_all"], color=ORANGE, linewidth=1.6,
            label="treat all")
    ax.plot(curve["threshold"], curve["treat_none"], color=REFERENCE, linewidth=1.2,
            linestyle="--", label="treat none")
    ax.plot(curve["threshold"], curve["model"], color=BLUE, linewidth=2.2, label=label)
    floor = -0.05
    ax.set_ylim(floor, max(curve["model"].max(), curve["treat_all"].max()) * 1.15)
    ax.set_xlabel("decision threshold (predicted probability)")
    ax.set_ylabel("net benefit")
    _legend_below(ax, ncol=3)
    fig.tight_layout()
    return fig


def threshold_optimism_plot(table: pd.DataFrame, metrics=None) -> Figure:
    """Metrics under honest and test-set threshold selection, side by side.

    Args:
        table: Output of ``evaluation.threshold_optimism``.
        metrics: Which rows of the table to show; the defaults are the
            threshold-dependent metrics, which are the ones affected.

    The gap between each pair of bars is the optimism: how much choosing the
    cutoff on the test set flatters the reported number.
    """
    set_plot_style()
    metrics = metrics or ["accuracy", "sensitivity", "specificity", "ppv", "f1"]
    honest = table.loc["validation_selected", metrics]
    optimistic = table.loc["test_selected", metrics]

    x = np.arange(len(metrics))
    width = 0.38
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.bar(x - width / 2, honest, width, color=BLUE, edgecolor=BLUE_EDGE,
           linewidth=1.2, label="threshold from validation set")
    ax.bar(x + width / 2, optimistic, width, color=ORANGE, edgecolor=ORANGE_EDGE,
           linewidth=1.2, label="threshold from test set")
    for xi, (h, o) in enumerate(zip(honest, optimistic)):
        if abs(o - h) >= 0.01:
            ax.annotate(f"{o - h:+.2f}", xy=(xi, max(h, o) + 0.02), ha="center",
                        fontsize=9, color=ORANGE_EDGE)
    ax.set_xticks(x, metrics)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("metric")
    ax.set_ylabel("value on the test set")
    ax.grid(axis="x", visible=False)
    _legend_below(ax, ncol=2)
    fig.tight_layout()
    return fig


def attribution_plot(attribution, top: int = 10) -> Figure:
    """One patient's prediction as a set of pushes away from the baseline.

    Args:
        attribution: An ``explain.Attribution``.
        top: How many features to show, largest absolute contribution first.

    Features that raise the probability are drawn in one colour and those that
    lower it in another, so the direction is readable without the sign.
    """
    set_plot_style()
    # Contributions are on the probability scale; the axis reports them in
    # percentage points, so they are multiplied by 100 here.
    data = attribution.contributions.head(top).iloc[::-1] * 100
    colors = [GREEN if v >= 0 else ORANGE for v in data]
    edges = [GREEN_EDGE if v >= 0 else ORANGE_EDGE for v in data]

    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(data) + 1.9))
    ax.barh(range(len(data)), data.to_numpy(), color=colors, edgecolor=edges,
            linewidth=1.2, height=0.65)
    ax.axvline(0, color=REFERENCE, linewidth=1)
    ax.set_yticks(range(len(data)), [label(str(i)) for i in data.index])
    ax.set_xlabel("change in predicted probability (percentage points)")
    ax.set_ylabel("")
    ax.grid(axis="y", visible=False)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=GREEN, ec=GREEN_EDGE, lw=1.2),
        plt.Rectangle((0, 0), 1, 1, color=ORANGE, ec=ORANGE_EDGE, lw=1.2),
    ]
    ax.legend(handles, ["raises the prediction", "lowers the prediction"],
              loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
    fig.tight_layout()
    return fig


def what_if_plot(curve: pd.DataFrame, feature: str | None = None) -> Figure:
    """Predicted probability as one modifiable feature is varied.

    Args:
        curve: Output of ``explain.what_if``.
        feature: Axis label; taken from the curve when omitted.

    The patient's current value is marked, so the figure reads as "here is
    where this patient sits, and here is how the model responds elsewhere".
    """
    set_plot_style()
    feature = feature or str(curve["feature"].iloc[0])
    numeric = pd.api.types.is_numeric_dtype(curve["value"])
    fig, ax = plt.subplots(figsize=(5.8, 3.8))

    if numeric:
        ax.plot(curve["value"], curve["probability"], color=BLUE, linewidth=2)
        ax.scatter(curve["value"], curve["probability"], s=45, c=BLUE,
                   edgecolors=BLUE_EDGE, linewidths=1.1, zorder=3, label="model")
    else:
        x = np.arange(len(curve))
        ax.bar(x, curve["probability"], 0.6, color=BLUE, edgecolor=BLUE_EDGE,
               linewidth=1.2, label="model")
        ax.set_xticks(x, [value_label(feature, v) for v in curve["value"]])

    current = curve[curve["is_current"]]
    if len(current):
        cx = current["value"].iloc[0] if numeric else int(current.index[0])
        ax.scatter([cx], [current["probability"].iloc[0]], s=150, marker="D",
                   c=ORANGE, edgecolors=ORANGE_EDGE, linewidths=1.4, zorder=4,
                   label="this patient's current value")

    ax.set_xlabel(label(feature, with_unit=True))
    ax.set_ylabel("predicted probability")
    _legend_below(ax, ncol=2)
    fig.tight_layout()
    return fig


def sensitivity_plot(ranking: pd.DataFrame, top: int = 8) -> Figure:
    """How much each modifiable decision moves this patient's prediction.

    Args:
        ranking: Output of ``explain.sensitivity_ranking``.
        top: How many features to show.

    The bar is the spread between the best and the worst value the model
    predicts for that decision. It says where the model is sensitive, not what
    would happen if a value were changed.
    """
    set_plot_style()
    data = ranking.head(top).iloc[::-1]
    # Percentage points, matching attribution_plot: the two figures describe
    # the same patient, and a reader comparing 0.08 against 8 would conclude
    # the decisions matter a hundred times less than they do.
    spread = data["spread"] * 100
    fig, ax = plt.subplots(figsize=(5.4, 0.42 * len(data) + 1.6))
    ax.barh(range(len(data)), spread, color=PURPLE, edgecolor=PURPLE_EDGE,
            linewidth=1.2, height=0.65, label="range of predicted probability")
    ax.set_yticks(range(len(data)), [label(f) for f in data["feature"]])
    ax.set_xlabel("spread in predicted probability (percentage points)")
    ax.set_ylabel("")
    ax.grid(axis="y", visible=False)
    _legend_below(ax, ncol=1)
    fig.tight_layout()
    return fig


def save_all(figures: dict[str, Figure], out_dir: str = "figures", dpi: int = 200) -> None:
    """Write every figure as a PNG named after its key."""
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, fig in figures.items():
        fig.savefig(out / f"{name}.png", dpi=dpi, bbox_inches="tight")
