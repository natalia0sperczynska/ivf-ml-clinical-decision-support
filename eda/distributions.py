"""Distributions of the features: duplicates, skewness and correlations."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def duplicate_summary(df: pd.DataFrame, target: str) -> dict[str, int]:
    """Count duplicated rows, with and without the target.

    Rows identical in every feature but with a different target are counted
    separately: they are contradictory labels, not just repeated records.
    """
    features = df.drop(columns=target)
    duplicated_features = features.duplicated(keep=False)
    conflicting = (
        df[duplicated_features]
        .groupby(list(features.columns), dropna=False)[target]
        .nunique()
        .gt(1)
        .sum()
        if duplicated_features.any()
        else 0
    )
    return {
        "n_rows": len(df),
        "n_duplicate_rows": int(df.duplicated().sum()),
        "n_duplicate_features": int(features.duplicated().sum()),
        "n_conflicting_groups": int(conflicting),
    }


def skewness_table(
    df: pd.DataFrame,
    columns: Sequence[str],
    threshold: float = 1.0,
    min_unique: int = 10,
) -> pd.DataFrame:
    """Skewness of each column before and after ``log1p``.

    ``log1p_helps`` marks columns that are worth log-transforming for linear
    models: non-negative, with at least ``min_unique`` distinct values (a
    log does little for a count with a handful of values), absolute skewness
    above ``threshold``, and smaller absolute skewness after ``log1p``.

    Returns:
        One row per column, ordered by absolute skewness.
    """
    data = df[list(columns)]
    minimum = data.min()
    non_negative = minimum >= 0
    skew = data.skew()
    log_skew = np.log1p(data.loc[:, non_negative]).skew().reindex(skew.index)
    n_unique = data.nunique()
    table = pd.DataFrame(
        {
            "skew": skew,
            "skew_log1p": log_skew,
            "min": minimum,
            "max": data.max(),
            "n_unique": n_unique,
        }
    )
    table["log1p_helps"] = (
        non_negative
        & (n_unique >= min_unique)
        & (skew.abs() > threshold)
        & (log_skew.abs() < skew.abs())
    )
    return table.sort_values("skew", key=abs, ascending=False)


def correlated_pairs(
    df: pd.DataFrame,
    columns: Sequence[str],
    threshold: float = 0.7,
    method: str = "spearman",
) -> pd.DataFrame:
    """Pairs of columns whose absolute correlation is at least ``threshold``.

    Missing values are excluded pairwise.

    Returns:
        One row per pair with the correlation and the number of rows used,
        ordered by absolute correlation.
    """
    data = df[list(columns)]
    corr = data.corr(method=method)
    upper = np.triu(np.ones(corr.shape, dtype=bool), k=1)
    pairs = corr.where(upper).stack()
    pairs = pairs[pairs.abs() >= threshold]
    notna = data.notna().astype(int)
    n_pairs = notna.T @ notna
    rows = [
        {
            "feature_a": a,
            "feature_b": b,
            "correlation": value,
            "n_rows": int(n_pairs.loc[a, b]),
        }
        for (a, b), value in pairs.items()
    ]
    report = pd.DataFrame(
        rows, columns=["feature_a", "feature_b", "correlation", "n_rows"]
    )
    return report.sort_values("correlation", key=abs, ascending=False).reset_index(
        drop=True
    )
