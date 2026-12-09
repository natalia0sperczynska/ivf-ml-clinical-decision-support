"""Validation of the target column and its class distribution."""

from __future__ import annotations

from collections.abc import Sequence
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd


def z_value(ci_level: float = 0.95) -> float:
    """Two-sided standard normal quantile for a confidence level."""
    if not 0 < ci_level < 1:
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")
    return NormalDist().inv_cdf(1 - (1 - ci_level) / 2)


def wilson_ci(successes: int, n: int, z: float = z_value()) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Returns:
        Lower and upper bound, or ``(nan, nan)`` when ``n`` is zero.
    """
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (float(centre - half), float(centre + half))


def target_summary(
    df: pd.DataFrame,
    target: str = "outcome",
    expected_values: Sequence[int] = (0, 1),
    ci_level: float = 0.95,
) -> dict[str, Any]:
    """Validate the target column and summarise its class distribution.

    The positive class is the largest expected value.

    Returns:
        Observed values, missing count, whether only ``expected_values`` occur,
        class counts, prevalence with a Wilson interval, imbalance ratio and the
        accuracy and PR-AUC of trivial baselines.
    """
    y = df[target]
    observed = set(pd.unique(y.dropna()))
    positive = max(expected_values)
    n = int(y.notna().sum())
    n_pos = int((y == positive).sum())
    n_neg = n - n_pos
    prevalence = n_pos / n if n else float("nan")
    return {
        "n_rows": len(df),
        "n_missing": int(y.isna().sum()),
        "observed_values": sorted(
            int(v) if float(v).is_integer() else v for v in observed
        ),
        "is_valid": observed == set(expected_values) and bool(y.notna().all()),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "prevalence": prevalence,
        "prevalence_ci": wilson_ci(n_pos, n, z_value(ci_level)),
        "ci_level": ci_level,
        "imbalance_ratio_neg_to_pos": n_neg / n_pos if n_pos else float("inf"),
        "majority_baseline_accuracy": max(n_pos, n_neg) / n if n else float("nan"),
        "pr_auc_baseline": prevalence,
    }
