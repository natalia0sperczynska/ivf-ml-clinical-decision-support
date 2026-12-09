"""Data quality checks: exact zeros, implausible values and cross-column rules."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import pandas as pd

from eda.feature_spec import (
    CONTINUOUS,
    ZERO_MISSING,
    ZERO_UNKNOWN,
    FeatureSpec,
    default_feature_spec,
)


def exact_zeros(
    types: pd.DataFrame,
    kinds: Iterable[str] = (CONTINUOUS,),
    spec: dict[str, FeatureSpec] | None = None,
) -> pd.DataFrame:
    """List features of the given expected kinds that contain exact zeros.

    Whether such a zero is a missing value depends on the feature, so each row
    carries ``zero_meaning`` from the specification: ``missing`` (not
    physiological, so a missing value coded as 0), ``valid`` or ``unknown``.

    Args:
        types: Output of :func:`eda.verify_feature_types`.
        kinds: Expected kinds to check.
        spec: Feature specification; defaults to ``config/features.yaml``.

    Returns:
        Matching rows ordered by zero meaning and number of zeros, with their
        share in percent.
    """
    spec = default_feature_spec() if spec is None else spec
    zeros = types[types["expected_type"].isin(list(kinds)) & (types["n_zero"] > 0)]
    columns = ["domain", "group", "expected_type", "n_zero", "min", "max"]
    zeros = zeros[columns].copy()
    zeros.insert(
        0,
        "zero_meaning",
        [spec[col].zero if col in spec else ZERO_UNKNOWN for col in zeros.index],
    )
    zeros["pct_zero"] = 100 * zeros["n_zero"] / types.attrs["n_rows"]
    order = {ZERO_MISSING: 0, ZERO_UNKNOWN: 1}
    rank = zeros["zero_meaning"].map(lambda meaning: order.get(meaning, 2))
    return (
        zeros.assign(_rank=rank)
        .sort_values(["_rank", "n_zero"], ascending=[True, False])
        .drop(columns="_rank")
    )


def range_violations(
    df: pd.DataFrame, spec: dict[str, FeatureSpec] | None = None
) -> pd.DataFrame:
    """Count values outside the clinically plausible range of each feature.

    Only features with a ``range`` in the specification are checked. Zeros in
    features whose zero means ``missing`` are already reported by
    :func:`exact_zeros` and are not counted again as below the range.

    Returns:
        One row per checked feature present in ``df`` with the bounds, the
        number of values below and above them and the offending values,
        ordered by the total number of violations.
    """
    spec = default_feature_spec() if spec is None else spec
    rows = []
    for col, feature in spec.items():
        if feature.bounds is None or col not in df.columns:
            continue
        low, high = feature.bounds
        values = df[col].dropna()
        if feature.zero == ZERO_MISSING:
            values = values[values != 0]
        below, above = values[values < low], values[values > high]
        rows.append(
            {
                "feature": col,
                "domain": feature.domain,
                "note": feature.note,
                "low": low,
                "high": high,
                "n_below": len(below),
                "n_above": len(above),
                "values_below": sorted(below.unique().tolist()),
                "values_above": sorted(above.unique().tolist()),
            }
        )
    report = pd.DataFrame(rows)
    if report.empty:
        return report
    report["n_outside"] = report["n_below"] + report["n_above"]
    return report.set_index("feature").sort_values("n_outside", ascending=False)


def rule_violations(df: pd.DataFrame, rules: Mapping[str, str]) -> pd.DataFrame:
    """Count rows that violate each cross-column consistency rule.

    Args:
        df: Dataset to check.
        rules: Rule name -> ``DataFrame.eval`` expression that is True for a
            violating row (see ``consistency_rules`` in ``config/eda.yaml``).

    Returns:
        One row per rule with its expression, the number and percentage of
        violating rows.

    Raises:
        ValueError: If an expression does not evaluate to one boolean per row.
    """
    rows = []
    for name, expression in rules.items():
        mask = df.eval(expression)
        if not isinstance(mask, pd.Series) or not pd.api.types.is_bool_dtype(mask):
            raise ValueError(f"Rule {name!r} is not a boolean row mask: {expression}")
        rows.append({"rule": name, "expression": expression, "n_rows": int(mask.sum())})
    report = pd.DataFrame(rows, columns=["rule", "expression", "n_rows"])
    report["pct_rows"] = 100 * report["n_rows"] / max(len(df), 1)
    return report.set_index("rule")
