"""Verification of feature types against the expected specification."""

from __future__ import annotations

import numpy as np
import pandas as pd

from eda.feature_spec import (
    BINARY,
    COMPATIBLE_KINDS,
    CONTINUOUS,
    COUNT,
    NOMINAL,
    PROPORTION,
    RECOMMENDED_DTYPE,
    FeatureSpec,
    default_feature_spec,
)


def infer_kind(series: pd.Series, tol: float = 1e-9) -> str:
    """Infer the semantic kind of a column from its values.

    Args:
        series: Column to inspect.
        tol: Tolerance used for integer and [0, 1] range checks.

    Returns:
        One of the kind constants from :mod:`eda.feature_spec`.
    """
    values = series.dropna()
    if pd.api.types.is_bool_dtype(values):
        return BINARY
    if not pd.api.types.is_numeric_dtype(values):
        return NOMINAL
    if values.empty:
        return CONTINUOUS
    arr = values.to_numpy(dtype=float)
    if set(np.unique(arr)) <= {0.0, 1.0}:
        return BINARY
    if np.all(np.abs(arr - np.round(arr)) <= tol) and arr.min() >= 0:
        return COUNT
    if arr.min() >= -tol and arr.max() <= 1 + tol:
        return PROPORTION
    return CONTINUOUS


def _dtype_matches(dtype: object, recommended: str) -> bool:
    if recommended == "category":
        return isinstance(dtype, pd.CategoricalDtype)
    if recommended == "float64":
        return pd.api.types.is_float_dtype(dtype)
    return pd.api.types.is_integer_dtype(dtype)


def verify_feature_types(
    df: pd.DataFrame,
    spec: dict[str, FeatureSpec] | None = None,
    tol: float = 1e-9,
) -> pd.DataFrame:
    """Compare each column's expected semantic type with its observed values.

    Args:
        df: Dataset to check.
        spec: Expected feature specification; defaults to ``config/features.yaml``.
        tol: Tolerance passed to :func:`infer_kind`.

    Returns:
        One row per column with domain, group, expected and observed kind,
        storage dtype, cardinality, number of exact zeros, range and the flags
        ``type_ok``,
        ``dtype_ok`` and ``unexpected_levels``. Columns listed in ``spec`` but
        absent from ``df`` are stored in ``attrs["missing_columns"]`` and the
        number of rows in ``attrs["n_rows"]``.
    """
    spec = default_feature_spec() if spec is None else spec
    rows = []
    for col in df.columns:
        series = df[col]
        feature = spec.get(col)
        expected = feature.kind if feature else None
        observed = infer_kind(series, tol)
        numeric = pd.api.types.is_numeric_dtype(series)
        recommended = RECOMMENDED_DTYPE.get(expected) if expected else None
        unexpected_levels: list[str] = []
        if feature and feature.levels is not None:
            observed_levels = set(series.dropna().astype(str))
            unexpected_levels = sorted(observed_levels - set(feature.levels))
        rows.append(
            {
                "feature": col,
                "domain": feature.domain if feature else "UNSPECIFIED",
                "group": feature.group if feature else "UNSPECIFIED",
                "expected_type": expected,
                "observed_type": observed,
                "storage_dtype": str(series.dtype),
                "recommended_dtype": recommended,
                "n_unique": series.nunique(dropna=True),
                "n_missing": int(series.isna().sum()),
                "n_zero": int((series == 0).sum()) if numeric else 0,
                "min": series.min() if numeric else None,
                "max": series.max() if numeric else None,
                "type_ok": expected is not None
                and observed in COMPATIBLE_KINDS[expected],
                "dtype_ok": recommended is not None
                and _dtype_matches(series.dtype, recommended),
                "unexpected_levels": unexpected_levels,
            }
        )
    report = pd.DataFrame(rows).set_index("feature")
    report.attrs["n_rows"] = len(df)
    missing_cols = [col for col in spec if col not in df.columns]
    if missing_cols:
        report.attrs["missing_columns"] = missing_cols
    return report


def type_summary(types: pd.DataFrame) -> pd.DataFrame:
    """Count features per domain and expected type, with the number of issues.

    Args:
        types: Output of :func:`verify_feature_types`.
    """
    counts = types.groupby(["domain", "expected_type"]).size().unstack(fill_value=0)
    has_level_issue = types["unexpected_levels"].map(len) > 0
    issues = (~types["type_ok"] | has_level_issue).groupby(types["domain"]).sum()
    counts["n_features"] = counts.sum(axis=1)
    counts["n_type_issues"] = issues.reindex(counts.index, fill_value=0)
    return counts


def _is_integer_valued(series: pd.Series, tol: float) -> bool:
    values = series.to_numpy(dtype=float)
    return bool(np.all(np.abs(values - np.round(values)) <= tol))


def cast_to_semantic_dtypes(
    df: pd.DataFrame, spec: dict[str, FeatureSpec] | None = None, tol: float = 1e-9
) -> pd.DataFrame:
    """Return a copy of ``df`` with columns cast to their recommended dtypes.

    Uses the same tolerance as :func:`infer_kind`:

    - integer casts are applied only to columns without missing values whose
      values are within ``tol`` of an integer; other columns keep their dtype;
    - proportions within ``tol`` outside [0, 1] (floating-point noise such as
      ``-6e-16``) are clipped to [0, 1]; values further away are left unchanged.
    """
    spec = default_feature_spec() if spec is None else spec
    out = df.copy()
    for col, feature in spec.items():
        if col not in out.columns:
            continue
        target = RECOMMENDED_DTYPE[feature.kind]
        series = out[col]
        if target == "category":
            out[col] = series.astype("category")
        elif target == "float64":
            series = series.astype("float64")
            if feature.kind == PROPORTION:
                noise = series.between(-tol, 1 + tol) & ~series.between(0, 1)
                series = series.where(~noise, series.clip(0, 1))
            out[col] = series
        elif series.notna().all() and _is_integer_valued(series, tol):
            out[col] = np.round(series).astype(target)
    return out
