"""sklearn preprocessor for linear and tree models.

Learns medians, means and standard deviations, so fit it on training rows only
(inside a ``Pipeline`` this happens per CV fold).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from eda.feature_spec import (
    BINARY,
    CONTINUOUS,
    COUNT,
    NOMINAL,
    PROPORTION,
    FeatureSpec,
)
from preprocessing.config import PreprocessingConfig

LINEAR = "linear"
TREE = "tree"
MODEL_FAMILIES = frozenset({LINEAR, TREE})

NUMERIC_KINDS = frozenset({CONTINUOUS, COUNT, PROPORTION})
LOG1P_KINDS = frozenset({CONTINUOUS, COUNT})
SUPPORTED_KINDS = NUMERIC_KINDS | {BINARY, NOMINAL}


class CategoryLevels(TransformerMixin, BaseEstimator):
    """Cast nominal columns to ``category`` with fixed, documented levels.

    Categories inferred from the data would give the same level different
    codes in two datasets that lack different levels; fixing them keeps the
    codes stable. Values outside ``levels`` become NaN.

    Args:
        levels: Column name -> its documented levels.
    """

    def __init__(self, levels: dict[str, tuple[str, ...]] | None = None):
        self.levels = levels

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        return self

    def transform(self, X):
        out = {}
        for col in X.columns:
            levels = list(self.levels[col])
            values = X[col].astype("string")
            known = values.where(values.isin(levels))
            out[col] = pd.Categorical(known, categories=levels)
        return pd.DataFrame(out, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_in_, dtype=object)


def feature_columns(
    columns: Iterable[str], cfg: PreprocessingConfig, target: str
) -> list[str]:
    """Columns of the cleaned data used as model features, in their order.

    Leaves out the target and the columns in ``features.exclude``.
    """
    skip = {target, *cfg.features.exclude}
    return [col for col in columns if col not in skip]


def _group_columns(
    spec: dict[str, FeatureSpec], columns: Sequence[str], log1p: Iterable[str]
) -> dict[str, list[str]]:
    unknown = [col for col in columns if col not in spec]
    if unknown:
        raise ValueError(f"columns without a feature specification: {unknown}")
    unsupported = {
        col: spec[col].kind for col in columns if spec[col].kind not in SUPPORTED_KINDS
    }
    if unsupported:
        raise ValueError(
            f"columns of a kind the preprocessor cannot handle: {unsupported}"
        )
    log1p = set(log1p)
    not_in_spec = sorted(log1p - set(spec))
    if not_in_spec:
        raise ValueError(f"log1p names features not in the spec: {not_in_spec}")
    bad_log = sorted(col for col in log1p if spec[col].kind not in LOG1P_KINDS)
    if bad_log:
        raise ValueError(f"log1p is only for continuous and count features: {bad_log}")
    kind = {col: spec[col].kind for col in columns}
    return {
        "log_numeric": [c for c in columns if kind[c] in NUMERIC_KINDS and c in log1p],
        "numeric": [c for c in columns if kind[c] in NUMERIC_KINDS and c not in log1p],
        "binary": [c for c in columns if kind[c] == BINARY],
        "nominal": [c for c in columns if kind[c] == NOMINAL],
    }


def _linear_steps(groups: dict[str, list[str]], spec: dict[str, FeatureSpec]):
    def impute_and_scale():
        return [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]

    levels = [list(spec[col].levels) for col in groups["nominal"]]
    return {
        "log_numeric": Pipeline(
            [
                (
                    "log1p",
                    FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                ),
                *impute_and_scale(),
            ]
        ),
        "numeric": Pipeline(impute_and_scale()),
        "binary": SimpleImputer(strategy="most_frequent", add_indicator=True),
        "nominal": Pipeline(
            [
                (
                    "levels",
                    CategoryLevels({c: spec[c].levels for c in groups["nominal"]}),
                ),
                (
                    "one_hot",
                    OneHotEncoder(
                        categories=levels,
                        drop="if_binary",
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                ),
            ]
        ),
    }


def _tree_steps(groups: dict[str, list[str]], spec: dict[str, FeatureSpec]):
    return {
        "log_numeric": "passthrough",
        "numeric": "passthrough",
        "binary": "passthrough",
        "nominal": CategoryLevels({c: spec[c].levels for c in groups["nominal"]}),
    }


def build_preprocessor(
    spec: dict[str, FeatureSpec],
    columns: Sequence[str],
    model_family: str,
    log1p: Iterable[str] = (),
) -> ColumnTransformer:
    """Build the unfitted preprocessor for the given model family.

    ``linear``: per numeric feature ``log1p`` (if listed), median imputation
    with a missing indicator, and standardisation; binary features imputed with
    the most frequent value; nominal features one-hot encoded on their
    documented levels (unknown levels give all zeros).

    The one-hot encoding keeps every level of a nominal feature with three or
    more levels (only two-level features drop one). Together with an intercept
    these columns are collinear. This is fine for a regularised model such as
    sklearn's default ``LogisticRegression``; for an unpenalised fit
    (``penalty=None``, statsmodels) or to read coefficients as odds ratios
    against a reference level, use ``drop="first"`` instead.

    ``tree``: numeric and binary features pass through with their NaN, which
    tree models handle natively; nominal features become ``category`` with
    the documented levels (unknown levels become NaN). No missing indicators.

    The output is a pandas DataFrame with readable feature names.

    Args:
        spec: Feature specification after cleaning
            (:func:`preprocessing.cleaned_feature_spec`).
        columns: Feature columns of the cleaned data
            (:func:`feature_columns`); each must be in ``spec``.
        model_family: ``linear`` or ``tree``.
        log1p: Features to log-transform in the linear family; names absent
            from ``columns`` are skipped, so a feature can be dropped for an
            ablation without editing the list.

    Raises:
        ValueError: If the model family is unknown, a column has no
            specification or a kind the preprocessor cannot handle, or
            ``log1p`` names a feature that is not in ``spec`` or not
            continuous or count.
    """
    if model_family not in MODEL_FAMILIES:
        raise ValueError(
            f"unknown model family {model_family!r}; expected {sorted(MODEL_FAMILIES)}"
        )
    groups = _group_columns(spec, columns, log1p)
    steps = (_linear_steps if model_family == LINEAR else _tree_steps)(groups, spec)
    transformer = ColumnTransformer(
        [(name, steps[name], cols) for name, cols in groups.items() if cols],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return transformer.set_output(transform="pandas")
