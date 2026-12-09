"""Row-wise cleaning driven by ``config/preprocessing.yaml``.

The cleaning learns nothing from the data, so it may run on the whole dataset
before the train/test split. Steps:

1. cast every column to its semantic dtype (proportion noise clipped to [0, 1]);
2. compute the mask of every rule on that data, before any change, so the
   result does not depend on the order of the rules;
3. set the targeted values to NaN;
4. apply the recodings and split the transfer type into counts;
5. drop the columns the derived counts replace.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

import numpy as np
import pandas as pd

from eda.feature_spec import ZERO_MISSING, FeatureSpec, default_feature_spec
from eda.feature_types import cast_to_semantic_dtypes
from preprocessing.config import (
    TO_NAN,
    CleaningRule,
    PreprocessingConfig,
    TransferTypeSplit,
)

REPORT_COLUMNS = ["rule", "action", "column", "when", "n_rows", "pct_rows"]


def zero_missing_rules(
    spec: dict[str, FeatureSpec], columns: Iterable[str]
) -> list[CleaningRule]:
    """One ``to_nan`` rule per column whose zero means missing in ``spec``."""
    present = set(columns)
    return [
        CleaningRule(f"zero means missing: {col}", f"`{col}` == 0", TO_NAN, col)
        for col, feature in spec.items()
        if feature.zero == ZERO_MISSING and col in present
    ]


def _rule_mask(df: pd.DataFrame, rule: CleaningRule) -> pd.Series:
    mask = df.eval(rule.when)
    if not isinstance(mask, pd.Series) or not pd.api.types.is_bool_dtype(mask):
        raise ValueError(f"rule {rule.name!r} is not a boolean row mask: {rule.when}")
    return mask


def _recode(df: pd.DataFrame, recode: dict[str, dict]) -> pd.DataFrame:
    for col, mapping in recode.items():
        values = df[col]
        unmapped = sorted(set(values.dropna()) - set(mapping))
        if unmapped:
            raise ValueError(f"recode {col}: no mapping for values {unmapped}")
        df[col] = values.map(mapping)
    return df


def _split_transfer_type(df: pd.DataFrame, split: TransferTypeSplit) -> pd.DataFrame:
    types = df[split.column].astype(str)
    unknown = sorted(set(types) - set(split.levels))
    if unknown:
        raise ValueError(f"{split.column}: no counts for levels {unknown}")
    for i, output in enumerate(split.outputs):
        counts = {level: values[i] for level, values in split.levels.items()}
        df[output] = types.map(counts).astype("int64")
    if split.count_column is not None:
        total = df[list(split.outputs)].sum(axis=1)
        mismatch = int((total != df[split.count_column]).sum())
        if mismatch:
            raise ValueError(
                f"{split.column} disagrees with {split.count_column} in {mismatch} rows"
            )
    return df


def clean(
    df: pd.DataFrame,
    cfg: PreprocessingConfig,
    spec: dict[str, FeatureSpec] | None = None,
    tol: float = 1e-9,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean the dataset as configured in ``cfg.cleaning``.

    Every column targeted by a ``to_nan`` rule becomes ``float64``, whether or
    not any value changes, so the dtypes do not depend on the rows given.

    Args:
        df: Raw dataset, as loaded by :func:`eda.load_dataset`.
        cfg: Preprocessing settings.
        spec: Feature specification; defaults to ``config/features.yaml``.
        tol: Tolerance for the dtype cast (see :func:`eda.cast_to_semantic_dtypes`).

    Returns:
        The cleaned copy of ``df`` and a report with one row per rule: its
        action, target column, expression and the number and share of rows
        it matched.

    Raises:
        ValueError: If a rule is not a boolean mask, a value has no recoding,
            a transfer type has no counts, or the counts disagree with the
            number of embryos transferred.
    """
    spec = default_feature_spec() if spec is None else spec
    settings = cfg.cleaning
    out = cast_to_semantic_dtypes(df, spec, tol)

    rules = list(settings.rules)
    if settings.zero_missing_to_nan:
        rules = zero_missing_rules(spec, out.columns) + rules
    masks = {rule.name: _rule_mask(out, rule) for rule in rules}

    for rule in rules:
        if rule.action == TO_NAN:
            out[rule.column] = out[rule.column].astype("float64")
    for rule in rules:
        if rule.action == TO_NAN:
            out.loc[masks[rule.name], rule.column] = np.nan

    out = _recode(out, settings.recode)
    if settings.transfer_type is not None:
        out = _split_transfer_type(out, settings.transfer_type)
    out = out.drop(columns=list(cfg.features.drop_after_cleaning))

    report = pd.DataFrame(
        [
            {
                "rule": rule.name,
                "action": rule.action,
                "column": rule.column,
                "when": rule.when,
                "n_rows": int(masks[rule.name].sum()),
                "pct_rows": 100 * masks[rule.name].mean() if len(out) else 0.0,
            }
            for rule in rules
        ],
        columns=REPORT_COLUMNS,
    ).set_index("rule")
    return out, report


def cleaned_feature_spec(
    spec: dict[str, FeatureSpec], cfg: PreprocessingConfig, target: str
) -> dict[str, FeatureSpec]:
    """Specification of the model features after :func:`clean`.

    Starts from ``spec`` (the raw data, as read by the EDA), removes the target,
    the excluded and the dropped columns, applies the kind overrides and adds
    the derived features.

    Raises:
        ValueError: If a column named in ``cfg.features`` is not in ``spec``,
            or a derived feature has the name of an existing one.
    """
    changes = cfg.features
    named = {*changes.exclude, *changes.drop_after_cleaning, *changes.kind_overrides}
    unknown = sorted(named - set(spec))
    if unknown:
        raise ValueError(f"features config names columns not in the spec: {unknown}")
    clashes = sorted(set(changes.derived) & set(spec))
    if clashes:
        raise ValueError(f"derived features already in the spec: {clashes}")
    removed = {target, *changes.exclude, *changes.drop_after_cleaning}
    out = {
        name: replace(feature, kind=changes.kind_overrides.get(name, feature.kind))
        for name, feature in spec.items()
        if name not in removed
    }
    return out | changes.derived
