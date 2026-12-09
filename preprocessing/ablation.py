"""Ablation of the preprocessing decisions in repeated cross-validation.

Every variant changes one decision of the baseline configuration: it drops
cleaning rules, drops features, replaces features by their missing indicator,
or turns off ``log1p``. All variants are scored on the same folds, so their
differences to the baseline are paired. The folds share training rows, so the
paired differences are tested with the corrected resampled t-test of Nadeau
and Bengio (2003) rather than a plain t-test, which would be overconfident.

Run it on the design rows only (:func:`preprocessing.design_rows`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from eda.feature_spec import BINARY, FeatureSpec
from preprocessing.cleaning import clean, cleaned_feature_spec
from preprocessing.config import PreprocessingConfig, Variant
from preprocessing.pipeline import build_preprocessor, feature_columns

METRICS = {"roc_auc": "roc_auc", "pr_auc": "average_precision"}
MISSING_SUFFIX = "_missing"


BASELINE = Variant("baseline", "configuration as in config/preprocessing.yaml")


@dataclass(frozen=True)
class PreparedData:
    X: pd.DataFrame
    y: pd.Series
    spec: dict[str, FeatureSpec]
    columns: list[str]
    log1p: tuple[str, ...]


def prepare_variant(
    raw: pd.DataFrame,
    cfg: PreprocessingConfig,
    spec: dict[str, FeatureSpec],
    target: str,
    variant: Variant,
) -> PreparedData:
    """Clean ``raw`` and select the features as the variant prescribes.

    Raises:
        ValueError: If the variant names a cleaning rule or feature that does
            not exist.
    """
    rule_names = {rule.name for rule in cfg.cleaning.rules}
    unknown_rules = sorted(set(variant.drop_rules) - rule_names)
    if unknown_rules:
        raise ValueError(f"variant {variant.name}: unknown rules {unknown_rules}")
    rules = tuple(r for r in cfg.cleaning.rules if r.name not in variant.drop_rules)
    variant_cfg = replace(cfg, cleaning=replace(cfg.cleaning, rules=rules))

    df, _ = clean(raw, variant_cfg, spec)
    model_spec = cleaned_feature_spec(spec, variant_cfg, target)
    columns = feature_columns(df.columns, variant_cfg, target)
    unknown = sorted(set(variant.drop_features + variant.indicator_only) - set(columns))
    if unknown:
        raise ValueError(f"variant {variant.name}: unknown features {unknown}")

    for name in variant.indicator_only:
        indicator = name + MISSING_SUFFIX
        df[indicator] = df[name].isna().astype("int8")
        model_spec[indicator] = replace(
            model_spec[name], kind=BINARY, note=f"{name} is missing", bounds=None
        )
        columns.append(indicator)
    removed = set(variant.drop_features) | set(variant.indicator_only)
    columns = [col for col in columns if col not in removed]
    return PreparedData(
        X=df[columns],
        y=df[target],
        spec=model_spec,
        columns=columns,
        log1p=cfg.log1p if variant.log1p else (),
    )


def run_ablation(
    raw: pd.DataFrame,
    cfg: PreprocessingConfig,
    spec: dict[str, FeatureSpec],
    target: str,
    rows: np.ndarray,
    variants: Sequence[Variant],
    estimators: Mapping[str, BaseEstimator],
    n_splits: int = 5,
    n_repeats: int = 5,
    random_state: int = 0,
) -> pd.DataFrame:
    """Score every variant and model family on the same repeated CV folds.

    Cleaning runs on all of ``raw`` (it is row-wise), then only ``rows`` are
    used; the preprocessor is fitted anew in every fold.

    Args:
        raw: Raw dataset.
        cfg: Baseline preprocessing settings.
        spec: Raw feature specification.
        target: Target column.
        rows: Positions of the design rows.
        variants: Variants to score; include :data:`BASELINE`.
        estimators: Model family -> unfitted estimator.
        n_splits, n_repeats, random_state: Settings of the
            ``RepeatedStratifiedKFold``.

    Returns:
        One row per variant, family and fold with ``roc_auc`` and ``pr_auc``.
    """
    cv = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
    )
    results = []
    for variant in variants:
        data = prepare_variant(raw, cfg, spec, target, variant)
        X, y = data.X.iloc[rows], data.y.iloc[rows]
        for family in variant.families:
            model = Pipeline(
                [
                    (
                        "preprocess",
                        build_preprocessor(data.spec, data.columns, family, data.log1p),
                    ),
                    ("model", clone(estimators[family])),
                ]
            )
            scores = cross_validate(model, X, y, cv=cv, scoring=METRICS)
            n_folds = len(scores["test_roc_auc"])
            results.append(
                pd.DataFrame(
                    {
                        "variant": variant.name,
                        "family": family,
                        "fold": np.arange(n_folds),
                        **{m: scores[f"test_{m}"] for m in METRICS},
                    }
                )
            )
    return pd.concat(results, ignore_index=True)


def corrected_paired_ttest(
    differences: np.ndarray, test_fraction: float, ci_level: float = 0.95
) -> dict[str, float]:
    """Corrected resampled t-test of Nadeau and Bengio (2003).

    The variance of the mean difference is inflated by ``n_test / n_train``
    to account for the overlap of the training sets between folds.

    Args:
        differences: Paired per-fold differences of a score.
        test_fraction: Share of the rows in each test fold (``1 / n_splits``).
        ci_level: Confidence level of the interval.

    Returns:
        Mean difference, corrected standard error, interval bounds and the
        two-sided p-value.
    """
    d = np.asarray(differences, dtype=float)
    k = d.size
    mean = d.mean()
    ratio = test_fraction / (1 - test_fraction)
    se = np.sqrt((1 / k + ratio) * d.var(ddof=1))
    if se == 0:
        p = 1.0 if mean == 0 else 0.0
        return {
            "mean_diff": mean,
            "se": 0.0,
            "ci_low": mean,
            "ci_high": mean,
            "p_value": p,
        }
    t_crit = stats.t.ppf(1 - (1 - ci_level) / 2, df=k - 1)
    p = 2 * stats.t.sf(abs(mean / se), df=k - 1)
    return {
        "mean_diff": mean,
        "se": se,
        "ci_low": mean - t_crit * se,
        "ci_high": mean + t_crit * se,
        "p_value": p,
    }


def compare_to_baseline(
    results: pd.DataFrame,
    n_splits: int,
    metric: str = "roc_auc",
    baseline: str = BASELINE.name,
    ci_level: float = 0.95,
) -> pd.DataFrame:
    """Paired difference of every variant to the baseline, per model family.

    ``better`` is True only when the interval of the difference lies above 0.

    Returns:
        One row per variant and family with the mean score, the mean paired
        difference to the baseline, its interval and p-value.
    """
    rows = []
    for (variant, family), group in results.groupby(["variant", "family"], sort=False):
        base = results[(results["variant"] == baseline) & (results["family"] == family)]
        scores = group.set_index("fold")[metric]
        row = {"variant": variant, "family": family, metric: scores.mean()}
        if variant != baseline:
            diff = scores - base.set_index("fold")[metric].reindex(scores.index)
            row |= corrected_paired_ttest(diff.to_numpy(), 1 / n_splits, ci_level)
        rows.append(row)
    report = pd.DataFrame(rows).set_index(["variant", "family"])
    if "ci_low" in report:
        report["better"] = report["ci_low"] > 0
        report["worse"] = report["ci_high"] < 0
    return report
