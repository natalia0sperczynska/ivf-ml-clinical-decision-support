import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from eda import FeatureSpec
from preprocessing import CleaningRule, load_preprocessing_config
from preprocessing.ablation import (
    BASELINE,
    compare_to_baseline,
    corrected_paired_ttest,
    prepare_variant,
    run_ablation,
)
from preprocessing.config import (
    CleaningConfig,
    FeatureChanges,
    PreprocessingConfig,
    Variant,
)

SPEC = {
    "outcome": FeatureSpec("target", "t", "binary"),
    "dose": FeatureSpec("clinical", "g", "continuous", zero="missing"),
    "scan": FeatureSpec("clinical", "u", "count", zero="valid", timing="pre_treatment"),
    "noise": FeatureSpec("clinical", "g", "continuous"),
}
RULE = CleaningRule("tiny dose", "dose > 0 and dose < 10", "to_nan", "dose")


def _config(log1p=("dose",)):
    return PreprocessingConfig(
        reference_splits=None,
        ablation_split="0.6",
        cleaning=CleaningConfig(rules=(RULE,)),
        features=FeatureChanges(),
        log1p=log1p,
    )


@pytest.fixture
def raw():
    rng = np.random.default_rng(0)
    n = 200
    dose = rng.uniform(50, 300, n)
    dose[:5] = 5.0
    scan = rng.poisson(5, n).astype(float)
    scan[::3] = np.nan
    outcome = (dose + rng.normal(0, 60, n) > 175).astype(int)
    return pd.DataFrame(
        {"outcome": outcome, "dose": dose, "scan": scan, "noise": rng.normal(size=n)}
    )


def test_baseline_keeps_every_feature_and_rule(raw):
    data = prepare_variant(raw, _config(), SPEC, "outcome", BASELINE)
    assert data.columns == ["dose", "scan", "noise"]
    assert data.X["dose"].isna().sum() == 5
    assert data.log1p == ("dose",)


def test_variant_drops_rules_features_and_log1p(raw):
    variant = Variant(
        "v", drop_rules=("tiny dose",), drop_features=("noise",), log1p=False
    )
    data = prepare_variant(raw, _config(), SPEC, "outcome", variant)
    assert data.columns == ["dose", "scan"]
    assert data.X["dose"].isna().sum() == 0
    assert data.log1p == ()


def test_indicator_only_replaces_feature_by_its_missingness(raw):
    variant = Variant("v", indicator_only=("scan",))
    data = prepare_variant(raw, _config(), SPEC, "outcome", variant)
    assert "scan" not in data.columns
    assert data.X["scan_missing"].tolist() == raw["scan"].isna().astype(int).tolist()
    assert data.spec["scan_missing"].kind == "binary"
    assert data.spec["scan_missing"].timing == "pre_treatment"


@pytest.mark.parametrize(
    "variant, message",
    [
        (Variant("v", drop_rules=("typo",)), "unknown rules"),
        (Variant("v", drop_features=("typo",)), "unknown features"),
        (Variant("v", indicator_only=("typo",)), "unknown features"),
    ],
)
def test_variant_with_unknown_names_is_rejected(raw, variant, message):
    with pytest.raises(ValueError, match=message):
        prepare_variant(raw, _config(), SPEC, "outcome", variant)


def test_run_ablation_scores_variants_on_the_same_folds(raw):
    variants = [
        BASELINE,
        Variant("no_dose", drop_features=("dose",), families=("linear",)),
    ]
    estimators = {
        "linear": LogisticRegression(max_iter=1000),
        "tree": DummyClassifier(strategy="prior"),
    }
    rows = np.arange(len(raw))
    results = run_ablation(
        raw, _config(), SPEC, "outcome", rows, variants, estimators, 3, 2, 0
    )
    counts = results.groupby(["variant", "family"]).size()
    assert counts.to_dict() == {
        ("baseline", "linear"): 6,
        ("baseline", "tree"): 6,
        ("no_dose", "linear"): 6,
    }
    tree = results[results["family"] == "tree"]
    assert np.allclose(tree["roc_auc"], 0.5)

    report = compare_to_baseline(results, n_splits=3)
    assert report.loc[("no_dose", "linear"), "worse"]
    assert np.isnan(report.loc[("baseline", "linear"), "mean_diff"])


def test_corrected_ttest_is_wider_than_the_plain_one():
    rng = np.random.default_rng(0)
    diffs = rng.normal(0.01, 0.01, 25)
    result = corrected_paired_ttest(diffs, test_fraction=0.2)
    plain_se = diffs.std(ddof=1) / np.sqrt(diffs.size)
    assert result["mean_diff"] == pytest.approx(diffs.mean())
    assert result["se"] == pytest.approx(np.sqrt(1 / 25 + 0.25) * diffs.std(ddof=1))
    assert result["se"] > plain_se
    assert result["ci_low"] < result["mean_diff"] < result["ci_high"]
    assert 0 <= result["p_value"] <= 1


def test_corrected_ttest_handles_identical_scores():
    result = corrected_paired_ttest(np.zeros(10), test_fraction=0.2)
    assert result["mean_diff"] == 0
    assert result["p_value"] == 1.0


def test_default_ablation_variants_name_existing_rules_and_features():
    cfg = load_preprocessing_config()
    rule_names = {rule.name for rule in cfg.cleaning.rules}
    assert cfg.ablation.variants
    for variant in cfg.ablation.variants:
        assert set(variant.drop_rules) <= rule_names, variant.name
        assert set(variant.families) <= {"linear", "tree"}, variant.name
