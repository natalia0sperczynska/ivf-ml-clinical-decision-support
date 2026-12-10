"""Tests for the evaluation metrics.

Each test uses a case whose correct value is known in advance. The metrics in
this module produce the reported results, where an error is plausible-looking
rather than obviously wrong: a sign error in net benefit or a misfitted
calibration slope would not be caught by inspection.
"""

from __future__ import annotations

import numpy as np
import pytest

from ivf import evaluation as ev

RNG = np.random.default_rng(0)

@pytest.fixture
def perfect():
    """A predictor that is right about everyone, with full confidence."""
    y = np.array([0, 0, 0, 1, 1, 1])
    return y, y.astype(float)


@pytest.fixture
def calibrated():
    """Probabilities that are honest by construction.

    For each of several probabilities, exactly that share of the patients in
    the group has the outcome: 1,000 patients at 0.2 of whom 200 succeed, and
    so on. Any calibration measure must call this well calibrated.
    """
    y, p = [], []
    for prob in (0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        n = 1000
        n_pos = round(prob * n)
        y.extend([1] * n_pos + [0] * (n - n_pos))
        p.extend([prob] * n)
    return np.array(y), np.array(p)

def test_auc_is_one_for_a_perfect_ranking(perfect):
    y, p = perfect
    assert ev.auc(y, p) == pytest.approx(1.0)


def test_auc_is_half_for_a_constant_prediction():
    y = np.array([0, 1] * 50)
    assert ev.auc(y, np.full(100, 0.5)) == pytest.approx(0.5)


def test_auc_ignores_monotonic_rescaling():
    """AUC depends only on the order, so halving every probability cannot
    change it. This is why a model can have a good AUC and dishonest
    probabilities, which is the premise of this project."""
    y = RNG.binomial(1, 0.34, 500)
    p = RNG.uniform(0, 1, 500)
    assert ev.auc(y, p) == pytest.approx(ev.auc(y, p / 2))

def test_brier_is_zero_for_a_perfect_predictor(perfect):
    y, p = perfect
    assert ev.brier(y, p) == pytest.approx(0.0)


def test_brier_of_the_base_rate_equals_its_variance():
    """Predicting the prevalence for everyone gives mean((p - y)**2), which
    for a constant p equals p(1 - p). This is the floor a model must beat."""
    y = np.array([1] * 344 + [0] * 656)
    assert ev.brier(y, np.full(1000, 0.344)) == pytest.approx(0.344 * 0.656, abs=1e-6)


def test_calibration_slope_is_one_when_calibrated(calibrated):
    y, p = calibrated
    result = ev.calibration_slope_intercept(y, p)
    assert result["slope"] == pytest.approx(1.0, abs=0.1)
    assert result["intercept"] == pytest.approx(0.0, abs=0.1)


def test_overconfident_predictions_give_a_slope_below_one(calibrated):
    """Pushing probabilities toward 0 and 1 without changing the outcomes is
    overconfidence, and must show up as a slope below 1."""
    y, p = calibrated
    extreme = np.clip(0.5 + (p - 0.5) * 2.5, 0.01, 0.99)
    assert ev.calibration_slope_intercept(y, extreme)["slope"] < 0.8


def test_calibration_table_bins_sum_to_the_sample(calibrated):
    y, p = calibrated
    table = ev.calibration_table(y, p, n_bins=5)
    assert table["n"].sum() == len(y)
    assert (table["observed"].between(0, 1)).all()

def test_net_benefit_of_treating_nobody_is_zero():
    """A threshold above every prediction means nobody is treated: no true
    and no false positives, so no net benefit either way."""
    y = RNG.binomial(1, 0.34, 200)
    p = RNG.uniform(0, 0.5, 200)
    assert ev.net_benefit(y, p, 0.99) == pytest.approx(0.0)


def test_net_benefit_at_a_low_threshold_approaches_prevalence():
    """Treating everyone at a threshold near zero gives a net benefit close to
    the prevalence, because false positives are weighted almost nothing."""
    y = np.array([1] * 34 + [0] * 66)
    p = np.full(100, 0.5)
    assert ev.net_benefit(y, p, 0.001) == pytest.approx(0.34, abs=0.01)


def test_decision_curve_treat_none_is_always_zero():
    y = RNG.binomial(1, 0.34, 300)
    p = RNG.uniform(0, 1, 300)
    curve = ev.decision_curve(y, p)
    assert (curve["treat_none"] == 0).all()


def test_perfect_model_beats_treat_all_everywhere():
    """A model that is always right has a net benefit at least as good as
    treating everyone, at every threshold."""
    y = np.array([0] * 60 + [1] * 40)
    curve = ev.decision_curve(y, y.astype(float))
    assert (curve["model"] >= curve["treat_all"] - 1e-9).all()

def test_metrics_at_threshold_on_a_known_confusion_matrix():
    """Four patients, one of each cell of the confusion matrix at a 0.5
    cutoff: TP, FP, TN, FN. Every metric then has a hand-checkable value."""
    y = np.array([1, 0, 0, 1])
    p = np.array([0.9, 0.8, 0.2, 0.1])
    out = ev.metrics_at_threshold(y, p, 0.5)
    assert out["accuracy"] == pytest.approx(0.5)
    assert out["sensitivity"] == pytest.approx(0.5)
    assert out["specificity"] == pytest.approx(0.5)
    assert out["ppv"] == pytest.approx(0.5)


def test_youden_threshold_separates_a_separable_sample():
    """When the classes do not overlap, the best cutoff must fall between
    them and give perfect accuracy."""
    y = np.array([0] * 50 + [1] * 50)
    p = np.concatenate([np.full(50, 0.2), np.full(50, 0.8)])
    threshold = ev.youden_threshold(y, p)
    assert 0.2 < threshold <= 0.8
    assert ev.metrics_at_threshold(y, p, threshold)["accuracy"] == pytest.approx(1.0)


def test_threshold_optimism_rows_are_consistent():
    """The optimism row must be the difference of the two rows above it, and
    the test-selected threshold must maximise Youden's J on the test set."""
    y_val = RNG.binomial(1, 0.34, 400)
    p_val = np.clip(y_val * 0.25 + RNG.normal(0.35, 0.15, 400), 0.01, 0.99)
    y_test = RNG.binomial(1, 0.34, 400)
    p_test = np.clip(y_test * 0.25 + RNG.normal(0.35, 0.15, 400), 0.01, 0.99)

    table = ev.threshold_optimism(y_val, p_val, y_test, p_test)
    assert list(table.index) == ["validation_selected", "test_selected", "optimism"]
    difference = table.loc["test_selected"] - table.loc["validation_selected"]
    assert np.allclose(table.loc["optimism"], difference)


def test_test_selected_threshold_maximises_youden_on_test():
    """The point of the optimism measurement: a cutoff chosen on the test set
    is by construction the best one for that set, so sensitivity plus
    specificity cannot be beaten by the honest cutoff."""
    y_val = RNG.binomial(1, 0.34, 500)
    p_val = RNG.uniform(0, 1, 500)
    y_test = RNG.binomial(1, 0.34, 500)
    p_test = np.clip(y_test * 0.3 + RNG.normal(0.35, 0.2, 500), 0.01, 0.99)

    table = ev.threshold_optimism(y_val, p_val, y_test, p_test)
    honest = table.loc["validation_selected"]
    optimistic = table.loc["test_selected"]
    j_honest = honest["sensitivity"] + honest["specificity"]
    j_optimistic = optimistic["sensitivity"] + optimistic["specificity"]
    assert j_optimistic >= j_honest - 1e-9

def test_subgroup_metrics_cover_every_row():
    y = RNG.binomial(1, 0.34, 300)
    p = RNG.uniform(0, 1, 300)
    groups = RNG.choice(["a", "b", "c"], 300)
    report = ev.subgroup_metrics(y, p, groups)
    assert report["n"].sum() == 300
    assert set(report["group"]) == {"a", "b", "c"}


def test_subgroup_auc_is_nan_for_a_single_class_group():
    """Ranking is undefined when a group has only one outcome, so the AUC
    must be NaN rather than a misleading number."""
    y = np.array([1, 1, 1, 0, 1, 0])
    p = np.array([0.6, 0.7, 0.8, 0.2, 0.9, 0.3])
    groups = np.array(["a", "a", "a", "b", "b", "b"])
    report = ev.subgroup_metrics(y, p, groups).set_index("group")
    assert np.isnan(report.loc["a", "auc"])
    assert not np.isnan(report.loc["b", "auc"])


def test_bootstrap_interval_contains_the_estimate():
    y = RNG.binomial(1, 0.34, 400)
    p = np.clip(y * 0.25 + RNG.normal(0.35, 0.15, 400), 0.01, 0.99)
    result = ev.bootstrap_ci(y, p, ev.auc, n_resamples=200)
    assert result["ci_low"] <= result["estimate"] <= result["ci_high"]
    assert result["se"] > 0


def test_bootstrap_is_reproducible():
    """A fixed seed must give the same interval twice, or results in the
    report could not be reproduced."""
    y = RNG.binomial(1, 0.34, 200)
    p = RNG.uniform(0, 1, 200)
    first = ev.bootstrap_ci(y, p, ev.auc, n_resamples=100, random_state=7)
    second = ev.bootstrap_ci(y, p, ev.auc, n_resamples=100, random_state=7)
    assert first == second


def test_paired_difference_of_a_model_with_itself_is_zero():
    y = RNG.binomial(1, 0.34, 300)
    p = RNG.uniform(0, 1, 300)
    result = ev.paired_bootstrap_difference(y, p, p, n_resamples=100)
    assert result["difference"] == pytest.approx(0.0)
    assert not result["differs"]


def test_paired_difference_detects_a_clearly_better_model():
    y = RNG.binomial(1, 0.4, 600)
    good = np.clip(y * 0.6 + RNG.normal(0.2, 0.1, 600), 0.01, 0.99)
    useless = RNG.uniform(0, 1, 600)
    result = ev.paired_bootstrap_difference(y, good, useless, n_resamples=300)
    assert result["difference"] > 0
    assert result["differs"]
