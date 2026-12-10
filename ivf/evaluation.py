"""Evaluation: discrimination, calibration, clinical usefulness, fairness.

Four properties are assessed: discrimination (ROC-AUC), calibration (Brier
score, calibration curve, calibration slope and intercept), clinical
usefulness (decision curve analysis) and stability across subgroups.

A fifth is methodological: the classification threshold is selected on a
validation set rather than on the test set, and the difference between the two
procedures is reported. Wu et al. (2025) select it on the test set, which
inflates every threshold-dependent metric.

Every function takes plain arrays ``(y_true, y_prob)``, so the module does not
depend on how the probabilities were produced.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

EPS = 1e-6  # keeps logit() finite when a probability is exactly 0 or 1

def auc(y_true, y_prob) -> float:
    """Area under the ROC curve.

    The probability that a randomly chosen success is ranked above a randomly
    chosen failure. 0.5 is a coin flip. It is threshold-free, so it says
    nothing about whether the probabilities themselves are honest -- which is
    exactly the gap this project addresses.
    """
    return float(roc_auc_score(y_true, y_prob))

def brier(y_true, y_prob) -> float:
    """Mean squared error of the probabilities: mean((p - y)**2).

    0 is perfect, lower is better. Predicting the base rate for everyone
    (0.344 here) scores about 0.226, so that is the floor to beat: a model
    that cannot is adding nothing.
    """
    return float(brier_score_loss(y_true, y_prob))


def _logit(p: np.ndarray) -> np.ndarray:
    """log(p / (1 - p)), clipped so 0 and 1 do not produce infinities."""
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def calibration_slope_intercept(y_true, y_prob) -> dict[str, float]:
    """Fit y_true ~ logit(y_prob) and return the slope and intercept.

    This is the standard numeric summary of a calibration curve:

    - slope 1.0, intercept 0.0  -> perfectly calibrated
    - slope < 1                 -> predictions too extreme (overconfident):
                                   high ones too high, low ones too low
    - slope > 1                 -> predictions too timid (underconfident)
    - intercept < 0             -> systematically over-predicting the outcome
    - intercept > 0             -> systematically under-predicting it

    How it works in code: logit() puts the probabilities on an unbounded
    scale, then a logistic regression with that single column as its only
    feature is fitted against the true outcomes. The fitted coefficient is the
    slope; the fitted intercept is the intercept. Setting C to a very large
    number effectively turns off regularisation, which would otherwise shrink
    the slope toward zero and make a calibrated model look miscalibrated.
    """
    x = _logit(y_prob).reshape(-1, 1)
    # Regularisation is switched off so the fit is not shrunk toward zero,
    # which would make a calibrated model look miscalibrated. scikit-learn
    # renamed the parameter in 1.10: alpha = 1 / C, with C deprecated.
    try:
        model = LogisticRegression(alpha=1e-9, solver="lbfgs", max_iter=1000)
    except TypeError:  # scikit-learn < 1.10
        model = LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000)
    model.fit(x, np.asarray(y_true, dtype=int))
    return {
        "slope": float(model.coef_[0][0]),
        "intercept": float(model.intercept_[0]),
    }


def calibration_table(y_true, y_prob, n_bins: int = 10) -> pd.DataFrame:
    """Observed vs predicted event rate, by bin of predicted probability.

    strategy="quantile" puts an equal number of patients in each bin rather
    than cutting the 0-1 range into equal widths. With few patients above 60%
    predicted probability, equal-width bins would leave the top bins nearly
    empty and the curve would jump around meaninglessly.

    The returned frame is what the calibration plot is drawn from: perfect
    calibration is observed == predicted, i.e. points on the diagonal.
    """
    observed, predicted = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy="quantile"
    )
    # Recover how many patients fell in each bin, for the plot's point sizes.
    edges = np.quantile(y_prob, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    counts = pd.cut(pd.Series(y_prob), bins=edges, duplicates="drop").value_counts(
        sort=False
    )
    return pd.DataFrame(
        {
            "predicted": predicted,
            "observed": observed,
            "n": counts.to_numpy()[: len(predicted)],
        }
    )


def calibration_report(y_true, y_prob, n_bins: int = 10) -> dict:
    """Everything calibration-related in one call."""
    return {
        "brier": brier(y_true, y_prob),
        **calibration_slope_intercept(y_true, y_prob),
        "table": calibration_table(y_true, y_prob, n_bins=n_bins),
    }

def net_benefit(y_true, y_prob, threshold: float) -> float:
    """Net benefit of acting whenever predicted probability >= threshold.

        net_benefit = TP/n - (FP/n) * (threshold / (1 - threshold))

    The weight threshold/(1-threshold) is the exchange rate between harms: a
    clinician who would act at a 20% probability is implicitly saying that one
    missed success is worth four unnecessary actions, so each false positive
    counts 0.25 of a true positive. Net benefit puts true and false positives
    on one scale using that exchange rate.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    n = len(y_true)
    _, fp, _, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    odds = threshold / (1 - threshold)
    return float(tp / n - (fp / n) * odds)


def decision_curve(
    y_true, y_prob, thresholds: np.ndarray | None = None
) -> pd.DataFrame:
    """Net benefit of the model, of 'treat all' and of 'treat none'.

    'Treat none' is always 0 by definition. 'Treat all' is the net benefit of
    acting on everybody regardless of prediction. A model earns its place only
    where its curve sits above both across thresholds a clinician would
    plausibly use. If it does not, that is a real finding and should be
    reported, not hidden.
    """
    if thresholds is None:
        thresholds = np.arange(0.05, 0.75, 0.01)

    y_true = np.asarray(y_true, dtype=int)
    prevalence = y_true.mean()

    rows = []
    for t in thresholds:
        odds = t / (1 - t)
        rows.append(
            {
                "threshold": float(t),
                "model": net_benefit(y_true, y_prob, t),
                "treat_all": float(prevalence - (1 - prevalence) * odds),
                "treat_none": 0.0,
            }
        )
    return pd.DataFrame(rows)

def youden_threshold(y_true, y_prob) -> float:
    """The cutoff maximising sensitivity + specificity - 1 (Youden's J).

    roc_curve returns the false positive rate, the true positive rate and the
    threshold at every distinct cut point. J = tpr - fpr, and the threshold at
    its maximum is returned. This is the same rule the reference
    implementation uses; the difference is which data it is computed on.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    return float(thresholds[np.argmax(tpr - fpr)])


def metrics_at_threshold(y_true, y_prob, threshold: float) -> dict[str, float]:
    """Accuracy, sensitivity, specificity, PPV, NPV and F1 at one cutoff."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    def ratio(num, den):
        return float(num / den) if den else float("nan")

    sensitivity = ratio(tp, tp + fn)
    ppv = ratio(tp, tp + fp)
    f1 = (
        2 * sensitivity * ppv / (sensitivity + ppv)
        if (sensitivity + ppv)
        else float("nan")
    )
    return {
        "threshold": float(threshold),
        "accuracy": ratio(tp + tn, tp + tn + fp + fn),
        "sensitivity": sensitivity,
        "specificity": ratio(tn, tn + fp),
        "ppv": ppv,
        "npv": ratio(tn, tn + fn),
        "f1": f1,
    }


def threshold_optimism(
    y_val, p_val, y_test, p_test
) -> pd.DataFrame:
    """Honest vs optimistic threshold selection, side by side.

    Row 'validation_selected': the cutoff is chosen on the validation set and
    then applied to the test set. This is the correct procedure -- the test set
    is used only to measure.

    Row 'test_selected': the cutoff is chosen on the test set and applied to
    the test set, which is what Wu et al.'s code does
    (`coords(roc_obs_test, "best")`). Because the cutoff was tuned to this
    exact data, every threshold-dependent number comes out flattering.

    Row 'optimism': the difference. That difference is the result to report.

    Note that AUC is identical under both and is therefore not shown: it does
    not depend on a threshold, so the reference paper's headline metric is
    unaffected by this issue. Only accuracy, sensitivity, specificity, PPV,
    NPV and F1 are.
    """
    honest = metrics_at_threshold(y_test, p_test, youden_threshold(y_val, p_val))
    optimistic = metrics_at_threshold(y_test, p_test, youden_threshold(y_test, p_test))

    frame = pd.DataFrame(
        [honest, optimistic], index=["validation_selected", "test_selected"]
    )
    frame.loc["optimism"] = frame.loc["test_selected"] - frame.loc["validation_selected"]
    return frame

def age_bands(age: pd.Series) -> pd.Series:
    """Clinical age bands, matching how fertility outcomes are usually reported."""
    return pd.cut(
        age,
        bins=[0, 30, 35, 38, 41, 200],
        labels=["<30", "30-34", "35-37", "38-40", "41+"],
        right=False,
    )


def subgroup_metrics(y_true, y_prob, groups) -> pd.DataFrame:
    """AUC, Brier and event rate within each subgroup.

    A model can look fine overall and be useless for one group -- typically
    older patients, where outcomes are rarer and the model has seen fewer
    examples. AUC is left as NaN for a group containing only one outcome
    class, because ranking is undefined there.
    """
    y_true = pd.Series(np.asarray(y_true, dtype=int)).reset_index(drop=True)
    y_prob = pd.Series(np.asarray(y_prob, dtype=float)).reset_index(drop=True)
    groups = pd.Series(np.asarray(groups)).reset_index(drop=True)

    rows = []
    for name, idx in groups.groupby(groups, observed=True).groups.items():
        yt, yp = y_true.loc[idx], y_prob.loc[idx]
        rows.append(
            {
                "group": name,
                "n": len(yt),
                "live_birth_rate": float(yt.mean()),
                "auc": auc(yt, yp) if yt.nunique() > 1 else float("nan"),
                "brier": brier(yt, yp),
            }
        )
    return pd.DataFrame(rows)

def summary_table(predictions: pd.DataFrame, prob_columns: list[str]) -> pd.DataFrame:
    """One row per model: AUC, Brier, calibration slope and intercept.

    `predictions` is a frame holding y_true plus one column of probabilities
    per model, i.e. exactly what model.export_predictions() writes.
    """
    rows = []
    for col in prob_columns:
        y, p = predictions["y_true"], predictions[col]
        rows.append(
            {
                "model": col,
                "auc": auc(y, p),
                "brier": brier(y, p),
                **calibration_slope_intercept(y, p),
            }
        )
    return pd.DataFrame(rows).set_index("model")

def bootstrap_ci(
    y_true,
    y_prob,
    metric=auc,
    n_resamples: int = 2000,
    ci_level: float = 0.95,
    random_state: int = 42,
) -> dict[str, float]:
    """Percentile bootstrap interval for any metric of (y_true, y_prob).

    A single test set gives one number, and a different sample of patients
    would have given another. The bootstrap estimates that spread: resample
    the test set with replacement, recompute the metric on each resample, and
    take the middle ``ci_level`` of the resulting distribution. The bounds are
    the 2.5th and 97.5th percentile for the default level.

Two models whose intervals overlap substantially have not been shown to
    differ, so a point estimate alone does not support a comparison.

    ``rng.integers`` draws ``n`` row positions with replacement, so some
    patients appear twice in a resample and others not at all. A resample
    containing only one class is skipped, because AUC is undefined there.

    Args:
        y_true: True outcomes.
        y_prob: Predicted probabilities.
        metric: Any function taking (y_true, y_prob) and returning a float.
        n_resamples: Number of bootstrap resamples.
        ci_level: Width of the interval.
        random_state: Seed, so the interval is reproducible.

    Returns:
        The estimate on the full test set, the interval bounds and the
        bootstrap standard error.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    rng = np.random.default_rng(random_state)
    n = len(y_true)

    values = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        values.append(metric(y_true[idx], y_prob[idx]))

    values = np.asarray(values)
    alpha = (1 - ci_level) / 2
    return {
        "estimate": float(metric(y_true, y_prob)),
        "ci_low": float(np.quantile(values, alpha)),
        "ci_high": float(np.quantile(values, 1 - alpha)),
        "se": float(values.std(ddof=1)),
        "n_resamples": len(values),
    }


def paired_bootstrap_difference(
    y_true,
    y_prob_a,
    y_prob_b,
    metric=auc,
    n_resamples: int = 2000,
    ci_level: float = 0.95,
    random_state: int = 42,
) -> dict[str, float]:
    """Interval for the difference between two models on the same patients.

    Both models are scored on the *same* resample every time, so the patients
    are paired and the shared sampling noise cancels. This is the right
    comparison for two models evaluated on one test set: their separate
    intervals can overlap substantially while the paired difference is still
    clearly non-zero.

    ``differs`` is True only when the interval of the difference excludes 0.
    """
    y_true = np.asarray(y_true, dtype=int)
    a = np.asarray(y_prob_a, dtype=float)
    b = np.asarray(y_prob_b, dtype=float)
    rng = np.random.default_rng(random_state)
    n = len(y_true)

    diffs = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        diffs.append(metric(y_true[idx], a[idx]) - metric(y_true[idx], b[idx]))

    diffs = np.asarray(diffs)
    alpha = (1 - ci_level) / 2
    low, high = float(np.quantile(diffs, alpha)), float(np.quantile(diffs, 1 - alpha))
    return {
        "difference": float(metric(y_true, a) - metric(y_true, b)),
        "ci_low": low,
        "ci_high": high,
        "differs": bool(low > 0 or high < 0),
    }


def summary_with_ci(
    predictions: pd.DataFrame,
    prob_columns: list[str],
    n_resamples: int = 2000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Summary table with a bootstrap interval on AUC and Brier.

    Slower than :func:`summary_table` (it refits nothing, but resamples the
    test set ``n_resamples`` times per metric), and it is the table that
    belongs in the report.
    """
    rows = []
    for col in prob_columns:
        y, p = predictions["y_true"], predictions[col]
        auc_ci = bootstrap_ci(y, p, auc, n_resamples, random_state=random_state)
        brier_ci = bootstrap_ci(y, p, brier, n_resamples, random_state=random_state)
        rows.append(
            {
                "model": col,
                "auc": auc_ci["estimate"],
                "auc_ci_low": auc_ci["ci_low"],
                "auc_ci_high": auc_ci["ci_high"],
                "brier": brier_ci["estimate"],
                "brier_ci_low": brier_ci["ci_low"],
                "brier_ci_high": brier_ci["ci_high"],
                **calibration_slope_intercept(y, p),
            }
        )
    return pd.DataFrame(rows).set_index("model")
