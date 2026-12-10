"""Per-patient explanation and what-if analysis.

Two complements to a predicted probability. SHAP decomposes a single
prediction into one contribution per feature; the contributions sum to the
prediction, so the decomposition is complete. Re-predicting while a modifiable
feature is varied shows how the model responds to a different clinical
decision.

The second is model sensitivity, not a causal effect: the model was fitted on
patients who had a given value, and says nothing about the consequence of
changing it. ``CAUSAL_DISCLAIMER`` travels with the results so the distinction
reaches the interface.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from eda.feature_spec import NOMINAL, TIMINGS, FeatureSpec

CAUSAL_DISCLAIMER = (
    "Model sensitivity, not a causal effect: the curve shows how the "
    "prediction changes with this input, not what would happen if the "
    "patient's value were changed."
)

@dataclass(frozen=True)
class Attribution:
    """One patient's prediction broken into per-feature contributions.

    Attributes:
        prediction: Predicted probability of live birth.
        baseline: What the model predicts on average, before this patient's
            features are taken into account.
        contributions: Feature -> its push on the prediction, ordered by
            absolute size. baseline + sum(contributions) == prediction, up to
            floating-point error.
    """

    prediction: float
    baseline: float
    contributions: pd.Series

    def frame(self, top: int | None = None) -> pd.DataFrame:
        """Contributions as a table, largest absolute effect first."""
        out = self.contributions.rename("contribution").to_frame()
        out["direction"] = np.where(out["contribution"] >= 0, "increases", "decreases")
        return out.head(top) if top else out

    def check(self, tol: float = 1e-4) -> bool:
        """Verify the contributions really do add up to the prediction."""
        return abs(self.baseline + self.contributions.sum() - self.prediction) < tol


def _split_pipeline(model: Pipeline) -> tuple[Pipeline, object]:
    """Separate a fitted Pipeline into its preprocessing and its estimator.

    ``model[:-1]`` is a Pipeline of every step but the last, and ``model[-1]``
    the final estimator. SHAP's TreeExplainer needs the matrix the trees
    actually saw, so the features must be transformed first.
    """
    return model[:-1], model[-1]


def explain_patient(model: Pipeline, patient: pd.DataFrame) -> Attribution:
    """Break one patient's prediction into per-feature contributions.

    Args:
        model: A fitted tree-family Pipeline (preprocessing + estimator).
        patient: One row, with the same columns the model was fitted on.

    SHAP values are computed on the log-odds scale, which is what the trees
    add up; they are then mapped to probabilities so that baseline plus
    contributions equals the predicted probability. The mapping is non-linear,
    so each contribution is scaled by the same factor -- the ratio between the
    probability gap and the log-odds gap. This keeps the sum exact and the
    ordering intact, at the cost of the contributions being approximate on the
    probability scale. Report them as "percentage points", not as exact
    probabilities.
    """
    import shap

    if len(patient) != 1:
        raise ValueError(f"explain_patient takes one row, got {len(patient)}")

    preprocess, estimator = _split_pipeline(model)
    X = preprocess.transform(patient)

    explainer = shap.TreeExplainer(estimator)
    values = explainer.shap_values(X)
    values = np.asarray(values).reshape(-1)
    base_logodds = float(np.asarray(explainer.expected_value).reshape(-1)[0])

    prediction = float(model.predict_proba(patient)[0, 1])
    baseline = float(1 / (1 + np.exp(-base_logodds)))

    logodds_gap = values.sum()
    prob_gap = prediction - baseline
    scale = prob_gap / logodds_gap if abs(logodds_gap) > 1e-12 else 0.0

    contributions = pd.Series(values * scale, index=list(X.columns))
    contributions = contributions.reindex(
        contributions.abs().sort_values(ascending=False).index
    )
    return Attribution(prediction=prediction, baseline=baseline, contributions=contributions)


def global_importance(
    model: Pipeline, X: pd.DataFrame, sample: int = 500, random_state: int = 42
) -> pd.Series:
    """Mean absolute SHAP value per feature, over a sample of patients.

    This is the population-level view: which features move predictions most
    across everyone. It complements, and does not replace, the per-patient
    attribution -- a feature can matter enormously for one patient and little
    on average.
    """
    import shap

    if len(X) > sample:
        X = X.sample(sample, random_state=random_state)
    preprocess, estimator = _split_pipeline(model)
    matrix = preprocess.transform(X)
    values = np.asarray(shap.TreeExplainer(estimator).shap_values(matrix))
    if values.ndim == 3:  # some versions return one array per class
        values = values[..., -1]
    return (
        pd.Series(np.abs(values).mean(axis=0), index=list(matrix.columns))
        .sort_values(ascending=False)
    )

def modifiable_features(spec: dict[str, FeatureSpec], columns) -> list[str]:
    """Features a clinician can decide, among those the model uses.

    Read from ``modifiable:`` in config/features.yaml, so the interface and
    the analysis cannot drift apart from the documented clinical meaning.
    """
    return [c for c in columns if c in spec and spec[c].modifiable]


def _grid(series: pd.Series, feature: FeatureSpec, n_points: int) -> list:
    """Values to try for one feature.

    A nominal feature is swept over its documented levels. A numeric one is
    swept over an evenly spaced range between the 5th and 95th percentile of
    the observed data -- not the full range, because the extremes are where
    the model has seen fewest patients and extrapolates worst. A count or
    ordinal with few distinct values is swept over exactly those values.
    """
    if feature.kind == NOMINAL and feature.levels:
        return list(feature.levels)
    values = series.dropna()
    unique = np.unique(values)
    if len(unique) <= n_points:
        return unique.tolist()
    low, high = np.percentile(values, [5, 95])
    return np.linspace(low, high, n_points).tolist()


def _grid_through(
    series: pd.Series, feature: FeatureSpec, n_points: int, current
) -> list:
    """The sweep values, guaranteed to include the patient's own value.

    The grid is spaced over the observed range, so a real measurement almost
    never lands exactly on one of its points: a BMI of 23.4 falls between two
    of them. Marking the patient's position by exact equality therefore
    marked nothing for continuous features, and the curve was drawn without
    ever passing through the patient it described.

    Inserting the value fixes both at once -- the curve is evaluated there,
    and the marker has a point to sit on. A value outside the 5th-95th
    percentile range extends the axis rather than being dropped, which is
    the honest depiction: the patient really is out there, and the sparser
    data around them is a reason to read the curve cautiously, not a reason
    to hide where they stand.

    A missing value is not a position on the axis, so it adds no point and
    the figure is drawn without a marker.
    """
    grid = _grid(series, feature, n_points)
    if current is None or (isinstance(current, float) and np.isnan(current)):
        return grid
    if feature.kind == NOMINAL and feature.levels:
        return grid if current in grid else [*grid, current]
    values = [float(v) for v in grid]
    current = float(current)
    if any(np.isclose(v, current, rtol=0, atol=1e-9) for v in values):
        # Already on the grid: return it unchanged so the point that matches
        # is the one the sweep evaluates.
        return [current if np.isclose(v, current, rtol=0, atol=1e-9) else v
                for v in values]
    return sorted([*values, current])


def what_if(
    model: Pipeline,
    patient: pd.DataFrame,
    feature: str,
    reference: pd.DataFrame,
    spec: dict[str, FeatureSpec],
    n_points: int = 15,
) -> pd.DataFrame:
    """Predicted probability as one feature of one patient is varied.

    Everything else about the patient is held fixed, so the curve is the
    model's response surface along a single axis.

    Args:
        model: Fitted Pipeline.
        patient: One row.
        feature: Column to vary; must be modifiable in the specification.
        reference: Data the value range is taken from (the training rows).
        spec: Feature specification after cleaning.
        n_points: Number of values for a continuous feature.

    Returns:
        One row per tried value with the predicted probability and its change
        from the patient's actual value.

    Raises:
        ValueError: If the feature is unknown or not modifiable. Sweeping a
            non-modifiable feature such as age would invite a causal reading
            of something nobody can act on.
    """
    if feature not in spec:
        raise ValueError(f"{feature} is not in the feature specification")
    if not spec[feature].modifiable:
        raise ValueError(
            f"{feature} is not modifiable; a what-if on it cannot inform a decision"
        )

    current = patient.iloc[0][feature]
    dtype = patient[feature].dtype
    rows = []
    for value in _grid_through(
        reference[feature], spec[feature], n_points, current
    ):
        altered = patient.copy()
        # Assigning a plain value to a categorical column silently turns it
        # into an object column, which a model fitted on categories rejects.
        # Rebuilding the column with the original dtype keeps the levels and
        # their codes intact.
        altered[feature] = pd.Series([value], index=patient.index, dtype=dtype)
        rows.append(
            {
                "feature": feature,
                "value": value,
                "probability": float(model.predict_proba(altered)[0, 1]),
                "is_current": bool(value == current),
            }
        )
    out = pd.DataFrame(rows)
    baseline = float(model.predict_proba(patient)[0, 1])
    out["change_from_current"] = out["probability"] - baseline
    out.attrs["disclaimer"] = CAUSAL_DISCLAIMER
    return out


def sensitivity_ranking(
    model: Pipeline,
    patient: pd.DataFrame,
    reference: pd.DataFrame,
    spec: dict[str, FeatureSpec],
    n_points: int = 15,
) -> pd.DataFrame:
    """Rank the modifiable features by how much they move this prediction.

    For each one, the feature is swept while the rest of the patient is held
    fixed, and the best and worst predicted probability are recorded. The
    spread is how much room that decision has for this patient.

    This is the honest form of "what should change": it reports the model's
    sensitivity to each decision, not a recommended intervention. A large
    spread means the model's estimate depends heavily on that choice, which
    is a reason to discuss it -- not evidence that changing it causes a
    better outcome.
    """
    baseline = float(model.predict_proba(patient)[0, 1])
    rows = []
    for feature in modifiable_features(spec, patient.columns):
        curve = what_if(model, patient, feature, reference, spec, n_points)
        best = curve.loc[curve["probability"].idxmax()]
        worst = curve.loc[curve["probability"].idxmin()]
        rows.append(
            {
                "feature": feature,
                "current_value": patient.iloc[0][feature],
                "current_probability": baseline,
                "best_value": best["value"],
                "best_probability": best["probability"],
                "worst_probability": worst["probability"],
                "spread": float(best["probability"] - worst["probability"]),
                "headroom": float(best["probability"] - baseline),
            }
        )
    out = pd.DataFrame(rows).sort_values("spread", ascending=False).reset_index(drop=True)
    out.attrs["disclaimer"] = CAUSAL_DISCLAIMER
    return out


def decision_stage_features(spec: dict[str, FeatureSpec], stage: str) -> list[str]:
    """Features known before a decision taken at ``stage``.

    A what-if on a transfer decision must not hold fixed the laboratory
    variables that follow it: those are the path through which the decision
    acts on the outcome, so freezing them hides the very effect being asked
    about. Wraps ``eda.features_known_before`` with a clearer name for this
    use.
    """
    from eda.feature_spec import features_known_before

    if stage not in TIMINGS:
        raise ValueError(f"unknown stage {stage!r}; expected one of {TIMINGS}")
    return features_known_before(spec, stage)
