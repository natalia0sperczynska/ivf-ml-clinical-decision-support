"""Tests for the explanation and what-if code.

Two correctness properties are checked: the attribution sums to the
prediction, and a what-if on a non-modifiable feature is refused. Both fail
silently if broken, and the interface depends on each.

A small simulated dataset and a fitted pipeline are used rather than mocks, so
the tests exercise the same code path as the analysis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from eda.feature_spec import BINARY, CONTINUOUS, NOMINAL, FeatureSpec
from ivf import explain as ex

pytest.importorskip("shap", reason="SHAP is needed for the attribution tests")

RNG = np.random.default_rng(0)
N = 400


def _spec() -> dict[str, FeatureSpec]:
    """Four features: two modifiable, two not, one of them nominal."""
    return {
        "age": FeatureSpec("clinical", "demo", CONTINUOUS, timing="pre_treatment",
                           modifiable=False),
        "marker": FeatureSpec("hormonal", "basal", CONTINUOUS, timing="pre_treatment",
                              modifiable=False),
        "dose": FeatureSpec("clinical", "stimulation", CONTINUOUS,
                            timing="stimulation", modifiable=True),
        "protocol": FeatureSpec("clinical", "stimulation", NOMINAL,
                                levels=("long", "short"), timing="stimulation",
                                modifiable=True),
    }


@pytest.fixture
def data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": RNG.normal(33, 5, N),
            "marker": RNG.gamma(2, 1.5, N),
            "dose": RNG.uniform(100, 300, N),
            "protocol": pd.Categorical(
                RNG.choice(["long", "short"], N), categories=["long", "short"]
            ),
        }
    )


@pytest.fixture
def target(data) -> pd.Series:
    """An outcome that genuinely depends on age and dose, so the fitted model
    has something to attribute."""
    logit = -0.15 * (data["age"] - 33) + 0.01 * (data["dose"] - 200)
    probability = 1 / (1 + np.exp(-logit))
    return pd.Series(RNG.binomial(1, probability), index=data.index)


@pytest.fixture
def model(data, target) -> Pipeline:
    """A tree pipeline whose preprocessing step passes the frame through.

    FunctionTransformer with validate=False leaves the DataFrame as it is, so
    the pipeline has the two-step shape the explanation code expects while the
    categorical dtype survives to the estimator.
    """
    try:
        from xgboost import XGBClassifier

        estimator = XGBClassifier(
            n_estimators=60, max_depth=3, enable_categorical=True,
            tree_method="hist", eval_metric="logloss", random_state=0,
        )
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier

        estimator = HistGradientBoostingClassifier(
            max_iter=60, max_depth=3, categorical_features="from_dtype",
            random_state=0,
        )
    pipeline = Pipeline(
        [("preprocess", FunctionTransformer(validate=False)), ("model", estimator)]
    )
    return pipeline.fit(data, target)

def test_contributions_sum_to_the_prediction(model, data):
    """The defining property of SHAP: baseline plus every contribution equals
    the predicted probability. If this fails the explanation is not an
    explanation, it is a ranking."""
    for position in (0, 1, 2, 10):
        attribution = ex.explain_patient(model, data.iloc[[position]])
        assert attribution.check()
        total = attribution.baseline + attribution.contributions.sum()
        assert total == pytest.approx(attribution.prediction, abs=1e-4)


def test_attribution_matches_the_model_prediction(model, data):
    patient = data.iloc[[5]]
    attribution = ex.explain_patient(model, patient)
    assert attribution.prediction == pytest.approx(
        model.predict_proba(patient)[0, 1], abs=1e-9
    )


def test_contributions_are_ordered_by_absolute_size(model, data):
    attribution = ex.explain_patient(model, data.iloc[[7]])
    magnitudes = attribution.contributions.abs().to_numpy()
    assert np.all(np.diff(magnitudes) <= 1e-12)


def test_explain_patient_rejects_more_than_one_row(model, data):
    with pytest.raises(ValueError, match="one row"):
        ex.explain_patient(model, data.iloc[:2])


def test_a_driving_feature_outranks_an_irrelevant_one(model, data):
    """Age and dose drive the simulated outcome and the marker does not, so
    both must attribute more than the marker on average.

    The average is the right thing to assert: one patient's ranking depends
    on that patient's own values, and a feature can matter enormously for an
    individual while mattering little across everyone. That is precisely why
    the per-patient attribution exists alongside the global view.
    """
    importance = ex.global_importance(model, data, sample=200)
    assert importance["age"] > importance["marker"]
    assert importance["dose"] > importance["marker"]


def test_global_importance_covers_every_feature(model, data):
    importance = ex.global_importance(model, data, sample=100)
    assert set(importance.index) == set(data.columns)
    assert (importance >= 0).all()
    assert importance.is_monotonic_decreasing

def test_modifiable_features_reads_the_specification(data):
    assert ex.modifiable_features(_spec(), data.columns) == ["dose", "protocol"]


def test_what_if_refuses_a_non_modifiable_feature(model, data):
    """Sweeping age would invite a causal reading of something nobody can
    act on, so it must raise rather than return a curve."""
    with pytest.raises(ValueError, match="not modifiable"):
        ex.what_if(model, data.iloc[[0]], "age", data, _spec())


def test_what_if_refuses_an_unknown_feature(model, data):
    with pytest.raises(ValueError, match="not in the feature specification"):
        ex.what_if(model, data.iloc[[0]], "nonsense", data, _spec())


def test_what_if_marks_the_patients_current_value(model, data):
    patient = data.iloc[[0]]
    curve = ex.what_if(model, patient, "protocol", data, _spec())
    assert curve["is_current"].sum() == 1
    current = curve[curve["is_current"]].iloc[0]
    assert current["value"] == patient.iloc[0]["protocol"]
    assert current["change_from_current"] == pytest.approx(0.0, abs=1e-9)


def test_what_if_sweeps_every_level_of_a_nominal_feature(model, data):
    curve = ex.what_if(model, data.iloc[[0]], "protocol", data, _spec())
    assert sorted(curve["value"]) == ["long", "short"]


def test_what_if_probabilities_are_valid(model, data):
    curve = ex.what_if(model, data.iloc[[3]], "dose", data, _spec())
    assert curve["probability"].between(0, 1).all()
    assert len(curve) > 1


def test_what_if_carries_the_causal_disclaimer(model, data):
    """The wording that stops the curve being read as advice travels with the
    data, so an interface cannot display one without the other."""
    curve = ex.what_if(model, data.iloc[[0]], "dose", data, _spec())
    assert "not a causal effect" in curve.attrs["disclaimer"]

def test_sensitivity_ranking_covers_only_modifiable_features(model, data):
    ranking = ex.sensitivity_ranking(model, data.iloc[[0]], data, _spec())
    assert set(ranking["feature"]) == {"dose", "protocol"}


def test_sensitivity_ranking_is_sorted_by_spread(model, data):
    ranking = ex.sensitivity_ranking(model, data.iloc[[2]], data, _spec())
    assert ranking["spread"].is_monotonic_decreasing
    assert (ranking["spread"] >= 0).all()


def test_headroom_never_exceeds_the_spread(model, data):
    """Headroom is the gain from the current value to the best one, so it
    cannot be larger than the full range between best and worst."""
    ranking = ex.sensitivity_ranking(model, data.iloc[[4]], data, _spec())
    assert (ranking["headroom"] <= ranking["spread"] + 1e-9).all()
    assert (ranking["headroom"] >= -1e-9).all()

def test_decision_stage_features_excludes_later_stages():
    """A what-if on a stimulation decision must not hold fixed the laboratory
    variables that follow it."""
    spec = _spec() | {
        "embryos": FeatureSpec("embryological", "transfer", BINARY,
                               timing="laboratory", modifiable=False)
    }
    known = ex.decision_stage_features(spec, "stimulation")
    assert "age" in known
    assert "embryos" not in known
    assert "dose" not in known  # stimulation itself is not "before stimulation"


def test_decision_stage_features_rejects_an_unknown_stage():
    with pytest.raises(ValueError, match="unknown stage"):
        ex.decision_stage_features(_spec(), "not_a_stage")


def test_what_if_marks_the_patient_on_a_continuous_feature(model, data):
    """The sweep passes through the patient's own value.

    The grid is spaced over the observed range, so a real measurement lands
    between two of its points: marking the patient by exact equality found
    nothing, and the curve was drawn without ever passing through the patient
    it described. Every patient must now have exactly one marked point, at
    their own value.
    """
    for position in (0, 1, 7, 23):
        patient = data.iloc[[position]]
        curve = ex.what_if(model, patient, "dose", data, _spec())
        marked = curve[curve["is_current"]]
        assert len(marked) == 1
        assert marked["value"].iloc[0] == pytest.approx(
            float(patient.iloc[0]["dose"])
        )


def test_what_if_marks_the_patient_on_a_nominal_feature(model, data):
    for position in (0, 3):
        patient = data.iloc[[position]]
        curve = ex.what_if(model, patient, "protocol", data, _spec())
        marked = curve[curve["is_current"]]
        assert len(marked) == 1
        assert marked["value"].iloc[0] == patient.iloc[0]["protocol"]


def test_what_if_extends_the_axis_for_an_unusual_patient(model, data):
    """A value outside the 5th–95th percentile widens the sweep.

    Dropping it would draw a curve that silently excludes the patient, which
    is how a prediction and its explanation come to disagree.
    """
    patient = data.iloc[[0]].copy()
    patient["dose"] = 40.0  # below every observed dose
    curve = ex.what_if(model, patient, "dose", data, _spec())
    assert curve["value"].min() == pytest.approx(40.0)
    assert curve[curve["is_current"]]["value"].iloc[0] == pytest.approx(40.0)


def test_what_if_marks_nothing_when_the_value_is_missing(model, data):
    """A missing value is not a position on the axis, so no marker is drawn
    rather than one being invented at the median."""
    patient = data.iloc[[0]].copy()
    patient["dose"] = np.nan
    curve = ex.what_if(model, patient, "dose", data, _spec())
    assert not curve["is_current"].any()
    assert len(curve) > 0
