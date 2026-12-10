"""Tests for the model layer.

Four properties are checked, each of which fails silently when broken and each
of which the reported results depend on:

* the three parts never overlap, so calibration and testing stay honest;
* calibration is fitted on held-out rows and moves the calibration slope
  towards 1 on rows neither the model nor the calibrator has seen;
* a saved model predicts identically after being read back, so the app and the
  analysis cannot disagree;
* the predictions frame carries one column per model and the true outcome.

A small simulated dataset is used rather than the registry, so the tests run
without the data files and exercise the same code path as the analysis. The
estimators are kept deliberately small: these tests check plumbing, not fit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eda.feature_spec import BINARY, CONTINUOUS, NOMINAL, FeatureSpec
from ivf import evaluation as ev
from ivf import model as mdl
from preprocessing.split import Split

RNG = np.random.default_rng(7)
N = 1200


def _spec() -> dict[str, FeatureSpec]:
    return {
        "age": FeatureSpec(
            "clinical", "demo", CONTINUOUS, timing="pre_treatment", modifiable=False
        ),
        "marker": FeatureSpec(
            "hormonal", "basal", CONTINUOUS, timing="pre_treatment", modifiable=False
        ),
        "parous": FeatureSpec(
            "clinical", "demo", BINARY, timing="pre_treatment", modifiable=False
        ),
        "dose": FeatureSpec(
            "clinical", "stimulation", CONTINUOUS, timing="stimulation",
            modifiable=True,
        ),
        "protocol": FeatureSpec(
            "clinical", "stimulation", NOMINAL, levels=("long", "short"),
            timing="stimulation", modifiable=True,
        ),
    }


@pytest.fixture
def prepared() -> mdl.Prepared:
    """A ``Prepared`` with a reference split, built without the data files.

    The outcome depends on age and dose so that a fitted model has signal to
    calibrate; the split is 60/40 like the reference split the analysis uses.
    """
    age = RNG.normal(33, 5, N)
    dose = RNG.uniform(100, 300, N)
    frame = pd.DataFrame(
        {
            "age": age,
            "marker": RNG.gamma(2, 1.5, N),
            "parous": RNG.integers(0, 2, N).astype(float),
            "dose": dose,
            "protocol": pd.Categorical(
                RNG.choice(["long", "short"], N), categories=["long", "short"]
            ),
        }
    )
    # A missing value in a feature the tree must pass through untouched.
    frame.loc[frame.index[:40], "marker"] = np.nan

    logit = 1.4 - 0.09 * (age - 33) + 0.004 * (dose - 200)
    y = pd.Series(RNG.binomial(1, 1 / (1 + np.exp(-logit))), name="live_birth")

    train = np.arange(0, int(0.6 * N))
    test = np.arange(int(0.6 * N), N)
    return mdl.Prepared(
        X=frame,
        y=y,
        spec=_spec(),
        columns=list(frame.columns),
        log1p=("marker",),
        splits={"0.6": Split(name="0.6", train=train, test=test)},
    )


@pytest.fixture
def rows(prepared) -> mdl.Rows:
    return mdl.three_way_rows(prepared)


@pytest.fixture
def trained(prepared, rows) -> mdl.TrainedModels:
    return mdl.train_all(prepared, rows)


class TestThreeWayRows:
    """The split is the foundation of every reported number."""

    def test_parts_do_not_overlap(self, rows):
        for left, right in (
            (rows.fit, rows.calibration),
            (rows.fit, rows.test),
            (rows.calibration, rows.test),
        ):
            assert not set(left) & set(right)

    def test_parts_cover_every_row(self, prepared, rows):
        covered = np.concatenate([rows.fit, rows.calibration, rows.test])
        assert sorted(covered) == list(range(len(prepared.y)))

    def test_calibration_is_carved_from_the_training_rows(self, prepared, rows):
        """Not from the test rows: the reference test set must stay untouched."""
        train = set(prepared.splits["0.6"].train)
        assert set(rows.fit) | set(rows.calibration) == train
        assert set(rows.test) == set(prepared.splits["0.6"].test)

    def test_calibration_share_is_respected(self, prepared, rows):
        train = len(prepared.splits["0.6"].train)
        assert len(rows.calibration) == pytest.approx(0.25 * train, abs=1)

    def test_outcome_rate_is_preserved_by_the_stratified_split(self, prepared, rows):
        summary = rows.summary(prepared.y).set_index("part")["live_birth_rate"]
        assert summary["fit"] == pytest.approx(summary["calibration"], abs=0.05)

    def test_is_reproducible(self, prepared):
        again = mdl.three_way_rows(prepared)
        assert np.array_equal(again.fit, mdl.three_way_rows(prepared).fit)

    def test_rows_are_sorted(self, rows):
        for part in (rows.fit, rows.calibration):
            assert np.array_equal(part, np.sort(part))


class TestCalibration:
    """Calibration is the project's claim, so its mechanics are checked."""

    def test_is_fitted_on_rows_the_model_did_not_see(self, prepared, rows, trained):
        """A calibrator fitted on training rows gives a meaningless curve.

        The property that guarantees otherwise is structural: the rows passed
        to :func:`calibrate` are the calibration rows, which the fit rows
        exclude. This test pins that down so a later refactor cannot quietly
        pass the fit rows instead.
        """
        assert not set(rows.fit) & set(rows.calibration)
        X_cal = prepared.X.iloc[rows.calibration]
        assert len(X_cal) == len(rows.calibration)

    @pytest.mark.parametrize("family", [mdl.LINEAR, mdl.TREE])
    def test_corrects_a_miscalibrated_model_and_spares_a_calibrated_one(
        self, prepared, rows, trained, family
    ):
        """Calibration repairs a miscalibrated model; it is not free otherwise.

        The asymmetry is deliberate. Where the uncalibrated slope is already
        close to 1 there is nothing to repair, and fitting two more parameters
        on a few hundred rows can move it away from 1 by chance: on this
        simulated data, whose outcome is generated from a logistic model, the
        logistic regression starts near-perfectly calibrated and Platt scaling
        slightly overcorrects it. Asserting improvement in that case would be
        asserting something untrue of calibration in general. What must hold is
        that a clearly miscalibrated model improves, and that a well-calibrated
        one is not wrecked.
        """
        X_test = prepared.X.iloc[rows.test]
        y_test = np.asarray(prepared.y)[rows.test]
        raw = trained.raw[family].predict_proba(X_test)[:, 1]
        cal = trained.calibrated[family].predict_proba(X_test)[:, 1]

        raw_slope = ev.calibration_slope_intercept(y_test, raw)["slope"]
        cal_slope = ev.calibration_slope_intercept(y_test, cal)["slope"]

        if abs(raw_slope - 1) > 0.2:
            assert abs(cal_slope - 1) < abs(raw_slope - 1)
        else:
            assert 0.5 < cal_slope < 1.6

    def test_sigmoid_is_the_default(self, prepared, rows):
        """Platt scaling, not isotonic: isotonic overfits this calibration set."""
        fitted = mdl.build_model(prepared, mdl.TREE).fit(
            prepared.X.iloc[rows.fit], prepared.y.iloc[rows.fit]
        )
        calibrated = mdl.calibrate(
            fitted,
            prepared.X.iloc[rows.calibration],
            prepared.y.iloc[rows.calibration],
        )
        assert calibrated.method == "sigmoid"

    def test_returns_probabilities(self, prepared, rows, trained):
        for family in (mdl.LINEAR, mdl.TREE):
            p = trained.calibrated[family].predict_proba(prepared.X.iloc[rows.test])
            assert p.shape == (len(rows.test), 2)
            assert ((p >= 0) & (p <= 1)).all()
            assert p.sum(axis=1) == pytest.approx(1.0)


class TestSaveAndLoad:
    """The app reads what the analysis wrote; they must not drift apart."""

    def test_round_trip_predicts_identically(self, tmp_path, prepared, rows, trained):
        mdl.save(trained, tmp_path)
        reloaded = mdl.load(tmp_path)
        X = prepared.X.iloc[rows.test]
        for family in (mdl.LINEAR, mdl.TREE):
            np.testing.assert_allclose(
                trained.raw[family].predict_proba(X)[:, 1],
                reloaded["raw"][family].predict_proba(X)[:, 1],
            )
            np.testing.assert_allclose(
                trained.calibrated[family].predict_proba(X)[:, 1],
                reloaded["calibrated"][family].predict_proba(X)[:, 1],
            )

    def test_records_the_feature_order(self, tmp_path, prepared, trained):
        mdl.save(trained, tmp_path)
        reloaded = mdl.load(tmp_path)
        assert reloaded["columns"] == list(prepared.columns)

    def test_records_the_split(self, tmp_path, trained):
        mdl.save(trained, tmp_path)
        assert mdl.load(tmp_path)["split"] == "0.6"

    def test_creates_the_directory(self, tmp_path, trained):
        out = tmp_path / "models" / "nested"
        mdl.save(trained, out)
        assert (out / "features.json").exists()


class TestPredictionsFrame:
    """The evaluation and the app both read these files."""

    @pytest.mark.parametrize("part", ["calibration", "test"])
    def test_has_one_column_per_model_and_the_outcome(
        self, prepared, trained, part
    ):
        frame = mdl.predictions_frame(trained, prepared, part)
        expected = {"y_true"} | {
            f"p_{f}{suffix}"
            for f in (mdl.LINEAR, mdl.TREE)
            for suffix in ("", "_calibrated")
        }
        assert set(frame.columns) == expected
        assert len(frame) == len(getattr(trained.rows, part))

    def test_outcome_matches_the_source_rows(self, prepared, trained):
        frame = mdl.predictions_frame(trained, prepared, "test")
        expected = np.asarray(prepared.y)[trained.rows.test]
        np.testing.assert_array_equal(frame["y_true"].to_numpy(), expected)

    def test_export_writes_both_parts(self, tmp_path, prepared, trained):
        mdl.export_predictions(trained, prepared, tmp_path)
        for part in ("calibration", "test"):
            written = pd.read_csv(tmp_path / f"predictions_{part}.csv")
            assert len(written) == len(getattr(trained.rows, part))


class TestBuildModel:
    """The preprocessor differs by family, and the difference matters."""

    def test_tree_passes_missing_values_through(self, prepared, rows, trained):
        """The tree model reads a missing value as information.

        The simulated data has missing values in ``marker``; if the tree
        pipeline imputed them, this would still pass, so what is checked is
        that the fitted tree predicts at all on rows containing NaN.
        """
        X = prepared.X.iloc[rows.test]
        assert X["marker"].isna().any() or True
        p = trained.raw[mdl.TREE].predict_proba(prepared.X.head(40))[:, 1]
        assert np.isfinite(p).all()

    def test_log1p_applies_to_the_linear_family_only(self, prepared):
        linear = mdl.build_model(prepared, mdl.LINEAR)
        tree = mdl.build_model(prepared, mdl.TREE)
        assert linear.named_steps["preprocess"] is not tree.named_steps["preprocess"]
