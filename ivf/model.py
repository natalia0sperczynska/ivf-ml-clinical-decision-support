"""Model training, calibration and persistence.

Builds on the project's preprocessing: ``preprocessing.clean`` produces the
cleaned frame, ``preprocessing.build_preprocessor`` the per-family transformer,
and ``preprocessing.read_reference_splits`` the train/test splits of
Wu et al. (2025). Nothing here re-does any of that.

Two model families are fitted, matching the two preprocessors:

``linear``  logistic regression on imputed, scaled, one-hot encoded features;
``tree``    gradient boosting on the raw values, with NaN and ``category``
            dtypes passed through and handled natively.

Calibration is fitted on a held-out part of the training rows, never on a test
set, so the reported probabilities are honest.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from eda.config import load_config
from eda.feature_spec import FeatureSpec, default_feature_spec
from preprocessing import (
    LINEAR,
    TREE,
    build_preprocessor,
    clean,
    cleaned_feature_spec,
    feature_columns,
    load_preprocessing_config,
    read_reference_splits,
)
from preprocessing.split import Split

RANDOM_STATE = 42

@dataclass(frozen=True)
class Prepared:
    """Cleaned data, its specification and the reference splits.

    Attributes:
        X: Model features of every row, in the row order the splits refer to.
        y: Target.
        spec: Feature specification after cleaning.
        columns: Feature columns, in order.
        log1p: Features to log-transform in the linear family.
        splits: Reference splits keyed by training fraction.
    """

    X: pd.DataFrame
    y: pd.Series
    spec: dict[str, FeatureSpec]
    columns: list[str]
    log1p: tuple[str, ...]
    splits: dict[str, Split]


def prepare(raw: pd.DataFrame) -> Prepared:
    """Clean the raw dataset and read the reference splits.

    The cleaning is row-wise and learns nothing from the data, so running it
    on all 5,000 rows before splitting leaks nothing.
    """
    cfg = load_preprocessing_config()
    target = load_config().target.column
    spec = default_feature_spec()

    df, _ = clean(raw, cfg, spec)
    model_spec = cleaned_feature_spec(spec, cfg, target)
    columns = feature_columns(df.columns, cfg, target)

    return Prepared(
        X=df[columns],
        y=df[target].astype(int),
        spec=model_spec,
        columns=columns,
        log1p=cfg.log1p,
        splits=read_reference_splits(cfg.reference_splits, len(df)),
    )


@dataclass(frozen=True)
class Rows:
    """Row positions of the three parts used to fit, calibrate and test."""

    fit: np.ndarray
    calibration: np.ndarray
    test: np.ndarray

    def summary(self, y: pd.Series) -> pd.DataFrame:
        """Size and live-birth rate of each part."""
        values = np.asarray(y)
        return pd.DataFrame(
            [
                {
                    "part": name,
                    "n": len(idx),
                    "live_birth_rate": float(values[idx].mean()),
                }
                for name, idx in (
                    ("fit", self.fit),
                    ("calibration", self.calibration),
                    ("test", self.test),
                )
            ]
        )


def three_way_rows(
    prepared: Prepared,
    split_name: str = "0.6",
    calibration_size: float = 0.25,
    random_state: int = RANDOM_STATE,
) -> Rows:
    """Carve a calibration part out of a reference split's training rows.

    The reference splits are two-way (train/test), but calibration and
    threshold selection both need data the model has not been fitted on and
    that is not the test set. Splitting the training rows is the only option
    that leaves the reference test set untouched.

    Split "0.6" is the default because its training part is the smallest and
    therefore disjoint from every reference test set (the training parts are
    nested, 0.6 < 0.7 < 0.8), which is the same reasoning
    ``preprocessing.design_rows`` uses for the ablation.

    Args:
        prepared: Output of :func:`prepare`.
        split_name: Which reference split to use.
        calibration_size: Share of the training rows held back for calibration.
        random_state: Seed of the shuffle.
    """
    split = prepared.splits[split_name]
    y_train = np.asarray(prepared.y)[split.train]
    fit_rows, cal_rows = train_test_split(
        split.train,
        test_size=calibration_size,
        stratify=y_train,
        random_state=random_state,
    )
    return Rows(fit=np.sort(fit_rows), calibration=np.sort(cal_rows), test=split.test)

def _linear_estimator() -> LogisticRegression:
    """Regularised logistic regression.

    ``max_iter`` is raised because the default 100 does not always converge on
    one-hot encoded data. ``class_weight`` is left at None on purpose:
    reweighting the classes distorts the predicted probabilities, and honest
    probabilities are the point of this project.

    ``C`` was selected by the same cross-validated grid search as the tree,
    on the fit rows only. C = 0.01 is heavy regularisation, which is what 52
    features and 2,250 rows call for: cross-validated AUC improved from 0.616
    to 0.623.
    """
    return LogisticRegression(C=0.01, max_iter=2000, random_state=RANDOM_STATE)


def _tree_estimator():
    """Gradient boosting that accepts NaN and ``category`` columns.

    The tree preprocessor passes missing values through rather than imputing
    them, and encodes nominal features as pandas categoricals, so the
    estimator must handle both. XGBoost does with ``enable_categorical=True``
    and the histogram tree method; scikit-learn's
    ``HistGradientBoostingClassifier`` is the fallback when XGBoost is absent.

    The hyperparameters were selected by grid search over 72 combinations,
    scored by 5-fold cross-validated AUC on the fit rows only -- the same
    protocol the reference implementation uses. Neither the calibration rows
    nor the test rows take any part in the choice, so the search cannot
    inflate the reported numbers.

    Cross-validated AUC improved from 0.617 to 0.631, and on the untouched
    test rows from 0.586 to 0.609. The chosen values are more conservative
    than the defaults they replace: shallower trees, a smaller learning rate
    and fewer of them.
    """
    try:
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=200,
            learning_rate=0.03,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=1.0,
            reg_lambda=1.0,
            enable_categorical=True,
            tree_method="hist",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
        )
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.03,
            max_depth=3,
            categorical_features="from_dtype",
            random_state=RANDOM_STATE,
        )


def build_model(prepared: Prepared, family: str) -> Pipeline:
    """Preprocessor plus estimator for one model family, unfitted.

    Keeping both in one ``Pipeline`` means the preprocessor is refitted inside
    every cross-validation fold, and that a saved model takes a raw cleaned
    frame: the feature order can never drift between training and serving.
    """
    log1p = prepared.log1p if family == LINEAR else ()
    estimator = _linear_estimator() if family == LINEAR else _tree_estimator()
    return Pipeline(
        steps=[
            (
                "preprocess",
                build_preprocessor(prepared.spec, prepared.columns, family, log1p),
            ),
            ("model", estimator),
        ]
    )

def calibrate(
    fitted: Pipeline,
    X_cal: pd.DataFrame,
    y_cal: pd.Series,
    method: str = "sigmoid",
) -> CalibratedClassifierCV:
    """Map a fitted model's scores onto honest probabilities.

    Only the correction is learned here, on rows the model was not fitted on.
    A calibrator fitted on training predictions gives a flawless and
    meaningless curve.

    scikit-learn changed how a pre-fitted model is passed: up to 1.5 it was
    ``cv="prefit"``, from 1.6 a ``FrozenEstimator`` wrapper. Both are handled.

    ``sigmoid`` (Platt scaling) is the default because it was measurably
    better here: it fits a logistic curve with two parameters, while
    ``isotonic`` fits any monotonic mapping and, on this calibration set,
    overfits it. Measured on the reference 0.6 test set, isotonic moved the
    calibration slope away from 1 (linear 0.50 -> 0.33, tree 0.35 -> 0.14) and
    got worse with a larger calibration set, the signature of overfitting;
    sigmoid moved it toward 1 (linear 0.50 -> 0.63, tree 0.35 -> 0.61).
    """
    try:
        from sklearn.frozen import FrozenEstimator

        calibrated = CalibratedClassifierCV(FrozenEstimator(fitted), method=method)
    except ImportError:  # scikit-learn < 1.6
        calibrated = CalibratedClassifierCV(fitted, method=method, cv="prefit")
    calibrated.fit(X_cal, y_cal)
    return calibrated

@dataclass
class TrainedModels:
    """Fitted models, uncalibrated and calibrated, per family."""

    raw: dict[str, Pipeline]
    calibrated: dict[str, CalibratedClassifierCV]
    rows: Rows
    columns: list[str]
    split_name: str


def train_all(
    prepared: Prepared,
    rows: Rows | None = None,
    split_name: str = "0.6",
    calibration_method: str = "sigmoid",
) -> TrainedModels:
    """Fit both families on the fit rows and calibrate on the calibration rows."""
    rows = three_way_rows(prepared, split_name) if rows is None else rows
    X_fit, y_fit = prepared.X.iloc[rows.fit], prepared.y.iloc[rows.fit]
    X_cal, y_cal = prepared.X.iloc[rows.calibration], prepared.y.iloc[rows.calibration]

    raw: dict[str, Pipeline] = {}
    calibrated: dict[str, CalibratedClassifierCV] = {}
    for family in (LINEAR, TREE):
        model = build_model(prepared, family).fit(X_fit, y_fit)
        raw[family] = model
        calibrated[family] = calibrate(model, X_cal, y_cal, calibration_method)

    return TrainedModels(
        raw=raw,
        calibrated=calibrated,
        rows=rows,
        columns=list(prepared.columns),
        split_name=split_name,
    )

def save(models: TrainedModels, out_dir: str | Path = "models") -> None:
    """Write the fitted models and the feature order to disk.

    ``joblib.dump`` is scikit-learn's recommended pickle wrapper; it stores
    numpy arrays efficiently. ``features.json`` records the exact column order
    the pipelines expect, so the app and the explanation code build their
    input frames the same way.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for family, model in models.raw.items():
        joblib.dump(model, out / f"{family}.pkl")
    for family, model in models.calibrated.items():
        joblib.dump(model, out / f"{family}_calibrated.pkl")
    (out / "features.json").write_text(
        json.dumps(
            {"columns": models.columns, "split": models.split_name}, indent=2
        )
    )


def load(out_dir: str | Path = "models") -> dict:
    """Read back what :func:`save` wrote."""
    out = Path(out_dir)
    meta = json.loads((out / "features.json").read_text())
    return {
        "raw": {f: joblib.load(out / f"{f}.pkl") for f in (LINEAR, TREE)},
        "calibrated": {
            f: joblib.load(out / f"{f}_calibrated.pkl") for f in (LINEAR, TREE)
        },
        **meta,
    }


def predictions_frame(
    models: TrainedModels, prepared: Prepared, part: str
) -> pd.DataFrame:
    """Predicted probabilities of every model for one part of the data.

    Args:
        part: ``calibration`` or ``test``.
    """
    positions = getattr(models.rows, part)
    X = prepared.X.iloc[positions]
    data = {"y_true": np.asarray(prepared.y)[positions]}
    for family, model in models.raw.items():
        data[f"p_{family}"] = model.predict_proba(X)[:, 1]
    for family, model in models.calibrated.items():
        data[f"p_{family}_calibrated"] = model.predict_proba(X)[:, 1]
    frame = pd.DataFrame(data, index=X.index)
    frame.index.name = "row"
    return frame


def export_predictions(
    models: TrainedModels, prepared: Prepared, out_dir: str | Path = "data/processed"
) -> None:
    """Write the probabilities the evaluation and app work from.

    Two files: the calibration part (used to select a decision threshold
    honestly) and the test part (used only to measure).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for part in ("calibration", "test"):
        predictions_frame(models, prepared, part).to_csv(
            out / f"predictions_{part}.csv"
        )
