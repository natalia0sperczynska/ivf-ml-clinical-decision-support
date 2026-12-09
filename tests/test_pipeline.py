import pickle

import numpy as np
import pandas as pd
import pytest

from eda import FeatureSpec, default_feature_spec, load_config
from preprocessing import cleaned_feature_spec, load_preprocessing_config
from preprocessing.pipeline import build_preprocessor, feature_columns

SPEC = {
    "dose": FeatureSpec("clinical", "g", "continuous"),
    "amh": FeatureSpec("hormonal", "h", "continuous"),
    "oocytes": FeatureSpec("embryological", "e", "count"),
    "rate": FeatureSpec("embryological", "e", "proportion"),
    "regular": FeatureSpec("clinical", "g", "binary"),
    "plan": FeatureSpec(
        "clinical", "g", "nominal", levels=("antagonist", "long", "others")
    ),
}
COLUMNS = list(SPEC)


def _frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "dose": rng.normal(200, 50, n),
            "amh": rng.lognormal(1, 1, n),
            "oocytes": rng.poisson(6, n).astype(float),
            "rate": rng.uniform(0, 1, n),
            "regular": rng.integers(0, 2, n).astype(float),
            "plan": pd.Categorical(rng.choice(["antagonist", "long", "others"], n)),
        }
    )
    df.loc[::7, "amh"] = np.nan
    df.loc[::11, "rate"] = np.nan
    df.loc[::13, "regular"] = np.nan
    return df


def _step(preprocessor, group, name):
    return preprocessor.named_transformers_[group].named_steps[name]


@pytest.mark.parametrize("family", ["linear", "tree"])
def test_every_column_goes_to_exactly_one_group(family):
    pre = build_preprocessor(SPEC, COLUMNS, family, log1p=["amh"])
    assigned = [col for _, _, cols in pre.transformers for col in cols]
    assert sorted(assigned) == sorted(COLUMNS)


def test_default_config_assigns_every_feature_once():
    cfg = load_preprocessing_config()
    target = load_config().target.column
    spec = cleaned_feature_spec(default_feature_spec(), cfg, target)
    # Columns of the cleaned data: the model features plus target and excluded.
    columns = [target, *cfg.features.exclude, *spec]
    features = feature_columns(columns, cfg, target)
    assert target not in features
    assert not set(cfg.features.exclude) & set(features)
    for family in ("linear", "tree"):
        pre = build_preprocessor(spec, features, family, cfg.log1p)
        assigned = [col for _, _, cols in pre.transformers for col in cols]
        assert sorted(assigned) == sorted(features)


def test_linear_output_has_no_missing_values_and_readable_names():
    df = _frame()
    out = build_preprocessor(SPEC, COLUMNS, "linear", ["amh"]).fit_transform(df)
    assert not out.isna().any().any()
    assert {"dose", "amh", "missingindicator_amh", "missingindicator_rate"} <= set(
        out.columns
    )
    assert {"plan_antagonist", "plan_long", "plan_others"} <= set(out.columns)
    assert out["dose"].mean() == pytest.approx(0, abs=1e-9)


def test_tree_output_keeps_missing_values_and_adds_no_indicators():
    df = _frame()
    out = build_preprocessor(SPEC, COLUMNS, "tree").fit_transform(df)
    assert list(out.columns) == COLUMNS
    assert out["amh"].isna().sum() == df["amh"].isna().sum()
    pd.testing.assert_series_equal(out["dose"], df["dose"])
    assert not any("missingindicator" in col for col in out.columns)


def test_fitted_parameters_come_from_training_rows_only():
    df = _frame(400)
    train, test = df.iloc[:300], df.iloc[300:].copy()
    pre = build_preprocessor(SPEC, COLUMNS, "linear", ["amh"]).fit(train)

    imputer = _step(pre, "numeric", "impute")
    numeric = ["dose", "oocytes", "rate"]
    np.testing.assert_allclose(imputer.statistics_, train[numeric].median())
    scaler = _step(pre, "numeric", "scale")
    np.testing.assert_allclose(
        scaler.mean_[:3], train[numeric].fillna(train[numeric].median()).mean()
    )
    log_imputer = _step(pre, "log_numeric", "impute")
    np.testing.assert_allclose(
        log_imputer.statistics_, [np.log1p(train["amh"]).median()]
    )

    # A test set with a very different distribution changes nothing fitted.
    test[["dose", "amh", "oocytes"]] *= 1000
    shifted = pd.concat([train, test])
    refit = build_preprocessor(SPEC, COLUMNS, "linear", ["amh"]).fit(shifted.iloc[:300])
    np.testing.assert_array_equal(
        _step(refit, "numeric", "impute").statistics_, imputer.statistics_
    )
    np.testing.assert_array_equal(
        _step(refit, "numeric", "scale").scale_, scaler.scale_
    )
    assert not np.allclose(imputer.statistics_, shifted[numeric].median())


@pytest.mark.filterwarnings("ignore:Found unknown categories")
def test_unknown_level_does_not_break_either_family():
    df = _frame()
    new = df.iloc[:2].copy()
    new["plan"] = pd.Categorical(["mild", "long"])
    linear = build_preprocessor(SPEC, COLUMNS, "linear").fit(df).transform(new)
    one_hot = ["plan_antagonist", "plan_long", "plan_others"]
    assert linear.iloc[0][one_hot].sum() == 0
    assert linear.iloc[1]["plan_long"] == 1
    tree = build_preprocessor(SPEC, COLUMNS, "tree").fit(df).transform(new)
    assert pd.isna(tree["plan"].iloc[0])
    assert tree["plan"].iloc[1] == "long"


def test_category_levels_do_not_depend_on_levels_seen():
    df = _frame()
    only_long = df[df["plan"] == "long"].copy()
    only_long["plan"] = only_long["plan"].cat.remove_unused_categories()
    pre = build_preprocessor(SPEC, COLUMNS, "tree").fit(df)
    out = pre.transform(only_long)
    assert list(out["plan"].cat.categories) == list(SPEC["plan"].levels)
    assert (out["plan"].cat.codes == 1).all()


def test_log1p_skips_features_dropped_for_an_ablation():
    columns = [col for col in COLUMNS if col != "amh"]
    out = build_preprocessor(SPEC, columns, "linear", ["amh"]).fit_transform(_frame())
    assert "amh" not in out.columns


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"model_family": "forest"}, "unknown model family"),
        ({"columns": [*COLUMNS, "extra"]}, "without a feature specification"),
        ({"log1p": ["typo"]}, "not in the spec"),
        ({"log1p": ["rate"]}, "only for continuous and count"),
    ],
)
def test_build_preprocessor_rejects_invalid_input(kwargs, message):
    args = {"spec": SPEC, "columns": COLUMNS, "model_family": "linear"} | kwargs
    with pytest.raises(ValueError, match=message):
        build_preprocessor(**args)


def test_ordinal_kind_is_rejected():
    spec = SPEC | {"day": FeatureSpec("embryological", "t", "ordinal")}
    with pytest.raises(ValueError, match="cannot handle"):
        build_preprocessor(spec, [*COLUMNS, "day"], "linear")


@pytest.mark.parametrize("family", ["linear", "tree"])
def test_fitted_preprocessor_survives_pickling(family):
    df = _frame()
    pre = build_preprocessor(SPEC, COLUMNS, family, ["amh"]).fit(df)
    restored = pickle.loads(pickle.dumps(pre))
    pd.testing.assert_frame_equal(restored.transform(df), pre.transform(df))
