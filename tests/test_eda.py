import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from eda import (
    BINARY,
    CONTINUOUS,
    COUNT,
    NOMINAL,
    PROPORTION,
    FeatureSpec,
    cast_to_semantic_dtypes,
    correlated_pairs,
    default_feature_spec,
    duplicate_summary,
    exact_zeros,
    features_known_before,
    infer_kind,
    load_config,
    load_dataset,
    load_feature_spec,
    plot_log_histogram,
    plot_paired_differences,
    plot_target_distribution,
    range_violations,
    rule_violations,
    skewness_table,
    target_summary,
    type_summary,
    verify_feature_types,
    wilson_ci,
    z_value,
)
from eda.config import ROOT_ENV_VAR, find_project_root
from utilis.data_convertor import prepare_data

PROJECT_ROOT = find_project_root()
FEATURE_SPEC = default_feature_spec()


@pytest.mark.parametrize(
    "values, expected",
    [
        ([0, 1, 1, 0], BINARY),
        ([0.0, 1.0], BINARY),
        ([0, 2, 5, 3], COUNT),
        ([0.1, 0.5, 1.0], PROPORTION),
        ([22.5, 31.2, 40.0], CONTINUOUS),
        ([-1, 2, 3], CONTINUOUS),
        (["IVF", "ICSI"], NOMINAL),
    ],
)
def test_infer_kind(values, expected):
    assert infer_kind(pd.Series(values)) == expected


def test_infer_kind_tolerates_float_noise_in_proportions():
    assert infer_kind(pd.Series([-6e-16, 0.5, 1.0])) == PROPORTION


def test_default_config_resolves_paths_against_project_root():
    cfg = load_config()
    assert cfg.paths.data_dir == PROJECT_ROOT / "data"
    assert cfg.paths.feature_spec.exists()
    assert cfg.target.column in FEATURE_SPEC
    assert cfg.target.expected_values == (0, 1)


def test_load_config_rejects_invalid_ci_level(tmp_path):
    text = (PROJECT_ROOT / "config" / "eda.yaml").read_text(encoding="utf-8")
    path = tmp_path / "eda.yaml"
    path.write_text(text.replace("ci_level: 0.95", "ci_level: 95"), encoding="utf-8")
    with pytest.raises(ValueError, match="ci_level"):
        load_config(path)


def test_feature_spec_covers_required_domains():
    domains = {feature.domain for feature in FEATURE_SPEC.values()}
    assert {"clinical", "hormonal", "embryological", "target"} <= domains
    assert FEATURE_SPEC["LOV_length"].note == "left ovary, mm"
    assert FEATURE_SPEC["medical_plan_"].levels == ("antagonist", "long", "others")


def test_load_feature_spec_validates_entries(tmp_path):
    path = tmp_path / "features.yaml"
    path.write_text("clinical:\n  g:\n    x: {kind: weird}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown kind"):
        load_feature_spec(path)
    path.write_text(
        "clinical:\n  g:\n    x: {kind: count}\nhormonal:\n  h:\n    x: {kind: count}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="more than once"):
        load_feature_spec(path)


def test_verify_feature_types_flags_mismatch_and_unknown_levels():
    df = pd.DataFrame(
        {
            "outcome": [0, 1, 2],
            "BMI": [20.1, 22.3, 30.0],
            "preg_assis_program_": ["IVF", "ICSI", "GIFT"],
            "unlisted": [1, 2, 3],
        }
    )
    rep = verify_feature_types(df)
    assert not rep.loc["outcome", "type_ok"]
    assert rep.loc["BMI", "type_ok"]
    assert rep.loc["BMI", "domain"] == "clinical"
    assert rep.loc["preg_assis_program_", "unexpected_levels"] == ["GIFT"]
    assert rep.loc["unlisted", "domain"] == "UNSPECIFIED"
    assert "AMH" in rep.attrs["missing_columns"]


def test_type_summary_counts_per_domain():
    spec = {
        "a": FeatureSpec("clinical", "g", "binary"),
        "b": FeatureSpec("clinical", "g", "count"),
        "c": FeatureSpec("hormonal", "h", "continuous"),
    }
    df = pd.DataFrame({"a": [0, 1], "b": [0.5, 1.5], "c": [1.2, 3.4]})
    summary = type_summary(verify_feature_types(df, spec))
    assert summary.loc["clinical", "n_features"] == 2
    assert summary.loc["clinical", "n_type_issues"] == 1
    assert summary.loc["hormonal", "n_type_issues"] == 0


def test_cast_to_semantic_dtypes():
    df = pd.DataFrame(
        {"outcome": [0.0, 1.0], "medical_plan_": ["long", "others"], "BMI": [20, 21]}
    )
    out = cast_to_semantic_dtypes(df)
    assert out["outcome"].dtype == "int8"
    assert isinstance(out["medical_plan_"].dtype, pd.CategoricalDtype)
    assert out["BMI"].dtype == "float64"
    assert df["outcome"].dtype == "float64"


def test_wilson_ci_brackets_proportion():
    lo, hi = wilson_ci(30, 100)
    assert lo < 0.3 < hi
    assert lo == pytest.approx(0.2189, abs=1e-3)
    assert hi == pytest.approx(0.3958, abs=1e-3)


def test_z_value():
    assert z_value(0.95) == pytest.approx(1.95996, abs=1e-4)
    assert z_value(0.99) > z_value(0.95)
    with pytest.raises(ValueError):
        z_value(1.5)


def test_target_summary():
    s = target_summary(pd.DataFrame({"outcome": [0, 0, 0, 1]}))
    assert s["is_valid"] is True
    assert s["prevalence"] == 0.25
    assert s["imbalance_ratio_neg_to_pos"] == 3
    assert s["majority_baseline_accuracy"] == 0.75


@pytest.mark.parametrize(
    "values", [[0, 1, 2], [0, 0, 0], [0, 1, None]], ids=["extra", "one", "nan"]
)
def test_target_summary_flags_invalid_target(values):
    assert target_summary(pd.DataFrame({"outcome": values}))["is_valid"] is False


def test_plot_target_distribution_returns_figure():
    fig = plot_target_distribution(pd.DataFrame({"outcome": [0, 1, 1]}))
    assert isinstance(fig, Figure)
    plt.close(fig)


def test_load_dataset_reports_missing_file(tmp_path):
    result = load_dataset(tmp_path / "absent.xlsx", "outcome")
    assert result.data is None
    assert "not found" in result.message


def test_load_dataset_reports_missing_target(tmp_path):
    path = tmp_path / "data.xlsx"
    pd.DataFrame({"x": [1, 2]}).to_excel(path, index=False)
    result = load_dataset(path, "outcome")
    assert result.data is None
    assert "'outcome' not found" in result.message


def test_load_dataset_reads_first_sheet(tmp_path):
    path = tmp_path / "data.xlsx"
    pd.DataFrame({"outcome": [0, 1], "x": [1, 2]}).to_excel(path, index=False)
    assert load_dataset(path, "outcome").data.shape == (2, 2)


def test_prepare_data_returns_none_without_input(tmp_path):
    assert prepare_data(data_dir=tmp_path) is None


def test_cast_uses_same_integer_tolerance_as_inference():
    spec = {"n": FeatureSpec("clinical", "g", "count")}
    df = pd.DataFrame({"n": [1.0, 2.0 + 1e-7]})
    assert cast_to_semantic_dtypes(df, spec, tol=1e-9)["n"].dtype == "float64"
    assert cast_to_semantic_dtypes(df, spec, tol=1e-6)["n"].dtype == "int64"


def test_cast_clips_only_noise_in_proportions():
    spec = {"r": FeatureSpec("embryological", "g", "proportion")}
    df = pd.DataFrame({"r": [-6e-16, 0.5, 1.0 + 1e-12, -0.2]})
    out = cast_to_semantic_dtypes(df, spec)
    assert out["r"].tolist() == [0.0, 0.5, 1.0, -0.2]
    assert df["r"].iloc[0] < 0


def test_exact_zeros_reports_zero_meaning():
    spec = {
        "dose": FeatureSpec("clinical", "g", "continuous", zero="missing"),
        "fluid": FeatureSpec("clinical", "g", "continuous", zero="valid"),
        "kids": FeatureSpec("clinical", "g", "count", zero="valid"),
        "x": FeatureSpec("undocumented", "g", "continuous"),
        "bmi": FeatureSpec("clinical", "g", "continuous", zero="missing"),
    }
    df = pd.DataFrame(
        {
            "dose": [0.0, 150.0, 0.0, 75.0],
            "fluid": [0.0, 0.0, 0.0, 5.5],
            "kids": [0, 0, 1, 2],
            "x": [0.0, 1.5, 2.5, 3.5],
            "bmi": [20.5] * 4,
        }
    )
    types = verify_feature_types(df, spec)
    zeros = exact_zeros(types, spec=spec)
    assert zeros.index.tolist() == ["dose", "x", "fluid"]
    assert zeros["zero_meaning"].tolist() == ["missing", "unknown", "valid"]
    assert zeros.loc["dose", "pct_zero"] == 50.0
    assert exact_zeros(types, ["count"], spec).index.tolist() == ["kids"]


def test_default_config_checks_zeros_in_counts_too():
    assert set(load_config().zero_check_kinds) == {"continuous", "count"}


def test_range_violations_skip_zeros_coded_as_missing():
    spec = {
        "dose": FeatureSpec(
            "clinical", "g", "continuous", zero="missing", bounds=(37.5, 450.0)
        ),
        "years": FeatureSpec(
            "clinical", "g", "continuous", zero="valid", bounds=(1.0, 30.0)
        ),
        "free": FeatureSpec("clinical", "g", "continuous"),
    }
    df = pd.DataFrame(
        {
            "dose": [0.0, 4.0, 150.0, 600.0],
            "years": [0.0, 2.0, 3.0, 4.0],
            "free": [1.0, 2.0, 3.0, 4.0],
        }
    )
    report = range_violations(df, spec)
    assert report.index.tolist() == ["dose", "years"]
    assert report.loc["dose", "n_below"] == 1
    assert report.loc["dose", "values_below"] == [4.0]
    assert report.loc["dose", "values_above"] == [600.0]
    assert report.loc["years", "n_below"] == 1


def test_rule_violations_counts_rows():
    df = pd.DataFrame({"start": [0, 150, 0], "total": [900, 1800, 0]})
    report = rule_violations(df, {"zero start": "start == 0 and total > 0"})
    assert report.loc["zero start", "n_rows"] == 1
    assert report.loc["zero start", "pct_rows"] == pytest.approx(100 / 3)
    with pytest.raises(ValueError, match="boolean"):
        rule_violations(df, {"bad": "start + total"})


def test_default_rules_are_valid_against_spec_columns():
    rules = load_config().consistency_rules
    assert rules
    df = pd.DataFrame(
        {col: [1] for col, f in FEATURE_SPEC.items() if f.kind != "nominal"}
        | {"preg_assis_program_": ["ICSI"], "type_embryos_trans_": ["good"]}
    )
    assert len(rule_violations(df, rules)) == len(rules)


def test_load_feature_spec_validates_zero_and_range(tmp_path):
    path = tmp_path / "features.yaml"
    path.write_text("c:\n  g:\n    x: {kind: count, zero: maybe}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="zero meaning"):
        load_feature_spec(path)
    path.write_text("c:\n  g:\n    x: {kind: count, range: [5, 1]}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="range"):
        load_feature_spec(path)


def test_feature_spec_zero_meanings():
    assert FEATURE_SPEC["pelvic_fluid"].zero == "valid"
    assert FEATURE_SPEC["infertility_years"].zero == "valid"
    assert FEATURE_SPEC["Gn_start"].zero == "missing"
    assert FEATURE_SPEC["pre_treat_a"].zero == "unknown"
    assert FEATURE_SPEC["Gn_start"].bounds == (37.5, 450.0)


def test_find_project_root_from_subdirectory_and_env(tmp_path, monkeypatch):
    monkeypatch.delenv(ROOT_ENV_VAR, raising=False)
    assert find_project_root(PROJECT_ROOT / "notebooks") == PROJECT_ROOT
    monkeypatch.setenv(ROOT_ENV_VAR, str(tmp_path))
    assert find_project_root() == tmp_path.resolve()


def test_import_does_not_read_feature_spec():
    import subprocess
    import sys

    code = (
        "import eda.feature_spec as fs, eda;"
        "assert fs.default_feature_spec.cache_info().currsize == 0"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=PROJECT_ROOT)


def test_duplicate_summary_counts_conflicting_labels():
    df = pd.DataFrame({"a": [1, 1, 1, 2], "b": [0, 0, 0, 5], "outcome": [0, 0, 1, 1]})
    summary = duplicate_summary(df, "outcome")
    assert summary["n_duplicate_rows"] == 1
    assert summary["n_duplicate_features"] == 2
    assert summary["n_conflicting_groups"] == 1
    clean_df = pd.DataFrame({"a": [1, 2], "outcome": [0, 1]})
    assert duplicate_summary(clean_df, "outcome")["n_conflicting_groups"] == 0


def test_skewness_table_proposes_log1p_only_where_it_helps():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "lognormal": rng.lognormal(0, 1, 500),
            "symmetric": rng.normal(10, 1, 500),
            "few_values": rng.choice([0, 0, 0, 0, 1, 5], 500),
            "negative": -rng.lognormal(0, 1, 500),
        }
    )
    table = skewness_table(df, df.columns, threshold=1.0, min_unique=10)
    assert table.loc["lognormal", "log1p_helps"]
    assert not table.loc["symmetric", "log1p_helps"]
    assert not table.loc["few_values", "log1p_helps"]
    assert not table.loc["negative", "log1p_helps"]
    assert np.isnan(table.loc["negative", "skew_log1p"])


def test_correlated_pairs_reports_each_pair_once():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    df = pd.DataFrame({"x": x, "y": 2 * x + 1, "z": -x, "noise": rng.normal(size=200)})
    df.loc[:9, "y"] = np.nan
    pairs = correlated_pairs(df, df.columns, threshold=0.9)
    assert len(pairs) == 3
    assert set(zip(pairs["feature_a"], pairs["feature_b"])) == {
        ("x", "y"),
        ("x", "z"),
        ("y", "z"),
    }
    assert pairs.loc[pairs["feature_b"] == "y", "n_rows"].item() == 190
    assert pairs["correlation"].abs().min() == pytest.approx(1.0)


def test_plot_log_histogram_skips_non_positive_values():
    series = pd.Series([0.0, -1.0, np.nan, 0.5, 2.0, 2000.0], name="E2")
    fig = plot_log_histogram(series, threshold=100)
    assert isinstance(fig, Figure)
    assert fig.axes[0].get_xscale() == "log"
    plt.close(fig)


def test_default_distribution_settings():
    dist = load_config().distributions
    assert dist.correlation_method in {"pearson", "spearman", "kendall"}
    assert dist.skew_threshold > 0
    assert dist.min_unique_for_log >= 2


def test_load_feature_spec_validates_timing_and_modifiable(tmp_path):
    path = tmp_path / "features.yaml"
    path.write_text("c:\n  g:\n    x: {kind: count, timing: later}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown timing"):
        load_feature_spec(path)
    path.write_text(
        "c:\n  g:\n    x: {kind: count, modifiable: yes please}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="modifiable"):
        load_feature_spec(path)


def test_features_known_before_follows_the_cycle():
    spec = {
        "age": FeatureSpec("clinical", "g", "continuous", timing="pre_treatment"),
        "dose": FeatureSpec("clinical", "g", "continuous", timing="stimulation"),
        "oocytes": FeatureSpec("embryological", "e", "count", timing="laboratory"),
        "n_trans": FeatureSpec("embryological", "t", "count", timing="transfer"),
    }
    assert features_known_before(spec, "pre_treatment") == []
    assert features_known_before(spec, "laboratory") == ["age", "dose"]
    assert features_known_before(spec, "laboratory", inclusive=True) == [
        "age",
        "dose",
        "oocytes",
    ]
    with pytest.raises(ValueError, match="unknown timing"):
        features_known_before(spec, "later")
    spec["unknown"] = FeatureSpec("undocumented", "u", "continuous")
    with pytest.raises(ValueError, match="without a timing"):
        features_known_before(spec, "transfer")


def test_feature_spec_timing_and_modifiable():
    assert FEATURE_SPEC["BMI"].modifiable is True
    assert FEATURE_SPEC["age_female"].modifiable is False
    assert FEATURE_SPEC["Gn_start"].modifiable is True
    assert FEATURE_SPEC["Gn_days"].modifiable is False
    assert FEATURE_SPEC["Gn_total"].modifiable is False
    assert FEATURE_SPEC["medical_plan_"].timing == "stimulation"
    assert FEATURE_SPEC["num_embroy_mature"].timing == "laboratory"
    assert FEATURE_SPEC["pre_treat_a"].timing is None


def test_plot_paired_differences_draws_one_panel_per_family():
    index = pd.MultiIndex.from_tuples(
        [("base", "linear"), ("v", "linear"), ("base", "tree"), ("v", "tree")],
        names=["variant", "family"],
    )
    report = pd.DataFrame(
        {
            "mean_diff": [np.nan, 0.01, np.nan, -0.02],
            "ci_low": [np.nan, -0.01, np.nan, -0.05],
            "ci_high": [np.nan, 0.03, np.nan, 0.01],
        },
        index=index,
    )
    fig = plot_paired_differences(report)
    assert [ax.get_title(loc="left") for ax in fig.axes] == ["linear", "tree"]
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == ["v"]
    plt.close(fig)
