from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eda import FeatureSpec, default_feature_spec, load_config
from eda.config import find_project_root
from preprocessing import (
    CleaningRule,
    PreprocessingConfig,
    clean,
    cleaned_feature_spec,
    load_preprocessing_config,
)
from preprocessing.config import CleaningConfig, FeatureChanges, TransferTypeSplit

PROJECT_ROOT = find_project_root()
FEATURE_SPEC = default_feature_spec()
TARGET = load_config().target.column

SPEC = {
    "dose": FeatureSpec("clinical", "g", "continuous", zero="missing"),
    "kids": FeatureSpec("clinical", "g", "count", zero="valid"),
    "oocytes": FeatureSpec("embryological", "e", "count", zero="valid"),
    "embryos": FeatureSpec("embryological", "e", "count", zero="valid"),
    "n_trans": FeatureSpec("embryological", "t", "ordinal"),
    "day": FeatureSpec("embryological", "t", "ordinal"),
    "kind": FeatureSpec(
        "embryological", "t", "nominal", levels=("a", "aa", "ab", "b", "bb")
    ),
}

TRANSFER = TransferTypeSplit(
    column="kind",
    count_column="n_trans",
    outputs=("n_a", "n_b"),
    levels={"a": (1, 0), "aa": (2, 0), "ab": (1, 1), "b": (0, 1), "bb": (0, 2)},
)


def _config(rules=(), recode=None, transfer=None, drop=(), **features):
    return PreprocessingConfig(
        reference_splits=Path("unused.rds"),
        ablation_split="0.6",
        cleaning=CleaningConfig(
            zero_missing_to_nan=True,
            rules=tuple(rules),
            recode=recode or {},
            transfer_type=transfer,
        ),
        features=FeatureChanges(drop_after_cleaning=tuple(drop), **features),
    )


@pytest.fixture
def raw():
    return pd.DataFrame(
        {
            "dose": [0.0, 150.0, 0.0, 225.0, 300.0],
            "kids": [0, 1, 0, 2, 0],
            "oocytes": [0, 5, 0, 8, 3],
            "embryos": [0, 2, 1, 4, 0],
            "n_trans": [1, 2, 2, 1, 2],
            "day": [2, 3, 3, 2, 3],
            "kind": ["a", "aa", "ab", "b", "bb"],
        }
    )


def test_zeros_meaning_missing_become_nan_and_valid_zeros_stay(raw):
    out, report = clean(raw, _config(), SPEC)
    assert out["dose"].isna().tolist() == [True, False, True, False, False]
    assert out["kids"].tolist() == [0, 1, 0, 2, 0]
    assert report.loc["zero means missing: dose", "n_rows"] == 2
    assert "zero means missing: kids" not in report.index


def test_to_nan_rule_changes_only_matching_rows(raw):
    rule = CleaningRule(
        "no oocytes", "oocytes == 0 and n_trans > 0", "to_nan", "oocytes"
    )
    out, report = clean(raw, _config([rule]), SPEC)
    assert out["oocytes"].isna().tolist() == [True, False, True, False, False]
    pd.testing.assert_series_equal(out["embryos"], raw["embryos"])
    assert report.loc["no oocytes", "n_rows"] == 2
    assert report.loc["no oocytes", "pct_rows"] == pytest.approx(40)


def test_rule_masks_do_not_depend_on_rule_order(raw):
    # The second rule reads ``oocytes``, which the first one sets to NaN.
    first = CleaningRule("oocytes", "oocytes == 0", "to_nan", "oocytes")
    second = CleaningRule(
        "embryos", "embryos == 0 and oocytes == 0", "to_nan", "embryos"
    )
    forward, _ = clean(raw, _config([first, second]), SPEC)
    backward, _ = clean(raw, _config([second, first]), SPEC)
    pd.testing.assert_frame_equal(forward, backward)
    assert forward["embryos"].isna().tolist() == [True, False, False, False, False]


def test_flag_rule_reports_without_changing_data(raw):
    rule = CleaningRule("more embryos", "embryos > oocytes", "flag")
    out, report = clean(raw, _config([rule]), SPEC)
    pd.testing.assert_series_equal(out["embryos"], raw["embryos"])
    assert report.loc["more embryos", "n_rows"] == 1
    assert report.loc["more embryos", "action"] == "flag"


def test_to_nan_columns_are_float_even_without_matches(raw):
    rule = CleaningRule("never", "oocytes > 100", "to_nan", "oocytes")
    out, report = clean(raw, _config([rule]), SPEC)
    assert out["oocytes"].dtype == "float64"
    assert report.loc["never", "n_rows"] == 0


def test_non_boolean_rule_is_rejected(raw):
    rule = CleaningRule("bad", "oocytes + embryos", "flag")
    with pytest.raises(ValueError, match="boolean"):
        clean(raw, _config([rule]), SPEC)


def test_recode_maps_values_and_rejects_unknown_ones(raw):
    out, _ = clean(raw, _config(recode={"day": {2: 0, 3: 1}}), SPEC)
    assert out["day"].tolist() == [0, 1, 1, 0, 1]
    with pytest.raises(ValueError, match="no mapping for values \\[3\\]"):
        clean(raw, _config(recode={"day": {2: 0}}), SPEC)


def test_transfer_type_is_split_into_counts_and_replaced(raw):
    cfg = _config(transfer=TRANSFER, drop=("kind", "n_trans"))
    out, _ = clean(raw, cfg, SPEC)
    assert out["n_a"].tolist() == [1, 2, 1, 0, 0]
    assert out["n_b"].tolist() == [0, 0, 1, 1, 2]
    assert "kind" not in out.columns
    assert "n_trans" not in out.columns


def test_transfer_type_must_agree_with_number_transferred(raw):
    raw.loc[0, "n_trans"] = 2
    with pytest.raises(ValueError, match="disagrees with n_trans in 1 rows"):
        clean(raw, _config(transfer=TRANSFER), SPEC)


def test_unknown_transfer_type_is_rejected(raw):
    raw.loc[0, "kind"] = "c"
    with pytest.raises(ValueError, match="no counts for levels \\['c'\\]"):
        clean(raw, _config(transfer=TRANSFER), SPEC)


def test_clean_leaves_input_unchanged(raw):
    before = raw.copy()
    clean(raw, _config(transfer=TRANSFER, drop=("kind",)), SPEC)
    pd.testing.assert_frame_equal(raw, before)


def test_cleaned_feature_spec_applies_changes():
    derived = {"n_a": FeatureSpec("embryological", "t", "count")}
    cfg = _config(
        drop=("kind", "n_trans"),
        exclude=("kids",),
        kind_overrides={"day": "binary"},
        derived=derived,
    )
    spec = cleaned_feature_spec(SPEC, cfg, target="dose")
    assert set(spec) == {"oocytes", "embryos", "day", "n_a"}
    assert spec["day"].kind == "binary"
    assert SPEC["day"].kind == "ordinal"


@pytest.mark.parametrize(
    "features, message",
    [
        ({"exclude": ("typo",)}, "not in the spec: \\['typo'\\]"),
        (
            {"derived": {"kids": FeatureSpec("clinical", "g", "count")}},
            "already in the spec",
        ),
    ],
)
def test_cleaned_feature_spec_rejects_unknown_and_clashing_names(features, message):
    with pytest.raises(ValueError, match=message):
        cleaned_feature_spec(SPEC, _config(**features), target="dose")


def _write_config(tmp_path, cleaning):
    path = tmp_path / "preprocessing.yaml"
    path.write_text(
        "paths: {reference_splits: s.rds}\nsplit: {ablation_split: '0.6'}\n" + cleaning,
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    "cleaning, message",
    [
        (
            "cleaning:\n  rules:\n    - {name: r, when: x == 0, action: drop}\n",
            "action",
        ),
        (
            "cleaning:\n  rules:\n    - {name: r, when: x == 0, action: to_nan}\n",
            "column",
        ),
        (
            (
                "cleaning:\n  rules:\n"
                "    - {name: r, when: x == 0, action: flag}\n"
                "    - {name: r, when: x == 1, action: flag}\n"
            ),
            "more than once",
        ),
        (
            (
                "cleaning:\n  transfer_type:\n    column: k\n    outputs: [a, b]\n"
                "    levels: {x: [1]}\n"
            ),
            "1 counts for 2 outputs",
        ),
        ("features:\n  kind_overrides: {x: weird}\n", "unknown kind"),
        ("features:\n  derived: {d: {g: {x: {kind: weird}}}}\n", "unknown kind"),
    ],
)
def test_load_preprocessing_config_validates_cleaning(tmp_path, cleaning, message):
    with pytest.raises(ValueError, match=message):
        load_preprocessing_config(_write_config(tmp_path, cleaning))


def _valid_raw_row():
    row = {}
    for col, feature in FEATURE_SPEC.items():
        row[col] = [feature.levels[0]] if feature.levels else [1]
    row |= {
        "Gn_start": [150.0],
        "Gn_days": [10],
        "E2_basal": [40.0],
        "E2_on_HCG_day": [2000.0],
        "day_embryo_trans": [2],
        "num_embryo_trans": [1],
        "type_embryos_trans_": ["good"],
        "preg_assis_program_": ["ICSI"],
    }
    return pd.DataFrame(row)


def test_default_config_cleans_data_matching_the_spec():
    cfg = load_preprocessing_config()
    out, report = clean(_valid_raw_row(), cfg)
    spec = cleaned_feature_spec(FEATURE_SPEC, cfg, TARGET)
    features = set(out.columns) - {TARGET} - set(cfg.features.exclude)
    assert features == set(spec)
    assert spec["day_embryo_trans"].kind == "binary"
    assert {"n_good_trans", "n_inferior_trans"} <= set(spec)
    assert out["day_embryo_trans"].tolist() == [0]
    assert report["n_rows"].sum() == 0


def test_default_cleaning_on_reference_dataset():
    path = PROJECT_ROOT / "data" / "prepared" / "Systhetic_data.xlsx"
    if not path.exists():
        pytest.skip("prepared dataset not available (data/ is not tracked)")
    raw = pd.read_excel(path)
    out, report = clean(raw, load_preprocessing_config())
    counts = report["n_rows"]
    assert counts["no follicles on HCG day despite a transfer"] == 1397
    assert counts["no 2PN embryos despite a transfer"] == 171
    assert counts["no good embryos but a good embryo transferred"] == 542
    assert counts["zero good-embryo rate but a good embryo transferred"] == 533
    assert counts["zero means missing: Gn_start"] == 247
    assert counts["no follicles in either ovary despite a transfer (left)"] == 6
    assert counts["no follicles in either ovary despite a transfer (right)"] == 6
    assert counts["E2 on HCG day in another unit"] == 17
    assert out["Gn_start"].isna().sum() == 249
    assert np.all(out["n_good_trans"] + out["n_inferior_trans"] >= 1)


def test_log1p_features_are_non_negative_numeric_model_features():
    cfg = load_preprocessing_config()
    spec = cleaned_feature_spec(FEATURE_SPEC, cfg, TARGET)
    assert cfg.log1p
    assert len(set(cfg.log1p)) == len(cfg.log1p)
    for name in cfg.log1p:
        assert name in spec, name
        assert spec[name].kind in {"continuous", "count"}, name


def test_every_model_feature_has_timing_and_modifiable():
    cfg = load_preprocessing_config()
    spec = cleaned_feature_spec(FEATURE_SPEC, cfg, TARGET)
    assert [name for name, f in spec.items() if f.timing is None] == []
    assert [name for name, f in spec.items() if f.modifiable is None] == []
    assert spec["n_good_trans"].timing == "transfer"
    assert spec["n_good_trans"].modifiable is True


@pytest.mark.parametrize(
    "ablation, message",
    [
        ("ablation:\n  variants:\n    - {name: baseline}\n", "not 'baseline'"),
        ("ablation:\n  variants:\n    - {name: a}\n    - {name: a}\n", "unique"),
        ("ablation:\n  variants:\n    - {name: a, families: [forest]}\n", "families"),
    ],
)
def test_load_preprocessing_config_validates_ablation(tmp_path, ablation, message):
    with pytest.raises(ValueError, match=message):
        load_preprocessing_config(_write_config(tmp_path, ablation))
