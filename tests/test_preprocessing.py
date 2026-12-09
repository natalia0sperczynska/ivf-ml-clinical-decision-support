import numpy as np
import pandas as pd
import pytest
import rdata

from eda.config import find_project_root
from preprocessing import (
    design_rows,
    load_preprocessing_config,
    read_reference_splits,
    split_summary,
    splits_frame,
    splits_from_mapping,
)

PROJECT_ROOT = find_project_root()


def _r_split(train, test):
    return {
        "train_index": np.asarray(train, dtype=np.int32),
        "test_index": np.asarray(test, dtype=np.int32),
    }


@pytest.fixture
def nested_splits():
    # 1-based R indices over 6 rows; the training parts are nested.
    return {
        "0.5": _r_split([1, 2, 3], [4, 5, 6]),
        "0.67": _r_split([1, 2, 3, 4], [5, 6]),
    }


def test_load_preprocessing_config_resolves_paths():
    cfg = load_preprocessing_config()
    assert cfg.reference_splits.is_absolute()
    assert cfg.reference_splits.parent == PROJECT_ROOT / "data"
    assert cfg.ablation_split == "0.6"


def test_splits_from_mapping_converts_to_zero_based(nested_splits):
    splits = splits_from_mapping(nested_splits)
    assert list(splits) == ["0.5", "0.67"]
    np.testing.assert_array_equal(splits["0.5"].train, [0, 1, 2])
    np.testing.assert_array_equal(splits["0.5"].test, [3, 4, 5])


@pytest.mark.parametrize(
    "split, message",
    [
        ({"train_index": [1, 2]}, "missing"),
        (_r_split([1, 2], [2, 3]), "both train and test"),
        (_r_split([0, 1], [2, 3]), "1-based"),
        (_r_split([1, 1], [2, 3]), "duplicate"),
        ({"train_index": [1.5], "test_index": [2]}, "integers"),
        (_r_split([], [1]), "non-empty"),
    ],
)
def test_splits_from_mapping_rejects_malformed_splits(split, message):
    with pytest.raises(ValueError, match=message):
        splits_from_mapping({"s": split})


def test_read_reference_splits_round_trips_rds(tmp_path, nested_splits):
    path = tmp_path / "splits.rds"
    rdata.write_rds(path, nested_splits)
    splits = read_reference_splits(path, n_rows=6)
    np.testing.assert_array_equal(splits["0.67"].train, [0, 1, 2, 3])


@pytest.mark.parametrize("n_rows", [5, 7])
def test_read_reference_splits_requires_full_coverage(tmp_path, nested_splits, n_rows):
    path = tmp_path / "splits.rds"
    rdata.write_rds(path, nested_splits)
    with pytest.raises(ValueError, match="cover"):
        read_reference_splits(path, n_rows=n_rows)


def test_design_rows_must_be_disjoint_from_every_test_set(nested_splits):
    splits = splits_from_mapping(nested_splits)
    np.testing.assert_array_equal(design_rows(splits, "0.5"), [0, 1, 2])
    # Row 3 is in the training part of 0.67 but in the test part of 0.5.
    with pytest.raises(ValueError, match="overlap the test rows of split 0.5"):
        design_rows(splits, "0.67")


def test_split_summary_reports_prevalence_with_ci(nested_splits):
    splits = splits_from_mapping(nested_splits)
    y = pd.Series([1, 0, 0, 1, 1, 0])
    summary = split_summary(y, splits)
    row = summary.loc[("0.5", "test")]
    assert row["n_rows"] == 3
    assert row["n_positive"] == 2
    assert row["prevalence"] == pytest.approx(2 / 3)
    assert row["ci_low"] < row["prevalence"] < row["ci_high"]
    assert summary.loc[("0.67", "train"), "n_positive"] == 2


def test_reference_splits_file():
    cfg = load_preprocessing_config()
    if not cfg.reference_splits.exists():
        pytest.skip("reference splits file not available (data/ is not tracked)")
    splits = read_reference_splits(cfg.reference_splits, n_rows=5000)
    assert set(splits) == {"0.6", "0.7", "0.8"}
    assert {name: s.test.size for name, s in splits.items()} == {
        "0.6": 2000,
        "0.7": 1500,
        "0.8": 1000,
    }
    rows = design_rows(splits, cfg.ablation_split)
    assert rows.size == 3000


def test_splits_frame_lists_every_row_once_per_split(nested_splits):
    frame = splits_frame(splits_from_mapping(nested_splits))
    assert list(frame.columns) == ["split", "part", "row"]
    assert len(frame) == 12
    per_split = frame.groupby("split")["row"].apply(sorted)
    assert all(rows == list(range(6)) for rows in per_split)


def test_load_preprocessing_config_resolves_processed_dir():
    assert (
        load_preprocessing_config().processed_dir == PROJECT_ROOT / "data" / "processed"
    )


def test_excel_keeps_the_row_order_of_the_r_data():
    import pyreadr

    rda = PROJECT_ROOT / "data" / "Systhetic_data.rda"
    xlsx = PROJECT_ROOT / "data" / "prepared" / "Systhetic_data.xlsx"
    if not (rda.exists() and xlsx.exists()):
        pytest.skip("dataset not available (data/ is not tracked)")
    r_data = next(iter(pyreadr.read_r(rda).values())).reset_index(drop=True)
    excel = pd.read_excel(xlsx)
    assert list(excel.columns) == list(r_data.columns)
    for col in r_data.columns:
        if pd.api.types.is_numeric_dtype(r_data[col]):
            np.testing.assert_allclose(excel[col], r_data[col], err_msg=col)
        else:
            assert (excel[col].astype(str) == r_data[col].astype(str)).all(), col
