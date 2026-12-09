"""Reference train/test splits from Wu et al. (2025).

An R list keyed by the training fraction ("0.6", "0.7", "0.8"), each with
1-based ``train_index`` and ``test_index``. Converted to 0-based positions.

The indices refer to the row order of the R object. They are applied to the
dataset loaded from the Excel file made by ``prepare_data``, which keeps that
order; ``tests/test_preprocessing.py`` checks it when the data is available.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import rdata

from eda.target import wilson_ci, z_value

TRAIN_KEY = "train_index"
TEST_KEY = "test_index"


@dataclass(frozen=True)
class Split:
    """One train/test split as sorted 0-based row positions."""

    name: str
    train: np.ndarray
    test: np.ndarray


def _to_positions(name: str, key: str, values: object) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"split {name}: {key} must be a non-empty vector")
    if not np.issubdtype(arr.dtype, np.number) or np.any(arr != np.round(arr)):
        raise ValueError(f"split {name}: {key} must hold integers")
    arr = arr.astype(np.int64)
    if arr.min() < 1:
        raise ValueError(f"split {name}: {key} must be 1-based, found {arr.min()}")
    if np.unique(arr).size != arr.size:
        raise ValueError(f"split {name}: {key} has duplicate rows")
    return np.sort(arr - 1)


def splits_from_mapping(raw: Mapping) -> dict[str, Split]:
    """Convert ``{name: {train_index, test_index}}`` with 1-based R indices.

    Raises:
        ValueError: If a split lacks a key, holds non-integer, non-positive or
            duplicate indices, or has rows in both its train and test part.
    """
    splits: dict[str, Split] = {}
    for name, parts in raw.items():
        name = str(name)
        parts = {str(key): value for key, value in parts.items()}
        missing = {TRAIN_KEY, TEST_KEY} - parts.keys()
        if missing:
            raise ValueError(f"split {name}: missing {sorted(missing)}")
        train = _to_positions(name, TRAIN_KEY, parts[TRAIN_KEY])
        test = _to_positions(name, TEST_KEY, parts[TEST_KEY])
        if np.intersect1d(train, test).size:
            raise ValueError(f"split {name}: rows in both train and test")
        splits[name] = Split(name, train, test)
    if not splits:
        raise ValueError("no splits found")
    return splits


def read_reference_splits(path: Path | str, n_rows: int) -> dict[str, Split]:
    """Read the reference splits from an ``.rds`` file and validate them.

    Args:
        path: The ``.rds`` file with the R list of splits.
        n_rows: Number of rows in the dataset the indices refer to.

    Raises:
        ValueError: If a split is malformed (see :func:`splits_from_mapping`)
            or its train and test parts do not cover exactly ``n_rows`` rows.
    """
    splits = splits_from_mapping(rdata.read_rds(path))
    for split in splits.values():
        covered = np.union1d(split.train, split.test)
        if covered.size != n_rows or covered[-1] != n_rows - 1:
            raise ValueError(
                f"split {split.name}: train and test cover {covered.size} rows "
                f"up to position {covered[-1]}, the dataset has {n_rows}"
            )
    return splits


def design_rows(splits: Mapping[str, Split], name: str) -> np.ndarray:
    """Training rows of split ``name`` to use for design decisions.

    Raises:
        KeyError: If there is no split ``name``.
        ValueError: If these rows overlap the test part of any split, so a
            decision made on them would be fitted to that test set.
    """
    rows = splits[name].train
    for other in splits.values():
        if np.intersect1d(rows, other.test).size:
            raise ValueError(
                f"training rows of split {name} overlap the test rows of "
                f"split {other.name}"
            )
    return rows


def split_summary(
    y: pd.Series, splits: Mapping[str, Split], ci_level: float = 0.95
) -> pd.DataFrame:
    """Size and prevalence of the positive class in every train and test part.

    The reference splits need not be stratified, so the prevalence is reported
    with a Wilson interval rather than asserted.

    Args:
        y: Binary target, in the row order the split positions refer to.
        splits: Output of :func:`read_reference_splits`.
        ci_level: Confidence level of the prevalence interval.
    """
    values = np.asarray(y)
    z = z_value(ci_level)
    rows = []
    for split in splits.values():
        for part, positions in (("train", split.train), ("test", split.test)):
            n_pos = int(values[positions].sum())
            low, high = wilson_ci(n_pos, positions.size, z)
            rows.append(
                {
                    "split": split.name,
                    "part": part,
                    "n_rows": positions.size,
                    "n_positive": n_pos,
                    "prevalence": n_pos / positions.size,
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    return pd.DataFrame(rows).set_index(["split", "part"])


def splits_frame(splits: Mapping[str, Split]) -> pd.DataFrame:
    """All splits in long format: one row per split, part and 0-based row."""
    frames = [
        pd.DataFrame({"split": split.name, "part": part, "row": positions})
        for split in splits.values()
        for part, positions in (("train", split.train), ("test", split.test))
    ]
    return pd.concat(frames, ignore_index=True)
