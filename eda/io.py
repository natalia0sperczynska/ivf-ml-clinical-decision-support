"""Loading of the dataset produced by ``utilis.data_convertor.prepare_data``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class LoadedDataset:
    """Result of :func:`load_dataset`.

    Attributes:
        data: The dataset, or ``None`` when it cannot be used for the EDA.
        message: Human-readable reason or summary.
    """

    data: pd.DataFrame | None
    message: str


def load_excel_sheets(path: Path | str) -> dict[str, pd.DataFrame]:
    """Read every sheet of an Excel workbook into a dict keyed by sheet name."""
    with pd.ExcelFile(path) as workbook:
        return {sheet: workbook.parse(sheet) for sheet in workbook.sheet_names}


def load_dataset(path: Path | str | None, target: str) -> LoadedDataset:
    """Load the first sheet of a prepared workbook and check the target column.

    Args:
        path: Workbook path, usually ``prepare_data(...)``.
        target: Column that must be present.
    """
    if path is None or not Path(path).exists():
        return LoadedDataset(None, f"Dataset file not found: {path}")
    sheets = load_excel_sheets(path)
    if not sheets:
        return LoadedDataset(None, f"Workbook has no sheets: {path}")
    df = next(iter(sheets.values()))
    if target not in df.columns:
        return LoadedDataset(
            None,
            f"Target column {target!r} not found in {path}; "
            f"first columns: {df.columns[:10].tolist()}",
        )
    return LoadedDataset(df, f"Loaded {df.shape[0]} rows x {df.shape[1]} columns")
