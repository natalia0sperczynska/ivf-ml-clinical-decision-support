"""Conversion of the raw R data files into Excel and CSV."""

import re
from pathlib import Path

import pandas as pd
import pyreadr

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def _sanitize_sheet_name(name: str) -> str:
    name = re.sub(r"[:\\\\/\\?\\*\\[\\]]", "_", str(name))
    return name[:31] if len(name) > 31 else name


def _ensure_unique(names):
    seen = {}
    result = []
    for n in names:
        base = n
        if base not in seen:
            seen[base] = 0
            result.append(base)
            continue
        seen[base] += 1
        nn = f"{base}_{seen[base]}"
        while nn in seen:
            seen[base] += 1
            nn = f"{base}_{seen[base]}"
        seen[nn] = 0
        result.append(nn)
    return result


def read_r_file(r_path: str) -> dict[str, pd.DataFrame]:
    """
    Reads an .rda or .rds file and returns a mapping of object_name -> DataFrame.
    Non-tabular objects are skipped; Series are converted to single-column DataFrames.
    """
    result: dict[str, pd.DataFrame] = {}
    read = pyreadr.read_r(r_path)

    items = list(read.items())
    if len(items) == 1 and (items[0][0] is None or str(items[0][0]).lower() == "none"):
        key = Path(r_path).stem
        value = items[0][1]
        items = [(key, value)]

    for name, obj in items:
        if isinstance(obj, pd.DataFrame):
            df = obj
        elif isinstance(obj, pd.Series):
            df = obj.to_frame(name=str(name))
        else:
            continue
        key = str(name) if name is not None else Path(r_path).stem
        result[key] = df.reset_index(drop=True)
    return result


def export_to_excel(dfs: dict[str, pd.DataFrame], excel_path: str) -> None:
    if not dfs:
        raise ValueError("No tabular objects to export to Excel.")
    sheet_names = _ensure_unique([_sanitize_sheet_name(k) for k in dfs])
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        for (name, df), sheet in zip(dfs.items(), sheet_names):
            df.to_excel(writer, index=False, sheet_name=sheet)


def export_to_csvs(
    dfs: dict[str, pd.DataFrame], out_dir: str, prefix: str = ""
) -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for name, df in dfs.items():
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
        fname = f"{prefix}{safe}.csv" if prefix else f"{safe}.csv"
        df.to_csv(str(Path(out_dir) / fname), index=False)


def convert_r_to_excel(r_file_path: str, excel_file_path: str) -> tuple[int, str]:
    """Backwards-compatible simple converter: first table to a single-sheet Excel.
    Returns the number of sheets written and the output path.
    """
    dfs = read_r_file(r_file_path)
    if not dfs:
        raise ValueError(f"No tabular data found in {r_file_path}")
    export_to_excel(dfs, excel_file_path)
    return len(dfs), excel_file_path


def prepare_data(
    data_dir: Path = DEFAULT_DATA_DIR,
    prepared_dir: Path | None = None,
    dataset_file: str = "Systhetic_data.rda",
) -> Path | None:
    """Convert the raw R dataset into an Excel workbook and CSV files.

    Writes ``<prepared_dir>/<dataset stem>.xlsx`` and one CSV per table under
    ``<prepared_dir>/csv/``.

    Args:
        data_dir: Directory with the raw R file.
        prepared_dir: Output directory; defaults to ``<data_dir>/prepared``.
        dataset_file: Name of the .rda/.rds file with the dataset.

    Returns:
        Path of the written workbook, or ``None`` when the input is missing or
        contains no tables.
    """
    data_dir = Path(data_dir)
    prepared_dir = Path(prepared_dir) if prepared_dir else data_dir / "prepared"
    r_path = data_dir / dataset_file
    if not r_path.exists():
        print(f"Dataset file not found: {r_path}")
        return None
    dfs = read_r_file(str(r_path))
    if not dfs:
        print(f"No tabular objects found in {r_path}")
        return None
    prepared_dir.mkdir(parents=True, exist_ok=True)
    excel_path = prepared_dir / f"{r_path.stem}.xlsx"
    export_to_excel(dfs, str(excel_path))
    export_to_csvs(dfs, str(prepared_dir / "csv"), prefix=f"{r_path.stem}__")
    print(f"Dataset: {r_path.name} -> {excel_path} ({len(dfs)} table(s))")
    return excel_path


if __name__ == "__main__":
    prepare_data()
