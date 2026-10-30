import re
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import pyreadr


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


def read_r_file(r_path: str) -> Dict[str, pd.DataFrame]:
    """
    Reads an .rda or .rds file and returns a mapping of object_name -> DataFrame.
    Non-tabular objects are skipped; Series are converted to single-column DataFrames.
    """
    result: Dict[str, pd.DataFrame] = {}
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
            # Try to coerce simple objects to DataFrame
            try:
                df = pd.DataFrame(obj)
                if df.empty:
                    continue
            except Exception:
                continue
        result[str(name) if name is not None else Path(r_path).stem] = df.reset_index(drop=True)
    return result


def export_to_excel(dfs: Dict[str, pd.DataFrame], excel_path: str) -> None:
    if not dfs:
        raise ValueError("No tabular objects to export to Excel.")
    sheet_names = _ensure_unique([_sanitize_sheet_name(k) for k in dfs.keys()])
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        for (name, df), sheet in zip(dfs.items(), sheet_names):
            df.to_excel(writer, index=False, sheet_name=sheet)


def export_to_csvs(dfs: Dict[str, pd.DataFrame], out_dir: str, prefix: str = "") -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for name, df in dfs.items():
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
        fname = f"{prefix}{safe}.csv" if prefix else f"{safe}.csv"
        df.to_csv(str(Path(out_dir) / fname), index=False)


def convert_r_to_excel(r_file_path: str, excel_file_path: str) -> Tuple[int, str]:
    """Backwards-compatible simple converter: first table to a single-sheet Excel.
    Returns the number of sheets written and the output path.
    """
    dfs = read_r_file(r_file_path)
    if not dfs:
        raise ValueError(f"No tabular data found in {r_file_path}")
    export_to_excel(dfs, excel_file_path)
    return len(dfs), excel_file_path


def prepare_data():
    """
    Prepares data for analysis from provided R files:
    - data/Systhetic_data.rda
    - data/train_test_index_ls_Systhetic_data.rds

    Exports:
    - Excel files with multiple sheets under data/prepared/
    - CSV files for each table under data/prepared/csv/
    """
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"
    out_dir = data_dir / "prepared"
    out_csv_dir = out_dir / "csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv_dir.mkdir(parents=True, exist_ok=True)

    inputs = [
        data_dir / "Synthetic_data.rda",
        data_dir / "train_test_index_ls_Synthetic_data.rds",
    ]

    for r_path in inputs:
        if not r_path.exists():
            print(f"Warning: input file not found: {r_path}")
            continue
        print(f"Reading {r_path} ...")
        dfs = read_r_file(str(r_path))
        if not dfs:
            print(f"No tabular objects found in {r_path}, skipping.")
            continue
        base = r_path.stem
        excel_path = out_dir / f"{base}.xlsx"
        print(f"Writing Excel: {excel_path}")
        export_to_excel(dfs, str(excel_path))
        print(f"Writing CSVs to {out_csv_dir}")
        export_to_csvs(dfs, str(out_csv_dir), prefix=f"{base}__")
        print(f"Done: {base} -> {len(dfs)} table(s)")


if __name__ == "__main__":
    prepare_data()
