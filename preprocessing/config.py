"""Loading of the preprocessing settings from ``config/preprocessing.yaml``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from eda.config import find_project_root, read_yaml

CONFIG_FILE = Path("config") / "preprocessing.yaml"


@dataclass(frozen=True)
class PreprocessingConfig:
    """All preprocessing settings; see ``config/preprocessing.yaml``."""

    reference_splits: Path
    ablation_split: str


def load_preprocessing_config(path: Path | str | None = None) -> PreprocessingConfig:
    """Read the preprocessing settings (default: ``config/preprocessing.yaml``).

    Relative paths are resolved against the project root.
    """
    root = find_project_root()
    raw = read_yaml(path or root / CONFIG_FILE)
    splits = Path(raw["paths"]["reference_splits"])
    return PreprocessingConfig(
        reference_splits=splits if splits.is_absolute() else root / splits,
        ablation_split=str(raw["split"]["ablation_split"]),
    )
