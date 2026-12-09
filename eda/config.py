"""Loading of the EDA settings from ``config/eda.yaml``."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT_ENV_VAR = "IVF_PROJECT_ROOT"
_MARKER = Path("config") / "eda.yaml"


def find_project_root(start: Path | str | None = None) -> Path:
    """Locate the project root: the directory that contains ``config/eda.yaml``.

    Checked in order: the ``IVF_PROJECT_ROOT`` environment variable, ``start``
    (default: the current working directory) and its parents, then the source
    checkout this package was imported from. The last step alone would point
    into ``site-packages`` after a regular (non-editable) install.

    Raises:
        FileNotFoundError: If no candidate contains ``config/eda.yaml``.
    """
    env = os.environ.get(ROOT_ENV_VAR)
    if env:
        return Path(env).resolve()
    here = Path(start).resolve() if start else Path.cwd()
    source_root = Path(__file__).resolve().parents[1]
    for candidate in (here, *here.parents, source_root):
        if (candidate / _MARKER).is_file():
            return candidate
    raise FileNotFoundError(
        f"No {_MARKER.as_posix()} found above {here} or in {source_root}; "
        f"run from inside the project or set {ROOT_ENV_VAR}."
    )


def config_dir() -> Path:
    """Directory with the YAML configuration files."""
    return find_project_root() / "config"


@dataclass(frozen=True)
class PathsConfig:
    data_dir: Path
    prepared_dir: Path
    dataset_file: str
    feature_spec: Path


@dataclass(frozen=True)
class TargetConfig:
    column: str = "outcome"
    expected_values: tuple[int, ...] = (0, 1)
    ci_level: float = 0.95


@dataclass(frozen=True)
class DistributionConfig:
    skew_threshold: float = 1.0
    min_unique_for_log: int = 10
    correlation_threshold: float = 0.7
    correlation_method: str = "spearman"


@dataclass(frozen=True)
class EdaConfig:
    """All EDA settings; see ``config/eda.yaml`` for the meaning of each value."""

    paths: PathsConfig
    target: TargetConfig
    integer_tolerance: float = 1e-9
    zero_check_kinds: tuple[str, ...] = ("continuous", "count")
    consistency_rules: dict[str, str] = field(default_factory=dict)
    distributions: DistributionConfig = field(default_factory=DistributionConfig)


def _resolve(path: str, root: Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate


def read_yaml(path: Path | str) -> dict:
    """Read a YAML file into a dict."""
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def load_config(path: Path | str | None = None) -> EdaConfig:
    """Read the EDA settings from a YAML file (default: ``config/eda.yaml``).

    Relative paths in ``paths`` are resolved against the project root, so the
    result does not depend on the current working directory.

    Raises:
        ValueError: If ``target.ci_level`` is not in (0, 1).
    """
    root = find_project_root()
    raw = read_yaml(path or root / _MARKER)
    paths = raw["paths"]
    feature_types = raw.get("feature_types", {})
    target = dict(raw.get("target", {}))
    if "expected_values" in target:
        target["expected_values"] = tuple(target["expected_values"])
    target_config = TargetConfig(**target)
    if not 0 < target_config.ci_level < 1:
        raise ValueError(
            f"target.ci_level must be in (0, 1), got {target_config.ci_level}"
        )
    return EdaConfig(
        paths=PathsConfig(
            data_dir=_resolve(paths["data_dir"], root),
            prepared_dir=_resolve(paths["prepared_dir"], root),
            dataset_file=paths["dataset_file"],
            feature_spec=_resolve(paths["feature_spec"], root),
        ),
        target=target_config,
        integer_tolerance=float(feature_types.get("integer_tolerance", 1e-9)),
        zero_check_kinds=tuple(
            feature_types.get("zero_check_kinds", ["continuous", "count"])
        ),
        consistency_rules=dict(raw.get("consistency_rules") or {}),
        distributions=DistributionConfig(**(raw.get("distributions") or {})),
    )
