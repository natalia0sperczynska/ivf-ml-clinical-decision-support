"""Expected semantic types of the IVF features.

The specification itself lives in ``config/features.yaml``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from eda.config import config_dir, read_yaml

BINARY = "binary"
COUNT = "count"
ORDINAL = "ordinal"
CONTINUOUS = "continuous"
PROPORTION = "proportion"
NOMINAL = "nominal"
KINDS = frozenset({BINARY, COUNT, ORDINAL, CONTINUOUS, PROPORTION, NOMINAL})

COMPATIBLE_KINDS: dict[str, set[str]] = {
    BINARY: {BINARY},
    COUNT: {COUNT, BINARY},
    ORDINAL: {COUNT, BINARY},
    CONTINUOUS: {CONTINUOUS, COUNT, PROPORTION},
    PROPORTION: {PROPORTION, BINARY},
    NOMINAL: {NOMINAL},
}
"""Observed kinds that are acceptable for each expected kind."""

RECOMMENDED_DTYPE: dict[str, str] = {
    BINARY: "int8",
    COUNT: "int64",
    ORDINAL: "int64",
    CONTINUOUS: "float64",
    PROPORTION: "float64",
    NOMINAL: "category",
}
"""Pandas storage dtype recommended for each semantic kind."""

ZERO_MISSING = "missing"
ZERO_VALID = "valid"
ZERO_UNKNOWN = "unknown"
ZERO_MEANINGS = frozenset({ZERO_MISSING, ZERO_VALID})
"""Values allowed for ``zero`` in the YAML; an omitted ``zero`` is unknown."""


@dataclass(frozen=True)
class FeatureSpec:
    """Expected properties of a single column.

    Attributes:
        domain: Top-level variable domain (clinical, hormonal, embryological...).
        group: Subgroup within the domain.
        kind: Expected semantic kind (one of the kind constants).
        levels: Documented levels of a nominal feature.
        note: Unit or short description.
        zero: Meaning of an exact zero: missing, valid or unknown.
        bounds: Clinically plausible ``(low, high)`` range, if known.
    """

    domain: str
    group: str
    kind: str
    levels: tuple[str, ...] | None = None
    note: str = ""
    zero: str = ZERO_UNKNOWN
    bounds: tuple[float, float] | None = None


def _parse_bounds(name: str, values: object) -> tuple[float, float] | None:
    if values is None:
        return None
    if not isinstance(values, list) or len(values) != 2:
        raise ValueError(f"{name}: range must be [low, high], got {values!r}")
    low, high = float(values[0]), float(values[1])
    if low > high:
        raise ValueError(f"{name}: range low {low} is above high {high}")
    return low, high


def load_feature_spec(path: Path | str | None = None) -> dict[str, FeatureSpec]:
    """Read the ``domain -> group -> feature`` specification from a YAML file.

    Args:
        path: YAML file; defaults to ``config/features.yaml`` in the project.

    Raises:
        ValueError: If a feature has an unknown kind or zero meaning, an
            invalid range, or appears twice.
    """
    return parse_feature_spec(read_yaml(path or config_dir() / "features.yaml"))


def parse_feature_spec(raw: dict) -> dict[str, FeatureSpec]:
    """Parse a ``domain -> group -> feature`` mapping, as in ``features.yaml``.

    Raises:
        ValueError: If a feature has an unknown kind or zero meaning, an
            invalid range, or appears twice.
    """
    spec: dict[str, FeatureSpec] = {}
    for domain, groups in raw.items():
        for group, features in groups.items():
            for name, values in features.items():
                if name in spec:
                    raise ValueError(f"{name}: defined more than once")
                levels = values.get("levels")
                feature = FeatureSpec(
                    domain=domain,
                    group=group,
                    kind=values["kind"],
                    levels=tuple(str(level) for level in levels) if levels else None,
                    note=str(values.get("note", "")),
                    zero=values.get("zero", ZERO_UNKNOWN),
                    bounds=_parse_bounds(name, values.get("range")),
                )
                if feature.kind not in KINDS:
                    raise ValueError(f"{name}: unknown kind {feature.kind!r}")
                if feature.zero not in ZERO_MEANINGS | {ZERO_UNKNOWN}:
                    raise ValueError(f"{name}: unknown zero meaning {feature.zero!r}")
                spec[name] = feature
    return spec


@lru_cache(maxsize=1)
def default_feature_spec() -> dict[str, FeatureSpec]:
    """Specification from ``config/features.yaml``, read on first use.

    Reading lazily keeps ``import eda`` working when the file is absent.
    """
    return load_feature_spec()
