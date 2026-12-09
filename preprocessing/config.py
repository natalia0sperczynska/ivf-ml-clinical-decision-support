"""Loading of the preprocessing settings from ``config/preprocessing.yaml``."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from eda.config import find_project_root, read_yaml
from eda.feature_spec import KINDS, FeatureSpec, parse_feature_spec

CONFIG_FILE = Path("config") / "preprocessing.yaml"

TO_NAN = "to_nan"
FLAG = "flag"
ACTIONS = frozenset({TO_NAN, FLAG})


@dataclass(frozen=True)
class CleaningRule:
    """A row-wise rule: ``when`` is a ``DataFrame.eval`` expression that is True
    for a violating row; ``to_nan`` sets ``column`` to NaN there, ``flag`` only
    reports the rows."""

    name: str
    when: str
    action: str
    column: str | None = None


@dataclass(frozen=True)
class TransferTypeSplit:
    """Split of a nominal transfer type into one count per embryo quality."""

    column: str
    count_column: str | None
    outputs: tuple[str, ...]
    levels: dict[str, tuple[int, ...]]


@dataclass(frozen=True)
class CleaningConfig:
    zero_missing_to_nan: bool = True
    rules: tuple[CleaningRule, ...] = ()
    recode: dict[str, dict] = field(default_factory=dict)
    transfer_type: TransferTypeSplit | None = None


@dataclass(frozen=True)
class FeatureChanges:
    """Changes to the feature specification made by the cleaning."""

    exclude: tuple[str, ...] = ()
    drop_after_cleaning: tuple[str, ...] = ()
    kind_overrides: dict[str, str] = field(default_factory=dict)
    derived: dict[str, FeatureSpec] = field(default_factory=dict)


@dataclass(frozen=True)
class PreprocessingConfig:
    """All preprocessing settings; see ``config/preprocessing.yaml``."""

    reference_splits: Path
    ablation_split: str
    processed_dir: Path | None = None
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)
    features: FeatureChanges = field(default_factory=FeatureChanges)
    log1p: tuple[str, ...] = ()


def _parse_rules(raw: list[dict]) -> tuple[CleaningRule, ...]:
    rules = []
    for item in raw:
        rule = CleaningRule(
            name=str(item["name"]),
            when=str(item["when"]),
            action=item["action"],
            column=item.get("column"),
        )
        if rule.action not in ACTIONS:
            raise ValueError(f"rule {rule.name!r}: unknown action {rule.action!r}")
        if rule.action == TO_NAN and not rule.column:
            raise ValueError(f"rule {rule.name!r}: action to_nan needs a column")
        rules.append(rule)
    names = [rule.name for rule in rules]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"rules defined more than once: {duplicates}")
    return tuple(rules)


def _parse_transfer_type(raw: dict | None) -> TransferTypeSplit | None:
    if not raw:
        return None
    outputs = tuple(raw["outputs"])
    levels = {str(level): tuple(counts) for level, counts in raw["levels"].items()}
    for level, counts in levels.items():
        if len(counts) != len(outputs):
            raise ValueError(
                f"transfer_type level {level!r}: {len(counts)} counts for "
                f"{len(outputs)} outputs"
            )
    return TransferTypeSplit(
        column=raw["column"],
        count_column=raw.get("count_column"),
        outputs=outputs,
        levels=levels,
    )


def _parse_features(raw: dict) -> FeatureChanges:
    overrides = dict(raw.get("kind_overrides") or {})
    for name, kind in overrides.items():
        if kind not in KINDS:
            raise ValueError(f"kind_overrides: unknown kind {kind!r} for {name}")
    return FeatureChanges(
        exclude=tuple(raw.get("exclude") or ()),
        drop_after_cleaning=tuple(raw.get("drop_after_cleaning") or ()),
        kind_overrides=overrides,
        derived=parse_feature_spec(raw.get("derived") or {}),
    )


def load_preprocessing_config(path: Path | str | None = None) -> PreprocessingConfig:
    """Read the preprocessing settings (default: ``config/preprocessing.yaml``).

    Relative paths are resolved against the project root.

    Raises:
        ValueError: If a rule has an unknown action, a ``to_nan`` rule has no
            column, a rule name repeats, a transfer level has the wrong number
            of counts, or a kind override or derived feature is invalid.
    """
    root = find_project_root()
    raw = read_yaml(path or root / CONFIG_FILE)
    paths = raw["paths"]

    def resolve(value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else root / path

    cleaning = raw.get("cleaning") or {}
    return PreprocessingConfig(
        reference_splits=resolve(paths["reference_splits"]),
        processed_dir=resolve(paths["processed_dir"])
        if paths.get("processed_dir")
        else None,
        ablation_split=str(raw["split"]["ablation_split"]),
        cleaning=CleaningConfig(
            zero_missing_to_nan=bool(cleaning.get("zero_missing_to_nan", True)),
            rules=_parse_rules(cleaning.get("rules") or []),
            recode=dict(cleaning.get("recode") or {}),
            transfer_type=_parse_transfer_type(cleaning.get("transfer_type")),
        ),
        features=_parse_features(raw.get("features") or {}),
        log1p=tuple((raw.get("pipeline") or {}).get("log1p") or ()),
    )
