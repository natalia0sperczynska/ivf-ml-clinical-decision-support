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
class Variant:
    """One change to the baseline preprocessing.

    Attributes:
        name: Short identifier.
        description: What the variant changes.
        drop_rules: Names of cleaning rules to leave out.
        drop_features: Features to leave out of the model.
        indicator_only: Features replaced by a 0/1 column ``<name>_missing``.
        log1p: Whether the configured ``log1p`` features are log-transformed.
        families: Model families the variant applies to.
    """

    name: str
    description: str = ""
    drop_rules: tuple[str, ...] = ()
    drop_features: tuple[str, ...] = ()
    indicator_only: tuple[str, ...] = ()
    log1p: bool = True
    families: tuple[str, ...] = ("linear", "tree")


@dataclass(frozen=True)
class AblationConfig:
    n_splits: int = 5
    n_repeats: int = 5
    random_state: int = 0
    variants: tuple[Variant, ...] = ()


@dataclass(frozen=True)
class PreprocessingConfig:
    """All preprocessing settings; see ``config/preprocessing.yaml``."""

    reference_splits: Path
    ablation_split: str
    processed_dir: Path | None = None
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)
    features: FeatureChanges = field(default_factory=FeatureChanges)
    log1p: tuple[str, ...] = ()
    ablation: AblationConfig = field(default_factory=AblationConfig)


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


def _parse_ablation(raw: dict) -> AblationConfig:
    variants = []
    for item in raw.get("variants") or []:
        variant = Variant(
            name=str(item["name"]),
            description=str(item.get("description", "")),
            drop_rules=tuple(item.get("drop_rules") or ()),
            drop_features=tuple(item.get("drop_features") or ()),
            indicator_only=tuple(item.get("indicator_only") or ()),
            log1p=bool(item.get("log1p", True)),
            families=tuple(item.get("families") or ("linear", "tree")),
        )
        unknown = sorted(set(variant.families) - {"linear", "tree"})
        if unknown:
            raise ValueError(f"variant {variant.name}: unknown families {unknown}")
        variants.append(variant)
    names = [variant.name for variant in variants]
    if "baseline" in names or len(set(names)) != len(names):
        raise ValueError(f"variant names must be unique and not 'baseline': {names}")
    return AblationConfig(
        n_splits=int(raw.get("n_splits", 5)),
        n_repeats=int(raw.get("n_repeats", 5)),
        random_state=int(raw.get("random_state", 0)),
        variants=tuple(variants),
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
        ablation=_parse_ablation(raw.get("ablation") or {}),
    )
