"""Exploratory data analysis of the IVF synthetic dataset."""

from eda.config import EdaConfig, find_project_root, load_config
from eda.data_quality import exact_zeros, range_violations, rule_violations
from eda.feature_spec import (
    BINARY,
    CONTINUOUS,
    COUNT,
    NOMINAL,
    ORDINAL,
    PROPORTION,
    ZERO_MISSING,
    ZERO_UNKNOWN,
    ZERO_VALID,
    FeatureSpec,
    default_feature_spec,
    load_feature_spec,
)
from eda.feature_types import (
    cast_to_semantic_dtypes,
    infer_kind,
    type_summary,
    verify_feature_types,
)
from eda.io import LoadedDataset, load_dataset, load_excel_sheets
from eda.plots import plot_target_distribution, set_plot_style
from eda.target import target_summary, wilson_ci, z_value

__all__ = [
    "BINARY",
    "CONTINUOUS",
    "COUNT",
    "NOMINAL",
    "ORDINAL",
    "PROPORTION",
    "ZERO_MISSING",
    "ZERO_UNKNOWN",
    "ZERO_VALID",
    "EdaConfig",
    "FeatureSpec",
    "LoadedDataset",
    "cast_to_semantic_dtypes",
    "default_feature_spec",
    "exact_zeros",
    "find_project_root",
    "infer_kind",
    "load_config",
    "load_dataset",
    "load_excel_sheets",
    "load_feature_spec",
    "plot_target_distribution",
    "range_violations",
    "rule_violations",
    "set_plot_style",
    "target_summary",
    "type_summary",
    "verify_feature_types",
    "wilson_ci",
    "z_value",
]
