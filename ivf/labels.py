"""Human-readable names for features and their values.

The column names come from the source dataset and are written for analysis:
``n_good_trans``, ``thickness_intima``, ``preg_assis_program_``. An interface
shown to a clinician needs the clinical term instead, with its unit.

The mapping is explicit rather than derived from the column name, because no
rule turns ``num_embroy_mature`` into "mature eggs retrieved". Columns absent
from the mapping fall back to a tidied version of the name, so a new feature
appears in readable form without breaking the interface.
"""

from __future__ import annotations

FEATURE_LABELS: dict[str, str] = {
    # Patient and history
    "age_female": "Age (female)",
    "age_male": "Age (male)",
    "BMI": "Body mass index",
    "edu_high_level_female": "Higher education (female)",
    "infertility_years": "Years trying to conceive",
    "is_regular_menstrual_cycle": "Regular menstrual cycle",
    "times_miscarriage": "Previous miscarriages",
    "num_children": "Children already born",
    "egg_retrieval_cycle": "Previous egg collections",
    "times_trans_cycle": "Previous embryo transfers",
    "sterility_type_": "Type of infertility",
    "sterility_cause_4type_": "Cause of infertility",
    # Baseline hormones
    "AMH": "AMH (ovarian reserve)",
    "FSH_basal": "FSH, baseline",
    "LH_basal": "LH, baseline",
    "E2_basal": "Oestradiol, baseline",
    "P_basal": "Progesterone, baseline",
    "PRL_basal": "Prolactin, baseline",
    "T_basal": "Testosterone, baseline",
    # Stimulation
    "medical_plan_": "Stimulation protocol",
    "Gn_start": "Starting gonadotropin dose",
    "Gn_total": "Total gonadotropin dose",
    "Gn_days": "Days of stimulation",
    "E2_on_HCG_day": "Oestradiol on trigger day",
    "LH_on_HCG_day": "LH on trigger day",
    "P_on_HCG_day": "Progesterone on trigger day",
    "FSH_on_HCG_day": "FSH on trigger day",
    # Ultrasound
    "num_follicle_first_B_ultrasound": "Follicles, first scan",
    "num_follicle_first_Gn_day": "Follicles, first stimulation day",
    "num_follicle_left": "Follicles, left ovary",
    "num_follicle_right": "Follicles, right ovary",
    "num_follicle_total": "Follicles, total",
    "num_follicle_HCG": "Follicles on trigger day",
    "thickness_intima": "Endometrial thickness",
    "LOV_length": "Left ovary, length",
    "LOV_width": "Left ovary, width",
    "ROV_length": "Right ovary, length",
    "ROV_width": "Right ovary, width",
    "pelvic_fluid": "Free pelvic fluid",
    # Laboratory
    "preg_assis_program_": "Fertilisation method",
    "num_embroy_mature": "Mature eggs collected",
    "num_fertility_normal": "Normally fertilised eggs",
    "num_ovum_seg_normal": "Normally dividing embryos",
    "num_embryos_eligible": "Usable embryos",
    "num_embryos_good": "Good-quality embryos",
    "rate_fertility": "Fertilisation rate",
    "rate_ovum_segment": "Cleavage rate",
    "rate_embryos_good": "Good-quality embryo rate",
    # Transfer
    "day_embryo_trans": "Day of transfer",
    "n_good_trans": "Good-quality embryos transferred",
    "n_inferior_trans": "Lower-quality embryos transferred",
    "quater_trans_": "Season of transfer",
    "num_embryo_trans": "Embryos transferred",
    "type_embryos_trans_": "Quality of embryos transferred",
}

UNITS: dict[str, str] = {
    "age_female": "years",
    "age_male": "years",
    "BMI": "kg/m²",
    "infertility_years": "years",
    "AMH": "ng/mL",
    "FSH_basal": "IU/L",
    "LH_basal": "IU/L",
    "E2_on_HCG_day": "pg/mL",
    "Gn_start": "IU",
    "Gn_total": "IU",
    "Gn_days": "days",
    "thickness_intima": "mm",
    "LOV_length": "mm",
    "LOV_width": "mm",
    "ROV_length": "mm",
    "ROV_width": "mm",
}

VALUE_LABELS: dict[str, dict[str, str]] = {
    "medical_plan_": {
        "antagonist": "Antagonist",
        "long": "Long agonist",
        "others": "Other",
    },
    "preg_assis_program_": {"ICSI": "ICSI", "IVF": "Conventional IVF"},
    "sterility_type_": {
        "primary_infertility": "Primary",
        "secondary_infertility": "Secondary",
    },
    "sterility_cause_4type_": {
        "both": "Both partners",
        "female": "Female factor",
        "male": "Male factor",
        "unknown": "Unexplained",
    },
    "quater_trans_": {
        "autumn": "Autumn",
        "spring": "Spring",
        "summer": "Summer",
        "winter": "Winter",
    },
    "type_embryos_trans_": {
        "good": "One good",
        "good_good": "Two good",
        "good_inferior": "One good, one lower",
        "inferior": "One lower",
        "inferior_inferior": "Two lower",
    },
    "day_embryo_trans": {"0": "Day 2", "1": "Day 3"},
}


def label(column: str, with_unit: bool = False) -> str:
    """Clinical name of a feature, optionally with its unit.

    Falls back to the column name with separators replaced and the trailing
    underscore of the nominal columns removed, so an unmapped feature is still
    presentable.
    """
    name = FEATURE_LABELS.get(column)
    if name is None:
        name = column.rstrip("_").replace("_", " ").strip().capitalize()
    unit = UNITS.get(column)
    return f"{name} ({unit})" if with_unit and unit else name


def value_label(column: str, value) -> str:
    """Readable form of one value of a categorical or recoded feature."""
    mapping = VALUE_LABELS.get(column)
    if mapping is None:
        return str(value)
    return mapping.get(str(value), str(value))


def relabel_index(index, with_unit: bool = False) -> list[str]:
    """Clinical names for a pandas index of column names."""
    return [label(str(name), with_unit) for name in index]
