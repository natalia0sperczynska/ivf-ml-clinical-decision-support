"""Streamlit interface to the live birth prediction model.

The sidebar holds patient inputs and treatment decisions. The main view
summarises the calibrated prediction, explains its strongest contributors, and
lets the user explore modifiable decisions.

Run with::

    streamlit run app/main.py

The fitted models are read from ``models/`` (written by ``ivf.model.save``),
so the interface never trains anything.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import theme
from eda.feature_spec import BINARY, NOMINAL
from ivf import explain as ex
from ivf import model as mdl
from ivf import plots as pl
from ivf.labels import label as feature_label
from ivf.labels import value_label

TREE = "tree"
# Bumped on each change so the running app can be told apart from an old copy.
BUILD = "2026-12-10d"
MAX_SLIDERS = 6


@st.cache_resource(show_spinner=False)
def load_observed_ranges() -> dict[str, float]:
    """Observed prediction ranges and calibration slope, from this project's
    own results rather than hard-coded figures.

    Reading them keeps the text on the page consistent with the model that is
    actually loaded: a retrained model, or a different scikit-learn version,
    changes these numbers.
    """
    from ivf import evaluation as ev

    test = pd.read_csv("data/processed/predictions_test.csv")
    return {
        "raw_low": test["p_tree"].min(),
        "raw_high": test["p_tree"].max(),
        "cal_low": test["p_tree_calibrated"].min(),
        "cal_high": test["p_tree_calibrated"].max(),
        "slope": ev.calibration_slope_intercept(
            test["y_true"], test["p_tree_calibrated"]
        )["slope"],
    }


@st.cache_data(show_spinner=False)
def _attribution(_model, patient: pd.DataFrame):
    """SHAP attribution for one patient, cached on the patient's values.

    Streamlit re-runs the whole script on every interaction, so without a
    cache the explanation is recomputed on each slider move. Arguments whose
    name starts with an underscore are not hashed: the fitted model has no
    cheap hash and does not change within a session, while ``patient`` is a
    small frame Streamlit can hash, which is what the cache is keyed on.
    """
    return ex.explain_patient(_model, patient)


@st.cache_data(show_spinner=False)
def _what_if(_model, patient: pd.DataFrame, feature: str, _reference, _spec):
    """What-if curve for one feature, cached on the patient and the feature."""
    return ex.what_if(_model, patient, feature, _reference, _spec)


@st.cache_data(show_spinner=False)
def _sensitivity(_model, patient: pd.DataFrame, _reference, _spec):
    """Sensitivity ranking over every modifiable feature.

    The most expensive call in the interface: it sweeps each modifiable
    feature in turn, which is roughly a hundred predictions. Cached so that
    changing an input recomputes it once rather than on every rerun of the
    script.
    """
    return ex.sensitivity_ranking(_model, patient, _reference, _spec)


@st.cache_resource
def load_everything():
    """Load the data and the fitted models once per server process.

    ``st.cache_resource`` keeps the returned objects alive across reruns.
    Streamlit re-executes the whole script on every interaction, so without
    this the models would be re-read on every slider move.
    """
    import pyreadr

    raw = next(iter(pyreadr.read_r("data/Systhetic_data.rda").values()))
    prepared = mdl.prepare(raw)
    rows = mdl.three_way_rows(prepared)
    saved = mdl.load("models")
    return prepared, rows, saved


def _missing_toggle(container, caption, name, key_prefix) -> bool:
    """Offer to leave a value unrecorded, and say so.

    The tree model treats a missing value as information rather than imputing
    it, so a field left blank predicts for a patient whose value is genuinely
    unknown. Substituting a number instead would describe someone else.
    """
    container.markdown(
        f"<span style='font-size:11px;color:#6b6b6b'>{caption} — "
        "not recorded</span>",
        unsafe_allow_html=True,
    )
    return container.checkbox("set a value", key=f"{key_prefix}set_{name}")


def _entry_field(container, name, feature, current, reference, key_prefix=""):
    """A typed field for a value that is observed, not decided.

    Numbers are entered rather than dragged: a clinician reads an AMH result
    off a report and types it, and a slider would both invite fiddling with a
    measurement and make an exact value hard to hit. Returns ``None`` when the
    value stays missing.
    """
    caption = feature_label(name, with_unit=True)

    if current is None:
        # A field left unset on an earlier run stores None, which is a missing
        # value by another name; everything below tests for NaN.
        current = np.nan

    if feature.kind == NOMINAL and feature.levels:
        levels = list(feature.levels)
        index = levels.index(current) if current in levels else 0
        return container.selectbox(
            caption,
            levels,
            index=index,
            key=f"{key_prefix}{name}",
            format_func=lambda v, n=name: value_label(n, v),
        )

    if pd.isna(current) and not _missing_toggle(
        container, caption, name, key_prefix
    ):
        return None

    values = reference[name].dropna()

    # A yes/no feature is a question, not a quantity: 0 and 1 mean nothing on
    # screen, so it is asked as one.
    if feature.kind == BINARY:
        answer = container.selectbox(
            caption,
            (1, 0),
            index=0 if float(current) >= 0.5 else 1,
            key=f"{key_prefix}{name}",
            format_func=lambda v: "Yes" if v else "No",
        )
        return float(answer)

    # Bounds come from the clinically plausible range where the specification
    # gives one, otherwise from the observed data, widened a little. Without
    # explicit bounds the browser invents its own and then rejects the value
    # for not sitting on its step grid.
    observed_low, observed_high = float(values.min()), float(values.max())
    if feature.bounds is not None:
        low, high = float(feature.bounds[0]), float(feature.bounds[1])
    else:
        span = observed_high - observed_low
        low, high = observed_low - 0.5 * span, observed_high + 0.5 * span
    low, high = min(low, observed_low), max(high, observed_high)

    integral = feature.kind in {"count", "ordinal"}
    start = float(values.median()) if pd.isna(current) else float(current)
    start = min(max(start, low), high)

    if integral:
        low, high, start = round(low), round(high), round(start)
        step = 1.0
    else:
        step = max(round((observed_high - observed_low) / 100, 2), 0.01)
        # The browser checks the value against a grid of steps measured from
        # the minimum, so the starting value is snapped onto that grid.
        start = low + round((start - low) / step) * step

    return container.number_input(
        caption,
        min_value=float(low),
        max_value=float(high),
        value=float(start),
        step=float(step),
        format="%.0f" if integral else "%.2f",
        key=f"{key_prefix}{name}",
        help=f"Observed in training data: {observed_low:.1f} to "
        f"{observed_high:.1f}",
    )


def _decision_control(container, name, feature, current, reference, key_prefix=""):
    """A slider for a value a clinician chooses.

    Decisions get sliders because they are meant to be moved: the point of the
    control is to see how the prediction responds, not to record a fact.
    """
    caption = feature_label(name, with_unit=True)

    if current is None:
        # A field left unset on an earlier run stores None, which is a missing
        # value by another name; everything below tests for NaN.
        current = np.nan

    if feature.kind == NOMINAL and feature.levels:
        levels = list(feature.levels)
        index = levels.index(current) if current in levels else 0
        return container.selectbox(
            caption,
            levels,
            index=index,
            key=f"{key_prefix}{name}",
            format_func=lambda v, n=name: value_label(n, v),
        )

    if pd.isna(current) and not _missing_toggle(
        container, caption, name, key_prefix
    ):
        return None

    values = reference[name].dropna()
    low, high = float(values.quantile(0.05)), float(values.quantile(0.95))
    # The range is the central 90% of the training data, widened where needed
    # so that it contains this patient's own value. Without that the slider
    # would silently clamp an unusual patient to the edge of the range.
    if pd.notna(current):
        low, high = min(low, float(current)), max(high, float(current))
    start = (low + high) / 2 if pd.isna(current) else float(current)
    step = 1.0 if feature.kind in {"count", "ordinal", "binary"} else None
    return container.slider(
        caption, low, high, start, step=step, key=f"{key_prefix}{name}"
    )


def _nullable_dtypes(reference):
    """The reference dtypes, with integers widened to float.

    A numpy integer column cannot hold a missing value, and an unset field is
    exactly that. Widening to float keeps the column numeric, which is all the
    tree model asks of it, while leaving room for NaN. Categorical dtypes are
    untouched: XGBoost reads those as categories, and they carry NaN already.
    """
    return {
        name: ("float64" if pd.api.types.is_integer_dtype(dtype) else dtype)
        for name, dtype in reference.dtypes.items()
    }


def _assign(patient, name, choice, reference):
    """Write one chosen value into the patient frame, keeping its dtype."""
    if choice is None:
        return patient
    dtype = _nullable_dtypes(reference)[name]
    patient[name] = pd.Series([choice], index=patient.index, dtype=dtype)
    return patient


def existing_patient_inputs(prepared, reference, defaults):
    """Controls for an existing record: only the treatment decisions.

    The rest of the patient comes from the record. A clinician cannot change
    an age or an ovarian reserve, so offering a control for one would invite a
    causal reading of something nobody can act on.
    """
    patient = defaults.to_frame().T.astype(reference.dtypes.to_dict())
    decisions = st.sidebar.container(border=True)
    decisions.markdown("#### Treatment decisions")
    for name in ex.modifiable_features(prepared.spec, prepared.columns):
        choice = _decision_control(
            decisions, name, prepared.spec[name], defaults[name], reference
        )
        patient = _assign(patient, name, choice, reference)
    return patient


STAGES = {
    "pre_treatment": "Before treatment",
    "stimulation": "Stimulation and monitoring",
    "laboratory": "Laboratory",
    "transfer": "Transfer",
}


@st.dialog("Patient data", width="large")
def patient_data_dialog(prepared, reference, defaults, store, modifiable):
    """Modal form for everything that is observed rather than decided.

    The form is fifty fields long, which does not belong in a sidebar beside
    the controls meant for repeated use. It opens on demand, is organised into
    one tab per stage of the cycle, and closes when the patient is saved.

    Entered values are kept in ``store`` rather than read from the widgets:
    the dialog's widgets do not exist while it is closed, so anything read
    from the screen would be lost as soon as it was dismissed.
    """
    tabs = st.tabs(list(STAGES.values()))
    for tab, stage in zip(tabs, STAGES):
        names = [
            n
            for n in prepared.columns
            if prepared.spec[n].timing == stage and n not in modifiable
        ]
        with tab:
            # Three columns: the longest stage holds 24 fields, which is
            # eight rows across three columns and fits a laptop screen.
            columns = st.columns(3)
            for position, name in enumerate(names):
                column = columns[position % 3]
                store[name] = _entry_field(
                    column,
                    name,
                    prepared.spec[name],
                    store.get(name, defaults[name]),
                    reference,
                    key_prefix="new_",
                )
    if st.button("Save patient"):
        st.rerun()


def new_patient_inputs(prepared, reference):
    """Controls for a patient who is not in the dataset.

    The observed data is entered in a modal; the treatment decisions stay in
    the sidebar, because those are the controls meant to be moved repeatedly
    once the patient is described.
    """
    store = st.session_state.setdefault("new_patient", {})

    # A field left unset by an earlier version of this form stored None. None
    # is not a value the form can start from, so drop those entries and let
    # the field fall back to its default rather than reading as missing.
    stale = [name for name, value in store.items() if value is None]
    for name in stale:
        del store[name]
        st.session_state.pop(f"new_set_{name}", None)

    modifiable = set(ex.modifiable_features(prepared.spec, prepared.columns))

    # Every field starts at the middle of the training data: the median for a
    # number, the most common level for a category. The form is fifty fields
    # long and a clinician fills in the handful they have, so the rest have to
    # start somewhere. This is an assumption, not a measurement, and the note
    # at the top of the dialog says so.
    defaults = {}
    for name in prepared.columns:
        column = reference[name]
        defaults[name] = (
            column.mode().iloc[0]
            if prepared.spec[name].kind == NOMINAL
            else column.median()
        )
    entered = sum(1 for n in store if n not in modifiable and store[n] is not None)

    st.sidebar.markdown("### Patient information")
    if st.sidebar.button(
        "Enter patient data" if not entered else f"Edit patient data ({entered} set)"
    ):
        patient_data_dialog(prepared, reference, defaults, store, modifiable)
    if not entered:
        st.sidebar.markdown(
            "<span style='font-size:11px;color:#6b6b6b'>Using a typical patient "
            "until data is entered.</span>",
            unsafe_allow_html=True,
        )

    decisions = st.sidebar.container(border=True)
    decisions.markdown("#### Treatment decisions")
    for name in prepared.columns:
        if name not in modifiable:
            continue
        store[name] = _decision_control(
            decisions,
            name,
            prepared.spec[name],
            store.get(name, defaults[name]),
            reference,
            key_prefix="new_",
        )

    patient = pd.DataFrame([defaults]).astype(_nullable_dtypes(reference))
    for name, choice in store.items():
        patient = _assign(patient, name, choice, reference)
    return patient


def main() -> None:
    st.set_page_config(page_title="IVF outcome predictor", layout="wide")
    st.markdown(theme.CSS, unsafe_allow_html=True)
    st.sidebar.title("Patient setup")
    st.markdown(
        theme.masthead(
            "IVF Outcome Predictor",
            "live birth after fresh embryo transfer — calibrated, explained "
            f"· build {BUILD}",
        ),
        unsafe_allow_html=True,
    )

    prepared, rows, saved = load_everything()
    observed = load_observed_ranges()
    model = saved["raw"][TREE]
    calibrated = saved["calibrated"][TREE]
    reference = prepared.X.iloc[rows.fit]

    st.sidebar.markdown("### Data source")
    mode = st.sidebar.radio(
        "Patient source",
        ("Existing record", "New patient"),
        label_visibility="collapsed",
    )
    if mode == "Existing record":
        position = st.sidebar.number_input(
            "Test-set patient number",
            0,
            len(rows.test) - 1,
            0,
            step=1,
            help="Selects a record from the held-out test set.",
        )
        defaults = prepared.X.iloc[rows.test[int(position)]]
        patient = existing_patient_inputs(prepared, reference, defaults)
    else:
        patient = new_patient_inputs(prepared, reference)

    probability = float(calibrated.predict_proba(patient)[0, 1])
    uncalibrated = float(model.predict_proba(patient)[0, 1])

    st.markdown("### Prediction for this patient")
    result_column, calibration_column = st.columns([1.15, 2], gap="large")
    with result_column:
        st.markdown(theme.label("Predicted outcome"), unsafe_allow_html=True)
        st.markdown(
            theme.figure(
                f"{probability:.0%}",
                "chance of live birth",
                f"Before calibration this patient scores {uncalibrated:.0%}.",
            ),
            unsafe_allow_html=True,
        )
    with calibration_column:

        st.markdown(theme.label("How to interpret this estimate"), unsafe_allow_html=True)
        st.markdown(
            theme.note(
                "<b>Calibration.</b> Probabilities are Platt-scaled on a "
                "held-out validation set, so a stated chance matches the rate "
                "observed in patients given that chance. Calibration slope on "
                f"the test set is {observed['slope']:.2f}: some overconfidence "
                "remains at the extremes. Calibration pulls confident "
                "predictions back toward the observed rate, so across the test "
                f"set calibrated values span {observed['cal_low']:.0%} to "
                f"{observed['cal_high']:.0%}, against {observed['raw_low']:.0%} "
                f"to {observed['raw_high']:.0%} uncalibrated."
            ),
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("### Why did the model give this estimate?")
    st.caption(
        "The strongest patient-specific factors behind the uncalibrated score."
    )
    attribution = _attribution(model, patient)
    attribution_column, attribution_note_column = st.columns(2, gap="large")
    with attribution_column:
        st.pyplot(pl.attribution_plot(attribution, top=8), width="stretch")
    with attribution_note_column:
        st.markdown(theme.label("How to read these bars"), unsafe_allow_html=True)
        st.markdown(
            theme.note(
                f"The contributions decompose the "
                f"<b>uncalibrated</b> score: {attribution.baseline:.0%} for an "
                f"average patient, adjusted to {attribution.prediction:.0%}. "
                "Calibration is applied afterwards and is monotone, so it "
                "rescales every score without changing the sign or the order "
                "of the contributions; their sizes refer to the "
                "uncalibrated scale."
            ),
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("### Explore treatment decisions")
    st.caption(
        "Change one decision at a time. These scenarios show model sensitivity, "
        "not the causal effect of changing a treatment."
    )
    choices = ex.modifiable_features(prepared.spec, prepared.columns)
    st.markdown(theme.label("Decision to explore"), unsafe_allow_html=True)
    feature = st.selectbox(
        "Decision to explore",
        choices,
        index=0,
        format_func=feature_label,
        label_visibility="collapsed",
    )
    curve = _what_if(calibrated, patient, feature, reference, prepared.spec)
    what_if_figure = pl.what_if_plot(curve, feature)
    ranking = _sensitivity(calibrated, patient, reference, prepared.spec)
    sensitivity_figure = pl.sensitivity_plot(ranking, top=MAX_SLIDERS)
    figure_width, figure_height = what_if_figure.get_size_inches()
    sensitivity_figure.set_size_inches(figure_width, figure_height)

    scenario_left, scenario_right = st.columns(2, gap="large")
    with scenario_left:
        st.markdown("##### Selected decision")
        st.pyplot(what_if_figure, width="stretch")
        st.markdown(
            theme.note(
                f"How the prediction responds across the observed range of "
                f"<b>{feature_label(feature).lower()}</b>, with this "
                "patient's value marked."
            ),
            unsafe_allow_html=True,
        )
    with scenario_right:
        st.markdown("##### Decisions with the largest range")
        st.pyplot(sensitivity_figure, width="stretch")
        st.markdown(
            theme.note(
                "Each bar is the range of predicted probability across "
                "that decision's values, holding the rest of the patient "
                "fixed."
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)

    st.markdown(
        theme.note(
            f"<b>Important limitation.</b> {ex.CAUSAL_DISCLAIMER} The "
            "model was fitted on synthetic data (synthpop-derived from "
            "Wu et al. 2025), so the results demonstrate a method and are "
            "not a clinical finding. Not for use in care."
        ),
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
