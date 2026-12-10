"""Produce every reported table and figure in one run.

Run from the repository root::

    python -m scripts.results

The script trains both model families, writes the fitted models and their
predictions, then derives every number and figure that appears in the report
and the presentation. Nothing downstream is computed by hand, so a change to
the preprocessing, the hyperparameters or the calibration method is reflected
everywhere by re-running this one command.

Outputs:

``models/``
    Fitted pipelines, calibrated and uncalibrated, plus the feature order.
``data/processed/predictions_{calibration,test}.csv``
    Predicted probabilities. The calibration part is where a decision
    threshold may be chosen; the test part is used only to measure.
``results/*.csv``
    One file per reported table.
``figures/*.png``
    One file per reported figure.

Tables and figures are numbered in the order they are discussed, so that a
caption can refer to ``table_2_threshold_optimism.csv`` without ambiguity.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr

from ivf import evaluation as ev
from ivf import explain as ex
from ivf import model as mdl
from ivf import plots

RAW = Path("data/Systhetic_data.rda")
RESULTS = Path("results")
FIGURES = Path("figures")

# The tree family is the one the application serves: it takes missing values
# as information rather than imputing them, which is what a half-filled
# clinical form produces.
SERVED = mdl.TREE

# The harm-to-benefit ratio a clinician implicitly accepts by proceeding. 0.3
# means one avoidable failed cycle is worth about a third of a live birth; the
# decision curve is drawn across a range because this number is a judgement,
# not a measurement.
DECISION_THRESHOLDS = np.round(np.arange(0.05, 0.61, 0.05), 2)


def _load_raw() -> pd.DataFrame:
    """Read the synthetic registry extract from the R data file."""
    if not RAW.exists():
        raise SystemExit(
            f"{RAW} not found. The data file is not in the repository; "
            "see the README for where to put it."
        )
    return next(iter(pyreadr.read_r(str(RAW)).values()))


def _write(table: pd.DataFrame, name: str) -> pd.DataFrame:
    """Save one table and echo it, so a run is readable in the terminal."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / f"{name}.csv")
    print(f"\n--- {name} ---")
    print(table.round(4).to_string())
    return table


def main(n_resamples: int = 2000) -> None:
    plots.set_plot_style()
    figures = {}

    # ---------------------------------------------------------------- data
    prepared = mdl.prepare(_load_raw())
    rows = mdl.three_way_rows(prepared)
    print(
        f"{len(prepared.y)} rows, {len(prepared.columns)} features; "
        f"fit {len(rows.fit)}, calibration {len(rows.calibration)}, "
        f"test {len(rows.test)}"
    )
    _write(rows.summary(prepared.y).set_index("part"), "table_0_data_parts")

    # --------------------------------------------------------------- model
    models = mdl.train_all(prepared, rows)
    mdl.save(models)
    mdl.export_predictions(models, prepared)

    calibration = mdl.predictions_frame(models, prepared, "calibration")
    test = mdl.predictions_frame(models, prepared, "test")
    columns = [
        f"p_{family}{suffix}"
        for family in (mdl.LINEAR, mdl.TREE)
        for suffix in ("", "_calibrated")
    ]

    # ------------------------------------------- table 1: discrimination
    # Intervals rather than point estimates: on 2,000 test patients the
    # interval on an AUC is about +/- 0.02, which is wider than most of the
    # differences being compared.
    _write(
        ev.summary_with_ci(test, columns, n_resamples=n_resamples),
        "table_1_discrimination_and_calibration",
    )

    # Whether the two families differ at all, on the same patients.
    paired = ev.paired_bootstrap_difference(
        test["y_true"],
        test[f"p_{mdl.TREE}_calibrated"],
        test[f"p_{mdl.LINEAR}_calibrated"],
        n_resamples=n_resamples,
    )
    _write(
        pd.DataFrame([paired], index=["tree - linear, calibrated AUC"]),
        "table_1b_paired_auc_difference",
    )

    # -------------------------------------- table 2: threshold optimism
    # The headline result. The cutoff is chosen on the calibration part and
    # applied to the test part; choosing it on the test part instead is what
    # inflates every threshold-dependent metric.
    _write(
        ev.threshold_optimism(
            calibration["y_true"],
            calibration[f"p_{SERVED}_calibrated"],
            test["y_true"],
            test[f"p_{SERVED}_calibrated"],
        ),
        "table_2_threshold_optimism",
    )

    # ------------------------------------------------ table 3: subgroups
    age = prepared.X.iloc[rows.test]["age_female"].reset_index(drop=True)
    _write(
        ev.subgroup_metrics(
            test["y_true"].reset_index(drop=True),
            test[f"p_{SERVED}_calibrated"].reset_index(drop=True),
            ev.age_bands(age),
        ),
        "table_3_age_subgroups",
    )

    # --------------------------------------- table 4: decision curve
    curve = ev.decision_curve(
        test["y_true"], test[f"p_{SERVED}_calibrated"], DECISION_THRESHOLDS
    )
    _write(curve.set_index("threshold"), "table_4_decision_curve")

    # ------------------------------- table 5: what a decision can move
    # The project's least comfortable finding, and the reason the interface
    # says "sensitivity" rather than "recommendation": the features a clinic
    # can actually change move the prediction far less than the features it
    # cannot.
    served_raw = models.raw[SERVED]
    reference = prepared.X.iloc[rows.fit]
    sample = prepared.X.iloc[rows.test].head(200)
    leverage = []
    for position in range(len(sample)):
        patient = sample.iloc[[position]]
        ranking = ex.sensitivity_ranking(
            served_raw, patient, reference, prepared.spec
        )
        if not len(ranking):
            continue
        # "headroom", not "spread": what this patient could gain from the best
        # available value, rather than the distance between best and worst.
        leverage.append(float(ranking["headroom"].max()))
    _write(
        pd.DataFrame(
            [
                {
                    "patients": len(leverage),
                    "mean_best_decision_pp": 100 * float(np.mean(leverage)),
                    "max_best_decision_pp": 100 * float(np.max(leverage)),
                }
            ],
            index=["largest single decision, percentage points"],
        ),
        "table_5_decision_leverage",
    )

    # ------------------------------------------------------- figures
    tables = {
        "uncalibrated": ev.calibration_table(test["y_true"], test[f"p_{SERVED}"]),
        "calibrated": ev.calibration_table(
            test["y_true"], test[f"p_{SERVED}_calibrated"]
        ),
    }
    figures["figure_1_calibration"] = plots.calibration_comparison(tables)
    figures["figure_2_decision_curve"] = plots.decision_curve_plot(
        curve, label="calibrated tree"
    )
    figures["figure_3_threshold_optimism"] = plots.threshold_optimism_plot(
        ev.threshold_optimism(
            calibration["y_true"],
            calibration[f"p_{SERVED}_calibrated"],
            test["y_true"],
            test[f"p_{SERVED}_calibrated"],
        )
    )

    # One patient, explained. The median-risk patient is used rather than an
    # extreme one, so the attribution is representative instead of dramatic.
    probabilities = test[f"p_{SERVED}_calibrated"].to_numpy()
    middle = int(np.argsort(probabilities)[len(probabilities) // 2])
    patient = prepared.X.iloc[rows.test].iloc[[middle]]
    attribution = ex.explain_patient(served_raw, patient)
    attribution.check()
    figures["figure_4_attribution"] = plots.attribution_plot(attribution)

    ranking = ex.sensitivity_ranking(served_raw, patient, reference, prepared.spec)
    _write(ranking.set_index("feature"), "table_6_sensitivity_median_patient")
    figures["figure_5_sensitivity"] = plots.sensitivity_plot(ranking)

    plots.save_all(figures, out_dir=str(FIGURES))
    print(f"\n{len(figures)} figures written to {FIGURES}/")
    print(f"tables written to {RESULTS}/")
    # The attribution is computed on the uncalibrated model, because SHAP
    # explains the model that has the trees in it; calibration is a monotone
    # correction applied afterwards and has no features to attribute to. The
    # two probabilities therefore differ slightly, and a caption that quoted
    # only the calibrated one would not match the bars.
    print(
        "\nThe patient explained in figures 4 and 5 is the median-risk test "
        f"patient: {probabilities[middle]:.3f} calibrated, "
        f"{attribution.prediction:.3f} uncalibrated, which is what the "
        "attribution bars sum to."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resamples",
        type=int,
        default=2000,
        help="bootstrap resamples per interval (lower is faster, 200 for a smoke run)",
    )
    main(parser.parse_args().resamples)
