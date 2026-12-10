# ivf-ml-clinical-decision-support

A machine learning tool that predicts live birth after fresh embryo transfer,
explains each prediction per patient, and reports whether its probabilities can
be trusted.

It separates modifiable clinical factors (BMI, stimulation protocol, transfer
strategy) from non-modifiable ones (age, ovarian reserve) and shows how the
predicted probability responds to changes in the modifiable ones - as model
sensitivity, not causal effect. 

## Relationship to prior work 

This project builds on Wu S, Wang X, Liu Y, et al. (*J Transl Med*
2025;23:1004) and their repository
[Cinbo-Wang/ART_prediction](https://github.com/Cinbo-Wang/ART_prediction),
which provide the synthetic dataset and a reference implementation in R.

We use their dataset and their published results as a benchmark. Our pipeline is
written independently in Python. We extend their work with calibration
assessment, decision curve analysis, validation-based threshold selection,
per-patient SHAP explanations and an interactive interface.

## Data

Synthetic cohort (synthpop-derived from real clinical records): 5,000 fresh
embryo transfer cycles, 56 features, 34.4% live birth rate. Because the data is
synthetic, results are a methods demonstration, not a clinical finding.

The data files are not redistributed here. The reference repository carries no
licence, which under default copyright means no permission to republish its
files, so they are fetched from the source instead:

```bash
mkdir -p data
base=https://raw.githubusercontent.com/Cinbo-Wang/ART_prediction/main/Data
curl -L -o data/Systhetic_data.rda "$base/Systhetic_data.rda"
curl -L -o data/train_test_index_ls_Systhetic_data.rds \
  "$base/train_test_index_ls_Systhetic_data.rds"
```

| File | Contents |
| --- | --- |
| `data/Systhetic_data.rda` | The synthetic cohort |
| `data/train_test_index_ls_Systhetic_data.rds` | The reference train/test splits |

The reference splits are used rather than new ones so that results are
comparable with the published ones.

## Installation

Python 3.12 or later.

```bash
pip install -r requirements.txt
```

## Running

Every command is run from the repository root with the environment active.

### Tests

```bash
python -m pytest
```

Covers the three-way split, calibration, model persistence, the evaluation
metrics and the explanation code.

### Results

```bash
python -m scripts.results
```

Trains both model families, calibrates them, and writes every reported table
and figure. This is the only command needed to reproduce the results: nothing
downstream is computed by hand, so a change to the preprocessing, the
hyperparameters or the calibration method is reflected everywhere by running it
again. It takes a few minutes; `--resamples 200` runs a faster, coarser version
for checking that it still works.

It writes:

| Path | Contents |
| --- | --- |
| `models/` | Fitted pipelines, calibrated and uncalibrated, and the feature order |
| `data/processed/predictions_*.csv` | Predicted probabilities for the calibration and test parts |
| `results/table_*.csv` | One file per reported table |
| `figures/figure_*.png` | One file per reported figure |

### Interface

```bash
streamlit run app/main.py
```

Opens at `http://localhost:8501`. The models must exist first, so run
`python -m scripts.results` before the first launch.

The interface serves the calibrated gradient boosting model. A patient is
either selected from the test set or entered by hand; observed values and
treatment decisions are separated, because only the second kind can be chosen.
Each prediction comes with its SHAP attribution and a sensitivity ranking of
the decisions.

## Method

The data is split three ways: the reference training rows are divided into a
part used to fit the model and a part held back to calibrate it, leaving the
reference test set untouched and used only to measure. Calibration is Platt
scaling, fitted on the held-back part.

Reported for the test set: AUC and Brier score with bootstrap intervals,
calibration slope and intercept, a decision curve, performance by age band, and
the difference between selecting a decision threshold on held-out data and
selecting it on the test set.

Explanations are SHAP attributions, which sum exactly to the prediction, and a
sensitivity ranking that sweeps each modifiable feature while holding the rest
of the patient fixed. The ranking reports how much the model's estimate depends
on each decision. It is not evidence that changing a value would change the
outcome.
