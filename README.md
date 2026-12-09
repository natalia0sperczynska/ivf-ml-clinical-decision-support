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
