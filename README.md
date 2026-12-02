# ivf-ml-clinical-decision-support
A predictive ML tool for reproductive medicine. The system isolates modifiable clinical factors (like BMI or transfer protocols) from non-modifiable ones (like age) to recommend the smallest possible interventions that yield the highest increase in pregnancy probability.

## Setup

```bash
pip install -r requirements.txt   # installs the project in editable mode plus dev tools
pytest
```

The raw R files go in `data/` (not tracked). `notebooks/data_analysis.ipynb` converts them and runs the exploratory data analysis.

## Configuration

- `config/eda.yaml`: data paths, target column with its expected values, confidence level of the prevalence interval, tolerance of the integer check used in type inference, the feature kinds checked for zeros and the cross-column consistency rules.
- `config/features.yaml`: expected type of every column, organised as domain (clinical, hormonal, embryological) -> group -> feature, with documented levels of nominal features, the meaning of an exact zero (`missing` / `valid` / unknown) and the clinically plausible range.

The project root is the first directory, starting from the working directory and going up, that contains `config/eda.yaml`; set `IVF_PROJECT_ROOT` to point elsewhere (e.g. after a non-editable install).
