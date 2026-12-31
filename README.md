# RentCast

A generic monthly rent estimator for Pakistani cities, built as a complete
machine-learning pipeline: data generation and validation, feature
engineering, model comparison on held-out rows, persistence, single and
batch prediction, reporting, and plots.

Built as part of a 30-day portfolio challenge, Nov–Dec 2026.

## Honest data note

The bundled dataset is **synthetic**: seeded simulated rows from a
transparent formula in `src/rentcast/data.py`, not real listings. It proves
the pipeline end to end and makes every number below reproducible, but it
does not prove real market accuracy. Train on your own licensed CSV with
the same schema (`rentcast train --data your.csv`) before quoting any
metric as market performance. Every command and report repeats this label.

## What it does

- Generates 4,000 seeded synthetic rental rows across Lahore, Karachi,
  Islamabad, Rawalpindi, Faisalabad, Multan, Peshawar, and Quetta, with
  generic area tiers (premium / established / developing), property types,
  furnishing levels, size, rooms, age, parking, lift, generator backup,
  distance to centre, and school/market scores.
- Validates training frames and single properties against the schema:
  required fields, known categories, plausible ranges, missing values.
- Engineers shared features (square feet per bedroom, bathrooms per
  bedroom, total rooms, ground-floor flag, amenity count, location score)
  through one function used by both training and prediction.
- Compares three models — Ridge, Random Forest, and Histogram Gradient
  Boosting — against a median baseline, all scored on exactly the same
  held-out rows with MAE, RMSE, R2, and MAPE. The lowest held-out MAE wins.
- Saves the winning pipeline as a local pickle with a JSON metadata sidecar
  (model files are git-ignored and never committed).
- Predicts one property from CLI flags or a whole CSV in batch, with a
  plus/minus held-out-MAE band (labelled as such, not a confidence
  interval) and rent per square foot.
- Reports ranked feature effects measured by permutation importance on the
  held-out rows, and draws actual-vs-predicted and residual plots as SVG
  text files (no binary outputs).

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .

# Train on the seeded synthetic data (defaults: 4,000 rows, seed 42)
.venv/bin/rentcast train --plots-dir outputs/plots

# Estimate one property
.venv/bin/rentcast predict --city Lahore --area-tier established \
  --property-type apartment --furnishing semi-furnished \
  --bedrooms 3 --bathrooms 2 --area-sqft 1450 --floor 4 --age-years 6 \
  --parking-spaces 1 --has-lift 1 --has-generator-backup 1 \
  --distance-to-centre-km 6.5 --school-score 7.5 --market-score 7.0

# Estimate a CSV of properties
.venv/bin/rentcast batch --input examples/batch_properties.csv \
  --output outputs/batch_predictions.csv

# Other commands
.venv/bin/rentcast generate --rows 4000 --output data/rents_synthetic.csv
.venv/bin/rentcast validate --data data/rents_synthetic.csv
.venv/bin/rentcast summary
.venv/bin/rentcast report --output outputs/model_report.md
```

Without installing, `PYTHONPATH=src .venv/bin/python -m rentcast ...` works
the same way. See `examples/` for a sample property and batch file, and
`docs/` for the data dictionary and model card.

## Held-out results on the seeded synthetic data

Defaults: 4,000 rows, seed 42, 3,200 train / 800 held out. Reproduce with
`rentcast train`; your numbers should match exactly on the same library
versions.

| Model | MAE (PKR) | RMSE (PKR) | R2 | MAPE |
| --- | ---: | ---: | ---: | ---: |
| Median baseline | 51,199 | 83,290 | -0.0690 | 83.51% |
| Ridge | 24,897 | 38,842 | 0.7675 | 48.10% |
| Random Forest | 16,869 | 29,066 | 0.8698 | 20.01% |
| Histogram Gradient Boosting (selected) | 14,904 | 25,597 | 0.8990 | 17.42% |

Sample prediction for the Lahore apartment in the quick start:
PKR 116,789 per month, MAE band PKR 101,885–131,693.

These figures describe how well each model recovers the simulation formula
plus noise. They are a pipeline check, not a claim about real rents.

## Project layout

```text
src/rentcast/
  config.py       schema, categories, ranges, defaults
  data.py         seeded synthetic generation, CSV load/save
  validation.py   frame and single-property validation
  features.py     derived features shared by train and predict
  metrics.py      MAE, RMSE, R2, MAPE, median baseline
  models.py       Ridge / Random Forest / HistGradientBoosting pipelines
  training.py     split, compare, select, permutation importance
  persistence.py  pickle bundle plus JSON metadata sidecar
  predict.py      single and batch prediction with MAE band
  report.py       Markdown model report
  plots.py        dependency-free SVG plots
  cli.py          generate / train / predict / batch / validate / summary / report
  summary.py      dataset medians by city, area tier, and property type
tests/            pytest suite covering every module
examples/         sample property JSON and batch CSV
docs/             data dictionary and model card
```

## Tests

```bash
.venv/bin/python -m pytest -q
```

## Limits

- Synthetic data only; no real listings are bundled or claimed.
- Area tiers are generic on purpose; there is no neighbourhood-level data.
- The prediction band is plus/minus held-out MAE, not a confidence
  interval, and individual estimates can miss by more.
- Pickle model files must only be loaded from sources you trust; RentCast
  only ever loads the file you point it at.
- No web UI and no live data feed; this is a CLI/library project.

## Licence

MIT — see `LICENSE`.
