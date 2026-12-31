# Contributing

Thanks for looking at RentCast. A few ground rules keep the project honest:

- Never present the synthetic data or its metrics as real market figures.
  If you add real data, it must be licensed for redistribution and its
  source documented in the metadata and README.
- Keep training and prediction features in `rentcast.features` so the two
  paths can never drift apart.
- Every model comparison must score all candidates and the baseline on the
  same held-out rows.
- Add tests for new behaviour and run `.venv/bin/python -m pytest -q`
  before opening a pull request.
- Do not commit model files, generated datasets, plots, or virtual
  environments; `.gitignore` already covers them.
