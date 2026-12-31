# Changelog

## 1.0.0

- Seeded synthetic rent dataset across eight Pakistani cities, clearly
  labelled as simulation rather than real listings.
- Schema validation for training frames and single properties.
- Shared feature engineering for training and prediction.
- Ridge, Random Forest, and Histogram Gradient Boosting compared against a
  median baseline on the same held-out rows (MAE, RMSE, R2, MAPE).
- Winning model saved as a local pickle with a JSON metadata sidecar;
  model files are git-ignored.
- Single-property and batch-CSV prediction with a plus/minus held-out-MAE
  band and rent per square foot.
- Markdown model report with held-out permutation feature effects, SVG
  actual-vs-predicted and residual plots, and a dataset summary command.
