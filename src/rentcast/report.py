"""Feature importance / coefficient extraction and Markdown reporting."""

from __future__ import annotations

import numpy as np

from .config import TARGET
from .persistence import ModelBundle


def transformed_feature_names(bundle: ModelBundle) -> list[str]:
    """Names of the columns the estimator actually sees, after encoding."""
    preprocessor = bundle.pipeline.named_steps["preprocessor"]
    return [str(name) for name in preprocessor.get_feature_names_out()]


def feature_effects(bundle: ModelBundle, top_n: int = 15) -> list[dict]:
    """Ranked feature effects: importances for trees, coefficients for Ridge."""
    if top_n < 1:
        raise ValueError("top_n must be at least 1")
    stored = bundle.metadata.get("feature_effects")
    if stored:
        return list(stored)[:top_n]
    names = transformed_feature_names(bundle)
    estimator = bundle.pipeline.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
        kind = "importance"
    elif hasattr(estimator, "coef_"):
        values = np.asarray(estimator.coef_, dtype=float).ravel()
        kind = "coefficient"
    else:
        # HistGradientBoosting exposes neither; say so instead of inventing.
        return [{"feature": "not available for this estimator",
                 "effect": 0.0, "kind": "unavailable"}]
    order = np.argsort(np.abs(values))[::-1][:top_n]
    return [{"feature": names[i], "effect": round(float(values[i]), 6), "kind": kind}
            for i in order]


def _metrics_table(metadata: dict) -> list[str]:
    lines = [
        "| Model | MAE (PKR) | RMSE (PKR) | R2 | MAPE (%) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    baseline = metadata.get("baseline_median_metrics", {})
    if baseline:
        lines.append(
            f"| median baseline | {baseline['mae_pkr']:,.0f} | {baseline['rmse_pkr']:,.0f} "
            f"| {baseline['r2']:.4f} | {baseline['mape_percent']:.2f} |")
    for name, metrics in metadata.get("all_model_metrics", {}).items():
        marker = " (selected)" if name == metadata.get("model_name") else ""
        lines.append(
            f"| {name}{marker} | {metrics['mae_pkr']:,.0f} | {metrics['rmse_pkr']:,.0f} "
            f"| {metrics['r2']:.4f} | {metrics['mape_percent']:.2f} |")
    return lines


def build_report(bundle: ModelBundle, top_n: int = 15) -> str:
    """A Markdown model report that states its data limits up front."""
    metadata = bundle.metadata
    lines = [
        "# RentCast model report",
        "",
        f"- Target: `{TARGET}` (monthly rent in PKR)",
        f"- Data: {metadata.get('data_label', 'unknown')}",
        f"- Rows: {metadata.get('total_rows', '?')} total, "
        f"{metadata.get('train_rows', '?')} train, "
        f"{metadata.get('test_rows', '?')} held out",
        f"- Selected model: `{metadata.get('model_name', 'unknown')}` "
        f"({metadata.get('selection_rule', '')})",
        f"- Trained at (UTC): {metadata.get('trained_at_utc', 'unknown')}",
        "",
        "## Held-out comparison (same rows for every model)",
        "",
        *_metrics_table(metadata),
        "",
        "## Strongest feature effects",
        "",
        "| Feature | Effect | Kind |",
        "| --- | ---: | --- |",
    ]
    for row in feature_effects(bundle, top_n=top_n):
        lines.append(f"| {row['feature']} | {row['effect']} | {row['kind']} |")
    lines += [
        "",
        "## Limits",
        "",
        "- Synthetic data proves the pipeline, not real market accuracy.",
        "- The prediction band is plus/minus held-out MAE, not a confidence interval.",
        "- Replace the synthetic CSV with licensed real listings before quoting",
        "  these numbers as market performance.",
        "",
    ]
    return "\n".join(lines)
