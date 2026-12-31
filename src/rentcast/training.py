"""Train/test splitting, model comparison, and best-model selection.

Every candidate, including the median baseline, is scored on exactly the
same held-out rows. That shared scope is what makes the comparison honest:
no model gets an easier test set than another.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from .config import DEFAULT_SEED, DEFAULT_TEST_SIZE, SYNTHETIC_LABEL, TARGET
from .config import FEATURE_COLUMNS
from .features import feature_matrix
from .metrics import median_baseline_predictions, score_predictions
from .models import build_all_models
from .validation import validate_frame


@dataclass
class TrainingResult:
    """The winning pipeline plus everything needed to describe it."""

    model_name: str
    pipeline: object
    metrics_by_model: dict[str, dict[str, float]]
    baseline_metrics: dict[str, float]
    train_rows: int
    test_rows: int
    total_rows: int
    seed: int
    test_size: float
    data_label: str = SYNTHETIC_LABEL
    trained_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    held_out: pd.DataFrame | None = None
    held_out_predictions: list[float] | None = None
    feature_effects: list[dict] = field(default_factory=list)

    @property
    def best_metrics(self) -> dict[str, float]:
        return self.metrics_by_model[self.model_name]

    def metadata(self) -> dict:
        """JSON-safe summary stored beside the saved model."""
        return {
            "model_name": self.model_name,
            "target": TARGET,
            "data_label": self.data_label,
            "total_rows": self.total_rows,
            "train_rows": self.train_rows,
            "test_rows": self.test_rows,
            "seed": self.seed,
            "test_size": self.test_size,
            "trained_at_utc": self.trained_at_utc,
            "held_out_metrics": self.best_metrics,
            "baseline_median_metrics": self.baseline_metrics,
            "all_model_metrics": self.metrics_by_model,
            "selection_rule": "lowest held-out MAE among candidate models; baseline excluded",
            "feature_effects": self.feature_effects,
        }


def split_data(frame: pd.DataFrame, test_size: float = DEFAULT_TEST_SIZE,
               seed: int = DEFAULT_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into train and held-out frames with a fixed seed."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1, exclusive")
    if len(frame) < 50:
        raise ValueError("need at least 50 rows for a meaningful held-out split")
    train, test = train_test_split(frame, test_size=test_size, random_state=seed)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def train_and_compare(frame: pd.DataFrame, test_size: float = DEFAULT_TEST_SIZE,
                      seed: int = DEFAULT_SEED,
                      data_label: str = SYNTHETIC_LABEL) -> TrainingResult:
    """Fit all candidates on train rows and score them on held-out rows."""
    validate_frame(frame, require_target=True).raise_if_invalid()
    train, test = split_data(frame, test_size=test_size, seed=seed)
    x_train, y_train = feature_matrix(train), train[TARGET].astype(float)
    x_test, y_test = feature_matrix(test), test[TARGET].astype(float)

    baseline = score_predictions(
        y_test, median_baseline_predictions(y_train, len(test)))

    metrics: dict[str, dict[str, float]] = {}
    fitted: dict[str, object] = {}
    predictions: dict[str, list[float]] = {}
    for name, pipeline in build_all_models(seed=seed).items():
        pipeline.fit(x_train, y_train)
        predicted = pipeline.predict(x_test)
        metrics[name] = score_predictions(y_test, predicted)
        fitted[name] = pipeline
        predictions[name] = [float(value) for value in predicted]

    best_name = min(metrics, key=lambda name: metrics[name]["mae_pkr"])
    # Permutation importance on the same held-out rows works for every
    # estimator, including gradient boosting which exposes no importances.
    permutation = permutation_importance(
        fitted[best_name], x_test, y_test, n_repeats=5, random_state=seed)
    effects = sorted(
        ({"feature": name, "effect": round(float(value), 6),
          "kind": "permutation_importance_r2_drop"}
         for name, value in zip(FEATURE_COLUMNS, permutation.importances_mean)),
        key=lambda row: abs(row["effect"]), reverse=True)
    return TrainingResult(
        model_name=best_name,
        pipeline=fitted[best_name],
        metrics_by_model=metrics,
        baseline_metrics=baseline,
        train_rows=len(train),
        test_rows=len(test),
        total_rows=len(frame),
        seed=seed,
        test_size=test_size,
        data_label=data_label,
        held_out=test,
        held_out_predictions=predictions[best_name],
        feature_effects=effects,
    )
