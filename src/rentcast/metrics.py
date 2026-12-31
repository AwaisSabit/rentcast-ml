"""Honest regression metrics, computed the same way for every model."""

from __future__ import annotations

import numpy as np


def _paired(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    true = np.asarray(y_true, dtype=float).ravel()
    pred = np.asarray(y_pred, dtype=float).ravel()
    if true.shape != pred.shape:
        raise ValueError(f"shape mismatch: y_true {true.shape} vs y_pred {pred.shape}")
    if true.size == 0:
        raise ValueError("cannot score an empty set of predictions")
    if np.isnan(true).any() or np.isnan(pred).any():
        raise ValueError("cannot score NaN values")
    return true, pred


def mean_absolute_error(y_true, y_pred) -> float:
    true, pred = _paired(y_true, y_pred)
    return float(np.mean(np.abs(true - pred)))


def root_mean_squared_error(y_true, y_pred) -> float:
    true, pred = _paired(y_true, y_pred)
    return float(np.sqrt(np.mean((true - pred) ** 2)))


def r2_score(y_true, y_pred) -> float:
    true, pred = _paired(y_true, y_pred)
    total = float(np.sum((true - true.mean()) ** 2))
    if total == 0:
        return 1.0 if np.allclose(true, pred) else 0.0
    return float(1.0 - np.sum((true - pred) ** 2) / total)


def mean_absolute_percentage_error(y_true, y_pred) -> float:
    """MAPE as a percentage, ignoring rows whose true value is zero."""
    true, pred = _paired(y_true, y_pred)
    nonzero = true != 0
    if not nonzero.any():
        raise ValueError("MAPE is undefined when every true value is zero")
    return float(np.mean(np.abs((true[nonzero] - pred[nonzero]) / true[nonzero])) * 100)


def median_baseline_predictions(y_train, count: int) -> np.ndarray:
    """Predict the training median for every held-out row."""
    values = np.asarray(y_train, dtype=float).ravel()
    if values.size == 0:
        raise ValueError("training target is empty")
    return np.full(count, float(np.median(values)))


def score_predictions(y_true, y_pred) -> dict[str, float]:
    """All headline metrics for one set of predictions."""
    return {
        "mae_pkr": round(mean_absolute_error(y_true, y_pred), 2),
        "rmse_pkr": round(root_mean_squared_error(y_true, y_pred), 2),
        "r2": round(r2_score(y_true, y_pred), 4),
        "mape_percent": round(mean_absolute_percentage_error(y_true, y_pred), 2),
    }
