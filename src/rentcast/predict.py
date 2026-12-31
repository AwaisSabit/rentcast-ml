"""Single-property and batch-CSV prediction on a trained bundle."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import TARGET
from .features import feature_matrix
from .persistence import ModelBundle
from .validation import validate_frame, validate_property

# Predictions are floored so a model can never suggest a nonsensical rent.
MINIMUM_PREDICTION_PKR = 1000.0


@dataclass
class Prediction:
    """One rent estimate with an honest uncertainty band."""

    predicted_rent_pkr: float
    low_pkr: float
    high_pkr: float
    model_name: str
    data_label: str

    def as_dict(self) -> dict:
        return {
            "predicted_rent_pkr": round(self.predicted_rent_pkr, 2),
            "mae_band_low_pkr": round(self.low_pkr, 2),
            "mae_band_high_pkr": round(self.high_pkr, 2),
            "model_name": self.model_name,
            "data_label": self.data_label,
            "note": "band is plus/minus held-out MAE, not a confidence interval",
        }


def _mae_band(bundle: ModelBundle) -> float:
    metrics = bundle.metadata.get("held_out_metrics", {})
    return float(metrics.get("mae_pkr", 0.0))


def predict_one(bundle: ModelBundle, property_data: dict) -> Prediction:
    """Validate and price a single property mapping."""
    validate_property(property_data).raise_if_invalid()
    frame = pd.DataFrame([property_data])
    raw = float(bundle.pipeline.predict(feature_matrix(frame))[0])
    predicted = max(raw, MINIMUM_PREDICTION_PKR)
    band = _mae_band(bundle)
    return Prediction(
        predicted_rent_pkr=predicted,
        low_pkr=max(predicted - band, MINIMUM_PREDICTION_PKR),
        high_pkr=predicted + band,
        model_name=str(bundle.metadata.get("model_name", "unknown")),
        data_label=str(bundle.metadata.get("data_label", "unknown")),
    )


def predict_batch(bundle: ModelBundle, frame: pd.DataFrame) -> pd.DataFrame:
    """Price every row of a frame, returning a copy with estimate columns."""
    validate_frame(frame, require_target=False).raise_if_invalid()
    result = frame.copy()
    raw = bundle.pipeline.predict(feature_matrix(result))
    predicted = [max(float(value), MINIMUM_PREDICTION_PKR) for value in raw]
    band = _mae_band(bundle)
    result["predicted_rent_pkr"] = [round(value, 2) for value in predicted]
    result["mae_band_low_pkr"] = [round(max(v - band, MINIMUM_PREDICTION_PKR), 2)
                                  for v in predicted]
    result["mae_band_high_pkr"] = [round(v + band, 2) for v in predicted]
    result["predicted_rent_per_sqft_pkr"] = [
        round(value / float(area), 2)
        for value, area in zip(predicted, result["area_sqft"])
    ]
    if TARGET in result.columns:
        result["absolute_error_pkr"] = [
            round(abs(float(actual) - value), 2)
            for actual, value in zip(result[TARGET], predicted)
        ]
    return result


def predict_csv(bundle: ModelBundle, input_path: str | Path,
                output_path: str | Path) -> Path:
    """Read a CSV of properties and write the same rows with estimates."""
    source = Path(input_path)
    if not source.exists():
        raise FileNotFoundError(f"input CSV not found: {source}")
    frame = pd.read_csv(source)
    if frame.empty:
        raise ValueError(f"input CSV is empty: {source}")
    scored = predict_batch(bundle, frame)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(target, index=False)
    return target
