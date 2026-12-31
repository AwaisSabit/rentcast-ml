"""Feature engineering shared by training and prediction.

The same function runs in both places, so a property can never be encoded
one way while training and another way while predicting.
"""

from __future__ import annotations

import pandas as pd

from .config import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with derived numeric features added."""
    result = frame.copy()
    bedrooms = result["bedrooms"].astype(float)
    bathrooms = result["bathrooms"].astype(float)
    area = result["area_sqft"].astype(float)
    # A studio has 0 bedrooms; dividing by max(bedrooms, 1) keeps the
    # derived values finite and comparable instead of infinite.
    result["sqft_per_bedroom"] = area / bedrooms.clip(lower=1)
    result["bathrooms_per_bedroom"] = bathrooms / bedrooms.clip(lower=1)
    result["total_rooms"] = bedrooms + bathrooms
    result["is_ground_floor"] = (result["floor"].astype(float) == 0).astype(int)
    result["amenity_count"] = (
        result["has_lift"].astype(float)
        + result["has_generator_backup"].astype(float)
        + (result["parking_spaces"].astype(float) > 0).astype(int)
    )
    result["location_score"] = (
        0.5 * result["school_score"].astype(float)
        + 0.5 * result["market_score"].astype(float)
        - 0.15 * result["distance_to_centre_km"].astype(float)
    )
    return result


def feature_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Return only the model input columns, in the trained order."""
    enriched = add_features(frame)
    return enriched[FEATURE_COLUMNS].copy()


def feature_groups() -> dict[str, list[str]]:
    """Expose the categorical/numeric split for pipelines and reports."""
    return {"categorical": list(CATEGORICAL_FEATURES), "numeric": list(NUMERIC_FEATURES)}
