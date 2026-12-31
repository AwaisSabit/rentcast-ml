"""Shared constants for RentCast."""

from __future__ import annotations

TARGET = "monthly_rent_pkr"

CITIES = (
    "Lahore",
    "Karachi",
    "Islamabad",
    "Rawalpindi",
    "Faisalabad",
    "Multan",
    "Peshawar",
    "Quetta",
)

AREA_TIERS = ("premium", "established", "developing")
PROPERTY_TYPES = ("apartment", "house", "portion", "studio")
FURNISHING_LEVELS = ("unfurnished", "semi-furnished", "furnished")

CATEGORICAL_FEATURES = ["city", "area_tier", "property_type", "furnishing"]

BASE_NUMERIC_FEATURES = [
    "bedrooms",
    "bathrooms",
    "area_sqft",
    "floor",
    "age_years",
    "parking_spaces",
    "has_lift",
    "has_generator_backup",
    "distance_to_centre_km",
    "school_score",
    "market_score",
]

DERIVED_FEATURES = [
    "sqft_per_bedroom",
    "bathrooms_per_bedroom",
    "total_rooms",
    "is_ground_floor",
    "amenity_count",
    "location_score",
]

NUMERIC_FEATURES = BASE_NUMERIC_FEATURES + DERIVED_FEATURES
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
RAW_COLUMNS = CATEGORICAL_FEATURES + BASE_NUMERIC_FEATURES
ALL_COLUMNS = RAW_COLUMNS + [TARGET]

# Inclusive plausible ranges used by validation. They describe the synthetic
# generator and ordinary rental listings, not hard physical limits.
NUMERIC_RANGES = {
    "bedrooms": (0, 10),
    "bathrooms": (1, 10),
    "area_sqft": (150, 20000),
    "floor": (0, 40),
    "age_years": (0, 80),
    "parking_spaces": (0, 6),
    "has_lift": (0, 1),
    "has_generator_backup": (0, 1),
    "distance_to_centre_km": (0, 60),
    "school_score": (0, 10),
    "market_score": (0, 10),
    TARGET: (1000, 5000000),
}

DEFAULT_ROWS = 4000
DEFAULT_SEED = 42
DEFAULT_TEST_SIZE = 0.2
SYNTHETIC_LABEL = "synthetic (seeded simulation, not real listings)"
