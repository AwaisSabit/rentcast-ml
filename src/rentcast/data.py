"""Seeded synthetic rent data generation and CSV loading.

Important honesty note: every row produced by :func:`generate_synthetic`
is simulated from the transparent formula in this module. It is not scraped,
not observed, and must never be presented as real market listings. The
formula exists so the modelling pipeline can be taught, tested, and checked
end to end; swap in licensed real data through the same CSV schema to make
real-world claims.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    AREA_TIERS,
    CITIES,
    DEFAULT_ROWS,
    DEFAULT_SEED,
    FURNISHING_LEVELS,
    PROPERTY_TYPES,
    TARGET,
)

# Indicative base rent in PKR per square foot per month, by city. These are
# simulation parameters chosen for plausible spreads, not measured prices.
CITY_BASE_PER_SQFT = {
    "Lahore": 62.0,
    "Karachi": 74.0,
    "Islamabad": 88.0,
    "Rawalpindi": 48.0,
    "Faisalabad": 36.0,
    "Multan": 32.0,
    "Peshawar": 34.0,
    "Quetta": 28.0,
}

AREA_TIER_MULTIPLIER = {"premium": 1.55, "established": 1.0, "developing": 0.68}
PROPERTY_MULTIPLIER = {"apartment": 1.0, "house": 1.12, "portion": 0.82, "studio": 1.18}
FURNISHING_MULTIPLIER = {"unfurnished": 1.0, "semi-furnished": 1.14, "furnished": 1.38}


def generate_synthetic(rows: int = DEFAULT_ROWS, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Generate ``rows`` labelled synthetic rental rows with a fixed seed.

    The same ``rows`` and ``seed`` always produce the same frame, which is
    what makes the held-out metrics in the README reproducible.
    """
    if rows < 50:
        raise ValueError("rows must be at least 50 so a held-out split is meaningful")

    rng = np.random.default_rng(seed)
    city = rng.choice(list(CITIES), size=rows, p=[0.24, 0.24, 0.16, 0.10, 0.09, 0.07, 0.06, 0.04])
    area_tier = rng.choice(list(AREA_TIERS), size=rows, p=[0.22, 0.50, 0.28])
    property_type = rng.choice(list(PROPERTY_TYPES), size=rows, p=[0.42, 0.30, 0.18, 0.10])
    furnishing = rng.choice(list(FURNISHING_LEVELS), size=rows, p=[0.55, 0.28, 0.17])

    bedrooms = np.where(
        property_type == "studio",
        0,
        rng.choice([1, 2, 3, 4, 5, 6], size=rows, p=[0.14, 0.34, 0.30, 0.14, 0.05, 0.03]),
    )
    bathrooms = np.clip(
        np.round(bedrooms * rng.uniform(0.5, 1.1, size=rows) + rng.choice([0, 1], size=rows)),
        1, 6,
    ).astype(int)
    base_area = 420 + bedrooms * rng.uniform(260, 430, size=rows)
    area_sqft = np.round(base_area * rng.lognormal(mean=0.0, sigma=0.28, size=rows) / 10) * 10
    area_sqft = np.clip(area_sqft, 250, 9000)
    floor = np.where(
        property_type == "apartment",
        rng.integers(0, 18, size=rows),
        rng.integers(0, 3, size=rows),
    )
    age_years = np.clip(np.round(rng.gamma(shape=2.2, scale=6.0, size=rows)), 0, 45).astype(int)
    parking_spaces = rng.choice([0, 1, 2, 3], size=rows, p=[0.30, 0.48, 0.18, 0.04])
    has_lift = ((property_type == "apartment") & (rng.random(rows) < 0.55)).astype(int)
    has_generator_backup = (rng.random(rows) < 0.38).astype(int)
    distance_to_centre_km = np.round(
        np.where(area_tier == "premium", rng.uniform(0.5, 7, rows),
                 np.where(area_tier == "established", rng.uniform(2, 14, rows),
                          rng.uniform(6, 28, rows))), 2)
    school_score = np.round(np.clip(rng.normal(6.2, 1.9, rows), 0, 10), 1)
    market_score = np.round(np.clip(rng.normal(6.0, 2.0, rows), 0, 10), 1)

    base = np.array([CITY_BASE_PER_SQFT[c] for c in city])
    tier = np.array([AREA_TIER_MULTIPLIER[t] for t in area_tier])
    prop = np.array([PROPERTY_MULTIPLIER[t] for t in property_type])
    furn = np.array([FURNISHING_MULTIPLIER[t] for t in furnishing])

    rent = base * area_sqft * tier * prop * furn
    rent *= 1.0 + 0.045 * np.maximum(bedrooms - 2, 0)
    rent *= 1.0 + 0.035 * np.maximum(bathrooms - 1, 0)
    rent *= 1.0 - 0.006 * np.minimum(age_years, 30)
    rent *= 1.0 + 0.03 * parking_spaces
    rent *= 1.0 + 0.05 * has_lift + 0.07 * has_generator_backup
    rent *= np.exp(-0.018 * distance_to_centre_km)
    rent *= 1.0 + 0.012 * (school_score - 5) + 0.010 * (market_score - 5)
    rent *= rng.lognormal(mean=0.0, sigma=0.16, size=rows)
    monthly_rent = np.round(np.clip(rent, 6000, 1500000) / 100) * 100

    frame = pd.DataFrame({
        "city": city,
        "area_tier": area_tier,
        "property_type": property_type,
        "furnishing": furnishing,
        "bedrooms": bedrooms.astype(int),
        "bathrooms": bathrooms,
        "area_sqft": area_sqft.astype(int),
        "floor": floor.astype(int),
        "age_years": age_years,
        "parking_spaces": parking_spaces.astype(int),
        "has_lift": has_lift,
        "has_generator_backup": has_generator_backup,
        "distance_to_centre_km": distance_to_centre_km,
        "school_score": school_score,
        "market_score": market_score,
        TARGET: monthly_rent.astype(int),
    })
    return frame


def save_csv(frame: pd.DataFrame, path: str | Path) -> Path:
    """Write a frame to CSV, creating parent folders as needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False)
    return target


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV dataset, raising a clear error when it is missing/empty."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"dataset not found: {source}")
    frame = pd.read_csv(source)
    if frame.empty:
        raise ValueError(f"dataset is empty: {source}")
    return frame
