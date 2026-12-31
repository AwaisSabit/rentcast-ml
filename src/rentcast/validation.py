"""Data validation for training frames and single properties."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .config import (
    AREA_TIERS,
    CITIES,
    FURNISHING_LEVELS,
    NUMERIC_RANGES,
    PROPERTY_TYPES,
    TARGET,
)

CATEGORY_VALUES = {
    "city": CITIES,
    "area_tier": AREA_TIERS,
    "property_type": PROPERTY_TYPES,
    "furnishing": FURNISHING_LEVELS,
}

REQUIRED_FEATURES = list(CATEGORY_VALUES) + [
    "bedrooms", "bathrooms", "area_sqft", "floor", "age_years",
    "parking_spaces", "has_lift", "has_generator_backup",
    "distance_to_centre_km", "school_score", "market_score",
]


@dataclass
class ValidationReport:
    """Result of validating a frame or a property mapping."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    row_count: int = 0

    @property
    def is_valid(self) -> bool:
        return not self.errors

    def raise_if_invalid(self) -> None:
        if self.errors:
            joined = "; ".join(self.errors)
            raise ValueError(f"validation failed: {joined}")

    def summary(self) -> str:
        status = "valid" if self.is_valid else "invalid"
        return (f"{status}: {self.row_count} row(s), "
                f"{len(self.errors)} error(s), {len(self.warnings)} warning(s)")


def validate_property(property_data: dict, require_target: bool = False) -> ValidationReport:
    """Validate one property mapping (used by single prediction)."""
    report = ValidationReport(row_count=1)
    required = REQUIRED_FEATURES + ([TARGET] if require_target else [])
    for column in required:
        if column not in property_data or property_data[column] in (None, ""):
            report.errors.append(f"missing required field: {column}")
    for column, allowed in CATEGORY_VALUES.items():
        value = property_data.get(column)
        if value is not None and value not in allowed:
            report.errors.append(f"{column} must be one of {list(allowed)}, got {value!r}")
    for column, (low, high) in NUMERIC_RANGES.items():
        if column == TARGET and not require_target:
            continue
        value = property_data.get(column)
        if value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            report.errors.append(f"{column} must be numeric, got {value!r}")
            continue
        if not low <= numeric <= high:
            report.errors.append(f"{column}={numeric:g} is outside plausible range {low}-{high}")
    bedrooms = property_data.get("bedrooms")
    if property_data.get("property_type") == "studio" and bedrooms not in (None, 0, 1):
        report.warnings.append("a studio usually has 0 or 1 bedrooms")
    return report


def validate_frame(frame: pd.DataFrame, require_target: bool = True) -> ValidationReport:
    """Validate a whole training/prediction frame."""
    report = ValidationReport(row_count=len(frame))
    if frame.empty:
        report.errors.append("dataset has no rows")
        return report
    required = REQUIRED_FEATURES + ([TARGET] if require_target else [])
    for column in required:
        if column not in frame.columns:
            report.errors.append(f"missing required column: {column}")
    if report.errors:
        return report
    for column in required:
        missing = int(frame[column].isna().sum())
        if missing:
            report.errors.append(f"column {column} has {missing} missing value(s)")
    for column, allowed in CATEGORY_VALUES.items():
        unknown = sorted(set(frame[column].dropna().unique()) - set(allowed))
        if unknown:
            report.errors.append(f"column {column} has unknown value(s): {unknown}")
    for column, (low, high) in NUMERIC_RANGES.items():
        if column not in frame.columns:
            continue
        numeric = pd.to_numeric(frame[column], errors="coerce")
        if numeric.isna().any():
            report.errors.append(f"column {column} contains non-numeric values")
            continue
        outside = int(((numeric < low) | (numeric > high)).sum())
        if outside:
            report.errors.append(
                f"column {column} has {outside} value(s) outside plausible range {low}-{high}")
    duplicates = int(frame.duplicated().sum())
    if duplicates:
        report.warnings.append(f"{duplicates} exact duplicate row(s) found")
    if require_target and frame[TARGET].nunique() < 10:
        report.warnings.append("target has very few distinct values; metrics will be weak")
    return report
