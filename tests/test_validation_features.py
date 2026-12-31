import numpy as np
import pytest

from rentcast.config import DERIVED_FEATURES, FEATURE_COLUMNS
from rentcast.features import add_features, feature_groups, feature_matrix
from rentcast.validation import validate_frame, validate_property


def test_valid_property_passes(sample_property):
    report = validate_property(sample_property)
    assert report.is_valid
    assert report.row_count == 1


@pytest.mark.parametrize("field", ["city", "bedrooms", "area_sqft", "furnishing"])
def test_missing_property_field_fails(sample_property, field):
    del sample_property[field]
    report = validate_property(sample_property)
    assert not report.is_valid
    assert any(field in error for error in report.errors)


@pytest.mark.parametrize("field,value", [
    ("city", "Atlantis"),
    ("area_tier", "luxury"),
    ("property_type", "castle"),
    ("furnishing", "gold-plated"),
])
def test_unknown_category_fails(sample_property, field, value):
    sample_property[field] = value
    assert not validate_property(sample_property).is_valid


@pytest.mark.parametrize("field,value", [
    ("bedrooms", 99), ("area_sqft", 10), ("floor", -1),
    ("school_score", 42), ("has_lift", 3), ("distance_to_centre_km", 500),
])
def test_out_of_range_value_fails(sample_property, field, value):
    sample_property[field] = value
    assert not validate_property(sample_property).is_valid


def test_non_numeric_value_fails(sample_property):
    sample_property["bedrooms"] = "three"
    assert not validate_property(sample_property).is_valid


def test_studio_with_many_bedrooms_warns(sample_property):
    sample_property["property_type"] = "studio"
    sample_property["bedrooms"] = 5
    report = validate_property(sample_property)
    assert report.warnings


def test_raise_if_invalid(sample_property):
    sample_property["city"] = "Nowhere"
    with pytest.raises(ValueError):
        validate_property(sample_property).raise_if_invalid()


def test_valid_frame_passes(small_frame):
    assert validate_frame(small_frame).is_valid


def test_frame_without_target_fails_when_required(small_frame):
    frame = small_frame.drop(columns=["monthly_rent_pkr"])
    assert not validate_frame(frame, require_target=True).is_valid
    assert validate_frame(frame, require_target=False).is_valid


def test_frame_with_missing_values_fails(small_frame):
    frame = small_frame.copy()
    frame.loc[0, "bedrooms"] = np.nan
    assert not validate_frame(frame).is_valid


def test_frame_with_unknown_city_fails(small_frame):
    frame = small_frame.copy()
    frame.loc[0, "city"] = "Atlantis"
    assert not validate_frame(frame).is_valid


def test_empty_frame_fails(small_frame):
    assert not validate_frame(small_frame.iloc[0:0]).is_valid


def test_duplicate_rows_warn(small_frame):
    import pandas as pd
    frame = pd.concat([small_frame, small_frame.iloc[[0]]], ignore_index=True)
    assert validate_frame(frame).warnings


def test_derived_features_added(small_frame):
    enriched = add_features(small_frame)
    for column in DERIVED_FEATURES:
        assert column in enriched.columns


def test_derived_values_are_finite(small_frame):
    enriched = add_features(small_frame)
    assert np.isfinite(enriched[DERIVED_FEATURES].to_numpy(dtype=float)).all()


def test_sqft_per_bedroom_value(sample_property):
    import pandas as pd
    enriched = add_features(pd.DataFrame([sample_property]))
    assert enriched.loc[0, "sqft_per_bedroom"] == pytest.approx(1450 / 3)


def test_studio_sqft_per_bedroom_is_finite(sample_property):
    import pandas as pd
    sample_property["property_type"] = "studio"
    sample_property["bedrooms"] = 0
    enriched = add_features(pd.DataFrame([sample_property]))
    assert enriched.loc[0, "sqft_per_bedroom"] == pytest.approx(1450)


def test_feature_matrix_columns_and_order(small_frame):
    assert list(feature_matrix(small_frame).columns) == FEATURE_COLUMNS


def test_feature_groups_cover_all_features():
    groups = feature_groups()
    assert sorted(groups["categorical"] + groups["numeric"]) == sorted(FEATURE_COLUMNS)
