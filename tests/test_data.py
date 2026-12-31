import pandas as pd
import pytest

from rentcast.config import ALL_COLUMNS, CITIES, TARGET
from rentcast.data import generate_synthetic, load_csv, save_csv


def test_generates_requested_rows():
    assert len(generate_synthetic(rows=200, seed=1)) == 200


def test_same_seed_same_data():
    pd.testing.assert_frame_equal(generate_synthetic(200, seed=3),
                                  generate_synthetic(200, seed=3))


def test_different_seed_different_data():
    assert not generate_synthetic(200, seed=3)[TARGET].equals(
        generate_synthetic(200, seed=4)[TARGET])


def test_columns_match_schema(small_frame):
    assert list(small_frame.columns) == [
        "city", "area_tier", "property_type", "furnishing", "bedrooms",
        "bathrooms", "area_sqft", "floor", "age_years", "parking_spaces",
        "has_lift", "has_generator_backup", "distance_to_centre_km",
        "school_score", "market_score", TARGET]


def test_all_schema_columns_present(small_frame):
    for column in ALL_COLUMNS:
        assert column in small_frame.columns


def test_cities_are_known(small_frame):
    assert set(small_frame["city"].unique()) <= set(CITIES)


def test_rents_are_positive_and_plausible(small_frame):
    assert small_frame[TARGET].min() >= 6000
    assert small_frame[TARGET].max() <= 1500000


def test_no_missing_values(small_frame):
    assert not small_frame.isna().any().any()


def test_studios_have_zero_bedrooms(small_frame):
    studios = small_frame[small_frame["property_type"] == "studio"]
    assert (studios["bedrooms"] == 0).all()


def test_binary_flags_are_zero_or_one(small_frame):
    assert set(small_frame["has_lift"].unique()) <= {0, 1}
    assert set(small_frame["has_generator_backup"].unique()) <= {0, 1}


def test_too_few_rows_rejected():
    with pytest.raises(ValueError):
        generate_synthetic(rows=10)


def test_premium_areas_cost_more_on_average(small_frame):
    premium = small_frame[small_frame["area_tier"] == "premium"][TARGET].mean()
    developing = small_frame[small_frame["area_tier"] == "developing"][TARGET].mean()
    assert premium > developing


def test_save_and_load_round_trip(small_frame, tmp_path):
    path = save_csv(small_frame, tmp_path / "nested" / "rents.csv")
    loaded = load_csv(path)
    assert len(loaded) == len(small_frame)
    assert list(loaded.columns) == list(small_frame.columns)


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_csv(tmp_path / "missing.csv")


def test_load_empty_file_raises(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("city,monthly_rent_pkr\n")
    with pytest.raises(ValueError):
        load_csv(path)
