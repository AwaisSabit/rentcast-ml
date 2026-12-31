import pytest

from rentcast.data import generate_synthetic
from rentcast.persistence import ModelBundle
from rentcast.training import train_and_compare


@pytest.fixture(scope="session")
def small_frame():
    return generate_synthetic(rows=600, seed=7)


@pytest.fixture(scope="session")
def training_result(small_frame):
    return train_and_compare(small_frame, test_size=0.25, seed=7)


@pytest.fixture(scope="session")
def bundle(training_result):
    return ModelBundle(pipeline=training_result.pipeline,
                       metadata=training_result.metadata())


@pytest.fixture()
def sample_property():
    return {
        "city": "Lahore",
        "area_tier": "established",
        "property_type": "apartment",
        "furnishing": "semi-furnished",
        "bedrooms": 3,
        "bathrooms": 2,
        "area_sqft": 1450,
        "floor": 4,
        "age_years": 6,
        "parking_spaces": 1,
        "has_lift": 1,
        "has_generator_backup": 1,
        "distance_to_centre_km": 6.5,
        "school_score": 7.5,
        "market_score": 7.0,
    }
