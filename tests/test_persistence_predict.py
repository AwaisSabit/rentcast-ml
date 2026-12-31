import json

import pandas as pd
import pytest

from rentcast.persistence import load_model, read_metadata, save_model
from rentcast.predict import predict_batch, predict_csv, predict_one


def test_save_and_load_round_trip(training_result, sample_property, tmp_path):
    model_path, sidecar = save_model(training_result, tmp_path / "model.pkl")
    assert model_path.exists() and sidecar.exists()
    loaded = load_model(model_path)
    assert loaded.metadata["model_name"] == training_result.model_name
    assert predict_one(loaded, sample_property).predicted_rent_pkr > 0


def test_metadata_sidecar_is_json(training_result, tmp_path):
    model_path, _ = save_model(training_result, tmp_path / "model.pkl")
    metadata = read_metadata(model_path)
    assert metadata["total_rows"] == training_result.total_rows
    json.dumps(metadata)  # must stay JSON-serialisable


def test_load_missing_model_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.pkl")


def test_load_wrong_format_raises(tmp_path):
    import pickle
    path = tmp_path / "wrong.pkl"
    path.write_bytes(pickle.dumps({"format": "something-else"}))
    with pytest.raises(ValueError):
        load_model(path)


def test_predict_one_returns_band(bundle, sample_property):
    prediction = predict_one(bundle, sample_property)
    assert prediction.low_pkr <= prediction.predicted_rent_pkr <= prediction.high_pkr
    assert prediction.model_name == bundle.metadata["model_name"]


def test_predict_one_as_dict_is_honest(bundle, sample_property):
    payload = predict_one(bundle, sample_property).as_dict()
    assert "synthetic" in payload["data_label"]
    assert "not a confidence interval" in payload["note"]


def test_predict_one_rejects_invalid_property(bundle, sample_property):
    sample_property["area_sqft"] = -5
    with pytest.raises(ValueError):
        predict_one(bundle, sample_property)


def test_bigger_property_costs_more(bundle, sample_property):
    small = predict_one(bundle, sample_property).predicted_rent_pkr
    bigger = dict(sample_property, area_sqft=sample_property["area_sqft"] * 2)
    assert predict_one(bundle, bigger).predicted_rent_pkr > small


def test_premium_area_costs_more(bundle, sample_property):
    established = predict_one(bundle, sample_property).predicted_rent_pkr
    premium = dict(sample_property, area_tier="premium")
    assert predict_one(bundle, premium).predicted_rent_pkr > established


def test_predict_batch_adds_columns(bundle, small_frame):
    scored = predict_batch(bundle, small_frame.head(20))
    for column in ["predicted_rent_pkr", "mae_band_low_pkr", "mae_band_high_pkr",
                   "predicted_rent_per_sqft_pkr", "absolute_error_pkr"]:
        assert column in scored.columns
    assert (scored["predicted_rent_pkr"] > 0).all()


def test_predict_batch_without_target(bundle, small_frame):
    frame = small_frame.head(5).drop(columns=["monthly_rent_pkr"])
    scored = predict_batch(bundle, frame)
    assert "absolute_error_pkr" not in scored.columns
    assert len(scored) == 5


def test_predict_batch_rejects_invalid_rows(bundle, small_frame):
    frame = small_frame.head(5).copy()
    frame.loc[frame.index[0], "city"] = "Atlantis"
    with pytest.raises(ValueError):
        predict_batch(bundle, frame)


def test_predict_csv_round_trip(bundle, small_frame, tmp_path):
    source = tmp_path / "in.csv"
    small_frame.head(10).drop(columns=["monthly_rent_pkr"]).to_csv(source, index=False)
    target = predict_csv(bundle, source, tmp_path / "out" / "scored.csv")
    scored = pd.read_csv(target)
    assert len(scored) == 10
    assert "predicted_rent_pkr" in scored.columns


def test_predict_csv_missing_input_raises(bundle, tmp_path):
    with pytest.raises(FileNotFoundError):
        predict_csv(bundle, tmp_path / "missing.csv", tmp_path / "out.csv")
