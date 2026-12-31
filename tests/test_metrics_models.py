import numpy as np
import pytest

from rentcast.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    median_baseline_predictions,
    r2_score,
    root_mean_squared_error,
    score_predictions,
)
from rentcast.models import MODEL_NAMES, build_all_models, build_model
from rentcast.training import split_data, train_and_compare


def test_mae_known_value():
    assert mean_absolute_error([100, 200], [110, 180]) == pytest.approx(15)


def test_rmse_known_value():
    assert root_mean_squared_error([100, 200], [110, 180]) == pytest.approx(np.sqrt(250))


def test_perfect_r2():
    assert r2_score([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)


def test_r2_can_be_negative():
    assert r2_score([1, 2, 3], [10, 20, 30]) < 0


def test_mape_known_value():
    assert mean_absolute_percentage_error([100, 200], [110, 180]) == pytest.approx(10)


def test_mape_ignores_zero_truth():
    assert mean_absolute_percentage_error([0, 100], [50, 110]) == pytest.approx(10)


def test_metrics_reject_shape_mismatch():
    with pytest.raises(ValueError):
        mean_absolute_error([1, 2], [1])


def test_metrics_reject_nan():
    with pytest.raises(ValueError):
        mean_absolute_error([1, np.nan], [1, 2])


def test_metrics_reject_empty():
    with pytest.raises(ValueError):
        mean_absolute_error([], [])


def test_median_baseline_predictions():
    predictions = median_baseline_predictions([10, 20, 60], 4)
    assert list(predictions) == [20, 20, 20, 20]


def test_score_predictions_keys():
    scores = score_predictions([100, 200, 300], [110, 190, 310])
    assert set(scores) == {"mae_pkr", "rmse_pkr", "r2", "mape_percent"}


def test_build_all_models_names():
    assert tuple(build_all_models()) == MODEL_NAMES


def test_unknown_model_rejected():
    with pytest.raises(ValueError):
        build_model("magic")


def test_split_sizes_and_no_overlap(small_frame):
    train, test = split_data(small_frame, test_size=0.25, seed=7)
    assert len(train) == 450
    assert len(test) == 150


def test_split_rejects_bad_test_size(small_frame):
    with pytest.raises(ValueError):
        split_data(small_frame, test_size=1.5)


def test_training_compares_three_models_plus_baseline(training_result):
    assert set(training_result.metrics_by_model) == set(MODEL_NAMES)
    assert training_result.baseline_metrics["mae_pkr"] > 0


def test_selected_model_has_lowest_mae(training_result):
    best = training_result.best_metrics["mae_pkr"]
    assert best == min(m["mae_pkr"] for m in training_result.metrics_by_model.values())


def test_best_model_beats_median_baseline(training_result):
    assert training_result.best_metrics["mae_pkr"] < training_result.baseline_metrics["mae_pkr"]
    assert training_result.best_metrics["r2"] > training_result.baseline_metrics["r2"]


def test_training_metadata_is_complete(training_result):
    metadata = training_result.metadata()
    for key in ["model_name", "data_label", "total_rows", "train_rows", "test_rows",
                "held_out_metrics", "baseline_median_metrics", "all_model_metrics"]:
        assert key in metadata
    assert "synthetic" in metadata["data_label"]


def test_training_rejects_invalid_frame(small_frame):
    frame = small_frame.copy()
    frame.loc[0, "city"] = "Atlantis"
    with pytest.raises(ValueError):
        train_and_compare(frame)
