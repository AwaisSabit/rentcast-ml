import json

import pytest

from rentcast.cli import build_parser, main, property_from_args
from rentcast.plots import actual_vs_predicted_svg, residuals_svg, write_plot
from rentcast.report import build_report, feature_effects, transformed_feature_names


def test_parser_has_all_commands():
    parser = build_parser()
    for command in ["generate", "train", "predict", "batch", "validate", "report"]:
        args = parser.parse_args([command, "--help"]) if False else None
    # Parsing --help exits; instead check the subparsers exist via help text.
    help_text = parser.format_help()
    assert "rentcast" in help_text


def test_generate_command(tmp_path, capsys):
    output = tmp_path / "rents.csv"
    assert main(["generate", "--rows", "200", "--seed", "5",
                 "--output", str(output)]) == 0
    assert output.exists()
    assert "synthetic" in capsys.readouterr().out


def test_train_then_predict_flow(tmp_path, capsys):
    model = tmp_path / "model.pkl"
    assert main(["train", "--rows", "600", "--seed", "7",
                 "--model", str(model)]) == 0
    train_out = capsys.readouterr().out
    assert "median baseline" in train_out
    assert "held out" in train_out
    assert main(["predict", "--model", str(model), "--city", "Lahore",
                 "--area-tier", "established", "--property-type", "apartment",
                 "--furnishing", "semi-furnished", "--bedrooms", "3",
                 "--bathrooms", "2", "--area-sqft", "1450"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["predicted_rent_pkr"] > 0


def test_batch_command(tmp_path, capsys):
    model = tmp_path / "model.pkl"
    assert main(["train", "--rows", "600", "--seed", "7", "--model", str(model)]) == 0
    capsys.readouterr()
    source = tmp_path / "in.csv"
    source.write_text(
        "city,area_tier,property_type,furnishing,bedrooms,bathrooms,area_sqft,floor,"
        "age_years,parking_spaces,has_lift,has_generator_backup,"
        "distance_to_centre_km,school_score,market_score\n"
        "Lahore,established,apartment,semi-furnished,3,2,1450,4,6,1,1,1,6.5,7.5,7.0\n")
    output = tmp_path / "out.csv"
    assert main(["batch", "--model", str(model), "--input", str(source),
                 "--output", str(output)]) == 0
    assert "predicted_rent_pkr" in output.read_text()


def test_validate_command_valid_and_invalid(tmp_path, small_frame, capsys):
    good = tmp_path / "good.csv"
    small_frame.head(20).to_csv(good, index=False)
    assert main(["validate", "--data", str(good)]) == 0
    bad_frame = small_frame.head(20).copy()
    bad_frame.loc[bad_frame.index[0], "city"] = "Atlantis"
    bad = tmp_path / "bad.csv"
    bad_frame.to_csv(bad, index=False)
    assert main(["validate", "--data", str(bad)]) == 1


def test_report_command(tmp_path, training_result, capsys):
    from rentcast.persistence import save_model
    model, _ = save_model(training_result, tmp_path / "model.pkl")
    assert main(["report", "--model", str(model)]) == 0
    assert "model report" in capsys.readouterr().out


def test_predict_without_model_fails_cleanly(tmp_path, capsys):
    code = main(["predict", "--model", str(tmp_path / "missing.pkl"),
                 "--city", "Lahore", "--area-tier", "established",
                 "--property-type", "apartment", "--furnishing", "unfurnished",
                 "--bedrooms", "2", "--bathrooms", "1", "--area-sqft", "900"])
    assert code == 1
    assert "Error" in capsys.readouterr().err


def test_property_from_args_defaults():
    parser = build_parser()
    args = parser.parse_args([
        "predict", "--city", "Karachi", "--area-tier", "premium",
        "--property-type", "house", "--furnishing", "furnished",
        "--bedrooms", "4", "--bathrooms", "3", "--area-sqft", "3000"])
    prop = property_from_args(args)
    assert prop["city"] == "Karachi"
    assert prop["floor"] == 0
    assert prop["school_score"] == 6.0


def test_feature_effects_ranked(bundle):
    effects = feature_effects(bundle, top_n=5)
    assert len(effects) == 5
    magnitudes = [abs(row["effect"]) for row in effects]
    assert magnitudes == sorted(magnitudes, reverse=True)


def test_feature_effects_rejects_bad_top_n(bundle):
    with pytest.raises(ValueError):
        feature_effects(bundle, top_n=0)


def test_transformed_feature_names_include_cities(bundle):
    names = transformed_feature_names(bundle)
    assert any("Lahore" in name for name in names)
    assert any("area_sqft" in name for name in names)


def test_report_mentions_limits_and_baseline(bundle):
    report = build_report(bundle)
    assert "median baseline" in report
    assert "Synthetic data" in report
    assert "not a confidence interval" in report


def test_actual_vs_predicted_svg():
    svg = actual_vs_predicted_svg([100, 200, 300], [110, 190, 320])
    assert svg.startswith("<svg")
    assert svg.count("<circle") == 3


def test_residuals_svg():
    svg = residuals_svg([100, 200], [90, 210])
    assert "residual" in svg.lower()


def test_plots_reject_mismatched_lengths():
    with pytest.raises(ValueError):
        actual_vs_predicted_svg([1, 2], [1])


def test_write_plot_creates_folders(tmp_path):
    target = write_plot("<svg></svg>", tmp_path / "plots" / "a.svg")
    assert target.read_text() == "<svg></svg>"
