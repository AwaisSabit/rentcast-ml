"""Command line interface: generate, train, predict, batch, validate, report.

Run ``rentcast --help`` or ``python -m rentcast --help`` for usage. Every
command prints the synthetic-data label whenever it touches bundled data, so
simulated numbers are never mistaken for real market figures.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import (
    AREA_TIERS,
    CITIES,
    DEFAULT_ROWS,
    DEFAULT_SEED,
    DEFAULT_TEST_SIZE,
    FURNISHING_LEVELS,
    PROPERTY_TYPES,
    SYNTHETIC_LABEL,
)
from .data import generate_synthetic, load_csv, save_csv
from .persistence import load_model, save_model
from .training import train_and_compare

DEFAULT_MODEL_PATH = "models/rentcast.pkl"
DEFAULT_DATA_PATH = "data/rents_synthetic.csv"


def _add_property_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--city", required=True, choices=list(CITIES))
    parser.add_argument("--area-tier", required=True, choices=list(AREA_TIERS))
    parser.add_argument("--property-type", required=True, choices=list(PROPERTY_TYPES))
    parser.add_argument("--furnishing", required=True, choices=list(FURNISHING_LEVELS))
    parser.add_argument("--bedrooms", required=True, type=int)
    parser.add_argument("--bathrooms", required=True, type=int)
    parser.add_argument("--area-sqft", required=True, type=float)
    parser.add_argument("--floor", type=int, default=0)
    parser.add_argument("--age-years", type=float, default=5)
    parser.add_argument("--parking-spaces", type=int, default=1)
    parser.add_argument("--has-lift", type=int, choices=[0, 1], default=0)
    parser.add_argument("--has-generator-backup", type=int, choices=[0, 1], default=0)
    parser.add_argument("--distance-to-centre-km", type=float, default=5.0)
    parser.add_argument("--school-score", type=float, default=6.0)
    parser.add_argument("--market-score", type=float, default=6.0)


def property_from_args(args: argparse.Namespace) -> dict:
    """Turn parsed CLI flags into the property mapping the model expects."""
    return {
        "city": args.city,
        "area_tier": args.area_tier,
        "property_type": args.property_type,
        "furnishing": args.furnishing,
        "bedrooms": args.bedrooms,
        "bathrooms": args.bathrooms,
        "area_sqft": args.area_sqft,
        "floor": args.floor,
        "age_years": args.age_years,
        "parking_spaces": args.parking_spaces,
        "has_lift": args.has_lift,
        "has_generator_backup": args.has_generator_backup,
        "distance_to_centre_km": args.distance_to_centre_km,
        "school_score": args.school_score,
        "market_score": args.market_score,
    }


def command_generate(args: argparse.Namespace) -> int:
    frame = generate_synthetic(rows=args.rows, seed=args.seed)
    target = save_csv(frame, args.output)
    print(f"Wrote {len(frame)} rows to {target}")
    print(f"Data label: {SYNTHETIC_LABEL}")
    print(f"Median monthly rent: PKR {frame['monthly_rent_pkr'].median():,.0f}")
    return 0


def _print_comparison(result) -> None:
    print(f"Data label: {result.data_label}")
    print(f"Rows: {result.total_rows} total, {result.train_rows} train, "
          f"{result.test_rows} held out (seed {result.seed})")
    base = result.baseline_metrics
    print(f"median baseline        MAE PKR {base['mae_pkr']:>10,.0f}  "
          f"RMSE PKR {base['rmse_pkr']:>10,.0f}  R2 {base['r2']:.4f}  "
          f"MAPE {base['mape_percent']:.2f}%")
    for name, metrics in result.metrics_by_model.items():
        marker = " <- selected" if name == result.model_name else ""
        print(f"{name:<22} MAE PKR {metrics['mae_pkr']:>10,.0f}  "
              f"RMSE PKR {metrics['rmse_pkr']:>10,.0f}  R2 {metrics['r2']:.4f}  "
              f"MAPE {metrics['mape_percent']:.2f}%{marker}")


def command_train(args: argparse.Namespace) -> int:
    if args.data:
        frame = load_csv(args.data)
        label = f"user-supplied CSV: {args.data}"
    else:
        frame = generate_synthetic(rows=args.rows, seed=args.seed)
        label = SYNTHETIC_LABEL
    result = train_and_compare(frame, test_size=args.test_size, seed=args.seed,
                               data_label=label)
    _print_comparison(result)
    model_path, sidecar = save_model(result, args.model)
    print(f"Saved model to {model_path} and metadata to {sidecar}")
    if args.plots_dir:
        from .plots import actual_vs_predicted_svg, residuals_svg, write_plot
        y_true = result.held_out["monthly_rent_pkr"]
        write_plot(actual_vs_predicted_svg(y_true, result.held_out_predictions),
                   Path(args.plots_dir) / "actual_vs_predicted.svg")
        write_plot(residuals_svg(y_true, result.held_out_predictions),
                   Path(args.plots_dir) / "residuals.svg")
        print(f"Wrote held-out plots to {args.plots_dir}/")
    return 0


def command_predict(args: argparse.Namespace) -> int:
    from .predict import predict_one
    bundle = load_model(args.model)
    prediction = predict_one(bundle, property_from_args(args))
    print(json.dumps(prediction.as_dict(), indent=2))
    return 0


def command_batch(args: argparse.Namespace) -> int:
    from .predict import predict_csv
    bundle = load_model(args.model)
    target = predict_csv(bundle, args.input, args.output)
    print(f"Wrote predictions to {target}")
    print(f"Model: {bundle.metadata.get('model_name', 'unknown')}; "
          f"data label: {bundle.metadata.get('data_label', 'unknown')}")
    return 0


def command_validate(args: argparse.Namespace) -> int:
    from .validation import validate_frame
    frame = load_csv(args.data)
    report = validate_frame(frame, require_target=not args.no_target)
    print(report.summary())
    for error in report.errors:
        print(f"ERROR: {error}")
    for warning in report.warnings:
        print(f"WARNING: {warning}")
    return 0 if report.is_valid else 1


def command_report(args: argparse.Namespace) -> int:
    from .report import build_report
    bundle = load_model(args.model)
    text = build_report(bundle, top_n=args.top)
    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        print(f"Wrote report to {target}")
    else:
        print(text)
    return 0


def command_summary(args: argparse.Namespace) -> int:
    from .summary import format_summary, summarize_frame
    if args.data:
        frame = load_csv(args.data)
        label = f"user-supplied CSV: {args.data}"
    else:
        frame = generate_synthetic(rows=args.rows, seed=args.seed)
        label = SYNTHETIC_LABEL
    print(format_summary(summarize_frame(frame), label))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rentcast",
        description="Generic monthly rent estimator (synthetic-data demo pipeline).")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="write a labelled synthetic dataset CSV")
    gen.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    gen.add_argument("--seed", type=int, default=DEFAULT_SEED)
    gen.add_argument("--output", default=DEFAULT_DATA_PATH)
    gen.set_defaults(func=command_generate)

    train = sub.add_parser("train", help="compare models on held-out rows and save the best")
    train.add_argument("--data", default=None,
                       help="training CSV; omit to use seeded synthetic data")
    train.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    train.add_argument("--seed", type=int, default=DEFAULT_SEED)
    train.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    train.add_argument("--model", default=DEFAULT_MODEL_PATH)
    train.add_argument("--plots-dir", default=None,
                       help="also write held-out SVG plots into this folder")
    train.set_defaults(func=command_train)

    predict = sub.add_parser("predict", help="estimate rent for one property")
    predict.add_argument("--model", default=DEFAULT_MODEL_PATH)
    _add_property_arguments(predict)
    predict.set_defaults(func=command_predict)

    batch = sub.add_parser("batch", help="estimate rent for every row of a CSV")
    batch.add_argument("--model", default=DEFAULT_MODEL_PATH)
    batch.add_argument("--input", required=True)
    batch.add_argument("--output", required=True)
    batch.set_defaults(func=command_batch)

    validate = sub.add_parser("validate", help="check a CSV against the rent schema")
    validate.add_argument("--data", required=True)
    validate.add_argument("--no-target", action="store_true",
                          help="do not require the monthly_rent_pkr column")
    validate.set_defaults(func=command_validate)

    summary = sub.add_parser("summary", help="summarise a dataset by city, tier and type")
    summary.add_argument("--data", default=None,
                         help="dataset CSV; omit to summarise seeded synthetic data")
    summary.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    summary.add_argument("--seed", type=int, default=DEFAULT_SEED)
    summary.set_defaults(func=command_summary)

    report = sub.add_parser("report", help="print or save the Markdown model report")
    report.add_argument("--model", default=DEFAULT_MODEL_PATH)
    report.add_argument("--output", default=None)
    report.add_argument("--top", type=int, default=15)
    report.set_defaults(func=command_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
