"""Plain-language dataset summaries: medians by city, tier, and type."""

from __future__ import annotations

import pandas as pd

from .config import TARGET
from .validation import validate_frame


def _group_medians(frame: pd.DataFrame, column: str) -> dict[str, dict]:
    grouped = frame.groupby(column)[TARGET]
    return {
        str(name): {"rows": int(count), "median_rent_pkr": round(float(median), 2)}
        for name, count, median in zip(grouped.count().index,
                                       grouped.count().to_numpy(),
                                       grouped.median().to_numpy())
    }


def summarize_frame(frame: pd.DataFrame) -> dict:
    """Summary statistics for a labelled training frame."""
    validate_frame(frame, require_target=True).raise_if_invalid()
    rent_per_sqft = frame[TARGET].astype(float) / frame["area_sqft"].astype(float)
    return {
        "rows": int(len(frame)),
        "median_rent_pkr": round(float(frame[TARGET].median()), 2),
        "mean_rent_pkr": round(float(frame[TARGET].mean()), 2),
        "min_rent_pkr": round(float(frame[TARGET].min()), 2),
        "max_rent_pkr": round(float(frame[TARGET].max()), 2),
        "median_rent_per_sqft_pkr": round(float(rent_per_sqft.median()), 2),
        "median_area_sqft": round(float(frame["area_sqft"].median()), 2),
        "by_city": _group_medians(frame, "city"),
        "by_area_tier": _group_medians(frame, "area_tier"),
        "by_property_type": _group_medians(frame, "property_type"),
    }


def format_summary(summary: dict, data_label: str) -> str:
    """Render a summary dict as readable text for the terminal."""
    lines = [
        f"Data label: {data_label}",
        f"Rows: {summary['rows']}",
        f"Median monthly rent: PKR {summary['median_rent_pkr']:,.0f} "
        f"(mean PKR {summary['mean_rent_pkr']:,.0f}, "
        f"range PKR {summary['min_rent_pkr']:,.0f}-{summary['max_rent_pkr']:,.0f})",
        f"Median rent per sqft: PKR {summary['median_rent_per_sqft_pkr']:,.0f}; "
        f"median area: {summary['median_area_sqft']:,.0f} sqft",
    ]
    for title, key in [("By city", "by_city"), ("By area tier", "by_area_tier"),
                       ("By property type", "by_property_type")]:
        lines.append(f"{title}:")
        for name, stats in sorted(summary[key].items(),
                                  key=lambda item: -item[1]["median_rent_pkr"]):
            lines.append(f"  {name:<14} {stats['rows']:>5} rows  "
                         f"median PKR {stats['median_rent_pkr']:,.0f}")
    return "\n".join(lines)
