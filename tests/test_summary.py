import pytest

from rentcast.summary import format_summary, summarize_frame


def test_summary_headline_numbers(small_frame):
    summary = summarize_frame(small_frame)
    assert summary["rows"] == 600
    assert summary["min_rent_pkr"] <= summary["median_rent_pkr"] <= summary["max_rent_pkr"]
    assert summary["median_rent_per_sqft_pkr"] > 0


def test_summary_groups_cover_all_rows(small_frame):
    summary = summarize_frame(small_frame)
    assert sum(v["rows"] for v in summary["by_city"].values()) == 600
    assert set(summary["by_area_tier"]) == {"premium", "established", "developing"}


def test_premium_median_above_developing(small_frame):
    summary = summarize_frame(small_frame)
    assert (summary["by_area_tier"]["premium"]["median_rent_pkr"]
            > summary["by_area_tier"]["developing"]["median_rent_pkr"])


def test_summary_rejects_invalid_frame(small_frame):
    frame = small_frame.drop(columns=["monthly_rent_pkr"])
    with pytest.raises(ValueError):
        summarize_frame(frame)


def test_format_summary_mentions_label_and_cities(small_frame):
    text = format_summary(summarize_frame(small_frame), "synthetic (test)")
    assert "synthetic (test)" in text
    assert "By city:" in text
    assert "Median monthly rent" in text
