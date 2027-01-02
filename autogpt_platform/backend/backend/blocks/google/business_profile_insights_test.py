"""Performance figures and search keywords: the periods asked for and the sums."""

from datetime import date

import pytest

from backend.blocks.google import (
    business_profile_insights,
    business_profile_search_keywords,
)
from backend.blocks.google._business_profile_api import PERFORMANCE_API
from backend.blocks.google.business_profile_insights import (
    BusinessMetrics,
    GoogleBusinessProfileGetPerformanceBlock,
)
from backend.blocks.google.business_profile_search_keywords import (
    GoogleBusinessProfileGetSearchKeywordsBlock,
    SearchKeyword,
)
from backend.blocks.google.conftest import FakeGoogle
from backend.util.exceptions import BlockInputError

_METRICS_URL = f"{PERFORMANCE_API}/locations/7:fetchMultiDailyMetricsTimeSeries"
_KEYWORDS_URL = f"{PERFORMANCE_API}/locations/7/searchkeywords/impressions/monthly"


def _series(metric: str, *values: tuple[int, str | None]) -> dict:
    return {
        "dailyMetric": metric,
        "timeSeries": {
            "datedValues": [
                {"date": {"year": 2026, "month": 12, "day": day}}
                | ({"value": value} if value is not None else {})
                for day, value in values
            ]
        },
    }


def _reply(*series: dict) -> dict:
    return {"multiDailyMetricTimeSeries": [{"dailyMetricTimeSeries": list(series)}]}


def _dates(params: list[tuple[str, str]]) -> tuple[str, str]:
    found = dict(params)
    start = [found[f"dailyRange.startDate.{p}"] for p in ("year", "month", "day")]
    end = [found[f"dailyRange.endDate.{p}"] for p in ("year", "month", "day")]
    return "-".join(start), "-".join(end)


@pytest.fixture
def today(monkeypatch: pytest.MonkeyPatch) -> date:
    day = date(2026, 12, 14)
    monkeypatch.setattr(business_profile_insights, "_today", lambda: day)
    monkeypatch.setattr(business_profile_search_keywords, "_today", lambda: day)
    return day


async def test_reports_the_last_days_google_has_against_the_days_before(
    fake_google: FakeGoogle, run, today: date
):
    fake_google.routes[("GET", _METRICS_URL)] = [
        _reply(
            _series("CALL_CLICKS", (1, "3"), (2, None)),
            _series("BUSINESS_IMPRESSIONS_MOBILE_MAPS", (1, "40"), (2, "35")),
            _series("BUSINESS_IMPRESSIONS_DESKTOP_SEARCH", (2, "5")),
            _series("WEBSITE_CLICKS", (2, "2")),
        ),
        _reply(_series("CALL_CLICKS", (1, "1"))),
    ]
    outputs = await run(
        GoogleBusinessProfileGetPerformanceBlock(), location="7", days=30
    )

    [period, before] = fake_google.sent("GET", _METRICS_URL)
    assert _dates(period["params"]) == ("2026-11-10", "2026-12-9")
    assert _dates(before["params"]) == ("2026-10-11", "2026-11-9")
    asked = [value for key, value in period["params"] if key == "dailyMetrics"]
    assert len(asked) == 12 and "BUSINESS_DIRECTION_REQUESTS" in asked

    assert outputs["totals"] == [
        BusinessMetrics(
            views=80,
            maps_views_mobile=75,
            search_views_desktop=5,
            interactions=5,
            calls=3,
            website_clicks=2,
        )
    ]
    assert [(d.date, d.views, d.calls) for d in outputs["daily"][0]] == [
        ("2026-12-01", 40, 3),
        ("2026-12-02", 40, 0),
    ]
    assert outputs["previous_totals"] == [BusinessMetrics(interactions=1, calls=1)]
    assert outputs["start_date"] == ["2026-11-10"]
    assert outputs["end_date"] == ["2026-12-09"]


async def test_skips_a_comparison_google_no_longer_keeps(
    fake_google: FakeGoogle, run, today: date
):
    fake_google.routes[("GET", _METRICS_URL)] = _reply()
    outputs = await run(
        GoogleBusinessProfileGetPerformanceBlock(),
        location="7",
        start_date="2025-07-01",
        end_date="2025-07-31",
    )
    assert len(fake_google.sent("GET", _METRICS_URL)) == 1
    assert "previous_totals" not in outputs


async def test_refuses_a_period_that_ends_before_it_starts(
    fake_google: FakeGoogle, run, today: date
):
    with pytest.raises(BlockInputError, match="start date is after the end date"):
        await run(
            GoogleBusinessProfileGetPerformanceBlock(),
            location="7",
            start_date="2026-12-02",
            end_date="2026-12-01",
        )
    assert fake_google.calls == []


async def test_lists_the_most_used_searches_first(
    fake_google: FakeGoogle, run, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        business_profile_search_keywords, "_today", lambda: date(2027, 1, 10)
    )
    fake_google.routes[("GET", _KEYWORDS_URL)] = [
        {
            "searchKeywordsCounts": [
                {"searchKeyword": "cake shop", "insightsValue": {"threshold": "15"}},
                {"searchKeyword": "bakery", "insightsValue": {"value": "10"}},
            ],
            "nextPageToken": "p2",
        },
        {
            "searchKeywordsCounts": [
                {"searchKeyword": "bread", "insightsValue": {"value": "120"}}
            ]
        },
    ]
    outputs = await run(
        GoogleBusinessProfileGetSearchKeywordsBlock(), location="locations/7", months=3
    )
    assert outputs["keywords"] == [
        [
            SearchKeyword(keyword="bread", impressions=120),
            SearchKeyword(keyword="bakery", impressions=10),
            SearchKeyword(keyword="cake shop", impressions=15, below_threshold=True),
        ]
    ]
    assert (outputs["start_month"], outputs["end_month"]) == (["2026-10"], ["2026-12"])
    assert outputs["complete"] == [True]
    first = fake_google.sent("GET", _KEYWORDS_URL)[0]["params"]
    assert {key: first[key] for key in first if key.startswith("monthlyRange")} == {
        "monthlyRange.startMonth.year": 2026,
        "monthlyRange.startMonth.month": 10,
        "monthlyRange.endMonth.year": 2026,
        "monthlyRange.endMonth.month": 12,
    }


async def test_the_most_used_search_can_be_on_a_later_page(
    fake_google: FakeGoogle, run, today: date
):
    fake_google.routes[("GET", _KEYWORDS_URL)] = [
        {
            "searchKeywordsCounts": [
                {"searchKeyword": "cake shop", "insightsValue": {"value": "10"}}
            ],
            "nextPageToken": "p2",
        },
        {
            "searchKeywordsCounts": [
                {"searchKeyword": "bread", "insightsValue": {"value": "120"}}
            ]
        },
    ]
    outputs = await run(
        GoogleBusinessProfileGetSearchKeywordsBlock(),
        location="locations/7",
        max_keywords=1,
    )
    assert outputs["keywords"] == [[SearchKeyword(keyword="bread", impressions=120)]]
    assert outputs["complete"] == [True]


async def test_says_when_google_had_more_searches_than_it_read(
    fake_google: FakeGoogle, run, today: date
):
    fake_google.routes[("GET", _KEYWORDS_URL)] = lambda params: {
        "searchKeywordsCounts": [
            {"searchKeyword": "bread", "insightsValue": {"value": "5"}}
        ],
        "nextPageToken": "more",
    }
    outputs = await run(
        GoogleBusinessProfileGetSearchKeywordsBlock(), location="locations/7"
    )
    assert outputs["complete"] == [False]
    assert len(fake_google.sent("GET", _KEYWORDS_URL)) == 20
