from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Any

from pydantic import BaseModel, Field

from backend.blocks._base import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.data.model import SchemaField
from backend.util.exceptions import BlockInputError

from ._auth import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    GoogleCredentials,
    GoogleCredentialsField,
    GoogleCredentialsInput,
)
from ._business_profile_api import (
    BUSINESS_SCOPE,
    GOOGLE_BUSINESS_PROFILE_DISABLED,
    PERFORMANCE_API,
    BusinessProfileInputError,
    as_dict,
    call_business_profile,
    json_objects,
    resolve_location,
)
from ._business_profile_hours import parse_date
from ._business_profile_models import translate_errors
from .business_profile_locations import LOCATION_INPUT_DESCRIPTION

# Google's daily figures arrive three to six days late, and the API keeps
# about 18 months of them.
_LAG_DAYS = 5
_HISTORY_DAYS = 540
_METRICS = {
    "BUSINESS_IMPRESSIONS_MOBILE_SEARCH": "search_views_mobile",
    "BUSINESS_IMPRESSIONS_DESKTOP_SEARCH": "search_views_desktop",
    "BUSINESS_IMPRESSIONS_MOBILE_MAPS": "maps_views_mobile",
    "BUSINESS_IMPRESSIONS_DESKTOP_MAPS": "maps_views_desktop",
    "CALL_CLICKS": "calls",
    "WEBSITE_CLICKS": "website_clicks",
    "BUSINESS_DIRECTION_REQUESTS": "direction_requests",
    "BUSINESS_CONVERSATIONS": "conversations",
    "MESSAGING_CLICKS": "message_clicks",
    "BUSINESS_BOOKINGS": "bookings",
    "BUSINESS_FOOD_ORDERS": "food_orders",
    "BUSINESS_FOOD_MENU_CLICKS": "food_menu_clicks",
}
_VIEWS = (
    "search_views_mobile",
    "search_views_desktop",
    "maps_views_mobile",
    "maps_views_desktop",
)


class BusinessMetrics(BaseModel):
    """How people found and contacted a business on Google over a period."""

    views: int = Field(
        default=0, description="Profile views on Search and Maps, all devices"
    )
    search_views_mobile: int = Field(default=0, description="Views on Search, phones")
    search_views_desktop: int = Field(
        default=0, description="Views on Search, computers"
    )
    maps_views_mobile: int = Field(default=0, description="Views on Maps, phones")
    maps_views_desktop: int = Field(default=0, description="Views on Maps, computers")
    interactions: int = Field(
        default=0,
        description="Calls, clicks, messages, bookings, orders and direction requests",
    )
    calls: int = Field(default=0, description="Taps on the call button")
    website_clicks: int = Field(default=0, description="Clicks through to the website")
    direction_requests: int = Field(default=0, description="Requests for directions")
    conversations: int = Field(default=0, description="Message conversations started")
    message_clicks: int = Field(default=0, description="Taps on the message button")
    bookings: int = Field(default=0, description="Bookings made through Google")
    food_orders: int = Field(default=0, description="Food orders made through Google")
    food_menu_clicks: int = Field(default=0, description="Clicks on the menu")


class DailyBusinessMetrics(BusinessMetrics):
    date: str = Field(description="The day, as YYYY-MM-DD")


def metrics_from_reply(
    reply: dict[str, Any],
) -> tuple[BusinessMetrics, list[DailyBusinessMetrics]]:
    """The period's totals and each day's figures. Google leaves a zero out."""
    per_day: dict[str, dict[str, int]] = defaultdict(dict)
    for multi in json_objects(reply.get("multiDailyMetricTimeSeries")):
        for series in json_objects(multi.get("dailyMetricTimeSeries")):
            field = _METRICS.get(str(series.get("dailyMetric")))
            if field is None:
                continue
            for point in json_objects(
                as_dict(series.get("timeSeries")).get("datedValues")
            ):
                day = _day(as_dict(point.get("date")))
                per_day[day][field] = per_day[day].get(field, 0) + int(
                    point.get("value") or 0
                )
    daily = [
        DailyBusinessMetrics(date=day, **_with_sums(values))
        for day, values in sorted(per_day.items())
        if day
    ]
    totals = {
        f: sum(getattr(d, f) for d in daily) for f in BusinessMetrics.model_fields
    }
    return BusinessMetrics(**totals), daily


def _with_sums(values: dict[str, int]) -> dict[str, int]:
    views = sum(values.get(field, 0) for field in _VIEWS)
    interactions = sum(v for field, v in values.items() if field not in _VIEWS)
    return {**values, "views": views, "interactions": interactions}


def _day(value: dict[str, Any]) -> str:
    try:
        return date(
            int(value["year"]), int(value["month"]), int(value["day"])
        ).isoformat()
    except (KeyError, TypeError, ValueError):
        return ""


_TEST_REPLY = {
    "multiDailyMetricTimeSeries": [
        {
            "dailyMetricTimeSeries": [
                {
                    "dailyMetric": "CALL_CLICKS",
                    "timeSeries": {
                        "datedValues": [
                            {
                                "date": {"year": 2026, "month": 12, "day": 1},
                                "value": "3",
                            },
                            {"date": {"year": 2026, "month": 12, "day": 2}},
                        ]
                    },
                },
                {
                    "dailyMetric": "BUSINESS_IMPRESSIONS_MOBILE_MAPS",
                    "timeSeries": {
                        "datedValues": [
                            {
                                "date": {"year": 2026, "month": 12, "day": 1},
                                "value": "40",
                            },
                            {
                                "date": {"year": 2026, "month": 12, "day": 2},
                                "value": "35",
                            },
                        ]
                    },
                },
            ]
        }
    ]
}
_TEST_TOTALS, _TEST_DAILY = metrics_from_reply(_TEST_REPLY)


class GoogleBusinessProfileGetPerformanceBlock(Block):
    """Daily views, calls, clicks and direction requests for a location."""

    class Input(BlockSchemaInput):
        credentials: GoogleCredentialsInput = GoogleCredentialsField([BUSINESS_SCOPE])
        location: str = SchemaField(description=LOCATION_INPUT_DESCRIPTION, default="")
        days: int = SchemaField(
            description=f"How many days to report, ending {_LAG_DAYS} days ago "
            "(Google's figures arrive a few days late)",
            default=30,
            ge=1,
            le=_HISTORY_DAYS,
        )
        start_date: str = SchemaField(
            description="First day (YYYY-MM-DD); overrides days",
            default="",
            advanced=True,
        )
        end_date: str = SchemaField(
            description="Last day (YYYY-MM-DD)", default="", advanced=True
        )
        compare_to_previous_period: bool = SchemaField(
            description="Also report the same number of days just before", default=True
        )

    class Output(BlockSchemaOutput):
        totals: BusinessMetrics = SchemaField(description="Totals for the period")
        daily: list[DailyBusinessMetrics] = SchemaField(
            description="Each day's figures"
        )
        previous_totals: BusinessMetrics = SchemaField(
            description="Totals for the period before, when compared"
        )
        start_date: str = SchemaField(description="The period's first day")
        end_date: str = SchemaField(description="The period's last day")

    def __init__(self):
        super().__init__(
            id="2f8883e5-2544-4aac-91b2-5baadda4eec7",
            display_name="Get Google Business Profile Performance",
            description=(
                "Reports how people found and contacted a business on Google Search "
                "and Maps: profile views by device, calls, website clicks, direction "
                "requests, messages, bookings and food orders, day by day, with "
                "totals compared to the period before."
            ),
            categories={BlockCategory.MARKETING, BlockCategory.DATA},
            input_schema=GoogleBusinessProfileGetPerformanceBlock.Input,
            output_schema=GoogleBusinessProfileGetPerformanceBlock.Output,
            disabled=GOOGLE_BUSINESS_PROFILE_DISABLED,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "location": "locations/9876543210",
                "start_date": "2026-12-01",
                "end_date": "2026-12-02",
                "compare_to_previous_period": False,
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("totals", _TEST_TOTALS),
                ("daily", _TEST_DAILY),
                ("start_date", "2026-12-01"),
                ("end_date", "2026-12-02"),
            ],
            test_mock={"_fetch": lambda *args, **kwargs: _TEST_REPLY},
            effect=BlockEffect.READ,
        )

    async def run(
        self, input_data: Input, *, credentials: GoogleCredentials, **kwargs
    ) -> BlockOutput:
        try:
            start, end = report_dates(input_data, _today())
        except BusinessProfileInputError as e:
            raise BlockInputError(str(e), self.name, self.id) from e
        ref = await translate_errors(
            resolve_location(credentials, input_data.location, need_account=False),
            self.name,
            self.id,
        )
        reply = await translate_errors(
            self._fetch(credentials, ref.location, start, end), self.name, self.id
        )
        totals, daily = metrics_from_reply(reply)
        yield "totals", totals
        yield "daily", daily
        before = previous_period(start, end, _today())
        if input_data.compare_to_previous_period and before:
            earlier = await translate_errors(
                self._fetch(credentials, ref.location, *before), self.name, self.id
            )
            yield "previous_totals", metrics_from_reply(earlier)[0]
        yield "start_date", start.isoformat()
        yield "end_date", end.isoformat()

    @staticmethod
    async def _fetch(
        credentials: GoogleCredentials, location: str, start: date, end: date
    ) -> dict[str, Any]:
        """One period's daily figures for ``location`` (locations/{id})."""
        params = [("dailyMetrics", metric) for metric in _METRICS] + [
            (f"dailyRange.{edge}Date.{part}", str(getattr(day, part)))
            for edge, day in (("start", start), ("end", end))
            for part in ("year", "month", "day")
        ]
        return await call_business_profile(
            "GET",
            f"{PERFORMANCE_API}/{location}:fetchMultiDailyMetricsTimeSeries",
            credentials,
            params=params,
        )


def report_dates(
    query: GoogleBusinessProfileGetPerformanceBlock.Input, today: date
) -> tuple[date, date]:
    """The period to report: the dates given, or ``days`` up to the lag."""
    end = (
        parse_date(query.end_date)
        if query.end_date.strip()
        else today - timedelta(days=_LAG_DAYS)
    )
    start = (
        parse_date(query.start_date)
        if query.start_date.strip()
        else end - timedelta(days=query.days - 1)
    )
    if start > end:
        raise BusinessProfileInputError("The start date is after the end date.")
    return start, end


def previous_period(start: date, end: date, today: date) -> tuple[date, date] | None:
    """The same number of days just before, if Google still keeps them."""
    before_end = start - timedelta(days=1)
    before_start = before_end - (end - start)
    if before_start < today - timedelta(days=_HISTORY_DAYS):
        return None
    return before_start, before_end


def _today() -> date:
    return datetime.now(timezone.utc).date()
