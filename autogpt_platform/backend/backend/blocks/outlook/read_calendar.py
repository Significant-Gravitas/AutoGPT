"""Read the events in an Outlook calendar."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from backend.blocks._base import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaOutput,
)
from backend.data.execution import ExecutionContext
from backend.data.model import SchemaField

from ._api import GraphAPI
from ._auth import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT, MicrosoftCredentials
from ._calendar import CalendarRangeInput, view_params
from ._events import EVENT_FIELDS, GraphEvent, OutlookEvent, calendar_path, to_event
from ._paging import read_matching
from ._times import UTC_TIMES, chosen_zone, in_utc, in_zone

TEST_EVENT = OutlookEvent(
    id="AAkALgBQAAAAAB2EAxGqZhHNm8gAqgAvhFoN",
    title="Measure garden wall",
    start_time="2026-10-05T10:00:00-04:00",
    end_time="2026-10-05T11:00:00-04:00",
    location="123 Main St, Tulsa",
    organizer="owner@example.com",
    attendees=["sam@example.com"],
    calendar_link="https://outlook.office365.com/owa/?itemid=AAkALgBQ",
)


class OutlookReadEventsBlock(Block):
    """List calendar events."""

    class Input(CalendarRangeInput):
        time_range_days: int = SchemaField(
            advanced=False,
            default=30,
            ge=1,
            le=365,
            description="Number of days to look ahead",
        )
        max_events: int = SchemaField(
            advanced=False,
            default=10,
            ge=1,
            le=100,
            description="Most events to return",
        )
        search_term: str = SchemaField(
            advanced=False,
            default="",
            description=(
                "Only events with this in their title, place, people or the "
                "start of their details"
            ),
        )
        include_declined_events: bool = SchemaField(
            default=False, description="Include events you've declined"
        )
        page_token: str = SchemaField(
            default="",
            description=(
                "next_page_token from an earlier run, for the events after it. "
                "Keep every other input unchanged."
            ),
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        event: OutlookEvent = SchemaField(description="Each event, one at a time")
        events: list[OutlookEvent] = SchemaField(
            description=(
                "The events, earliest first. An all-day event can fall on the page "
                "before or after its place in that order"
            )
        )
        next_page_token: str = SchemaField(
            description=(
                "Pass as page_token for more. It can be there even when fewer "
                "events than asked for came back."
            )
        )

    def __init__(self):
        super().__init__(
            id="80d2bf48-06df-43a1-9188-fd973013670e",
            description=(
                "List events in your Outlook calendar over a range of days. A "
                "repeating event appears once for each time it happens. Cancelled "
                "events are left out."
            ),
            categories={BlockCategory.PRODUCTIVITY, BlockCategory.DATA},
            input_schema=OutlookReadEventsBlock.Input,
            output_schema=OutlookReadEventsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "start_time": "2026-10-05T00:00:00-04:00",
                "time_range_days": 7,
            },
            test_output=[("event", TEST_EVENT), ("events", [TEST_EVENT])],
            test_mock={
                "read_events": lambda credentials, input_data, start, zone: (
                    [TEST_EVENT],
                    "",
                )
            },
            effect=BlockEffect.READ,
            display_name="Read Outlook Calendar Events",
        )

    @staticmethod
    async def read_events(
        credentials: MicrosoftCredentials,
        input_data: "OutlookReadEventsBlock.Input",
        start: datetime,
        zone: ZoneInfo,
    ) -> tuple[list[OutlookEvent], str]:
        api = GraphAPI(credentials, "calendar")
        end = start + timedelta(days=input_data.time_range_days)
        term = input_data.search_term.strip()

        def wanted(event: GraphEvent) -> bool:
            return (
                _overlaps(event, start, end, zone)
                and not event.is_cancelled
                and (input_data.include_declined_events or not event.is_declined)
                and (not term or event.mentions(term))
            )

        path = "me/calendar"
        if not input_data.page_token:
            path = await calendar_path(api, input_data.calendar)
        events, next_page = await read_matching(
            api,
            f"{path}/calendarView",
            view_params(start, end, EVENT_FIELDS, input_data.max_events),
            input_data.page_token,
            GraphEvent,
            wanted,
            prefer=UTC_TIMES,
        )
        # Graph orders all-day events by midnight in UTC, not where the user is.
        events.sort(key=lambda event: in_utc(event.starts(zone)))
        return [await to_event(event, zone) for event in events], next_page

    async def run(
        self,
        input_data: Input,
        *,
        credentials: MicrosoftCredentials,
        execution_context: ExecutionContext,
        **kwargs,
    ) -> BlockOutput:
        zone = chosen_zone(input_data.time_zone, execution_context.user_timezone)
        start = in_zone(input_data.start_time, zone)
        events, next_page = await self.read_events(credentials, input_data, start, zone)
        for event in events:
            yield "event", event
        yield "events", events
        if next_page:
            yield "next_page_token", next_page


def _overlaps(
    event: GraphEvent, start: datetime, end: datetime, zone: ZoneInfo
) -> bool:
    # In UTC, because times in one zone compare by the clock on the wall, which
    # shows the same hour twice when clocks go back.
    first, last = in_utc(start), in_utc(end)
    starts, ends = in_utc(event.starts(zone)), in_utc(event.ends(zone))
    return starts < last and (ends > first or starts == ends == first)
