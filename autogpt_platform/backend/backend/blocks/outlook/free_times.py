"""Find the free times in an Outlook calendar."""

from datetime import datetime, time, timedelta

from pydantic import model_validator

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
from ._availability import DayHours, TimeSlot, busy_spans, free_spans, to_slot
from ._calendar import TEST_GRAPH_EVENT, CalendarRangeInput, view_params
from ._errors import OutlookError
from ._events import GraphEvent, calendar_path
from ._paging import read_all
from ._times import UTC_TIMES, chosen_zone, in_zone

# Free times are only right if every event in the range was read.
MAX_EVENTS_FOR_FREE_TIMES = 2000
_AVAILABILITY_FIELDS = "id,start,end,isAllDay,showAs,isCancelled,responseStatus"


class OutlookFindFreeTimesBlock(Block):
    """Find when the user is free."""

    class Input(CalendarRangeInput):
        time_range_days: int = SchemaField(
            advanced=False,
            default=7,
            ge=1,
            le=62,
            description="Number of days to look ahead",
        )
        minimum_minutes: int = SchemaField(
            advanced=False,
            default=30,
            ge=5,
            le=1440,
            description="Shortest free time worth listing",
        )
        day_starts: time = SchemaField(
            advanced=False,
            default=time(9),
            description="Earliest time of day to offer, e.g. 09:00",
        )
        day_ends: time = SchemaField(
            advanced=False,
            default=time(17),
            description="Latest time of day to offer, e.g. 17:00",
        )
        include_weekends: bool = SchemaField(
            advanced=False,
            default=False,
            description="Offer free times on Saturday and Sunday too",
        )
        tentative_is_busy: bool = SchemaField(
            default=True, description="Treat events marked tentative as busy"
        )

        @model_validator(mode="after")
        def _day_has_hours(self):
            if self.day_starts >= self.day_ends:
                raise ValueError("day_starts must be earlier than day_ends.")
            return self

    class Output(BlockSchemaOutput):
        free_times: list[TimeSlot] = SchemaField(
            description="When you are free, earliest first"
        )
        busy_times: list[TimeSlot] = SchemaField(
            description=(
                "When you are busy at any hour in the range, with overlapping "
                "events joined together"
            )
        )

    def __init__(self):
        super().__init__(
            id="4512fbfb-70a0-40d6-8e2c-e222b39d70e6",
            description=(
                "Find the free times in your Outlook calendar, within the hours "
                "you offer, and when you are busy. It looks at one calendar and "
                "ignores events you declined or marked as free."
            ),
            categories={BlockCategory.PRODUCTIVITY},
            input_schema=OutlookFindFreeTimesBlock.Input,
            output_schema=OutlookFindFreeTimesBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "start_time": "2026-10-05T00:00:00-04:00",
                "time_range_days": 1,
                "time_zone": "America/New_York",
            },
            test_output=[
                (
                    "free_times",
                    [
                        TimeSlot(
                            start_time="2026-10-05T09:00:00-04:00",
                            end_time="2026-10-05T10:00:00-04:00",
                            minutes=60,
                        ),
                        TimeSlot(
                            start_time="2026-10-05T11:00:00-04:00",
                            end_time="2026-10-05T17:00:00-04:00",
                            minutes=360,
                        ),
                    ],
                ),
                (
                    "busy_times",
                    [
                        TimeSlot(
                            start_time="2026-10-05T10:00:00-04:00",
                            end_time="2026-10-05T11:00:00-04:00",
                            minutes=60,
                        )
                    ],
                ),
            ],
            test_mock={
                "all_events": lambda credentials, calendar, start, end: [
                    GraphEvent.model_validate(
                        {
                            "id": TEST_GRAPH_EVENT.id,
                            "start": {"dateTime": "2026-10-05T14:00:00.0000000"},
                            "end": {"dateTime": "2026-10-05T15:00:00.0000000"},
                        }
                    )
                ]
            },
            effect=BlockEffect.READ,
            display_name="Find Outlook Free Times",
        )

    @staticmethod
    async def all_events(
        credentials: MicrosoftCredentials, calendar: str, start: datetime, end: datetime
    ) -> list[GraphEvent]:
        api = GraphAPI(credentials, "calendar")
        events, complete = await read_all(
            api,
            f"{await calendar_path(api, calendar)}/calendarView",
            view_params(start, end, _AVAILABILITY_FIELDS, 100),
            GraphEvent,
            MAX_EVENTS_FOR_FREE_TIMES,
            prefer=UTC_TIMES,
        )
        if not complete:
            raise OutlookError(
                f"This range has more than {MAX_EVENTS_FOR_FREE_TIMES} events, too "
                "many to be sure of the free times. Look at fewer days.",
                400,
            )
        return events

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
        end = start + timedelta(days=input_data.time_range_days)
        events = await self.all_events(credentials, input_data.calendar, start, end)
        busy = busy_spans(events, start, end, zone, input_data.tentative_is_busy)
        hours = DayHours(
            opens=input_data.day_starts,
            closes=input_data.day_ends,
            weekends=input_data.include_weekends,
        )
        free = free_spans(busy, start, end, hours, input_data.minimum_minutes)
        yield "free_times", [to_slot(span, zone) for span in free]
        yield "busy_times", [to_slot(span, zone) for span in busy]
