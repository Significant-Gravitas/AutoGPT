"""Inputs and other parts the calendar blocks share."""

from datetime import datetime

from backend.blocks._base import BlockSchemaInput
from backend.data.model import SchemaField

from ._auth import MicrosoftCredentialsInput, microsoft_credentials_field
from ._events import GraphEvent
from ._times import graph_window, now_utc, utc_text

MAX_EVENT_MINUTES = 60 * 24 * 14

CHECK_CALENDAR = (
    "Check your Outlook calendar before trying again: the change may have been "
    "made and guests told."
)
TEST_GRAPH_EVENT = GraphEvent.model_validate(
    {
        "id": "AAkALgBQAAAAAB2EAxGqZhHNm8gAqgAvhFoN",
        "subject": "Measure garden wall",
        "start": {"dateTime": "2026-10-05T14:00:00.0000000"},
        "end": {"dateTime": "2026-10-05T15:00:00.0000000"},
        "attendees": [{"emailAddress": {"address": "sam@example.com"}}],
        "webLink": "https://outlook.office365.com/owa/?itemid=AAkALgBQ",
    }
)


class CalendarRangeInput(BlockSchemaInput):
    credentials: MicrosoftCredentialsInput = microsoft_credentials_field("calendar")
    start_time: datetime = SchemaField(
        advanced=False,
        default_factory=now_utc,
        description=(
            "Start of the range, now if left out. Without a UTC offset it is "
            "read as local time in time_zone."
        ),
    )
    calendar: str = SchemaField(
        default="",
        description="Calendar name; empty uses your main calendar",
        advanced=True,
    )
    time_zone: str = SchemaField(
        default="",
        description=(
            "Time zone for the times given and returned, e.g. America/New_York. "
            "Empty uses the one in your profile."
        ),
        advanced=True,
    )


class EventInput(BlockSchemaInput):
    credentials: MicrosoftCredentialsInput = microsoft_credentials_field("calendar")
    time_zone: str = SchemaField(
        default="",
        description=(
            "Time zone for a start time without a UTC offset, e.g. "
            "America/New_York. Empty uses the one in your profile."
        ),
        advanced=True,
    )


class ExistingEventInput(BlockSchemaInput):
    event_id: str = SchemaField(
        description=(
            "Event ID from Read Outlook Calendar Events. For a repeating event "
            "it is that one day's, not the whole series."
        ),
        min_length=1,
    )


def view_params(
    start: datetime, end: datetime, fields: str, page_size: int
) -> dict[str, str]:
    first, last = graph_window(start, end)
    return {
        "startDateTime": utc_text(first),
        "endDateTime": utc_text(last),
        "$select": fields,
        "$orderby": "start/dateTime",
        "$top": str(page_size),
    }
