"""Create Outlook calendar events."""

import uuid
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import field_validator

from backend.blocks._base import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaOutput,
)
from backend.data.execution import ExecutionContext
from backend.data.model import SchemaField

from ._api import GraphAPI, GraphModel, parse
from ._auth import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT, MicrosoftCredentials
from ._calendar import CHECK_CALENDAR, MAX_EVENT_MINUTES, TEST_GRAPH_EVENT, EventInput
from ._compose import MAX_SUBJECT_LENGTH, body_field, check_addresses
from ._errors import OutlookError
from ._events import GraphEvent, calendar_path, guests
from ._fields import not_blank
from ._messages import written_body
from ._times import UTC_TIMES, after_minutes, chosen_zone, graph_time, in_zone

TEAMS = "teamsForBusiness"


class OutlookCreateEventBlock(Block):
    """Add an event to the calendar."""

    class Input(EventInput):
        event_title: str = SchemaField(
            description="Title of the event",
            min_length=1,
            max_length=MAX_SUBJECT_LENGTH,
        )
        start_time: datetime = SchemaField(description="When the event starts")
        duration_minutes: int = SchemaField(
            advanced=False,
            default=60,
            ge=1,
            le=MAX_EVENT_MINUTES,
            description="How long it lasts",
        )
        location: str = SchemaField(
            advanced=False, default="", description="Where it is"
        )
        description: str = SchemaField(
            advanced=False,
            default="",
            description="Details for the event, as plain text or HTML",
        )
        guest_emails: list[str] = SchemaField(
            advanced=False,
            default_factory=list,
            description=(
                "Email addresses to invite. Microsoft always emails guests an "
                "invitation."
            ),
        )
        add_teams_meeting: bool = SchemaField(
            advanced=False,
            default=False,
            description="Add a Microsoft Teams meeting, on work and school accounts",
        )
        reminder_minutes: int | None = SchemaField(
            default=None,
            ge=0,
            description="Minutes before the start to remind you; empty uses your default",
            advanced=True,
        )
        calendar: str = SchemaField(
            default="",
            description="Calendar name; empty uses your main calendar",
            advanced=True,
        )

        _title_not_blank = field_validator("event_title")(not_blank)

    class Output(BlockSchemaOutput):
        event_id: str = SchemaField(description="ID of the event")
        event_link: str = SchemaField(description="Opens the event in Outlook")
        meeting_link: str = SchemaField(
            description=(
                "Link to join the Teams meeting, once Microsoft has made it. Read "
                "Outlook Calendar Events shows it if it is not here yet."
            )
        )

    def __init__(self):
        super().__init__(
            id="524c66a7-3f64-49bf-8f0a-af8cd617e3db",
            description=(
                "Add an event to your Outlook calendar, with guests and a Teams "
                "meeting if you like. Microsoft emails every guest an invitation."
            ),
            categories={BlockCategory.PRODUCTIVITY},
            input_schema=OutlookCreateEventBlock.Input,
            output_schema=OutlookCreateEventBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "event_title": "Measure garden wall",
                "start_time": "2026-10-05T10:00:00-04:00",
                "guest_emails": ["sam@example.com"],
            },
            test_output=[
                ("event_id", TEST_GRAPH_EVENT.id),
                ("event_link", TEST_GRAPH_EVENT.web_link),
            ],
            test_mock={
                "create_event": lambda credentials, calendar, event: TEST_GRAPH_EVENT
            },
            effect=BlockEffect.EXTERNAL,
            display_name="Create Outlook Event",
        )

    @staticmethod
    async def create_event(
        credentials: MicrosoftCredentials, calendar: str, event: dict[str, Any]
    ) -> GraphEvent:
        api = GraphAPI(credentials, "calendar")
        path = await calendar_path(api, calendar)
        if event.get("isOnlineMeeting"):
            await _check_teams(api, path)
        reply = await api.post(
            f"{path}/events",
            event,
            prefer=UTC_TIMES,
            unknown=CHECK_CALENDAR,
            repeatable=True,
        )
        return parse(GraphEvent, reply, unknown=CHECK_CALENDAR)

    async def run(
        self,
        input_data: Input,
        *,
        credentials: MicrosoftCredentials,
        execution_context: ExecutionContext,
        node_exec_id: str = "",
        **kwargs,
    ) -> BlockOutput:
        check_addresses(guest_emails=input_data.guest_emails)
        zone = chosen_zone(input_data.time_zone, execution_context.user_timezone)
        details = _new_event(input_data, zone)
        # Microsoft makes one event for repeats that carry the same key, so a
        # lost reply or a restarted step does not invite the guests twice.
        details["transactionId"] = str(
            uuid.uuid5(uuid.NAMESPACE_OID, node_exec_id)
            if node_exec_id
            else uuid.uuid4()
        )
        event = await self.create_event(credentials, input_data.calendar, details)
        yield "event_id", event.id
        yield "event_link", event.web_link
        if event.online_meeting.join_url:
            yield "meeting_link", event.online_meeting.join_url


def _new_event(data: OutlookCreateEventBlock.Input, zone: ZoneInfo) -> dict[str, Any]:
    start = in_zone(data.start_time, zone)
    event: dict[str, Any] = {
        "subject": data.event_title.strip(),
        "start": graph_time(start, zone),
        "end": graph_time(after_minutes(start, data.duration_minutes), zone),
    }
    if data.location.strip():
        event["location"] = {"displayName": data.location.strip()}
    if data.description.strip():
        event["body"] = body_field(written_body(data.description, "auto"))
    if data.guest_emails:
        event["attendees"] = guests([], data.guest_emails)
    if data.add_teams_meeting:
        event |= {"isOnlineMeeting": True, "onlineMeetingProvider": TEAMS}
    if data.reminder_minutes is not None:
        event |= {
            "isReminderOn": True,
            "reminderMinutesBeforeStart": data.reminder_minutes,
        }
    return event


class _MeetingProviders(GraphModel):
    allowed_online_meeting_providers: list[str] = []


async def _check_teams(api: GraphAPI, calendar: str) -> None:
    """Raises before anyone is invited if the calendar can't hold Teams meetings."""
    reply = await api.get(calendar, {"$select": "id,allowedOnlineMeetingProviders"})
    if TEAMS not in parse(_MeetingProviders, reply).allowed_online_meeting_providers:
        raise OutlookError(
            "This calendar can't add Teams meetings; Microsoft offers them on work "
            "and school accounts that include Teams. Turn off add_teams_meeting, or "
            "put a meeting link in the description.",
            400,
        )
