"""Change and cancel Outlook calendar events."""

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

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

from ._api import GraphAPI, item_path, parse
from ._auth import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    MicrosoftCredentials,
    MicrosoftCredentialsInput,
    microsoft_credentials_field,
)
from ._calendar import (
    CHECK_CALENDAR,
    MAX_EVENT_MINUTES,
    TEST_GRAPH_EVENT,
    EventInput,
    ExistingEventInput,
)
from ._compose import MAX_SUBJECT_LENGTH, check_addresses
from ._errors import OutlookError
from ._events import EVENT_FIELDS, GraphEvent, guests
from ._times import UTC_TIMES, after_minutes, chosen_zone, graph_time, in_utc, in_zone


class OutlookUpdateEventBlock(Block):
    """Change an event."""

    class Input(ExistingEventInput, EventInput):
        event_title: str = SchemaField(
            default="",
            description="New title; empty leaves it as it is",
            advanced=False,
            max_length=MAX_SUBJECT_LENGTH,
        )
        start_time: datetime | None = SchemaField(
            default=None,
            description="New start; empty leaves it as it is",
            advanced=False,
        )
        duration_minutes: int | None = SchemaField(
            advanced=False,
            default=None,
            ge=1,
            le=MAX_EVENT_MINUTES,
            description="New length; empty leaves it as it is",
        )
        location: str = SchemaField(
            advanced=False,
            default="",
            description="New place; empty leaves it as it is",
        )
        add_guest_emails: list[str] = SchemaField(
            advanced=False,
            default_factory=list,
            description="More people to invite; those already invited stay",
        )

        @model_validator(mode="after")
        def _changes_something(self):
            if not (
                self.event_title.strip()
                or self.start_time
                or self.duration_minutes
                or self.location.strip()
                or self.add_guest_emails
            ):
                raise ValueError("Give at least one thing to change.")
            return self

    class Output(BlockSchemaOutput):
        event_id: str = SchemaField(description="ID of the event")
        event_link: str = SchemaField(description="Opens the event in Outlook")

    def __init__(self):
        super().__init__(
            id="3719fcd0-2fca-40ef-9cc3-9ad2c7ddfd21",
            description=(
                "Change the title, time, length or place of an event you "
                "organized in Outlook, or invite more people. Microsoft emails "
                "guests about the change."
            ),
            categories={BlockCategory.PRODUCTIVITY},
            input_schema=OutlookUpdateEventBlock.Input,
            output_schema=OutlookUpdateEventBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "event_id": TEST_GRAPH_EVENT.id,
                "start_time": "2026-10-06T10:00:00-04:00",
            },
            test_output=[
                ("event_id", TEST_GRAPH_EVENT.id),
                ("event_link", TEST_GRAPH_EVENT.web_link),
            ],
            test_mock={
                "update_event": lambda credentials, input_data, zone: TEST_GRAPH_EVENT
            },
            effect=BlockEffect.EXTERNAL,
            display_name="Update Outlook Event",
        )

    @staticmethod
    async def update_event(
        credentials: MicrosoftCredentials,
        input_data: "OutlookUpdateEventBlock.Input",
        zone: ZoneInfo,
    ) -> GraphEvent:
        api = GraphAPI(credentials, "calendar")
        event = await _own_event(api, input_data.event_id, "change")
        reply = await api.patch(
            item_path("me/events", event.id),
            _event_changes(input_data, event, zone),
            unknown=CHECK_CALENDAR,
        )
        return parse(GraphEvent, reply, unknown=CHECK_CALENDAR)

    async def run(
        self,
        input_data: Input,
        *,
        credentials: MicrosoftCredentials,
        execution_context: ExecutionContext,
        **kwargs,
    ) -> BlockOutput:
        check_addresses(add_guest_emails=input_data.add_guest_emails)
        zone = chosen_zone(input_data.time_zone, execution_context.user_timezone)
        event = await self.update_event(credentials, input_data, zone)
        yield "event_id", event.id
        yield "event_link", event.web_link


class OutlookCancelEventBlock(Block):
    """Cancel an event."""

    class Input(ExistingEventInput):
        credentials: MicrosoftCredentialsInput = microsoft_credentials_field("calendar")
        message: str = SchemaField(
            default="",
            description="A note for the guests about why it is cancelled",
            advanced=False,
        )

    class Output(BlockSchemaOutput):
        event_title: str = SchemaField(description="Title of the cancelled event")
        guests_notified: list[str] = SchemaField(
            description="Guests Microsoft is emailing about it; empty if it had none"
        )

    def __init__(self):
        super().__init__(
            id="06b3a35a-0309-46f5-8a7e-c930686c504f",
            description=(
                "Cancel an event you organized in Outlook. It is taken off your "
                "calendar and Microsoft emails any guests that it is cancelled."
            ),
            categories={BlockCategory.PRODUCTIVITY},
            input_schema=OutlookCancelEventBlock.Input,
            output_schema=OutlookCancelEventBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "event_id": TEST_GRAPH_EVENT.id,
            },
            test_output=[
                ("event_title", TEST_GRAPH_EVENT.subject),
                ("guests_notified", ["sam@example.com"]),
            ],
            test_mock={
                "cancel": lambda credentials, event_id, message: TEST_GRAPH_EVENT
            },
            effect=BlockEffect.EXTERNAL,
            display_name="Cancel Outlook Event",
        )

    @staticmethod
    async def cancel(
        credentials: MicrosoftCredentials, event_id: str, message: str
    ) -> GraphEvent:
        """Cancels the event and returns it as it was."""
        api = GraphAPI(credentials, "calendar")
        event = await _own_event(api, event_id, "cancel")
        path = item_path("me/events", event.id)
        if event.attendees:
            await api.post(
                f"{path}/cancel", {"comment": message}, unknown=CHECK_CALENDAR
            )
        else:
            # Microsoft cancels only meetings; an event with nobody to tell is
            # deleted instead.
            await api.delete(path, unknown=CHECK_CALENDAR)
        return event

    async def run(
        self, input_data: Input, *, credentials: MicrosoftCredentials, **kwargs
    ) -> BlockOutput:
        event = await self.cancel(
            credentials, input_data.event_id, input_data.message.strip()
        )
        yield "event_title", event.subject
        yield "guests_notified", [a.address for a in event.attendees if a.address]


def _event_changes(
    data: OutlookUpdateEventBlock.Input, event: GraphEvent, zone: ZoneInfo
) -> dict[str, Any]:
    changes: dict[str, Any] = {}
    if data.event_title.strip():
        changes["subject"] = data.event_title.strip()
    if data.location.strip():
        changes["location"] = {"displayName": data.location.strip()}
    if data.start_time or data.duration_minutes:
        if event.is_all_day:
            raise OutlookError(
                "This is an all-day event. Change its days in Outlook itself.", 400
            )
        old_start, old_end = event.starts(zone), event.ends(zone)
        start = in_zone(data.start_time, zone) if data.start_time else old_start
        end = (
            after_minutes(start, data.duration_minutes)
            if data.duration_minutes
            else in_utc(start) + (in_utc(old_end) - in_utc(old_start))
        )
        changes["start"] = graph_time(start, zone)
        changes["end"] = graph_time(end, zone)
    if data.add_guest_emails:
        changes["attendees"] = guests(event.attendees, data.add_guest_emails)
    return changes


async def _own_event(api: GraphAPI, event_id: str, action: str) -> GraphEvent:
    """The event, if it is this account's to change."""
    reply = await api.get(
        item_path("me/events", event_id), {"$select": EVENT_FIELDS}, prefer=UTC_TIMES
    )
    event = parse(GraphEvent, reply)
    if not event.is_organizer:
        organizer = event.organizer.address or "someone else"
        raise OutlookError(
            f"Only the organizer, {organizer}, can {action} this event.", 400
        )
    return event
