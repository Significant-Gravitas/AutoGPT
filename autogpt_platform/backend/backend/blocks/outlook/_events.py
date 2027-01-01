"""Outlook calendar events: as Graph sends them, and as the blocks output them.

Event fields: https://learn.microsoft.com/graph/api/resources/event
"""

import asyncio
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from ._api import GraphAPI, GraphModel, item_path
from ._errors import OutlookError
from ._messages import GraphBody, GraphRecipient, readable_text
from ._paging import read_all
from ._times import from_graph, local_midnight

EVENT_FIELDS = (
    "id,subject,start,end,isAllDay,location,body,bodyPreview,organizer,attendees,"
    "isOrganizer,isCancelled,responseStatus,showAs,type,isOnlineMeeting,"
    "onlineMeeting,webLink"
)
_MAX_CALENDARS = 200


class _GraphTime(GraphModel):
    date_time: str


class _GraphLocation(GraphModel):
    display_name: str = ""


class _GraphResponse(GraphModel):
    response: str = "none"


class _GraphMeeting(GraphModel):
    join_url: str = ""


class GraphAttendee(GraphRecipient):
    type: str = "required"


class GraphEvent(GraphModel):
    id: str
    subject: str = ""
    start: _GraphTime
    end: _GraphTime
    is_all_day: bool = False
    location: _GraphLocation = Field(default_factory=_GraphLocation)
    body: GraphBody = Field(default_factory=GraphBody)
    body_preview: str = ""
    organizer: GraphRecipient = Field(default_factory=GraphRecipient)
    attendees: list[GraphAttendee] = Field(default_factory=list)
    is_organizer: bool = True
    is_cancelled: bool = False
    response_status: _GraphResponse = Field(default_factory=_GraphResponse)
    show_as: str = "busy"
    type: str = "singleInstance"
    is_online_meeting: bool = False
    online_meeting: _GraphMeeting = Field(default_factory=_GraphMeeting)
    web_link: str = ""

    def starts(self, zone: ZoneInfo) -> datetime:
        return self._moment(self.start, zone)

    def ends(self, zone: ZoneInfo) -> datetime:
        return self._moment(self.end, zone)

    def _moment(self, time: _GraphTime, zone: ZoneInfo) -> datetime:
        if self.is_all_day:
            return local_midnight(time.date_time, zone)
        return from_graph(time.date_time).astimezone(zone)

    @property
    def is_declined(self) -> bool:
        return self.response_status.response == "declined"

    def mentions(self, text: str) -> bool:
        people = [self.organizer, *self.attendees]
        searched = [
            self.subject,
            self.location.display_name,
            self.body_preview,
            *(person.address for person in people),
            *(person.email_address.name for person in people),
        ]
        return any(text.lower() in value.lower() for value in searched)


class OutlookEvent(BaseModel):
    id: str = Field(description="Event ID, which the other Outlook blocks take")
    title: str
    start_time: str = Field(
        description="With its UTC offset, or just the date for an all-day event"
    )
    end_time: str = Field(
        description="As start_time; for an all-day event, the day after its last"
    )
    is_all_day: bool = False
    location: str = ""
    description: str = Field(default="", description="The details as readable text")
    organizer: str = Field(default="", description="The organizer's email address")
    attendees: list[str] = Field(
        default_factory=list, description="Email addresses of the people invited"
    )
    has_video_call: bool = False
    video_link: str = ""
    calendar_link: str = Field(default="", description="Opens the event in Outlook")
    is_recurring: bool = Field(
        default=False, description="One of a repeating series; its ID is for it alone"
    )
    is_organizer: bool = Field(
        default=True, description="Whether it is yours to change or cancel"
    )
    show_as: str = Field(
        default="busy", description="free, tentative, busy, oof or workingElsewhere"
    )


async def to_event(event: GraphEvent, zone: ZoneInfo) -> OutlookEvent:
    start, end = event.starts(zone), event.ends(zone)
    return OutlookEvent(
        id=event.id,
        title=event.subject,
        start_time=_time_text(start, event.is_all_day),
        end_time=_time_text(end, event.is_all_day),
        is_all_day=event.is_all_day,
        location=event.location.display_name,
        description=await asyncio.to_thread(readable_text, event.body),
        organizer=event.organizer.address,
        attendees=[a.address for a in event.attendees if a.address],
        has_video_call=bool(event.is_online_meeting or event.online_meeting.join_url),
        video_link=event.online_meeting.join_url,
        calendar_link=event.web_link,
        is_recurring=event.type != "singleInstance",
        is_organizer=event.is_organizer,
        show_as=event.show_as,
    )


def guests(attendees: list[GraphAttendee], emails: list[str]) -> list[dict[str, Any]]:
    """The people already invited, as they were, and these new ones."""
    invited = {attendee.address.lower() for attendee in attendees}
    kept = [
        {
            "type": attendee.type,
            "emailAddress": attendee.email_address.model_dump(exclude_defaults=True),
        }
        for attendee in attendees
    ]
    added = {e.strip().lower(): e.strip() for e in emails if e.strip()}
    return kept + [
        {"type": "required", "emailAddress": {"address": email}}
        for key, email in added.items()
        if key not in invited
    ]


class _GraphCalendar(GraphModel):
    id: str
    name: str = ""


async def calendar_path(api: GraphAPI, calendar: str) -> str:
    """The path of a calendar given by name or ID; empty is the main one."""
    wanted = calendar.strip()
    if not wanted:
        return "me/calendar"
    calendars, _ = await read_all(
        api, "me/calendars", {"$select": "id,name"}, _GraphCalendar, _MAX_CALENDARS
    )
    matches = [c for c in calendars if c.id == wanted] or [
        c for c in calendars if c.name.lower() == wanted.lower()
    ]
    if len(matches) == 1:
        return item_path("me/calendars", matches[0].id)
    if matches:
        raise OutlookError(
            f'Outlook has {len(matches)} calendars called "{wanted}". Rename one in '
            "Outlook so they can be told apart.",
            409,
        )
    names = ", ".join(c.name for c in calendars[:10])
    raise OutlookError(
        f'Outlook has no calendar called "{wanted}". It has: {names}.', 404
    )


def _time_text(moment: datetime, all_day: bool) -> str:
    return f"{moment:%Y-%m-%d}" if all_day else moment.isoformat()
