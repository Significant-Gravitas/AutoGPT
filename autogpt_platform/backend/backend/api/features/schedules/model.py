import uuid
from typing import Any, Optional

import pydantic

from backend.data.model import CredentialsMetaInput
from backend.data.schedule import ScheduleName
from backend.util.models import GraphVersion
from backend.util.timezone_utils import MAX_TIMEZONE_LENGTH


class ScheduleCreationRequest(pydantic.BaseModel):
    graph_version: Optional[GraphVersion] = None
    name: ScheduleName
    cron: str
    inputs: dict[str, Any]
    credentials: dict[str, CredentialsMetaInput] = pydantic.Field(default_factory=dict)
    timezone: Optional[str] = pydantic.Field(
        default=None,
        max_length=MAX_TIMEZONE_LENGTH,
        description="User's timezone for scheduling (e.g., 'America/New_York'). If not provided, will use user's saved timezone or UTC.",
    )
    expert_id: Optional[str] = pydantic.Field(
        default=None,
        description="Attribute this schedule (and every run it fires) to a hired expert owned by the caller. If omitted, resolved automatically when exactly one active hired expert has this graph installed as a workflow.",
    )
    schedule_id: Optional[uuid.UUID] = pydantic.Field(
        default=None,
        description="A key for this create, sent again on a retry, that becomes the schedule's id: a retried create that was already applied returns that schedule instead of adding another.",
    )

    team_id: Optional[str] = pydantic.Field(
        default=None,
        description=(
            "Team to create the schedule under. Must be a team in the caller's "
            "org that the caller is an active member of. Omit to use the "
            "active team from the request context, falling back to the "
            "scheduled agent's team."
        ),
    )


class ResumeScheduledChatResponse(pydantic.BaseModel):
    resumed: bool


class SetScheduledChatCadenceRequest(pydantic.BaseModel):
    cron: str = pydantic.Field(
        description="One of the cadences offered for this chat, as returned by "
        "getScheduledChatCadence"
    )


class ScheduleUpdateRequest(pydantic.BaseModel):
    """Fields to change on an existing schedule; omitted fields keep their value."""

    name: Optional[ScheduleName] = None
    cron: Optional[str] = None
    inputs: Optional[dict[str, Any]] = None
    credentials: Optional[dict[str, CredentialsMetaInput]] = None
    timezone: Optional[str] = pydantic.Field(
        default=None,
        min_length=1,
        max_length=MAX_TIMEZONE_LENGTH,
        description="Timezone to evaluate the cron in (e.g., 'America/New_York'). If not provided, the schedule keeps its current timezone.",
    )
