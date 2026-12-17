"""Enums and response models for the Famulor blocks.

Field names mirror the Famulor REST API v1 payloads
(https://docs.famulor.io/api-reference/introduction), so responses can be
validated straight off the wire. Unknown fields are ignored.
"""

from enum import Enum
from typing import Optional

from backend.sdk import BaseModel, Field


class CallStatus(str, Enum):
    """Call states accepted by the ``status`` filter of ``GET /calls``."""

    QUEUED = "queued"
    RINGING = "ringing"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    NO_ANSWER = "no_answer"
    BUSY = "busy"


class CallDirection(str, Enum):
    INBOUND = "inbound"
    OUTBOUND = "outbound"
    WEB = "web"


class FamulorAssistant(BaseModel):
    """The parts of an assistant a workflow needs to pick one."""

    id: str = Field(description="Assistant ID, used to start calls")
    name: str = Field(default="", description="Assistant name")
    is_active: bool = Field(
        default=True, description="Disabled assistants cannot place calls"
    )
    mode: Optional[str] = Field(default=None, description="Assistant engine")
    tags: list[str] = Field(default_factory=list, description="Workspace tags")


class FamulorCall(BaseModel):
    """One call as returned by ``GET /calls`` and ``GET /calls/{id}``."""

    id: str = Field(description="Call ID")
    assistant_id: Optional[str] = Field(default=None)
    direction: Optional[str] = Field(default=None)
    status: Optional[str] = Field(default=None)
    from_number: Optional[str] = Field(default=None)
    to_number: Optional[str] = Field(default=None)
    started_at: Optional[str] = Field(default=None)
    ended_at: Optional[str] = Field(default=None)
    duration_sec: Optional[int] = Field(default=None)
    summary: Optional[str] = Field(default=None, description="Post-call summary")
    sentiment: Optional[str] = Field(default=None)
    success: Optional[bool] = Field(default=None)
    recording_url: Optional[str] = Field(default=None)
    created_at: Optional[str] = Field(default=None)


class FamulorCallStarted(BaseModel):
    """Result of ``POST /calls``.

    The API answers 201 with the new call, or 202 when the call was queued
    because the workspace had no free capacity (``wait_for_capacity``).
    """

    queued: bool = Field(
        default=False, description="True when the call waits for free capacity"
    )
    call_id: str = Field(default="", description="ID of the started call")
    status: str = Field(default="", description="Initial call status")
    scheduled_callback_id: str = Field(
        default="",
        description="ID of the scheduled callback, when the call waits for free capacity",
    )
