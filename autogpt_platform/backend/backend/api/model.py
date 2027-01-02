import enum
from datetime import datetime
from typing import Any, Literal, Optional

import pydantic

from backend.data.graph import Graph
from backend.data.onboarding_steps import OnboardingStep
from backend.util.models import GraphVersion
from backend.util.timezone_name import TimeZoneName, canonicalize_timezone_name


class WSMethod(enum.Enum):
    SUBSCRIBE_GRAPH_EXEC = "subscribe_graph_execution"
    SUBSCRIBE_GRAPH_EXECS = "subscribe_graph_executions"
    UNSUBSCRIBE = "unsubscribe"
    GRAPH_EXECUTION_EVENT = "graph_execution_event"
    NODE_EXECUTION_EVENT = "node_execution_event"
    NOTIFICATION = "notification"
    ERROR = "error"
    HEARTBEAT = "heartbeat"


class WSMessage(pydantic.BaseModel):
    method: WSMethod
    data: Optional[dict[str, Any] | list[Any] | str] = None
    success: bool | None = None
    channel: str | None = None
    error: str | None = None


class WSRequestSent(pydantic.BaseModel):
    """A client's request, as it sent it."""

    method: WSMethod
    data: Optional[dict[str, Any] | list[Any] | str] = None


class WSRequestFailed(WSMessage):
    """The ``error`` answering a request the server could not handle. It names
    the request, so the client knows which subscription failed, and says
    whether sending it again can succeed. Older clients read a plain error.
    ``request`` is the request as received, unchanged: the client sends it
    again as it is, and keys its retries on it."""

    method: WSMethod = WSMethod.ERROR
    success: bool | None = False
    request: WSRequestSent
    retryable: bool


class WSAuthenticateData(pydantic.BaseModel):
    token: str = pydantic.Field(min_length=1)


class WSAuthenticateRequest(pydantic.BaseModel):
    """A socket's first message: the session token it signs in with."""

    method: Literal["authenticate"]
    data: WSAuthenticateData


# Ids are UUIDs; the bound keeps Redis channel names short.
WS_ID_MAX_LENGTH = 128


class WSSubscribeGraphExecutionRequest(pydantic.BaseModel):
    graph_exec_id: str = pydantic.Field(max_length=WS_ID_MAX_LENGTH)


class WSSubscribeGraphExecutionsRequest(pydantic.BaseModel):
    """The web app from before organizations sends the workflow alone; its
    subscription watches its user's personal organization's default team
    (`backend.api.ws_api.handle_subscribe`)."""

    graph_id: str = pydantic.Field(max_length=WS_ID_MAX_LENGTH)
    organization_id: str | None = pydantic.Field(
        default=None, max_length=WS_ID_MAX_LENGTH
    )
    team_id: str | None = pydantic.Field(default=None, max_length=WS_ID_MAX_LENGTH)


GraphCreationSource = Literal["builder", "upload"]
GraphExecutionSource = Literal["builder", "library", "onboarding"]


class CreateGraph(pydantic.BaseModel):
    graph: Graph
    source: GraphCreationSource | None = None
    team_id: Optional[str] = pydantic.Field(
        default=None,
        description=(
            "Team to create the agent under. Must be a team in the caller's "
            "org that the caller is an active member of. Omit to use the "
            "active team from the request context, falling back to org-home."
        ),
    )


class SetGraphActiveVersion(pydantic.BaseModel):
    active_graph_version: GraphVersion


class RequestTopUp(pydantic.BaseModel):
    credit_amount: int
    surface: Optional[Literal["billing"]] = pydantic.Field(
        default=None, description="Where the top-up was started; analytics only."
    )


class CloudStorageUploadResponse(pydantic.BaseModel):
    file_uri: str
    file_name: str
    size: int
    content_type: str
    expires_in_hours: int


class TimezoneResponse(pydantic.BaseModel):
    # Allow "not-set" as a special value, or any valid IANA timezone
    timezone: TimeZoneName | str


class UpdateTimezoneRequest(pydantic.BaseModel):
    timezone: TimeZoneName

    @pydantic.field_validator("timezone", mode="after")
    @classmethod
    def _canonicalize_legacy_alias(cls, value: TimeZoneName) -> TimeZoneName:
        return TimeZoneName(canonicalize_timezone_name(str(value)))


# Every terms and privacy policy version the signup page can show. Add a new
# one here, and deploy it, before the frontend's TERMS_VERSION (lib/legal.ts)
# moves to it; routes_test fails if the frontend's version is missing here.
RECOGNIZED_TERMS_VERSIONS = frozenset({"2026-10"})


class RecordUserConsentRequest(pydantic.BaseModel):
    # The frontend's TERMS_VERSION, e.g. "2026-10", or "2026-10-15" for a
    # second change in one month. ASCII digits only: `\d` would also take
    # other scripts' digits.
    terms_version: str = pydantic.Field(
        min_length=1, max_length=32, pattern=r"^[0-9]{4}-[0-9]{2}(-[0-9]{2})?$"
    )
    marketing_opt_out: bool

    @pydantic.field_validator("terms_version")
    @classmethod
    def _recognized(cls, terms_version: str) -> str:
        """Only a version the signup page has shown can be recorded, so a
        caller cannot claim acceptance of terms that were never offered."""
        if terms_version not in RECOGNIZED_TERMS_VERSIONS:
            raise ValueError("Unrecognized terms version")
        return terms_version


class UserConsentResponse(pydantic.BaseModel):
    terms_accepted_at: Optional[datetime] = None
    terms_version: Optional[str] = None
    marketing_opt_out_at: Optional[datetime] = None
    marketing_opt_out_source: Optional[str] = None


class NotificationPayload(pydantic.BaseModel):
    type: str
    event: str

    model_config = pydantic.ConfigDict(extra="allow")


class OnboardingNotificationPayload(NotificationPayload):
    # Typed enum: notifications only fire on fresh completions, where ``step`` is
    # always a current ``OnboardingStep`` (or ``None`` for ``increment_runs``).
    # Legacy step names live only in stored rows, never in emitted notifications.
    step: OnboardingStep | None


class CopilotCompletionPayload(NotificationPayload):
    session_id: str
    status: Literal["completed", "failed"]
    # The person pressed Stop; the turn still reads as failed.
    cancelled: bool = False
    # What started the turn (`turn_tracing.turn_origin`): "chat" when someone
    # sent a message. None when the path that ended the turn did not know.
    turn_origin: str | None = None
