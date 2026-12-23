"""Chat API routes for chat session management and streaming via SSE."""

import asyncio
import contextlib
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

from autogpt_libs import auth
from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Path,
    Query,
    Request,
    Response,
    Security,
)
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)
from redis.exceptions import RedisClusterException, RedisError

from backend.api.credential_scope import credential_user_id
from backend.api.features.chat.admission import admit_chat_action, admit_chat_turn
from backend.api.features.chat.local_create_lock import client_named_local_create
from backend.api.features.chat.removed_chat import (
    CHAT_REMOVED_RESPONSE,
    chat_removed_error,
)
from backend.api.features.experts import experts_db
from backend.api.features.experts.models import Expert
from backend.api.features.local_executor.gating import is_local_executor_enabled
from backend.api.features.onboarding_dump.interview import (
    admit_onboarding_interview_turn,
    enforce_onboarding_interview_allowance,
    record_onboarding_interview_turn_started,
    typed_message_accepted,
)
from backend.api.live_auth import requires_live_resource_permission
from backend.blocks.desktop._api import DesktopStream
from backend.copilot import active_turns
from backend.copilot import service as chat_service
from backend.copilot import stream_registry, turn_queue
from backend.copilot.active_turns import (
    ConcurrentTurnLimitError,
    get_inflight_turn_limit,
    inflight_turn_limit_message,
)
from backend.copilot.at_reset import cancel_resume_at_reset_in_background
from backend.copilot.background_delivery import (
    cancel_background_subtasks,
    cancel_orphaned_background_subtasks,
)
from backend.copilot.background_task import BackgroundSessionState
from backend.copilot.computer import (
    ComputerInfo,
    DesktopRefused,
    computer_owner,
    describe_computer,
    mounts_for,
    open_desktop_from_ui,
)
from backend.copilot.config import ChatConfig, CopilotLlmAuthProvider, CopilotLLMModel
from backend.copilot.credential_selection import (
    credential_matches_selection,
    remember_selection,
)
from backend.copilot.db import (
    PaginatedMessages,
    chat_message_has_assistant_reply,
    get_chat_messages_paginated,
)
from backend.copilot.executor.utils import enqueue_cancel_task, schedule_chat_turn
from backend.copilot.expert_kickoff import (
    expert_kickoff_message_id,
    expert_kickoff_metadata,
    scoped_client_message_id,
)
from backend.copilot.gate.card_approval import record_card_decisions
from backend.copilot.limit_tracking import track_limit_exceeded, track_turn_cap
from backend.copilot.llm_attribution import is_impersonated_request
from backend.copilot.local_folders import (
    folder_session_id,
    local_folders,
    looks_like_folder_session_id,
    next_folder_id,
)
from backend.copilot.local_projects import (
    MISSING_FOLDER_CODES,
    FoundFolder,
    LocalProject,
    find_project_folders,
    get_project,
)
from backend.copilot.model import (
    CHAT_STATUS_IDLE,
    CHAT_STATUS_RUNNING,
    MAX_LOCAL_FOLDERS,
    PRIMARY_FOLDER_ID,
    AutopilotMode,
    ChatSession,
    ChatSessionInfo,
    ChatSessionMetadata,
    LocalExecutionTargetMetadata,
    LocalFolderGrant,
    PublicChatSessionMetadata,
    PublicLocalFolder,
    SessionIdConflictError,
    create_chat_session,
    delete_chat_session,
    get_adoptable_local_client_chat_session,
    get_chat_session_metadata,
    get_or_create_builder_session,
    get_or_create_client_chat_session,
    get_or_create_expert_kickoff_session,
    get_user_session_groups,
    get_user_sessions,
    update_session_autopilot_mode,
    update_session_llm_route,
    update_session_local_folders,
    update_session_pinned,
    update_session_title,
)
from backend.copilot.offers import (
    AIConnectionOffersResponse,
    EntitlementUnavailable,
    advanced_tier_entitled,
    get_connection_offers,
)
from backend.copilot.onboarding_interview import (
    INTERVIEW_NO_CONNECTION_CHANGE,
    InterviewTurnPlan,
    analytics_surface,
    is_onboarding_interview,
)
from backend.copilot.pending_message_helpers import (
    QueuePendingMessageResponse,
    SomeoneElsesTurnError,
    StreamRegistryUnavailable,
    already_accepted_response,
    client_message_in_progress_error,
    is_turn_in_flight,
    queue_pending_for_http,
    resolve_attachments_for_http,
    stop_follow_ups,
    wait_for_next_turn,
    wait_for_stopped_turn,
)
from backend.copilot.pending_message_receipts import (
    PendingMessageReceiptUnavailable,
    pending_message_was_received,
)
from backend.copilot.pending_messages import (
    accept_client_message,
    claim_client_message,
    clear_pending_messages_unsafe,
    client_message_state,
    peek_pending_messages,
    release_client_message,
)
from backend.copilot.provider_failure import ProviderFailure, ProviderFailureKind
from backend.copilot.provider_tiers import (
    ProviderTiersResponse,
    describe_provider_tiers,
)
from backend.copilot.rate_limit import (
    CoPilotUsagePublic,
    CoPilotUsageStatus,
    PlanChangedDuringRead,
    RateLimitExceeded,
    RateLimitUnavailable,
    acquire_reset_lock,
    get_daily_reset_count,
    increment_daily_reset_count,
    read_under_one_plan,
    release_reset_lock,
)
from backend.copilot.reply_timing import is_answer_text, is_model_output
from backend.copilot.response_model import (
    StreamError,
    StreamFinish,
    StreamFinishStep,
    StreamFollowUpQueued,
    StreamHeartbeat,
    StreamRecoveredError,
    StreamStart,
    StreamStartStep,
    StreamStatus,
)
from backend.copilot.service import (
    EmptyUserMessage,
    normalise_user_message,
    strip_injected_context_for_display,
)
from backend.copilot.session_permissions import resolve_session_permissions
from backend.copilot.tools.e2b_sandbox import kill_sandbox
from backend.copilot.tools.local_pc_machine import (
    MachineConnectionStaleError,
    MachineControlError,
    MachineNotConnectedError,
    MachineSessionBinding,
    activate_machine_session,
    attach_machine_session,
    detach_machine_session,
    get_machine_presence,
)
from backend.copilot.tools.local_pc_relay_protocol import RelayPresence
from backend.copilot.tools.local_pc_shim import get_shim_manager
from backend.copilot.tools.manage_presets import (
    PresetDeletedResponse,
    PresetListResponse,
    PresetUpdatedResponse,
)
from backend.copilot.tools.manage_schedules import (
    ScheduleDeletedResponse,
    ScheduleListResponse,
    ScheduleToggledResponse,
)
from backend.copilot.tools.models import (
    AgentDetailsResponse,
    AgentOutputResponse,
    AgentPreviewResponse,
    AgentSavedResponse,
    AgentsFoundResponse,
    BlockDetailsResponse,
    BlockListResponse,
    BlockOutputResponse,
    ClarificationNeededResponse,
    DocPageResponse,
    DocSearchResultsResponse,
    ErrorResponse,
    ExecutionStartedResponse,
    ExpertOnboardingResponse,
    ExpertSoulUpdatedResponse,
    FeedbackPromptToolResponse,
    InputValidationErrorResponse,
    MCPToolOutputResponse,
    MCPToolsDiscoveredResponse,
    MemoryForgetCandidatesResponse,
    MemoryForgetConfirmResponse,
    MemorySearchResponse,
    MemoryStoreResponse,
    NeedLoginResponse,
    NoResultsResponse,
    ScheduleCreatedResponse,
    SetupRequirementsResponse,
    SuggestedGoalResponse,
    TaskDecompositionResponse,
    TodoWriteResponse,
    UnderstandingUpdatedResponse,
)
from backend.copilot.tools.render_ui_models import UIBlocksResponse
from backend.copilot.transports import (
    ChatTransportsResponse,
    DefaultChatRoute,
    InvalidDefaultChatRoute,
    get_chat_transports,
    is_deployment_chat_available,
    save_default_chat_route,
)
from backend.copilot.trial_reads import sharing_trial_reads
from backend.data.credit import UsageTransactionMetadata, get_user_credit_model
from backend.data.db_accessors import (
    ChatSessionAccessGuard,
    LiveResourceAccessRevoked,
    LiveResourceAccessUnconfirmed,
    background_task_db,
    credit_db,
    require_exact_chat_session_scope,
)
from backend.data.entitlement import enforce_payment_paywall, is_user_paywalled
from backend.data.entitlement_limits import (
    check_rate_limit,
    get_global_rate_limits,
    get_usage_status,
    org_plan_decides,
    reset_daily_usage,
)
from backend.data.redis_client import get_redis_async
from backend.data.tenancy import (
    ResourceAccess,
    get_user_team_ids,
    has_live_resource_access,
)
from backend.data.understanding import get_business_understanding
from backend.data.workspace import build_files_block
from backend.data.workspace_folder import resolve_attachable_workspace_folders
from backend.integrations.codex.access import enforce_codex_access_http
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.util import tracing
from backend.util.background import spawn_background_task
from backend.util.exceptions import InsufficientBalanceError, NotFoundError
from backend.util.feature_flag import Flag, is_feature_enabled
from backend.util.sandbox_limits import SandboxLimitError
from backend.util.settings import Settings
from backend.util.text_limits import MAX_TITLE_LENGTH, MAX_URL_LENGTH, IDText

settings = Settings()

logger = logging.getLogger(__name__)

config = ChatConfig()


async def enforce_model_entitlement(
    model: CopilotLLMModel | None, session: ChatSessionInfo, user_id: str
) -> None:
    """Refuse the Advanced tier to a user who doesn't hold it in the chat's
    organization and on its connection, whatever the request names.

    Microsoft 365 Copilot owns its model choice and ignores AutoGPT's tier.
    Every other route can spend platform-gated premium inference, so a client
    that skips the picker still has to hold the Advanced entitlement.
    """
    if model != "advanced" or (
        session.metadata.llm_auth_provider == "microsoft_365_copilot"
    ):
        return
    try:
        entitled = await advanced_tier_entitled(
            user_id, session.organization_id, session.metadata.llm_auth_provider
        )
    except EntitlementUnavailable:
        raise HTTPException(
            status_code=503, detail="advanced_tier_unavailable"
        ) from None
    if not entitled:
        raise HTTPException(status_code=403, detail="advanced_tier_not_entitled")


async def enforce_platform_allowance(user_id: str, org_id: str | None) -> None:
    """Refuse a platform-billed turn when the user's allowance is spent.

    Raises 429 with a structured ``ProviderFailure`` envelope, or 503 when the
    allowance can't be read. Shared by every route that starts a turn; the
    allowance is the tier the user works under in *org_id*.
    """
    try:
        daily_limit, weekly_limit, usage_tier = await get_global_rate_limits(
            user_id,
            config.daily_cost_limit_microdollars,
            config.weekly_cost_limit_microdollars,
            org_id,
        )
        await check_rate_limit(
            user_id=user_id,
            daily_cost_limit=daily_limit,
            weekly_cost_limit=weekly_limit,
            expected_tier=usage_tier,
            org_id=org_id,
        )
    except RateLimitExceeded as e:
        track_limit_exceeded(user_id, e, surface="chat")
        # Structured envelope (not a bare string) so the frontend can
        # offer "switch to another connection" (e.g. a connected
        # BYOSUB/Codex credential) instead of only "upgrade your plan" --
        # the platform cap does not apply once the turn is billed to a
        # user-supplied credential instead of platform dollars.
        failure = ProviderFailure(
            kind=ProviderFailureKind.USAGE_LIMIT,
            message=str(e),
            auth_provider="platform",
            resets_at=int(e.resets_at.timestamp()),
        )
        raise HTTPException(status_code=429, detail=failure.as_part()) from e
    except RateLimitUnavailable as e:
        # Fail-closed on Redis brown-out: the user may already be at or
        # past their USD cap and we cannot prove otherwise. 503 + a short
        # Retry-After is the right UX (transient outage, retry shortly),
        # not 429 ("you hit your limit").
        raise HTTPException(
            status_code=503,
            detail="Rate limit service degraded, retry shortly",
            headers={"Retry-After": "30"},
        ) from e


_view_resource_context = auth.requires_resource_permission(
    auth.OrgAction.VIEW_RESOURCES,
    auth.TeamAction.VIEW_AGENTS,
)
_create_resource_context = requires_live_resource_permission(
    auth.OrgAction.CREATE_RESOURCES,
    auth.TeamAction.CREATE_AGENTS,
)
_execute_resource_context = auth.requires_resource_permission(
    auth.OrgAction.EXECUTE_RESOURCES,
    auth.TeamAction.EXECUTE_AGENTS,
)


async def _record_interview_turn_started(
    user_id: str, session_id: str, plan: InterviewTurnPlan
) -> None:
    # The person's message is in the interview now, so it outranks a voice
    # call of theirs that ended before it; a message refused before this
    # point, at the budget or the queue, outranks nothing.
    await typed_message_accepted(user_id)
    await record_onboarding_interview_turn_started(user_id, session_id, plan)


async def _chat_message_reply_status_for_http(
    message_id: str, session_id: str
) -> bool | None:
    try:
        return await chat_message_has_assistant_reply(message_id, session_id)
    except Exception as exc:
        logger.warning(f"Chat message history lookup unavailable: {type(exc).__name__}")
        raise HTTPException(
            status_code=503,
            detail="Chat service degraded, retry shortly",
            headers={"Retry-After": "30"},
        ) from exc


async def _validate_and_get_session(
    session_id: str,
    user_id: str,
    ctx: auth.RequestContext | None = None,
    access: ResourceAccess = "view",
    *,
    participants: bool = False,
) -> ChatSessionInfo:
    """Validate session exists and belongs to user.

    Returns metadata-only — callers needing the message history must use
    ``get_chat_session`` directly. Bypassing the message-loading path
    avoids a multi-KB cache deserialisation per ownership check.
    ``participants`` also lets in anyone in a multiplayer chat.
    """
    session = await get_chat_session_metadata(
        session_id, user_id, participants=participants
    )
    if not session:
        raise NotFoundError(f"Session {session_id} not found.")
    if ctx is not None:
        if session.organization_id != ctx.org_id:
            raise NotFoundError(f"Session {session_id} not found.")
        if ctx.team_id is not None and session.team_id != ctx.team_id:
            raise NotFoundError(f"Session {session_id} not found.")
        if not await has_live_resource_access(
            user_id,
            ctx.org_id,
            session.team_id,
            access,
        ):
            raise NotFoundError(f"Session {session_id} not found.")
    return session


def _refuse_archived_session(session: ChatSessionInfo) -> None:
    """A reset expert's archived chat cannot be continued."""
    if session.archived_at is not None:
        raise NotFoundError(f"Session {session.session_id} not found.")


async def _refuse_someone_elses_turn(session: ChatSessionInfo, user_id: str) -> None:
    """In a multiplayer chat a message joins only its own sender's running
    turn: each turn runs as the person who sent it, so another person's
    message waits for the reply to finish. Raises StreamRegistryUnavailable."""
    try:
        active, _ = await stream_registry.get_active_session(
            session.session_id, user_id, shared=True
        )
    except (RedisError, RedisClusterException, ConnectionError, OSError) as exc:
        raise StreamRegistryUnavailable(str(exc)) from exc
    if active is not None and active.sender_id not in (None, user_id):
        raise SomeoneElsesTurnError()


async def _validate_session_expert_writable_by_user(
    session: ChatSessionInfo,
    user_id: str,
) -> None:
    """Reject writes to an expert session *user_id* may no longer write to.

    A plain (non-expert) session is always writable and returns early. For an
    expert session the expert has to still be owned by *user_id* and still be
    hired — fired, template, deleted, and other people's experts all fail, and
    all fail as the same non-enumerable 404.
    """
    if session.expert_id is None:
        return
    if not await experts_db.owns_active_expert(user_id, session.expert_id):
        raise HTTPException(status_code=404, detail="Expert not found")


async def _validate_and_get_writable_session(
    session_id: str,
    user_id: str,
    ctx: auth.RequestContext | None = None,
    *,
    participants: bool = False,
) -> ChatSessionInfo:
    session = await _validate_and_get_session(
        session_id,
        user_id,
        ctx,
        access="execute",
        participants=participants,
    )
    _refuse_archived_session(session)
    await _validate_session_expert_writable_by_user(session, user_id)
    return session


@asynccontextmanager
async def _live_chat_session_action(
    session: ChatSessionInfo,
    user_id: str,
    access: Literal["view", "create", "execute", "delete"],
    *,
    participants: bool = False,
) -> AsyncIterator[None]:
    """An action on the chat by *user_id*, once a check says they may still
    take it: access to the chat's workspace, and the chat still theirs, or
    one they are in. A refusal, then or from the action, is a 404."""
    try:
        if not await credit_db().has_live_resource_access(
            user_id, session.organization_id, session.team_id, access
        ):
            raise LiveResourceAccessRevoked("workspace_access_revoked")
        await require_exact_chat_session_scope(
            session.session_id,
            user_id,
            session.organization_id,
            session.team_id,
            participants=participants,
        )
        yield
    except LiveResourceAccessRevoked as exc:
        raise HTTPException(status_code=404, detail="Session not found") from exc


def _chat_session_guard(
    session: ChatSessionInfo,
    user_id: str,
    *,
    participants: bool = True,
) -> ChatSessionAccessGuard:
    """Checks that *user_id* may still read the chat. A stream or a read
    writes nothing a membership change has to wait for, so it holds no locks,
    however long it runs."""
    return ChatSessionAccessGuard(
        credit_db(),
        session.session_id,
        user_id,
        session.organization_id,
        session.team_id,
        "view",
        participants=participants,
    )


CHAT_STREAM_SEND_TIMEOUT_SECONDS = 30.0
"""How long a chat stream waits to hand one frame to its reader. A reader that
stops reading would otherwise hold the stream, its subscription and its access
checks open for good."""


class _FrameSend:
    """Bounds each frame a stream hands its reader (`with send: yield ...`).
    The stream's task waits in the send, where no guarded step runs, so a send
    that outlasts `CHAT_STREAM_SEND_TIMEOUT_SECONDS`, or one still waiting when
    the reader's access goes, cancels the task."""

    def __init__(self, guard: ChatSessionAccessGuard) -> None:
        task = asyncio.current_task()
        assert task is not None
        self._task = task
        self._timer: asyncio.TimerHandle | None = None
        guard.on_loss(self._stop_a_waiting_send)

    def __enter__(self) -> None:
        self._timer = asyncio.get_running_loop().call_later(
            CHAT_STREAM_SEND_TIMEOUT_SECONDS,
            self._task.cancel,
            "chat_stream_send_timeout",
        )

    def __exit__(self, *_exc: object) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _stop_a_waiting_send(self) -> None:
        if self._timer is not None:
            self._task.cancel("chat_access_lost")


async def _require_chat_session_read(
    session: ChatSessionInfo, user_id: str, *, participants: bool = True
) -> None:
    try:
        await _chat_session_guard(
            session, user_id, participants=participants
        ).validate()
    except LiveResourceAccessRevoked as exc:
        raise HTTPException(status_code=404, detail="Session not found") from exc


async def _try_release_orphan_running(
    session_id: str, user_id: str, *, cancel_background: bool = False
) -> bool:
    """Force-release a session if it's stuck in ``chatStatus='running'``
    older than ``ORPHAN_RUNNING_RESET_SECONDS`` (its rationale is with the
    constant in ``active_turns``).  Returns
    True iff a release happened — callers map that into their response
    so the user can tell ``orphan_released`` apart from
    ``no_active_session``."""
    meta = await get_chat_session_metadata(session_id)
    if meta is None or meta.chat_status != CHAT_STATUS_RUNNING:
        return False
    # Prisma returns tz-aware UTC for ``DateTime`` columns today, but
    # treat a naive value as UTC defensively so an accidental schema
    # change can't make this subtraction raise ``TypeError``.
    updated_at = meta.updated_at
    if updated_at.tzinfo is None:
        updated_at = updated_at.replace(tzinfo=UTC)
    age = (datetime.now(UTC) - updated_at).total_seconds()
    if age <= active_turns.ORPHAN_RUNNING_RESET_SECONDS:
        return False
    if cancel_background:
        return await cancel_orphaned_background_subtasks(
            user_id, session_id, updated_at
        )
    await active_turns.release_turn_slot(user_id, session_id)
    return True


PENDING_REFUSAL_HEADERS = {
    "X-Error-Code": {
        "description": "pending_buffer_full identifies a full pending-message buffer; absent for other limits",
        "schema": {"type": "string", "enum": ["pending_buffer_full"]},
    },
    "Retry-After": {
        "description": "Seconds to wait before retrying admission",
        "schema": {"type": "integer", "minimum": 0},
    },
}


router = APIRouter(
    tags=["chat"],
)


def _strip_injected_context(message: dict) -> dict:
    """Hide server-injected context blocks from the API response.

    Returns a **shallow copy** of *message* with all server-injected XML
    blocks removed from ``content`` (if applicable).  The original dict is
    never mutated, so callers can safely pass live session dicts without
    risking side-effects.

    Handles all three injected block types — ``<memory_context>``,
    ``<env_context>``, and ``<user_context>`` — regardless of the order they
    appear at the start of the message.  Only ``user``-role messages with
    string content are touched; assistant / multimodal blocks pass through
    unchanged.
    """
    if message.get("role") == "user" and isinstance(message.get("content"), str):
        result = message.copy()
        result["content"] = strip_injected_context_for_display(message["content"])
        return result
    return message


# ========== Request/Response Models ==========


# {url: str, content: str}: the page the user attached.
MAX_CHAT_MESSAGE_LENGTH = 64_000
MAX_CONTEXT_ENTRIES = 5
ChatContext = dict[
    Annotated[str, StringConstraints(max_length=MAX_URL_LENGTH)],
    Annotated[str, StringConstraints(max_length=MAX_CHAT_MESSAGE_LENGTH)],
]


class StreamChatRequest(BaseModel):
    """Request model for streaming chat with optional context."""

    message: str = Field(max_length=MAX_CHAT_MESSAGE_LENGTH)
    is_user_message: bool = True
    context: ChatContext | None = Field(default=None, max_length=MAX_CONTEXT_ENTRIES)
    voice: bool = Field(
        default=False,
        description="Voice mode is waiting on speech. Adds one line asking the "
        "reply to open with a spoken acknowledgement before any tool call; "
        "text turns never pay for it.",
    )
    file_ids: list[IDText] | None = Field(
        default=None, max_length=20
    )  # Workspace file IDs attached to this message
    folder_ids: list[IDText] | None = Field(
        default=None,
        max_length=5,
        description="Workspace folder IDs attached to this message. Named in "
        "the message for the model to open, never expanded into their files.",
    )
    model: CopilotLLMModel | None = Field(
        default=None,
        description="Model tier: 'standard' for the default model, 'advanced' for the highest-capability model. "
        "If None, the server applies per-user LD targeting then falls back to config.",
    )
    message_id: str | None = Field(
        default=None,
        max_length=64,
        description=(
            "Optional per-click UUID generated by the frontend. The server "
            "scopes it to the authenticated user and session before using "
            "the result as ``ChatMessage.id``. Frontend / network / "
            "RMQ-redelivery retransmits of the same logical send reuse the "
            "key, and the server claims it once: a retransmit neither starts "
            "a parallel turn nor, while a turn is running, queues the "
            "message again, and gets a subscribe-only response. "
            "Distinct user clicks (even with identical text) MUST send "
            "different ids — the frontend's per-click ``crypto.randomUUID()`` "
            "guarantees that."
        ),
    )
    expert_kickoff: bool = Field(
        default=False,
        description=(
            "Marks the hidden, once-per-expert day-one kickoff. The server "
            "derives its owner-scoped message ID and persistence metadata."
        ),
    )
    autopilot_mode: AutopilotMode | None = Field(
        default=None,
        description="The chat's approval mode from this turn on; None keeps "
        "the mode it already has.",
    )


class QueuePendingMessageRequest(BaseModel):
    """Request model for queueing a follow-up while a turn is running."""

    message: str = Field(max_length=MAX_CHAT_MESSAGE_LENGTH)
    context: ChatContext | None = Field(default=None, max_length=MAX_CONTEXT_ENTRIES)
    file_ids: list[IDText] | None = Field(default=None, max_length=20)
    folder_ids: list[IDText] | None = Field(default=None, max_length=5)
    message_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="Per-send idempotency key, scoped to the user and session. "
        "Reuse on retries; use a new key for a separate send.",
    )


class PeekPendingMessagesResponse(BaseModel):
    """Response for the pending-message peek (GET) endpoint.

    Returns a read-only view of the pending buffer — messages are NOT
    consumed.  The frontend uses this to restore the queued-message
    indicator after a page refresh and to decide when to clear it once
    a turn has ended.
    """

    messages: list[str]
    count: int


class CloudExecutionTargetRequest(BaseModel):
    kind: Literal["cloud"] = "cloud"


class ExtraDirectoryRequest(BaseModel):
    """A folder picked in its own browse, as the folder picker opens a new
    browse each time."""

    browse_id: str = Field(min_length=1, max_length=256)
    directory_ref: str = Field(min_length=1, max_length=256)


class LocalExecutionTargetRequest(BaseModel):
    kind: Literal["local"] = "local"
    machine_id: str = Field(
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$",
    )
    expected_connection_id: str = Field(min_length=1, max_length=128)
    browse_id: str | None = Field(default=None, min_length=1, max_length=256)
    directory_ref: str | None = Field(default=None, min_length=1, max_length=256)
    extra_directories: list[ExtraDirectoryRequest] = Field(
        default_factory=list,
        max_length=MAX_LOCAL_FOLDERS - 1,
        description=(
            "More folders to start the chat with. directory_ref stays the "
            "chat's first folder."
        ),
    )
    project_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description=(
            "Start from one of the user's saved projects instead of picking "
            "folders: the project's folders are found on the computer."
        ),
    )

    @model_validator(mode="after")
    def _folders_or_project(self) -> "LocalExecutionTargetRequest":
        if self.project_id is not None:
            if self.browse_id or self.directory_ref or self.extra_directories:
                raise ValueError("A project names the folders; do not send folders")
        elif self.browse_id is None or self.directory_ref is None:
            raise ValueError("Pick a folder or a project")
        return self


ExecutionTargetRequest = Annotated[
    CloudExecutionTargetRequest | LocalExecutionTargetRequest,
    Field(discriminator="kind"),
]


class CreateSessionRequest(BaseModel):
    """Request model for creating (or get-or-creating) a chat session.

    Two modes, selected by the body:

    - Default: create a fresh session. ``dry_run`` is a **top-level**
      field — do not nest it inside ``metadata``.
    - Builder-bound: when ``builder_graph_id`` is set, the endpoint
      switches to **get-or-create** keyed on
      ``(user_id, builder_graph_id)``.  The builder panel calls this on
      mount so the chat persists across refreshes.  Graph ownership is
      validated inside :func:`get_or_create_builder_session`. Write-side
      scope is enforced per-tool (``edit_agent`` / ``run_agent`` reject
      any ``agent_id`` other than the bound graph) and a small blacklist
      hides tools that conflict with the panel's scope
      (``create_agent`` / ``customize_agent`` / ``get_agent_building_guide``
      — see :data:`BUILDER_BLOCKED_TOOLS`). Read-side lookups
      (``find_capability``, ``find_agent``, ``search_docs``, …) stay open.

    ``expert_id`` scopes the session to a hired expert. It must reference
    an expert owned by the caller that is neither a template nor archived,
    otherwise the request is rejected with 404. It is mutually exclusive
    with ``builder_graph_id`` (422) — builder-bound sessions are never
    expert-scoped.

    ``expert_kickoff`` switches expert creation to an atomic create-or-adopt
    mode keyed by the authenticated user and expert. It is invalid without
    ``expert_id``.

    ``session_id`` lets the client name the session up front, which makes
    the create idempotent: a retry after a lost response adopts the session
    the first attempt committed (409 if the id is someone else's or scoped
    to another expert). Builder and kickoff sessions pick their own ids, so
    it is rejected alongside them (422).

    Extra/unknown fields are rejected (422) to prevent silent mis-use.
    """

    model_config = ConfigDict(extra="forbid")

    dry_run: bool = False
    builder_graph_id: str | None = Field(default=None, max_length=128)
    llm_auth_provider: CopilotLlmAuthProvider = "platform"
    llm_credential_id: str | None = Field(default=None, max_length=128)
    expert_id: str | None = Field(default=None, max_length=128)
    expert_kickoff: bool = False
    session_id: UUID | None = None
    # The approval mode the chat starts on. Leave unset to start on the
    # expert's default (or the platform default); send only a deliberate pick.
    autopilot_mode: AutopilotMode | None = None
    execution_target: ExecutionTargetRequest = Field(
        default_factory=CloudExecutionTargetRequest
    )

    @model_validator(mode="after")
    def builder_sessions_use_cloud_execution(self) -> "CreateSessionRequest":
        if self.builder_graph_id and self.execution_target.kind == "local":
            raise ValueError("Builder-bound sessions do not support Local PC execution")
        if self.expert_kickoff and self.execution_target.kind == "local":
            raise ValueError(
                "Expert kickoff sessions do not support Local PC execution"
            )
        return self


class CreateSessionResponse(BaseModel):
    """Response model containing information on a newly created chat session."""

    id: str
    created_at: str
    user_id: str | None
    metadata: PublicChatSessionMetadata = PublicChatSessionMetadata()
    expert_id: str | None = None
    organization_id: str | None = None
    team_id: str | None = None


class ActiveStreamInfo(BaseModel):
    """Information about an active stream for reconnection."""

    turn_id: str
    last_message_id: str  # Redis Stream message ID for resumption
    # ISO-8601 timestamp (UTC) marking when the backend registered the turn
    # as running. Lets the frontend seed its elapsed-time counter so restored
    # turns show honest "time since turn started" instead of the misleading
    # "time since this mount resumed the SSE".
    started_at: str | None = None
    # The turn's last checkpoint: seed from its rows, resume the stream after it.
    checkpoint: stream_registry.TurnCheckpoint | None = None


class SessionDetailResponse(BaseModel):
    """Response model providing complete details for a chat session, including messages."""

    id: str
    created_at: str
    updated_at: str
    user_id: str | None
    chat_status: str = "idle"
    messages: list[dict]
    active_stream: ActiveStreamInfo | None = None  # Present if stream is still active
    has_more_messages: bool = False
    oldest_sequence: int | None = None
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    metadata: PublicChatSessionMetadata = PublicChatSessionMetadata()
    expert_id: str | None = None
    organization_id: str | None = None
    team_id: str | None = None
    # Several people talk in it; ``user_id`` stays the person who created it.
    is_multiplayer: bool = False
    # From the background-task record, not the transcript page: a child's
    # outcome, and whether a parent still has a continuation to come.
    background_outcome: str | None = None
    background_pending: bool = False


class SessionSummaryResponse(BaseModel):
    """Response model for a session summary (without messages)."""

    id: str
    created_at: str
    updated_at: str
    title: str | None = None
    chat_status: str = "idle"
    is_processing: bool
    source_platform: str | None = None
    is_pinned: bool = False
    is_multiplayer: bool = False
    expert_id: str | None = None
    organization_id: str | None = None
    team_id: str | None = None


class ListSessionsResponse(BaseModel):
    """Response model for listing chat sessions."""

    sessions: list[SessionSummaryResponse]
    total: int


class SessionGroupResponse(BaseModel):
    """One expert's chats in the sidebar; Otto's own when ``expert_id`` is null."""

    expert_id: str | None = None
    total: int = Field(description="Every chat in the group, not just those listed.")
    sessions: list[SessionSummaryResponse] = Field(
        description="The group's newest chats, newest first."
    )


class ListSessionGroupsResponse(BaseModel):
    """The sidebar's chats, grouped by expert, most recently active first."""

    groups: list[SessionGroupResponse]
    pinned: list[SessionSummaryResponse] = Field(
        default_factory=list,
        description="Pinned chats, newest first, when asked for separately.",
    )


class CancelSessionResponse(BaseModel):
    """Response model for the cancel session endpoint."""

    cancelled: bool
    reason: str | None = None
    discarded_messages: list[str] | None = Field(
        default=None,
        description="The user's follow-ups the Stop discarded unread, oldest "
        "first; null when the server could not tell.",
    )


class UpdateSessionTitleRequest(BaseModel):
    """Request model for updating a session's title."""

    title: str = Field(max_length=MAX_TITLE_LENGTH)

    @field_validator("title")
    @classmethod
    def title_must_not_be_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Title must not be blank")
        return stripped


class UpdateSessionPinnedRequest(BaseModel):
    """Request model for pinning/unpinning a session."""

    is_pinned: bool


async def _best_effort_detach_local_session(
    presence: RelayPresence,
    session_id: str,
) -> None:
    try:
        await detach_machine_session(presence, session_id)
    except Exception:
        logger.warning(
            "[LocalPC] Failed to detach machine attachment for session %s",
            session_id[:12],
            exc_info=True,
        )


async def _best_effort_close_folder_channel(folder_session_id_: str) -> None:
    try:
        await get_shim_manager().close_existing_session(folder_session_id_)
    except Exception:
        logger.warning(
            "[LocalPC] Failed to close data channel of folder session %s",
            folder_session_id_[:12],
            exc_info=True,
        )


async def _compensate_local_session_creation(
    presence: RelayPresence,
    session_id: str,
    *,
    user_id: str,
    organization_id: str | None,
    attach_to_undo: bool,
    inserted_target: LocalExecutionTargetMetadata | None,
    extra_session_ids: Sequence[str] = (),
) -> None:
    """Undo only what this request may have done: detach an attach it made
    or may have made (the chat's extra folders too), and delete the row only
    if it is the one this request inserted, bound to exactly
    ``inserted_target``."""
    if attach_to_undo:
        await _best_effort_detach_local_session(presence, session_id)
    for extra_session_id in extra_session_ids:
        await _best_effort_detach_local_session(presence, extra_session_id)
    if inserted_target is None:
        return
    try:
        # A Cloud create for the same id takes no Local PC lock, so it can
        # win the insert; that row is not this request's to delete. Once a
        # row exists nothing else can take its id, so checking it first is
        # safe.
        saved = await get_chat_session_metadata(session_id, user_id)
        if saved is None or saved.metadata.execution_target != inserted_target:
            return
        await delete_chat_session(
            session_id,
            user_id,
            organization_id=organization_id,
        )
    except Exception:
        logger.exception(
            "[LocalPC] Failed to delete compensated session %s",
            session_id[:12],
        )


async def _attach_one_folder(
    presence: RelayPresence,
    *,
    session_id: str,
    folder_id: str,
    browse_id: str,
    directory_ref: str,
) -> LocalFolderGrant:
    """Attach one folder as a session of its own on the computer."""
    binding = await attach_machine_session(
        presence,
        session_id=session_id,
        browse_id=browse_id,
        directory_ref=directory_ref,
    )
    if binding.session_id != session_id or binding.revision != 1:
        raise MachineControlError(
            "INVALID_SESSION_BINDING",
            "The Local PC executor returned an invalid session binding",
        )
    return LocalFolderGrant(
        folder_id=folder_id,
        directory_ref=directory_ref,
        allowed_root=binding.allowed_root,
        root_fingerprint=binding.fingerprint,
        root_grant=binding.root_grant,
        revision=binding.revision,
    )


async def _undo_extra_folder_attach(
    presence: RelayPresence, session_ids: Sequence[str]
) -> None:
    for extra_session_id in session_ids:
        await _best_effort_detach_local_session(presence, extra_session_id)


async def _attach_extra_folders(
    presence: RelayPresence,
    *,
    chat_id: str,
    directories: Sequence[ExtraDirectoryRequest],
    taken_roots: list[str],
    attempted_session_ids: list[str],
    skipped: list[ExtraDirectoryRequest] | None = None,
) -> list[LocalFolderGrant]:
    """Attach each extra folder as a session of its own on the computer.

    With ``skipped`` given, a folder the computer refuses as unavailable (gone,
    or listable but not shareable) is added to it and left out instead of
    failing the whole start.

    ``attempted_session_ids`` gets every id before its attach is sent, so a
    request that fails midway can undo an attach it never saw answered.
    ``taken_roots`` holds the roots already in the chat; a folder already there
    is refused rather than held twice.
    """
    grants: list[LocalFolderGrant] = []
    for index, directory in enumerate(directories, start=1):
        folder_id = f"f{index}"
        extra_session_id = folder_session_id(chat_id, folder_id)
        attempted_session_ids.append(extra_session_id)
        try:
            grant = await _attach_one_folder(
                presence,
                session_id=extra_session_id,
                folder_id=folder_id,
                browse_id=directory.browse_id,
                directory_ref=directory.directory_ref,
            )
        except MachineControlError as exc:
            if (
                skipped is None
                or not exc.refused
                or exc.code not in MISSING_FOLDER_CODES
            ):
                raise
            skipped.append(directory)
            continue
        if grant.allowed_root in taken_roots:
            raise MachineControlError(
                "DIRECTORY_ALREADY_ADDED",
                "That folder is already part of this conversation",
            )
        taken_roots.append(grant.allowed_root)
        grants.append(grant)
    return grants


async def _resolve_project_start(
    presence: RelayPresence,
    user_id: str,
    target: LocalExecutionTargetRequest,
) -> tuple[LocalProject, list[FoundFolder], list[str]]:
    """The user's project and the folders of it the computer can open.

    The project is looked up for this user only. Each saved folder is found
    in the computer's own browser; one that is not there is named in the
    chat's project note, so the chat starts with the rest.
    """
    assert target.project_id is not None
    project = await get_project(user_id, target.project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    if project.machine_id != target.machine_id:
        raise HTTPException(
            status_code=409,
            detail=(
                "This project is set up for another computer. "
                "Pick that computer to use it."
            ),
        )
    try:
        found, missing = await find_project_folders(presence, project.folders)
    except (MachineNotConnectedError, MachineConnectionStaleError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except MachineControlError as exc:
        raise HTTPException(
            status_code=503,
            detail="The Local PC executor could not open the project's folders",
        ) from exc
    if not found:
        raise _project_folders_missing(missing)
    return project, found, missing


def _project_folders_missing(missing: list[str]) -> HTTPException:
    return HTTPException(
        status_code=409,
        detail={
            "code": "PROJECT_FOLDERS_MISSING",
            "message": (
                "None of this project's folders could be opened on your "
                "computer. Check that they still exist."
            ),
            "missing_folders": missing,
        },
    )


async def _create_local_chat_session(
    *,
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    dry_run: bool,
    target: LocalExecutionTargetRequest,
    session_id: str | None = None,
    llm_auth_provider: CopilotLlmAuthProvider = "platform",
    llm_credential_id: str | None = None,
    expert_id: str | None = None,
    autopilot_mode: AutopilotMode | None = None,
) -> ChatSession:
    if not await is_local_executor_enabled(user_id):
        raise HTTPException(status_code=404, detail="Local PC executor is not enabled")

    config = ChatConfig()
    if expert_id is not None:
        organization_id, team_id = await experts_db.resolve_private_expert_tenancy(
            user_id, expert_id
        )

    if session_id is not None:
        existing = await get_adoptable_local_client_chat_session(
            user_id,
            session_id,
            organization_id=organization_id,
            team_id=team_id,
            expert_id=expert_id,
            machine_id=target.machine_id,
            directory_ref=target.directory_ref,
            project_id=target.project_id,
        )
        if existing is not None:
            return existing
    else:
        session_id = str(uuid4())

    # Checked after adoption: a resend adopts the session its first attempt
    # committed even if the machine has gone offline since.
    try:
        presence = await get_machine_presence(
            user_id,
            config.local_pc_executor_oauth_client_id,
            target.machine_id,
            expected_connection_id=target.expected_connection_id,
        )
    except (MachineNotConnectedError, MachineConnectionStaleError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    # A project names its folders by path: each is found through the
    # computer's own folder browser, and the chat starts with the ones found.
    project: LocalProject | None = None
    project_found: list[FoundFolder] = []
    project_missing: list[str] = []
    first_browse_id, first_directory_ref = target.browse_id, target.directory_ref
    extra_directories = list(target.extra_directories)
    if target.project_id is not None:
        project, project_found, project_missing = await _resolve_project_start(
            presence, user_id, target
        )
        first_browse_id = project_found[0].browse_id
        first_directory_ref = project_found[0].directory_ref
    assert first_browse_id is not None and first_directory_ref is not None

    # The machine refuses a second attach of a live session id, so a request
    # whose attach succeeded owns that id, including a row its create may have
    # committed before a cancellation. One the machine refused owns nothing.
    # One it never answered (a timeout, a lost connection, a cancellation)
    # may still have attached, so it is undone too: the create lock leaves no
    # other attempt that could hold the id.
    attached: MachineSessionBinding | None = None
    attach_unconfirmed = False
    extra_session_ids: list[str] = []
    # create_chat_session resolves a private expert's tenancy again, so undo
    # under the tenancy the row was saved with once it exists.
    saved_organization_id = organization_id
    inserted_target: LocalExecutionTargetMetadata | None = None
    try:
        # A project's folder the computer lists but refuses to share (a
        # read-only one, say) is left out like a missing one, and the chat
        # starts from the next saved folder.
        candidates = [
            (found.browse_id, found.directory_ref, found.path)
            for found in project_found
        ] or [(first_browse_id, first_directory_ref, "")]
        for position, (browse_id, directory_ref, path) in enumerate(candidates):
            first_browse_id, first_directory_ref = browse_id, directory_ref
            try:
                attached = await attach_machine_session(
                    presence,
                    session_id=session_id,
                    browse_id=browse_id,
                    directory_ref=directory_ref,
                )
                break
            except MachineControlError as exc:
                if (
                    project is not None
                    and exc.refused
                    and exc.code in MISSING_FOLDER_CODES
                ):
                    project_missing.append(path)
                    if position == len(candidates) - 1:
                        raise _project_folders_missing(project_missing) from exc
                    continue
                attach_unconfirmed = not exc.refused
                raise
            except BaseException:
                attach_unconfirmed = True
                raise
        assert attached is not None
        if attached.session_id != session_id or attached.revision != 1:
            raise MachineControlError(
                "INVALID_SESSION_BINDING",
                "The Local PC executor returned an invalid session binding",
            )

        if project is not None:
            extra_directories = [
                ExtraDirectoryRequest(
                    browse_id=found.browse_id, directory_ref=found.directory_ref
                )
                for found in project_found
                if found.directory_ref != first_directory_ref
                and found.path not in project_missing
            ]
        skipped_extras: list[ExtraDirectoryRequest] = []
        extra_grants = await _attach_extra_folders(
            presence,
            chat_id=session_id,
            directories=extra_directories,
            taken_roots=[attached.allowed_root],
            attempted_session_ids=extra_session_ids,
            skipped=skipped_extras if project is not None else None,
        )
        if project is not None:
            project_missing.extend(
                found.path
                for found in project_found
                if any(
                    found.directory_ref == one.directory_ref for one in skipped_extras
                )
            )
        execution_target = LocalExecutionTargetMetadata(
            machine_id=target.machine_id,
            directory_ref=first_directory_ref,
            allowed_root=attached.allowed_root,
            root_fingerprint=attached.fingerprint,
            root_grant=attached.root_grant,
            revision=attached.revision,
            project=project.snapshot(project_missing) if project else None,
        )
        inserted_target = execution_target
        session = await create_chat_session(
            user_id,
            dry_run=dry_run,
            organization_id=organization_id,
            team_id=team_id,
            session_id=session_id,
            execution_target=execution_target,
            llm_auth_provider=llm_auth_provider,
            llm_credential_id=llm_credential_id,
            expert_id=expert_id,
            autopilot_mode=autopilot_mode,
        )
        saved_organization_id = session.organization_id
        if extra_grants:
            stored_folders = await update_session_local_folders(
                session_id, user_id, lambda _current: extra_grants
            )
            if stored_folders is None:
                raise MachineControlError(
                    "SESSION_BINDING_LOST",
                    "The conversation's folders could not be saved",
                )
            session.metadata.local_folders = stored_folders
        activated = await activate_machine_session(presence, attached)
        if attached != activated:
            raise MachineControlError(
                "INVALID_SESSION_BINDING",
                "The Local PC executor activated a different session binding",
            )

        try:
            await get_shim_manager().wait_for(session_id, timeout=8.0)
            hello = await get_shim_manager().get_hello_async(session_id)
        except Exception as exc:
            raise MachineControlError(
                "SESSION_DATA_CHANNEL_UNAVAILABLE",
                "The Local PC executor did not open the session data channel",
            ) from exc
        if (
            hello is None
            or hello.machine_id != target.machine_id
            or hello.allowed_root != attached.allowed_root
        ):
            raise MachineControlError(
                "SESSION_DATA_CHANNEL_MISMATCH",
                "The Local PC executor opened a mismatched session data channel",
            )
    except BaseException as exc:
        cleanup_task = asyncio.create_task(
            _compensate_local_session_creation(
                presence,
                session_id,
                user_id=user_id,
                organization_id=saved_organization_id,
                attach_to_undo=attached is not None or attach_unconfirmed,
                inserted_target=inserted_target,
                extra_session_ids=extra_session_ids,
            )
        )
        try:
            await asyncio.shield(cleanup_task)
        except asyncio.CancelledError:
            await cleanup_task
        if isinstance(exc, asyncio.CancelledError):
            raise
        if isinstance(
            exc,
            (MachineNotConnectedError, MachineConnectionStaleError),
        ):
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if isinstance(exc, MachineControlError):
            status_code = (
                409
                if exc.code
                in {
                    "DIRECTORY_REFERENCE_INVALID",
                    "DIRECTORY_UNAVAILABLE",
                    "SESSION_ALREADY_ACTIVE",
                    "SESSION_REVISION_MISMATCH",
                    "DIRECTORY_ALREADY_ADDED",
                }
                else 503
            )
            raise HTTPException(status_code=status_code, detail=str(exc)) from exc
        raise

    await _best_effort_detach_local_session(presence, session_id)
    for extra_session_id in extra_session_ids:
        await _best_effort_detach_local_session(presence, extra_session_id)
    return session


# ========== Routes ==========


@router.get(
    "/sessions",
    dependencies=[Security(auth.requires_user)],
)
async def list_sessions(
    user_id: Annotated[str, Security(auth.get_user_id)],
    ctx: Annotated[auth.RequestContext, Security(_view_resource_context)],
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    expert_id: str | None = Query(default=None, min_length=1, max_length=128),
    pinned_first: bool = Query(
        default=True,
        description=(
            "Keep pinned sessions before recent sessions. Set false for "
            "strict recency when adopting the latest expert thread."
        ),
    ),
    autopilot_only: bool = Query(
        default=False,
        description="Only Otto's own chats, those with no expert.",
    ),
    pinned: bool | None = Query(
        default=None,
        description=(
            "Only pinned (true) or only unpinned (false) chats; both when " "left out."
        ),
    ),
) -> ListSessionsResponse:
    """
    List chat sessions for the authenticated user.

    Returns a paginated list of chat sessions belonging to the current user,
    with pinned sessions first and most-recently-updated as the tiebreaker.

    Args:
        user_id: The authenticated user's ID.
        limit: Maximum number of sessions to return (1-100).
        offset: Number of sessions to skip for pagination.
        expert_id: Restrict the listing to sessions scoped to this expert.
        pinned_first: Whether pinned sessions precede strict recency ordering.
        autopilot_only: Restrict the listing to sessions with no expert.
        pinned: Restrict the listing to pinned or to unpinned sessions.

    Returns:
        ListSessionsResponse: List of session summaries and total count.
    """
    if expert_id is not None and autopilot_only:
        raise HTTPException(
            status_code=400,
            detail="Pass expert_id or autopilot_only, not both.",
        )
    await _require_live_view(user_id, ctx.org_id, ctx.team_id)
    visible_team_ids = (
        None
        if ctx.team_id is not None
        else await get_user_team_ids(user_id, ctx.org_id)
    )
    sessions, total_count = await get_user_sessions(
        user_id,
        limit,
        offset,
        organization_id=ctx.org_id,
        team_id=ctx.team_id,
        team_ids=visible_team_ids,
        expert_id=expert_id,
        pinned_first=pinned_first,
        autopilot_only=autopilot_only,
        pinned=pinned,
    )

    running = await _running_session_ids(sessions)
    return ListSessionsResponse(
        sessions=[_session_summary(session, running) for session in sessions],
        total=total_count,
    )


@router.get(
    "/session-groups",
    dependencies=[Security(auth.requires_user)],
)
async def list_session_groups(
    user_id: Annotated[str, Security(auth.get_user_id)],
    ctx: Annotated[auth.RequestContext, Security(_view_resource_context)],
    min_per_group: int = Query(
        default=3,
        ge=1,
        le=20,
        description="The newest chats every group lists, however old.",
    ),
    limit: int = Query(
        default=30,
        ge=1,
        le=100,
        description=(
            "Chats to list in all: the newest beyond each group's minimum "
            "fill up to this. The minimums alone can pass it."
        ),
    ),
    pinned_separately: bool = Query(
        default=False,
        description=(
            "Return pinned chats in `pinned` and leave them out of the groups "
            "and their totals."
        ),
    ),
) -> ListSessionGroupsResponse:
    """
    List the user's chats grouped by expert, for the sidebar.

    Every group, Otto's own (``expert_id`` null) included, carries its real
    chat count and at least its ``min_per_group`` newest chats; the newest of
    the rest fill the list up to ``limit``, so the groups in use show more.
    The most recently active group comes first. Page further into a group
    with ``GET /sessions`` and ``expert_id``, or ``autopilot_only`` for
    Otto's.
    """
    await _require_live_view(user_id, ctx.org_id, ctx.team_id)
    visible_team_ids = (
        None
        if ctx.team_id is not None
        else await get_user_team_ids(user_id, ctx.org_id)
    )
    groups, pinned = await get_user_session_groups(
        user_id,
        min_per_group,
        limit,
        organization_id=ctx.org_id,
        team_id=ctx.team_id,
        team_ids=visible_team_ids,
        pinned_separately=pinned_separately,
    )
    running = await _running_session_ids(
        [*pinned, *(session for group in groups for session in group.sessions)]
    )
    return ListSessionGroupsResponse(
        groups=[
            SessionGroupResponse(
                expert_id=group.expert_id,
                total=group.total,
                sessions=[_session_summary(s, running) for s in group.sessions],
            )
            for group in groups
        ],
        pinned=[_session_summary(session, running) for session in pinned],
    )


async def _require_live_view(
    user_id: str, organization_id: str, team_id: str | None
) -> None:
    """A list's check: the reader may still view the workspace the request
    names. At an organization's home the list also takes in the chats of the
    teams `get_user_team_ids` reads the reader active in, the live teams of
    an organization they are active in, which every member may view: those
    need no check of their own."""
    if not await has_live_resource_access(user_id, organization_id, team_id, "view"):
        raise HTTPException(status_code=404, detail="Session not found")


async def _running_session_ids(sessions: list[ChatSessionInfo]) -> set[str]:
    """Which of these sessions have a turn streaming right now, read from
    Redis in one batch. A Redis failure counts every session as idle."""
    if not sessions:
        return set()
    try:
        redis = await get_redis_async()
        pipe = redis.pipeline(transaction=False)
        for session in sessions:
            # Use the canonical helper so the hash-tag braces match every
            # other writer; building the key inline drops the braces and
            # silently misses every running session on cluster mode.
            pipe.hget(
                stream_registry.get_session_meta_key(session.session_id),
                "status",
            )
        statuses = await asyncio.wait_for(pipe.execute(), timeout=5)
    except Exception:
        logger.warning(
            "Failed to fetch processing status from Redis; defaulting to empty"
        )
        return set()
    return {
        session.session_id
        for session, status in zip(sessions, statuses)
        if status == "running"
    }


def _session_summary(
    session: ChatSessionInfo, running: set[str]
) -> SessionSummaryResponse:
    return SessionSummaryResponse(
        id=session.session_id,
        created_at=session.started_at.isoformat(),
        updated_at=session.updated_at.isoformat(),
        title=session.title,
        chat_status=session.chat_status,
        is_processing=session.session_id in running,
        source_platform=session.metadata.source_platform,
        is_pinned=session.is_pinned,
        is_multiplayer=session.is_multiplayer,
        expert_id=session.expert_id,
        organization_id=session.organization_id,
        team_id=session.team_id,
    )


@router.get(
    "/transports",
    dependencies=[Security(auth.requires_user)],
)
async def list_chat_transports(
    user_id: Annotated[str, Security(credential_user_id)],
) -> ChatTransportsResponse:
    """Every transport the user can chat over.

    Exactly one carries ``default: true`` — the connection this user chose in
    Settings, or the server's own pick when they haven't chosen one.
    """
    return ChatTransportsResponse(transports=await get_chat_transports(user_id))


@router.get(
    "/connections",
    dependencies=[Security(auth.requires_user)],
)
async def list_chat_connections(
    user_id: Annotated[str, Security(credential_user_id)],
    ctx: Annotated[auth.RequestContext, Security(auth.get_request_context)],
) -> AIConnectionOffersResponse:
    """Every AI connection the user can chat over, described by the server.

    Additive alongside ``GET /transports``, which keeps its shape. This
    carries what a client would otherwise have to infer — provider family,
    what backs a run, the quality tiers, and the limitations that apply —
    so product and billing statements come from the side that enforces them.
    """
    return AIConnectionOffersResponse(
        offers=await get_connection_offers(user_id, ctx.org_id)
    )


@router.get(
    "/model-tiers",
    dependencies=[Security(auth.requires_user)],
)
async def list_provider_model_tiers(
    user_id: Annotated[str, Security(auth.get_user_id)],
) -> ProviderTiersResponse:
    """What each provider's quality tiers resolve to, whoever you are.

    ``GET /connections`` answers "what can you pick", and deliberately omits
    a connection nobody can select. That makes it the wrong source for the
    surfaces that describe a provider *before* the user has one -- the
    connect dialog, and the plan cards selling a plan they have not bought.
    Those need "ChatGPT's Advanced tier is 5.6 Sol", which is a fact about
    the catalog rather than about this user's entitlements.

    User-scoped only because the engine is: which model a tier maps to
    depends on the path a turn will run on. Says nothing about access.
    """
    return ProviderTiersResponse(providers=await describe_provider_tiers(user_id))


class SetDefaultTransportRequest(BaseModel):
    """The connection new chats should start on.

    ``auth_provider: null`` clears the choice and hands the decision back to
    the server. A user-backed provider requires naming the credential, so the
    default keeps pointing at one account rather than whichever account exists.
    """

    model_config = ConfigDict(extra="forbid")

    auth_provider: CopilotLlmAuthProvider | None = None
    credential_id: str | None = Field(default=None, max_length=128)


@router.put(
    "/transports/default",
    dependencies=[Security(auth.requires_user)],
    responses={
        404: {"description": "The credential or user profile was not found"},
    },
)
async def set_default_chat_transport(
    user_id: Annotated[str, Security(credential_user_id)],
    request: SetDefaultTransportRequest,
) -> ChatTransportsResponse:
    """Save the connection every new chat starts on.

    Applies to chats nobody routed explicitly — a fresh session in the web
    app, and every conversation that arrives without a request to read a route
    from: bot links, schedules, briefings, dream passes. It does not touch a
    conversation that already exists; sessions keep the route they were
    created with.
    """
    try:
        transports = await save_default_chat_route(
            user_id,
            DefaultChatRoute(
                auth_provider=request.auth_provider,
                credential_id=request.credential_id,
            ),
        )
    except InvalidDefaultChatRoute as e:
        raise HTTPException(
            status_code=404 if e.detail.endswith("_credential_not_found") else 422,
            detail=e.detail,
        ) from e
    return ChatTransportsResponse(transports=transports)


async def _new_session_expert(user_id: str, expert_id: str | None) -> Expert | None:
    if expert_id is None:
        return None
    return await experts_db.get_expert(user_id, expert_id)


async def _resolve_new_session_llm_route(
    user_id: str,
    request: CreateSessionRequest | None,
) -> tuple[CopilotLlmAuthProvider, str | None]:
    auth_provider = request.llm_auth_provider if request else "platform"
    credential_id = request.llm_credential_id if request else None

    if auth_provider == "codex":
        await enforce_codex_access_http(user_id)

    if request is not None and request.builder_graph_id is not None:
        if auth_provider != "platform" or credential_id is not None:
            raise HTTPException(
                status_code=422,
                detail=f"{auth_provider}_builder_session_unsupported",
            )
        if not is_deployment_chat_available():
            raise HTTPException(
                status_code=503,
                detail="chat_transport_not_configured",
            )
        return "platform", None

    transports = await get_chat_transports(user_id)
    if request is not None:
        route_was_explicit = bool(
            {"llm_auth_provider", "llm_credential_id"} & request.model_fields_set
        )
        if route_was_explicit:
            if auth_provider == "platform" and credential_id is not None:
                raise HTTPException(
                    status_code=422,
                    detail="codex_credential_not_allowed",
                )
            if auth_provider != "platform" and credential_id is None:
                raise HTTPException(
                    status_code=422,
                    detail=f"{auth_provider}_credential_required",
                )
            selected_route = next(
                (
                    transport
                    for transport in transports
                    if transport.auth_provider == auth_provider
                    and transport.credential_id == credential_id
                    and transport.available
                ),
                None,
            )
            if selected_route is None:
                if auth_provider != "platform":
                    raise HTTPException(
                        status_code=404,
                        detail=f"{auth_provider}_credential_not_found",
                    )
                raise HTTPException(
                    status_code=503,
                    detail="chat_transport_not_configured",
                )
            return auth_provider, credential_id

    default_route = next(
        (transport for transport in transports if transport.default),
        None,
    )
    if default_route is not None:
        return default_route.auth_provider, default_route.credential_id
    if any(transport.available for transport in transports):
        raise HTTPException(
            status_code=409,
            detail="chat_transport_selection_required",
        )
    raise HTTPException(
        status_code=503,
        detail="chat_transport_not_configured",
    )


@router.post("/sessions")
async def create_session(
    user_id: Annotated[str, Security(auth.get_user_id)],
    ctx: Annotated[auth.RequestContext, _create_resource_context],
    request: CreateSessionRequest | None = None,
) -> CreateSessionResponse:
    """Create (or get-or-create) a chat session.

    Four modes, selected by the request body:

    - Default: create a fresh session for the user. ``dry_run=True`` forces
      run_capability and run_agent calls to use dry-run simulation.
    - Builder-bound: when ``builder_graph_id`` is set, get-or-create keyed
      on ``(user_id, builder_graph_id)``. Returns the existing session for
      that graph or creates one locked to it.  Graph ownership is validated
      inside :func:`get_or_create_builder_session`; raises 404 on
      unauthorized access.  Write-side scope is enforced per-tool
      (``edit_agent`` / ``run_agent`` reject any ``agent_id`` other than
      the bound graph) and a small blacklist hides tools that conflict
      with the panel's scope (see :data:`BUILDER_BLOCKED_TOOLS`).
    - Expert kickoff: atomically create or adopt the canonical first session
      for ``(user_id, expert_id)``.
    - Client-named: when ``session_id`` is set, a plain or expert create
      adopts the session that id already names, so a retry after a lost
      response never leaves an empty session behind.

    Args:
        user_id: The authenticated user ID parsed from the JWT (required).
        request: Optional request body with ``dry_run``,
            ``builder_graph_id``, ``expert_id``, ``expert_kickoff`` and/or
            ``session_id``.

    Returns:
        CreateSessionResponse: Details of the resulting session.
    """
    request = request or CreateSessionRequest()
    dry_run = request.dry_run if request else False
    builder_graph_id = request.builder_graph_id if request else None
    expert_id = request.expert_id if request else None
    expert_kickoff = request.expert_kickoff if request else False
    autopilot_mode = request.autopilot_mode if request else None
    client_session_id = (
        str(request.session_id) if request and request.session_id else None
    )

    if client_session_id and (builder_graph_id or expert_kickoff):
        raise HTTPException(
            status_code=422,
            detail="session_id cannot be combined with builder_graph_id or expert_kickoff",
        )
    if client_session_id and looks_like_folder_session_id(client_session_id):
        # A folder's session on the computer is named <chat id>-f<n>; a chat
        # id of that shape could be taken for one.
        raise HTTPException(status_code=422, detail="Invalid session_id")

    if expert_kickoff and expert_id is None:
        raise HTTPException(
            status_code=422,
            detail="expert_kickoff requires expert_id",
        )

    # The builder branch below ignores expert_id, so accepting both would
    # validate the expert and then silently drop the scoping. Reject upfront.
    if builder_graph_id and expert_id:
        raise HTTPException(
            status_code=422,
            detail="builder_graph_id and expert_id are mutually exclusive",
        )

    # The expert and the connection don't depend on each other, so they are
    # looked up side by side. Both lookups end before either is acted on, and
    # the expert's failures come first: a failed lookup, then a missing or
    # archived expert (404), then the connection's error.
    expert, route = await asyncio.gather(
        _new_session_expert(user_id, expert_id),
        _resolve_new_session_llm_route(user_id, request),
        return_exceptions=True,
    )
    if isinstance(expert, BaseException):
        raise expert
    if expert_id is not None and (expert is None or expert.is_archived):
        raise HTTPException(status_code=404, detail="Expert not found")
    if isinstance(route, BaseException):
        raise route
    llm_auth_provider, llm_credential_id = route

    # A private expert's chat runs in the organization the expert was hired
    # into, so that one's plan decides, as for every message after it,
    # whichever organization the request names.
    await admit_chat_turn(
        user_id,
        expert.organization_id if expert is not None else ctx.org_id,
        route=llm_auth_provider,
        action="start chats",
        on_screen=ctx.org_id,
    )

    logger.info(
        f"Creating session with user_id: "
        f"...{user_id[-8:] if len(user_id) > 8 else '<redacted>'}"
        f"{', dry_run=True' if dry_run else ''}"
        f"{f', builder_graph_id={builder_graph_id}' if builder_graph_id else ''}"
        f"{f', expert_id={expert_id}' if expert_id else ''}"
        f"{', expert_kickoff=True' if expert_kickoff else ''}"
    )

    if request.execution_target.kind == "local":
        try:
            async with client_named_local_create(user_id, client_session_id):
                session = await _create_local_chat_session(
                    user_id=user_id,
                    organization_id=ctx.org_id,
                    team_id=ctx.team_id,
                    dry_run=dry_run,
                    target=request.execution_target,
                    session_id=client_session_id,
                    llm_auth_provider=llm_auth_provider,
                    llm_credential_id=llm_credential_id,
                    expert_id=expert_id,
                    autopilot_mode=autopilot_mode,
                )
        except SessionIdConflictError as e:
            raise HTTPException(
                status_code=409, detail="Session id already in use"
            ) from e
        except experts_db.ExpertNotFoundError as e:
            raise HTTPException(status_code=404, detail="Expert not found") from e
        except experts_db.ExpertPrivateTenancyNotFoundError as e:
            raise HTTPException(
                status_code=503,
                detail="Your expert workspace is still being set up. Try again shortly.",
            ) from e
    elif builder_graph_id:
        if llm_auth_provider != "platform":
            raise HTTPException(
                status_code=422,
                detail=f"{llm_auth_provider}_builder_session_unsupported",
            )
        session = await get_or_create_builder_session(
            user_id,
            builder_graph_id,
            organization_id=ctx.org_id,
            team_id=ctx.team_id,
            autopilot_mode=autopilot_mode,
        )
    elif expert_kickoff and expert_id is not None:
        session = await get_or_create_expert_kickoff_session(
            user_id,
            expert_id,
            dry_run=dry_run,
            organization_id=ctx.org_id,
            team_id=ctx.team_id,
            llm_auth_provider=llm_auth_provider,
            llm_credential_id=llm_credential_id,
            autopilot_mode=autopilot_mode,
        )
    else:
        try:
            if client_session_id:
                session = await get_or_create_client_chat_session(
                    user_id,
                    client_session_id,
                    dry_run=dry_run,
                    organization_id=ctx.org_id,
                    team_id=ctx.team_id,
                    llm_auth_provider=llm_auth_provider,
                    llm_credential_id=llm_credential_id,
                    expert_id=expert_id,
                    autopilot_mode=autopilot_mode,
                )
            else:
                session = await create_chat_session(
                    user_id,
                    dry_run=dry_run,
                    organization_id=ctx.org_id,
                    team_id=ctx.team_id,
                    llm_auth_provider=llm_auth_provider,
                    llm_credential_id=llm_credential_id,
                    expert_id=expert_id,
                    autopilot_mode=autopilot_mode,
                )
        except SessionIdConflictError as e:
            raise HTTPException(
                status_code=409, detail="Session id already in use"
            ) from e
        except experts_db.ExpertNotFoundError as e:
            raise HTTPException(status_code=404, detail="Expert not found") from e
        except experts_db.ExpertPrivateTenancyNotFoundError as e:
            raise HTTPException(
                status_code=503,
                detail="Your expert workspace is still being set up. Try again shortly.",
            ) from e

    return CreateSessionResponse(
        id=session.session_id,
        created_at=session.started_at.isoformat(),
        user_id=session.user_id,
        metadata=PublicChatSessionMetadata.from_internal(session.metadata),
        expert_id=session.expert_id,
        organization_id=session.organization_id,
        team_id=session.team_id,
    )


@router.get(
    "/sessions/{session_id}/computer",
    dependencies=[Security(auth.requires_user)],
    responses={404: {"description": "Session not found or access denied"}},
)
async def get_session_computer(
    session_id: str,
    user_id: Annotated[str, Security(auth.get_user_id)],
) -> ComputerInfo:
    """The computer behind this chat.

    A plain chat has its own box; a chat that runs as a hired expert reports
    the expert's persistent computer instead. Listing never wakes a paused box.
    """
    # Metadata only: the panel polls this, and the history is not needed.
    session = await _validate_and_get_session(session_id, user_id)
    return await describe_computer(
        computer_owner(session_id, session.expert_id),
        mounts_for(user_id, session.expert_id),
    )


@router.post(
    "/sessions/{session_id}/desktop",
    dependencies=[Security(auth.requires_user)],
    responses={
        402: {"description": "The plan of the organization the chat runs in"},
        404: {"description": "Session not found or access denied"},
        409: {"description": "The chat runs on a Local PC, not in a cloud box"},
        429: {"description": "Usage allowance spent, or too many sandboxes running"},
        502: {"description": "The desktop could not be started"},
        503: {"description": "E2B is not configured"},
    },
)
async def start_session_desktop(
    session_id: str,
    user_id: Annotated[str, Security(auth.get_user_id)],
    ctx: Annotated[auth.RequestContext, Security(auth.get_request_context)],
) -> DesktopStream:
    """Start or resume the desktop behind this chat and return its live stream.

    Same box the ``start_desktop`` tool uses from inside a turn, so the side
    panel and the model always look at one screen. The plan of the
    organization the chat runs in decides, whichever one the request names.
    """
    # Same gate as a turn: an archived expert's chat must not resurrect the
    # expert's box (the archive already killed it, and nothing would kill
    # the new one).
    session = await _validate_and_get_writable_session(session_id, user_id)
    await admit_chat_action(user_id, session.organization_id, on_screen=ctx.org_id)
    # A Local PC chat's commands run on the user's computer; a cloud box here
    # would be a second machine the panel calls the chat's own.
    if session.metadata.execution_target.kind == "local":
        raise HTTPException(
            status_code=409,
            detail="This chat runs on your Local PC, so it has no cloud desktop.",
        )
    api_key = ChatConfig().active_e2b_api_key
    if not api_key:
        raise HTTPException(
            status_code=503, detail="E2B is not configured on this deployment."
        )
    try:
        stream, _created, _shared = await open_desktop_from_ui(
            computer_owner(session_id, session.expert_id),
            mounts_for(user_id, session.expert_id),
            api_key,
            user_id=user_id,
            session_id=session_id,
            organization_id=session.organization_id,
        )
    except (DesktopRefused, SandboxLimitError) as refusal:
        raise HTTPException(status_code=429, detail=str(refusal))
    except Exception as exc:
        logger.error(
            "[E2B] start_session_desktop failed for %s: %s",
            session_id[:12],
            exc,
            exc_info=True,
        )
        # The cause is in the server log; provider errors can carry sandbox
        # ids and infrastructure detail that the client has no use for.
        raise HTTPException(status_code=502, detail="Failed to start the desktop.")
    return stream


class AddLocalFolderRequest(BaseModel):
    expected_connection_id: str = Field(min_length=1, max_length=128)
    browse_id: str = Field(min_length=1, max_length=256)
    directory_ref: str = Field(min_length=1, max_length=256)


class LocalFoldersResponse(BaseModel):
    """Every folder of a Local PC chat, the first one first."""

    folders: list[PublicLocalFolder]


class _FolderChangeRefused(Exception):
    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


def _public_folders(
    session_id: str, metadata: ChatSessionMetadata
) -> LocalFoldersResponse:
    return LocalFoldersResponse(
        folders=[
            PublicLocalFolder(
                folder_id=folder.folder_id, allowed_root=folder.allowed_root
            )
            for folder in local_folders(session_id, metadata)
            if not folder.removing
        ]
    )


@router.post(
    "/sessions/{session_id}/folders",
    dependencies=[
        Security(auth.requires_user),
        Depends(enforce_payment_paywall),
    ],
    responses={
        404: {"description": "Session not found or not a Local PC session"},
        409: {"description": "The folder cannot be added"},
    },
)
async def add_local_folder(
    session_id: str,
    request: AddLocalFolderRequest,
    user_id: Annotated[str, Security(auth.get_user_id)],
    ctx: Annotated[auth.RequestContext, Security(_execute_resource_context)],
) -> LocalFoldersResponse:
    """Add a folder on the chat's computer; the expert can use it from the
    chat's next message."""
    session = await _validate_and_get_writable_session(session_id, user_id, ctx)
    session = await _recover_removing_folders(session, user_id, ctx)
    target = session.metadata.execution_target
    if target.kind != "local" or not await is_local_executor_enabled(user_id):
        raise HTTPException(status_code=404, detail="Not a Local PC session")
    if len(local_folders(session_id, session.metadata)) >= MAX_LOCAL_FOLDERS:
        raise HTTPException(
            status_code=409,
            detail=f"A conversation holds at most {MAX_LOCAL_FOLDERS} folders",
        )
    try:
        presence = await get_machine_presence(
            user_id,
            ChatConfig().local_pc_executor_oauth_client_id,
            target.machine_id,
            expected_connection_id=request.expected_connection_id,
        )
    except (MachineNotConnectedError, MachineConnectionStaleError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    folder_id = next_folder_id(session.metadata)
    extra_session_id = folder_session_id(session_id, folder_id)
    attached_session_ids: list[str] = [extra_session_id]
    try:
        try:
            grant = await _attach_one_folder(
                presence,
                session_id=extra_session_id,
                folder_id=folder_id,
                browse_id=request.browse_id,
                directory_ref=request.directory_ref,
            )
        except MachineControlError as attach_exc:
            # A refusal proves the attach changed nothing, and the session id
            # may belong to a live session (SESSION_ALREADY_ACTIVE): detaching
            # it would break that one. Any other failure may have reached the
            # machine first, so it is still undone.
            if attach_exc.refused:
                attached_session_ids.clear()
            raise

        def add(current: list[LocalFolderGrant]) -> list[LocalFolderGrant]:
            roots = {target.allowed_root, *(f.allowed_root for f in current)}
            if len(current) + 2 > MAX_LOCAL_FOLDERS:
                raise _FolderChangeRefused(
                    f"A conversation holds at most {MAX_LOCAL_FOLDERS} folders"
                )
            if grant.allowed_root in roots:
                raise _FolderChangeRefused(
                    "That folder is already part of this conversation"
                )
            if any(f.folder_id == folder_id for f in current):
                raise _FolderChangeRefused("Another folder was just added; try again")
            return [*current, grant]

        # Detach before the grant is stored. A turn that starts after the
        # write restores this folder, and a later detach would stop that child.
        await _best_effort_detach_local_session(presence, extra_session_id)
        # Detached: a failure below must not detach this id again, because by
        # then it may belong to another add's folder that a turn just restored.
        attached_session_ids.clear()
        stored = await update_session_local_folders(session_id, user_id, add)
        if stored is None:
            raise HTTPException(status_code=404, detail="Session not found")
    except BaseException as exc:
        cleanup = asyncio.create_task(
            _undo_extra_folder_attach(presence, attached_session_ids)
        )
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            await cleanup
        if isinstance(exc, _FolderChangeRefused):
            raise HTTPException(status_code=409, detail=exc.detail) from exc
        if isinstance(exc, MachineControlError):
            refusal = exc.code in {
                "DIRECTORY_REFERENCE_INVALID",
                "DIRECTORY_UNAVAILABLE",
                "SESSION_ALREADY_ACTIVE",
                "DIRECTORY_ALREADY_ADDED",
            }
            raise HTTPException(
                status_code=409 if refusal else 503, detail=str(exc)
            ) from exc
        raise
    return LocalFoldersResponse(
        folders=[
            *_public_folders(session_id, session.metadata).folders[:1],
            *(
                PublicLocalFolder(folder_id=f.folder_id, allowed_root=f.allowed_root)
                for f in stored
            ),
        ]
    )


@router.delete(
    "/sessions/{session_id}/folders/{folder_id}",
    dependencies=[Security(auth.requires_user)],
    responses={
        404: {"description": "Session or folder not found"},
        409: {"description": "The first folder cannot be removed"},
    },
)
async def remove_local_folder(
    session_id: str,
    folder_id: Annotated[str, Path(pattern=r"^f[0-9]{1,3}$")],
    user_id: Annotated[str, Security(auth.get_user_id)],
    expected_root: Annotated[str, Query(min_length=1, max_length=32_767)],
    ctx: Annotated[auth.RequestContext, Security(_execute_resource_context)],
) -> LocalFoldersResponse:
    """Remove a folder added after the first. A command still running in it
    is stopped; the chat's other folders are untouched."""
    session = await _validate_and_get_writable_session(session_id, user_id, ctx)
    held = next(
        (f for f in session.metadata.local_folders if f.folder_id == folder_id),
        None,
    )
    retrying = held is not None and held.removing and held.allowed_root == expected_root
    session = await _recover_removing_folders(session, user_id, ctx)
    target = session.metadata.execution_target
    if target.kind != "local":
        raise HTTPException(status_code=404, detail="Not a Local PC session")
    if folder_id == PRIMARY_FOLDER_ID:
        raise HTTPException(
            status_code=409, detail="The first folder of a conversation stays"
        )
    if retrying and not any(
        f.folder_id == folder_id for f in session.metadata.local_folders
    ):
        return _public_folders(session_id, session.metadata)

    def same_folder(folder: LocalFolderGrant) -> bool:
        return folder.folder_id == folder_id and folder.allowed_root == expected_root

    def mark_removing(current: list[LocalFolderGrant]) -> list[LocalFolderGrant]:
        held = next((f for f in current if f.folder_id == folder_id), None)
        if held is None or not same_folder(held):
            raise _FolderChangeRefused("Folder not found")
        return [
            f.model_copy(update={"removing": True}) if f.folder_id == folder_id else f
            for f in current
        ]

    def drop(current: list[LocalFolderGrant]) -> list[LocalFolderGrant]:
        held = next((f for f in current if f.folder_id == folder_id), None)
        if held is None:
            return current
        if not same_folder(held):
            raise _FolderChangeRefused("Folder not found")
        if not held.removing:
            # The id was freed and given to a new folder with the same root.
            return current
        return [f for f in current if f.folder_id != folder_id]

    if not any(same_folder(f) for f in session.metadata.local_folders):
        raise HTTPException(status_code=404, detail="Folder not found")

    # Mark the grant before cleanup so a new turn cannot restore it, and keep
    # the id reserved until the computer has let go.
    try:
        marked = await update_session_local_folders(session_id, user_id, mark_removing)
    except _FolderChangeRefused as exc:
        raise HTTPException(status_code=404, detail=exc.detail) from exc
    if marked is None:
        raise HTTPException(status_code=404, detail="Session not found")

    extra_session_id = folder_session_id(session_id, folder_id)
    cleanup = asyncio.create_task(
        _finish_removing_folder(
            session_id,
            user_id,
            target.machine_id,
            extra_session_id,
            drop,
            folder_id=folder_id,
        )
    )
    try:
        stored = await asyncio.shield(cleanup)
    except asyncio.CancelledError:
        stored = await cleanup
        raise
    return LocalFoldersResponse(
        folders=[
            *_public_folders(session_id, session.metadata).folders[:1],
            *(
                PublicLocalFolder(folder_id=f.folder_id, allowed_root=f.allowed_root)
                for f in stored
                if not f.removing
            ),
        ]
    )


# Folders this server is detaching right now, as (chat id, folder id). Recovery
# leaves these to the request that started them.
_REMOVING_NOW: set[tuple[str, str]] = set()


async def _recover_removing_folders(
    session: ChatSessionInfo, user_id: str, ctx: auth.RequestContext
) -> ChatSessionInfo:
    """Finish grants left marked removing after an interrupted cleanup.

    Those grants are hidden from the folder list, so the next add or remove
    is the retry. The id stays reserved until the drop persists.
    """
    target = session.metadata.execution_target
    if target.kind != "local":
        return session
    pending = [folder for folder in session.metadata.local_folders if folder.removing]
    if not pending:
        return session
    for folder in pending:
        folder_id = folder.folder_id
        if (session.session_id, folder_id) in _REMOVING_NOW:
            # Another request on this server is finishing this one.
            continue

        def drop(
            current: list[LocalFolderGrant],
            folder_id: str = folder_id,
            root: str = folder.allowed_root,
        ) -> list[LocalFolderGrant]:
            # Only the grant that was left removing: the id may already belong
            # to a new folder.
            return [
                item
                for item in current
                if not (
                    item.folder_id == folder_id
                    and item.removing
                    and item.allowed_root == root
                )
            ]

        await _finish_removing_folder(
            session.session_id,
            user_id,
            target.machine_id,
            folder_session_id(session.session_id, folder_id),
            drop,
            folder_id=folder_id,
        )
    return await _validate_and_get_writable_session(session.session_id, user_id, ctx)


async def _finish_removing_folder(
    session_id: str,
    user_id: str,
    machine_id: str,
    extra_session_id: str,
    drop: Callable[[list[LocalFolderGrant]], list[LocalFolderGrant]],
    *,
    folder_id: str,
) -> list[LocalFolderGrant]:
    """Detach the folder and drop its grant. The id stays reserved until this
    finishes, so a cancelled request cannot leave a hidden grant behind."""
    key = (session_id, folder_id)
    _REMOVING_NOW.add(key)
    try:
        return await _detach_and_drop_folder(
            session_id, user_id, machine_id, extra_session_id, drop
        )
    finally:
        _REMOVING_NOW.discard(key)


async def _detach_and_drop_folder(
    session_id: str,
    user_id: str,
    machine_id: str,
    extra_session_id: str,
    drop: Callable[[list[LocalFolderGrant]], list[LocalFolderGrant]],
) -> list[LocalFolderGrant]:
    try:
        presence = await get_machine_presence(
            user_id,
            ChatConfig().local_pc_executor_oauth_client_id,
            machine_id,
        )
        await _best_effort_detach_local_session(presence, extra_session_id)
    except Exception:
        logger.warning(
            "[LocalPC] Failed to reach the machine to detach folder %s",
            extra_session_id[:12],
            exc_info=True,
        )
    await _best_effort_close_folder_channel(extra_session_id)

    try:
        stored = await update_session_local_folders(session_id, user_id, drop)
    except _FolderChangeRefused as exc:
        raise HTTPException(status_code=404, detail=exc.detail) from exc
    if stored is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return stored


@router.delete(
    "/sessions/{session_id}",
    dependencies=[Security(auth.requires_user)],
    status_code=204,
    responses={
        404: {"description": "Session not found or access denied"},
        409: {"description": "The session's task could not be stopped"},
    },
)
async def delete_session(
    session_id: str,
    user_id: Annotated[str, Security(auth.get_user_id)],
    ctx: Annotated[auth.RequestContext, Security(_view_resource_context)],
) -> Response:
    """
    Delete a chat session.

    Permanently removes a chat session and all its messages, stopping its
    running or queued task first, as ``POST /sessions/{id}/cancel`` does.
    Only the owner can delete their sessions.

    Args:
        session_id: The session ID to delete.
        user_id: The authenticated user's ID.

    Returns:
        204 No Content on success.

    Raises:
        HTTPException: 404 if session not found or not owned by user.
        HTTPException: 409 if the session's task could not be stopped.
    """
    session = await _validate_and_get_session(session_id, user_id, ctx)
    async with _live_chat_session_action(session, user_id, "view"):
        if session.chat_status != CHAT_STATUS_IDLE:
            stop = await _cancel_session_task_live(session_id, user_id)
            # Completed without the executor's word; it may still be writing to
            # the chat.
            if stop.reason == "cancel_published_not_confirmed":
                raise HTTPException(status_code=409, detail=_TASK_NOT_STOPPED)
        deleted = await delete_chat_session(
            session_id,
            user_id,
            organization_id=session.organization_id,
            team_id=session.team_id,
        )

    if not deleted:
        current = await get_chat_session_metadata(session_id, user_id)
        if current is not None and current.chat_status != CHAT_STATUS_IDLE:
            raise HTTPException(status_code=409, detail=_TASK_NOT_STOPPED)
        raise HTTPException(
            status_code=404,
            detail=f"Session {session_id} not found or access denied",
        )

    execution_target = session.metadata.execution_target
    if execution_target.kind == "local":
        presence: RelayPresence | None
        try:
            config = ChatConfig()
            presence = await get_machine_presence(
                user_id,
                config.local_pc_executor_oauth_client_id,
                execution_target.machine_id,
            )
        except Exception:
            presence = None
            logger.warning(
                "[LocalPC] Failed to reach the machine of deleted session %s",
                session_id[:12],
                exc_info=True,
            )
        for folder in local_folders(session_id, session.metadata):
            if presence is not None:
                await _best_effort_detach_local_session(presence, folder.session_id)
            await _best_effort_close_folder_channel(folder.session_id)

    # Best-effort cleanup of the E2B sandbox (if any), after the response.
    # sandbox_id is in Redis; kill_sandbox() fetches it from there.
    e2b_cfg = ChatConfig()
    if e2b_cfg.e2b_active:
        assert e2b_cfg.e2b_api_key  # guaranteed by e2b_active check
        spawn_background_task(
            kill_sandbox(session_id, e2b_cfg.e2b_api_key),
            name=f"e2b-session-kill-{session_id[:12]}",
        )

    return Response(status_code=204)


@router.delete(
    "/sessions/{session_id}/stream",
    dependencies=[Security(auth.requires_user)],
    status_code=204,
)
async def disconnect_session_stream(
    session_id: str,
    user_id: Annotated[str, Security(auth.get_user_id)],
    ctx: Annotated[auth.RequestContext, Security(_view_resource_context)],
) -> Response:
    """Disconnect all active SSE listeners for a session.

    Called by the frontend when the user switches away from a chat so the
    backend releases XREAD listeners immediately rather than waiting for
    the 5-10 s timeout.
    """
    session = await _validate_and_get_session(
        session_id, user_id, ctx, participants=True
    )
    # The listeners are the whole chat's, so one person switching away from a
    # multiplayer chat must not cut the others off; theirs end on a timeout.
    if session.is_multiplayer:
        return Response(status_code=204)
    await _require_chat_session_read(session, user_id, participants=False)
    await stream_registry.disconnect_all_listeners(session_id)
    return Response(status_code=204)


class CredentialSelectionRequest(BaseModel):
    """The credential the user picked for each provider on a connect card."""

    selections: dict[IDText, IDText] = Field(
        description="Provider slug to credential id.",  # gitleaks:allow (schema text)
        max_length=20,
    )


@router.put(
    "/sessions/{session_id}/credential-selection",
    summary="Record credential picks for this chat",
    dependencies=[Security(auth.requires_user)],
    status_code=200,
    responses={404: {"description": "Session or credential not found"}},
)
async def select_session_credentials_route(
    session_id: str,
    request: CredentialSelectionRequest,
    user_id: Annotated[str, Security(credential_user_id)],
    ctx: Annotated[auth.RequestContext, Security(_view_resource_context)],
) -> dict:
    """Keep the account the user chose on a connect card for the rest of the chat.

    The card shows one account and the tools used to re-match on their own, so
    with two accounts for a provider a run could land on the other one. The
    tools now use exactly what is recorded here, and ask when several
    credentials qualify and nothing was picked.

    Every id is checked against the caller's own credentials and the provider
    it is filed under; one bad entry rejects the request and records nothing.
    """
    session = await _validate_and_get_session(session_id, user_id, ctx, "execute")
    store = IntegrationCredentialsManager().scoped(session.organization_id).store
    selections: dict[str, str] = {}
    for provider, credential_id in request.selections.items():
        provider = provider.strip().lower()
        if provider in selections:
            # " GitHub " and "github" name the same provider; keeping only the
            # later one would silently drop a credential the caller validated.
            raise HTTPException(status_code=422, detail="duplicate_provider")
        credential = await store.get_creds_by_id(user_id, credential_id)
        if credential is None or not credential_matches_selection(credential, provider):
            raise HTTPException(status_code=404, detail="credential_not_found")
        selections[provider] = credential_id

    await remember_selection(session_id, selections)
    return {"status": "ok"}


class ChangeSessionConnectionRequest(BaseModel):
    """The connection the rest of this chat should run on."""

    llm_auth_provider: CopilotLlmAuthProvider
    llm_credential_id: str | None = Field(default=None, max_length=128)


@router.put(
    "/sessions/{session_id}/connection",
    summary="Change the connection an existing chat runs on",
    dependencies=[Security(auth.requires_user)],
    status_code=200,
    responses={404: {"description": "Session not found or access denied"}},
)
async def change_session_connection_route(
    session_id: str,
    request: ChangeSessionConnectionRequest,
    user_id: Annotated[str, Security(credential_user_id)],
    ctx: Annotated[auth.RequestContext, Security(_view_resource_context)],
) -> dict:
    """Move a chat onto another connection, from the next turn onward.

    A chat is latched to the connection it started on so that a turn cannot
    silently change who pays for it halfway through. This is the deliberate
    exception: when a provider stops accepting turns -- a spent quota, an
    expired login -- the alternative to switching is the chat simply ending.

    It never happens on its own. The caller is a button the user pressed, and
    the run continues on the connection they picked rather than on whichever
    one happens to work.

    History is not rewritten. Turns already stamped keep the connection they
    ran on, so a chat that hit a limit and carried on elsewhere reads as
    exactly that.

    An onboarding interview is refused with 409: it owns its route, and on
    any other one its turns would not end at Otto's end signal.
    """
    await _validate_and_get_session(session_id, user_id, ctx, "execute")
    auth_provider = request.llm_auth_provider
    credential_id = request.llm_credential_id

    if auth_provider == "platform" and credential_id is not None:
        raise HTTPException(status_code=422, detail="codex_credential_not_allowed")
    if auth_provider != "platform" and credential_id is None:
        raise HTTPException(
            status_code=422,
            detail=f"{auth_provider}_credential_required",
        )

    session = await get_chat_session_metadata(session_id, user_id)
    if session is not None and is_onboarding_interview(session):
        raise HTTPException(status_code=409, detail=INTERVIEW_NO_CONNECTION_CHANGE)

    transports = await get_chat_transports(user_id)
    target = next(
        (
            transport
            for transport in transports
            if transport.auth_provider == auth_provider
            and transport.credential_id == credential_id
            and transport.available
        ),
        None,
    )
    if target is None:
        # Same shapes the session-creation path uses, so a client that already
        # handles them does not need a second vocabulary for the same refusals.
        if auth_provider != "platform":
            raise HTTPException(
                status_code=404,
                detail=f"{auth_provider}_credential_not_found",
            )
        raise HTTPException(status_code=503, detail="chat_transport_not_configured")

    changed = await update_session_llm_route(
        session_id, user_id, auth_provider, credential_id
    )
    if not changed:
        raise HTTPException(
            status_code=404,
            detail=f"Session {session_id} not found or access denied",
        )
    return {"status": "ok"}


@router.patch(
    "/sessions/{session_id}/title",
    summary="Update session title",
    dependencies=[Security(auth.requires_user)],
    status_code=200,
    responses={404: {"description": "Session not found or access denied"}},
)
async def update_session_title_route(
    session_id: str,
    request: UpdateSessionTitleRequest,
    user_id: Annotated[str, Security(auth.get_user_id)],
    ctx: Annotated[auth.RequestContext, Security(_view_resource_context)],
) -> dict:
    """
    Update the title of a chat session.

    Allows the user to rename their chat session.

    Args:
        session_id: The session ID to update.
        request: Request body containing the new title.
        user_id: The authenticated user's ID.

    Returns:
        dict: Status of the update.

    Raises:
        HTTPException: 404 if session not found or not owned by user.
    """
    session = await _validate_and_get_session(session_id, user_id, ctx)
    async with _live_chat_session_action(session, user_id, "view"):
        success = await update_session_title(session_id, user_id, request.title)
    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Session {session_id} not found or access denied",
        )
    return {"status": "ok"}


@router.patch(
    "/sessions/{session_id}/pinned",
    summary="Update session pinned",
    dependencies=[Security(auth.requires_user)],
    status_code=200,
    responses={404: {"description": "Session not found or access denied"}},
)
async def update_session_pinned_route(
    session_id: str,
    request: UpdateSessionPinnedRequest,
    user_id: Annotated[str, Security(auth.get_user_id)],
    ctx: Annotated[auth.RequestContext, Security(_view_resource_context)],
) -> dict:
    """
    Pin or unpin a chat session.

    Pinned sessions surface at the top of the user's sidebar list ahead of
    unpinned ones, regardless of recency.

    Args:
        session_id: The session ID to update.
        request: Request body containing the new pin state.
        user_id: The authenticated user's ID.

    Returns:
        dict: Status of the update.

    Raises:
        HTTPException: 404 if session not found or not owned by user.
    """
    session = await _validate_and_get_session(session_id, user_id, ctx)
    async with _live_chat_session_action(session, user_id, "view"):
        success = await update_session_pinned(session_id, user_id, request.is_pinned)
    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Session {session_id} not found or access denied",
        )
    return {"status": "ok"}


@router.get(
    "/sessions/{session_id}",
    responses=CHAT_REMOVED_RESPONSE,
)
async def get_session(
    session_id: str,
    user_id: Annotated[str, Security(auth.get_user_id)],
    ctx: Annotated[auth.RequestContext, Security(_view_resource_context)],
    limit: int = Query(default=50, ge=1, le=200),
    before_sequence: int | None = Query(default=None, ge=0),
) -> SessionDetailResponse:
    """
    Retrieve the details of a specific chat session.

    Supports cursor-based pagination via ``limit`` and ``before_sequence``.
    When no pagination params are provided, returns the most recent messages.
    """
    session = await _validate_and_get_session(
        session_id, user_id, ctx, participants=True
    )
    await _require_chat_session_read(session, user_id)
    # Keyed to the chat's creator: this person's own access is checked.
    page = await get_chat_messages_paginated(
        session_id,
        limit,
        before_sequence,
        user_id=session.user_id,
        organization_id=ctx.org_id,
        team_id=session.team_id,
    )
    if page is None:
        raise NotFoundError(f"Session {session_id} not found.")
    # A reset expert's chats are archived: kept, but no longer opened. Old
    # links still reach them, so the page says why rather than "not found".
    if page.session.archived_at is not None:
        raise await chat_removed_error(page.session)

    # Only check active stream on initial load (not on "load more" requests)
    active_stream_info = None
    background = BackgroundSessionState()
    if before_sequence is None:
        (active_session, last_message_id), background = await asyncio.gather(
            stream_registry.get_active_session(
                session_id, user_id, shared=session.is_multiplayer
            ),
            background_task_db().get_session_background_state(
                session_id, session.user_id
            ),
        )
        if active_session:
            if active_session.checkpoint:
                page = await _with_checkpointed_rows(
                    page, active_session.checkpoint, user_id, ctx.org_id
                )
            active_stream_info = ActiveStreamInfo(
                turn_id=active_session.turn_id,
                last_message_id=last_message_id,
                started_at=active_session.created_at.isoformat(),
                checkpoint=active_session.checkpoint,
            )
        elif page.session.chat_status == CHAT_STATUS_RUNNING:
            # DB says running but Redis has no live stream — either the
            # executor crashed mid-turn or a fresh admit is racing this
            # read.  ``_try_release_orphan_running`` age-gates the
            # cleanup so an in-flight ``dispatch_turn`` isn't stomped.
            if await _try_release_orphan_running(session_id, session.user_id):
                page.session.chat_status = CHAT_STATUS_IDLE

    messages = [
        _strip_injected_context(message.model_dump()) for message in page.messages
    ]

    # Skip session metadata on "load more" — frontend only needs messages
    if before_sequence is not None:
        return SessionDetailResponse(
            id=page.session.session_id,
            created_at=page.session.started_at.isoformat(),
            updated_at=page.session.updated_at.isoformat(),
            user_id=page.session.user_id or None,
            chat_status=page.session.chat_status,
            messages=messages,
            active_stream=None,
            has_more_messages=page.has_more,
            oldest_sequence=page.oldest_sequence,
            total_prompt_tokens=0,
            total_completion_tokens=0,
            expert_id=page.session.expert_id,
            organization_id=page.session.organization_id,
            team_id=page.session.team_id,
            is_multiplayer=page.session.is_multiplayer,
        )

    total_prompt = sum(u.prompt_tokens for u in page.session.usage)
    total_completion = sum(u.completion_tokens for u in page.session.usage)

    return SessionDetailResponse(
        id=page.session.session_id,
        created_at=page.session.started_at.isoformat(),
        updated_at=page.session.updated_at.isoformat(),
        user_id=page.session.user_id or None,
        chat_status=page.session.chat_status,
        messages=messages,
        active_stream=active_stream_info,
        has_more_messages=page.has_more,
        oldest_sequence=page.oldest_sequence,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        metadata=PublicChatSessionMetadata.from_internal(page.session.metadata),
        expert_id=page.session.expert_id,
        organization_id=page.session.organization_id,
        team_id=page.session.team_id,
        is_multiplayer=page.session.is_multiplayer,
        background_outcome=background.outcome,
        background_pending=background.pending,
    )


async def _with_checkpointed_rows(
    page: PaginatedMessages,
    checkpoint: stream_registry.TurnCheckpoint,
    user_id: str,
    organization_id: str | None,
) -> PaginatedMessages:
    """Widen ``page`` to hold every row the running turn's checkpoint counts.

    The client seeds the turn from those rows and checks them against the next
    checkpoint's digest; a turn longer than the page would seed short.
    """
    first = checkpoint.sequence
    oldest = page.oldest_sequence if page.oldest_sequence is not None else first
    held = {message.sequence for message in page.messages}
    upper = max(first + checkpoint.rows, oldest)
    if oldest <= first and upper - 1 in held:
        return page
    turn = await get_chat_messages_paginated(
        page.session.session_id,
        upper - first,
        upper,
        user_id=user_id,
        organization_id=organization_id,
        after_sequence=first,
    )
    if turn is None:
        return page
    rows = [
        *(m for m in page.messages if (m.sequence or 0) < first),
        *turn.messages,
        *(m for m in page.messages if (m.sequence or 0) >= upper),
    ]
    oldest_sequence = rows[0].sequence if rows else page.oldest_sequence
    return PaginatedMessages(
        messages=rows,
        # Widened down to the chat's first row, there is nothing older to page to.
        has_more=page.has_more and oldest_sequence != 0,
        oldest_sequence=oldest_sequence,
        session=page.session,
    )


@router.get(
    "/usage",
)
async def get_copilot_usage(
    user_id: Annotated[str, Security(auth.get_user_id)],
    ctx: Annotated[auth.RequestContext, Security(auth.get_request_context)],
) -> CoPilotUsagePublic:
    """Get CoPilot usage status for the authenticated user.

    Returns the percentage of the daily/weekly allowance used — not the
    raw spend or cap — so clients cannot derive per-turn cost or platform
    margins. Global defaults sourced from PostHog (falling back to
    config). Includes the user's rate-limit tier.
    """
    try:
        status = await _read_usage(user_id, ctx.org_id)
    except PlanChangedDuringRead:
        logger.warning(f"Plan kept changing while reading usage for user {user_id}")
        raise HTTPException(
            status_code=503,
            detail="Your plan is changing. Try again in a moment.",
            headers={"Retry-After": "3"},
        ) from None
    return CoPilotUsagePublic.from_status(status)


async def _read_usage(user_id: str, org_id: str | None = None) -> CoPilotUsageStatus:
    """The usage of *user_id* under the plan they have in *org_id*."""
    return await read_under_one_plan(lambda: _read_usage_once(user_id, org_id))


async def _read_usage_once(user_id: str, org_id: str | None) -> CoPilotUsageStatus:
    daily_limit, weekly_limit, tier = await get_global_rate_limits(
        user_id,
        config.daily_cost_limit_microdollars,
        config.weekly_cost_limit_microdollars,
        org_id,
    )
    return await get_usage_status(
        user_id=user_id,
        daily_cost_limit=daily_limit,
        weekly_cost_limit=weekly_limit,
        rate_limit_reset_cost=config.rate_limit_reset_cost,
        tier=tier,
        org_id=org_id,
    )


class RateLimitResetResponse(BaseModel):
    """Response from resetting the daily rate limit."""

    success: bool
    credits_charged: int = Field(description="Credits charged (in cents)")
    remaining_balance: int = Field(description="Credit balance after charge (in cents)")
    usage: CoPilotUsagePublic = Field(
        description="Updated usage status after reset (percentages only)"
    )


@router.post(
    "/usage/reset",
    status_code=200,
    responses={
        400: {
            "description": "Bad Request (feature disabled or daily limit not reached)"
        },
        402: {"description": "Payment Required (insufficient credits)"},
        409: {
            "description": "Conflict (resets aren't available in a team organization)"
        },
        429: {
            "description": "Too Many Requests (max daily resets exceeded or reset in progress)"
        },
        503: {
            "description": "Service Unavailable (Redis reset failed; credits refunded or support needed)"
        },
    },
)
async def reset_copilot_usage(
    user_id: Annotated[str, Security(auth.get_user_id)],
    ctx: Annotated[auth.RequestContext, Security(auth.get_request_context)],
) -> RateLimitResetResponse:
    """Reset the daily CoPilot rate limit by spending credits.

    Allows users who have hit their daily cost limit to spend credits
    to reset their daily usage counter and continue working.
    Returns 400 if the feature is disabled or the user is not over the limit.
    Returns 402 if the user has insufficient credits.
    Returns 409 in a team organization: its plan sets each member's limits
    there, and personal credits don't buy them back. Everywhere else these are
    the user's own counters.
    """
    cost = config.rate_limit_reset_cost
    if cost <= 0:
        raise HTTPException(
            status_code=400,
            detail="Rate limit reset is not available.",
        )
    if await org_plan_decides(ctx.org_id):
        raise HTTPException(
            status_code=409,
            detail="Resetting usage with credits isn't available in a team "
            "organization.",
        )

    if not settings.config.enable_credit:
        raise HTTPException(
            status_code=400,
            detail="Rate limit reset is not available (credit system is disabled).",
        )

    daily_limit, weekly_limit, tier = await get_global_rate_limits(
        user_id,
        config.daily_cost_limit_microdollars,
        config.weekly_cost_limit_microdollars,
    )

    if tier.value == "TRIAL":
        raise HTTPException(409, "Trial allowances cannot be reset with credits.")
    if daily_limit <= 0:
        raise HTTPException(
            status_code=400,
            detail="No daily limit is configured — nothing to reset.",
        )

    # Check max daily resets.  get_daily_reset_count returns None when Redis
    # is unavailable; reject the reset in that case to prevent unlimited
    # free resets when the counter store is down.
    reset_count = await get_daily_reset_count(user_id)
    if reset_count is None:
        raise HTTPException(
            status_code=503,
            detail="Unable to verify reset eligibility — please try again later.",
        )
    if config.max_daily_resets > 0 and reset_count >= config.max_daily_resets:
        raise HTTPException(
            status_code=429,
            detail=f"You've used all {config.max_daily_resets} resets for today.",
        )

    # Acquire a per-user lock to prevent TOCTOU races (concurrent resets).
    if not await acquire_reset_lock(user_id):
        raise HTTPException(
            status_code=429,
            detail="A reset is already in progress. Please try again.",
        )

    try:
        # Verify the user is actually at or over their daily limit.
        # (rate_limit_reset_cost intentionally omitted — this object is only
        # used for limit checks, not returned to the client.)
        usage_status = await get_usage_status(
            user_id=user_id,
            daily_cost_limit=daily_limit,
            weekly_cost_limit=weekly_limit,
            tier=tier,
        )
        if daily_limit > 0 and usage_status.daily.used < daily_limit:
            raise HTTPException(
                status_code=400,
                detail="You have not reached your daily limit yet.",
            )

        # If the weekly limit is also exhausted, resetting the daily counter
        # won't help — the user would still be blocked by the weekly limit.
        if weekly_limit > 0 and usage_status.weekly.used >= weekly_limit:
            raise HTTPException(
                status_code=400,
                detail="Your weekly limit is also reached. Resetting the daily limit won't help.",
            )

        # Charge credits.
        credit_model = await get_user_credit_model(user_id)
        try:
            remaining = await credit_model.spend_credits(
                user_id=user_id,
                cost=cost,
                metadata=UsageTransactionMetadata(
                    reason="CoPilot daily rate limit reset",
                ),
            )
        except InsufficientBalanceError as e:
            raise HTTPException(
                status_code=402,
                detail="Insufficient credits to reset your rate limit.",
            ) from e

        # Reset daily usage in Redis.  If this fails, refund the credits
        # so the user is not charged for a service they did not receive.
        if not await reset_daily_usage(user_id, daily_cost_limit=daily_limit):
            # Compensate: refund the charged credits as a GRANT (no Stripe
            # charge — TOP_UP is reserved for real user-initiated checkouts).
            refunded = False
            try:
                await credit_model.grant_credits(
                    user_id,
                    cost,
                    "Refund for failed CoPilot rate-limit reset",
                )
                refunded = True
                logger.warning(
                    "Refunded %d credits to user %s after Redis reset failure",
                    cost,
                    user_id[:8],
                )
            except Exception:
                logger.error(
                    "CRITICAL: Failed to refund %d credits to user %s "
                    "after Redis reset failure — manual intervention required",
                    cost,
                    user_id[:8],
                    exc_info=True,
                )
            if refunded:
                raise HTTPException(
                    status_code=503,
                    detail="Rate limit reset failed — please try again later. "
                    "Your credits have not been charged.",
                )
            raise HTTPException(
                status_code=503,
                detail="Rate limit reset failed and the automatic refund "
                "also failed. Please contact support for assistance.",
            )

        # Track the reset count for daily cap enforcement.
        await increment_daily_reset_count(user_id)
    finally:
        await release_reset_lock(user_id)

    # Return updated usage status (public schema — percentages only). The
    # person has paid and the counter is reset, so nothing past here may
    # answer with an error: what the reset left stands in for a failed read.
    try:
        updated_usage = await _read_usage(user_id)
    except Exception:
        logger.exception(f"Could not read usage after a paid reset for {user_id[:8]}")
        updated_usage = _usage_after_reset(usage_status, daily_limit)

    return RateLimitResetResponse(
        success=True,
        credits_charged=cost,
        remaining_balance=remaining,
        usage=CoPilotUsagePublic.from_status(updated_usage),
    )


def _usage_after_reset(
    before: CoPilotUsageStatus, daily_limit: int
) -> CoPilotUsageStatus:
    """What ``reset_daily_usage`` leaves of the usage read just before it."""
    weekly_used = max(0, before.weekly.used - daily_limit)
    return before.model_copy(
        update={
            "daily": before.daily.model_copy(update={"used": 0}),
            "weekly": before.weekly.model_copy(update={"used": weekly_used}),
            "reset_cost": config.rate_limit_reset_cost,
        }
    )


# A delivered cancel has been measured missing this window while the executor
# was still tearing the turn down, so timing out here is a normal outcome.
_CANCEL_CONFIRM_TIMEOUT_SECONDS = 5.0
_CANCEL_CONFIRM_POLL_INTERVAL_SECONDS = 0.1
_TASK_NOT_STOPPED = "This chat's task could not be stopped. Try again."


async def _stop_follow_ups_best_effort(session_id: str) -> list[str] | None:
    """Discard the follow-ups queued before the Stop and hold the turn's queue
    closed, in one step.

    Returns the user's own discarded follow-ups for the client to give back
    (an internal sender's entry carries metadata and is left out), or ``None``
    when the step failed and what the queue held is unknown.
    """
    try:
        dropped = await stop_follow_ups(session_id)
    except Exception:
        logger.warning(
            f"[CANCEL] Failed to stop follow-ups for session ...{session_id[-8:]}",
            exc_info=True,
        )
        return None
    return [message.content for message in dropped if not message.metadata]


async def _clear_pending_best_effort(session_id: str) -> None:
    """Drop the session's pending buffer, swallowing Redis errors.

    Cancel cleanup must never block the cancel itself, so a transient
    Redis failure is logged and ignored rather than raised.
    """
    try:
        await clear_pending_messages_unsafe(session_id)
    except Exception:
        logger.warning(
            "[CANCEL] Failed to clear pending buffer for session ...%s",
            session_id[-8:],
            exc_info=True,
        )


@router.post(
    "/sessions/{session_id}/cancel",
    status_code=200,
)
async def cancel_session_task(
    session_id: str,
    user_id: Annotated[str, Security(auth.get_user_id)],
    ctx: Annotated[auth.RequestContext, Security(_execute_resource_context)],
) -> CancelSessionResponse:
    """Cancel an in-flight task for a session.

    Handles both lifecycle states uniformly:

    * **Queued** (``chatStatus='queued'``) — the dispatcher hasn't
      claimed the row yet.  Flip the session back to ``idle`` and
      return; no executor cancel event needed.
    * **Running** (``chatStatus='running'``) — publish a cancel event
      to the executor via RabbitMQ FANOUT, then poll Redis until the
      task status flips out of ``running`` or a 5 s timeout is hit.
    """
    # The one check of the caller's live access: every one before the stop is
    # time the reply runs on after the user's click.
    session = await _validate_and_get_session(
        session_id,
        user_id,
        ctx,
        access="execute",
        participants=True,
    )
    # Anyone in a multiplayer chat may stop its reply. The chat's running
    # slot, stream and queue are its creator's, so the stop acts on those.
    return await _cancel_session_task_live(
        session_id,
        session.user_id,
        running=session.chat_status == CHAT_STATUS_RUNNING,
    )


async def _cancel_session_task_live(
    session_id: str, user_id: str, *, running: bool = False
) -> CancelSessionResponse:
    """*running*: the chat's stored status, just read, was "running", so with a
    stream to match there is nothing queued to look for first."""

    # Stop discards the follow-ups queued before it, which would otherwise feed
    # the next unrelated turn, and holds the queue closed in the same step, so a
    # send after it starts the next turn (``stream_chat_post``).
    discarded = await _stop_follow_ups_best_effort(session_id)

    if running:
        turn, _ = await stream_registry.get_active_session(session_id, user_id)
        if turn is not None:
            return await _stop_running_turn(session_id, user_id, turn, discarded)

    await cancel_background_subtasks(user_id, session_id)

    # Queued sessions: just flip back to idle.  The user clicked X
    # before any compute was spent; no executor involvement needed.
    if await background_task_db().cancel_queued_background_followup(
        user_id, session_id
    ):
        return CancelSessionResponse(
            cancelled=True, reason="dequeued", discarded_messages=discarded
        )
    if await turn_queue.cancel_queued_turn(user_id=user_id, session_id=session_id):
        return CancelSessionResponse(
            cancelled=True, reason="dequeued", discarded_messages=discarded
        )

    active_session, _ = await stream_registry.get_active_session(session_id, user_id)
    if not active_session:
        # No Redis stream entry.  Two possibilities:
        # (a) Executor crashed mid-turn — Redis meta TTL'd out while DB
        #     ``chatStatus`` stayed ``running`` (the orphan case the user
        #     wants cleaned up).
        # (b) Sub-millisecond race against a fresh admit: ``acquire_turn_slot``
        #     CAS'd DB ``idle → running`` and the route is about to call
        #     ``dispatch_turn.create_session`` to write Redis.  Force-
        #     releasing here would let the turn run while DB says idle,
        #     orphaning the executor work in the opposite direction.
        # Gate the cleanup on session age so a fresh admit isn't stomped.
        # Anything older than the threshold is the real orphan.
        if await _try_release_orphan_running(
            session_id, user_id, cancel_background=True
        ):
            return CancelSessionResponse(
                cancelled=True,
                reason="orphan_released",
                discarded_messages=discarded,
            )
        return CancelSessionResponse(
            cancelled=True,
            reason="no_active_session",
            discarded_messages=discarded,
        )
    return await _stop_running_turn(session_id, user_id, active_session, discarded)


async def _stop_running_turn(
    session_id: str,
    user_id: str,
    active_session: stream_registry.ActiveSession,
    discarded: list[str] | None,
) -> CancelSessionResponse:
    # Before the turn is told to stop: a subtask of its own could otherwise
    # finish as it ends and wake the chat the user just stopped.
    await cancel_background_subtasks(user_id, session_id, active_session.turn_id)
    # Named, so a Stop that arrives late can't end the chat's next reply.
    await enqueue_cancel_task(session_id, active_session.turn_id)
    logger.info(f"[CANCEL] Published cancel for session ...{session_id[-8:]}")

    # Poll until the executor confirms the task is no longer running.
    waited = 0.0
    while waited < _CANCEL_CONFIRM_TIMEOUT_SECONDS:
        await asyncio.sleep(_CANCEL_CONFIRM_POLL_INTERVAL_SECONDS)
        waited += _CANCEL_CONFIRM_POLL_INTERVAL_SECONDS
        session_state = await stream_registry.get_session(session_id)
        # A turn the cancelled one's end woke is not the one the user stopped,
        # and its queued follow-ups are its own.
        if session_state and session_state.turn_id != active_session.turn_id:
            return CancelSessionResponse(cancelled=True, discarded_messages=discarded)
        if session_state is None or session_state.status != "running":
            logger.info(
                f"[CANCEL] Session ...{session_id[-8:]} confirmed stopped "
                f"(status={session_state.status if session_state else 'gone'}) after {waited:.1f}s"
            )
            # Re-clear now the turn is no longer running, for what an internal
            # sender queued past the gate during the cancel window.
            await _clear_pending_best_effort(session_id)
            return CancelSessionResponse(cancelled=True, discarded_messages=discarded)

    logger.warning(
        f"[CANCEL] Session ...{session_id[-8:]} not confirmed after "
        f"{_CANCEL_CONFIRM_TIMEOUT_SECONDS}s, completing the turn as cancelled"
    )
    # The user asked for this stop, so publishing a StreamError would paint
    # the "assistant encountered an error" banner over their own cancel.
    await stream_registry.mark_session_completed(
        session_id,
        error_message=stream_registry.CANCELLED_MESSAGE,
        skip_error_publish=True,
        turn_id=active_session.turn_id,
    )
    # Status is now force-flipped out of "running"; re-clear to drop what an
    # internal sender queued during the poll window.
    await _clear_pending_best_effort(session_id)
    return CancelSessionResponse(
        cancelled=True,
        reason="cancel_published_not_confirmed",
        discarded_messages=discarded,
    )


async def _apply_autopilot_mode(
    session: ChatSessionInfo, user_id: str, mode: AutopilotMode | None
) -> None:
    """Persist a changed mode before the turn is scheduled, so the turn runs on it."""
    if mode is None or mode == session.metadata.autopilot_mode:
        return
    if not await is_feature_enabled(Flag.COPILOT_AUTO_MODE, user_id, default=False):
        return
    await update_session_autopilot_mode(session.session_id, user_id, mode)
    session.metadata.autopilot_mode = mode


async def _read_paywall_state(user_id: str, organization_id: str | None = None) -> None:
    """Warm the request's shared reads; enforcement keeps its usual position."""
    with contextlib.suppress(Exception):
        await is_user_paywalled(user_id, organization_id)


def _ui_message_stream_headers() -> dict[str, str]:
    return {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
        "x-vercel-ai-ui-message-stream": "v1",
    }


def _empty_ui_message_stream_response(
    follow_up_queued: bool = False,
) -> StreamingResponse:
    # Stable placeholder messageId for the empty queued-mid-turn stream.
    # Real turns generate per-message UUIDs via the executor; this stream
    # has no message to attach to, but the AI SDK parser still requires a
    # non-empty ``messageId`` field on ``StreamStart``.
    message_id = uuid4().hex

    async def event_generator() -> AsyncGenerator[str, None]:
        # Vercel AI SDK's UI-message-stream parser expects symmetric
        # start/finish framing at both stream and step level — every
        # non-empty turn emits the pair.  Without an opener, today's parser
        # tolerates the closer (no active parts to flush) but a future SDK
        # tightening would silently break the queue-mid-turn UX.  Emit the
        # full empty pair so the contract stays correct.
        yield StreamStart(messageId=message_id).to_sse()
        yield StreamStartStep().to_sse()
        if follow_up_queued:
            yield StreamFollowUpQueued().to_sse()
        yield StreamFinishStep().to_sse()
        yield StreamFinish().to_sse()
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers=_ui_message_stream_headers(),
    )


@router.post(
    "/sessions/{session_id}/stream",
    responses={
        402: {"description": "Subscription required (NO_TIER user, paywall on)"},
        404: {"description": "Session not found or access denied"},
        429: {
            "description": "Cost rate-limit, call-frequency cap, or "
            "per-user concurrent-turn limit exceeded, or pending message buffer full",
            "headers": PENDING_REFUSAL_HEADERS,
        },
        503: {
            "description": "Chat service degraded (rate limits, stream registry, "
            "or pending-message history unavailable); client should honour the "
            "Retry-After header before retrying."
        },
    },
)
# The paywall and the rate-limit checks below each read a trial user's
# subscription trial; inside this handler they share one read.
@sharing_trial_reads
async def stream_chat_post(
    session_id: str,
    request: StreamChatRequest,
    user_id: str = Security(auth.get_user_id),
    ctx: auth.RequestContext = Security(_execute_resource_context),
    *,
    http_request: Request,
):
    """Start a new turn and return an AI SDK UI message stream.

    Returns an SSE stream (``text/event-stream``) with Vercel AI SDK chunks
    (text fragments, tool-call UI, tool results). The generation runs in a
    background task that survives client disconnects; reconnect via
    ``GET /sessions/{session_id}/stream`` to resume.

    Follow-up messages typed while a turn is already running should use
    ``POST /sessions/{session_id}/messages/pending``. If an older client still
    posts that follow-up here, we queue it defensively but still return a valid
    empty UI-message stream so AI SDK transports never receive a JSON body from
    the stream endpoint.

    Args:
        session_id: The chat session identifier.
        request: Request body with message, is_user_message, and optional context.
        user_id: Authenticated user ID.
    """
    import time

    stream_start_time = time.perf_counter()
    # Wall-clock arrival time, propagated to the executor so the turn-start
    # drain can order pending messages relative to this request (pending
    # pushed BEFORE this instant were typed earlier; pending pushed AFTER
    # are race-path follow-ups typed while /stream was still processing).
    request_arrival_at = time.time()
    log_meta = {"component": "ChatStream", "session_id": session_id, "user_id": user_id}

    logger.info(
        f"[TIMING] stream_chat_post STARTED, session={session_id}, "
        f"user={user_id}, message_len={len(request.message)}",
        extra={"json_fields": log_meta},
    )
    # Started beside the session check. That check refuses a chat outside the
    # request's organization, so the organization these reads warm is the
    # chat's whenever the turn goes ahead.
    paywall_reads = asyncio.create_task(
        _read_paywall_state(user_id, ctx.org_id),
        name=f"chat-paywall-reads-{session_id[:12]}",
    )
    turn_in_flight_read = (
        asyncio.create_task(
            is_turn_in_flight(session_id), name=f"chat-in-flight-{session_id[:12]}"
        )
        if request.is_user_message and request.message
        else None
    )
    early_reads = (
        (paywall_reads, turn_in_flight_read)
        if turn_in_flight_read is not None
        else (paywall_reads,)
    )
    try:
        session = await _validate_and_get_writable_session(
            session_id, user_id, ctx, participants=True
        )
        message = request.message
        if request.is_user_message:
            # The same input normalisation as the engines' own, applied before
            # the message is stored or queued: the stored row is replayed as
            # history on later turns, past the engines' entry sanitising. It runs
            # before anything is written, so a refused message changes nothing.
            try:
                message = normalise_user_message(message)
            except EmptyUserMessage as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        # An onboarding interview admits its own turns, in place of the paywall
        # and allowance checks below, and charges its own budget when the turn
        # is dispatched.
        interview_plan = None
        if is_onboarding_interview(session):
            interview_plan = await admit_onboarding_interview_turn(
                session,
                user_id,
                is_user_message=request.is_user_message,
                expert_kickoff=request.expert_kickoff,
                has_attachments=bool(request.file_ids or request.folder_ids),
            )
            # The interview runs on its own fast route and in its own typed
            # style, before anyone has a plan: the request's model tier, voice
            # mode and approval mode are not the interview's to change, and
            # its turns carry no page context.
            request = request.model_copy(
                update={
                    "model": None,
                    "voice": False,
                    "autopilot_mode": None,
                    "context": None,
                }
            )
        await _apply_autopilot_mode(session, user_id, request.autopilot_mode)

        await enforce_model_entitlement(request.model, session, user_id)

        # Fire-and-forget; per-user Redis dedup inside the helper provides
        # cross-process / cross-restart idempotency. Same pattern as
        # graphiti/ingest.py's ensure_scope_scheduled registration.
        from backend.copilot.briefing.scheduling import (
            ensure_morning_briefing_scheduled,
        )

        # Spawned through the shared helper: the loop only holds a weak
        # reference, so an unretained task can be GC'd mid-flight — leaving the
        # Redis marker unwritten and making every subsequent turn redo the whole
        # registration.
        spawn_background_task(
            ensure_morning_briefing_scheduled(user_id),
            name=f"morning-briefing-register-{user_id[:12]}",
        )

        is_platform_route = session.metadata.llm_auth_provider == "platform"
        await admit_chat_turn(
            user_id,
            session.organization_id,
            route=session.metadata.llm_auth_provider,
            action="send messages",
            interview=interview_plan is not None,
        )
        if session.metadata.llm_auth_provider == "codex":
            await enforce_codex_access_http(user_id)

        if request.is_user_message:
            # The only writer of card approvals: a model can add chat rows, not requests.
            await record_card_decisions(user_id, session_id, message)
        message_id = (
            scoped_client_message_id(user_id, session_id, request.message_id)
            if request.message_id
            else None
        )
        message_metadata: dict[str, Any] | None = None
        persisted_kickoff_has_reply: bool | None = None
        resume_persisted_kickoff = False
        if request.expert_kickoff:
            if not request.is_user_message or not message.strip():
                raise HTTPException(
                    status_code=422,
                    detail="expert_kickoff requires a non-empty user message",
                )
            if session.expert_id is None:
                raise HTTPException(
                    status_code=422,
                    detail="expert_kickoff requires an expert-scoped session",
                )
            message_id = expert_kickoff_message_id(
                user_id,
                session_id,
                session.expert_id,
            )
            message_metadata = expert_kickoff_metadata(session.expert_id)
            persisted_kickoff_has_reply = await _chat_message_reply_status_for_http(
                message_id,
                session_id,
            )

        # The kickoff owns a server-derived id and its own replay handling.
        client_message_id = None if request.expert_kickoff else message_id

        # Session-anchored tenancy: the ChatSession row is the authoritative
        # org/team for every turn in it — a user whose active header org
        # differs still charges/attributes turns to the session's org.
        turn_org_id = session.organization_id
        turn_team_id = session.team_id

        try:
            if request.is_user_message and await pending_message_was_received(
                session_id, message_id
            ):
                return _empty_ui_message_stream_response(follow_up_queued=True)
            turn_in_flight = (
                turn_in_flight_read is not None and await turn_in_flight_read
            )
        except (StreamRegistryUnavailable, PendingMessageReceiptUnavailable) as exc:
            # Same fail-closed mapping as the RateLimitUnavailable branch below:
            # the pre-flight chain runs is_turn_in_flight BEFORE check_rate_limit,
            # so a Redis brown-out at this step would otherwise surface as a raw
            # 500 instead of the polished 503 + Retry-After.
            raise HTTPException(
                status_code=503,
                detail="Chat service degraded, retry shortly",
                headers={"Retry-After": "30"},
            ) from exc

    finally:
        for read in early_reads:
            if not read.done():
                read.cancel()
        if turn_in_flight_read is None:
            await asyncio.gather(paywall_reads, return_exceptions=True)
        else:
            await asyncio.gather(
                paywall_reads, turn_in_flight_read, return_exceptions=True
            )

    if (
        turn_in_flight
        and message_id is not None
        and not request.expert_kickoff
        and await _chat_message_reply_status_for_http(message_id, session_id)
        is not None
    ):
        turn_in_flight = False

    # The text before the files block below: the queue adds its own.
    follow_up_text = message

    async def queue_as_follow_up() -> bool:
        try:
            await queue_pending_for_http(
                session_id=session_id,
                user_id=user_id,
                organization_id=session.organization_id,
                team_id=session.team_id,
                message=follow_up_text,
                context=request.context,
                file_ids=request.file_ids,
                folder_ids=request.folder_ids,
                expert_id=session.expert_id,
                client_message_id=client_message_id,
                # Queued, the message is in the interview all the same.
                on_queued=(
                    (lambda: typed_message_accepted(user_id))
                    if interview_plan is not None
                    else None
                ),
            )
        except SomeoneElsesTurnError:
            # Also a 409, but the message mustn't start a turn as those below do.
            raise
        except HTTPException as exc:
            if exc.status_code != 409:
                raise
            return False
        return True

    stopped_turn_held = False
    try:
        if turn_in_flight:
            if request.expert_kickoff:
                if persisted_kickoff_has_reply is not None:
                    return _empty_ui_message_stream_response()
                raise HTTPException(
                    status_code=409,
                    detail="expert kickoff requires an idle session",
                )
            if session.is_multiplayer:
                await _refuse_someone_elses_turn(session, user_id)
            # A turn the user stopped takes no follow-ups: this message is the next
            # turn, or a follow-up again if the Stop's hold lapses with the turn alive.
            for _ in range(2):
                if await queue_as_follow_up():
                    return _empty_ui_message_stream_response(follow_up_queued=True)
                if not await wait_for_stopped_turn(session_id):
                    break
                stopped_turn_held = True
        else:
            # A Stop's cancel can end the turn before its executor lets go of it.
            stopped_turn_held = await wait_for_stopped_turn(session_id)
    except StreamRegistryUnavailable as exc:
        raise _chat_service_degraded() from exc

    if request.expert_kickoff and persisted_kickoff_has_reply is not None:
        if persisted_kickoff_has_reply:
            return _empty_ui_message_stream_response()
        resume_persisted_kickoff = True

    # Permission resolution is only needed below for the actual turn — keep
    # it after the queue-fall-through so a queued mid-turn request returns
    # without paying the work.
    builder_permissions = resolve_session_permissions(session)

    logger.info(
        f"[TIMING] session validated in {(time.perf_counter() - stream_start_time) * 1000:.1f}ms",
        extra={
            "json_fields": {
                **log_meta,
                "duration_ms": (time.perf_counter() - stream_start_time) * 1000,
            }
        },
    )

    # Subscription-backed Codex turns do not spend platform model dollars, so
    # neither the platform paywall nor its USD usage windows apply. Admission,
    # pending-message frequency, and concurrent-turn caps remain enforced by
    # the shared scheduling path below.
    if user_id and is_platform_route and interview_plan is None:
        await enforce_platform_allowance(user_id, session.organization_id)

    # Enrich message with file metadata if file_ids are provided.
    # Also sanitise file_ids so only validated, workspace-scoped IDs are
    # forwarded downstream (e.g. to the executor via enqueue_copilot_turn).
    # Expert sessions may only attach files from the expert's own
    # conversations; anything else is a 400 rather than a silent drop.
    sanitized_file_ids: list[str] | None = None
    if request.file_ids or request.folder_ids:
        files = await resolve_attachments_for_http(
            user_id,
            request.file_ids or [],
            session_id=session_id,
            expert_id=session.expert_id,
            organization_id=turn_org_id,
            team_id=turn_team_id,
        )
        folders = await resolve_attachable_workspace_folders(
            user_id,
            request.folder_ids or [],
            expert_id=session.expert_id,
            organization_id=turn_org_id,
            team_id=turn_team_id,
        )
        sanitized_file_ids = [wf.id for wf in files] or None
        message += build_files_block(files, folders)

    # Atomically append user message to session BEFORE creating task to avoid
    # race condition where GET_SESSION sees task as "running" but message isn't
    # saved yet.  append_and_save_message returns None when a duplicate is
    # detected — both the trailing-same-role check and the
    # ``ChatMessage.id`` PK collision (frontend-supplied per-click UUID
    # → Postgres unique constraint) feed into that signal.  In either
    # case we skip enqueue and let the SSE generator subscribe to any
    # existing in-flight turn for this session.
    #
    # Note: the in-flight branch is handled at the top of this handler
    # via ``queue_pending_for_http`` (see ``is_turn_in_flight`` check
    # near the start) — that path returns early.  Any request that
    # reaches this point is starting a fresh turn, so we always mint a
    # ``turn_id`` unless ``append_and_save_message`` reports a duplicate.
    #
    # The client key is claimed before the turn can go in flight. From then on
    # a retransmit takes the queue branch above, where the PK cannot catch it:
    # the row may not be written yet, and a queued copy never gets this id.
    # A copy that finds the key reserved waits for this request's outcome, so
    # it is never told a send was taken that is then refused.
    claim_owner = uuid4().hex
    claim = (
        await claim_client_message(session_id, client_message_id, claim_owner)
        if client_message_id is not None
        else None
    )
    if claim == "reserved":
        raise client_message_in_progress_error()

    async def release_client_message_claim() -> None:
        if claim == "claimed" and client_message_id is not None:
            await release_client_message(session_id, client_message_id, claim_owner)

    async def accept_client_message_claim() -> None:
        if claim == "claimed" and client_message_id is not None:
            await accept_client_message(session_id, client_message_id, claim_owner)

    turn_id: str | None = None
    queued_behind_cap = False
    try:
        if claim != "accepted":
            if interview_plan is not None:
                # Charged once the key is this request's, so a retransmit the
                # claim turned away costs nothing, and a refusal here releases
                # the key below.
                await enforce_onboarding_interview_allowance(user_id)
            turn_id = await schedule_chat_turn(
                session_id=session_id,
                user_id=user_id,
                message=message,
                message_id=message_id,
                # The id already stops a retransmit; matching on text as well would
                # drop a resend after a turn stopped before it wrote a reply.
                dedupe_content=client_message_id is None,
                message_metadata=message_metadata,
                message_already_persisted=resume_persisted_kickoff,
                is_user_message=request.is_user_message,
                expert_id=session.expert_id,
                session_origin=session.metadata.origin,
                session_source_platform=session.metadata.source_platform,
                session_surface=analytics_surface(session),
                context=request.context,
                voice=request.voice,
                file_ids=sanitized_file_ids,
                organization_id=turn_org_id,
                team_id=turn_team_id,
                model=request.model,
                llm_auth_provider=session.metadata.llm_auth_provider,
                llm_credential_id=session.metadata.llm_credential_id,
                permissions=builder_permissions,
                request_arrival_at=request_arrival_at,
                impersonated=is_impersonated_request(http_request),
                slot_user_id=session.user_id,
            )
    except turn_queue.SessionNotIdle as exc:
        await release_client_message_claim()
        # The turn a Stop held this message for gave way to another send's: follow it.
        try:
            follows = (
                stopped_turn_held
                and await wait_for_next_turn(session_id)
                and await queue_as_follow_up()
            )
        except StreamRegistryUnavailable as degraded:
            raise _chat_service_degraded() from degraded
        if follows:
            return _empty_ui_message_stream_response(follow_up_queued=True)
        raise HTTPException(
            status_code=409,
            detail="Another reply started while this message was being sent. "
            "Please send this message again.",
        ) from exc
    except ConcurrentTurnLimitError as exc:
        if resume_persisted_kickoff:
            track_turn_cap(user_id, exc, surface="chat", outcome="refused")
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        if session.user_id != user_id:
            # The cap was its creator's, and the queue below only promotes a
            # turn into its own sender's chats, so this one is refused instead.
            track_turn_cap(user_id, exc, surface="chat", outcome="refused")
            await release_client_message_claim()
            raise HTTPException(
                status_code=429,
                detail="The person who started this chat has too many chats "
                "running right now. Send this again in a moment.",
            ) from exc
        # Soft running cap (default 5) hit. Fall through to the queue:
        # if total in-flight (running + queued) is still under the hard
        # cap (default 15), persist the user's message and flip the
        # session ``idle`` → ``queued`` so the slot-free hook can promote
        # it later. Past the hard cap the user is blocked at HTTP 429.
        inflight_cap = get_inflight_turn_limit()
        try:
            await turn_queue.try_enqueue_turn(
                user_id=user_id,
                inflight_cap=inflight_cap,
                session_id=session_id,
                organization_id=session.organization_id,
                team_id=session.team_id,
                message=message,
                message_id=message_id,
                message_metadata=message_metadata,
                is_user_message=request.is_user_message,
                context=request.context,
                file_ids=sanitized_file_ids,
                model=request.model,
                llm_auth_provider=session.metadata.llm_auth_provider,
                llm_credential_id=session.metadata.llm_credential_id,
                permissions=(
                    builder_permissions.model_dump(exclude_none=True)
                    if builder_permissions
                    else None
                ),
                request_arrival_at=request_arrival_at,
                impersonated=is_impersonated_request(http_request),
            )
        except turn_queue.InflightCapExceeded as cap_exc:
            track_turn_cap(user_id, cap_exc, surface="chat", outcome="refused")
            await release_client_message_claim()
            raise HTTPException(
                status_code=429,
                detail=inflight_turn_limit_message(inflight_cap),
            )
        except LiveResourceAccessRevoked as exc:
            await release_client_message_claim()
            raise HTTPException(status_code=404, detail="Session not found") from exc
        except BaseException:
            # Raised inside the handler above, so the outer BaseException
            # clause never sees it.
            await release_client_message_claim()
            raise
        await accept_client_message_claim()
        track_turn_cap(user_id, exc, surface="chat", outcome="queued")
        logger.info(
            f"[STREAM] Queued turn for session={session_id} "
            f"(running cap reached; inflight cap={inflight_cap})"
        )
        queued_behind_cap = True
    except BaseException:
        await release_client_message_claim()
        raise
    if queued_behind_cap:
        if interview_plan is not None:
            await _record_interview_turn_started(user_id, session_id, interview_plan)
        return _empty_ui_message_stream_response()
    await accept_client_message_claim()

    if turn_id is None:
        logger.info(
            f"[STREAM] Duplicate message detected for session {session_id}, skipping enqueue"
        )
    else:
        log_meta["turn_id"] = turn_id
        # First chunk on the turn stream: gives the SSE subscriber an
        # immediate status to render while the turn waits for an executor
        # pickup — otherwise the user stares at a bare loader until setup
        # completes.
        try:
            await stream_registry.publish_chunk(
                turn_id,
                StreamStatus(message="Message received…"),
                session_id=session_id,
            )
        except Exception:
            logger.warning(
                "[STREAM] Failed to publish initial status chunk", exc_info=True
            )
        if request.is_user_message:
            # The user carried the chat on, so a pending "Resume at reset"
            # would repeat their turn.
            cancel_resume_at_reset_in_background(session_id, user_id)
        if interview_plan is not None:
            await _record_interview_turn_started(user_id, session_id, interview_plan)

    setup_time = (time.perf_counter() - stream_start_time) * 1000
    logger.info(
        f"[TIMING] Task enqueued to RabbitMQ, setup={setup_time:.1f}ms",
        extra={"json_fields": {**log_meta, "setup_time_ms": setup_time}},
    )

    # Per-turn stream is always fresh (unique turn_id), subscribe from beginning
    subscribe_from_id = "0-0"
    # This request's transaction, which the relay below records its latency on.
    stream_transaction = tracing.current_transaction()

    # SSE endpoint that subscribes to the task's stream
    async def event_generator() -> AsyncGenerator[str, None]:
        import time as time_module

        event_gen_start = time_module.perf_counter()
        logger.info(
            f"[TIMING] event_generator STARTED, turn={turn_id}, session={session_id}, "
            f"user={user_id}",
            extra={"json_fields": log_meta},
        )
        subscriber_queue = None
        first_chunk_yielded = False
        first_token_yielded = False
        first_text_yielded = False
        chunks_yielded = 0
        guard = _chat_session_guard(session, user_id)
        try:
            try:
                await guard.validate()
            except LiveResourceAccessUnconfirmed:
                raise
            except LiveResourceAccessRevoked as refused:
                logger.info(f"Chat stream for session {session_id} refused: {refused}")
                return
            guard.start_heartbeat()
            send = _FrameSend(guard)
            # Subscribe from the position we captured before enqueuing
            # This avoids replaying old messages while catching all new ones
            subscriber_queue = await stream_registry.subscribe_to_session(
                session_id=session_id,
                user_id=user_id,
                last_message_id=subscribe_from_id,
            )

            if subscriber_queue is None:
                with send:
                    yield StreamFinish().to_sse()
                return

            # Read from the subscriber queue and yield to SSE
            logger.info(
                "[TIMING] Starting to read from subscriber_queue",
                extra={"json_fields": log_meta},
            )
            while True:
                try:
                    entry = await guard.run_step(
                        asyncio.wait_for(subscriber_queue.get(), timeout=10.0)
                    )
                    _, chunk = entry
                    chunks_yielded += 1

                    if not first_chunk_yielded:
                        first_chunk_yielded = True
                        elapsed = time_module.perf_counter() - event_gen_start
                        logger.info(
                            f"[TIMING] FIRST CHUNK from queue at {elapsed:.2f}s, "
                            f"type={type(chunk).__name__}",
                            extra={
                                "json_fields": {
                                    **log_meta,
                                    "chunk_type": type(chunk).__name__,
                                    "elapsed_ms": elapsed * 1000,
                                }
                            },
                        )
                        tracing.set_timing(
                            "copilot.stream.first_chunk_ms",
                            (time_module.perf_counter() - stream_start_time) * 1000,
                            span=stream_transaction,
                        )
                    if not first_token_yielded and is_model_output(chunk):
                        first_token_yielded = True
                        tracing.set_timing(
                            "copilot.stream.ttft_ms",
                            (time_module.perf_counter() - stream_start_time) * 1000,
                            span=stream_transaction,
                        )
                    # Reasoning and tool calls count as the first token; the
                    # answer starts with the first text the model wrote.
                    if not first_text_yielded and is_answer_text(chunk):
                        first_text_yielded = True
                        tracing.set_timing(
                            "copilot.stream.first_text_ms",
                            (time_module.perf_counter() - stream_start_time) * 1000,
                            span=stream_transaction,
                        )

                    with send:
                        yield stream_registry.sse_frame(entry)

                    if isinstance(chunk, StreamFinish):
                        total_time = time_module.perf_counter() - event_gen_start
                        logger.info(
                            f"[TIMING] StreamFinish received in {total_time:.2f}s; "
                            f"n_chunks={chunks_yielded}",
                            extra={
                                "json_fields": {
                                    **log_meta,
                                    "chunks_yielded": chunks_yielded,
                                    "total_time_ms": total_time * 1000,
                                }
                            },
                        )
                        break

                except TimeoutError:
                    with send:
                        yield StreamHeartbeat().to_sse()

        except LiveResourceAccessUnconfirmed as unconfirmed:
            # No answer isn't a "no": the reader hears the stream failed, as for
            # any other error, rather than a quiet end that reads as lost access.
            logger.warning(
                f"[STREAM] Access unconfirmed after {chunks_yielded} chunks: "
                f"{unconfirmed}",
                extra={"json_fields": log_meta},
            )
            yield StreamError(
                errorText="An error occurred. Please try again.",
                code="stream_error",
            ).to_sse()
            yield StreamFinish().to_sse()
        except LiveResourceAccessRevoked as lost:
            logger.info(
                f"[STREAM] Stopped after {chunks_yielded} chunks: {lost}",
                extra={"json_fields": {**log_meta, "chunks_yielded": chunks_yielded}},
            )
        except GeneratorExit:
            logger.info(
                f"[TIMING] GeneratorExit (client disconnected), chunks={chunks_yielded}",
                extra={
                    "json_fields": {
                        **log_meta,
                        "chunks_yielded": chunks_yielded,
                        "reason": "client_disconnect",
                    }
                },
            )
        except Exception as e:
            elapsed = (time_module.perf_counter() - event_gen_start) * 1000
            logger.error(
                f"[TIMING] event_generator ERROR after {elapsed:.1f}ms: {e}",
                extra={
                    "json_fields": {**log_meta, "elapsed_ms": elapsed, "error": str(e)}
                },
            )
            # Surface error to frontend so it doesn't appear stuck
            yield StreamError(
                errorText="An error occurred. Please try again.",
                code="stream_error",
            ).to_sse()
            yield StreamFinish().to_sse()
        finally:
            await guard.stop_heartbeat()
            # Unsubscribe when client disconnects or stream ends
            if subscriber_queue is not None:
                try:
                    await stream_registry.unsubscribe_from_session(
                        session_id, subscriber_queue
                    )
                except Exception as unsub_err:
                    logger.error(
                        f"Error unsubscribing from session {session_id}: {unsub_err}",
                        exc_info=True,
                    )
            # AI SDK protocol termination - always yield even if unsubscribe fails
            total_time = time_module.perf_counter() - event_gen_start
            logger.info(
                f"[TIMING] event_generator FINISHED in {total_time:.2f}s; "
                f"turn={turn_id}, session={session_id}, n_chunks={chunks_yielded}",
                extra={
                    "json_fields": {
                        **log_meta,
                        "total_time_ms": total_time * 1000,
                        "chunks_yielded": chunks_yielded,
                    }
                },
            )
            tracing.set_data(
                "copilot.stream.chunk_count", chunks_yielded, span=stream_transaction
            )
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers=_ui_message_stream_headers(),
    )


def _chat_service_degraded() -> HTTPException:
    return HTTPException(
        status_code=503,
        detail="Chat service degraded, retry shortly",
        headers={"Retry-After": "30"},
    )


@router.post(
    "/sessions/{session_id}/messages/pending",
    response_model=QueuePendingMessageResponse,
    responses={
        404: {"description": "Session not found or access denied"},
        409: {"description": "Session has no active turn to receive pending messages"},
        429: {
            "description": "Call-frequency cap exceeded or pending message buffer full",
            "headers": PENDING_REFUSAL_HEADERS,
        },
        503: {
            "description": "Chat service degraded (queue state or pending-message "
            "history unavailable); client should honour the Retry-After header "
            "before retrying."
        },
    },
)
async def queue_pending_message(
    session_id: str,
    request: QueuePendingMessageRequest,
    user_id: str = Security(auth.get_user_id),
    ctx: auth.RequestContext = Security(_execute_resource_context),
):
    """Queue a follow-up message while the session has an active turn."""
    session = await _validate_and_get_writable_session(
        session_id, user_id, ctx, participants=True
    )
    interview = is_onboarding_interview(session)
    if interview:
        await admit_onboarding_interview_turn(
            session,
            user_id,
            has_attachments=bool(request.file_ids or request.folder_ids),
        )
        # An interview's turns carry no page context.
        request = request.model_copy(update={"context": None})
    await admit_chat_turn(
        user_id,
        session.organization_id,
        route=session.metadata.llm_auth_provider,
        action="send messages",
        interview=interview,
    )
    if not interview and session.metadata.llm_auth_provider == "codex":
        await enforce_codex_access_http(user_id)
    client_message_id = (
        scoped_client_message_id(user_id, session_id, request.message_id)
        if request.message_id
        else None
    )
    # Before the in-flight gate: a retransmit landing after the turn drained
    # its original must not 409, or the client re-sends it via POST /stream.
    if client_message_id is not None:
        state = await client_message_state(session_id, client_message_id)
        if state == "accepted":
            return await already_accepted_response(session_id)
        if state == "reserved":
            raise client_message_in_progress_error()
    try:
        turn_in_flight = await is_turn_in_flight(session_id)
        received = await pending_message_was_received(session_id, client_message_id)
    except (StreamRegistryUnavailable, PendingMessageReceiptUnavailable) as exc:
        raise HTTPException(
            status_code=503,
            detail="Chat service degraded, retry shortly",
            headers={"Retry-After": "30"},
        ) from exc
    if received or (
        client_message_id is not None
        and await _chat_message_reply_status_for_http(client_message_id, session_id)
        is not None
    ):
        return await already_accepted_response(session_id)
    if not turn_in_flight:
        raise HTTPException(
            status_code=409,
            detail="Session has no active turn. Start a new turn with POST /stream.",
        )
    if session.is_multiplayer:
        try:
            await _refuse_someone_elses_turn(session, user_id)
        except StreamRegistryUnavailable as exc:
            raise _chat_service_degraded() from exc
    queued = await queue_pending_for_http(
        session_id=session_id,
        user_id=user_id,
        organization_id=session.organization_id,
        team_id=session.team_id,
        message=request.message,
        context=request.context,
        file_ids=request.file_ids,
        folder_ids=request.folder_ids,
        expert_id=session.expert_id,
        client_message_id=client_message_id,
        on_queued=(
            (lambda: typed_message_accepted(user_id))
            if is_onboarding_interview(session)
            else None
        ),
    )
    return queued


@router.get(
    "/sessions/{session_id}/messages/pending",
    response_model=PeekPendingMessagesResponse,
    responses={
        404: {"description": "Session not found or access denied"},
    },
)
async def get_pending_messages(
    session_id: str,
    user_id: str = Security(auth.get_user_id),
    ctx: auth.RequestContext = Security(_view_resource_context),
):
    """Peek at the pending-message buffer without consuming it.

    Returns the current contents of the session's pending message buffer
    so the frontend can restore the queued-message indicator after a page
    refresh and clear it correctly once a turn drains the buffer.
    """
    session = await _validate_and_get_session(
        session_id, user_id, ctx, participants=True
    )
    await _require_chat_session_read(session, user_id)
    pending = await peek_pending_messages(session_id)
    return PeekPendingMessagesResponse(
        messages=[m.content for m in pending],
        count=len(pending),
    )


class StreamResumeRefusal(BaseModel):
    """Why a resume at a cursor cannot be served from the stream."""

    reason: Literal["trimmed", "expired"]
    # For "trimmed": seed from the DB rows up to here, then resume after it.
    checkpoint: stream_registry.TurnCheckpoint | None = None


@router.get(
    "/sessions/{session_id}/stream",
    responses={
        409: {"model": StreamResumeRefusal, "description": "Cursor was trimmed"},
        410: {"model": StreamResumeRefusal, "description": "Stream expired"},
    },
)
async def resume_session_stream(
    session_id: str,
    turn: str | None = Query(
        default=None, description="Turn to read; with it, only its stored entries"
    ),
    after: str = Query(
        default="0-0",
        pattern=r"^\d+-\d+$",
        description="Stream entry id the client last applied",
    ),
    last_chunk_id: str | None = Query(default=None, include_in_schema=False),
    user_id: str = Security(auth.get_user_id),
    ctx: auth.RequestContext = Security(_view_resource_context),
):
    """
    Resume a session's stream.

    With ``turn``, serves exactly that turn's stored entries after ``after``
    (``0-0`` for all of them) and then its live ones: 409 when entries after
    the cursor were trimmed, 410 when the stream is gone. Every entry frame
    carries ``id: <turn>:<entry>``.

    Without ``turn``, replays the active turn from ``0-0``, or returns 204
    when nothing is running: the AI SDK's parser cannot continue a block it
    did not see start.
    """
    session = await _validate_and_get_session(
        session_id, user_id, ctx, participants=True
    )
    # The stream of a chat a reset removed is still in Redis until it
    # expires; it must not replay what the chat page no longer shows.
    if session.archived_at is not None:
        raise await chat_removed_error(session)
    shared = session.is_multiplayer
    if turn is not None:
        await _require_chat_session_read(session, user_id)
        try:
            subscriber_queue = await stream_registry.subscribe_to_turn(
                session_id, user_id, turn, after, shared=shared
            )
        except stream_registry.TurnStreamTrimmed as trimmed:
            return _resume_refusal(409, "trimmed", trimmed.checkpoint)
        except stream_registry.TurnStreamGone:
            return _resume_refusal(410, "expired")
        return _resume_response(
            session_id, subscriber_queue, session, user_id, cursor=True
        )

    await _require_chat_session_read(session, user_id)
    active_session, _latest_backend_id = await stream_registry.get_active_session(
        session_id, user_id, shared=shared
    )
    subscriber_queue = (
        await stream_registry.subscribe_to_session(
            session_id=session_id,
            user_id=user_id,
            last_message_id="0-0",
            shared=shared,
        )
        if active_session
        else None
    )

    if not active_session or subscriber_queue is None:
        return Response(status_code=204)

    if last_chunk_id:
        logger.info(
            "Ignoring deprecated last_chunk_id on stream resume",
            extra={"session_id": session_id, "last_chunk_id": last_chunk_id},
        )

    return _resume_response(
        session_id, subscriber_queue, session, user_id, cursor=False
    )


def _resume_refusal(
    status_code: int,
    reason: Literal["trimmed", "expired"],
    checkpoint: stream_registry.TurnCheckpoint | None = None,
) -> JSONResponse:
    body = StreamResumeRefusal(reason=reason, checkpoint=checkpoint)
    return JSONResponse(status_code=status_code, content=body.model_dump())


def _resume_response(
    session_id: str,
    subscriber_queue: "asyncio.Queue[stream_registry.StreamEntry]",
    session: ChatSessionInfo,
    user_id: str,
    *,
    cursor: bool,
) -> StreamingResponse:
    """Stream stored frames and id-less recovered terminal errors. A cursor
    read that stops without a stored finish ends without inventing one."""

    async def event_generator() -> AsyncGenerator[str, None]:
        chunk_count = 0
        first_chunk_type: str | None = None
        guard = _chat_session_guard(session, user_id)
        try:
            try:
                await guard.validate()
            except LiveResourceAccessUnconfirmed:
                raise
            except LiveResourceAccessRevoked as refused:
                logger.info(f"Chat stream for session {session_id} refused: {refused}")
                return
            guard.start_heartbeat()
            send = _FrameSend(guard)
            while True:
                try:
                    entry = await guard.run_step(
                        asyncio.wait_for(subscriber_queue.get(), timeout=10.0)
                    )
                except TimeoutError:
                    with send:
                        yield StreamHeartbeat().to_sse()
                    continue
                frame_id, chunk = entry
                if (
                    cursor
                    and frame_id is None
                    and not isinstance(chunk, (StreamHeartbeat, StreamRecoveredError))
                ):
                    break
                if chunk_count < 3:
                    logger.info(
                        "Resume stream chunk",
                        extra={"session_id": session_id, "chunk_type": str(chunk.type)},
                    )
                if not first_chunk_type:
                    first_chunk_type = str(chunk.type)
                chunk_count += 1
                with send:
                    yield stream_registry.sse_frame(entry)

                if isinstance(chunk, StreamFinish):
                    break
        except GeneratorExit:
            pass
        except LiveResourceAccessUnconfirmed as unconfirmed:
            logger.warning(
                f"Resume stream for session {session_id} stopped, access "
                f"unconfirmed: {unconfirmed}"
            )
        except LiveResourceAccessRevoked as lost:
            logger.info(f"Resume stream for session {session_id} stopped: {lost}")
        except Exception as e:
            logger.error(f"Error in resume stream for session {session_id}: {e}")
        finally:
            await guard.stop_heartbeat()
            try:
                await stream_registry.unsubscribe_from_session(
                    session_id, subscriber_queue
                )
            except Exception as unsub_err:
                logger.error(
                    f"Error unsubscribing from session {session_id}: {unsub_err}",
                    exc_info=True,
                )
            logger.info(
                "Resume stream completed",
                extra={
                    "session_id": session_id,
                    "n_chunks": chunk_count,
                    "first_chunk_type": first_chunk_type,
                },
            )
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers=_ui_message_stream_headers(),
    )


@router.patch(
    "/sessions/{session_id}/assign-user",
    dependencies=[Security(auth.requires_user)],
)
async def session_assign_user(
    session_id: str,
    user_id: Annotated[str, Security(auth.get_user_id)],
) -> dict:
    """
    Assign an authenticated user to a chat session.

    Used (typically post-login) to claim an existing anonymous session as the current authenticated user.

    Args:
        session_id: The identifier for the (previously anonymous) session.
        user_id: The authenticated user's ID to associate with the session.

    Returns:
        dict: Status of the assignment.

    """
    await chat_service.assign_user_to_session(session_id, user_id)
    return {"status": "ok"}


# ========== Suggested Prompts ==========


class SuggestedTheme(BaseModel):
    """A themed group of suggested prompts."""

    name: str
    prompts: list[str]


class SuggestedPromptsResponse(BaseModel):
    """Response model for user-specific suggested prompts grouped by theme."""

    themes: list[SuggestedTheme]


@router.get(
    "/suggested-prompts",
    dependencies=[Security(auth.requires_user)],
)
async def get_suggested_prompts(
    user_id: Annotated[str, Security(auth.get_user_id)],
) -> SuggestedPromptsResponse:
    """
    Get LLM-generated suggested prompts grouped by theme.

    Returns personalized quick-action prompts based on the user's
    business understanding. Returns empty themes list if no custom
    prompts are available.
    """
    understanding = await get_business_understanding(user_id)
    if understanding is None or not understanding.suggested_prompts:
        return SuggestedPromptsResponse(themes=[])

    themes = [
        SuggestedTheme(name=name, prompts=prompts)
        for name, prompts in understanding.suggested_prompts.items()
    ]
    return SuggestedPromptsResponse(themes=themes)


# ========== Configuration ==========


@router.get("/config/ttl", status_code=200)
async def get_ttl_config() -> dict:
    """
    Get the stream TTL configuration.

    Returns the Time-To-Live settings for chat streams, which determines
    how long clients can reconnect to an active stream.

    Returns:
        dict: TTL configuration with seconds and milliseconds values.
    """
    return {
        "stream_ttl_seconds": config.stream_ttl,
        "stream_ttl_ms": config.stream_ttl * 1000,
    }


# ========== Schema Export (for OpenAPI / Orval codegen) ==========

ToolResponseUnion = (
    AgentsFoundResponse
    | NoResultsResponse
    | AgentDetailsResponse
    | SetupRequirementsResponse
    | ExecutionStartedResponse
    | ScheduleCreatedResponse
    | NeedLoginResponse
    | ErrorResponse
    | InputValidationErrorResponse
    | AgentOutputResponse
    | UnderstandingUpdatedResponse
    | AgentPreviewResponse
    | AgentSavedResponse
    | ClarificationNeededResponse
    | SuggestedGoalResponse
    | BlockListResponse
    | BlockDetailsResponse
    | BlockOutputResponse
    | DocSearchResultsResponse
    | DocPageResponse
    | MCPToolsDiscoveredResponse
    | MCPToolOutputResponse
    | TaskDecompositionResponse
    | ScheduleListResponse
    | ScheduleDeletedResponse
    | ScheduleToggledResponse
    | PresetListResponse
    | PresetUpdatedResponse
    | PresetDeletedResponse
    | MemoryStoreResponse
    | MemorySearchResponse
    | MemoryForgetCandidatesResponse
    | MemoryForgetConfirmResponse
    | TodoWriteResponse
    | ExpertSoulUpdatedResponse
    | ExpertOnboardingResponse
    | UIBlocksResponse
    | FeedbackPromptToolResponse
)


@router.get(
    "/schema/tool-responses",
    response_model=ToolResponseUnion,
    include_in_schema=True,
    summary="[Dummy] Tool response type export for codegen",
    description="This endpoint is not meant to be called. It exists solely to "
    "expose tool response models in the OpenAPI schema for frontend codegen.",
)
async def _tool_response_schema() -> ToolResponseUnion:  # type: ignore[return]
    """Never called at runtime. Exists only so Orval generates TS types."""
    raise HTTPException(status_code=501, detail="Schema-only endpoint")
