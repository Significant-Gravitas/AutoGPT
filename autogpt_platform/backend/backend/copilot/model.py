import asyncio
import logging
import uuid
from collections.abc import Sequence
from contextlib import asynccontextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from time import monotonic
from typing import (
    Annotated,
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Literal,
    Self,
    cast,
)

from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionDeveloperMessageParam,
    ChatCompletionFunctionMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionUserMessageParam,
)
from openai.types.chat.chat_completion_assistant_message_param import FunctionCall
from openai.types.chat.chat_completion_message_tool_call_param import (
    ChatCompletionMessageToolCallParam,
    Function,
)
from prisma.enums import APIKeyPermission
from prisma.errors import UniqueViolationError
from prisma.models import ChatMessage as PrismaChatMessage
from prisma.models import ChatSession as PrismaChatSession
from pydantic import BaseModel, Field, PrivateAttr, field_validator

from backend.api.features.orgs.rollout import team_expert_chats_enabled
from backend.data import ownership
from backend.data.db_accessors import (
    LiveResourceAccessRevoked,
    chat_db,
    chat_participants_db,
    experts_db,
    library_db,
    team_expert_chats_db,
)
from backend.data.graph import GraphSettings
from backend.data.redis_client import get_redis_async
from backend.data.tenancy import has_live_resource_access, live_resource_access_barrier
from backend.integrations.expert_connections import team_expert_actor
from backend.util import json
from backend.util.background import spawn_background_task
from backend.util.exceptions import (
    DatabaseError,
    ExpertNotFoundError,
    NewChatUnavailableError,
    NotFoundError,
    RedisError,
)
from backend.util.feature_flag import Flag, is_feature_enabled

from .autopilot_mode import DEFAULT_MODE, AutopilotMode, kept_to_the_teams
from .config import ChatConfig, CopilotLlmAuthProvider
from .duplicate_message_id import is_duplicate_chat_message_id_error
from .expert_kickoff import is_hidden_chat_message

logger = logging.getLogger(__name__)
config = ChatConfig()

_session_locks_held: ContextVar[frozenset[str]] = ContextVar(
    "copilot_session_locks_held", default=frozenset()
)


# The routing layer that picked a turn's model. Defined here — on the
# persistence model, the lowest layer — so ChatMessage can type its
# stamped column and model_router / the SDK service import the ONE
# definition instead of re-declaring the Literal. ("fallback" is stamped,
# never routed: it marks a CLI 529-overload fallback to a different model.)
RoutingSource = Literal[
    "ld",
    "catalog",
    "env",
    "fallback",
    "preferred",
    "account_default",
    "account_available",
]

# Who opened a session. ``interactive`` means a human is typing into it (web
# chat, a linked chat platform); ``automation`` means a graph block or a
# scheduler opened it, so every prompt in it is machine-authored and may
# carry data the user never read. Tools that restaff the user's team require
# an interactive origin — "has no expert_id" only means "not an expert chat",
# which an AutoPilotBlock session also satisfies.
ChatSessionOrigin = Literal["interactive", "automation"]

# ``ChatSessionMetadata.kind`` of the onboarding interview: Otto asks someone
# who just signed up about their work, then the platform builds their team
# from the answers. Here rather than in ``onboarding_interview`` so the leaf
# modules that gate on it (``session_permissions``, ``db``) can read it.
ONBOARDING_INTERVIEW_KIND = "onboarding_interview"

# ``ChatSessionMetadata.onboarding_interview_stage``, in the only order an
# interview moves through them: the wrap-up was asked for, the interview took
# its last turn, its answers reached the onboarding pipeline.
INTERVIEW_STAGE_WRAP_UP_ISSUED = "wrap_up_issued"
INTERVIEW_STAGE_CLOSED = "closed"
INTERVIEW_STAGE_HANDED_OFF = "handed_off"
INTERVIEW_STAGES: tuple[str, ...] = (
    INTERVIEW_STAGE_WRAP_UP_ISSUED,
    INTERVIEW_STAGE_CLOSED,
    INTERVIEW_STAGE_HANDED_OFF,
)


# Redis cache key prefix for chat sessions
CHAT_SESSION_CACHE_PREFIX = "chat:session:"
_TENANCY_FAILURE_CACHE_EVICTION_TIMEOUT_SECONDS = 1.0
_EXPERT_KICKOFF_SESSION_NAMESPACE = uuid.UUID("3fd5434f-225a-53e8-b248-1a749a925892")


def _get_session_cache_key(session_id: str) -> str:
    """Get the Redis cache key for a chat session."""
    return f"{CHAT_SESSION_CACHE_PREFIX}{session_id}"


# ChatSession.chatStatus lifecycle values.  Open enum: future states
# (e.g. ``"errored"``, ``"paused"``) can be added without a migration.
# Within a session, turns are serialized so at most one task is in
# flight at a time — the status sits at session scope, not message.
CHAT_STATUS_IDLE = "idle"
CHAT_STATUS_QUEUED = "queued"
CHAT_STATUS_RUNNING = "running"


# ===================== Chat data models ===================== #


class CloudExecutionTargetMetadata(BaseModel):
    kind: Literal["cloud"] = "cloud"


class LocalExecutionTargetMetadata(BaseModel):
    kind: Literal["local"] = "local"
    machine_id: str = Field(min_length=1, max_length=128)
    directory_ref: str = Field(min_length=1, max_length=256)
    allowed_root: str = Field(min_length=1, max_length=32_767)
    root_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    root_grant: str = Field(min_length=1, max_length=131_072)
    revision: int = Field(default=1, ge=1)


# The first folder of a Local PC chat, and the most folders a chat holds: the
# computer runs a few chats at once, and each folder is one of its sessions.
PRIMARY_FOLDER_ID = "f0"
MAX_LOCAL_FOLDERS = 4


class LocalFolderGrant(BaseModel):
    """A folder added to a Local PC conversation after its first one.

    Each folder is its own session on the computer, with its own signed grant,
    so one folder's grant can never reach another folder. The first folder
    stays in ``execution_target``; its id is always ``f0`` and it is never
    stored here.
    """

    folder_id: str = Field(pattern=r"^f[1-9][0-9]{0,2}$")
    directory_ref: str = Field(min_length=1, max_length=256)
    allowed_root: str = Field(min_length=1, max_length=32_767)
    root_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    root_grant: str = Field(min_length=1, max_length=131_072)
    revision: int = Field(default=1, ge=1)


class PublicLocalFolder(BaseModel):
    """What a client sees of a folder: never the grant."""

    folder_id: str
    allowed_root: str


ExecutionTargetMetadata = Annotated[
    CloudExecutionTargetMetadata | LocalExecutionTargetMetadata,
    Field(discriminator="kind"),
]


class PublicCloudExecutionTargetMetadata(BaseModel):
    kind: Literal["cloud"]


class PublicLocalExecutionTargetMetadata(BaseModel):
    kind: Literal["local"]
    machine_id: str
    # The first folder. Empty for anyone but the chat's creator, whose it is.
    allowed_root: str
    revision: int
    # Every folder of the chat, the first one first. None for anyone else.
    folders: list[PublicLocalFolder] = Field(default_factory=list)


PublicExecutionTargetMetadata = Annotated[
    PublicCloudExecutionTargetMetadata | PublicLocalExecutionTargetMetadata,
    Field(discriminator="kind"),
]


# Shown only as a preview; cut whatever a writer passes.
PENDING_QUESTION_MAX_LENGTH = 2_000


class PendingQuestion(BaseModel):
    """The last unanswered question a session asked the user."""

    text: str
    asked_at: datetime

    @field_validator("text")
    @classmethod
    def _cut_text(cls, text: str) -> str:
        return text[:PENDING_QUESTION_MAX_LENGTH]


class ChatSessionMetadata(BaseModel):
    """Typed metadata stored in the ``metadata`` JSON column of ChatSession.

    Add new session-level flags here instead of adding DB columns —
    no migration required for new fields as long as a default is provided.
    """

    dry_run: bool = False
    llm_auth_provider: CopilotLlmAuthProvider = "platform"
    llm_credential_id: str | None = None
    llm_provider_session_ids: dict[str, str] = Field(default_factory=dict)
    # An operator-registered endpoint (``CHAT_LLM_ENDPOINTS``) and one of its
    # models this chat runs on. ``None`` keeps the deployment's global chat
    # transport. Only ever the id and model name: keys stay in config.
    llm_endpoint_id: str | None = None
    llm_endpoint_model: str | None = None

    # Executor locality is immutable for the lifetime of a chat. Sessions
    # created before this field existed validate as Cloud, preserving the
    # existing hosted execution path without a data migration.
    execution_target: ExecutionTargetMetadata = Field(
        default_factory=CloudExecutionTargetMetadata
    )
    # The folders added after the first, on a Local PC chat. Unlike the target
    # this changes during the chat (a folder is added or removed), so it is
    # written on its own key and never round-tripped from a turn's copy. Empty
    # for a chat with one folder.
    local_folders: list[LocalFolderGrant] = Field(default_factory=list)
    # The highest folder number ever handed out in this chat. A removed
    # folder's id stays retired, so a stale remove from another tab can never
    # hit a newer folder that took the same id. Written with ``local_folders``.
    last_folder_number: int = 0
    # The folders after the first as the model was last told of them, by the
    # first message's ``<env_context>`` or a ``<folder_update>`` notice since
    # (``local_executor.folders_to_name``). None until it has been told of any.
    folder_notice_roots: list[str] | None = None

    # Builder-panel binding: when set, the session is locked to the given
    # graph.  ``edit_agent`` / ``run_agent`` default their ``agent_id`` to
    # this graph and reject calls targeting a different agent.  Also used
    # as a lookup key so refreshing the builder resumes the same chat.
    builder_graph_id: str | None = None
    source_platform: str | None = None
    # Whoever opened this session keeps only the final text, so visual cards
    # would lose what they show. Not the same as ``origin="automation"``: a
    # scheduled follow-up is machine-authored, and a person reads it.
    text_only_result: bool = False
    # A workflow's Otto block opened it, or a chat it opened did: the prompt can
    # come from outside the organization, and the answer goes where the workflow
    # sends it.
    for_workflow: bool = False

    # ``None`` means the row was persisted before this field existed, and is
    # NOT a synonym for either value: session metadata is immutable after
    # creation, so a legacy row can never gain the key, and every writer goes
    # through ``create_chat_session``, which always supplies a concrete
    # origin. Readers must decide deliberately which way an unknown origin
    # falls — see ``blocks/autopilot.py`` (legacy resumes) and
    # ``autopilot_session_guard`` (legacy cannot staff).
    origin: ChatSessionOrigin | None = None
    # The chat's approval mode; None means the default (``copilot/gate``).
    autopilot_mode: AutopilotMode | None = None
    # The looser one it had until those who manage its expert, a team's, set a
    # stricter one.
    autopilot_mode_before: AutopilotMode | None = None

    # The chat's expert is one a team owns. Set by the server where the chat is
    # made, and never changed, as an expert's owner never is. It says what the
    # chat is given and shown; whether its person may still work with the expert
    # is asked for every turn (``integrations.expert_connections``).
    team_expert: bool = False

    # The routine of a team's expert that this chat is one run of. Set by the server
    # where the chat is made. It takes no person's message, not of whoever is
    # responsible for the routine either (``chats/sessions.py``), and no turn but the
    # routine's (the executor). The server still writes in it, as when a workflow the
    # run started has a result.
    team_routine_id: str | None = None
    # Which of the expert's connections that run may use, as the routine said when the
    # run started.
    team_routine_connection_ids: list[str] = []
    # Whether that run has read with a connection, or the result of a run that had
    # (`copilot/unwatched_run.py`). False from its start, and never again once True;
    # None where nobody kept it, which counts as having read.
    team_routine_has_read: bool | None = None

    @property
    def run_connection_ids(self) -> list[str] | None:
        """Those connections, or None for a chat that isn't such a run."""
        return self.team_routine_connection_ids if self.team_routine_id else None

    # Session kind — distinguishes regular chats from dream-pass and
    # daydream artifacts so the frontend can render them differently
    # (and so analytics / retention rules can filter them out).
    # Open enum: future kinds (e.g. ``"daydream"``) can land without a
    # migration; readers must tolerate unknown values.
    # ``ONBOARDING_INTERVIEW_KIND`` marks Otto's sign-up interview
    # (``backend.copilot.onboarding_interview``).
    kind: str = "normal"

    # When ``kind == "dream"``, the originating pass id so the session
    # links back to the orchestrator run that produced it.
    dream_pass_id: str | None = None

    # Delegation provenance, set by ``delegate_to_expert``: which expert
    # (None = plain Otto) asked for this work, and from which session.
    # The session id is the poll capability — ``get_sub_session_result``
    # accepts a cross-expert sub only when it names the caller here.
    delegated_by_expert_id: str | None = None
    delegated_by_session_id: str | None = None

    # Set by ``handoff_to_expert`` alongside the delegation fields: a handoff
    # transfers ownership rather than borrowing a teammate, so the receiving
    # expert can tell "this is now mine" from "report back to whoever asked".
    handed_off_from_expert_id: str | None = None

    # What this session is for, set by the session itself so a teammate can
    # find it with ``find_session``. Free text: the task spine (#14240) can
    # narrow it to its own ids later without a migration.
    purpose: str | None = None

    # Set by ``ask_question`` when a turn ends waiting on the user, cleared
    # when they reply. Drives the Home "Needs You" question item; one per
    # session, latest wins.
    pending_question: PendingQuestion | None = None

    # How far an onboarding interview has got, one of ``INTERVIEW_STAGES``;
    # None while it is still asking, and on every other kind of session.
    # Written by the server only and only ever forward
    # (``update_session_interview_stage``). A string rather than a Literal so a
    # stage added later never fails to load here.
    onboarding_interview_stage: str | None = None

    # The ending the onboarding interview closed on, named by the server
    # when it closes and stamped once
    # (``update_session_interview_ending``); None when the close names none,
    # and on every other kind of session.
    onboarding_interview_ending: str | None = None

    # The first task the person agreed their team starts on, as Otto's end
    # signal carried it, stored with the move to ``closed``
    # (``onboarding_interview.close_on_end_signal``). Written by Otto from
    # what the person said, and shown only to them. None for an interview
    # the end signal did not close, and on every other kind of session.
    onboarding_interview_first_task: str | None = None


def is_routine_run(metadata: ChatSessionMetadata) -> bool:
    """Whether the chat is a run of a team expert's routine."""
    return bool(metadata.team_expert and metadata.team_routine_id)


def child_session_origin(parent: ChatSessionMetadata) -> ChatSessionOrigin:
    """Origin for a fresh session a tool opens on *parent*'s behalf.

    A legacy ``None`` must not be copied into a row written today — that would
    keep minting sessions indistinguishable from pre-deploy ones, and let a
    legacy chat launder itself through a delegation. It resolves to
    ``automation`` rather than ``interactive`` because these children are
    opened by a tool call carrying a model-authored prompt: when the parent
    cannot prove a human drove it, the child must not claim one did.
    """
    return parent.origin or "automation"


def _public_folders(
    metadata: ChatSessionMetadata, target: LocalExecutionTargetMetadata
) -> list[PublicLocalFolder]:
    return [
        PublicLocalFolder(
            folder_id=PRIMARY_FOLDER_ID, allowed_root=target.allowed_root
        ),
        *(
            PublicLocalFolder(
                folder_id=folder.folder_id, allowed_root=folder.allowed_root
            )
            for folder in metadata.local_folders
        ),
    ]


class PublicChatSessionMetadata(BaseModel):
    """Browser-safe projection of session metadata.

    The durable Local PC root grant stays server-side because it authorizes a
    host to restore access to the selected directory after reconnect.
    """

    dry_run: bool = False
    llm_auth_provider: CopilotLlmAuthProvider = "platform"
    llm_credential_id: str | None = None
    llm_provider_session_ids: dict[str, str] = Field(default_factory=dict)
    llm_endpoint_id: str | None = None
    llm_endpoint_model: str | None = None
    execution_target: PublicExecutionTargetMetadata = Field(
        default_factory=lambda: PublicCloudExecutionTargetMetadata(kind="cloud")
    )
    builder_graph_id: str | None = None
    source_platform: str | None = None
    origin: ChatSessionOrigin | None = None
    autopilot_mode: AutopilotMode | None = None
    # The chat's expert is one a team owns, not the person's own.
    team_expert: bool = False
    # It is a run of a routine of that expert's, which nobody writes in. Left out of
    # the answer about any other chat.
    team_routine_run: bool = Field(default=False, exclude_if=lambda run: not run)
    kind: str = "normal"
    dream_pass_id: str | None = None
    delegated_by_expert_id: str | None = None
    delegated_by_session_id: str | None = None
    handed_off_from_expert_id: str | None = None
    purpose: str | None = None
    pending_question: PendingQuestion | None = None
    # The interview step reads it to tell an open interview from one that
    # closed or handed off.
    onboarding_interview_stage: str | None = None
    # And these for the screen a closed interview ends on: its ending arm and
    # the first task Otto named, the owner's own.
    onboarding_interview_ending: str | None = None
    onboarding_interview_first_task: str | None = None

    @classmethod
    def from_internal(cls, metadata: ChatSessionMetadata, *, for_creator: bool) -> Self:
        """*metadata* as the chat's creator sees it, or anyone else in the chat."""
        target = metadata.execution_target
        public_target: PublicExecutionTargetMetadata
        if target.kind == "local":
            public_target = PublicLocalExecutionTargetMetadata(
                kind="local",
                machine_id=target.machine_id,
                allowed_root=target.allowed_root if for_creator else "",
                revision=target.revision,
                folders=_public_folders(metadata, target) if for_creator else [],
            )
        else:
            public_target = PublicCloudExecutionTargetMetadata(kind="cloud")
        return cls(
            dry_run=metadata.dry_run,
            llm_auth_provider=metadata.llm_auth_provider,
            llm_credential_id=metadata.llm_credential_id,
            llm_provider_session_ids=metadata.llm_provider_session_ids,
            llm_endpoint_id=metadata.llm_endpoint_id,
            llm_endpoint_model=metadata.llm_endpoint_model,
            execution_target=public_target,
            builder_graph_id=metadata.builder_graph_id,
            source_platform=metadata.source_platform,
            origin=metadata.origin,
            autopilot_mode=metadata.autopilot_mode,
            team_expert=metadata.team_expert,
            team_routine_run=is_routine_run(metadata),
            kind=metadata.kind,
            dream_pass_id=metadata.dream_pass_id,
            delegated_by_expert_id=metadata.delegated_by_expert_id,
            delegated_by_session_id=metadata.delegated_by_session_id,
            handed_off_from_expert_id=metadata.handed_off_from_expert_id,
            purpose=metadata.purpose,
            pending_question=metadata.pending_question,
            onboarding_interview_stage=metadata.onboarding_interview_stage,
            onboarding_interview_ending=metadata.onboarding_interview_ending,
            onboarding_interview_first_task=metadata.onboarding_interview_first_task,
        )


# Deeper than any delegation chain a session may build: past it, the chat the
# work started in is treated as unknown.
MAX_CHAT_OF_ORIGIN_HOPS = 16


async def chat_of_origin(
    metadata: ChatSessionMetadata,
) -> ChatSessionMetadata | None:
    """The chat the work in this session started in, or None when it cannot be
    found (a parent session is gone).

    A session a tool opened for its parent (``run_sub_session`` opens every
    sub as an automation) takes its approval rules from the chat that
    delegated to it, so rules that depend on ``origin`` read it here.
    """
    for _ in range(MAX_CHAT_OF_ORIGIN_HOPS):
        if metadata.origin != "automation" or not metadata.delegated_by_session_id:
            return metadata
        parent = await chat_db().get_chat_session_metadata(
            metadata.delegated_by_session_id
        )
        if parent is None:
            return None
        metadata = parent.metadata
    return None


class ChatMessage(BaseModel):
    id: str | None = None
    """Stable per-send id.  When supplied by the caller (e.g. AI SDK's
    ``messageId`` plumbed from the frontend's ``crypto.randomUUID()`` per
    user click), it becomes the Prisma row's ``id`` — the PK uniqueness
    constraint then makes the INSERT itself the atomic dedup primitive
    for retransmits / RMQ redeliveries / browser auto-retries.  ``None``
    leaves Prisma to generate via ``@default(uuid())``."""

    role: str
    content: str | None = None
    name: str | None = None
    tool_call_id: str | None = None
    refusal: str | None = None
    tool_calls: list[dict] | None = None
    function_call: dict | None = None
    sequence: int | None = None
    duration_ms: int | None = None
    created_at: datetime | None = None

    # Which LLM served this assistant turn ("model" — visible to clients,
    # the model-badge UX) and which routing layer picked it
    # (platform and Codex routing sources, plus "fallback" when the CLI's
    # overload fallback served a different model than the routed one).
    # Product-intelligence mirrors these to segment quality judgments by
    # model. None on user/tool rows.
    #
    # routing_source is excluded from serialized payloads: "ld" vs "env"
    # would let a client infer flag cohort membership. It still
    # persists — the DB save path maps fields explicitly (not via
    # model_dump) and the back-fill reads attributes.
    model: str | None = None
    routing_source: RoutingSource | None = Field(default=None, exclude=True)

    # Which connection served this turn. Unlike routing_source this is the
    # user's own choice, not an internal cohort, so it is safe to serialize
    # and is what lets a chat show what each turn actually ran on.
    # None on user/tool rows and on rows written before this existed --
    # ``segment_of`` resolves those against the session's own route.
    llm_auth_provider: CopilotLlmAuthProvider | None = None
    llm_credential_id: str | None = None

    # PostHog trace of the turn that wrote this assistant or reasoning row
    # (``copilot.ai_spans``): the ``$ai_trace_id`` of its generations, which a
    # rating of the reply carries. Internal, so excluded from payloads like
    # routing_source, and persisted the same way.
    trace_id: str | None = Field(default=None, exclude=True)

    stamps_pending_save: bool = Field(default=False, exclude=True)
    """True when model/routing_source, or a note in its metadata
    (``turn_ending``), were stamped after this row was already
    persisted (mid-turn flush assigned its sequence before end-of-turn
    stamping ran). The save path back-fills flagged rows — same mechanism
    as ``tool_calls_pending_save`` below."""

    metadata_to_add: dict[str, Any] | None = Field(default=None, exclude=True)
    """Keys that go into the saved row's metadata with the stamps. Only they are sent:
    the row's own can have changed since it was loaded."""

    tool_calls_pending_save: bool = Field(default=False, exclude=True)
    """True when ``tool_calls`` mutated after this row was already persisted.

    An assistant row is often flushed to the DB (getting its ``sequence``)
    while its text streams, BEFORE the turn's tool_use blocks arrive — the
    save path only inserts ``sequence is None`` rows, so late-attached
    tool_calls would otherwise never reach the DB and the tool activity
    becomes invisible in session history. ``_save_session_to_db`` back-fills
    rows flagged here and clears the flag.

    In-memory only (``exclude=True``) by necessity, not oversight: the flag
    marks tool_calls content that exists ONLY in this process — if the
    worker dies before a back-fill succeeds, the content is gone with it,
    so a persisted flag would have nothing left to back-fill from. Residual
    window: a back-fill failure on the turn's final save is retried on any
    later save of the session, but not across a worker restart."""

    def mark_tool_calls_pending_save(self) -> None:
        """Flag this row for a toolCalls back-fill if it was already
        persisted (has a sequence). The single invariant behind the
        mid-turn-flush fix: any site that mutates ``tool_calls`` on a
        possibly-sequenced message must call this — encapsulated here so a
        future third mutation site can't silently reintroduce the
        dropped-tool-calls bug."""
        if self.sequence is not None:
            self.tool_calls_pending_save = True

    # Owning session id and generic per-row JSONB bag.  Today the
    # dispatcher uses ``metadata`` to preserve the submit-time payload
    # (file_ids / mode / model / permissions / context / arrival_at)
    # on the user row that triggered a queued turn, so a later
    # promotion can replay the turn faithfully.  Generic so future
    # per-row state can land here without a migration.
    session_id: str | None = None
    metadata: dict | None = None

    # Who wrote this user message in a multiplayer chat. None means the
    # chat's creator, and it is always None on Otto's and tool rows.
    author_user_id: str | None = None

    @staticmethod
    def from_db(prisma_message: PrismaChatMessage) -> "ChatMessage":
        """Convert a Prisma ChatMessage to a Pydantic ChatMessage."""
        return ChatMessage(
            id=prisma_message.id,
            role=prisma_message.role,
            content=prisma_message.content,
            name=prisma_message.name,
            tool_call_id=prisma_message.toolCallId,
            refusal=prisma_message.refusal,
            tool_calls=_parse_json_field(prisma_message.toolCalls),
            function_call=_parse_json_field(prisma_message.functionCall),
            sequence=prisma_message.sequence,
            duration_ms=prisma_message.durationMs,
            created_at=prisma_message.createdAt,
            session_id=prisma_message.sessionId,
            metadata=_parse_json_field(prisma_message.metadata),
            model=prisma_message.model,
            # DB column is a plain string; the values are always ones we wrote
            # (this PR owns the column) and Pydantic re-validates on construct.
            routing_source=cast("RoutingSource | None", prisma_message.routingSource),
            llm_auth_provider=cast(
                "CopilotLlmAuthProvider | None", prisma_message.llmAuthProvider
            ),
            llm_credential_id=prisma_message.llmCredentialId,
            trace_id=prisma_message.traceId,
            author_user_id=prisma_message.authorUserId,
        )


def is_message_duplicate(
    messages: list[ChatMessage],
    role: str,
    content: str,
) -> bool:
    """Check whether *content* is already present in the current pending turn.

    Only inspects trailing messages that share the given *role* (i.e. the
    current turn). This ensures legitimately repeated messages across different
    turns are not suppressed, while same-turn duplicates from stale cache are
    still caught.
    """
    for m in reversed(messages):
        if m.role == role:
            if m.content == content:
                return True
        else:
            break
    return False


async def clear_pending_question(session: "ChatSession") -> None:
    """Resolve the session's Home "Needs You" question — the user replied.

    Answering in chat is the only resolution path, so this runs on every
    user-role turn. Best-effort: a stale row on Home is not worth failing a
    turn the user is waiting on.

    Caveat: callers gate this on ``is_user_message`` only, which marks a
    turn's *role* (user vs assistant), not its *origin*. A programmatically
    injected user-role turn — a re-delegation via ``delegate_to_expert``, a
    ``run_sub_session`` follow-up, or an ``AutoPilotBlock`` run — also
    clears the pending question even though the human never actually saw
    or answered it. There is currently no discriminator available at this
    call site (or its callers) to tell a human reply apart from an
    injected one; fixing that would require plumbing a new signal through
    the queue/executor layer.
    """
    if session.metadata.pending_question is None:
        return
    session.metadata.pending_question = None
    try:
        await chat_db().clear_session_pending_question(
            session.session_id, session.user_id
        )
    except Exception as e:
        logger.warning(
            f"Could not clear pending question for {session.session_id}: {e}"
        )


def maybe_append_user_message(
    session: "ChatSession",
    message: str | None,
    is_user_message: bool,
    metadata: dict[str, Any] | None = None,
) -> bool:
    """Append a user/assistant message to the session if not already present.

    The route handler already persists the user message before enqueueing,
    so we check trailing same-role messages to avoid re-appending when the
    session cache is slightly stale. A row the server hid (a kickoff) is
    written once, so one already stored is never appended again: not after a
    failed turn's error row, nor once its text was prefixed with context.

    Returns True if the message was appended, False if skipped.
    """
    if not message:
        return False
    role = "user" if is_user_message else "assistant"
    if is_message_duplicate(session.messages, role, message):
        return False
    if _holds_hidden_row(session.messages, role, metadata):
        return False
    session.messages.append(
        ChatMessage(role=role, content=message, metadata=metadata or None)
    )
    return True


def _holds_hidden_row(
    messages: list[ChatMessage], role: str, metadata: dict[str, Any] | None
) -> bool:
    """Whether *metadata* marks a hidden row whose kind *messages* already
    hold as a hidden row of *role*."""
    if metadata is None or not is_hidden_chat_message(metadata):
        return False
    kind = metadata.get("kind")
    return kind is not None and any(
        stored.role == role
        and is_hidden_chat_message(stored.metadata)
        and (stored.metadata or {}).get("kind") == kind
        for stored in messages
    )


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    # Cache breakdown (Anthropic-specific; zero for non-Anthropic models)
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0


class ChatSessionInfo(BaseModel):
    session_id: str
    user_id: str
    title: str | None = None
    usage: list[Usage]
    credentials: dict[str, dict] = {}  # Map of provider -> credential metadata
    started_at: datetime
    updated_at: datetime
    successful_agent_runs: dict[str, int] = {}
    successful_agent_schedules: dict[str, int] = {}
    metadata: ChatSessionMetadata = ChatSessionMetadata()
    # Session lifecycle: "idle" | "queued" | "running" (see CHAT_STATUS_*).
    chat_status: str = "idle"
    # Org/team tenancy anchor for the whole session: agent runs, block
    # executions, and sub-sessions launched from this chat attribute to
    # THIS org/team, not the user's default org at tool-call time.
    organization_id: str | None = None
    team_id: str | None = None
    # Whether the user has pinned this session to the top of the sidebar.
    is_pinned: bool = False
    # Hired expert this session is scoped to; None = plain Otto session.
    expert_id: str | None = None
    # Set when that expert was reset: the chat is kept but closed.
    archived_at: datetime | None = None
    # Several people talk in this chat; see ChatSessionParticipant.
    is_multiplayer: bool = False

    @property
    def dry_run(self) -> bool:
        """Convenience accessor for ``metadata.dry_run``."""
        return self.metadata.dry_run

    @property
    def box_expert_id(self) -> str | None:
        """The expert whose own lasting computer this chat runs on. None for a
        plain chat, and for one with a team's expert: that gets a box of its own,
        so nothing one member did on it is there for another."""
        return None if self.metadata.team_expert else self.expert_id

    @property
    def box_teams_expert_id(self) -> str | None:
        """The team's expert this chat's own computer is made for."""
        return self.expert_id if self.metadata.team_expert else None

    def is_on_someone_elses_computer(self, user_id: str | None) -> bool:
        """Whether this chat works on a computer that *user_id* may not use: it is
        for the person who started the chat, whoever else is in it."""
        return (
            self.metadata.execution_target.kind == "local" and user_id != self.user_id
        )

    @property
    def has_private_memory(self) -> bool:
        """Whether the chat reads its person's memory, or their expert's, and is
        learned from. Not one that others read too, nor one with a team's expert:
        what it knew would reach every member."""
        return not self.is_multiplayer and not self.metadata.team_expert

    @property
    def company_organization_id(self) -> str | None:
        """The organization whose text about itself the chat starts with
        (``company_context.py``). None for a chat a workflow opened, whose
        answer can leave the organization."""
        return None if self.metadata.for_workflow else self.organization_id

    @classmethod
    def from_db(cls, prisma_session: PrismaChatSession) -> Self:
        """Convert Prisma ChatSession to Pydantic ChatSession."""
        # Parse JSON fields from Prisma
        credentials = _parse_json_field(prisma_session.credentials, default={})
        successful_agent_runs = _parse_json_field(
            prisma_session.successfulAgentRuns, default={}
        )
        successful_agent_schedules = _parse_json_field(
            prisma_session.successfulAgentSchedules, default={}
        )

        # Parse typed metadata from the JSON column.
        raw_metadata = _parse_json_field(prisma_session.metadata, default={})
        metadata = ChatSessionMetadata.model_validate(raw_metadata)

        # Calculate usage from token counts.
        # NOTE: Per-turn cache_read_tokens / cache_creation_tokens breakdown
        # is lost after persistence — the DB only stores aggregate prompt and
        # completion totals. This is a known limitation.
        usage = []
        if prisma_session.totalPromptTokens or prisma_session.totalCompletionTokens:
            usage.append(
                Usage(
                    prompt_tokens=prisma_session.totalPromptTokens or 0,
                    completion_tokens=prisma_session.totalCompletionTokens or 0,
                    total_tokens=(prisma_session.totalPromptTokens or 0)
                    + (prisma_session.totalCompletionTokens or 0),
                )
            )

        return cls(
            session_id=prisma_session.id,
            user_id=prisma_session.userId,
            title=prisma_session.title,
            usage=usage,
            credentials=credentials,
            started_at=prisma_session.createdAt,
            updated_at=prisma_session.updatedAt,
            successful_agent_runs=successful_agent_runs,
            successful_agent_schedules=successful_agent_schedules,
            metadata=metadata,
            chat_status=prisma_session.chatStatus,
            organization_id=prisma_session.organizationId,
            team_id=prisma_session.teamId,
            is_pinned=prisma_session.isPinned,
            expert_id=prisma_session.expertId,
            archived_at=prisma_session.archivedAt,
            is_multiplayer=prisma_session.isMultiplayer,
        )


class ChatSessionGroup(BaseModel):
    """One expert's sessions as the sidebar lists them; Otto's own when
    ``expert_id`` is None. ``sessions`` holds only the newest few, while
    ``total`` counts all of them."""

    expert_id: str | None = None
    total: int
    sessions: list[ChatSessionInfo]


class ChatSession(ChatSessionInfo):
    messages: list[ChatMessage]
    # In-flight tool-call names for the CURRENT turn.  Not persisted to
    # DB and not serialised on the wire — ``PrivateAttr`` keeps this a
    # process-local scratch buffer that's invisible to ``model_dump`` /
    # ``model_dump_json`` / the redis cache path.  Populated by the
    # baseline tool executor the moment a tool is dispatched so in-turn
    # guards (e.g. ``require_guide_read``) can see the call before it
    # lands in ``messages`` at turn-end.  Cleared when the turn
    # completes.
    _inflight_tool_calls: set[str] = PrivateAttr(default_factory=set)

    # Optional argument capture for in-flight tool calls.  Some guards
    # (e.g. ``require_guide_read``) discriminate by argument as well as
    # by name — for ``read_skill(name="agent_building_guide")`` we need
    # to know the *name* arg, not just that ``read_skill`` was called.
    # Populated alongside the name set by
    # :meth:`announce_inflight_tool_call`; mapping from tool name to a
    # list of argument dicts (one entry per dispatched call).
    _inflight_tool_call_args: dict[str, list[dict]] = PrivateAttr(default_factory=dict)

    guide_in_system_prompt: bool = Field(default=False, exclude=True)
    """Per-turn runtime flag: True when this turn's system prompt includes the
    agent-building guide (builder-bound session, or a building session detected
    from a prior-turn guide read / mode switch). Set by the SDK service at turn
    start after the system prompt is assembled; never persisted — recomputed
    every turn. The guide gate and ``get_agent_building_guide`` consult it to
    skip redundant guide round-trips."""

    sdk_turn_active: bool = Field(default=False, exclude=True)
    """Per-turn runtime flag: True while the SDK service is running this
    turn (set at turn start, never persisted). Lets shared tools branch on
    the execution path — e.g. enter_agent_building_mode restarts in-turn on
    SDK but degrades gracefully on the baseline path."""

    building_mode_requested: bool = Field(default=False, exclude=True)
    """Per-turn runtime flag set by ``enter_agent_building_mode``: asks the
    SDK service to restart the in-flight attempt with the agent-building
    guide in the system prompt. Cleared by the restart handler; never
    persisted — the durable mode signal is the tool call in message
    history."""

    external_caller: bool = Field(default=False, exclude=True)
    """Runtime flag: True when an External API client calls one tool directly
    (the v2 MCP server). Each such call gets a fresh session with no history,
    so the checks that look for an earlier call in this session (the
    agent-building guide, the library search before creating an agent) could
    never pass; the client is offered those same tools and decides itself
    when to call them. Never persisted."""

    external_team_id_restriction: str | None = Field(default=None, exclude=True)
    """Runtime: the team of the chat's organization an External API
    credential behind an external call is restricted to, whose rows alone it
    reaches (`api.external.v2.tenancy.reaches`); None for any other caller.
    Never persisted."""

    external_permissions: frozenset[APIKeyPermission] = Field(
        default=frozenset(), exclude=True
    )
    """Runtime: the permissions of the External API credential behind an
    external call, for a tool whose effects reach past the permissions it is
    exposed with. Never persisted."""

    @classmethod
    def new(
        cls,
        user_id: str,
        *,
        dry_run: bool,
        session_id: str | None = None,
        builder_graph_id: str | None = None,
        source_platform: str | None = None,
        origin: ChatSessionOrigin = "interactive",
        organization_id: str | None = None,
        team_id: str | None = None,
        execution_target: ExecutionTargetMetadata | None = None,
        llm_auth_provider: CopilotLlmAuthProvider = "platform",
        llm_credential_id: str | None = None,
        llm_endpoint_id: str | None = None,
        llm_endpoint_model: str | None = None,
        expert_id: str | None = None,
        delegated_by_expert_id: str | None = None,
        delegated_by_session_id: str | None = None,
        handed_off_from_expert_id: str | None = None,
        autopilot_mode: AutopilotMode | None = None,
        text_only_result: bool = False,
        for_workflow: bool = False,
    ) -> Self:
        return cls(
            session_id=session_id or str(uuid.uuid4()),
            user_id=user_id,
            title=None,
            messages=[],
            usage=[],
            credentials={},
            started_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
            metadata=ChatSessionMetadata(
                dry_run=dry_run,
                builder_graph_id=builder_graph_id,
                source_platform=source_platform,
                execution_target=execution_target or CloudExecutionTargetMetadata(),
                origin=origin,
                llm_auth_provider=llm_auth_provider,
                llm_credential_id=llm_credential_id,
                llm_endpoint_id=llm_endpoint_id,
                llm_endpoint_model=llm_endpoint_model,
                delegated_by_expert_id=delegated_by_expert_id,
                delegated_by_session_id=delegated_by_session_id,
                handed_off_from_expert_id=handed_off_from_expert_id,
                autopilot_mode=autopilot_mode,
                text_only_result=text_only_result,
                for_workflow=for_workflow,
            ),
            organization_id=organization_id,
            team_id=team_id,
            expert_id=expert_id,
        )

    @classmethod
    def from_db(cls, prisma_session: PrismaChatSession) -> Self:
        """Convert Prisma ChatSession to Pydantic ChatSession."""
        if prisma_session.Messages is None:
            raise ValueError(
                f"Prisma session {prisma_session.id} is missing Messages relation"
            )

        return cls(
            **ChatSessionInfo.from_db(prisma_session).model_dump(),
            messages=[ChatMessage.from_db(m) for m in prisma_session.Messages],
        )

    def announce_inflight_tool_call(
        self, tool_name: str, arguments: Any = None
    ) -> None:
        """Record that *tool_name* is being dispatched in the current turn.

        Called by :meth:`BaseTool.execute` — the one path both engines take —
        after its gates and **before** the tool actually runs (the
        announcement is about dispatch, not success).  If the
        tool raises, the name stays in the buffer for the rest of the
        turn — that matches the guide-read gate's contract ("was the tool
        called?") but means any future gate wanting *successful*
        dispatches would need its own tracking.

        Lets in-turn guards (see
        ``copilot/tools/helpers.py::require_guide_read``) see a tool
        call the moment it's issued, instead of waiting for the
        ``session.messages`` flush at turn end — fixing a loop where a
        second tool in the same turn re-fires a guard despite the
        guarding tool having already been called (seen on Kimi K2.6 in
        particular because its aggressive tool-call chaining exercises
        this path much more than Sonnet does).  The buffer is cleared by
        :meth:`clear_inflight_tool_calls` at turn end.

        *arguments* — optional dict snapshot of the call args.  Only
        recorded when it's a mapping; non-dict shapes (lists, scalars,
        the JSON-bare-string case) are dropped silently so argument-
        discriminating guards never see a value they'd then crash on
        with ``.get(...)``.  Guards look these up via
        :meth:`get_inflight_tool_call_args`; gates that only care
        about tool names ignore the dict.
        """
        self._inflight_tool_calls.add(tool_name)
        if isinstance(arguments, dict):
            self._inflight_tool_call_args.setdefault(tool_name, []).append(arguments)

    def clear_inflight_tool_calls(self) -> None:
        """Reset the in-flight tool-call announcement buffer."""
        self._inflight_tool_calls.clear()
        self._inflight_tool_call_args.clear()

    def get_inflight_tool_call_args(self, tool_name: str) -> list[dict]:
        """Return arg snapshots captured for *tool_name* in this turn.

        Returns an empty list when no in-flight call recorded args
        (anonymous-tool-name announcements with ``arguments=None``).
        """
        return list(self._inflight_tool_call_args.get(tool_name, ()))

    def has_tool_been_called(self, tool_name: str) -> bool:
        """True when *tool_name* has been called in this session.

        Checks the in-flight announcement buffer (for calls dispatched
        in the *current* turn but not yet flushed into ``messages``) and
        the durable ``messages`` history (for past turns + prior rounds
        within this turn whose writes already landed).  The durable
        scan is session-wide, not turn-scoped: a matching tool call
        anywhere in ``messages`` counts.  This matches the guide-read
        contract — once the guide has been read in the session, the
        agent doesn't need to re-read it for later create/edit/fix
        tools.
        """
        if tool_name in self._inflight_tool_calls:
            return True
        for msg in reversed(self.messages):
            if msg.role != "assistant" or not msg.tool_calls:
                continue
            for tc in msg.tool_calls:
                name = tc.get("function", {}).get("name") or tc.get("name")
                if name == tool_name:
                    return True
        return False

    def add_tool_call_to_current_turn(self, tool_call: dict) -> None:
        """Attach a tool_call to the current turn's assistant message.

        Searches backwards for the most recent assistant message (stopping at
        any user message boundary). If found, appends the tool_call to it.
        Otherwise creates a new assistant message with the tool_call.
        """
        for msg in reversed(self.messages):
            if msg.role == "user":
                break
            if msg.role == "assistant":
                if not msg.tool_calls:
                    msg.tool_calls = []
                msg.tool_calls.append(tool_call)
                msg.mark_tool_calls_pending_save()
                return

        self.messages.append(
            ChatMessage(role="assistant", content="", tool_calls=[tool_call])
        )

    def to_openai_messages(self) -> list[ChatCompletionMessageParam]:
        messages = []
        for message in self.messages:
            if message.role == "developer":
                m = ChatCompletionDeveloperMessageParam(
                    role="developer",
                    content=message.content or "",
                )
                if message.name:
                    m["name"] = message.name
                messages.append(m)
            elif message.role == "system":
                m = ChatCompletionSystemMessageParam(
                    role="system",
                    content=message.content or "",
                )
                if message.name:
                    m["name"] = message.name
                messages.append(m)
            elif message.role == "user":
                m = ChatCompletionUserMessageParam(
                    role="user",
                    content=message.content or "",
                )
                if message.name:
                    m["name"] = message.name
                messages.append(m)
            elif message.role == "assistant":
                m = ChatCompletionAssistantMessageParam(
                    role="assistant",
                    content=message.content or "",
                )
                if message.function_call:
                    m["function_call"] = FunctionCall(
                        arguments=message.function_call["arguments"],
                        name=message.function_call["name"],
                    )
                if message.refusal:
                    m["refusal"] = message.refusal
                if message.tool_calls:
                    t: list[ChatCompletionMessageToolCallParam] = []
                    for tool_call in message.tool_calls:
                        # Tool calls are stored with nested structure: {id, type, function: {name, arguments}}
                        function_data = tool_call.get("function", {})

                        # Skip tool calls that are missing required fields
                        if "id" not in tool_call or "name" not in function_data:
                            logger.warning(
                                f"Skipping invalid tool call: missing required fields. "
                                f"Got: {tool_call.keys()}, function keys: {function_data.keys()}"
                            )
                            continue

                        # Arguments are stored as a JSON string
                        arguments_str = function_data.get("arguments", "{}")

                        t.append(
                            ChatCompletionMessageToolCallParam(
                                id=tool_call["id"],
                                type="function",
                                function=Function(
                                    arguments=arguments_str,
                                    name=function_data["name"],
                                ),
                            )
                        )
                    m["tool_calls"] = t
                if message.name:
                    m["name"] = message.name
                messages.append(m)
            elif message.role == "tool":
                messages.append(
                    ChatCompletionToolMessageParam(
                        role="tool",
                        content=message.content or "",
                        tool_call_id=message.tool_call_id or "",
                    )
                )
            elif message.role == "function":
                messages.append(
                    ChatCompletionFunctionMessageParam(
                        role="function",
                        content=message.content,
                        name=message.name or "",
                    )
                )
        return self._merge_consecutive_assistant_messages(messages)

    @staticmethod
    def _merge_consecutive_assistant_messages(
        messages: list[ChatCompletionMessageParam],
    ) -> list[ChatCompletionMessageParam]:
        """Merge consecutive assistant messages into single messages.

        Long-running tool flows can create split assistant messages: one with
        text content and another with tool_calls. Anthropic's API requires
        tool_result blocks to reference a tool_use in the immediately preceding
        assistant message, so these splits cause 400 errors via OpenRouter.
        """
        if len(messages) < 2:
            return messages

        result: list[ChatCompletionMessageParam] = [messages[0]]
        for msg in messages[1:]:
            prev = result[-1]
            if prev.get("role") != "assistant" or msg.get("role") != "assistant":
                result.append(msg)
                continue

            prev = cast(ChatCompletionAssistantMessageParam, prev)
            curr = cast(ChatCompletionAssistantMessageParam, msg)

            curr_content = curr.get("content") or ""
            if curr_content:
                prev_content = prev.get("content") or ""
                prev["content"] = (
                    f"{prev_content}\n{curr_content}" if prev_content else curr_content
                )

            curr_tool_calls = curr.get("tool_calls")
            if curr_tool_calls:
                prev_tool_calls = prev.get("tool_calls")
                prev["tool_calls"] = (
                    list(prev_tool_calls) + list(curr_tool_calls)
                    if prev_tool_calls
                    else list(curr_tool_calls)
                )
        return result


def _parse_json_field(value: str | dict | list | None, default: Any = None) -> Any:
    """Parse a JSON field that may be stored as string or already parsed."""
    if value is None:
        return default
    if isinstance(value, str):
        return json.loads(value)
    return value


# ================ Chat cache + DB operations ================ #

# NOTE: Database calls are automatically routed through DatabaseManager if Prisma is not
#       connected directly.


async def cache_chat_session(session: ChatSession) -> None:
    """Cache a chat session in Redis (without persisting to the database)."""
    redis_key = _get_session_cache_key(session.session_id)
    async_redis = await get_redis_async()
    await async_redis.setex(redis_key, config.session_ttl, session.model_dump_json())


async def invalidate_session_cache(session_id: str) -> bool:
    """Invalidate a chat session from Redis cache.

    Used by background tasks to ensure fresh data is loaded on next access.
    This is best-effort - Redis failures are logged but don't fail the operation.
    Returns whether the cache entry was deleted.
    """
    try:
        redis_key = _get_session_cache_key(session_id)
        async_redis = await get_redis_async()
        await async_redis.delete(redis_key)
        return True
    except Exception as e:
        # Best-effort: log but don't fail - cache will expire naturally
        logger.warning(f"Failed to invalidate session cache for {session_id}: {e}")
        return False


async def get_chat_session(
    session_id: str,
    user_id: str | None = None,
    *,
    participants: bool = False,
) -> ChatSession | None:
    """Get a chat session by ID.

    Checks Redis cache first, falls back to database if not found.
    Caches database results back to Redis.

    Args:
        session_id: The session ID to fetch.
        user_id: If provided, validates that the session belongs to this user.
            If None, ownership is not validated (admin/system access).
        participants: Also return a multiplayer chat to anyone in it, not
            only to its creator.
    """
    # Try cache first
    try:
        session = await _get_session_from_cache(session_id)
        # A copy cached before people were added still says it is only its
        # creator's, so for anyone else that "no" is the database's to give,
        # and a turn (``participants``) takes the flag from the database too.
        if session and (
            user_id is None
            or await may_read_chat(session, user_id, participants=participants)
        ):
            if participants:
                await refresh_multiplayer(session)
            return session
        if session and not participants:
            return None
    except RedisError:
        logger.warning(f"Cache error for session {session_id}, trying database")
    except Exception as e:
        logger.warning(f"Unexpected cache error for session {session_id}: {e}")

    # Fall back to database. Hold the session lock while filling the cache so
    # a concurrent endpoint change cannot finish and then be overwritten by
    # this read's older copy.
    logger.debug(f"Session {session_id} not in cache, checking database")
    async with _get_session_lock(session_id) as locked:
        if locked:
            try:
                cached = await _get_session_from_cache(session_id)
            except Exception:
                cached = None
            if cached and (
                user_id is None
                or await may_read_chat(cached, user_id, participants=participants)
            ):
                if participants:
                    await refresh_multiplayer(cached)
                return cached
            if cached and not participants:
                return None

        session = await _get_session_from_db(session_id)

        if session is None:
            logger.warning(f"Session {session_id} not found in cache or database")
            return None

        if user_id is not None and not await may_read_chat(
            session, user_id, participants=participants
        ):
            return None

        if locked:
            try:
                await cache_chat_session(session)
                logger.info(f"Cached session {session_id} from database")
            except Exception as e:
                logger.warning(f"Failed to cache session {session_id}: {e}")
            else:
                session = await _settle_folders_after_cache_fill(session)

        return session


async def _settle_folders_after_cache_fill(session: ChatSession) -> ChatSession:
    """Make a cache fill from the database agree with a folder change that
    overlapped it.

    A folder change does not wait for the fill, so it can commit between the
    database read and the cache write. That change refreshes the cache only
    when an entry exists, so it would have skipped the cache and left this
    older list in it. The list is read again after the write: the change
    commits to the database before it looks at the cache, so if it missed the
    entry, the new list is already readable here. A list that differs is taken
    and the cache entry is dropped for the next read to fill. Only a Local PC
    chat has folders, so no other is read twice.
    """
    if session.metadata.execution_target.kind != "local":
        return session
    try:
        stored = await chat_db().get_chat_session_metadata(session.session_id)
    except Exception as e:
        logger.warning(
            f"Could not re-check folders after caching session {session.session_id}: {e}"
        )
        return session
    if stored is None or (
        stored.metadata.local_folders == session.metadata.local_folders
        and stored.metadata.last_folder_number == session.metadata.last_folder_number
    ):
        return session
    await invalidate_session_cache(session.session_id)
    return session.model_copy(
        update={
            "metadata": session.metadata.model_copy(
                update={
                    "local_folders": stored.metadata.local_folders,
                    "last_folder_number": stored.metadata.last_folder_number,
                }
            )
        }
    )


async def get_chat_session_metadata(
    session_id: str,
    user_id: str | None = None,
    *,
    participants: bool = False,
) -> ChatSessionInfo | None:
    """Get chat session metadata only (no messages).

    Goes directly to the DB by primary key — bypasses the Redis cache,
    which stores the full session and would deserialize the entire message
    history just to read ``user_id``. Use this for ownership/existence
    checks; use ``get_chat_session`` when the message history is actually
    needed. ``participants`` also returns a multiplayer chat to anyone in it.
    """
    session_meta = await chat_db().get_chat_session_metadata(session_id)
    if session_meta is None:
        return None
    if user_id is not None and not await may_read_chat(
        session_meta, user_id, participants=participants
    ):
        return None
    return session_meta


async def refresh_multiplayer(session: ChatSessionInfo) -> None:
    """Take ``is_multiplayer`` from the database. It is set once and never
    cleared, so a copy can only be wrong by being cached before people were
    added; a turn decides memory and its prompt on this flag."""
    if session.is_multiplayer:
        return
    row = await chat_db().get_chat_session_metadata(session.session_id)
    session.is_multiplayer = row is not None and row.is_multiplayer


async def may_read_chat(
    session: ChatSessionInfo, user_id: str, *, participants: bool
) -> bool:
    """Whether *user_id* may read *session*: its creator always, and, when
    the caller allows ``participants``, anyone in it if it is multiplayer.

    This is only the chat's own check. Callers still check the person's live
    access to the chat's org and team, which is what ends the access of
    someone who leaves the org while still listed in the chat.
    """
    if session.user_id == user_id:
        return True
    if participants and session.is_multiplayer:
        if await chat_participants_db().is_chat_participant(
            session.session_id, user_id
        ):
            return True
    logger.warning(
        f"Session {session.session_id} user id mismatch: {session.user_id} != {user_id}"
    )
    return False


async def _get_session_from_cache(session_id: str) -> ChatSession | None:
    """Get a chat session from Redis cache."""
    redis_key = _get_session_cache_key(session_id)
    async_redis = await get_redis_async()
    raw_session = await async_redis.get(redis_key)

    if raw_session is None:
        return None

    try:
        session = ChatSession.model_validate_json(raw_session)
        logger.info(
            f"Loading session {session_id} from cache: "
            f"message_count={len(session.messages)}, "
            f"roles={[m.role for m in session.messages]}"
        )
        return session
    except Exception as e:
        logger.error(f"Failed to deserialize session {session_id}: {e}", exc_info=True)
        raise RedisError(f"Corrupted session data for {session_id}") from e


# Each try for the lock waits up to two seconds (``_get_session_lock``).
_SAVE_WAIT_TRIES = 5
_SAVE_WAIT_SECONDS = 10


async def get_saved_chat_session(
    session_id: str, *, wait_for_save: bool = True
) -> ChatSession | None:
    """A chat as the database has it, after a save that is under way. The cache can
    hold rows whose save failed, and lacks those another pod is saving. Best effort:
    a save that outlasts its lock, or Redis being down, isn't waited for, and none is
    without *wait_for_save*. Whether the caller may read the chat is theirs to check.
    """
    started_at = monotonic()
    for _ in range(_SAVE_WAIT_TRIES if wait_for_save else 0):
        # Only waited for: a save must not wait for this read in turn.
        async with _get_session_lock(session_id) as locked:
            if locked is not False:
                break
        # One try can take minutes on a Redis that is connected and doesn't answer.
        # It isn't cancelled: a Redis call can swallow that.
        if monotonic() - started_at >= _SAVE_WAIT_SECONDS:
            break
    return await _get_session_from_db(session_id)


async def _get_session_from_db(session_id: str) -> ChatSession | None:
    """Get a chat session from the database, capped at MAX_LOADED_CHAT_MESSAGES.

    Goes through the paginated loader (with ``limit=MAX_LOADED_CHAT_MESSAGES``,
    no cursor) so the LLM-context path inherits the same tool-pair boundary
    expansion and visibility guarantees the UI scroll-back path uses. The
    cap-hit log surfaces here (the LLM-context use case) rather than inside the
    generic paginated function.
    """
    # Local import to avoid the model→db→model cycle.
    from .db import MAX_LOADED_CHAT_MESSAGES

    page = await chat_db().get_chat_messages_paginated(
        session_id, limit=MAX_LOADED_CHAT_MESSAGES
    )
    if page is None:
        return None

    if page.has_more:
        logger.warning(
            "Session %s loaded with capped messages (%d) — older history "
            "must come from transcript checkpoint or context will be lost",
            session_id,
            MAX_LOADED_CHAT_MESSAGES,
        )

    session = ChatSession(
        **page.session.model_dump(),
        messages=page.messages,
    )

    logger.info(
        f"Loaded session {session_id} from DB: "
        f"has_messages={bool(session.messages)}, "
        f"message_count={len(session.messages)}, "
        f"roles={[m.role for m in session.messages]}"
    )

    return session


async def upsert_chat_session(
    session: ChatSession,
    *,
    persist_tenancy: bool = False,
) -> ChatSession:
    """Update a chat session in both cache and database.

    Uses session-level locking to prevent race conditions when concurrent
    operations (e.g., background title update and main stream handler)
    attempt to upsert the same session simultaneously.

    Creates a chat it has never saved. One deleted since its messages were
    loaded stays deleted, and *session* comes back unsaved: its reply was told
    to stop before the delete, and is only cleaning up.

    Raises:
        ChatDeletedError: If the chat was deleted and *persist_tenancy* is set:
            the turn asking for a new scope has no chat to run in.
        DatabaseError: If the database write fails. Ordinary upserts still update
            the cache as a best-effort optimization. Tenancy-changing upserts
            evict instead, so an uncommitted scope cannot become authoritative,
            and so does a write refused because the user's access to the
            chat's workspace is gone: its rows never landed, and a cached copy
            would show them, and save them again with a later turn.
        RedisError: If the cache write fails (after successful DB write).
    """
    async with _get_session_lock(session.session_id) as _:
        # Always query DB for existing message count to ensure consistency
        existing_message_count = await chat_db().get_next_sequence(session.session_id)

        db_error: Exception | None = None

        # Save to database (primary storage)
        try:
            await _save_session_to_db(
                session,
                existing_message_count,
                skip_existence_check=existing_message_count > 0,
                persist_tenancy=persist_tenancy,
            )
        except ChatDeletedError:
            logger.warning(f"Not saving session {session.session_id}: it was deleted")
            await _evict_unsaved_session(session.session_id)
            if persist_tenancy:
                raise
            return session
        except Exception as e:
            logger.error(
                f"Failed to save session {session.session_id} to database: {e}"
            )
            db_error = e

        refused = isinstance(db_error, LiveResourceAccessRevoked)
        if db_error is not None and (persist_tenancy or refused):
            await _evict_unsaved_session(session.session_id)
            raise DatabaseError(
                f"Failed to persist chat session {session.session_id} to database"
            ) from db_error

        # Ordinary upserts keep best-effort cache-on-DB-error behavior;
        # tenancy changes and refused writes return above after eviction.
        # Title and pin state are mutated outside this lock. Connection route
        # updates use this same lock, but a route update that completed before
        # this upsert acquired it may still be newer than this turn's in-memory
        # session. Prefer those cached fields so the stale turn cannot revert
        # a rename, pin, or connection switch.
        try:
            existing_cached = await _get_session_from_cache(session.session_id)
            cache_it = True
            if existing_cached:
                updates: dict[str, Any] = {"is_pinned": existing_cached.is_pinned}
                if existing_cached.title:
                    updates["title"] = existing_cached.title
                # The route decides who pays for the next turn. A long turn
                # finishing after the user switched connection would otherwise
                # put the old one back in Redis while the database holds the
                # new one, and bill the next turn to the connection they just
                # left. The approval mode is changed the same way mid-turn, and
                # a stale one would run the next turn under the mode the user
                # just left. An onboarding interview's stage, ending arm and
                # agreed first task are recorded outside this turn's copy the
                # same way, and a stale stage would reopen an interview that
                # closed. Only these keys are taken from the cache; the rest
                # of this session's metadata is this turn's own.
                cached_meta = existing_cached.metadata
                from_cache = {
                    "llm_auth_provider": cached_meta.llm_auth_provider,
                    "llm_credential_id": cached_meta.llm_credential_id,
                    "llm_endpoint_id": cached_meta.llm_endpoint_id,
                    "llm_endpoint_model": cached_meta.llm_endpoint_model,
                    "autopilot_mode": cached_meta.autopilot_mode,
                    "local_folders": cached_meta.local_folders,
                    "last_folder_number": cached_meta.last_folder_number,
                    "autopilot_mode_before": cached_meta.autopilot_mode_before,
                    "onboarding_interview_stage": (
                        cached_meta.onboarding_interview_stage
                    ),
                    "onboarding_interview_ending": (
                        cached_meta.onboarding_interview_ending
                    ),
                    "onboarding_interview_first_task": (
                        cached_meta.onboarding_interview_first_task
                    ),
                }
                merged = session.metadata.model_copy(update=from_cache)
                if merged != session.metadata:
                    updates["metadata"] = merged
                session = session.model_copy(update=updates)
            else:
                # With no cached copy the database holds the mode and the
                # interview stage, which this upsert never writes, so they
                # cannot be stale there.
                stored = await _with_stored_mutable_metadata(session)
                # Without them this turn's copy could be stale, so leave the
                # cache empty and let the next read go to the database.
                cache_it = stored is not None
                session = stored or session
            if cache_it:
                await cache_chat_session(session)
        except Exception as e:
            # If DB succeeded but cache failed, raise cache error
            if db_error is None:
                raise RedisError(
                    f"Failed to persist chat session {session.session_id} to Redis: {e}"
                ) from e
            # If both failed, log cache error but raise DB error (more critical)
            logger.warning(
                f"Cache write also failed for session {session.session_id}: {e}"
            )

        # Propagate DB error after attempting cache (prevents data loss)
        if db_error is not None:
            raise DatabaseError(
                f"Failed to persist chat session {session.session_id} to database"
            ) from db_error

        return session


class ChatSessionSaveFields(BaseModel):
    """The session columns every save rewrites from its copy of the session."""

    credentials: dict[str, Any]
    successful_agent_runs: dict[str, Any]
    successful_agent_schedules: dict[str, Any]
    total_prompt_tokens: int
    total_completion_tokens: int


async def _evict_unsaved_session(session_id: str) -> None:
    """Drop the cached copy of a chat whose save went nowhere, in a bounded time."""
    try:
        await asyncio.wait_for(
            invalidate_session_cache(session_id),
            timeout=_TENANCY_FAILURE_CACHE_EVICTION_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        logger.warning(
            "Timed out evicting cache for %s after a save that was refused, failed "
            "to change its tenancy or found it deleted",
            session_id,
        )


class ChatDeletedError(Exception):
    """The chat was saved before and is gone: a save must not bring it back."""


async def _save_session_to_db(
    session: ChatSession,
    existing_message_count: int,
    *,
    skip_existence_check: bool = False,
    persist_tenancy: bool = False,
) -> None:
    """Save or update a chat session in the database.

    Args:
        skip_existence_check: When True, skip the ``get_chat_session`` query
            and assume the session row already exists.  Saves one DB round trip
            for incremental saves during streaming.
    """
    db = chat_db()

    if not skip_existence_check:
        # Existence check only — use the metadata-only fetch, no need to
        # eager-load any messages here.
        existing = await db.get_chat_session_metadata(session.session_id)

        if not existing:
            # Only a save gives a message its sequence, and this read finds a
            # chat by its id alone, or raises.
            if any(msg.sequence is not None for msg in session.messages):
                raise ChatDeletedError(session.session_id)
            # Create new session
            persisted = await db.create_chat_session(
                session_id=session.session_id,
                user_id=session.user_id,
                organization_id=session.organization_id,
                team_id=session.team_id,
                metadata=session.metadata,
                expert_id=session.expert_id,
            )
            session.organization_id = persisted.organization_id
            session.team_id = persisted.team_id
            existing_message_count = 0

    fields = ChatSessionSaveFields(
        credentials=session.credentials,
        successful_agent_runs=session.successful_agent_runs,
        successful_agent_schedules=session.successful_agent_schedules,
        total_prompt_tokens=sum(u.prompt_tokens for u in session.usage),
        total_completion_tokens=sum(u.completion_tokens for u in session.usage),
    )

    # Identify unsaved messages.  Two cases:
    #
    # - No message saved (existing_message_count == 0): persist every message,
    #   also one that carries a sequence, whose row is gone from a chat that is
    #   still there. A chat whose own row is gone too was deleted (above).
    # - Existing session: filter by ``sequence is None``.  Slicing by
    #   ``session.messages[existing_message_count:]`` is incorrect for windowed
    #   loads (cap of MAX_LOADED_CHAT_MESSAGES) — a session with 1500 saved
    #   messages comes back with 1000 entries, and that slice would silently
    #   drop every newly-appended message.
    if existing_message_count == 0:
        new_messages = list(session.messages)
    else:
        new_messages = [m for m in session.messages if m.sequence is None]

    # New rows carry the session's fields into their own transaction, here or
    # over the database manager's RPC: one write, so a save refused once the
    # user's access is gone (`backend.data.acting_for`) leaves the fields as
    # they were too, not updated ahead of rows that never land. A scope change
    # keeps its own update: the fields the rows carry don't include it.
    rows_carry_fields = bool(new_messages) and not persist_tenancy
    if not rows_carry_fields:
        update_kwargs: dict[str, Any] = {
            "session_id": session.session_id,
            **fields.model_dump(),
        }
        if persist_tenancy:
            update_kwargs.update(
                organization_id=session.organization_id,
                team_id=session.team_id,
                update_tenancy=True,
            )
        await db.update_chat_session(**update_kwargs)

    if new_messages:
        # Every row is sent with an id, so the batch is keyed: a resend of
        # the call after a lost answer finds the rows its first send saved
        # (`add_chat_messages_batch`). A message without one gets one minted
        # for this save only, not kept on the message: a message object can
        # be saved again, into this chat after a failed save or into another
        # chat, and a kept id would be refused there as a second submit.
        row_ids = [msg.id or str(uuid.uuid4()) for msg in new_messages]
        messages_data = []
        for msg, row_id in zip(new_messages, row_ids):
            messages_data.append(
                {
                    # When the caller supplies the id (frontend-provided
                    # per-click UUID) it becomes the Prisma row's PK and a
                    # duplicate POST raises ``UniqueViolationError`` we
                    # catch as the dedup signal.
                    "id": row_id,
                    "role": msg.role,
                    "content": msg.content,
                    "name": msg.name,
                    "tool_call_id": msg.tool_call_id,
                    "refusal": msg.refusal,
                    "tool_calls": msg.tool_calls,
                    "function_call": msg.function_call,
                    "model": msg.model,
                    "routing_source": msg.routing_source,
                    "llm_auth_provider": msg.llm_auth_provider,
                    "llm_credential_id": msg.llm_credential_id,
                    "trace_id": msg.trace_id,
                    "metadata": msg.metadata,
                    "author_user_id": msg.author_user_id,
                }
            )
        logger.info(
            f"Saving {len(new_messages)} new messages to DB for session {session.session_id}: "
            f"roles={[m['role'] for m in messages_data]}, "
            f"start_sequence={existing_message_count}"
        )
        # Use the offset actually used for the insert when back-filling
        # sequences — the batch helper retries from ``get_next_sequence`` on a
        # unique-constraint collision, so the original ``existing_message_count``
        # may be stale by the time the rows actually land.  Back-filling with
        # the stale value would desync in-memory ``ChatMessage.sequence`` from
        # the DB, breaking later ``update_message_content_by_sequence`` calls.
        actual_start = await db.add_chat_messages_batch(
            session_id=session.session_id,
            messages=messages_data,
            start_sequence=existing_message_count,
            session_fields=fields if rows_carry_fields else None,
        )
        for i, msg in enumerate(new_messages):
            msg.sequence = actual_start + i
            msg.tool_calls_pending_save = False
            msg.stamps_pending_save = False

    # Back-fill tool_calls onto rows that were flushed before their
    # tool_use blocks arrived (see ChatMessage.tool_calls_pending_save).
    # Save-ordering invariant: this only repairs the row if a save runs
    # AFTER the tool_use blocks arrive. That is guaranteed by the end-of-turn
    # save (every turn ends with save_chat_session, including the error paths
    # that append an error marker) — mid-turn flushes merely narrow the
    # window. On failure the flag stays set so any later save retries.
    pending = [
        m
        for m in session.messages
        if m.tool_calls_pending_save and m.sequence is not None
    ]

    # Same repair for stamps: rows flushed mid-turn got their sequence
    # before end-of-turn stamping ran (see ChatMessage.stamps_pending_save).
    pending_stamps = [
        m for m in session.messages if m.stamps_pending_save and m.sequence is not None
    ]

    async def _backfill_stamps(msg: ChatMessage) -> None:
        assert msg.sequence is not None
        try:
            updated = await db.update_chat_message_stamps(
                session_id=session.session_id,
                sequence=msg.sequence,
                model=msg.model,
                routing_source=msg.routing_source,
                llm_auth_provider=msg.llm_auth_provider,
                llm_credential_id=msg.llm_credential_id,
                trace_id=msg.trace_id,
                add_metadata=msg.metadata_to_add,
            )
        except LiveResourceAccessRevoked:
            # Checked in its own call (`SCOPED_WRITES`), as the rows were.
            logger.info(
                f"Back-fill of stamps for session {session.session_id} seq "
                f"{msg.sequence} refused: access to its workspace ended"
            )
            return
        except Exception as e:
            logger.error(
                f"Failed to back-fill stamps for session "
                f"{session.session_id} seq {msg.sequence}: {e}"
            )
            return
        if updated:
            msg.stamps_pending_save = False
            msg.metadata_to_add = None

    async def _backfill(msg: ChatMessage) -> None:
        assert msg.sequence is not None  # narrowed by the filter above
        try:
            updated = await db.update_chat_message_tool_calls(
                session_id=session.session_id,
                sequence=msg.sequence,
                tool_calls=msg.tool_calls or [],
            )
        except LiveResourceAccessRevoked:
            logger.info(
                f"Back-fill of tool_calls for session {session.session_id} seq "
                f"{msg.sequence} refused: access to its workspace ended"
            )
            return
        except Exception as e:
            logger.error(
                f"Failed to back-fill tool_calls for session "
                f"{session.session_id} seq {msg.sequence}: {e}"
            )
            return

        if updated:
            msg.tool_calls_pending_save = False
        else:
            logger.warning(
                f"Failed to back-fill tool_calls for session "
                f"{session.session_id} seq {msg.sequence} (row not found)"
            )

    # One concurrent pass for both repairs — a mid-turn-flushed assistant
    # row with tools commonly needs BOTH back-fills; success/failure flags
    # stay independent per mechanism.
    if pending or pending_stamps:
        await asyncio.gather(
            *(_backfill(m) for m in pending),
            *(_backfill_stamps(m) for m in pending_stamps),
        )


async def append_and_save_message(
    session_id: str, message: ChatMessage, *, dedupe_content: bool = True
) -> ChatSession | None:
    """Atomically append a message to a session and persist it.

    Returns the updated session, or None if the message was detected as a
    duplicate (idempotency guard). Callers must check for None and skip any
    downstream work (e.g. enqueuing a new LLM turn) when a duplicate is detected.

    ``dedupe_content=False`` skips the trailing same-content collapse (layer 2
    below) for a message that is the same text every time it is sent, such as
    a continuation note; that caller has to rule out double sends itself. The
    id check (layer 1) still applies.

    Uses _get_session_lock (Redis NX) to serialise concurrent writers across replicas.
    The idempotency check below provides a last-resort guard when the lock degrades.
    """
    async with _get_session_lock(session_id) as lock_acquired:
        # When the lock degraded (Redis down or 2s timeout), bypass cache for
        # the idempotency check. Stale cache could let two concurrent writers
        # both see the old state, pass the check, and write the same message.
        if lock_acquired:
            session = await get_chat_session(session_id)
        else:
            session = await _get_session_from_db(session_id)
        if session is None:
            raise ValueError(f"Session {session_id} not found")

        # Idempotency layer 1: caller-supplied id collision.  The frontend
        # sends a per-click UUID as ``message.id``; AI SDK / network / RMQ
        # retransmits of the *same* logical send carry the same id.  Catch
        # the dup before the DB round-trip when we already see it cached
        # in-memory.  The DB INSERT below is the authoritative atomic
        # check (PK uniqueness on ``ChatMessage.id``) — this is just the
        # fast path.
        if message.id is not None and any(
            existing.id == message.id for existing in session.messages
        ):
            return None  # duplicate — caller should skip enqueue

        # Idempotency layer 2: trailing same-role-and-content collapse.
        # Catches retransmits from older clients that don't supply
        # ``message.id``, plus mid-turn re-sends of identical text from
        # the same role.  Uses is_message_duplicate which checks all
        # consecutive trailing messages of the same role, not just [-1].
        #
        # Legit same-text messages across turns are distinguished by the
        # intervening assistant reply: if the user said "yes", got a
        # response, and says "yes" again, ``messages[-1]`` is the
        # assistant reply, so the role check fails and the second
        # message goes through normally.
        #
        # Edge case: if a turn dies without writing any assistant
        # message, the user's next send of the same text is blocked here
        # permanently.  The fix is to ensure failed turns always write
        # an error/timeout assistant message so the session always ends
        # on an assistant turn.
        if (
            dedupe_content
            and message.content is not None
            and is_message_duplicate(session.messages, message.role, message.content)
        ):
            return None  # duplicate — caller should skip enqueue

        held_next_sequence = _next_sequence_held(session.messages)
        session.messages.append(message)
        existing_message_count = (
            held_next_sequence
            if held_next_sequence is not None
            else await chat_db().get_next_sequence(session_id)
        )

        try:
            # A session with messages has its row (they reference it), so an
            # existence check would only repeat the read the route just made.
            await _save_session_to_db(
                session,
                existing_message_count,
                skip_existence_check=existing_message_count > 0,
            )
        except Exception as e:
            # Any save failure rolls back the optimistic append so the
            # in-memory ``session.messages`` stays consistent with what's
            # persisted (the function-scoped session is fresh per call,
            # but the cache write below would otherwise persist the
            # phantom row).
            session.messages.pop()
            # PK collision is the dedup signal — caller short-circuits to
            # subscribe-only.  Other ``UniqueViolationError`` (e.g. a
            # ``(sessionId, sequence)`` race that exhausted the retry
            # loop in ``add_chat_messages_batch``) and unrelated
            # exceptions surface as ``DatabaseError``.
            if is_duplicate_chat_message_id_error(e):
                return None
            raise DatabaseError(
                f"Failed to persist message to session {session_id}"
            ) from e

        try:
            await cache_chat_session(session)
        except Exception as e:
            logger.warning(f"Cache write failed for session {session_id}: {e}")
            # Invalidate the stale entry so future reads fall back to DB,
            # preventing a retry from bypassing the idempotency check above.
            await invalidate_session_cache(session_id)

        return session


async def extend_saved_session(
    session_id: str, extend: Callable[[ChatSession], Awaitable[None]]
) -> None:
    """Save the messages *extend* appends to a chat, which it gets as saved.

    The read, *extend* and the save hold the chat's lock together: *extend*
    sees every save made before it, and none made meanwhile is lost from the
    cache. Without the lock nothing is saved: that could put old data back.
    """
    async with _get_session_lock(session_id) as lock_acquired:
        if not lock_acquired:
            logger.warning(f"Session {session_id} not extended: no lock")
            return
        session = await get_chat_session(session_id)
        if session is None:
            return
        saved = len(session.messages)
        await extend(session)
        if len(session.messages) == saved:
            return
        await _save_session_to_db(
            session,
            await chat_db().get_next_sequence(session_id),
            skip_existence_check=True,
        )
        try:
            await cache_chat_session(session)
        except Exception as e:
            logger.warning(f"Cache write failed for session {session_id}: {e}")
            await invalidate_session_cache(session_id)


def _next_sequence_held(messages: list[ChatMessage]) -> int | None:
    """The next message sequence, from a session read under its lock, when
    every message in it is saved (0 for a new chat); ``None`` asks the
    database instead, for a session holding a message not saved yet.

    Messages are never deleted on their own, so a session that was read can
    lag the database but never lead it. One that lags collides on
    ``(sessionId, sequence)``, and ``add_chat_messages_batch`` retries at the
    database's next sequence.
    """
    saved = [m.sequence for m in messages if m.sequence is not None]
    if len(saved) < len(messages):
        return None
    return max(saved, default=-1) + 1


OTHER_ENDPOINT_REFUSAL = (
    "That chat does not run on this chat's model endpoint, so sending there "
    "would take this chat's content to another model."
)


def leaves_endpoint(target: ChatSessionInfo, source: ChatSessionInfo) -> bool:
    """Whether text *source*'s model wrote would leave *source*'s LLM endpoint
    by being sent into *target*. A chat on no endpoint has none to leave."""
    return source.metadata.llm_endpoint_id is not None and is_on_another_endpoint(
        target, source
    )


def is_on_another_endpoint(thread: ChatSessionInfo, parent: ChatSessionInfo) -> bool:
    """Whether resuming *thread* from *parent* would leave *parent*'s endpoint.
    A team's expert is on the platform's model whichever chat asks."""
    if thread.metadata.team_expert:
        return False
    return (thread.metadata.llm_endpoint_id, thread.metadata.llm_endpoint_model) != (
        parent.metadata.llm_endpoint_id,
        parent.metadata.llm_endpoint_model,
    )


async def create_chat_session(
    user_id: str,
    *,
    dry_run: bool,
    session_id: str | None = None,
    builder_graph_id: str | None = None,
    organization_id: str | None = None,
    team_id: str | None = None,
    source_platform: str | None = None,
    execution_target: ExecutionTargetMetadata | None = None,
    origin: ChatSessionOrigin = "interactive",
    llm_auth_provider: CopilotLlmAuthProvider = "platform",
    llm_credential_id: str | None = None,
    llm_endpoint_id: str | None = None,
    llm_endpoint_model: str | None = None,
    expert_id: str | None = None,
    delegated_by_expert_id: str | None = None,
    delegated_by_session_id: str | None = None,
    handed_off_from_expert_id: str | None = None,
    autopilot_mode: AutopilotMode | None = None,
    inherited_autopilot_mode: AutopilotMode | None = None,
    text_only_result: bool = False,
    for_workflow: bool = False,
    team_routine_id: str | None = None,
    team_routine_connection_ids: Sequence[str] = (),
) -> ChatSession:
    """Create a new chat session and persist it.

    Args:
        user_id: The authenticated user ID.
        dry_run: When True, run_block and run_agent tool calls in this
            session are forced to use dry-run simulation mode.
        builder_graph_id: When set, locks the session to the given graph.
            The builder panel uses this to bind a chat to the currently-
            opened agent and to resume the same session on refresh.
        source_platform: External chat platform that originated the session.
        origin: Whether a human drives this session or an automation opened
            it. Machine callers (graph blocks, schedulers) must pass
            ``"automation"``; the team-staffing tools refuse those sessions.
        expert_id: Private expert this session is scoped to. Expert sessions are
            validated here and pinned to the owner's personal organization, and
            the database re-validates active ownership atomically with session
            persistence — the persisted attribution is authoritative.
        delegated_by_expert_id: Expert that delegated this session's work
            (None = plain Otto). Provenance only.
        delegated_by_session_id: Session that delegated this session's work.
            Doubles as the poll capability for cross-expert delegation.
        handed_off_from_expert_id: Expert that handed this work off for good,
            set only by ``handoff_to_expert``. Provenance only.
        autopilot_mode: The approval mode the chat starts on. An explicit
            value wins; otherwise an expert session starts on the expert's
            own default, and anything else on the platform default. Stored
            on the session, so a later change to the expert's default never
            rewrites an open thread. Ignored while the approval-mode flag
            is off, like the per-thread override.
        inherited_autopilot_mode: The mode a delegated thread must start on,
            already decided by the caller from the parent chat and the
            target expert (``gate.child_autopilot_mode``). Stored
            as-is: it is a constraint rather than a pick, so the flag does
            not drop it and the expert is not read a second time.
        for_workflow: Whether a workflow opened it, itself or through a chat it
            opened. A tool that opens a chat for its own passes its chat's on.

    Returns:
        The session as the database stores it, which a resend of the write,
        or a create of the same chat at the same moment, answers with.

    Raises:
        SessionIdConflictError: *session_id* names a chat another create
            made: another user's, or one with any other setting.
        NewChatUnavailableError: If Redis is out of reach. Nothing was
            created, so the create can be sent again.
        DatabaseError: If the database write fails. We fail fast to ensure
            callers never receive a non-persisted session that only exists
            in cache (which would be lost when the cache expires).
    """
    # None too for an expert of the person's own, which the next lines look for.
    team_expert = await team_expert_actor(user_id, expert_id)
    if team_expert is not None:
        if not await team_expert_chats_enabled(user_id):
            raise ExpertNotFoundError(team_expert.expert_id)
        organization_id, team_id = team_expert.organization_id, team_expert.team_id
        # The platform's model, never a sign-in of the person's own, whoever
        # makes the chat: a subtask passes its parent's on.
        llm_auth_provider, llm_credential_id = "platform", None
        llm_endpoint_id = llm_endpoint_model = None
    elif expert_id is not None:
        organization_id, team_id = await experts_db().resolve_private_expert_tenancy(
            user_id, expert_id
        )
    autopilot_mode = await _resolve_new_session_autopilot_mode(
        user_id,
        expert_id,
        autopilot_mode,
        origin,
        inherited_autopilot_mode,
        team_expert=team_expert is not None,
    )

    session = ChatSession.new(
        user_id,
        dry_run=dry_run,
        session_id=session_id,
        builder_graph_id=builder_graph_id,
        source_platform=source_platform,
        origin=origin,
        organization_id=organization_id,
        team_id=team_id,
        execution_target=execution_target,
        llm_auth_provider=llm_auth_provider,
        llm_credential_id=llm_credential_id,
        llm_endpoint_id=llm_endpoint_id,
        llm_endpoint_model=llm_endpoint_model,
        expert_id=expert_id,
        delegated_by_expert_id=delegated_by_expert_id,
        delegated_by_session_id=delegated_by_session_id,
        handed_off_from_expert_id=handed_off_from_expert_id,
        autopilot_mode=autopilot_mode,
        text_only_result=text_only_result,
        for_workflow=for_workflow,
    )
    session.metadata.team_expert = team_expert is not None
    if team_routine_id is not None:
        if team_expert is None or origin != "automation":
            raise ValueError("Only a team's expert, unattended, runs a team's routine")
        session.metadata.team_routine_id = team_routine_id
        session.metadata.team_routine_connection_ids = list(team_routine_connection_ids)
        session.metadata.team_routine_has_read = False

    # Create in database first - fail fast if this fails
    try:
        persisted = await chat_db().create_chat_session(
            session_id=session.session_id,
            user_id=user_id,
            organization_id=organization_id,
            team_id=team_id,
            metadata=session.metadata,
            expert_id=expert_id,
        )
    except ExpertNotFoundError:
        # Domain error, not a persistence failure: the expert lost the
        # attribution race. Propagate so callers (scheduler skip path,
        # interactive 404) handle it as fail-closed, not as a 500.
        raise
    except NewChatUnavailableError:
        # Says itself that asking again is safe, which a 503 passes on.
        raise
    except UniqueViolationError as e:
        # The insert was refused on the id: a chat this create would not
        # have made holds it (`backend.copilot.db.create_chat_session`).
        raise SessionIdConflictError(session.session_id) from e
    except Exception as e:
        logger.error(f"Failed to create session {session.session_id} in database: {e}")
        raise DatabaseError(
            f"Failed to create chat session {session.session_id} in database"
        ) from e

    # The chat as stored, not as this call asked for it: a resend's answer,
    # or a create's that raced this one, is the chat the first send made.
    session = ChatSession(**persisted.model_dump(), messages=[])

    # Cache the session (best-effort optimization, DB is source of truth)
    try:
        await cache_chat_session(session)
    except Exception as e:
        logger.warning(f"Failed to cache new session {session.session_id}: {e}")

    return session


async def _resolve_new_session_autopilot_mode(
    user_id: str,
    expert_id: str | None,
    requested: AutopilotMode | None,
    origin: ChatSessionOrigin,
    inherited: AutopilotMode | None = None,
    *,
    team_expert: bool = False,
) -> AutopilotMode | None:
    """Inherited > explicit request > the expert's default > None (platform default).

    The expert default is for threads a person drives: a routine, a
    scheduled follow-up or a block-opened session is not gated, so it is
    not looked up for one.
    """
    if team_expert and expert_id is not None:
        teams = await team_expert_chats_db().team_expert_autopilot_mode(
            user_id, expert_id
        )
        return kept_to_the_teams(teams, inherited, requested)
    if inherited is not None:
        return inherited
    if requested is None and (expert_id is None or origin != "interactive"):
        return None
    if not await is_feature_enabled(Flag.COPILOT_AUTO_MODE, user_id, default=False):
        return None
    if requested is not None or expert_id is None:
        return requested
    return await experts_db().get_autopilot_mode(user_id, expert_id)


def expert_kickoff_session_id(
    user_id: str,
    expert_id: str,
    organization_id: str | None = None,
) -> str:
    """Return the canonical first-session ID for one user's expert."""
    return str(
        uuid.uuid5(
            _EXPERT_KICKOFF_SESSION_NAMESPACE,
            f"{user_id}:{organization_id or 'personal'}:{expert_id}",
        )
    )


async def get_or_create_expert_kickoff_session(
    user_id: str,
    expert_id: str,
    *,
    dry_run: bool,
    organization_id: str | None = None,
    team_id: str | None = None,
    llm_auth_provider: CopilotLlmAuthProvider = "platform",
    llm_credential_id: str | None = None,
    autopilot_mode: AutopilotMode | None = None,
) -> ChatSession:
    """Atomically create or adopt the canonical expert kickoff session.

    ``autopilot_mode`` only shapes a session created here; an adopted
    kickoff keeps the mode it already has.
    """
    sessions, _ = await get_user_sessions(
        user_id,
        limit=1,
        organization_id=organization_id,
        team_id=team_id,
        expert_id=expert_id,
        pinned_first=False,
    )
    if sessions:
        existing = await get_chat_session(sessions[0].session_id, user_id)
        if existing is not None:
            return existing

    session_id = expert_kickoff_session_id(user_id, expert_id, organization_id)
    existing = await get_chat_session(session_id, user_id)
    # Resetting the expert archived that thread. The next kickoff gets an id
    # derived from it and its archive time: still the same id for every
    # browser racing to start it, and a new one after each reset.
    while existing is not None and existing.archived_at is not None:
        session_id = str(
            uuid.uuid5(
                _EXPERT_KICKOFF_SESSION_NAMESPACE,
                f"{session_id}:{existing.archived_at.isoformat()}",
            )
        )
        existing = await get_chat_session(session_id, user_id)
    if existing is not None:
        return existing

    try:
        return await create_chat_session(
            user_id,
            dry_run=dry_run,
            session_id=session_id,
            organization_id=organization_id,
            team_id=team_id,
            llm_auth_provider=llm_auth_provider,
            llm_credential_id=llm_credential_id,
            expert_id=expert_id,
            autopilot_mode=autopilot_mode,
        )
    except (DatabaseError, SessionIdConflictError):
        # Another browser started this kickoff first, with its own settings,
        # which the adopted kickoff keeps.
        existing = await get_chat_session(session_id, user_id)
        if existing is not None and existing.expert_id == expert_id:
            return existing
        raise


class SessionIdConflictError(Exception):
    """A client-named session id is taken by a session the caller cannot adopt."""


async def get_or_create_client_chat_session(
    user_id: str,
    session_id: str,
    *,
    dry_run: bool,
    organization_id: str | None = None,
    team_id: str | None = None,
    llm_auth_provider: CopilotLlmAuthProvider = "platform",
    llm_credential_id: str | None = None,
    expert_id: str | None = None,
    autopilot_mode: AutopilotMode | None = None,
) -> ChatSession:
    """Create the session the client named, or adopt it on a retry.

    The client mints *session_id* before its first attempt, so a retry after a
    lost response lands on the session that attempt committed instead of
    leaving it empty behind a second one. The primary key is the claim, the
    same way a turn-start send dedupes on its ``ChatMessage`` id.

    ``autopilot_mode`` only shapes a session created here; an adopted one
    keeps the mode it started on, even if the expert's default changed since.

    Raises:
        SessionIdConflictError: the id belongs to another user's session, or
            to one this create could not have made: another expert, another
            organization or team, or a builder-bound session. A create that
            races another for the id, and loses, is refused on any setting
            the two differ in (`create_chat_session`).
    """
    existing = await get_chat_session(session_id, user_id)
    if existing is None:
        try:
            return await create_chat_session(
                user_id,
                dry_run=dry_run,
                session_id=session_id,
                organization_id=organization_id,
                team_id=team_id,
                llm_auth_provider=llm_auth_provider,
                llm_credential_id=llm_credential_id,
                expert_id=expert_id,
                autopilot_mode=autopilot_mode,
            )
        except DatabaseError:
            existing = await get_chat_session(session_id, user_id)
            if existing is None:
                if await get_chat_session(session_id) is not None:
                    raise SessionIdConflictError(session_id)
                raise
    if not _client_session_in_scope(
        existing,
        organization_id=organization_id,
        team_id=team_id,
        expert_id=expert_id,
        execution_kind="cloud",
    ):
        raise SessionIdConflictError(session_id)
    return existing


async def get_adoptable_local_client_chat_session(
    user_id: str,
    session_id: str,
    *,
    organization_id: str | None,
    team_id: str | None,
    expert_id: str | None,
    machine_id: str,
    directory_ref: str,
) -> ChatSession | None:
    """The Local PC session a client-named retry should adopt, or None if the
    id is still free.

    Attaching a machine folder has side effects, so unlike the cloud path the
    caller checks before it creates anything.

    Raises:
        SessionIdConflictError: the id names a session this create could not
            have made: another user's, or one bound to another machine or
            folder.
    """
    existing = await get_chat_session(session_id, user_id)
    if existing is None:
        # Another user's id would fail the insert only after the machine
        # had attached a folder; refuse it before anything happens.
        if await get_chat_session(session_id) is not None:
            raise SessionIdConflictError(session_id)
        return None
    target = existing.metadata.execution_target
    if (
        not _client_session_in_scope(
            existing,
            organization_id=organization_id,
            team_id=team_id,
            expert_id=expert_id,
            execution_kind="local",
        )
        or target.kind != "local"
        or target.machine_id != machine_id
        or target.directory_ref != directory_ref
    ):
        raise SessionIdConflictError(session_id)
    return existing


def _client_session_in_scope(
    session: ChatSession,
    *,
    organization_id: str | None,
    team_id: str | None,
    expert_id: str | None,
    execution_kind: Literal["cloud", "local"],
) -> bool:
    """Whether a create with these arguments could have made *session*.

    This endpoint only makes interactive sessions with no builder binding,
    external platform, delegation or handoff, so a session that has any of
    those came from another path and is never adopted. An expert session's
    tenancy comes from the expert (``create_chat_session`` pins it to the
    owner's private tenancy), so the expert match covers it. Execution
    locality is fixed at creation, so a Cloud create never adopts a Local PC
    session or the other way round.
    """
    metadata = session.metadata
    if (
        session.expert_id != expert_id
        or metadata.execution_target.kind != execution_kind
        or metadata.origin != "interactive"
        or metadata.builder_graph_id
        or metadata.source_platform
        or metadata.delegated_by_session_id
        or metadata.delegated_by_expert_id
        or metadata.handed_off_from_expert_id
    ):
        return False
    if expert_id is not None:
        return True
    return session.organization_id == organization_id and session.team_id == team_id


def _library_agent_matches_scope(
    library_agent: Any,
    organization_id: str | None,
    team_id: str | None,
) -> bool:
    return library_agent is not None and (
        library_agent.organization_id,
        library_agent.team_id,
    ) == (organization_id, team_id)


def _builder_session_matches(
    session: ChatSession | None,
    graph_id: str,
    organization_id: str | None,
    team_id: str | None,
) -> bool:
    return session is not None and (
        session.organization_id,
        session.team_id,
        session.metadata.builder_graph_id,
    ) == (organization_id, team_id, graph_id)


async def get_or_create_builder_session(
    user_id: str,
    graph_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
    autopilot_mode: AutopilotMode | None = None,
) -> ChatSession:
    """Return the user's builder session for *graph_id*, creating it if absent.

    A person's own library entry points at their session
    (``LibraryAgent.settings.builder_chat_session_id``). A team's or
    organization's entry is shared by its members, so it holds no pointer:
    each member keeps their own session, found among their chats.
    ``get_library_agent_by_graph_id`` finds the entry where the caller works;
    a miss raises :class:`NotFoundError` (HTTP 404), which also blocks
    graph-id probing by unauthorized callers.
    """
    if not await has_live_resource_access(user_id, organization_id, team_id, "execute"):
        raise NotFoundError(f"Graph {graph_id} not found")

    library_agent = await library_db().get_library_agent_by_graph_id(
        user_id=user_id,
        graph_id=graph_id,
        organization_id=organization_id,
        team_id_restriction=team_id,
        exact_scope=True,
    )
    if library_agent is None or not _library_agent_matches_scope(
        library_agent, organization_id, team_id
    ):
        raise NotFoundError(f"Graph {graph_id} not found")

    session = await _existing_builder_session(
        user_id, graph_id, organization_id, team_id, library_agent
    )
    if session is not None:
        return session

    # Serialise create-and-claim so concurrent callers for the same
    # (user_id, graph_id) don't each mint a session and orphan one
    # (double-click / two-tab race — sentry 13632535).
    lock_scope = f"{organization_id or 'personal'}:{team_id or 'none'}"
    async with _get_session_lock(f"builder:{user_id}:{lock_scope}:{graph_id}"):
        async with live_resource_access_barrier(
            user_id, organization_id, team_id, "create"
        ) as allowed:
            if not allowed:
                raise NotFoundError(f"Graph {graph_id} not found")
            library_agent = await library_db().get_library_agent_by_graph_id(
                user_id=user_id,
                graph_id=graph_id,
                organization_id=organization_id,
                team_id_restriction=team_id,
                exact_scope=True,
            )
            if library_agent is None or not _library_agent_matches_scope(
                library_agent, organization_id, team_id
            ):
                raise NotFoundError(f"Graph {graph_id} not found")
            session = await _existing_builder_session(
                user_id, graph_id, organization_id, team_id, library_agent
            )
            if session is not None:
                return session

            session = await create_chat_session(
                user_id,
                dry_run=False,
                builder_graph_id=graph_id,
                organization_id=organization_id,
                team_id=team_id,
                autopilot_mode=autopilot_mode,
            )
            if not _builder_session_matches(
                session, graph_id, organization_id, team_id
            ):
                raise NotFoundError(f"Graph {graph_id} not found")
            if not ownership.is_shared(library_agent.owner_type):
                await library_db().update_library_agent(
                    library_agent_id=library_agent.id,
                    user_id=user_id,
                    settings=GraphSettings(builder_chat_session_id=session.session_id),
                )
            return session


async def _existing_builder_session(
    user_id: str,
    graph_id: str,
    organization_id: str | None,
    team_id: str | None,
    library_agent: Any,
) -> ChatSession | None:
    """*user_id*'s builder session for *graph_id* here, if they have one: the
    one their own entry points at, or on a shared entry their newest."""
    if ownership.is_shared(library_agent.owner_type) and organization_id is not None:
        session_id = await chat_db().get_builder_session_id(
            user_id, graph_id, organization_id, team_id
        )
    else:
        session_id = library_agent.settings.builder_chat_session_id
    if not session_id:
        return None
    session = await get_chat_session(session_id, user_id)
    if not _builder_session_matches(session, graph_id, organization_id, team_id):
        return None
    return session


async def get_user_sessions(
    user_id: str,
    limit: int = 50,
    offset: int = 0,
    organization_id: str | None = None,
    team_id: str | None = None,
    team_ids: list[str] | None = None,
    title_contains: str | None = None,
    expert_id: str | None = None,
    pinned_first: bool = True,
    autopilot_only: bool = False,
    pinned: bool | None = None,
) -> tuple[list[ChatSessionInfo], int]:
    """Get chat sessions for a user from the database with total count.

    ``title_contains`` is a case-insensitive substring filter used by
    /search/global so sessions are findable by literal title match
    without waiting on async embedding.

    ``expert_id`` restricts the listing to sessions scoped to that expert,
    ``autopilot_only`` to Otto's own sessions (no expert). ``pinned`` keeps
    only pinned (``True``) or only unpinned (``False``) sessions.

    Returns:
        A tuple of (sessions, total_count) where total_count is the overall
        number of sessions for the user (not just the current page).
    """
    db = chat_db()
    sessions, total_count = await asyncio.gather(
        db.get_user_chat_sessions(
            user_id,
            limit,
            offset,
            organization_id=organization_id,
            team_id=team_id,
            team_ids=team_ids,
            title_contains=title_contains,
            expert_id=expert_id,
            autopilot_only=autopilot_only,
            pinned_first=pinned_first,
            pinned=pinned,
        ),
        db.get_user_session_count(
            user_id,
            organization_id=organization_id,
            team_id=team_id,
            team_ids=team_ids,
            expert_id=expert_id,
            autopilot_only=autopilot_only,
            pinned=pinned,
        ),
    )

    return sessions, total_count


# The most pinned sessions the sidebar lists, newest first, so the 10-second
# poll's read stays bounded. Older pinned sessions aren't listed past it, since
# the groups leave every pinned session out.
MAX_PINNED_SESSIONS = 100


async def get_user_session_groups(
    user_id: str,
    min_per_group: int,
    fill_to: int,
    organization_id: str | None = None,
    pinned_separately: bool = False,
    team_id: str | None = None,
    team_ids: list[str] | None = None,
) -> tuple[list[ChatSessionGroup], list[ChatSessionInfo]]:
    """The sidebar's sessions: one group per expert, Otto's own included, most
    recently active first, each with its real total. Every group shows its
    ``min_per_group`` newest sessions, and the newest of the rest fill the
    read up to ``fill_to`` in all.

    With ``pinned_separately`` the newest ``MAX_PINNED_SESSIONS`` pinned
    sessions come back on their own, and every pinned session is left out of
    the groups and their totals; without it the second list is empty.
    """
    db = chat_db()
    if not pinned_separately:
        groups = await db.get_user_chat_session_groups(
            user_id,
            min_per_group,
            fill_to,
            organization_id=organization_id,
            team_id=team_id,
            team_ids=team_ids,
        )
        return groups, []
    groups, pinned = await asyncio.gather(
        db.get_user_chat_session_groups(
            user_id,
            min_per_group,
            fill_to,
            organization_id=organization_id,
            team_id=team_id,
            team_ids=team_ids,
            pinned=False,
        ),
        db.get_user_chat_sessions(
            user_id,
            MAX_PINNED_SESSIONS,
            0,
            organization_id=organization_id,
            team_id=team_id,
            team_ids=team_ids,
            pinned_first=False,
            pinned=True,
        ),
    )
    return groups, pinned


async def delete_chat_session(
    session_id: str,
    user_id: str | None = None,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> bool:
    """Delete a chat session from both cache and database.

    Args:
        session_id: The session ID to delete.
        user_id: If provided, validates that the session belongs to this user
            before deletion. This prevents unauthorized deletion.
        organization_id: If provided, scopes the deletion to sessions
            belonging to this organization.

    Returns:
        True if deleted successfully, False otherwise.
    """
    deleted = await chat_db().delete_chat_session(
        session_id,
        user_id,
        organization_id=organization_id,
        team_id=team_id,
    )

    if not deleted:
        return False

    # Only invalidate cache and clean up lock after DB confirms deletion
    try:
        redis_key = _get_session_cache_key(session_id)
        async_redis = await get_redis_async()
        await async_redis.delete(redis_key)
    except Exception as e:
        logger.warning(f"Failed to delete session {session_id} from cache: {e}")

    # Inline imports required: all tool modules import ChatSession from this
    # module, so any top-level import from tools.* would create a cycle.
    from backend.copilot.chat_session_embeddings import delete_chat_session_embedding
    from backend.copilot.session_files import delete_session_files

    from .tools.agent_browser import close_browser_session

    # The cleanups below are best-effort and log their own failures, so they
    # run after the caller gets its answer instead of holding it up.
    # The embedding row and the session file are user-scoped; without a
    # user_id the periodic embedder and the daily session file sweep remove
    # them instead.
    if user_id:
        spawn_background_task(
            delete_chat_session_embedding(session_id, user_id),
            name=f"chat-embedding-delete-{session_id[:12]}",
        )
        spawn_background_task(
            delete_session_files(user_id, [session_id]),
            name=f"chat-session-file-delete-{session_id[:12]}",
        )
    spawn_background_task(
        close_browser_session(
            session_id,
            user_id=user_id,
            deleted_session_scope=(organization_id, team_id),
        ),
        name=f"browser-close-{session_id[:12]}",
    )

    return True


async def update_session_title(
    session_id: str,
    user_id: str,
    title: str,
    *,
    only_if_empty: bool = False,
) -> bool:
    """Update the title of a chat session, scoped to the owning user.

    Lightweight operation that doesn't touch messages, avoiding race conditions
    with concurrent message updates.

    Args:
        session_id: The session ID to update.
        user_id: Owning user — the DB query filters on this.
        title: The new title to set.
        only_if_empty: When True, uses an atomic ``UPDATE WHERE title IS NULL``
            so auto-generated titles never overwrite a user-set title.

    Returns:
        True if updated successfully, False otherwise (not found, wrong user,
        or — when only_if_empty — title was already set).
    """
    try:
        updated = await chat_db().update_chat_session_title(
            session_id, user_id, title, only_if_empty=only_if_empty
        )
        if not updated:
            return False

        # Update title in cache if it exists (instead of invalidating).
        # This prevents race conditions where cache invalidation causes
        # the frontend to see stale DB data while streaming is still in progress.
        try:
            cached = await _get_session_from_cache(session_id)
            if cached:
                cached.title = title
                await cache_chat_session(cached)
        except Exception as e:
            logger.warning(
                f"Cache title update failed for session {session_id} (non-critical): {e}"
            )

        return True
    except Exception as e:
        logger.error(f"Failed to update title for session {session_id}: {e}")
        return False


async def update_session_llm_route(
    session_id: str,
    user_id: str,
    llm_auth_provider: CopilotLlmAuthProvider,
    llm_credential_id: str | None,
) -> bool:
    """Move an existing chat onto a different connection, from the next turn.

    The session's metadata is segment zero -- where the chat started, and the
    answer for any turn that carries no stamp of its own. Changing it does not
    rewrite history: turns already stamped keep the connection they ran on, so
    a chat that hit a limit and continued elsewhere reads as what it was.

    Written through the same cache the title update uses, because a stale
    cached session would send the next turn back to the connection the user
    just moved off.
    """
    # This is a read-modify-write of the cached session. Serialize it with
    # full-session upserts so a route change cannot write an older cache
    # snapshot over messages that a turn just persisted (or vice versa).
    async with _get_session_lock(session_id) as lock_acquired:
        if not lock_acquired:
            raise RedisError(
                f"Could not serialize route update for session {session_id}"
            )

        updated = await chat_db().update_chat_session_llm_route(
            session_id, user_id, llm_auth_provider, llm_credential_id
        )
        if not updated:
            return False

        # Cache refresh is best-effort -- the DB write already succeeded.
        try:
            cached = await _get_session_from_cache(session_id)
            if cached:
                cached.metadata.llm_auth_provider = llm_auth_provider
                cached.metadata.llm_credential_id = llm_credential_id
                await cache_chat_session(cached)
        except Exception as e:
            logger.warning(
                f"Cache route update failed for session {session_id} "
                f"(non-critical): {e}"
            )
        return True


async def update_session_autopilot_mode(
    session_id: str, user_id: str, mode: AutopilotMode
) -> bool:
    """Set the chat's approval mode from the next tool call on.

    Written through the cache under the session lock, as the route change is,
    so a stale cached copy cannot put the chat back on its old mode.
    """
    async with _get_session_lock(session_id) as lock_acquired:
        if not lock_acquired:
            raise RedisError(
                f"Could not serialize mode update for session {session_id}"
            )
        return await _write_autopilot_mode(session_id, user_id, mode)


async def keep_session_to_the_teams_mode(
    session_id: str, user_id: str, teams: AutopilotMode | None
) -> AutopilotMode:
    """Move a chat with a team's expert to *teams*, the mode its managers set, if
    the chat's own is looser, and answer with the one it has then.

    Compared with the stored mode under the lock every change takes, so a
    stricter one the person picks at the same moment stays.
    """
    async with _get_session_lock(session_id) as lock_acquired:
        if not lock_acquired:
            raise RedisError(
                f"Could not serialize mode update for session {session_id}"
            )
        stored = await chat_db().get_chat_session_metadata(session_id)
        chosen = stored.metadata.autopilot_mode if stored else None
        mode = kept_to_the_teams(teams, chosen or DEFAULT_MODE)
        if mode != (chosen or DEFAULT_MODE):
            await _write_autopilot_mode(session_id, user_id, mode, instead_of=chosen)
        return mode


async def _write_autopilot_mode(
    session_id: str,
    user_id: str,
    mode: AutopilotMode,
    *,
    instead_of: AutopilotMode | None = None,
) -> bool:
    """Under the session lock. *instead_of* is the mode the chat had, where the
    person didn't ask for the change."""
    updated = await chat_db().update_chat_session_autopilot_mode(
        session_id, user_id, mode, instead_of
    )
    if not updated:
        return False

    try:
        cached = await _get_session_from_cache(session_id)
        if cached:
            cached.metadata.autopilot_mode = mode
            cached.metadata.autopilot_mode_before = instead_of
            await cache_chat_session(cached)
    except Exception as e:
        logger.warning(
            f"Cache mode update failed for session {session_id}; "
            f"evicting so the next read takes the database's mode: {e}"
        )
        await invalidate_session_cache(session_id)
    return True


async def reserve_session_folder_id(
    session_id: str,
    user_id: str,
    pick: Callable[["ChatSessionMetadata"], str],
) -> str | None:
    """Hand out the id *pick* chooses for a folder about to be added, or None
    if the chat is not this user's.

    Taken under the session lock and written down before the computer is asked
    for anything, so two tabs adding at once never share an id: each id is one
    session on the computer, and undoing one add there must not end the
    other's. An add that then fails leaves its id unused."""
    async with _get_session_lock(session_id) as lock_acquired:
        if not lock_acquired:
            raise RedisError(
                f"Could not serialize folder update for session {session_id}"
            )
        stored = await chat_db().get_chat_session_metadata(session_id)
        if stored is None or stored.user_id != user_id:
            return None
        folder_id = pick(stored.metadata)
        written = await _write_session_folders(
            session_id,
            user_id,
            stored.metadata.local_folders,
            max(stored.metadata.last_folder_number, int(folder_id[1:])),
        )
        return folder_id if written else None


async def update_session_local_folders(
    session_id: str,
    user_id: str,
    change: Callable[[list[LocalFolderGrant]], list[LocalFolderGrant]],
) -> list[LocalFolderGrant] | None:
    """Change a Local PC chat's folders after the first, and return the list
    that was stored, or None if the chat is not this user's.

    *change* gets the stored list and returns the new one, and runs under the
    session lock with the write, so two folders added at once never overwrite
    each other. Written through the cache as the approval mode is, so a turn
    that finishes later cannot put the old list back.
    """
    async with _get_session_lock(session_id) as lock_acquired:
        if not lock_acquired:
            raise RedisError(
                f"Could not serialize folder update for session {session_id}"
            )
        stored = await chat_db().get_chat_session_metadata(session_id)
        if stored is None or stored.user_id != user_id:
            return None
        folders = change(list(stored.metadata.local_folders))
        last_number = max(
            [
                stored.metadata.last_folder_number,
                *(int(f.folder_id[1:]) for f in stored.metadata.local_folders),
                *(int(f.folder_id[1:]) for f in folders),
            ]
        )
        written = await _write_session_folders(
            session_id, user_id, folders, last_number
        )
        return folders if written else None


async def _write_session_folders(
    session_id: str,
    user_id: str,
    folders: list[LocalFolderGrant],
    last_number: int,
) -> bool:
    """Store the folders and the highest number handed out, in the database
    and the cached chat, under the session lock its caller holds."""
    updated = await chat_db().update_chat_session_local_folders(
        session_id,
        user_id,
        [folder.model_dump() for folder in folders],
        last_number,
    )
    if not updated:
        return False

    try:
        cached = await _get_session_from_cache(session_id)
        if cached:
            cached.metadata.local_folders = folders
            cached.metadata.last_folder_number = last_number
            await cache_chat_session(cached)
    except Exception as e:
        logger.warning(
            f"Cache folder update failed for session {session_id}; "
            f"evicting so the next read takes the database's list: {e}"
        )
        await invalidate_session_cache(session_id)
    return True


async def record_folder_notice_roots(
    session_id: str, user_id: str, roots: list[str]
) -> None:
    """Store the extra-folder roots a folder-update notice just named.

    The cache write holds the session lock, so a folder change that lands
    while the notice is recorded cannot be overwritten by this stale copy.
    """
    async with _get_session_lock(session_id) as lock_acquired:
        if not lock_acquired:
            await invalidate_session_cache(session_id)
            raise RedisError(
                f"Could not serialize folder-notice update for session {session_id}"
            )
        await chat_db().update_chat_session_folder_notice_roots(
            session_id, user_id, roots
        )
        try:
            cached = await _get_session_from_cache(session_id)
            if cached:
                cached.metadata.folder_notice_roots = list(roots)
                await cache_chat_session(cached)
        except Exception as e:
            logger.warning(
                f"Cache folder-notice update failed for session {session_id}: {e}"
            )
            await invalidate_session_cache(session_id)


async def update_session_llm_endpoint(
    session_id: str, user_id: str, endpoint_id: str | None, model: str | None
) -> bool:
    """Set (or, with ``None``, clear) the endpoint and model the chat runs on.

    Written through the cache under the session lock, as the approval mode is,
    so a stale cached copy cannot put the chat back on its old endpoint.
    """
    async with _get_session_lock(session_id) as lock_acquired:
        if not lock_acquired:
            raise RedisError(
                f"Could not serialize endpoint update for session {session_id}"
            )

        updated = await chat_db().update_chat_session_llm_endpoint(
            session_id, user_id, endpoint_id, model
        )
        if not updated:
            return False

        try:
            cached = await _get_session_from_cache(session_id)
            if cached:
                cached.metadata.llm_endpoint_id = endpoint_id
                cached.metadata.llm_endpoint_model = model
                await cache_chat_session(cached)
        except Exception as e:
            logger.warning(
                f"Cache endpoint update failed for session {session_id}; "
                f"evicting so the next read takes the database's endpoint: {e}"
            )
            if not await invalidate_session_cache(session_id):
                raise RedisError(
                    f"Could not repair the cached endpoint for session {session_id}"
                ) from e
        return True


async def _with_stored_mutable_metadata(session: ChatSession) -> ChatSession | None:
    """``session`` with the database's approval mode and interview stage,
    ending and first task, the metadata written outside a turn's own copy, or
    None if those could not be read."""
    try:
        stored = await chat_db().get_chat_session_metadata(session.session_id)
    except Exception as e:
        logger.warning(
            f"Could not read the stored metadata for session {session.session_id}: {e}"
        )
        return None
    if stored is None:
        return session
    update = {
        # Written outside a turn too: a stale turn must not put back the
        # endpoint the user has since changed.
        "llm_endpoint_id": stored.metadata.llm_endpoint_id,
        "llm_endpoint_model": stored.metadata.llm_endpoint_model,
        "autopilot_mode": stored.metadata.autopilot_mode,
        "local_folders": stored.metadata.local_folders,
        "last_folder_number": stored.metadata.last_folder_number,
        "folder_notice_roots": stored.metadata.folder_notice_roots,
        "autopilot_mode_before": stored.metadata.autopilot_mode_before,
        "onboarding_interview_stage": stored.metadata.onboarding_interview_stage,
        "onboarding_interview_ending": stored.metadata.onboarding_interview_ending,
        "onboarding_interview_first_task": (
            stored.metadata.onboarding_interview_first_task
        ),
    }
    merged = session.metadata.model_copy(update=update)
    if merged == session.metadata:
        return session
    return session.model_copy(update={"metadata": merged})


async def update_session_interview_stage(
    session_id: str, user_id: str, stage: str, *, first_task: str | None = None
) -> bool:
    """Move an onboarding interview forward to *stage*; never back.

    True only for the call that moved it, so callers can treat it as a claim.
    *first_task*, the task the person agreed their team starts on, is stored
    in the same write, so only the move that closes the interview stores
    one. Written through the cache under the session lock, as the approval
    mode is, so a stale cached copy cannot put the interview back a stage.
    """
    async with _get_session_lock(session_id) as lock_acquired:
        if not lock_acquired:
            raise RedisError(
                f"Could not serialize interview stage update for session {session_id}"
            )

        updated = await chat_db().update_chat_session_interview_stage(
            session_id, user_id, stage, first_task=first_task
        )
        if not updated:
            return False

        try:
            cached = await _get_session_from_cache(session_id)
            if cached:
                cached.metadata.onboarding_interview_stage = stage
                if first_task is not None:
                    cached.metadata.onboarding_interview_first_task = first_task
                await cache_chat_session(cached)
        except Exception as e:
            logger.warning(
                f"Cache interview stage update failed for session {session_id}; "
                f"evicting so the next read takes the database's stage: {e}"
            )
            await invalidate_session_cache(session_id)
        return True


async def update_session_interview_ending(
    session_id: str, user_id: str, ending: str
) -> bool:
    """Stamp an onboarding interview's ending arm onto it, once.

    True only for the call that stamped it. Written through the cache under
    the session lock, as the stage is, so a cached copy carries the arm too.
    """
    async with _get_session_lock(session_id) as lock_acquired:
        if not lock_acquired:
            raise RedisError(
                f"Could not serialize interview ending update for session {session_id}"
            )

        stamped = await chat_db().update_chat_session_interview_ending(
            session_id, user_id, ending
        )
        if not stamped:
            return False

        try:
            cached = await _get_session_from_cache(session_id)
            if cached:
                cached.metadata.onboarding_interview_ending = ending
                await cache_chat_session(cached)
        except Exception as e:
            logger.warning(
                f"Cache interview ending update failed for session {session_id}; "
                f"evicting so the next read takes the database's arm: {e}"
            )
            await invalidate_session_cache(session_id)
        return True


async def update_session_pinned(
    session_id: str,
    user_id: str,
    is_pinned: bool,
) -> bool:
    """Pin or unpin a chat session, scoped to the owning user.

    Lightweight operation that doesn't touch messages, mirroring
    ``update_session_title``. Keeps the Redis cache in sync so the
    sidebar reflects the change without waiting on a cache invalidation.

    Args:
        session_id: The session ID to update.
        user_id: Owning user — the DB query filters on this.
        is_pinned: New pin state.

    Returns:
        True if updated successfully, False only for the real not-found / wrong-user
        case. Unexpected DB/runtime failures propagate so the route surfaces a 5xx
        rather than masking them as a 404.
    """
    updated = await chat_db().update_chat_session_pinned(session_id, user_id, is_pinned)
    if not updated:
        return False

    # Cache refresh is best-effort — a cache failure must not fail the request,
    # the DB write already succeeded.
    try:
        cached = await _get_session_from_cache(session_id)
        if cached:
            cached.is_pinned = is_pinned
            await cache_chat_session(cached)
    except Exception as e:
        logger.warning(
            f"Cache pin update failed for session {session_id} (non-critical): {e}"
        )

    return True


# ==================== Chat session locks ==================== #


@asynccontextmanager
async def _get_session_lock(session_id: str) -> AsyncIterator[bool | None]:
    """Distributed Redis lock for a session, usable as an async context manager.

    Yields True if the lock was acquired, False if it timed out and None if Redis
    was unavailable. Callers should treat both as a degraded mode and prefer fresh
    DB reads over cache to avoid acting on stale state.

    Uses redis-py's built-in Lock (Lua-script acquire/release) so lock acquisition
    is atomic and release is owner-verified. Blocks up to 2s for a concurrent
    writer to finish; the 10s TTL ensures a dead pod never holds the lock forever.

    The lock is reentrant for the task that already holds it. A cache miss
    inside ``append_and_save_message`` calls ``get_chat_session``, which would
    otherwise wait on the lock that same append is holding.
    """
    held = _session_locks_held.get()
    if session_id in held:
        yield True
        return

    _lock_key = f"copilot:session_lock:{session_id}"
    lock = None
    acquired: bool | None = False
    try:
        _redis = await get_redis_async()
        lock = _redis.lock(_lock_key, timeout=10, blocking_timeout=2)
        acquired = await lock.acquire(blocking=True)
        if not acquired:
            logger.warning(
                "Could not acquire session lock for %s within 2s", session_id
            )
    except Exception as e:
        acquired = None
        logger.warning("Redis unavailable for session lock on %s: %s", session_id, e)

    token = None
    if acquired:
        token = _session_locks_held.set(held | {session_id})
    try:
        yield acquired
    finally:
        if token is not None:
            _session_locks_held.reset(token)
        if acquired and lock is not None:
            try:
                await lock.release()
            except Exception:
                pass  # TTL will expire the key
