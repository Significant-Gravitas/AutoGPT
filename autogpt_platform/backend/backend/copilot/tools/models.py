"""Pydantic models for tool responses."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from enum import Enum
from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from backend.copilot.graphiti.memory_model import MemoryForgetFailure
from backend.copilot.stopped_call import Stopped
from backend.copilot.tool_image import ImageCarrier
from backend.copilot.tools.error_codes import declared_error_codes
from backend.copilot.tools.execution_utils import NodeFailureSummary
from backend.copilot.tools.external_links import (
    APP_LINK_FIELDS,
    FILES_PAGE,
    pages_in_full,
)
from backend.copilot.tools.review_card import preview_input
from backend.data.feedback_prompts import FeedbackPromptKind
from backend.data.graph import BaseGraph, GraphTriggerInfo
from backend.data.model import CredentialsMetaInput
from backend.integrations.providers import ProviderName
from backend.util.settings import Config

_config = Config()


class ResponseType(str, Enum):
    """Types of tool responses."""

    # General
    ERROR = "error"
    NO_RESULTS = "no_results"
    NEED_LOGIN = "need_login"

    # Agent discovery & execution
    AGENTS_FOUND = "agents_found"
    AGENT_DETAILS = "agent_details"
    SETUP_REQUIREMENTS = "setup_requirements"
    INPUT_VALIDATION_ERROR = "input_validation_error"
    EXECUTION_STARTED = "execution_started"
    AGENT_OUTPUT = "agent_output"
    RUN_SHARE = "run_share"
    UNDERSTANDING_UPDATED = "understanding_updated"
    SUGGESTED_GOAL = "suggested_goal"

    # Agent builder (create / edit / validate / fix)
    AGENT_BUILDER_GUIDE = "agent_builder_guide"
    AGENT_BUILDER_PREVIEW = "agent_builder_preview"
    AGENT_BUILDER_SAVED = "agent_builder_saved"
    AGENT_BUILDER_CLARIFICATION_NEEDED = "agent_builder_clarification_needed"
    AGENT_BUILDER_VALIDATION_RESULT = "agent_builder_validation_result"
    AGENT_BUILDER_FIX_RESULT = "agent_builder_fix_result"

    # Task decomposition (goal → sub-instructions)
    TASK_DECOMPOSITION = "task_decomposition"

    # Block
    BLOCK_LIST = "block_list"
    BLOCK_DETAILS = "block_details"
    BLOCK_OUTPUT = "block_output"
    REVIEW_REQUIRED = "review_required"
    APPROVAL_REQUIRED = "approval_required"

    # Capability registry (find/describe/run_capability)
    CAPABILITY_LIST = "capability_list"
    CAPABILITY_DETAILS = "capability_details"

    # Schedules
    SCHEDULE_LIST = "schedule_list"
    SCHEDULE_DELETED = "schedule_deleted"
    SCHEDULE_TOGGLED = "schedule_toggled"
    # Expert resources (installed workflows, credential grants)
    EXPERT_WORKFLOW = "expert_workflow"
    EXPERT_WORKFLOWS = "expert_workflows"
    EXPERT_CREDENTIALS = "expert_credentials"
    # Standing work: the routines an expert offers, and one switched on or off.
    ROUTINES = "routines"
    ROUTINE = "routine"
    CREDENTIAL_GRANT_REQUESTED = "credential_grant_requested"
    SCHEDULE_CREATED = "schedule_created"

    # Agent triggers
    AGENT_TRIGGER_LIST = "agent_trigger_list"
    TRIGGER_SETUP = "trigger_setup"
    TRIGGER_CONFIG_REQUIRED = "trigger_config_required"

    # Presets (list / update / delete)
    PRESET_LIST = "preset_list"
    PRESET_UPDATED = "preset_updated"
    PRESET_DELETED = "preset_deleted"

    # MCP
    MCP_GUIDE = "mcp_guide"
    MCP_TOOLS_DISCOVERED = "mcp_tools_discovered"
    MCP_TOOL_OUTPUT = "mcp_tool_output"

    # Docs
    DOC_SEARCH_RESULTS = "doc_search_results"
    DOC_PAGE = "doc_page"

    # Workspace files
    WORKSPACE_FILE_LIST = "workspace_file_list"
    WORKSPACE_FILE_CONTENT = "workspace_file_content"
    WORKSPACE_FILE_METADATA = "workspace_file_metadata"
    WORKSPACE_FILE_WRITTEN = "workspace_file_written"
    WORKSPACE_FILE_DELETED = "workspace_file_deleted"

    # Folder management
    FOLDER_CREATED = "folder_created"
    FOLDER_LIST = "folder_list"
    FOLDER_UPDATED = "folder_updated"
    FOLDER_MOVED = "folder_moved"
    FOLDER_DELETED = "folder_deleted"
    AGENTS_MOVED_TO_FOLDER = "agents_moved_to_folder"

    # Browser automation
    BROWSER_NAVIGATE = "browser_navigate"
    BROWSER_ACT = "browser_act"
    BROWSER_SCREENSHOT = "browser_screenshot"
    DESKTOP_BROWSER = "desktop_browser"

    # Code execution
    BASH_EXEC = "bash_exec"
    DESKTOP_STREAM = "desktop_stream"

    # Web
    WEB_FETCH = "web_fetch"
    WEB_SEARCH = "web_search"

    # A routine's run
    LAST_RESULT = "last_result"

    # Feature requests
    FEATURE_REQUEST_SEARCH = "feature_request_search"
    FEATURE_REQUEST_CREATED = "feature_request_created"

    # Graphiti memory
    MEMORY_STORE = "memory_store"
    MEMORY_SEARCH = "memory_search"
    MEMORY_FORGET_CANDIDATES = "memory_forget_candidates"
    MEMORY_FORGET_CONFIRM = "memory_forget_confirm"

    # Planning
    TODO_WRITE = "todo_write"

    # Platform info
    PLATFORM_INFO = "platform_info"

    # Chat-platform proactive output (post message / create thread / edit)
    CHAT_PLATFORM_CHANNEL_LIST = "chat_platform_channel_list"
    CHAT_PLATFORM_POSTED = "chat_platform_posted"
    CHAT_PLATFORM_EDITED = "chat_platform_edited"

    # Skills (self-distilled procedure registry)
    SKILL_STORED = "skill_stored"
    SKILL_LOADED = "skill_loaded"
    SKILL_DELETED = "skill_deleted"
    SKILL_LIST = "skill_list"

    # Experts (soul edits, hire/raise)
    EXPERT_SOUL_UPDATED = "expert_soul_updated"
    EXPERT_CHANGE_PROPOSED = "expert_change_proposed"
    EXPERT_CHANGE_APPLIED = "expert_change_applied"
    TEAM_ROSTER = "team_roster"
    # Tasks (only while tasks are on for the user)
    NEXT_STEP_OFFERED = "next_step_offered"
    TEAM_TASKS = "team_tasks"
    EXPERT_CHAT_LIST = "expert_chat_list"
    EXPERT_CHAT_TRANSCRIPT = "expert_chat_transcript"
    EXPERT_ONBOARDING = "expert_onboarding"
    UI_BLOCKS = "ui_blocks"
    FEEDBACK_PROMPT = "feedback_prompt"
    TEAM_CONSULT = "team_consult"
    SESSION_LIST = "session_list"
    SESSION_MESSAGE = "session_message"

    # Onboarding interview
    INTERVIEW_ENDED = "interview_ended"


# Set while a tool runs for an External API client, such as an MCP client.
# Its session is made for that one call, so its id means nothing to the client,
# and a path in the app opens only inside the app, so it gets full links.
# Read when a response is serialized: only what `BaseTool.execute` serializes
# while the tool runs is changed for the client, and there `model_dump()` does
# what `model_dump_json()` does. A response serialized afterwards is unchanged.
_external_caller: ContextVar[bool] = ContextVar("tool_external_caller", default=False)
# False while a tool runs whose text echoes the caller's own paths (the
# workspace file tools): a file at /library is a path, not the Library page.
_text_names_pages: ContextVar[bool] = ContextVar("tool_text_names_pages", default=True)
# The strings the call sent, while its reply is serialized: a page inside one,
# such as a search for "search /library", is the caller's text, not a link.
_caller_strings: ContextVar[tuple[str, ...]] = ContextVar(
    "tool_caller_strings", default=()
)


@contextmanager
def answering_external_caller(
    external: bool,
    text_names_pages: bool = True,
    caller_strings: tuple[str, ...] = (),
) -> Iterator[None]:
    """While open, a response leaves out its session_id and links to the app in
    full if `external`; its text's pages too, unless `text_names_pages` is
    false for a tool whose text echoes the caller's paths. A page inside one of
    `caller_strings`, the strings the call sent, stays as the caller wrote it."""
    token = _external_caller.set(external)
    pages = _text_names_pages.set(text_names_pages)
    strings = _caller_strings.set(caller_strings)
    try:
        yield
    finally:
        _caller_strings.reset(strings)
        _text_names_pages.reset(pages)
        _external_caller.reset(token)


def _for_an_external_caller(data: dict[str, Any]) -> dict[str, Any]:
    """A serialized response as an External API client gets it: without the
    session id, and with full links where the chat gets paths in the app."""
    data.pop("session_id", None)
    app = (_config.frontend_base_url or _config.platform_base_url).rstrip("/")
    if not app:
        return data
    for field in APP_LINK_FIELDS:
        if (link := data.get(field)) and link.startswith("/"):
            data[field] = app + link
    download_url = data.get("download_url")
    if download_url and download_url.startswith("workspace://"):
        data["download_url"] = app + FILES_PAGE
    if not _text_names_pages.get():
        return data
    if message := data.get("message"):
        data["message"] = pages_in_full(message, app, _caller_strings.get())
    if suggestions := data.get("suggestions"):
        data["suggestions"] = [pages_in_full(text, app) for text in suggestions]
    return data


# Base response model
class ToolResponseBase(ImageCarrier):
    """Base model for all tool responses."""

    type: ResponseType
    message: str
    session_id: str | None = None

    # No return annotation, on purpose: one would replace every response's
    # JSON schema, which the OpenAPI document and the frontend's types read.
    @model_serializer(mode="wrap")
    def _for_the_caller(self, handler: SerializerFunctionWrapHandler):
        data = handler(self)
        return _for_an_external_caller(data) if _external_caller.get() else data

    # None until the producer declares it, and the content judge then reads the
    # whole response.
    _outside: tuple[Any, ...] | None = PrivateAttr(default=None)

    def from_outside(self, *parts: Any) -> Self:
        """Declare the values in this response that came from outside AutoGPT,
        exactly as placed in it; with none, the response is wholly ours. The
        content judge reads only these, and every image. An agent's name,
        description and schema count as ours: discovery returns them unjudged."""
        self._outside = (*(self._outside or ()), *parts)
        return self

    @property
    def outside(self) -> tuple[Any, ...] | None:
        return self._outside

    _google_data: bool = PrivateAttr(default=False)

    def with_google_data(self, google_data: bool = True) -> Self:
        """Mark this response as carrying what a Google block returned."""
        self._google_data = self._google_data or google_data
        return self

    def failure_reason(self) -> str:
        """What a failed call is named by in analytics: never its text, which
        can quote the user's content."""
        return type(self).__name__

    @property
    def holds_google_data(self) -> bool:
        """Whether this carries what a Google block returned, which must stay
        out of LLM traces (see ``backend.copilot.google_data_redaction``)."""
        return self._google_data


# Agent discovery models
class AgentInfo(BaseModel):
    """Information about an agent."""

    id: str
    name: str
    description: str
    source: str = Field(description="marketplace or library")
    in_library: bool = False
    creator: str | None = None
    category: str | None = None
    rating: float | None = None
    runs: int | None = None
    is_featured: bool | None = None
    status: str | None = None
    can_access_graph: bool | None = None
    has_external_trigger: bool | None = None
    new_output: bool | None = None
    graph_id: str | None = None
    graph_version: int | None = None
    match_score: float | None = Field(
        default=None,
        description=(
            "Combined relevance score in [0, 1] when this agent was returned "
            "from a similarity search (e.g. the create-time library check). "
            "Null for non-similarity sources."
        ),
    )
    input_schema: dict[str, Any] | None = Field(
        default=None,
        description="JSON Schema for the agent's inputs (for AgentExecutorBlock)",
    )
    output_schema: dict[str, Any] | None = Field(
        default=None,
        description="JSON Schema for the agent's outputs (for AgentExecutorBlock)",
    )
    inputs: dict[str, Any] | None = Field(
        default=None,
        description="Input schema for the agent, including field names, types, and defaults",
    )
    graph: BaseGraph | None = Field(
        default=None,
        description="Full graph structure (nodes + links) when include_graph is requested",
    )
    trigger_info: GraphTriggerInfo | None = Field(
        default=None,
        description=(
            "Webhook-trigger setup info (provider, config_schema, "
            "credentials_input_name) for agents with an external trigger. "
            "Configure the trigger by passing config_schema fields to "
            "setup_agent_webhook_trigger — never by editing the trigger node "
            "in the graph. None for agents without a webhook trigger."
        ),
    )


class AgentsFoundResponse(ToolResponseBase):
    """Response for find_agent tool."""

    type: ResponseType = ResponseType.AGENTS_FOUND
    title: str = "Available Workflows"
    agents: list[AgentInfo]
    count: int
    name: str = "agents_found"


class NoResultsResponse(ToolResponseBase):
    """Response when no agents found."""

    type: ResponseType = ResponseType.NO_RESULTS
    suggestions: list[str] = []
    name: str = "no_results"


class ExecutionOptions(BaseModel):
    """Available execution options for an agent."""

    manual: bool = True
    scheduled: bool = True
    webhook: bool = False


class AgentDetails(BaseModel):
    """Detailed agent information."""

    id: str
    name: str
    description: str
    in_library: bool = False
    inputs: dict[str, Any] = {}
    credentials: list[CredentialsMetaInput] = []
    execution_options: ExecutionOptions = Field(default_factory=ExecutionOptions)
    trigger_info: GraphTriggerInfo | None = Field(
        default=None,
        description=(
            "Webhook-trigger setup info (provider, config_schema, "
            "credentials_input_name) for agents with an external trigger. "
            "Configure the trigger by passing config_schema fields to "
            "setup_agent_webhook_trigger — never by editing the trigger node "
            "in the graph. None for agents without a webhook trigger."
        ),
    )


class AgentDetailsResponse(ToolResponseBase):
    """Response for get_details action."""

    type: ResponseType = ResponseType.AGENT_DETAILS
    agent: AgentDetails
    user_authenticated: bool = False
    graph_id: str | None = None
    graph_version: int | None = None


# Setup info models
class UserReadiness(BaseModel):
    """User readiness status."""

    has_all_credentials: bool = False
    missing_credentials: dict[str, Any] = {}
    ready_to_run: bool = False


class SetupInfo(BaseModel):
    """Complete setup information."""

    agent_id: str
    agent_name: str
    requirements: dict[str, list[Any]] = Field(
        default_factory=lambda: {
            "credentials": [],
            "inputs": [],
            "execution_modes": [],
        },
    )
    user_readiness: UserReadiness = Field(default_factory=UserReadiness)


class CredentialRejection(BaseModel):
    """A stored credential that the provider refused at use time."""

    provider: str
    detail: str = Field(description="Sanitised reason; never carries a secret.")
    status_code: int | None = None
    credential_id: str | None = None
    credential_title: str | None = None


class MCPCatalogSetupInfo(BaseModel):
    """What the MCP catalog says about a server's connect card.

    Present only when the server is in the catalog, so the card can name it,
    show its icon and offer only the sign-in methods it supports.
    """

    auth_methods: list[str]
    icon_id: str | None = None
    setup_instructions: str | None = None


class SetupRequirementsResponse(ToolResponseBase):
    """Response for validate action."""

    type: ResponseType = ResponseType.SETUP_REQUIREMENTS
    setup_info: SetupInfo
    graph_id: str | None = None
    graph_version: int | None = None
    # Set only when a credential we had was rejected; its absence is what
    # "never connected" looks like, so the two cases stay distinguishable.
    rejection: CredentialRejection | None = None
    mcp_catalog: MCPCatalogSetupInfo | None = None


# Execution models
class ExecutionStartedResponse(ToolResponseBase):
    """Response for a run that started.

    Chats saved before schedules got their own reply also hold this shape with
    `status` "SCHEDULED" and the schedule's id in `execution_id`; readers of
    saved messages still treat those as schedules.
    """

    type: ResponseType = ResponseType.EXECUTION_STARTED
    execution_id: str
    graph_id: str
    graph_name: str
    library_agent_id: str | None = None
    library_agent_link: str | None = None
    status: str = "QUEUED"
    # Set when the run was started with save_as_preset=true.
    saved_preset_id: str | None = None


class ScheduleCreatedResponse(ToolResponseBase):
    """A schedule set up, or found already set up: a chat follow-up, or a
    workflow's runs."""

    type: ResponseType = ResponseType.SCHEDULE_CREATED
    schedule_id: str
    next_run_time: str
    is_recurring: bool
    # True when an identical schedule was already set and nothing was added.
    already_scheduled: bool = False
    # A workflow's schedule (run_agent) sets these; a follow-up leaves them out.
    name: str | None = None
    cron: str | None = None
    timezone: str | None = None
    graph_id: str | None = None
    graph_name: str | None = None
    library_agent_id: str | None = None
    library_agent_link: str | None = None
    # Set when the schedule was made with save_as_preset=true.
    saved_preset_id: str | None = None


# Auth/error models
class NeedLoginResponse(ToolResponseBase):
    """Response when login is needed."""

    type: ResponseType = ResponseType.NEED_LOGIN
    agent_info: dict[str, Any] | None = None


class ErrorResponse(ToolResponseBase):
    """Response for errors."""

    type: ResponseType = ResponseType.ERROR
    execution_id: str | None = None
    error: str | None = None
    details: dict[str, Any] | None = None

    def failure_reason(self) -> str:
        # Only a code a tool declares: ``error`` can hold a failure's own words.
        code = self.error
        if code is not None and code in declared_error_codes():
            return code
        return super().failure_reason()


class SubSessionProgressSnapshot(BaseModel):
    """Mid-flight snapshot of a running child session.

    Returned under ``progress`` on :class:`SubSessionStatusResponse` when the
    caller passes ``include_progress=true`` while the sub is still running.
    """

    message_count: int = Field(
        description="Total messages in the sub's ChatSession so far.",
    )
    last_messages: list[dict[str, Any]] = Field(
        default_factory=list,
        description=(
            "Up to the last 5 messages (role + truncated content) from the "
            "sub's ChatSession — lets the agent report intermediate progress."
        ),
    )


class WorkspaceFileInfoData(BaseModel):
    """Workspace file metadata (not a response itself).

    Shared by ``list_workspace_files`` and the ``sub_workspace_files`` manifest
    on :class:`SubSessionStatusResponse` (SECRT-2377). When it describes a file a
    child session wrote, ``path`` is already session-qualified
    (``/sessions/<sub_id>/...``) and can be passed straight to
    ``read_workspace_file(path=...)`` for cross-session retrieval.
    """

    file_id: str
    name: str
    path: str
    mime_type: str
    size_bytes: int


class WorkspaceFolderInfoData(BaseModel):
    """A workspace folder as ``list_workspace_files`` reports it.

    ``file_count`` counts the files directly inside; a subfolder's own files
    are counted on that subfolder.
    """

    folder_id: str
    name: str
    parent_id: str | None = None
    file_count: int


class DelegatedExpertInfo(BaseModel):
    """Identity of the expert a delegated sub-session runs as.

    Set only by ``delegate_to_expert`` (and by polls of a delegated sub), so
    both the model and the ToolChain card can name who is doing the work
    instead of rendering a generic "Subtask".
    """

    id: str
    name: str
    role: str
    avatar_url: str | None = None
    color: str = ""


class SubSessionStatusResponse(ToolResponseBase):
    """Status / result of a child session started by ``run_sub_session``.

    Returned by both ``run_sub_session`` (synchronously when the sub finishes
    within ``wait_for_result``, else with ``status='running'``) and
    ``get_sub_session_result`` when the agent polls.
    """

    type: ResponseType = ResponseType.MCP_TOOL_OUTPUT
    background_task_id: str | None = Field(
        default=None,
        description=(
            "Names a subtask started in the background. No tool takes it; it is not a "
            "``task_id``."
        ),
    )
    task_id: str | None = Field(
        default=None,
        description=(
            "Names a task given to a teammate. Pass it to ``get_sub_session_result`` "
            "to ask for this one, whatever else was given in the same chat."
        ),
    )
    status: Literal[
        "running",
        "completed",
        "cancelled",
        "error",
        "queued",
        "transferred",
        "unconfirmed",
    ] = Field(
        description=(
            "Current state of the child session.  ``queued`` means the "
            "target session already had a turn in flight, so the message was "
            "pushed onto its pending buffer and will be picked up by the "
            "existing turn on its next drain.  ``transferred`` is terminal "
            "for the caller: ``handoff_to_expert`` gave the task away, so no "
            "result is coming back and there is nothing to poll — the "
            "receiving expert now owns it and reports to the user directly.  "
            "``unconfirmed``: nothing has reached the thread and delivery "
            "can't be confirmed; it must not be sent again on that basis."
        ),
    )
    sub_session_id: str = Field(
        description=(
            "Opaque id for this run. Pass to ``get_sub_session_result`` or "
            "``run_sub_session(cancel=true, ...)`` to interact with it."
        ),
    )
    response: str | None = Field(
        default=None,
        description=(
            "Assistant response text when status=completed, or the unfinished "
            "text of a child session that was stopped."
        ),
    )
    sub_autopilot_session_id: str | None = Field(
        default=None,
        description=(
            "The session_id of the child session. Use with "
            "``run_sub_session(..., sub_autopilot_session_id=<this>)`` "
            "to continue it."
        ),
    )
    sub_autopilot_session_link: str | None = Field(
        default=None,
        description=(
            "Relative URL the user can click to open the child session "
            "in the CoPilot UI. Always set when "
            "``sub_autopilot_session_id`` is set."
        ),
    )
    expert: DelegatedExpertInfo | None = Field(
        default=None,
        description=(
            "Teammate the work was delegated to. Set only for "
            "``delegate_to_expert`` runs; None for same-scope child sessions."
        ),
    )
    sub_tool_call_count: int | None = Field(
        default=None,
        description=(
            "How many tool calls the sub made. The calls themselves are not "
            "returned; read the sub's transcript at "
            "``sub_autopilot_session_link``."
        ),
    )
    sub_workspace_files: list[WorkspaceFileInfoData] | None = Field(
        default=None,
        description=(
            "Persistent workspace files the sub wrote during the run. "
            "Populated when status=completed and the sub used "
            "write_workspace_file — lets the parent recover work delivered "
            "via files rather than inline text. Read each via "
            "read_workspace_file(path=<read_path>)."
        ),
    )
    error: str | None = Field(
        default=None,
        description="Error message when status=error.",
    )
    elapsed_seconds: float | None = Field(
        default=None,
        description="How long the child session has been running (or took).",
    )
    progress: SubSessionProgressSnapshot | None = Field(
        default=None,
        description=(
            "Mid-flight progress snapshot. Populated only when "
            "get_sub_session_result is called with include_progress=true "
            "and the sub is still running."
        ),
    )


class InputValidationErrorResponse(ToolResponseBase):
    """Response when run_agent receives unknown input fields."""

    type: ResponseType = ResponseType.INPUT_VALIDATION_ERROR
    unrecognized_fields: list[str] = Field(
        description="List of input field names that were not recognized"
    )
    inputs: dict[str, Any] = Field(
        description="The agent's valid input schema for reference"
    )
    graph_id: str | None = None
    graph_version: int | None = None


# Agent output models
class ExecutionOutputInfo(BaseModel):
    """Summary of a single execution's outputs."""

    execution_id: str
    status: str
    started_at: datetime | None = None
    ended_at: datetime | None = None
    outputs: dict[str, list[Any]]
    inputs_summary: dict[str, Any] | None = None
    node_executions: list[dict[str, Any]] | None = None
    nodes_failed: list[NodeFailureSummary] | None = None
    run_error: str | None = None


class AgentOutputResponse(ToolResponseBase):
    """Response for agent_output tool."""

    type: ResponseType = ResponseType.AGENT_OUTPUT
    agent_name: str
    agent_id: str
    library_agent_id: str | None = None
    library_agent_link: str | None = None
    execution: ExecutionOutputInfo | None = None
    available_executions: list[dict[str, Any]] | None = None
    total_executions: int = 0
    # For a run still going: about when looking again is worth it.
    check_after_seconds: int | None = None


# Business understanding models
class UnderstandingUpdatedResponse(ToolResponseBase):
    """Response for add_understanding tool."""

    type: ResponseType = ResponseType.UNDERSTANDING_UPDATED
    updated_fields: list[str] = Field(default_factory=list)
    current_understanding: dict[str, Any] = Field(default_factory=dict)


SoulFieldName = Literal["identity", "voice_preferences", "boundaries"]


class SoulFieldChange(BaseModel):
    """One field's before/after values for an expert soul edit."""

    field: SoulFieldName
    before: str
    after: str


class ExpertSoulUpdatedResponse(ToolResponseBase):
    """Response for the two-step Soul edit tools.

    Carries the diff so the model must surface exactly what changed. ``applied``
    is False for the update_expert_soul preview (nothing written yet; the
    one-time ``confirmation_id`` references the stored proposal) and True once
    confirm_expert_soul_update saves the edit.
    """

    type: ResponseType = ResponseType.EXPERT_SOUL_UPDATED
    applied: bool = False
    changes: list[SoulFieldChange] = Field(default_factory=list)
    confirmation_id: str | None = None


ExpertChangeKind = Literal["hire", "raise", "update"]


class ExpertChangePreview(BaseModel):
    """The expert a hire/raise proposal would create, exactly as previewed.

    One shape covers both kinds: ``template_id`` is set only for a hire, and
    the charter fields (``about`` / ``boundaries``) only for a raise.
    """

    kind: ExpertChangeKind
    name: str
    role: str = ""
    job_title: str = ""
    tagline: str = ""
    about: str = ""
    boundaries: str = ""
    voice_preferences: str = ""
    weekly_budget: int | None = None
    template_id: str | None = None
    avatar_url: str | None = None
    color: str = ""


class ExpertHandoffTask(BaseModel):
    """The task a hire or new expert was proposed for, handed over when the
    user approves.

    ``title`` is how the user would name it and labels the card's primary
    button; ``brief`` is the task written for the expert, who cannot see the
    chat it came from.
    """

    title: str
    brief: str


class ExpertHandoffOutcome(BaseModel):
    """Whether the task a hire or new expert was approved for reached them.

    ``link`` opens the expert's thread, where the work is happening; it is
    unset when the task did not start.
    """

    title: str
    # ``sent``: on the queue for the expert's thread (a worker picks it up).
    # ``queued``: waiting for one of the user's task slots. ``unconfirmed``:
    # the send raised after it may have reached the broker.
    status: Literal["sent", "queued", "unconfirmed", "failed"]
    sub_session_id: str | None = None
    link: str | None = None
    # Only for ``failed``: nothing reached the expert and sending it again can
    # help. A refusal (paused, out of budget or depth, no free task slot)
    # says itself what has to change first, so it is never retryable.
    retry: bool = False


class ExpertSummary(BaseModel):
    """The expert ``confirm_expert_change`` created — same charter fields as
    the preview, so the card can show the whole thing after the fact."""

    id: str
    name: str
    role: str
    tagline: str | None = None
    about: str = ""
    boundaries: str = ""
    voice_preferences: str = ""
    weekly_budget: int | None = None
    avatar_url: str | None = None
    color: str = ""


class TeamExpertInfo(BaseModel):
    """One roster row returned by ``list_team``."""

    id: str
    name: str
    role: str
    color: str = ""
    avatar_url: str | None = None
    is_paused: bool = False
    workflow_count: int = 0
    # None for an expert session: a teammate's grant count is the owner's view.
    credential_count: int | None = None


class TeamRosterResponse(ToolResponseBase):
    """The user's current expert roster, straight from the DB."""

    type: ResponseType = ResponseType.TEAM_ROSTER
    experts: list[TeamExpertInfo] = Field(default_factory=list)


class NextStepOfferedResponse(ToolResponseBase):
    """The next step stored on the task; the card shows it under the reply."""

    type: ResponseType = ResponseType.NEXT_STEP_OFFERED
    task_id: str
    button: str
    cron: str | None = None


class TeamTaskInfo(BaseModel):
    """One task row returned by ``list_team_tasks``: the record, never the chat."""

    task_id: str
    title: str
    status: str
    expert_id: str | None = None
    expert_name: str
    waiting_on: str | None = None
    standing: str | None = None
    steps_done: int = 0
    steps_total: int = 0
    updated_at: datetime
    finished_at: datetime | None = None


class TeamTasksResponse(ToolResponseBase):
    """The team's open tasks and those finished lately, newest change first."""

    type: ResponseType = ResponseType.TEAM_TASKS
    tasks: list[TeamTaskInfo] = Field(default_factory=list)


class ExpertChatSummary(BaseModel):
    """One chat row returned by ``list_expert_chats``."""

    session_id: str
    expert_id: str
    expert_name: str | None = None
    title: str | None = None
    updated_at: datetime


class ExpertChatListResponse(ToolResponseBase):
    """The user's chats with their hired experts, most recent first.

    ``next_offset`` is the cursor for the next page, set only when one
    exists: a full page is otherwise indistinguishable from the last one.
    """

    type: ResponseType = ResponseType.EXPERT_CHAT_LIST
    chats: list[ExpertChatSummary] = Field(default_factory=list)
    has_more: bool = False
    next_offset: int | None = None


class ExpertChatMessage(BaseModel):
    """One transcript row returned by ``read_expert_chat``."""

    sequence: int
    role: str
    content: str
    created_at: datetime | None = None


class ExpertChatTranscriptResponse(ToolResponseBase):
    """A window of one expert chat, newest page first.

    ``next_before_sequence`` is the cursor for the next (older) page; it is
    the oldest row actually returned, which is not the oldest row fetched
    whenever the character cap dropped rows from the old end.
    """

    type: ResponseType = ResponseType.EXPERT_CHAT_TRANSCRIPT
    chat_session_id: str
    expert_id: str
    expert_name: str | None = None
    title: str | None = None
    messages: list[ExpertChatMessage] = Field(default_factory=list)
    has_more: bool = False
    next_before_sequence: int | None = None


class ConsultingExpertInfo(BaseModel):
    """Identity of the teammate who gave a verdict, for the ToolChain card."""

    id: str
    name: str
    role: str
    avatar_url: str | None = None
    color: str = ""


class ConsultVerdictResponse(ToolResponseBase):
    """One teammate's ruling on another's work, from ``consult_teammate``.

    ``verdict`` is the machine-readable half of ``message`` and the two never
    disagree: the card reads this field, the model reads the fenced prose.
    """

    type: ResponseType = ResponseType.TEAM_CONSULT
    verdict: Literal["pass", "block", "insufficient"]
    reason: str = ""
    quotes: list[str] = Field(default_factory=list)
    reviewer: ConsultingExpertInfo


class SessionSummary(BaseModel):
    """One row of ``find_session`` — enough to decide who to message."""

    session_id: str
    # The id, not the name: resolving names here would import the experts
    # package back into ``copilot.tools`` and close an import cycle. The
    # roster in <team_context> already maps id to name for the model.
    expert_id: str | None = None
    title: str | None = None
    purpose: str | None = None
    # "idle" | "queued" | "running": a running session takes a message into
    # its current turn, an idle one has to be woken.
    status: str
    updated_at: datetime


class SessionListResponse(ToolResponseBase):
    """The caller's own live sessions, from ``find_session``."""

    type: ResponseType = ResponseType.SESSION_LIST
    sessions: list[SessionSummary] = Field(default_factory=list)


class SessionMessageResponse(ToolResponseBase):
    """What ``message_session`` did with the message.

    ``delivery`` is the half the model must read: "injected" reached a turn
    already running and costs nothing extra, "queued" rode a turn already
    waiting, "woke" started one and costs a turn. There is no reply here —
    an answer arrives as its own message.
    """

    type: ResponseType = ResponseType.SESSION_MESSAGE
    delivery: Literal["injected", "queued", "woke"]
    target_session_id: str


class ExpertChangeProposedResponse(ToolResponseBase):
    """Preview returned by ``hire_expert`` / ``raise_expert`` — never a write.

    ``applied`` is always False here; the one-time ``confirmation_id``
    references the proposal stored server-side until the user approves.
    """

    type: ResponseType = ResponseType.EXPERT_CHANGE_PROPOSED
    applied: bool = False
    preview: ExpertChangePreview
    confirmation_id: str
    # Set when the hire or new expert was proposed for a task already in the
    # chat: the card then asks Hire (or Create) and start
    # (``handoff_confirmation_id``) or Not now; the plain ``confirmation_id``
    # is for a user who asks in chat to add them without starting the task.
    handoff: ExpertHandoffTask | None = None
    handoff_confirmation_id: str | None = None


class ExpertChangeAppliedResponse(ToolResponseBase):
    """The expert ``confirm_expert_change`` actually created."""

    type: ResponseType = ResponseType.EXPERT_CHANGE_APPLIED
    applied: bool = True
    kind: ExpertChangeKind
    expert: ExpertSummary
    failed_workflows: list[str] = Field(default_factory=list)
    # Only for a hire or new expert approved together with its task.
    handoff: ExpertHandoffOutcome | None = None


# Agent generation models
class ClarifyingQuestion(BaseModel):
    """A question that needs user clarification."""

    question: str
    keyword: str
    example: str | None = None
    options: list[str] = Field(default_factory=list)
    # Several of `options` may be picked. Only ever set alongside options:
    # there is nothing to multi-select in a free-text question.
    allow_multiple: bool = False


class AgentPreviewResponse(ToolResponseBase):
    """Response for previewing a generated agent before saving."""

    type: ResponseType = ResponseType.AGENT_BUILDER_PREVIEW
    agent_json: dict[str, Any]
    agent_name: str
    description: str
    node_count: int
    link_count: int = 0


class AgentSavedResponse(ToolResponseBase):
    """Response when an agent is saved to the library."""

    type: ResponseType = ResponseType.AGENT_BUILDER_SAVED
    agent_id: str
    agent_name: str
    graph_version: int | None = None
    library_agent_id: str
    library_agent_link: str
    agent_page_link: str  # Link to the agent builder/editor page


class ClarificationNeededResponse(ToolResponseBase):
    """Response when the LLM needs more information from the user."""

    type: ResponseType = ResponseType.AGENT_BUILDER_CLARIFICATION_NEEDED
    questions: list[ClarifyingQuestion] = Field(default_factory=list)


class ExpertOnboardingStep(BaseModel):
    """One step of a freshly hired expert's intake card."""

    question: str
    keyword: str
    # Tappable answers. The card always offers a free-text escape as well, so
    # an empty list simply means "this one is open-ended".
    options: list[str] = Field(default_factory=list)
    # Several of `options` may be picked. Only ever set alongside options:
    # there is nothing to multi-select in a free-text question.
    allow_multiple: bool = False


class ExpertOnboardingResponse(ToolResponseBase):
    """The intake card a freshly hired expert opens its first turn with."""

    type: ResponseType = ResponseType.EXPERT_ONBOARDING
    expert_id: str
    greeting: str
    steps: list[ExpertOnboardingStep] = Field(default_factory=list)


class FeedbackPromptToolResponse(ToolResponseBase):
    """A work check or mistake card, or the news that none will appear."""

    type: ResponseType = ResponseType.FEEDBACK_PROMPT
    kind: FeedbackPromptKind
    prompt_id: str | None = None
    is_first: bool = False


class SuggestedGoalResponse(ToolResponseBase):
    """Response when the goal needs refinement with a suggested alternative."""

    type: ResponseType = ResponseType.SUGGESTED_GOAL
    suggested_goal: str = Field(description="The suggested alternative goal")
    reason: str = Field(
        default="", description="Why the original goal needs refinement"
    )
    original_goal: str = Field(
        default="", description="The user's original goal for context"
    )
    goal_type: Literal["vague", "unachievable"] = Field(
        default="vague", description="Type: 'vague' or 'unachievable'"
    )


# Documentation search models
class DocSearchResult(BaseModel):
    """A single documentation search result."""

    title: str
    path: str
    section: str
    snippet: str  # Short excerpt for UI display
    score: float
    doc_url: str | None = None


class DocSearchResultsResponse(ToolResponseBase):
    """Response for search_docs tool."""

    type: ResponseType = ResponseType.DOC_SEARCH_RESULTS
    results: list[DocSearchResult]
    count: int
    query: str


class DocPageResponse(ToolResponseBase):
    """Response for get_doc_page tool."""

    type: ResponseType = ResponseType.DOC_PAGE
    title: str
    path: str
    content: str  # Full document content
    doc_url: str | None = None


# Block models
class BlockInputFieldInfo(BaseModel):
    """Information about a block input field."""

    name: str
    type: str
    description: str = ""
    required: bool = False
    default: Any | None = None


class BlockInfoSummary(BaseModel):
    """Summary of a block for search results."""

    id: str
    name: str
    description: str
    categories: list[str]
    input_schema: dict[str, Any] = Field(
        default_factory=dict,
        description="Full JSON schema for block inputs",
    )
    output_schema: dict[str, Any] = Field(
        default_factory=dict,
        description="Full JSON schema for block outputs",
    )
    static_output: bool = Field(
        default=False,
        description="Whether the block produces output without needing input",
    )
    required_inputs: list[BlockInputFieldInfo] = Field(
        default_factory=list,
        description="List of input fields for this block",
    )
    provider: str | None = Field(
        default=None,
        description="Integration provider slug when the block uses exactly "
        "one provider (e.g. 'google', 'discord'); used for provider icons "
        "in the chat UI",
    )


class BlockListResponse(ToolResponseBase):
    """Response for a block search (find_capability / legacy find_block)."""

    type: ResponseType = ResponseType.BLOCK_LIST
    blocks: list[BlockInfoSummary]
    count: int
    query: str
    usage_hint: str = Field(
        default="To execute a block, call run_capability with id set to the block's "
        "'id' field and input containing the fields listed in required_inputs."
    )


class CapabilityListResponse(ToolResponseBase):
    """Ranked capabilities for a ``find_capability`` query.  Each entry is a
    compact listing (id, name, purpose, kind, class, connected)."""

    type: ResponseType = ResponseType.CAPABILITY_LIST
    query: str
    capabilities: list[dict[str, Any]]
    count: int
    # Generic primitives offered when the query named a service.
    fallback: list[dict[str, Any]] = Field(default_factory=list)
    # Connected or better-covering entries a ``kind`` filter hid.
    other_kinds: list[dict[str, Any]] = Field(default_factory=list)
    # Tool gateways that may cover the query, each with ``how`` to use it.
    gateways: list[dict[str, Any]] = Field(default_factory=list)
    service: str | None = None


class CapabilityDetailsResponse(ToolResponseBase):
    """Schema for one capability whose implementation is a platform tool.
    Blocks and MCP servers describe themselves with their existing
    ``block_details`` / ``mcp_tools_discovered`` responses."""

    type: ResponseType = ResponseType.CAPABILITY_DETAILS
    capability: dict[str, Any]
    parameters: dict[str, Any] = Field(default_factory=dict)


class BlockDetails(BaseModel):
    """Detailed block information."""

    id: str
    name: str
    description: str
    inputs: dict[str, Any] = {}
    outputs: dict[str, Any] = {}
    credentials: list[CredentialsMetaInput] = []


class BlockDetailsResponse(ToolResponseBase):
    """Response for block details (describe_capability / first run attempt)."""

    type: ResponseType = ResponseType.BLOCK_DETAILS
    block: BlockDetails
    user_authenticated: bool = False


class BlockOutputResponse(ToolResponseBase):
    """Response for a block run via run_capability."""

    type: ResponseType = ResponseType.BLOCK_OUTPUT
    block_id: str
    block_name: str
    outputs: dict[str, list[Any]]
    provider: str | None = None
    success: bool = True
    is_dry_run: bool | None = (
        None  # only set to True on dry-run; omitted in normal runs
    )

    @property
    def holds_google_data(self) -> bool:
        return self.provider == ProviderName.GOOGLE.value or self._google_data


class ReviewRequiredResponse(ToolResponseBase):
    """Response when a block requires human review before execution.

    The chat mounts the approval card from this output, and the card reads the
    input from the review itself, so ``input_data`` is a preview: long values
    are replaced by their size, which keeps the output short enough that it is
    never digested into something the chat cannot recognise.
    """

    type: ResponseType = ResponseType.REVIEW_REQUIRED
    block_id: str
    block_name: str
    review_id: str = Field(description="The review ID for tracking approval status")
    input_data: dict[str, Any] = Field(
        description="The input data that requires review"
    )
    input_preview: bool | None = Field(
        default=None,
        description="Set when long input values are shown as their size; the review holds them whole.",
    )

    @model_validator(mode="after")
    def stream_a_preview(self) -> "ReviewRequiredResponse":
        preview = preview_input(self.input_data)
        if preview != self.input_data:
            self.input_data = preview
            self.input_preview = True
        return self


class ApprovalRequiredResponse(ToolResponseBase):
    """An action the auto-mode gate parked for the user to approve; with a
    ``review_id`` it mounts the chat's approval card. ``stopped`` says why one was
    sent back to the assistant with no card."""

    type: ResponseType = ResponseType.APPROVAL_REQUIRED
    tool_name: str
    reason: str
    review_id: str | None = None
    stopped: Stopped | None = None
    # The chain row's label, from the same table as the card's headline.
    ask: str | None = None
    object: str | None = None


class WebFetchResponse(ToolResponseBase):
    """Response for web_fetch tool."""

    type: ResponseType = ResponseType.WEB_FETCH
    url: str
    status_code: int
    content_type: str
    content: str
    title: str | None = None
    content_length: int = Field(
        default=0,
        description="Original response body size in bytes",
    )
    truncated: bool = False


class LastResultResponse(ToolResponseBase):
    """Response for read_last_result tool."""

    type: ResponseType = ResponseType.LAST_RESULT
    result: str
    written_at: datetime


class WebSearchResult(BaseModel):
    """One source in a web_search tool response.  ``n`` is the number the
    answer cites it by, as ``[n]``."""

    n: int
    title: str
    url: str


class WebSearchResponse(ToolResponseBase):
    """Response for web_search tool — mirrors the shape of the SDK's
    native ``WebSearch`` tool so the LLM sees a consistent interface
    regardless of which path dispatched the call."""

    type: ResponseType = ResponseType.WEB_SEARCH
    query: str
    # Web-grounded synthesised answer the search provider wrote from
    # fresh page content.  The LLM caller should read this directly
    # instead of re-fetching each citation URL — many sites are
    # bot-protected and ``web_fetch`` won't get through.  Empty string
    # when the provider returned only citations.
    answer: str = ""
    results: list[WebSearchResult] = Field(default_factory=list)
    search_requests: int = 0


class BashExecResponse(ToolResponseBase):
    """Response for bash_exec tool."""

    type: ResponseType = ResponseType.BASH_EXEC
    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool = False
    output_truncated: bool = False


class DesktopStreamToolResponse(ToolResponseBase):
    """Response for start_desktop: an embeddable live desktop stream.

    ``desktop_stream`` carries the same shape the desktop blocks emit
    (kind/url/provider/sandbox_id/requires_auth). The copilot chat renders it
    through DesktopStreamRenderer via ToolResult's ``start_desktop`` card, and
    every surface that consults the output-renderer registry (block outputs,
    attachments) embeds it the same way.
    """

    type: ResponseType = ResponseType.DESKTOP_STREAM
    desktop_stream: dict


# Feature request models
class FeatureRequestInfo(BaseModel):
    """Information about a feature request issue."""

    id: str
    identifier: str
    title: str


class FeatureRequestSearchResponse(ToolResponseBase):
    """Response for search_feature_requests tool."""

    type: ResponseType = ResponseType.FEATURE_REQUEST_SEARCH
    results: list[FeatureRequestInfo]
    count: int
    query: str


class FeatureRequestCreatedResponse(ToolResponseBase):
    """Response for create_feature_request tool."""

    type: ResponseType = ResponseType.FEATURE_REQUEST_CREATED
    issue_id: str
    issue_identifier: str
    issue_title: str
    issue_url: str
    is_new_issue: bool  # False if added to existing
    customer_name: str


# MCP tool models
class MCPToolInfo(BaseModel):
    """Information about a single MCP tool discovered from a server."""

    name: str
    description: str
    params: str | None = Field(
        default=None,
        description="Compact argument summary: top-level input field names, "
        "required ones marked with *.",
    )
    input_schema: dict[str, Any] | None = Field(
        default=None,
        description="The tool's input schema; filled only when one tool is "
        "described.",
    )


class MCPToolsDiscoveredResponse(ToolResponseBase):
    """Response when MCP tools are discovered from a server (agent-internal)."""

    type: ResponseType = ResponseType.MCP_TOOLS_DISCOVERED
    server_url: str
    tools: list[MCPToolInfo]
    listing: Literal["all", "names", "search", "tool"] = "all"
    total_tools: int | None = None
    tool_names: list[str] | None = None
    query: str | None = None


class MCPToolOutputResponse(ToolResponseBase):
    """Response after executing an MCP tool."""

    type: ResponseType = ResponseType.MCP_TOOL_OUTPUT
    server_url: str
    tool_name: str
    result: Any = None
    success: bool = True


# Agent-browser multi-step automation models


class BrowserNavigateResponse(ToolResponseBase):
    """Response for browser_navigate tool."""

    type: ResponseType = ResponseType.BROWSER_NAVIGATE
    url: str
    title: str
    snapshot: str  # Interactive accessibility tree with @ref IDs


class BrowserActResponse(ToolResponseBase):
    """Response for browser_act tool."""

    type: ResponseType = ResponseType.BROWSER_ACT
    action: str
    current_url: str = ""
    snapshot: str  # Updated accessibility tree after the action


class BrowserScreenshotResponse(ToolResponseBase):
    """Response for browser_screenshot tool."""

    type: ResponseType = ResponseType.BROWSER_SCREENSHOT
    file_id: str  # Workspace file ID — use read_workspace_file to retrieve
    filename: str


class DesktopBrowserResponse(ToolResponseBase):
    """Response for desktop_browser: one receipt per action, then where the
    page is and its snapshot, whose refs are valid only with ``ref_scope``."""

    type: ResponseType = ResponseType.DESKTOP_BROWSER
    # First, so a long response cut short still carries what the next call
    # needs.
    ref_scope: str | None = None
    url: str = ""
    title: str = ""
    receipts: list[dict[str, Any]]
    # What the page put in the way: a dialog, or why it could not be read.
    page_notes: list[str] = Field(default_factory=list)
    snapshot: str = ""
    screenshot_file_id: str | None = None


# Agent generation tool response models


class ValidationResultResponse(ToolResponseBase):
    """Response for validate_agent_graph tool."""

    type: ResponseType = ResponseType.AGENT_BUILDER_VALIDATION_RESULT
    valid: bool
    errors: list[str] = Field(default_factory=list)
    error_count: int = 0


class FixResultResponse(ToolResponseBase):
    """Response for fix_agent_graph tool."""

    type: ResponseType = ResponseType.AGENT_BUILDER_FIX_RESULT
    # None when the fixed JSON was written to a workspace file instead
    # (see fixed_agent_ref + fix_diff).
    fixed_agent_json: dict[str, Any] | None = None
    fixed_agent_ref: str | None = None
    fix_diff: str | None = None
    fixes_applied: list[str] = Field(default_factory=list)
    fix_count: int = 0
    valid_after_fix: bool = False
    remaining_errors: list[str] = Field(default_factory=list)


# Folder management models


class FolderAgentSummary(BaseModel):
    """Lightweight agent info for folder listings."""

    id: str
    name: str
    description: str = ""


class FolderInfo(BaseModel):
    """Information about a folder."""

    id: str
    name: str
    parent_id: str | None = None
    icon: str | None = None
    color: str | None = None
    agent_count: int = 0
    subfolder_count: int = 0
    agents: list[FolderAgentSummary] | None = None


class FolderTreeInfo(FolderInfo):
    """Folder with nested children for tree display."""

    children: list["FolderTreeInfo"] = []


class FolderCreatedResponse(ToolResponseBase):
    """Response when a folder is created."""

    type: ResponseType = ResponseType.FOLDER_CREATED
    folder: FolderInfo


class FolderListResponse(ToolResponseBase):
    """Response for listing folders."""

    type: ResponseType = ResponseType.FOLDER_LIST
    folders: list[FolderInfo] = Field(default_factory=list)
    tree: list[FolderTreeInfo] | None = None
    root_agents: list[FolderAgentSummary] | None = None
    count: int = 0


class FolderUpdatedResponse(ToolResponseBase):
    """Response when a folder is updated."""

    type: ResponseType = ResponseType.FOLDER_UPDATED
    folder: FolderInfo


class FolderMovedResponse(ToolResponseBase):
    """Response when a folder is moved."""

    type: ResponseType = ResponseType.FOLDER_MOVED
    folder: FolderInfo
    target_parent_id: str | None = None


class FolderDeletedResponse(ToolResponseBase):
    """Response when a folder is deleted."""

    type: ResponseType = ResponseType.FOLDER_DELETED
    folder_id: str


class AgentsMovedToFolderResponse(ToolResponseBase):
    """Response when agents are moved to a folder."""

    type: ResponseType = ResponseType.AGENTS_MOVED_TO_FOLDER
    agent_ids: list[str]
    agent_names: list[str] = []
    folder_id: str | None = None
    count: int = 0


# Task decomposition models


class DecompositionStepModel(BaseModel):
    """A single step in a decomposed agent-building plan."""

    step_id: str = Field(description="Unique step identifier, e.g. 'step_1'")
    description: str = Field(
        description=(
            "Plain-English description of what this step does for the user. "
            "Do not put block class names or wiring verbs here — block_name "
            "and action carry that technical detail."
        )
    )
    action: str = Field(
        description="Action type: 'add_block', 'connect_blocks', 'configure', etc."
    )
    block_name: str | None = Field(
        default=None, description="Block being added, if applicable"
    )
    status: str = Field(
        default="pending",
        description="Step status: pending, in_progress, completed, failed",
    )


class TaskDecompositionResponse(ToolResponseBase):
    """Response for decompose_goal tool — shows the plan to the user."""

    type: ResponseType = ResponseType.TASK_DECOMPOSITION
    goal: str = Field(description="The original user goal")
    steps: list[DecompositionStepModel]
    step_count: int = Field(
        default=0, description="Number of steps (auto-derived from steps list)"
    )

    @model_validator(mode="after")
    def sync_step_count(self) -> "TaskDecompositionResponse":
        self.step_count = len(self.steps)
        return self


# --- Graphiti memory responses ---


class MemoryStoreResponse(ToolResponseBase):
    """Response when a memory is stored."""

    type: ResponseType = ResponseType.MEMORY_STORE
    memory_name: str


class MemorySearchResponse(ToolResponseBase):
    """Response when memories are searched."""

    type: ResponseType = ResponseType.MEMORY_SEARCH
    facts: list[str] = Field(default_factory=list)
    recent_episodes: list[str] = Field(default_factory=list)


class MemoryForgetCandidatesResponse(ToolResponseBase):
    """Response with candidate memories to forget."""

    type: ResponseType = ResponseType.MEMORY_FORGET_CANDIDATES
    candidates: list[dict[str, str]] = Field(default_factory=list)


class MemoryForgetConfirmResponse(ToolResponseBase):
    """Response after deleting specific memory edges."""

    type: ResponseType = ResponseType.MEMORY_FORGET_CONFIRM
    deleted_uuids: list[str] = Field(default_factory=list)
    # Facts the dream derived from the deleted ones, retracted with them
    # (``graphiti/recall_cascade.py``).
    derived_uuids: list[str] = Field(default_factory=list)
    # Requested uuids already erased by an earlier hard forget whose cascade
    # this one went on with (``graphiti/recall_forget.py``).
    resumed_uuids: list[str] = Field(default_factory=list)
    failed_uuids: list[str] = Field(default_factory=list)
    failures: list[MemoryForgetFailure] = Field(default_factory=list)


# --- Planning ---


class TodoItem(BaseModel):
    """One entry in a ``TodoWrite`` checklist.

    Mirrors the schema used by Claude Code's built-in ``TodoWrite`` tool so
    the frontend's ``GenericTool`` accordion renders baseline-emitted todos
    identically to SDK-emitted ones.
    """

    content: str = Field(description="Imperative description of the task.")
    activeForm: str = Field(
        description="Present-continuous form shown while the task is running.",
    )
    status: Literal["pending", "in_progress", "completed"] = Field(
        default="pending",
    )


class TodoWriteResponse(ToolResponseBase):
    """Ack returned by ``TodoWrite``.

    The tool is effectively stateless — the authoritative task list lives in
    the assistant's latest tool-call arguments, which are replayed from the
    transcript on each turn. The tool output only needs to confirm that the
    update was accepted so the model can proceed.
    """

    type: ResponseType = ResponseType.TODO_WRITE
    todos: list[TodoItem] = Field(default_factory=list)


class InterviewEndedResponse(ToolResponseBase):
    """Response from ``end_interview``: the onboarding interview is closed,
    and its team starts on ``first_task``."""

    type: ResponseType = ResponseType.INTERVIEW_ENDED
    first_task: str


class PlatformInfoResponse(ToolResponseBase):
    """Response from the ``get_platform_info`` tool."""

    type: ResponseType = ResponseType.PLATFORM_INFO
    topic: str
    tier: str | None = None
    billing_url: str | None = "/settings/billing"


# --- Chat-platform proactive output (Discord today; Slack/Telegram later) ---


class ChatPlatformChannelSummary(BaseModel):
    """A channel the bot can post to on the user's behalf."""

    id: str
    name: str
    server_id: str
    server_name: str | None = None


class ChatPlatformChannelListResponse(ToolResponseBase):
    """Response for the ``list_chat_platform_channels`` tool."""

    type: ResponseType = ResponseType.CHAT_PLATFORM_CHANNEL_LIST
    platform: str
    channels: list[ChatPlatformChannelSummary] = Field(default_factory=list)
    count: int = 0


class ChatPlatformPostedResponse(ToolResponseBase):
    """Response after the bot posts a message, creates a thread, or DMs."""

    type: ResponseType = ResponseType.CHAT_PLATFORM_POSTED
    platform: str
    kind: Literal["message", "thread", "dm"]
    channel_id: str
    ref_id: str | None = None
    url: str | None = None


class ChatPlatformEditedResponse(ToolResponseBase):
    """Response after the bot edits a message it previously posted."""

    type: ResponseType = ResponseType.CHAT_PLATFORM_EDITED
    platform: str
    channel_id: str
    ref_id: str
