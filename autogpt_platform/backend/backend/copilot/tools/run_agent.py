"""Unified tool for agent operations with automatic state detection."""

import logging
import uuid
from contextvars import ContextVar
from typing import Any

from prisma.enums import APIKeyPermission
from pydantic import BaseModel, Field, ValidationError, field_validator

from backend.api.features.library.model import (
    LibraryAgent,
    LibraryAgentPreset,
    LibraryAgentPresetCreatable,
)
from backend.copilot.config import ChatConfig
from backend.copilot.constants import MAX_TOOL_WAIT_SECONDS
from backend.copilot.context import get_current_permissions, is_unattended_turn
from backend.copilot.gate.subject import (
    NO_OP,
    Subject,
    graph_cost_credits,
    workflow_subject,
)
from backend.copilot.gate.unwatched import (
    why_workflow_not_now,
    why_workflow_not_unwatched,
)
from backend.copilot.gate.workflow import awaiting_whom, card_chat_for_run
from backend.copilot.model import ChatSession
from backend.copilot.permissions import denied_graph_providers
from backend.copilot.providers import SUPPORTED_PROVIDERS
from backend.copilot.session_permissions import is_unwatched_run
from backend.copilot.tool_display import emit_tool_display_name
from backend.copilot.tracking import track_chat_outcome
from backend.copilot.tree import charge_credits
from backend.copilot.unwatched_run import NOT_IN_A_ROUTINES_RUN
from backend.data.db_accessors import (
    execution_db,
    graph_db,
    library_db,
    orgs_db,
    user_db,
)
from backend.data.execution import (
    ExecutionStatus,
    ExecutionTrigger,
    GraphExecutionWithNodes,
)
from backend.data.graph import GraphModel, missing_inputs, unknown_inputs
from backend.data.model import CredentialsMetaInput
from backend.data.schedule import MAX_SCHEDULE_NAME_LENGTH
from backend.data.tenancy import ResourceAccess
from backend.executor import utils as execution_utils
from backend.executor.utils import is_credential_validation_error_message
from backend.integrations.credential_scope import acting_team_expert
from backend.util.clients import get_database_manager_async_client, get_scheduler_client
from backend.util.exceptions import (
    BlockDisabledError,
    ConflictError,
    DatabaseError,
    ExpertNotFoundError,
    ExpertRunPausedError,
    GraphValidationError,
    InvalidInputError,
    MissingConfigError,
    NotFoundError,
    OrgAccessRefusedError,
    ScheduleCreatorAccessRevoked,
    UserPaywalledError,
)
from backend.util.tenancy_urls import library_agent_path
from backend.util.timezone_utils import (
    convert_utc_time_to_user_timezone,
    get_user_timezone_or_utc,
    validate_timezone,
)

from .base import GATE_APPROVED, GATE_DECIDED, BaseTool, parameters_without
from .capability_gates import gate_denied, gate_denied_error
from .execution_utils import (
    NodeFailureSummary,
    build_run_health_warning,
    get_execution_outputs,
    summarize_node_failures,
    wait_for_execution,
)
from .expert_scope import (
    annotate_expert_grants,
    provider_slug,
    require_installed_workflow,
    resolve_credential_scope,
    session_workflow_scope,
    ungranted_credential_hint,
)
from .external_scope import in_tenant
from .helpers import (
    get_inputs_from_schema,
    get_picker_inputs_from_schema,
    unattended_missing_credentials_error,
)
from .models import (
    AgentDetails,
    AgentDetailsResponse,
    AgentOutputResponse,
    ErrorResponse,
    ExecutionOptions,
    ExecutionOutputInfo,
    ExecutionStartedResponse,
    InputValidationErrorResponse,
    ScheduleCreatedResponse,
    SetupInfo,
    SetupRequirementsResponse,
    ToolResponseBase,
    UserReadiness,
)
from .schedule_duplicates import find_duplicate_graph_schedule
from .utils import (
    build_missing_credentials_from_graph,
    chat_tenancy,
    extract_credentials_from_schema,
    fetch_graph_from_store_slug,
    get_or_create_library_agent,
    match_user_credentials_to_graph,
    own_workflow_outside_tenant,
    workflow_in_another_organization,
)

logger = logging.getLogger(__name__)
config = ChatConfig()

# The graph the gate resolved for this call, so ``_execute`` fetches it only once.
_GATE_RESOLVED: ContextVar[
    tuple[
        tuple[str, str, str, str, str | None, str | None],
        str,
        GraphModel | None,
        LibraryAgent | None,
    ]
    | None
] = ContextVar("run_agent_gate_resolved", default=None)


async def _safe_link_to_chat_share(session_id: str, execution_id: str) -> None:
    """Best-effort client-side wrapper around the chat-share auto-link hook.

    The server-side function ``link_new_execution_to_chat_share`` has its
    own try/except (db.py) so server-raised exceptions never bubble.  But
    the call goes over the DatabaseManager RPC boundary, and transport-
    layer failures (``ClientNotConnectedError``, RabbitMQ flap, retry
    exhaustion) raise CLIENT-side — before the wrapped function runs.

    Six callsites in this file dispatch the hook from inside ``run_agent``,
    which must never crash because the wrapper SDK turns an orphan
    ``tool_use`` into "The model returned an empty response."  So catch
    everything here and log; the owner can recover by re-toggling share
    (``_collect_execution_ids_from_messages`` backfills at re-enable time).
    """
    try:
        await get_database_manager_async_client().link_new_execution_to_chat_share(
            session_id=session_id, execution_id=execution_id
        )
    except Exception:
        logger.warning(
            "link_new_execution_to_chat_share RPC failed for session=%s "
            "execution=%s; owner can re-share to recover",
            session_id,
            execution_id,
            exc_info=True,
        )


# Constants for response messages
MSG_DO_NOT_RUN_AGAIN = "Do not run again unless explicitly requested."
MSG_DO_NOT_SCHEDULE_AGAIN = "Do not schedule again unless explicitly requested."
MSG_ASK_USER_FOR_VALUES = (
    "Ask the user what values to use, or call again with use_defaults=true "
    "to run with default values."
)
MSG_WHAT_VALUES_TO_USE = (
    "What values would you like to use, or would you like to run with defaults?"
)


class RunAgentInput(BaseModel):
    """Input parameters for the run_agent tool."""

    username_agent_slug: str = ""
    library_agent_id: str = ""
    preset_id: str = ""
    inputs: dict[str, Any] = Field(default_factory=dict)
    use_defaults: bool = False
    schedule_name: str = ""
    cron: str = ""
    timezone: str = ""
    wait_for_result: int = Field(default=0, ge=0, le=MAX_TOOL_WAIT_SECONDS)
    dry_run: bool = Field(default=False)
    save_as_preset: bool = False
    preset_name: str = ""
    preset_description: str = ""

    @field_validator(
        "username_agent_slug",
        "library_agent_id",
        "preset_id",
        "schedule_name",
        "cron",
        "timezone",
        "preset_name",
        mode="before",
    )
    @classmethod
    def strip_strings(cls, v: Any) -> Any:
        """Strip whitespace from string fields."""
        return v.strip() if isinstance(v, str) else v


class RunAgentTool(BaseTool):
    """Unified tool for agent operations with automatic state detection.

    The tool automatically determines what to do based on provided parameters:
    1. Fetches agent details (always, silently)
    2. Checks if required inputs are provided
    3. Checks if user has required credentials
    4. Runs immediately OR schedules (if cron is provided)

    The response tells the caller what's missing or confirms execution.
    """

    has_gate_subject = True

    @property
    def name(self) -> str:
        return "run_agent"

    async def gate_subject(
        self, user_id: str, session: ChatSession, args: dict[str, Any]
    ) -> Subject | None:
        """The workflow this call runs, with its sub-graphs; NO_OP where nothing
        runs: a dry run, a trigger workflow (which only returns its trigger
        details), or a call ``_execute`` refuses before looking anything up."""
        try:
            params = RunAgentInput(**args)
        except ValidationError:
            return NO_OP
        if params.dry_run or session.dry_run or _not_for_team_experts(params):
            return NO_OP
        try:
            if params.preset_id:
                preset, graph = await _preset_graph(user_id, session, params.preset_id)
                # No such preset for this chat: the run refuses, so nothing asks.
                if preset is None:
                    return NO_OP
            else:
                key = _call_key(user_id, session, params)
                await _bind_builder_graph(user_id, session, params)
                if not _names_an_agent(params):
                    return NO_OP
                graph, library_agent = await _agent_graph(user_id, session, params)
                _GATE_RESOLVED.set((key, params.library_agent_id, graph, library_agent))
        except InAnotherOrganizationError:
            return NO_OP  # the run refuses it
        if graph is None:
            # A miss must not run ungated; the tool's own effect asks.
            return None
        if graph.has_external_trigger:
            return NO_OP
        if not params.preset_id and _asks_for_inputs(graph, params):
            return NO_OP  # the run answers with the inputs it needs
        return workflow_subject(
            graph,
            schedules=bool(params.schedule_name or params.cron),
            saves_preset=params.save_as_preset,
        )

    @property
    def allow_external_use(self):
        return True, [APIKeyPermission.RUN_AGENT]

    @property
    def external_parameters(self) -> dict[str, Any]:
        # Presets aren't part of the v2 surface and have no API-key permission.
        # An external caller polls view_agent_output rather than holding a
        # request (and an event-bus connection) open while the run finishes.
        # A dry run bills no credits but runs models on the platform's key, an
        # orchestrator block for real, and the usage allowance doesn't see all
        # of that spend.
        return parameters_without(
            self.parameters, "preset_id", "wait_for_result", "dry_run"
        )

    def external_permissions(self, args: dict[str, Any]) -> list[APIKeyPermission]:
        needed = []
        # Either one switches to scheduling (`_execute`), which the REST
        # schedule endpoint guards with WRITE_SCHEDULE on top of RUN_AGENT.
        if args.get("schedule_name") or args.get("cron"):
            needed.append(APIKeyPermission.WRITE_SCHEDULE)
        # A marketplace agent not yet in the library is added to it to run.
        if args.get("username_agent_slug"):
            needed.append(APIKeyPermission.WRITE_LIBRARY)
        return needed

    @property
    def description(self) -> str:
        return (
            "Run or schedule an agent. Automatically checks inputs and credentials "
            "and surfaces the inline credentials-setup card if anything is missing — "
            "do NOT redirect to the Builder for credential setup. "
            "Identify by username_agent_slug ('user/agent') or library_agent_id. "
            "For scheduling, provide schedule_name + cron. To run a saved preset, "
            "pass preset_id (alone). Pass save_as_preset=true (+ preset_name) to save "
            "these inputs as a reusable preset while running."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "username_agent_slug": {
                    "type": "string",
                    "description": "Marketplace format 'username/agent-name'.",
                    "title": "Marketplace workflow",
                },
                "library_agent_id": {
                    "type": "string",
                    "description": "Library agent ID or graph ID from your library.",
                    "entity": "agent_or_graph",
                },
                "preset_id": {
                    "type": "string",
                    "description": (
                        "Run a saved preset by ID (uses its stored inputs + "
                        "credentials; 'inputs' override individual fields). Use "
                        "alone — not with an agent identifier or save_as_preset."
                    ),
                    "entity": "preset",
                },
                "inputs": {
                    "type": "object",
                    "description": "Input values for the agent.",
                    "additionalProperties": True,
                },
                "use_defaults": {
                    "type": "boolean",
                    "description": "Run with default values (confirm with user first).",
                    "title": "Uses default inputs",
                },
                "schedule_name": {
                    "type": "string",
                    "description": "Name for scheduled execution. Providing this triggers scheduling mode (also requires cron).",
                    "title": "Schedule",
                },
                "cron": {
                    "type": "string",
                    "description": "Cron expression (min hour day month weekday).",
                    "title": "Repeats",
                    "format": "cron",
                },
                "timezone": {
                    "type": "string",
                    "description": "IANA timezone for the cron expression. Omit to use the user's configured timezone.",
                },
                "wait_for_result": {
                    "type": "integer",
                    "description": (
                        f"Seconds to wait (0-{MAX_TOOL_WAIT_SECONDS}). "
                        "0 = fire-and-forget (returns execution_id). "
                        ">0 blocks for final status/outputs, plus "
                        "node_executions when dry_run. "
                        "Prefer 120 for dry-run, 0 for real runs."
                    ),
                    "minimum": 0,
                    "maximum": MAX_TOOL_WAIT_SECONDS,
                    "title": "Waits up to",
                    "format": "seconds",
                },
                "dry_run": {
                    "type": "boolean",
                    "description": "Simulate the agent run without executing real actions (default: false). Use when testing agent behaviour or when the user explicitly asks for a dry run.",
                },
            },
            "required": [],
        }

    @property
    def requires_auth(self) -> bool:
        """All operations require authentication."""
        return True

    def additional_resource_accesses(self, **kwargs) -> tuple[ResourceAccess, ...]:
        if (
            kwargs.get("schedule_name")
            or kwargs.get("cron")
            or kwargs.get("save_as_preset")
        ):
            return ("create",)
        return ()

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        **kwargs,
    ) -> ToolResponseBase:
        """Execute the tool with automatic state detection.

        Note: This tool accepts **kwargs and delegates to RunAgentInput for
        validation because the parameter set is complex with cross-field
        validators defined in the Pydantic model.
        """
        # The gate's markers are not the model's to set; no step of the run
        # pauses for them, so they are dropped here.
        kwargs.pop(GATE_APPROVED, None)
        kwargs.pop(GATE_DECIDED, None)
        params = RunAgentInput(**kwargs)
        # Session-level dry_run forces all runs to be dry. In normal sessions
        # the LLM may still request dry_run=True on individual calls.
        if session.dry_run:
            params.dry_run = True
        session_id = session.session_id
        if params.dry_run and is_unwatched_run(session):
            return _not_in_a_run(_NO_TRIAL, session_id)
        if _not_for_team_experts(params):
            return ErrorResponse(
                message=(
                    "An expert a team owns can run a workflow now, but can't "
                    "schedule one, or use or save a preset. Say so plainly."
                ),
                error="not_for_team_experts",
                session_id=session_id,
            )

        # Running a saved preset is a distinct path (uses the preset's stored
        # graph + inputs + credentials). Handle it before agent-identifier
        # resolution below.
        if params.preset_id:
            return await self._handle_preset_run(user_id, session, params)

        resolved = _GATE_RESOLVED.get()
        _GATE_RESOLVED.set(None)
        if resolved is None or resolved[0] != _call_key(user_id or "", session, params):
            resolved = None
            if user_id:
                await _bind_builder_graph(user_id, session, params)
        elif resolved[1]:
            params.library_agent_id = resolved[1]
        builder_graph_id = session.metadata.builder_graph_id
        has_library_id = bool(params.library_agent_id)

        if not _names_an_agent(params):
            return ErrorResponse(
                message=(
                    "Please provide either a username_agent_slug "
                    "(format 'username/agent-name') or a library_agent_id"
                ),
                error="missing_identifier",
                session_id=session_id,
            ).from_outside()

        # Auth is required
        if not user_id:
            return ErrorResponse(
                message="Authentication required. Please sign in to use this tool.",
                session_id=session_id,
            ).from_outside()

        # Determine if this is a schedule request
        is_schedule = bool(params.schedule_name or params.cron)

        # A schedule is standing work whichever tool makes it, so this mode
        # answers to the same permission as ``schedule_followup``.
        if is_schedule and gate_denied("schedule_followup"):
            return gate_denied_error(f"{self.name} with a schedule", session_id)

        # Session-level dry-run blocks scheduling — schedules create real
        # side effects that cannot be simulated.
        if params.dry_run and is_schedule:
            return ErrorResponse(
                message=(
                    "Scheduling is disabled in dry-run mode because it creates "
                    "real side effects. Remove cron/schedule_name to simulate "
                    "a run, or disable dry-run to create a real schedule."
                ),
                session_id=session_id,
            ).from_outside()

        try:
            # Step 1: Fetch agent details
            graph, library_agent = (
                resolved[2:]
                if resolved
                else await _agent_graph(user_id, session, params)
            )
            if has_library_id and library_agent is None:
                return ErrorResponse(
                    message=f"Library workflow '{params.library_agent_id}' not found",
                    error="agent_not_found",
                    session_id=session_id,
                ).from_outside()
            if not graph:
                identifier = (
                    params.library_agent_id
                    if has_library_id
                    else params.username_agent_slug
                )
                return ErrorResponse(
                    message=f"Workflow '{identifier}' not found",
                    error="agent_not_found",
                    session_id=session_id,
                ).from_outside()
            scope_error = await require_installed_workflow(
                user_id,
                session,
                graph_id=graph.id,
                library_agent_id=library_agent.id if library_agent else None,
                name=graph.name,
            )
            if scope_error is not None:
                return scope_error

            # Builder-bound sessions can only run their bound agent.  We
            # resolve the graph first so the user sees a precise error that
            # references the agent they actually asked to run, rather than
            # pre-emptively rejecting every run request.
            if builder_graph_id and graph.id != builder_graph_id:
                return ErrorResponse(
                    message=(
                        "This chat is bound to the builder's current workflow. "
                        "Running a different workflow is not allowed here."
                    ),
                    error="builder_session_graph_mismatch",
                    session_id=session_id,
                ).from_outside()

            # Webhook-trigger agents can't be run or scheduled directly — they
            # fire on incoming HTTP events. Hand off to the trigger-setup tool,
            # surfacing the same AgentDetails (with trigger_info) that run_agent
            # uses elsewhere so Otto has the provider + config schema ready.
            if graph.has_external_trigger:
                credentials = extract_credentials_from_schema(
                    graph.credentials_input_schema
                )
                return AgentDetailsResponse(
                    message=(
                        f"Workflow '{graph.name}' runs on a webhook trigger, so it "
                        "can't be run or scheduled directly. Set it up with "
                        "tool:setup_agent_webhook_trigger using the trigger "
                        "block's config (see trigger_info.config_schema), plus "
                        "constant_inputs for any workflow inputs it has (see "
                        "agent.inputs). For provider webhooks (e.g. GitHub), ask "
                        "the user which connected account to register the "
                        "webhook under — never auto-pick."
                    ),
                    session_id=session_id,
                    agent=self._build_agent_details(graph, credentials),
                    user_authenticated=True,
                    graph_id=graph.id,
                    graph_version=graph.version,
                ).from_outside()

            if is_unwatched_run(session):
                asks = library_agent is None or (
                    library_agent.settings.human_in_the_loop_safe_mode
                )
                if why := why_workflow_not_unwatched(graph, params.inputs, asks=asks):
                    return _not_in_a_run(why, session_id)

            # Before the credential and input prompts: no setup card for a
            # run that the ceiling refuses anyway.
            if refusal := _provider_refusal(graph, session_id):
                return refusal

            # Step 2: Check credentials and inputs
            graph_credentials, prereq_error = await self._check_prerequisites(
                graph=graph,
                user_id=user_id,
                params=params,
                session_id=session_id,
                expert_id=session.expert_id,
            )
            if prereq_error:
                return prereq_error

            if is_unwatched_run(session) and (
                why := await why_workflow_not_now(
                    graph, params.inputs, graph_credentials
                )
            ):
                return _not_in_a_run(why, session_id)

            # Step 3: Execute or Schedule
            if is_schedule:
                result = await self._schedule_agent(
                    user_id=user_id,
                    session=session,
                    graph=graph,
                    graph_credentials=graph_credentials,
                    inputs=params.inputs,
                    schedule_name=params.schedule_name,
                    cron=params.cron,
                    timezone=params.timezone,
                )
            else:
                result = await self._run_agent(
                    user_id=user_id,
                    session=session,
                    graph=graph,
                    graph_credentials=graph_credentials,
                    inputs=params.inputs,
                    wait_for_result=params.wait_for_result,
                    dry_run=params.dry_run,
                )

            # Step 4: persist the validated config as a reusable preset — only
            # after the run/schedule actually started, so a failed operation
            # (e.g. schedule validation, credential race) doesn't orphan a preset.
            if isinstance(result, (ExecutionStartedResponse, ScheduleCreatedResponse)):
                try:
                    saved_preset_id = await self._maybe_save_preset(
                        user_id=user_id,
                        graph=graph,
                        graph_credentials=graph_credentials,
                        params=params,
                        session=session,
                    )
                except InvalidInputError as e:
                    # The run has started; reporting an error would invite a rerun.
                    result.message += f" The preset was not saved: {e}"
                    return result
                if saved_preset_id:
                    result.saved_preset_id = saved_preset_id
                elif params.save_as_preset:
                    result.message += (
                        " The run started, but the preset was not saved because "
                        "your workspace access changed."
                    )
            return result

        except InAnotherOrganizationError:
            return workflow_in_another_organization(session_id)
        except ExpertNotFoundError:
            return ErrorResponse(
                message="This expert is no longer available. Please start a new chat.",
                error="expert_not_found",
                session_id=session_id,
            ).from_outside()
        except ExpertRunPausedError as e:
            # Paused, or a limit is used up: the words say which, and what helps.
            return ErrorResponse(
                message=str(e), error="expert_paused", session_id=session_id
            ).from_outside()
        except NotFoundError as e:
            return ErrorResponse(
                message=f"Workflow '{params.username_agent_slug}' not found",
                error=str(e) if str(e) else "not_found",
                session_id=session_id,
            ).from_outside()
        except MissingConfigError:
            return ErrorResponse(
                message=(
                    "Your expert workspace is still being set up. Try again shortly."
                    if session.expert_id is not None
                    else "Required configuration is temporarily unavailable. Try again shortly."
                ),
                error=(
                    "expert_workspace_unavailable"
                    if session.expert_id is not None
                    else "configuration_unavailable"
                ),
                session_id=session_id,
            ).from_outside()
        except DatabaseError as e:
            logger.error("Database error: %s", e, exc_info=True)
            return _unexpected_error(e, session)
        except Exception as e:
            logger.error("Error processing agent request: %s", e, exc_info=True)
            return _unexpected_error(e, session)

    def _get_execution_modes(self, graph: GraphModel) -> list[str]:
        """Get available execution modes for the graph."""
        trigger_info = graph.trigger_setup_info
        if trigger_info is None:
            return ["manual", "scheduled"]
        return ["webhook"]

    def _build_inputs_message(
        self,
        graph: GraphModel,
        suffix: str,
    ) -> str:
        """Build a message describing available inputs for an agent."""
        inputs_list = get_inputs_from_schema(graph.input_schema)
        required_names = [i["name"] for i in inputs_list if i["required"]]
        optional_names = [i["name"] for i in inputs_list if not i["required"]]

        message_parts = [f"Workflow '{graph.name}' accepts the following inputs:"]
        if required_names:
            message_parts.append(f"Required: {', '.join(required_names)}.")
        if optional_names:
            message_parts.append(
                f"Optional (have defaults): {', '.join(optional_names)}."
            )
        if not inputs_list:
            message_parts = [f"Workflow '{graph.name}' has no required inputs."]
        message_parts.append(suffix)

        return " ".join(message_parts)

    def _build_agent_details(
        self,
        graph: GraphModel,
        credentials: list[CredentialsMetaInput],
    ) -> AgentDetails:
        """Build AgentDetails from a graph."""
        trigger_info = graph.trigger_setup_info
        return AgentDetails(
            id=graph.id,
            name=graph.name,
            description=graph.description,
            inputs=graph.input_schema,
            credentials=credentials,
            execution_options=ExecutionOptions(
                manual=trigger_info is None,
                scheduled=trigger_info is None,
                webhook=trigger_info is not None,
            ),
            trigger_info=trigger_info,
        )

    async def _build_setup_requirements_from_validation_error(
        self,
        graph: GraphModel,
        error: GraphValidationError,
        session_id: str,
        user_id: str,
        expert_id: str | None,
        inputs: dict[str, Any] | None = None,
    ) -> SetupRequirementsResponse | ErrorResponse | None:
        """Turn a credential-only ``GraphValidationError`` into the inline
        setup-requirements card; return ``None`` if *any* non-credential
        error is present so the caller falls back to the plain text path
        (otherwise structural errors would be hidden). A turn nobody watches
        gets the unattended missing-credential error instead of a card."""
        messages = [
            msg
            for node_errors in error.node_errors.values()
            for msg in node_errors.values()
        ]
        if not messages or not all(
            is_credential_validation_error_message(msg) for msg in messages
        ):
            return None

        # Show ALL credential fields as missing — the previously-matched
        # creds are now invalid, so narrowing to `error.node_errors` would
        # leak the stale mapping. Passing ``None`` means no field is
        # treated as "already connected".
        missing = build_missing_credentials_from_graph(graph, None)
        if is_unattended_turn():
            return await unattended_missing_credentials_error(
                f"Workflow '{graph.name}'",
                missing,
                session_id,
                user_id,
                expert_id,
            )
        credentials_dict = await annotate_expert_grants(user_id, expert_id, missing)
        return SetupRequirementsResponse(
            message=(
                f"Workflow '{graph.name}' has credentials that are missing or "
                "no longer valid. Please connect the required account(s) "
                "and try again."
            ),
            session_id=session_id,
            setup_info=SetupInfo(
                agent_id=graph.id,
                agent_name=graph.name,
                user_readiness=UserReadiness(
                    has_all_credentials=False,
                    missing_credentials=credentials_dict,
                    ready_to_run=False,
                ),
                requirements={
                    "credentials": list(credentials_dict.values()),
                    "inputs": get_picker_inputs_from_schema(
                        graph.input_schema, input_data=inputs
                    ),
                    "execution_modes": self._get_execution_modes(graph),
                },
            ),
            graph_id=graph.id,
            graph_version=graph.version,
        ).from_outside()

    async def _handle_graph_validation_race(
        self,
        error: GraphValidationError,
        graph: GraphModel,
        user_id: str,
        session_id: str,
        action_verb: str,
        expert_id: str | None = None,
        inputs: dict[str, Any] | None = None,
    ) -> ToolResponseBase:
        """Handle a ``GraphValidationError`` that slipped past the prereq check.

        Shared by both the run and schedule paths — logs the race, attempts to
        rebuild the credential setup card, and falls back to a user-friendly
        ``ErrorResponse`` when the error is structural (not credential-related).
        """
        logger.warning(
            "Race: GraphValidationError after prereq check passed "
            "(user_id=%s graph_id=%s failing_fields=%s)",
            user_id,
            graph.id,
            {node_id: list(fields) for node_id, fields in error.node_errors.items()},
        )
        creds_setup = await self._build_setup_requirements_from_validation_error(
            graph=graph,
            error=error,
            session_id=session_id,
            user_id=user_id,
            expert_id=expert_id,
            inputs=inputs,
        )
        if creds_setup is not None:
            return creds_setup
        return ErrorResponse(
            message=(
                f"Workflow has configuration issues that need to be resolved "
                f"before {action_verb}: {error}"
            ),
            error="graph_validation_failed",
            session_id=session_id,
        ).from_outside()

    async def _check_prerequisites(
        self,
        graph: GraphModel,
        user_id: str,
        params: "RunAgentInput",
        session_id: str,
        expert_id: str | None = None,
    ) -> tuple[dict[str, CredentialsMetaInput], ToolResponseBase | None]:
        """Validate credentials and inputs before execution.

        Dry runs skip all prerequisite gates (credentials, input prompts).
        The dry_run flag is read from params.dry_run (which may be set by the
        LLM per-call, or forced to True when session.dry_run is True).

        Returns:
            (graph_credentials, error_response) — error_response is None when ready.
        """
        credential_scope = (
            await resolve_credential_scope(user_id, expert_id)
            if graph.regular_credentials_inputs
            else None
        )
        graph_credentials, missing_creds = await match_user_credentials_to_graph(
            user_id,
            graph,
            expert_id,
            session_id=session_id,
            available_credentials=(
                credential_scope.available if credential_scope is not None else None
            ),
        )

        # --- Reject unknown input fields (always, even for dry runs) ---
        unrecognized_fields = unknown_inputs(graph.input_schema, params.inputs)
        if unrecognized_fields:
            return (
                graph_credentials,
                InputValidationErrorResponse(
                    message=(
                        f"Unknown input field(s) provided: {', '.join(unrecognized_fields)}. "
                        f"Workflow was not executed. Please use the correct field names from the schema."
                    ),
                    session_id=session_id,
                    unrecognized_fields=unrecognized_fields,
                    inputs=graph.input_schema,
                    graph_id=graph.id,
                    graph_version=graph.version,
                ).from_outside(),
            )

        # Dry runs bypass remaining prerequisite gates (credentials, missing inputs)
        if params.dry_run:
            return graph_credentials, None

        # --- Credential gate ---
        if missing_creds:
            requirements_creds_dict = build_missing_credentials_from_graph(graph, None)
            missing_credentials_dict = await annotate_expert_grants(
                user_id,
                expert_id,
                build_missing_credentials_from_graph(graph, graph_credentials),
                credential_scope=credential_scope,
            )
            if is_unattended_turn():
                return graph_credentials, await unattended_missing_credentials_error(
                    f"Workflow '{graph.name}'",
                    missing_credentials_dict,
                    session_id,
                    user_id,
                    expert_id,
                    credential_scope=credential_scope,
                )
            return (
                graph_credentials,
                SetupRequirementsResponse(
                    message=self._build_inputs_message(graph, MSG_WHAT_VALUES_TO_USE)
                    + await ungranted_credential_hint(
                        user_id,
                        expert_id,
                        {
                            provider_slug(m.get("provider", ""))
                            for m in missing_credentials_dict.values()
                        }
                        - {""},
                        missing_credentials_dict.values(),
                        credential_scope=credential_scope,
                    ),
                    session_id=session_id,
                    setup_info=SetupInfo(
                        agent_id=graph.id,
                        agent_name=graph.name,
                        user_readiness=UserReadiness(
                            has_all_credentials=False,
                            missing_credentials=missing_credentials_dict,
                            ready_to_run=False,
                        ),
                        requirements={
                            "credentials": list(requirements_creds_dict.values()),
                            "inputs": get_picker_inputs_from_schema(
                                graph.input_schema, input_data=params.inputs
                            ),
                            "execution_modes": self._get_execution_modes(graph),
                        },
                    ),
                    graph_id=graph.id,
                    graph_version=graph.version,
                ).from_outside(),
            )

        # --- Input gates ---
        # Prompt user when inputs exist but none were provided
        if (
            graph.input_schema.get("properties")
            and not params.inputs
            and not params.use_defaults
        ):
            credentials = extract_credentials_from_schema(
                graph.credentials_input_schema
            )
            return (
                graph_credentials,
                AgentDetailsResponse(
                    message=self._build_inputs_message(graph, MSG_ASK_USER_FOR_VALUES),
                    session_id=session_id,
                    agent=self._build_agent_details(graph, credentials),
                    user_authenticated=True,
                    graph_id=graph.id,
                    graph_version=graph.version,
                ).from_outside(),
            )

        # Required inputs missing
        missing_fields = missing_inputs(graph.input_schema, params.inputs)
        if missing_fields and not params.use_defaults:
            credentials = extract_credentials_from_schema(
                graph.credentials_input_schema
            )
            return (
                graph_credentials,
                AgentDetailsResponse(
                    message=(
                        f"Workflow '{graph.name}' is missing required inputs: "
                        f"{', '.join(missing_fields)}. "
                        "Please provide these values to run the workflow."
                    ),
                    session_id=session_id,
                    agent=self._build_agent_details(graph, credentials),
                    user_authenticated=True,
                    graph_id=graph.id,
                    graph_version=graph.version,
                ).from_outside(),
            )

        return graph_credentials, None

    async def _handle_preset_run(
        self,
        user_id: str | None,
        session: ChatSession,
        params: RunAgentInput,
    ) -> ToolResponseBase:
        """Run a saved preset by id (mirrors POST /presets/{id}/execute)."""
        session_id = session.session_id
        if not user_id:
            return ErrorResponse(
                message="Authentication required. Please sign in to use this tool.",
                session_id=session_id,
            ).from_outside()
        if params.username_agent_slug or params.library_agent_id:
            return ErrorResponse(
                message=(
                    "Use either preset_id or a workflow identifier "
                    "(username_agent_slug / library_agent_id), not both."
                ),
                session_id=session_id,
            ).from_outside()
        if params.save_as_preset:
            return ErrorResponse(
                message=(
                    "save_as_preset can't be combined with preset_id — "
                    "the preset already exists."
                ),
                session_id=session_id,
            ).from_outside()
        if params.schedule_name or params.cron:
            return ErrorResponse(
                message=(
                    "preset_id runs the preset now; schedule it separately instead."
                ),
                session_id=session_id,
            ).from_outside()

        try:
            preset, graph = await _preset_graph(user_id, session, params.preset_id)
        except InAnotherOrganizationError:
            return workflow_in_another_organization(session_id)
        if not preset:
            return ErrorResponse(
                message=f"Preset '{params.preset_id}' not found.",
                error="preset_not_found",
                session_id=session_id,
            ).from_outside()
        if not graph:
            return ErrorResponse(
                message=(
                    f"The workflow for preset '{params.preset_id}' is not "
                    "accessible (anymore)."
                ),
                session_id=session_id,
            ).from_outside()
        scope_error = await require_installed_workflow(
            user_id, session, graph_id=graph.id, name=graph.name
        )
        if scope_error is not None:
            return scope_error

        # Builder-bound sessions can only run their bound agent — enforce the
        # same guard as the regular run path so a preset for a different graph
        # can't execute in a builder-bound chat.
        builder_graph_id = session.metadata.builder_graph_id
        if builder_graph_id and graph.id != builder_graph_id:
            return ErrorResponse(
                message=(
                    "This chat is bound to the builder's current workflow. "
                    "Running a preset for a different workflow is not allowed here."
                ),
                error="builder_session_graph_mismatch",
                session_id=session_id,
            ).from_outside()

        # A webhook-triggered preset fires on its external event; it has no
        # runnable payload here, so executing it directly would fail downstream.
        # Reject cleanly (matching run_agent's has_external_trigger guard).
        if graph.has_external_trigger:
            return ErrorResponse(
                message=(
                    f"Preset '{params.preset_id}' is a webhook trigger — it runs "
                    "automatically when its event fires, so it can't be run on "
                    "demand. Use tool:update_preset to reconfigure or pause it "
                    "(is_active=false), or tool:delete_preset to remove it."
                ),
                error="preset_is_webhook_trigger",
                session_id=session_id,
            ).from_outside()

        merged_inputs = {**preset.inputs, **params.inputs}
        return await self._run_agent(
            user_id=user_id,
            session=session,
            graph=graph,
            graph_credentials=preset.credentials,
            inputs=merged_inputs,
            wait_for_result=params.wait_for_result,
            dry_run=params.dry_run,
            preset_id=preset.id,
        )

    async def _maybe_save_preset(
        self,
        *,
        user_id: str,
        graph: GraphModel,
        graph_credentials: dict[str, CredentialsMetaInput],
        params: RunAgentInput,
        session: ChatSession,
    ) -> str | None:
        """Persist the validated run config as a reusable preset when requested.

        Returns the new preset id, or None when save_as_preset wasn't set.
        """
        if not params.save_as_preset:
            return None
        created = await library_db().create_preset(
            user_id=user_id,
            preset=LibraryAgentPresetCreatable(
                graph_id=graph.id,
                graph_version=graph.version,
                name=params.preset_name or graph.name,
                description=params.preset_description,
                inputs=params.inputs,
                credentials=graph_credentials,
                is_active=True,
            ),
            expert_id=session.expert_id,
            organization_id=session.organization_id,
            team_id=session.team_id,
            enforce_scope=True,
            # Minted once, so a resend after a lost answer finds the preset
            # this call made.
            preset_id=str(uuid.uuid4()),
        )
        return created.id

    async def _run_agent(
        self,
        user_id: str,
        session: ChatSession,
        graph: GraphModel,
        graph_credentials: dict[str, CredentialsMetaInput],
        inputs: dict[str, Any],
        dry_run: bool,
        wait_for_result: int = 0,
        preset_id: str | None = None,
    ) -> ToolResponseBase:
        """Execute an agent immediately, optionally waiting for completion."""
        session_id = session.session_id
        if refusal := _provider_refusal(graph, session_id):
            return refusal

        # Check rate limits (dry runs don't count against the session limit)
        if (
            not dry_run
            and session.successful_agent_runs.get(graph.id, 0) >= config.max_agent_runs
        ):
            return ErrorResponse(
                message="Maximum workflow runs reached for this session. Please try again later.",
                session_id=session_id,
            ).from_outside()

        library_agent = await get_or_create_library_agent(
            graph,
            user_id,
            session.organization_id,
            session.team_id,
        )
        emit_tool_display_name(library_agent.name)

        # Execute — ``add_graph_execution`` ultimately calls
        # ``validate_and_construct_node_execution_input`` which raises
        # ``GraphValidationError`` on missing/invalid credentials.  The
        # common case is caught by ``_check_prerequisites`` above, but
        # defend against a race (creds deleted between prereq and
        # execute) by turning credential errors back into the inline
        # setup card.
        # The chat session is the tenancy anchor: an agent launched from an
        # org's copilot chat attributes/bills to that org, not to whatever
        # the user's default org happens to be.

        # An External API call's session is never saved, so no chat can take the
        # run's approvals or vouch for it on resume: it is an API run, as on v1.
        trigger, trigger_ref = (
            (ExecutionTrigger.API, "mcp")
            if session.external_caller
            else (ExecutionTrigger.COPILOT, session_id)
        )
        try:
            execution = await execution_utils.add_graph_execution(
                graph_id=library_agent.graph_id,
                graph_version=graph.version,
                user_id=user_id,
                inputs=inputs,
                graph_credentials_inputs=graph_credentials,
                dry_run=dry_run,
                organization_id=session.organization_id,
                team_id=session.team_id,
                preset_id=preset_id,
                expert_id=session.expert_id,
                trigger=trigger,
                trigger_ref=trigger_ref,
            )
        except GraphValidationError as e:
            return await self._handle_graph_validation_race(
                error=e,
                graph=graph,
                user_id=user_id,
                session_id=session_id,
                action_verb="running",
                expert_id=session.expert_id,
                inputs=inputs,
            )
        except BlockDisabledError as e:
            # The message names the step and, for a retired block, its
            # replacement, so it goes to the user as it is.
            return ErrorResponse(
                message=str(e), error="step_disabled", session_id=session_id
            ).from_outside()
        except OrgAccessRefusedError as e:
            # Not a member there any more, or the organization is deleted or
            # archived: no plan would let this run.
            return ErrorResponse(
                message=str(e), error="org_access_refused", session_id=session_id
            ).from_outside()
        except UserPaywalledError as e:
            logger.info(f"run_agent refused for user {user_id}: no subscription")
            return ErrorResponse(
                message=str(e),
                error="subscription_required",
                session_id=session_id,
            ).from_outside()

        library_agent_link = library_agent_path(
            library_agent.id, library_agent.organization_id, library_agent.team_id
        )
        if execution.status == ExecutionStatus.REVIEW:
            # Parked for spend approval (SECRT-2599): it runs once the user
            # approves it on Home or the run page. Not a successful run yet.
            return ExecutionStartedResponse(
                message=(
                    f"Workflow '{library_agent.name}' is waiting for the user's "
                    "approval to spend more credits (spend threshold reached). "
                    f"It runs once they approve it on Home or at "
                    f"{library_agent_link}. {MSG_DO_NOT_RUN_AGAIN}"
                ),
                session_id=session_id,
                execution_id=execution.id,
                graph_id=library_agent.graph_id,
                graph_name=library_agent.name,
                library_agent_id=library_agent.id,
                library_agent_link=library_agent_link,
                status=ExecutionStatus.REVIEW.value,
            ).from_outside()

        # Track successful run (dry runs don't count against the session limit)
        if not dry_run:
            session.successful_agent_runs[library_agent.graph_id] = (
                session.successful_agent_runs.get(library_agent.graph_id, 0) + 1
            )
            await charge_credits(user_id, lambda: graph_cost_credits(graph))
            track_chat_outcome(
                user_id,
                session_id,
                "agent_run_success",
                graph_id=library_agent.graph_id,
                execution_id=execution.id,
                library_agent_id=library_agent.id,
            )

        # If wait_for_result is requested, wait for execution to complete
        if wait_for_result > 0:
            logger.info(
                f"Waiting up to {wait_for_result}s for execution {execution.id}"
            )
            completed = await wait_for_execution(
                user_id=user_id,
                graph_id=library_agent.graph_id,
                execution_id=execution.id,
                timeout_seconds=wait_for_result,
                organization_id=session.organization_id,
                team_id=session.team_id,
            )

            if completed and completed.status == ExecutionStatus.COMPLETED:
                outputs = get_execution_outputs(completed)
                # A COMPLETED graph run can still contain FAILED nodes (node
                # errors don't fail the run), so always fetch the per-node
                # trace to check run health. The full trace is inlined in the
                # response only on dry-runs — where the LLM needs it to debug
                # wiring ("did every block run, what did each produce?")
                # without a follow-up view_agent_output call — to keep wet-run
                # responses small.
                node_executions_data = None
                node_failures: list[NodeFailureSummary] = []
                try:
                    detailed = await execution_db().get_graph_execution(
                        user_id=user_id,
                        execution_id=execution.id,
                        include_node_executions=True,
                        organization_id=session.organization_id,
                        team_id_restriction=session.team_id,
                    )
                    if isinstance(detailed, GraphExecutionWithNodes):
                        node_failures = summarize_node_failures(
                            detailed.node_executions
                        )
                        if dry_run:
                            node_executions_data = [
                                {
                                    "node_id": ne.node_id,
                                    "block_id": ne.block_id,
                                    "status": ne.status.value,
                                    "input_data": ne.input_data,
                                    "output_data": dict(ne.output_data),
                                    "start_time": (
                                        ne.start_time.isoformat()
                                        if ne.start_time
                                        else None
                                    ),
                                    "end_time": (
                                        ne.end_time.isoformat() if ne.end_time else None
                                    ),
                                }
                                for ne in detailed.node_executions
                            ]
                except Exception:
                    logger.warning(
                        "run_agent: failed to load node executions for "
                        "execution %s; returning summary only",
                        execution.id,
                        exc_info=True,
                    )
                await _safe_link_to_chat_share(
                    session_id=session_id, execution_id=execution.id
                )
                health_warning = build_run_health_warning(
                    outputs,
                    node_failures,
                    failed_node_count=(
                        completed.stats.node_error_count if completed.stats else 0
                    ),
                )
                if health_warning:
                    message = (
                        f"Workflow '{library_agent.name}' finished with status "
                        f"COMPLETED. {health_warning} "
                        f"View at {library_agent_link}."
                    )
                else:
                    message = (
                        f"Workflow '{library_agent.name}' completed successfully. "
                        f"View at {library_agent_link}."
                    )
                return AgentOutputResponse(
                    message=message,
                    session_id=session_id,
                    agent_name=library_agent.name,
                    agent_id=library_agent.graph_id,
                    library_agent_id=library_agent.id,
                    library_agent_link=library_agent_link,
                    execution=ExecutionOutputInfo(
                        execution_id=execution.id,
                        status=completed.status.value,
                        started_at=completed.started_at,
                        ended_at=completed.ended_at,
                        outputs=outputs or {},
                        node_executions=node_executions_data,
                        nodes_failed=node_failures or None,
                    ),
                ).from_outside(outputs, node_executions_data, node_failures)
            elif completed and completed.status == ExecutionStatus.FAILED:
                error_detail = completed.stats.error if completed.stats else None
                # Auto-share the failed run too — share-modal users may
                # want public viewers to drill into the failure.  Without
                # this hook, ``_collect_execution_ids_from_messages`` can't
                # backfill failed runs either (ErrorResponse payload type
                # isn't in the scanned set).
                await _safe_link_to_chat_share(
                    session_id=session_id, execution_id=execution.id
                )
                return ErrorResponse(
                    message=(
                        f"Workflow '{library_agent.name}' execution failed. "
                        f"View details at {library_agent_link}."
                    ),
                    session_id=session_id,
                    execution_id=execution.id,
                    error=error_detail,
                ).from_outside(error_detail)
            elif completed and completed.status == ExecutionStatus.TERMINATED:
                error_detail = completed.stats.error if completed.stats else None
                # Auto-share terminated runs (cancelled / killed) for the
                # same reason as the FAILED branch — backfill at re-share
                # time won't pick them up.
                await _safe_link_to_chat_share(
                    session_id=session_id, execution_id=execution.id
                )
                return ErrorResponse(
                    message=(
                        f"Workflow '{library_agent.name}' execution was terminated. "
                        f"View details at {library_agent_link}."
                    ),
                    session_id=session_id,
                    execution_id=execution.id,
                    error=error_detail,
                ).from_outside(error_detail)
            elif completed and completed.status == ExecutionStatus.REVIEW:
                await _safe_link_to_chat_share(
                    session_id=session_id, execution_id=execution.id
                )
                card_chat = await card_chat_for_run(user_id, execution.id)
                return ExecutionStartedResponse(
                    message=(
                        f"Workflow '{library_agent.name}' "
                        f"{awaiting_whom(card_chat, session_id)}. "
                        f"The user can approve or reject inline. After approval, "
                        f"the execution resumes automatically. Use tool:view_agent_output "
                        f"with execution_id='{execution.id}' to check the result."
                    ),
                    session_id=session_id,
                    execution_id=execution.id,
                    graph_id=library_agent.graph_id,
                    graph_name=library_agent.name,
                    library_agent_id=library_agent.id,
                    library_agent_link=library_agent_link,
                    status=ExecutionStatus.REVIEW.value,
                ).from_outside()
            else:
                status = completed.status.value if completed else "unknown"
                await _safe_link_to_chat_share(
                    session_id=session_id, execution_id=execution.id
                )
                return ExecutionStartedResponse(
                    message=(
                        f"Workflow '{library_agent.name}' is still {status} after "
                        f"{wait_for_result}s. Check results later at "
                        f"{library_agent_link}. "
                        f"Use tool:view_agent_output with wait_if_running to check again."
                    ),
                    session_id=session_id,
                    execution_id=execution.id,
                    graph_id=library_agent.graph_id,
                    graph_name=library_agent.name,
                    library_agent_id=library_agent.id,
                    library_agent_link=library_agent_link,
                    status=status,
                ).from_outside()

        await _safe_link_to_chat_share(session_id=session_id, execution_id=execution.id)
        return ExecutionStartedResponse(
            message=(
                f"Workflow '{library_agent.name}' execution started successfully. "
                f"View at {library_agent_link}. "
                f"{MSG_DO_NOT_RUN_AGAIN}"
            ),
            session_id=session_id,
            execution_id=execution.id,
            graph_id=library_agent.graph_id,
            graph_name=library_agent.name,
            library_agent_id=library_agent.id,
            library_agent_link=library_agent_link,
        ).from_outside()

    async def _schedule_agent(
        self,
        user_id: str,
        session: ChatSession,
        graph: GraphModel,
        graph_credentials: dict[str, CredentialsMetaInput],
        inputs: dict[str, Any],
        schedule_name: str,
        cron: str,
        timezone: str | None,
    ) -> ToolResponseBase:
        """Set up scheduled execution for an agent."""
        session_id = session.session_id
        if refusal := _provider_refusal(graph, session_id):
            return refusal

        # Validate schedule params
        schedule_name = schedule_name.strip()
        if not schedule_name:
            return ErrorResponse(
                message="schedule_name is required for scheduled execution",
                session_id=session_id,
            ).from_outside()
        if len(schedule_name) > MAX_SCHEDULE_NAME_LENGTH:
            return ErrorResponse(
                message=f"schedule_name is {len(schedule_name):,} characters; "
                f"shorten it to at most {MAX_SCHEDULE_NAME_LENGTH} and try again",
                session_id=session_id,
            ).from_outside()
        if not cron:
            return ErrorResponse(
                message="cron expression is required for scheduled execution",
                session_id=session_id,
            ).from_outside()

        # Check rate limits
        if (
            session.successful_agent_schedules.get(graph.id, 0)
            >= config.max_agent_schedules
        ):
            return ErrorResponse(
                message="Maximum workflow schedules reached for this session.",
                session_id=session_id,
            ).from_outside()

        # Precedence mirrors POST /graphs/{graph_id}/schedules: an explicit
        # timezone wins over the user's stored preference, which wins over UTC.
        # Resolved before the library agent, so a rejected timezone persists nothing.
        if timezone:
            # Never silently downgrade to UTC here — the model has already told
            # the user which timezone it is scheduling in.
            if not validate_timezone(timezone):
                return ErrorResponse(
                    message=(
                        f"'{timezone}' is not a valid IANA timezone. Use a name "
                        "like 'Europe/London', or omit it to use the user's "
                        "configured timezone."
                    ),
                    error="invalid_timezone",
                    session_id=session_id,
                ).from_outside()
            user_timezone = timezone
        else:
            user = await user_db().get_user_by_id(user_id)
            user_timezone = get_user_timezone_or_utc(user.timezone)

        # Create schedule — the scheduler re-validates credentials via
        # ``validate_and_construct_node_execution_input`` and will raise
        # ``GraphValidationError`` if any required credential is missing
        # or invalid.  ``_check_prerequisites`` already catches the
        # common case at the top of ``_execute``, but a race (creds
        # deleted between prereq check and scheduler call) or any other
        # validation drift could hit here — turn credential errors back
        # into the inline ``SetupRequirementsResponse`` so the user
        # sees the credential setup card instead of a generic error.
        # Session-anchored tenancy, mirroring ``_run_agent``: fire-time
        # executions of this schedule attribute to the chat session's org.
        # Likewise for expert attribution: a schedule created in an
        # expert-scoped chat belongs to that expert, so it surfaces on her
        # Team card / expert page, counts toward her weekly credit budget,
        # and is cleaned up when she is archived.
        try:

            async def attach_and_schedule():
                library_agent = await get_or_create_library_agent(
                    graph,
                    user_id,
                    session.organization_id,
                    session.team_id,
                )
                org_id, team_id = session.organization_id, session.team_id
                if org_id is None:
                    org_id, team_id = await orgs_db().get_user_default_team(user_id)
                scheduler = get_scheduler_client()
                existing = await find_duplicate_graph_schedule(
                    scheduler,
                    user_id,
                    session,
                    graph_id=library_agent.graph_id,
                    graph_version=graph.version,
                    cron=cron,
                    timezone=user_timezone,
                    inputs=inputs,
                    input_defaults=_input_defaults(graph),
                    credentials=graph_credentials,
                    tenant=(org_id, team_id),
                    default_tenant=lambda: orgs_db().get_user_default_team(user_id),
                )
                if existing is not None:
                    return library_agent, existing, True
                result = await scheduler.add_execution_schedule(
                    user_id=user_id,
                    graph_id=library_agent.graph_id,
                    graph_version=graph.version,
                    name=schedule_name,
                    cron=cron,
                    input_data=inputs,
                    input_credentials=graph_credentials,
                    user_timezone=user_timezone,
                    organization_id=session.organization_id,
                    team_id=session.team_id,
                    expert_id=session.expert_id,
                )
                emit_tool_display_name(library_agent.name)
                return library_agent, result, False

            # Nothing is held across the scheduler call. A new library entry
            # is checked in its own call, under the workflow's attachment lock
            # (`create_library_agent`, on `SCOPED_WRITES`); a reused one writes
            # nothing, so on that path the scheduler's checks are the gate: its
            # validation, and its check of the creator's access just before it
            # writes the job (`add_graph_execution_schedule`).
            library_agent, result, duplicate = await attach_and_schedule()
            if duplicate:
                return ScheduleCreatedResponse(
                    message=(
                        f"Already scheduled: '{result.name}' runs workflow "
                        f"'{library_agent.name}' on '{cron}' with these inputs, so "
                        "no second schedule was added. To change it, delete it with "
                        "tool:delete_schedule and schedule the new one. "
                        f"{MSG_DO_NOT_SCHEDULE_AGAIN}"
                    ),
                    session_id=session_id,
                    schedule_id=result.id,
                    next_run_time=_in_user_timezone(
                        result.next_run_time, user_timezone
                    ),
                    is_recurring=True,
                    already_scheduled=True,
                    name=result.name,
                    cron=result.cron,
                    timezone=user_timezone,
                    graph_id=library_agent.graph_id,
                    graph_name=library_agent.name,
                    library_agent_id=library_agent.id,
                    library_agent_link=library_agent_path(
                        library_agent.id,
                        library_agent.organization_id,
                        library_agent.team_id,
                    ),
                ).from_outside()

        except GraphValidationError as e:
            return await self._handle_graph_validation_race(
                error=e,
                graph=graph,
                user_id=user_id,
                session_id=session_id,
                action_verb="scheduling",
                expert_id=session.expert_id,
                inputs=inputs,
            )
        except BlockDisabledError as e:
            # The message names the step and, for a retired block, its
            # replacement, so it goes to the user as it is.
            return ErrorResponse(
                message=str(e), error="step_disabled", session_id=session_id
            ).from_outside()
        except ScheduleCreatorAccessRevoked as e:
            # The scheduler's check of the creator's access refused the
            # schedule. Its message is written for the person, so it goes to
            # them as it is, not as a failure to look into. Any other refusal
            # here, a write's refused in its own call among them, is answered
            # as any other failure.
            logger.info("Schedule refused: %s", e)
            return ErrorResponse(
                message=str(e), error="not_authorized", session_id=session_id
            ).from_outside()
        except ConflictError as e:
            # The expert's schedules are changing: a workflow removal holds
            # its lease, or another create, resume or re-hire held it past
            # the create's short wait. Nothing was scheduled, and the same
            # request can simply be sent again in a moment.
            logger.info("Schedule create conflicted: %s", e)
            return ErrorResponse(
                message=(
                    "Nothing was scheduled: this expert's schedules are changing "
                    "right now. Try scheduling it again in a moment."
                ),
                error="schedule_conflict",
                session_id=session_id,
            ).from_outside()

        # Track successful schedule
        session.successful_agent_schedules[library_agent.graph_id] = (
            session.successful_agent_schedules.get(library_agent.graph_id, 0) + 1
        )
        track_chat_outcome(
            user_id,
            session_id,
            "schedule_created",
            target="agent",
            graph_id=library_agent.graph_id,
            schedule_id=result.id,
            cron=cron,
            library_agent_id=library_agent.id,
        )

        library_agent_link = library_agent_path(
            library_agent.id,
            library_agent.organization_id,
            library_agent.team_id,
        )
        return ScheduleCreatedResponse(
            message=(
                f"Workflow '{library_agent.name}' scheduled successfully as '{schedule_name}'. "
                f"View at {library_agent_link}. "
                f"{MSG_DO_NOT_SCHEDULE_AGAIN}"
            ),
            session_id=session_id,
            schedule_id=result.id,
            next_run_time=_in_user_timezone(result.next_run_time, user_timezone),
            # run_agent schedules only by cron, so every schedule it makes recurs.
            is_recurring=True,
            name=schedule_name,
            cron=cron,
            timezone=user_timezone,
            graph_id=library_agent.graph_id,
            graph_name=library_agent.name,
            library_agent_id=library_agent.id,
            library_agent_link=library_agent_link,
        ).from_outside()


def _in_user_timezone(next_run_time: str | None, user_timezone: str) -> str:
    """A schedule's next run, which the scheduler gives in UTC, in the user's
    timezone; empty for a schedule with no next run, such as a paused one."""
    if not next_run_time:
        return ""
    return convert_utc_time_to_user_timezone(next_run_time, user_timezone)


def _input_defaults(graph: GraphModel) -> dict[str, Any]:
    """What a run fills an omitted input with."""
    return {
        name: field["default"]
        for name, field in graph.input_schema.get("properties", {}).items()
        if "default" in field
    }


def _unexpected_error(error: Exception, session: ChatSession) -> ErrorResponse:
    """The answer to a failure nobody anticipated.

    AutoPilot's model reads the detail to recover; an External API client gets
    none, as the v2 REST API's 500s carry none.
    """
    if session.external_caller:
        return ErrorResponse(
            message="Failed to process request", session_id=session.session_id
        ).from_outside()
    return ErrorResponse(
        message=f"Failed to process request: {error!s}",
        error=str(error),
        session_id=session.session_id,
    ).from_outside(str(error))


_NO_TRIAL = (
    "A routine's run doesn't try workflows out. Run it without dry_run, or say in your "
    "result what it would have needed."
)


def _not_in_a_run(why: str, session_id: str) -> ErrorResponse:
    return ErrorResponse(
        message=why, error=NOT_IN_A_ROUTINES_RUN, session_id=session_id
    )


def _provider_refusal(graph: GraphModel, session_id: str) -> ErrorResponse | None:
    """Refuse an agent whose blocks act with a provider's credentials the run
    may not use: the run's ceiling on connected accounts covers what it
    launches, as it covers its own blocks (``run_block``) and its sandbox."""
    denied = denied_graph_providers(get_current_permissions(), graph)
    if not denied:
        return None
    names = ", ".join(SUPPORTED_PROVIDERS[p]["name"] for p in denied)
    return ErrorResponse(
        message=(
            f"Workflow '{graph.name}' acts with the user's {names} account, which "
            "this run is not permitted to use. Tell the user it is outside what "
            "this run was allowed to do."
        ),
        session_id=session_id,
    ).from_outside(graph.name)


# One lookup for the run and for the gate: were they two, a drift between
# them would gate one graph and run another.
async def _agent_graph(
    user_id: str, session: ChatSession, params: RunAgentInput
) -> tuple[GraphModel | None, LibraryAgent | None]:
    """The workflow the call names, as the org the run belongs to sees it. For a
    team's expert it is the entry its team gave it, so at that entry's version:
    the call may name the listing, or the member's own entry for another one.

    Raises InAnotherOrganizationError for one in another of the user's orgs.
    """
    graph, library_agent = await _named_graph(user_id, session, params)
    if graph is None or acting_team_expert() is None:
        return graph, library_agent
    scope = await session_workflow_scope(user_id, session)
    given = scope.entry_of_graph.get(graph.id) if scope else None
    if scope is None or given is None:
        return graph, library_agent
    if library_agent and library_agent.id in scope.library_agent_ids:
        return graph, library_agent
    # Again, by the entry it was given: that one says which version it runs.
    return await _named_graph(
        user_id, session, params.model_copy(update={"library_agent_id": given})
    )


async def _named_graph(
    user_id: str, session: ChatSession, params: RunAgentInput
) -> tuple[GraphModel | None, LibraryAgent | None]:
    org_id, _ = await chat_tenancy(user_id, session)
    if params.library_agent_id:
        try:
            library_agent = await library_db().get_library_agent(
                params.library_agent_id,
                user_id,
                organization_id=session.organization_id,
                team_id_restriction=session.team_id,
            )
        except NotFoundError:
            # get_library_agent raises rather than returning None, so the
            # graph-id fallback this tool documents is only reachable here.
            library_agent = None
        library_agent = library_agent or (
            await library_db().get_library_agent_by_graph_id(
                user_id,
                params.library_agent_id,
                organization_id=session.organization_id,
                team_id_restriction=session.team_id,
                exact_scope=True,
            )
        )
        if library_agent is None or (
            library_agent.organization_id,
            library_agent.team_id,
        ) != (session.organization_id, session.team_id):
            return None, None
        # Keyed on the caller's own id: get_graph's org mode is for a
        # membership-verified request context, which a chat does not carry.
        # Sub-graphs are needed to aggregate the full set of required credentials.
        graph = await graph_db().get_graph(
            library_agent.graph_id,
            library_agent.graph_version,
            user_id=user_id,
            include_subgraphs=True,
            organization_id=session.organization_id,
            team_id=session.team_id,
        )
        if own_workflow_outside_tenant(graph, user_id, org_id):
            raise InAnotherOrganizationError()
        if graph is None and not in_tenant(library_agent.organization_id, org_id):
            raise InAnotherOrganizationError()
        return graph, library_agent
    username, agent_name = params.username_agent_slug.split("/", 1)
    # Only an approved listing resolves by slug, and a listing is public: the
    # caller's own workflow runs from here too, whichever org it belongs to.
    try:
        graph, _ = await fetch_graph_from_store_slug(username, agent_name)
    except NotFoundError:
        # The listing names a version that is no longer available.
        return None, None
    return graph, None


async def _preset_graph(
    user_id: str, session: ChatSession, preset_id: str
) -> tuple[LibraryAgentPreset | None, GraphModel | None]:
    preset = await library_db().get_preset(
        user_id=user_id,
        preset_id=preset_id,
        organization_id=session.organization_id,
        team_id=session.team_id,
        enforce_team_scope=True,
    )
    if preset is None or (preset.organization_id, preset.team_id, preset.expert_id) != (
        session.organization_id,
        session.team_id,
        session.expert_id,
    ):
        return None, None
    org_id, _ = await chat_tenancy(user_id, session)
    if not in_tenant(preset.organization_id, org_id):
        raise InAnotherOrganizationError()
    graph = await graph_db().get_graph(
        preset.graph_id,
        preset.graph_version,
        user_id=user_id,
        include_subgraphs=True,
        organization_id=session.organization_id,
        team_id=session.team_id,
    )
    # An untagged preset on the user's own workflow in another org.
    if own_workflow_outside_tenant(graph, user_id, org_id):
        raise InAnotherOrganizationError()
    return preset, graph


class InAnotherOrganizationError(Exception):
    """The workflow or preset a call names is in another of the user's orgs."""


async def _bind_builder_graph(
    user_id: str, session: ChatSession, params: RunAgentInput
) -> None:
    """Builder-bound sessions can omit the identifier: default to the bound
    graph so the LLM doesn't have to pass ids the user never sees."""
    builder_graph_id = session.metadata.builder_graph_id
    if not builder_graph_id or _names_an_agent(params):
        return
    library_agent = await library_db().get_library_agent_by_graph_id(
        user_id,
        builder_graph_id,
        organization_id=session.organization_id,
        team_id_restriction=session.team_id,
        exact_scope=True,
    )
    if library_agent and (library_agent.organization_id, library_agent.team_id) == (
        session.organization_id,
        session.team_id,
    ):
        params.library_agent_id = library_agent.id


def _call_key(
    user_id: str, session: ChatSession, params: RunAgentInput
) -> tuple[str, str, str, str, str | None, str | None]:
    return (
        user_id,
        params.library_agent_id or "",
        params.username_agent_slug,
        session.session_id,
        session.organization_id,
        session.team_id,
    )


def _not_for_team_experts(params: RunAgentInput) -> bool:
    """Whether a team's expert asks for more than a run now, which `_execute`
    refuses."""
    return acting_team_expert() is not None and bool(
        params.schedule_name or params.cron or params.preset_id or params.save_as_preset
    )


def _names_an_agent(params: RunAgentInput) -> bool:
    return bool(params.library_agent_id) or "/" in params.username_agent_slug


def _asks_for_inputs(graph: GraphModel, params: RunAgentInput) -> bool:
    """The input gates of ``_check_prerequisites``: the call runs nothing."""
    properties = graph.input_schema.get("properties", {})
    provided = set(params.inputs)
    if provided - set(properties):
        return True
    if params.use_defaults:
        return False
    required = set(graph.input_schema.get("required", []))
    return bool(properties and not provided) or bool(required - provided)
