from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import uuid
from datetime import UTC
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal

from pydantic import field_validator
from typing_extensions import TypedDict  # Needed for Python <3.12 compatibility

from backend.blocks._base import (
    Block,
    BlockCategory,
    BlockInput,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.blocks._person import PersonUse
from backend.copilot.active_turns import (
    MAX_TURN_LIFETIME_SECONDS,
    ConcurrentTurnLimitError,
    SessionNotIdle,
    running_turn_limit_message,
)
from backend.copilot.constants import (
    AUTOPILOT_BLOCK_ID,
    AUTOPILOT_BLOCK_TOOL_NAME,
    PER_TURN_SPEND_FLOOR_USD,
)
from backend.copilot.credit_billing import credits_can_pay_block_turns
from backend.copilot.permissions import (
    DISABLED_LEGACY_TOOL_NAMES,
    MAX_BLOCK_IDENTIFIERS,
    CopilotPermissions,
    ToolName,
    all_known_tool_names,
    validate_block_identifiers,
)
from backend.copilot.providers import SUPPORTED_PROVIDERS
from backend.data.db_accessors import credit_db
from backend.data.model import CredentialsField, CredentialsMetaInput, SchemaField
from backend.integrations.providers import ProviderName
from backend.util.exceptions import BlockExecutionError
from backend.util.settings import Settings

if TYPE_CHECKING:
    from backend.copilot.turn_pause import TurnPause
    from backend.data.execution import ExecutionContext

logger = logging.getLogger(__name__)

# Identifiers used when registering an AutoPilotBlock turn with the
# stream registry — distinguishes block-originated turns from sub-session
# or HTTP SSE turns in logs / observability. The tool name also rides the
# queue entry, so the executor can bill the turn to credits once the plan's
# AutoPilot allowance is used up.
_AUTOPILOT_TOOL_CALL_ID = "autopilot_block"
_AUTOPILOT_TOOL_NAME = AUTOPILOT_BLOCK_TOOL_NAME

# Ceiling on how long AutoPilotBlock.execute_copilot will wait for the
# enqueued turn's terminal event. Sourced from the shared turn-lifetime
# constant so the block-level wait, the per-user slot stale-cutoff, and
# any future per-turn timer all advance together.
_AUTOPILOT_BLOCK_MAX_WAIT_SECONDS = MAX_TURN_LIFETIME_SECONDS


class SubAgentRecursionError(BlockExecutionError):
    """Raised when the AutoPilot sub-agent nesting depth limit is exceeded.

    Inherits :class:`BlockExecutionError` — this is a known, handled
    runtime failure at the block level (caller nested AutoPilotBlocks
    beyond the configured limit). Surfaces with the block_name /
    block_id the block framework expects, instead of being wrapped in
    ``BlockUnknownError``.
    """

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            block_name="AutoPilotBlock",
            block_id=AUTOPILOT_BLOCK_ID,
        )


class AutoPilotOutOfBudgetError(BlockExecutionError):
    """The block's turn was refused when picked up: no AutoPilot budget left.

    A deliberate stop like the recursion limit, so it skips the recovery
    re-enqueue, which would only be refused again.
    """

    def __init__(self, pause: "TurnPause") -> None:
        super().__init__(
            message=_out_of_budget_message(pause),
            block_name="AutoPilotBlock",
            block_id=AUTOPILOT_BLOCK_ID,
        )


class AutoPilotTurnRefusedError(RuntimeError):
    """The platform declined to start the block's turn. Nothing ran, so it
    skips the recovery re-run."""


class ToolCallEntry(TypedDict):
    """A single tool invocation record from an autopilot execution."""

    tool_call_id: str
    tool_name: str
    input: Any
    output: Any | None
    success: bool | None


class TokenUsage(TypedDict):
    """Aggregated token counts from the autopilot stream."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


CodexAutoPilotCredentials = CredentialsMetaInput[
    Literal[ProviderName.CODEX],
    Literal["oauth2"],
]


class AutoPilotTransport(str, Enum):
    """Which account pays for the model calls this block makes.

    `platform` spends AutoGPT credits; `codex_app_server` spends the user's own
    ChatGPT subscription. Because the two bill differently, the choice is
    explicit rather than inferred from whether a credential happens to be set.
    """

    PLATFORM = "platform"
    CODEX_APP_SERVER = "codex_app_server"

    @classmethod
    def __get_pydantic_json_schema__(cls, schema, handler):
        json_schema = handler(schema)
        json_schema["enumNames"] = ["AutoGPT Platform", "ChatGPT"]
        return json_schema


class AutoPilotBlock(Block):
    """Execute tasks using AutoGPT AutoPilot with full access to platform tools.

    The autopilot can manage agents, access workspace files, fetch web content,
    run blocks, and more. This block enables sub-agent patterns (autopilot calling
    autopilot) and scheduled autopilot execution via the agent executor.
    """

    person_use = PersonUse.THEIR_ACCOUNT

    # Coordination block: an autopilot run is a multi-step agentic loop that
    # can dispatch sub-agents (recursively) and orchestrate platform tools.
    # Applying the leaf-block wall-clock cap would false-positive on
    # legitimately long autopilot runs; rely on per-LLM-call timeouts and
    # downstream sub-graph caps for bounding.
    execution_timeout_seconds: int | None = None
    # Outlasts the turn's own wait, so its timeout branch still enqueues recovery.
    direct_run_timeout_seconds = _AUTOPILOT_BLOCK_MAX_WAIT_SECONDS + 300

    class Input(BlockSchemaInput):
        """Input schema for the AutoPilot block."""

        prompt: str = SchemaField(
            description=(
                "The task or instruction for the autopilot to execute. "
                "The autopilot has access to platform tools like agent management, "
                "workspace files, web fetch, block execution, and more."
            ),
            placeholder="Find my agents and list them",
            advanced=False,
        )

        system_context: str = SchemaField(
            description=(
                "Optional additional context prepended to the prompt. "
                "Use this to constrain autopilot behavior, provide domain "
                "context, or set output format requirements."
            ),
            default="",
            advanced=True,
        )

        transport: AutoPilotTransport | None = SchemaField(
            title="Transport",
            default=None,
            placeholder="Select a transport",
            description=(
                "Run on platform credits, or on your connected ChatGPT "
                "subscription if supported by your plan."
            ),
            advanced=False,
        )

        codex_credentials: CodexAutoPilotCredentials = CredentialsField(
            title="ChatGPT / Codex connection",
            description="Connected ChatGPT subscription used by the Codex transport.",
            default=None,
            credential_reference_only=True,
            discriminator="transport",
            discriminator_mapping={
                AutoPilotTransport.CODEX_APP_SERVER.value: ProviderName.CODEX,
            },
            credential_free_discriminator_values={
                AutoPilotTransport.PLATFORM.value,
            },
            json_schema_extra={
                "secret": True,
                "advanced": False,
            },
        )

        session_id: str = SchemaField(
            description=(
                "Session ID to continue an existing autopilot conversation. "
                "Leave empty to start a new session. "
                "Use the session_id output from a previous run to continue."
            ),
            default="",
            advanced=True,
        )

        max_recursion_depth: int = SchemaField(
            description=(
                "Maximum nesting depth when the autopilot calls this block "
                "recursively (sub-agent pattern). Prevents infinite loops."
            ),
            default=3,
            ge=1,
            le=10,
            advanced=True,
        )

        tools: list[ToolName] = SchemaField(
            description=(
                "Tool names to filter. Works with tools_exclude to form an "
                "allow-list or deny-list. "
                "Leave empty to apply no tool filter."
            ),
            default=[],
            advanced=True,
        )

        tools_exclude: bool = SchemaField(
            description=(
                "Controls how the 'tools' list is interpreted. "
                "True (default): 'tools' is a deny-list — listed tools are blocked, "
                "all others are allowed. An empty 'tools' list means allow everything. "
                "False: 'tools' is an allow-list — only listed tools are permitted."
            ),
            default=True,
            advanced=True,
        )

        blocks: list[str] = SchemaField(
            description=(
                "Block identifiers to filter when the copilot runs blocks via run_capability. "
                "Each entry can be: a block name (e.g. 'HTTP Request'), "
                "a full block UUID, or the first 8 hex characters of the UUID "
                "(e.g. 'c069dc6b'). Works with blocks_exclude. "
                "Leave empty to apply no block filter."
            ),
            default=[],
            advanced=True,
            max_length=MAX_BLOCK_IDENTIFIERS,
        )

        blocks_exclude: bool = SchemaField(
            description=(
                "Controls how the 'blocks' list is interpreted. "
                "True (default): 'blocks' is a deny-list — listed blocks are blocked, "
                "all others are allowed. An empty 'blocks' list means allow everything. "
                "False: 'blocks' is an allow-list — only listed blocks are permitted."
            ),
            default=True,
            advanced=True,
        )

        providers: list[str] = SchemaField(
            description=(
                "Connected-account providers (e.g. 'github') whose accounts "
                "the run may use: from code in the sandbox, and through blocks "
                "that act with that provider's credentials. Works with "
                "providers_exclude. Leave empty to apply no provider filter."
            ),
            default=[],
            advanced=True,
        )

        providers_exclude: bool = SchemaField(
            description=(
                "Controls how the 'providers' list is interpreted. "
                "True (default): 'providers' is a deny-list — listed providers "
                "are blocked, all others are allowed. An empty 'providers' list "
                "means allow everything. False: 'providers' is an allow-list — "
                "of the supported connected-account providers, only listed "
                "ones are permitted. Other providers are not covered."
            ),
            default=True,
            advanced=True,
        )

        dry_run: bool = SchemaField(
            description=(
                "When enabled, run_capability and run_agent tool calls in this "
                "autopilot session are forced to use dry-run simulation mode. "
                "No real API calls, side effects, or credits are consumed "
                "by those tools. Useful for testing agent wiring and "
                "previewing outputs. "
                "Only applies when creating a new session (session_id is empty). "
                "When reusing an existing session_id, the session's original "
                "dry_run setting is preserved."
            ),
            default=False,
            advanced=True,
        )

        # timeout_seconds removed: the SDK manages its own heartbeat-based
        # timeouts internally; wrapping with asyncio.timeout corrupts the
        # SDK's internal stream (see service.py CRITICAL comment).

        @field_validator("tools", mode="before")
        @classmethod
        def strip_disabled_legacy_tools(cls, tools: Any) -> Any:
            if not isinstance(tools, list):
                return tools
            return [tool for tool in tools if tool not in DISABLED_LEGACY_TOOL_NAMES]

        @classmethod
        def get_input_defaults(cls, data: BlockInput) -> BlockInput:
            """Keep a legacy node on the ChatGPT subscription it chose.

            Deleting the connection of a node saved without a `transport`
            used to store `codex_credentials: {}`, which now reads as "not
            configured" and would move the node onto platform credits. Pin
            the transport so the run reports the missing connection instead.
            """
            if data.get("transport") is None and data.get("codex_credentials") == {}:
                return {**data, "transport": AutoPilotTransport.CODEX_APP_SERVER.value}
            return data

    class Output(BlockSchemaOutput):
        """Output schema for the AutoPilot block."""

        response: str = SchemaField(
            description="The final text response from the autopilot."
        )
        tool_calls: list[ToolCallEntry] = SchemaField(
            description=(
                "List of tools called during execution. Each entry has "
                "tool_call_id, tool_name, input, output, and success fields."
            ),
        )
        conversation_history: str = SchemaField(
            description=(
                "Current turn messages (user prompt + assistant reply) as JSON. "
                "It can be used for logging or analysis."
            ),
        )
        session_id: str = SchemaField(
            description=(
                "Session ID for this conversation. "
                "Pass this back to continue the conversation in a future run."
            ),
        )
        token_usage: TokenUsage = SchemaField(
            description=(
                "Token usage statistics: prompt_tokens, "
                "completion_tokens, total_tokens."
            ),
        )

    def __init__(self):
        super().__init__(
            id=AUTOPILOT_BLOCK_ID,
            description=(
                "Execute tasks using AutoGPT AutoPilot with full access to "
                "platform tools (agent management, workspace files, web fetch, "
                "block execution, and more). Enables sub-agent patterns and "
                "scheduled autopilot execution."
            ),
            categories={BlockCategory.AI, BlockCategory.AGENT},
            input_schema=AutoPilotBlock.Input,
            output_schema=AutoPilotBlock.Output,
            test_input={
                "prompt": "List my agents",
                "system_context": "",
                "session_id": "",
                "max_recursion_depth": 3,
            },
            test_output=[
                ("response", "You have 2 agents: Agent A and Agent B."),
                ("tool_calls", []),
                (
                    "conversation_history",
                    '[{"role": "user", "content": "List my agents"}]',
                ),
                ("session_id", "test-session-id"),
                (
                    "token_usage",
                    {
                        "prompt_tokens": 100,
                        "completion_tokens": 50,
                        "total_tokens": 150,
                    },
                ),
            ],
            test_mock={
                "create_session": lambda *args, **kwargs: "test-session-id",
                "execute_copilot": lambda *args, **kwargs: (
                    "You have 2 agents: Agent A and Agent B.",
                    [],
                    '[{"role": "user", "content": "List my agents"}]',
                    "test-session-id",
                    {
                        "prompt_tokens": 100,
                        "completion_tokens": 50,
                        "total_tokens": 150,
                    },
                ),
            },
        )

    async def create_session(
        self,
        user_id: str,
        *,
        dry_run: bool,
        organization_id: str | None = None,
        team_id: str | None = None,
        expert_id: str | None = None,
        llm_auth_provider: Literal["platform", "codex"] = "platform",
        llm_credential_id: str | None = None,
    ) -> str:
        """Create a new chat session and return its ID (mockable for tests)."""
        from backend.copilot.model import create_chat_session  # avoid circular import

        # Checked here; the session is made in a call that checks the user's
        # access there again (`backend.copilot.db.create_chat_session`).
        if not await credit_db().has_live_resource_access(
            user_id, organization_id, team_id, "create"
        ):
            raise BlockExecutionError(
                "The selected workspace is no longer available.",
                "AutoPilotBlock",
                AUTOPILOT_BLOCK_ID,
            )
        session = await create_chat_session(
            user_id,
            dry_run=dry_run,
            organization_id=organization_id,
            team_id=team_id,
            # The run's expert scope: its grants and tools follow the
            # session.
            expert_id=expert_id,
            # The prompt of a graph run is machine-authored and may quote
            # untrusted upstream data, so this session must not reach the
            # tools that restaff the user's team.
            origin="automation",
            text_only_result=True,
            for_workflow=True,
            llm_auth_provider=llm_auth_provider,
            llm_credential_id=llm_credential_id,
        )
        if (session.organization_id, session.team_id, session.expert_id) != (
            organization_id,
            team_id,
            expert_id,
        ):
            raise BlockExecutionError(
                "The AutoPilot session was created outside the requested scope.",
                "AutoPilotBlock",
                AUTOPILOT_BLOCK_ID,
            )
        return session.session_id

    async def execute_copilot(
        self,
        prompt: str,
        system_context: str,
        session_id: str,
        max_recursion_depth: int,
        user_id: str,
        permissions: "CopilotPermissions | None" = None,
    ) -> tuple[str, list[ToolCallEntry], str, str, TokenUsage]:
        """Invoke the copilot on the copilot_executor queue and aggregate the
        result.

        Delegates to :func:`run_copilot_turn_via_queue` — the shared
        primitive used by ``run_sub_session`` too — which creates the
        stream_registry meta record, enqueues the job, and waits on the
        Redis stream for the terminal event. Any available
        copilot_executor worker picks up the job, so this call survives
        the graph-executor worker dying mid-turn (RabbitMQ redelivers).

        Args:
            prompt: The user task/instruction.
            system_context: Optional context prepended to the prompt.
            session_id: Chat session to use.
            max_recursion_depth: Maximum allowed recursion nesting.
            user_id: Authenticated user ID.
            permissions: Optional capability filter restricting tools/blocks.

        Returns:
            A tuple of (response_text, tool_calls, history_json, session_id, usage).
        """
        from backend.copilot.sdk.session_waiter import (
            run_copilot_turn_via_queue,  # avoid circular import
        )
        from backend.copilot.tools.render_ui import (
            without_render_ui,  # avoid circular import
        )

        tokens = _check_recursion(max_recursion_depth)
        perm_token = None
        try:
            effective_permissions, perm_token = _merge_inherited_permissions(
                permissions
            )
            effective_prompt = prompt
            if system_context:
                effective_prompt = f"[System Context: {system_context}]\n\n{prompt}"

            outcome, result = await run_copilot_turn_via_queue(
                session_id=session_id,
                user_id=user_id,
                message=effective_prompt,
                # Graph block execution is synchronous from the caller's
                # perspective — wait effectively as long as needed. The
                # SDK enforces its own idle-based timeout inside the
                # stream_registry pipeline.
                timeout=_AUTOPILOT_BLOCK_MAX_WAIT_SECONDS,
                # The block outputs only the final text, so no turn it runs
                # may put the answer in cards, a resumed session included.
                # The ceiling nested runs inherit stays as the graph set it.
                permissions=without_render_ui(effective_permissions),
                tool_call_id=_AUTOPILOT_TOOL_CALL_ID,
                tool_name=_AUTOPILOT_TOOL_NAME,
                # Never ride an in-flight turn: the prompt would execute under
                # THAT turn's envelope and permissions, dropping this block's
                # own filter. Same hole the three spawn tools close.
                allow_queue=False,
            )
            if outcome == "rejected_concurrent_turn_cap":
                # No session record / transcript was created — the slot
                # cap rejected before ``create_session`` ran. Surface a
                # message that points at the actionable cause rather
                # than the empty transcript.
                raise AutoPilotTurnRefusedError(running_turn_limit_message())
            if outcome == "failed":
                raise RuntimeError(
                    "AutoPilot turn failed — see the session's transcript"
                )
            if outcome == "running":
                raise RuntimeError(
                    "AutoPilot turn did not complete within "
                    f"{_AUTOPILOT_BLOCK_MAX_WAIT_SECONDS}s — session "
                    f"{session_id}"
                )
            if outcome == "refused" and result.pause is not None:
                # The executor refused the turn for want of budget.
                raise AutoPilotOutOfBudgetError(result.pause)
            if outcome == "refused":
                # Terminal, like the branches above: nothing ran, so the
                # SessionResult carries only the refusal and its empty
                # response_text would otherwise render as a successful turn.
                raise AutoPilotTurnRefusedError(
                    result.refusal or "AutoPilot turn was refused"
                )

            # Build a lightweight conversation summary from the aggregated data.
            # When ``result.queued`` is True the prompt rode on an already-
            # in-flight turn (``run_copilot_turn_via_queue`` queued it and
            # waited on the existing turn's stream); the aggregated result
            # is still valid, so the same rendering path applies.
            turn_messages: list[dict[str, Any]] = [
                {"role": "user", "content": effective_prompt},
            ]
            if result.tool_calls:
                turn_messages.append(
                    {
                        "role": "assistant",
                        "content": result.response_text,
                        "tool_calls": [tc.model_dump() for tc in result.tool_calls],
                    }
                )
            else:
                turn_messages.append(
                    {"role": "assistant", "content": result.response_text}
                )
            history_json = json.dumps(turn_messages, default=str)

            tool_calls: list[ToolCallEntry] = [
                {
                    "tool_call_id": tc.tool_call_id,
                    "tool_name": tc.tool_name,
                    "input": tc.input,
                    "output": tc.output,
                    "success": tc.success,
                }
                for tc in result.tool_calls
            ]

            usage: TokenUsage = {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.total_tokens,
            }

            return (
                result.response_text,
                tool_calls,
                history_json,
                session_id,
                usage,
            )
        finally:
            _reset_recursion(tokens)
            if perm_token is not None:
                _inherited_permissions.reset(perm_token)

    async def run(
        self,
        input_data: Input,
        *,
        execution_context: ExecutionContext,
        **kwargs,
    ) -> BlockOutput:
        """Validate inputs, invoke the autopilot, and yield structured outputs.

        Yields session_id even on failure so callers can inspect/resume the session.
        """
        if not input_data.prompt.strip():
            yield "error", "Prompt cannot be empty."
            return

        if not execution_context.user_id:
            yield "error", "Cannot run autopilot without an authenticated user."
            return

        if input_data.max_recursion_depth < 1:
            yield "error", "max_recursion_depth must be at least 1."
            return

        # Validate and build permissions eagerly — fail before creating a session.
        permissions = await _build_and_validate_permissions(input_data)
        if isinstance(permissions, str):
            # Validation error returned as a string message.
            yield "error", permissions
            return

        # Create session eagerly so the user always gets the session_id,
        # even if the downstream stream fails (avoids orphaned sessions).
        codex_connection = input_data.codex_credentials
        # `transport` is optional precisely so "never chosen" stays
        # distinguishable from "deliberately platform". A filled-in default
        # cannot express that difference, and reading one as a real choice
        # would silently move legacy agents onto platform credits.
        if input_data.transport is None:
            # Saved before the field existed: the connection *is* the choice.
            use_codex = codex_connection is not None
            if use_codex:
                logger.warning(
                    "AutoPilot node has a ChatGPT connection but no transport "
                    "set — billing to the connection. Run "
                    "`python -m backend.data.autopilot_migrate --apply`."
                )
        elif input_data.transport == AutoPilotTransport.CODEX_APP_SERVER:
            if codex_connection is None:
                # Falling back to platform here would bill a different account
                # than the one the user asked for, without saying so.
                yield (
                    "error",
                    (
                        "The ChatGPT transport needs a connected ChatGPT account. "
                        "Connect one, or switch this step to platform credits."
                    ),
                )
                return
            use_codex = True
        elif input_data.transport == AutoPilotTransport.PLATFORM:
            # Explicit platform: honour it even if a connection is still
            # attached, otherwise the user cannot move a step back onto
            # platform credits once codex has been configured.
            use_codex = False
        else:
            yield "error", f"Unsupported AutoPilot transport: {input_data.transport}"
            return
        sid = input_data.session_id
        if not sid:
            sid = await self.create_session(
                execution_context.user_id,
                dry_run=input_data.dry_run or execution_context.dry_run,
                organization_id=execution_context.organization_id,
                team_id=execution_context.team_id,
                expert_id=execution_context.expert_id,
                llm_auth_provider=("codex" if use_codex else "platform"),
                llm_credential_id=(codex_connection.id if use_codex else None),
            )
        else:
            # Validate on every resume, not just codex ones. Gating this on
            # `use_codex` let an explicit `platform` node resume a session that
            # was created against codex, which then billed the ChatGPT
            # subscription the user had just opted out of.
            from backend.copilot.model import (
                continue_for_workflow,
                get_chat_session_metadata,
            )

            existing_session = await get_chat_session_metadata(
                sid,
                execution_context.user_id,
            )
            if existing_session is None:
                yield "session_id", sid
                yield (
                    "error",
                    (
                        "The AutoPilot session was not found. Start a new session "
                        "or check that the session ID belongs to this account."
                    ),
                )
                return

            # The workspace first; the expert is checked below, after the
            # origin, with its own message.
            if (existing_session.organization_id, existing_session.team_id) != (
                execution_context.organization_id,
                execution_context.team_id,
            ):
                yield "session_id", sid
                yield (
                    "error",
                    (
                        "The AutoPilot session belongs to a different workspace. "
                        "Start a new session for this graph run."
                    ),
                )
                return

            # `create_session` stamps origin="automation" so this block's
            # machine-authored prompt can never reach the staffing tools.
            # Resuming has to hold the same line: without this check a graph
            # could pass the user's own interactive session_id and run its
            # prompt under an origin that `autopilot_session_guard` accepts.
            #
            # Positively `interactive` only, never "not automation": a session
            # persisted before `origin` existed reads back as None, and every
            # graph that stores a session_id and re-feeds it on the next run
            # holds one of those. Refusing those would break live automations
            # to close a hole they never opened — the staffing guard is where
            # an unknown origin fails closed instead.
            if existing_session.metadata.origin == "interactive":
                yield "session_id", sid
                yield (
                    "error",
                    (
                        "That AutoPilot session was started by a person, not by an "
                        "automation. Start a new session for this graph run."
                    ),
                )
                return

            if existing_session.expert_id != execution_context.expert_id:
                yield "session_id", sid
                yield "error", (
                    "That AutoPilot session belongs to a different assistant "
                    "than this graph run. Start a new session for this graph run."
                )
                return

            expected_provider = "codex" if use_codex else "platform"
            expected_credential = codex_connection.id if use_codex else None
            if (
                existing_session.metadata.llm_auth_provider != expected_provider
                or existing_session.metadata.llm_credential_id != expected_credential
            ):
                yield "session_id", sid
                yield (
                    "error",
                    (
                        "The AutoPilot session uses a different transport or connection. "
                        "Start a new session for this selection."
                    ),
                )
                return

            if not await continue_for_workflow(existing_session):
                yield "session_id", sid
                yield (
                    "error",
                    (
                        "That chat with Otto knows what your organization says about "
                        "itself, which a workflow isn't told. Start a new session "
                        "for this workflow."
                    ),
                )
                return

        # A run outside any organization has nothing to check (the check allows
        # it), so it makes no call to the database manager.
        if (
            execution_context.organization_id is not None
            and not await credit_db().has_live_resource_access(
                execution_context.user_id,
                execution_context.organization_id,
                execution_context.team_id,
                "execute",
            )
        ):
            yield "session_id", sid
            yield "error", "The selected workspace is no longer available."
            return

        # NOTE: No asyncio.timeout() here — the SDK manages its own
        # heartbeat-based timeouts internally.  Wrapping with asyncio.timeout
        # would cancel the task mid-flight, corrupting the SDK's internal
        # anyio memory stream (see service.py CRITICAL comment).
        try:
            response, tool_calls, history, _, usage = await self.execute_copilot(
                prompt=input_data.prompt,
                system_context=input_data.system_context,
                session_id=sid,
                max_recursion_depth=input_data.max_recursion_depth,
                user_id=execution_context.user_id,
                permissions=permissions,
            )

            yield "response", response
            yield "tool_calls", tool_calls
            yield "conversation_history", history
            yield "session_id", sid
            yield "token_usage", usage
        except asyncio.CancelledError:
            yield "session_id", sid
            yield "error", "AutoPilot execution was cancelled."
            raise
        except (
            SubAgentRecursionError,
            AutoPilotOutOfBudgetError,
            AutoPilotTurnRefusedError,
        ) as exc:
            # Deliberate block — re-enqueueing would immediately hit the limit
            # again, so skip recovery and just surface the error.
            yield "session_id", sid
            yield "error", str(exc)
        except Exception as exc:
            yield "session_id", sid
            # Recovery enqueue must happen BEFORE yielding "error": the block
            # framework (_base.execute) raises BlockExecutionError immediately
            # when it sees ("error", ...) and stops consuming the generator,
            # so any code after that yield is dead code in production.
            effective_prompt = input_data.prompt
            if input_data.system_context:
                effective_prompt = (
                    f"[System Context: {input_data.system_context}]\n\n"
                    f"{input_data.prompt}"
                )
            try:
                await _enqueue_for_recovery(
                    sid,
                    execution_context.user_id,
                    effective_prompt,
                    input_data.dry_run or execution_context.dry_run,
                    execution_context.organization_id,
                    execution_context.team_id,
                    execution_context.expert_id,
                    permissions=_with_inherited_permissions(permissions),
                )
            except asyncio.CancelledError:
                # Task cancelled during recovery — still yield the error
                # so the session_id + error pair is visible before re-raising.
                yield "error", str(exc)
                raise
            except Exception:
                logger.warning(
                    "AutoPilot session %s: recovery enqueue raised unexpectedly",
                    sid[:12],
                    exc_info=True,
                )
            yield "error", str(exc)


# ---------------------------------------------------------------------------
# Helpers – placed after the block class for top-down readability.
# ---------------------------------------------------------------------------


def _out_of_budget_message(pause: "TurnPause") -> str:
    """What a graph run shows for a turn refused for want of budget.

    Where credits can pay for block turns (``credits_can_pay_block_turns``),
    the executor runs one on the credit balance once the plan's allowance is
    used up, so a refusal means the balance can't pay for it either: the
    message says both and how to add credits. Elsewhere it says only that the
    allowance is used up. Either way it ends with when the allowance resets,
    if it does.
    """
    allowance = "the trial's" if pause.reason == "trial" else "your plan's"
    credits_url = f"{Settings().config.frontend_base_url.rstrip('/')}/profile/credits"
    message = (
        f"Out of budget: {allowance} allowance is used up, "
        "and your credit balance doesn't cover a run (it needs at least "
        f"${PER_TURN_SPEND_FLOOR_USD:.2f}). Add credits at {credits_url} to "
        "run it on credits."
        if credits_can_pay_block_turns()
        else f"Out of budget: {allowance} allowance is used up."
    )
    if pause.resets_at is None:
        return message
    resets_at = pause.resets_at.astimezone(UTC)
    return f"{message} The allowance resets {resets_at:%Y-%m-%d %H:%M} UTC."


# Task-scoped recursion depth counter & chain-wide limit.
# contextvars are scoped to the current asyncio task, so concurrent
# graph executions each get independent counters.
_autopilot_recursion_depth: contextvars.ContextVar[int] = contextvars.ContextVar(
    "_autopilot_recursion_depth", default=0
)
_autopilot_recursion_limit: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "_autopilot_recursion_limit", default=None
)


def _check_recursion(
    max_depth: int,
) -> tuple[contextvars.Token[int], contextvars.Token[int | None]]:
    """Check and increment recursion depth.

    Returns ContextVar tokens that must be passed to ``_reset_recursion``
    when the caller exits to restore the previous depth.

    Raises:
        SubAgentRecursionError: If the current depth already meets or exceeds the limit.
    """
    current = _autopilot_recursion_depth.get()
    inherited = _autopilot_recursion_limit.get()
    limit = max_depth if inherited is None else min(inherited, max_depth)
    if current >= limit:
        raise SubAgentRecursionError(
            f"AutoPilot recursion depth limit reached ({limit}). "
            "The autopilot has called itself too many times."
        )
    return (
        _autopilot_recursion_depth.set(current + 1),
        _autopilot_recursion_limit.set(limit),
    )


def _reset_recursion(
    tokens: tuple[contextvars.Token[int], contextvars.Token[int | None]],
) -> None:
    """Restore recursion depth and limit to their previous values."""
    _autopilot_recursion_depth.reset(tokens[0])
    _autopilot_recursion_limit.reset(tokens[1])


# ---------------------------------------------------------------------------
# Permission helpers
# ---------------------------------------------------------------------------

# Inherited permissions from a parent AutoPilotBlock execution.
# This acts as a ceiling: child executions can only be more restrictive.
_inherited_permissions: contextvars.ContextVar["CopilotPermissions | None"] = (
    contextvars.ContextVar("_inherited_permissions", default=None)
)


async def _build_and_validate_permissions(
    input_data: "AutoPilotBlock.Input",
) -> "CopilotPermissions | str":
    """Build a :class:`CopilotPermissions` from block input and validate it.

    Returns a :class:`CopilotPermissions` on success or a human-readable
    error string if validation fails.
    """
    # Tool names are validated by Pydantic via the ToolName Literal type
    # at model construction time — no runtime check needed here.
    # Validate block identifiers against live block registry.
    if len(input_data.blocks) > MAX_BLOCK_IDENTIFIERS:
        return (
            f"'blocks' can list at most {MAX_BLOCK_IDENTIFIERS} block "
            f"identifiers, got {len(input_data.blocks)}."
        )
    if input_data.blocks:
        invalid_blocks = await validate_block_identifiers(input_data.blocks)
        if invalid_blocks:
            return (
                f"Unknown block identifier(s) in 'blocks': {invalid_blocks}. "
                "Use find_capability to discover valid block names and IDs. "
                "You may also use the first 8 characters of a block UUID."
            )

    unknown_providers = [
        p for p in input_data.providers if p not in SUPPORTED_PROVIDERS
    ]
    if unknown_providers:
        return (
            f"Unknown provider(s) in 'providers': {unknown_providers}. "
            f"Known providers: {sorted(SUPPORTED_PROVIDERS)}."
        )

    return CopilotPermissions(
        tools=list(input_data.tools),
        tools_exclude=input_data.tools_exclude,
        blocks=input_data.blocks,
        blocks_exclude=input_data.blocks_exclude,
        providers=list(input_data.providers),
        providers_exclude=input_data.providers_exclude,
    )


def _merge_inherited_permissions(
    permissions: "CopilotPermissions | None",
) -> "tuple[CopilotPermissions | None, contextvars.Token[CopilotPermissions | None] | None]":
    """Merge *permissions* with any inherited parent permissions.

    The merged result is stored back into the contextvar so that any nested
    AutoPilotBlock invocation (sub-agent) inherits the merged ceiling.

    Returns a tuple of (merged_permissions, reset_token).  The caller MUST
    reset the contextvar via ``_inherited_permissions.reset(token)`` in a
    ``finally`` block when ``reset_token`` is not None — this prevents
    permission leakage between sequential independent executions in the same
    asyncio task.
    """
    merged = _with_inherited_permissions(permissions)
    if merged is None:
        return None, None
    # Store merged permissions as the new inherited ceiling for nested calls.
    # Return the token so the caller can restore the previous value in finally.
    token = _inherited_permissions.set(merged)
    return merged, token


def _with_inherited_permissions(
    permissions: "CopilotPermissions | None",
) -> "CopilotPermissions | None":
    """*permissions* narrowed by any parent AutoPilotBlock's ceiling."""
    parent = _inherited_permissions.get()
    if parent is None:
        return permissions
    # allow-all; narrowed by the parent
    own = permissions or CopilotPermissions()
    return own.merged_with_parent(parent, all_known_tool_names())


# ---------------------------------------------------------------------------
# Recovery helpers
# ---------------------------------------------------------------------------


async def _enqueue_for_recovery(
    session_id: str,
    user_id: str,
    message: str,
    dry_run: bool,
    organization_id: str | None,
    team_id: str | None,
    expert_id: str | None,
    *,
    permissions: "CopilotPermissions | None",
) -> None:
    """Re-run an orphaned sub-agent session so a fresh executor picks it up.

    When ``execute_copilot`` raises an unexpected exception the sub-agent
    session is left with ``last_role=user`` and no active consumer — identical
    to the state that caused Toran's reports of silent sub-agents.  Sending
    the original prompt again lets the executor service resume the session
    without manual intervention.

    It starts through ``schedule_turn`` like any other turn, under the block's
    *permissions*, so the turn cap and the block's tool filter hold for it; a
    re-run that is declined there is dropped.

    Skipped for dry-run sessions (no real consumers listen to the queue for
    simulated sessions).  Any failure to publish is logged and swallowed so
    it never masks the original exception.
    """
    if dry_run:
        return
    try:
        from backend.copilot.executor.utils import (  # avoid circular import
            schedule_turn,
        )
        from backend.copilot.model import get_chat_session
        from backend.copilot.tools.render_ui import without_render_ui
        from backend.copilot.tree import TreeRefusal

        session = await get_chat_session(session_id, user_id)
        if session is None or (
            session.organization_id,
            session.team_id,
            session.expert_id,
        ) != (organization_id, team_id, expert_id):
            logger.warning(
                "AutoPilot session %s: copilot_session_not_found",
                session_id[:12],
            )
            return

        # Checked here; the turn checks again when it starts.
        if not await credit_db().has_live_resource_access(
            user_id, organization_id, team_id, "execute"
        ):
            logger.warning(
                "AutoPilot session %s: workspace access revoked", session_id[:12]
            )
            return
        try:
            await asyncio.wait_for(
                schedule_turn(
                    session_id=session_id,
                    user_id=user_id,
                    turn_id=str(uuid.uuid4()),
                    message=message,
                    tool_call_id=_AUTOPILOT_TOOL_CALL_ID,
                    tool_name=_AUTOPILOT_TOOL_NAME,
                    organization_id=organization_id,
                    team_id=team_id,
                    llm_auth_provider=session.metadata.llm_auth_provider,
                    llm_credential_id=session.metadata.llm_credential_id,
                    permissions=without_render_ui(permissions),
                ),
                timeout=10,
            )
        except (ConcurrentTurnLimitError, SessionNotIdle, TreeRefusal) as declined:
            logger.warning(
                "AutoPilot session %s: recovery not started (%s)",
                session_id[:12],
                type(declined).__name__,
            )
            return
        logger.info("AutoPilot session %s enqueued for recovery", session_id[:12])
    except Exception:
        logger.warning(
            "AutoPilot session %s: failed to enqueue for recovery",
            session_id[:12],
            exc_info=True,
        )
