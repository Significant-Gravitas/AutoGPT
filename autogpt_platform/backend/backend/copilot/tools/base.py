"""Base classes and shared utilities for chat tools."""

import asyncio
import json
import logging
import uuid
from collections import deque
from typing import TYPE_CHECKING, Any, Literal, Sequence

import sentry_sdk
from openai.types.chat import ChatCompletionToolParam
from prisma.enums import APIKeyPermission
from prisma.errors import ClientNotConnectedError

from backend.copilot.ai_spans import mark_tool_failed, mark_tool_raised, tool_span
from backend.copilot.context import (
    args_already_bound,
    get_current_envelope,
    get_workspace_manager,
)
from backend.copilot.expert_reach import carry_own_team_only
from backend.copilot.google_data_redaction import (
    GOOGLE_DATA_METADATA_KEY,
    is_google_call,
    remember_cut_google_output,
    remember_google_output,
    tracing_google_data,
)
from backend.copilot.model import ChatSession
from backend.copilot.response_model import (
    MAX_TOOL_OUTPUT_SIZE,
    StreamToolOutputAvailable,
)
from backend.copilot.session_permissions import is_unwatched_run, team_expert_tools
from backend.copilot.stopped_call import Stopped
from backend.copilot.tool_call_context import tool_call_context
from backend.copilot.tool_image import HeldImage, parse_held_image
from backend.copilot.tools.team_expert_answers import (
    answer_for_team_expert,
    note_addresses,
)
from backend.copilot.trial_reads import trial_reads_fresh
from backend.copilot.turn_tracing import tool_transaction
from backend.copilot.unwatched_run import NOT_IN_A_ROUTINES_RUN
from backend.data.acting_for import access_to_act_for, acting_for
from backend.data.activity_event import ActivityEventDraft
from backend.data.db_accessors import (
    LiveResourceAccessGuard,
    LiveResourceAccessRevoked,
    LiveResourceAccessUnconfirmed,
    activity_event_db,
    credit_db,
)
from backend.data.tenancy import ResourceAccess
from backend.data.workspace_internal import TOOL_OUTPUT_PURPOSE
from backend.integrations.credential_scope import (
    acting_as,
    acting_team_expert,
    credential_scope,
)
from backend.integrations.expert_connections import team_expert_actor
from backend.util import tracing
from backend.util.exceptions import ExpertNotFoundError
from backend.util.truncate import truncate

from .capability_gates import call_denied, gate_denied_error
from .external_links import caller_strings
from .models import (
    ApprovalRequiredResponse,
    ErrorResponse,
    NeedLoginResponse,
    ResponseType,
    ToolResponseBase,
    answering_external_caller,
)

if TYPE_CHECKING:
    from backend.copilot.gate import Decision
    from backend.copilot.gate.executed_files import RunFiles
    from backend.copilot.gate.headline import Headline
    from backend.copilot.gate.subject import Subject

logger = logging.getLogger(__name__)

# What a tool answers in a chat whose expert, a team's, can't be worked with now.
_EXPERT_GONE = (
    "This expert isn't available any more, so nothing was done. Ask the user to "
    "start a new chat."
)

# Outputs that stop a call to wait on the user (an approval card, a sign-in),
# which is not the tool failing.  The chat mounts the card from the output's
# own JSON, so these are never digested or previewed, however long.
_AWAITING_THE_USER = frozenset(
    {
        ResponseType.APPROVAL_REQUIRED.value,
        ResponseType.NEED_LOGIN.value,
        ResponseType.REVIEW_REQUIRED.value,
    }
)

# The Claude CLI saves any tool result longer than 50,000 characters (it
# counts characters, not tokens) to a ``tool-results/`` folder on the executor
# host and shows the model a 2 KB preview.  bash_exec runs in the sandbox and
# can't open that folder, so anything that long has to reach the workspace
# first, where ``read_workspace_file(save_to_path=...)`` can copy it over.
_CLI_SPILL_CHARS = 50_000

# Persist full tool output to workspace when it exceeds this threshold.
# Must be below _CLI_SPILL_CHARS (see above) and _MAX_TOOL_OUTPUT_SIZE (100K)
# in response_model.py, so we keep the data before either discards it.
_LARGE_OUTPUT_THRESHOLD = 45_000

# Character budget for the middle-out preview.  Preview + wrapper (under 1K)
# must stay below _CLI_SPILL_CHARS, or the CLI spills the preview itself.
_PREVIEW_CHARS = 40_000

# Threshold and budget for the digest, which fires when the tool opts in.  The
# budget is derived from the trigger so a digest can never be larger than the
# output it replaces.
_DIGEST_THRESHOLD = 8_000
_DIGEST_PREVIEW_CHARS = _DIGEST_THRESHOLD // 4
_OUTLINE_SCALAR_CHARS = 120


# Fields whose values are binary/base64 data — truncating them produces
# garbage, so we replace them with a human-readable size summary instead.
# Top-level only: the outline reads offsets built from the unsummarised text,
# so a nested field added here would make the two drift.
_BINARY_FIELD_NAMES = {"content_base64"}


def _summarize_binary_fields(raw_json: str) -> str:
    """Replace known binary fields with a size summary so truncate() doesn't
    produce garbled base64 in the middle-out preview."""
    try:
        data = json.loads(raw_json)
    except (json.JSONDecodeError, TypeError):
        return raw_json

    if not isinstance(data, dict):
        return raw_json

    changed = False
    for key in _BINARY_FIELD_NAMES:
        if key in data and isinstance(data[key], str) and len(data[key]) > 1_000:
            byte_size = len(data[key]) * 3 // 4  # approximate decoded size
            data[key] = f"<binary, ~{byte_size:,} bytes>"
            changed = True

    return json.dumps(data, ensure_ascii=False) if changed else raw_json


async def _persist_and_summarize(
    raw_output: str,
    user_id: str,
    session_id: str,
    tool_call_id: str,
    digest: bool = False,
    google_data: bool = False,
) -> str:
    """Persist full output to workspace and return a preview with retrieval
    instructions — a structural outline when *digest*, else a middle-out slice.

    On failure, returns the original ``raw_output`` unchanged so that the
    existing ``model_post_init`` middle-out truncation handles it as before.
    """
    file_path = f"tool-outputs/{tool_call_id}.json"

    # The outline quotes offsets into the persisted file, so the file has to be
    # the text the index was built from, not the original serialisation.
    body, outline = raw_output, ""
    if digest:
        indexed = _index_json(raw_output)
        if indexed is not None:
            body, _, offsets = indexed
            # Summarised for display only: the file keeps the real bytes, so a
            # window read still yields them.
            summarized = json.loads(_summarize_binary_fields(body))
            outline = _outline(summarized, offsets, _DIGEST_PREVIEW_CHARS)

    try:
        manager = await get_workspace_manager(user_id, session_id)
        await manager.write_file(
            content=body.encode("utf-8"),
            filename=f"{tool_call_id}.json",
            path=file_path,
            mime_type="application/json",
            metadata={
                "purpose": TOOL_OUTPUT_PURPOSE,
                **({GOOGLE_DATA_METADATA_KEY: True} if google_data else {}),
            },
            overwrite=True,
        )
    except Exception:
        logger.warning(
            "Failed to persist large tool output for %s",
            tool_call_id,
            exc_info=True,
        )
        return raw_output  # fall back to normal truncation

    total = len(body)
    sandbox = (
        f"To process the file in the sandbox/working dir, use "
        f"read_workspace_file("
        f'path="{file_path}", save_to_path="<working_dir>/{tool_call_id}.json") '
        f"first, then use bash_exec to work with the local copy."
    )
    if outline:
        fmt, preview = ' format="outline"', outline
        # A flat length= larger than the file makes one "narrow" read pull
        # everything back, which is how a digest ends up costing more.
        retrieval = (
            f"\nThe preview above is a structural outline of the {total:,}-char "
            f"output, not a literal prefix of it. Each `@offset+length` is a "
            f"window in the file: "
            f'read_workspace_file(path="{file_path}", offset=<offset>, '
            f"length=<length>) starts that window. Reads may return less than "
            f"requested; continue from the returned end offset with the "
            f"remaining length until the node's window is complete. On a node "
            f"too large to quote whole the window is its first chunk — "
            f"continue from offset+length."
            f"\n{sandbox}"
        )
    else:
        fmt, preview = "", truncate(_summarize_binary_fields(body), _PREVIEW_CHARS)
        retrieval = (
            f"\nFull output ({total:,} chars) saved to workspace. "
            f"Use read_workspace_file("
            f'path="{file_path}", offset=<char_offset>, length=50000) '
            f"to read any section. If a read returns less than requested, "
            f"continue from the returned end offset with the remaining length. "
            f"{sandbox}"
        )
    return (
        f"<tool-output-truncated total_chars={total} "
        f'workspace_path="{file_path}"{fmt}>\n'
        f"{preview}\n"
        f"{retrieval}\n"
        f"</tool-output-truncated>"
    )


def _index_json(raw_output: str) -> tuple[str, Any, dict[str, tuple[int, int]]] | None:
    """``(text, data, path -> (offset, length))``, or ``None`` for non-JSON.

    Serialising it ourselves is what makes the offsets exact: they are recorded
    as the text is built, so no re-parsing can drift from what was persisted.
    """
    try:
        data = json.loads(raw_output)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, (dict, list)):
        return None
    chunks: list[str] = []
    offsets: dict[str, tuple[int, int]] = {}
    _write_indexed(data, "$", chunks, offsets, 0)
    return "".join(chunks), data, offsets


def _write_indexed(
    node: Any,
    path: str,
    chunks: list[str],
    offsets: dict[str, tuple[int, int]],
    pos: int,
) -> int:
    start = pos
    if isinstance(node, (dict, list)):
        pairs = node.items() if isinstance(node, dict) else enumerate(node)
        opening, closing = ("{", "}") if isinstance(node, dict) else ("[", "]")
        chunks.append(opening)
        pos += 1
        for index, (key, value) in enumerate(pairs):
            if index:
                chunks.append(",")
                pos += 1
            if isinstance(node, dict):
                label = json.dumps(key, ensure_ascii=False) + ":"
                chunks.append(label)
                pos += len(label)
                child = f"{path}.{key}"
            else:
                child = f"{path}[{key}]"
            pos = _write_indexed(value, child, chunks, offsets, pos)
        chunks.append(closing)
        pos += 1
    else:
        text = json.dumps(node, ensure_ascii=False)
        chunks.append(text)
        pos += len(text)
    offsets[path] = (start, pos - start)
    return pos


def _outline(data: Any, offsets: dict[str, tuple[int, int]], budget: int) -> str:
    """Structural outline of *data* within *budget* characters.

    A middle-out slice of a schema shows one arbitrary window; an outline names
    every property first and carries each node's window in the file, so the
    model can both judge whether it needs more and fetch only that.
    """
    # Widen the per-scalar cap when the structure alone leaves most of the
    # budget unspent, so a payload that is one long string still says something.
    tight = _render_outline(data, offsets, budget, _OUTLINE_SCALAR_CHARS)
    if len(tight) >= budget // 2:
        return tight
    wide = _render_outline(data, offsets, budget, budget // 2)
    return max((tight, wide), key=lambda text: (text.count("\n"), len(text)))


def _render_outline(
    root: Any, offsets: dict[str, tuple[int, int]], budget: int, scalar_chars: int
) -> str:
    """Breadth-first so shallow facts outlive the budget: one line per
    container, its scalar children inline and its container children named
    with the window that holds them."""
    lines: list[str] = []
    used = 0
    # read_workspace_file base64-encodes its slice, so a window past three
    # quarters of the file costs more to read back than the whole output did.
    # A node over that gets its first chunk rather than no window at all.
    widest = offsets.get("$", (0, 0))[1] * 3 // 4
    queue: deque[tuple[str, Any]] = deque([("$", root)])
    while queue:
        path, node = queue.popleft()
        is_map = isinstance(node, dict)
        parts: list[str] = []
        for key, value in node.items() if is_map else enumerate(node):
            child = f"{path}.{key}" if is_map else f"{path}[{key}]"
            if isinstance(value, (dict, list)):
                braces = "{}" if isinstance(value, dict) else "[]"
                unit = "keys" if isinstance(value, dict) else "items"
                start, length = offsets.get(child, (0, 0))
                window = f" @{start}+{min(length, widest)}" if widest else ""
                parts.append(
                    f"{key}={braces[0]}…{len(value)} {unit}{window}{braces[1]}"
                )
                queue.append((child, value))
            else:
                # `message` is the tool's own instruction to the model and the
                # 120-char cut lands mid-sentence; half the budget is as much
                # as it can have without crowding out the field names.
                cap = budget // 2 if key == "message" else scalar_chars
                parts.append(f"{key}={_scalar(value, cap)}")
        braces = "{}" if is_map else "[]"
        line = f"{path}: {braces[0]}{', '.join(parts)}{braces[1]}"
        if len(line) + 1 > budget - used:
            marker = f"… {len(queue) + 1} more nodes not shown; read their windows"
            while lines and used + len(marker) > budget:
                used -= len(lines.pop()) + 1
            room = budget - used - len(marker) - 1
            if room > _OUTLINE_SCALAR_CHARS:
                lines.append(line[: room - 1] + "…")
            lines.append(marker)
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)


def _scalar(value: Any, limit: int | None) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text if limit is None or len(text) <= limit else text[: limit - 1] + "…"


async def _record_activity(
    tool: "BaseTool",
    user_id: str,
    session: ChatSession,
    result: "ToolResponseBase",
    kwargs: dict[str, Any],
) -> None:
    """Persist the tool call's activity event, if the tool reports one.

    Best-effort by contract: the audit log must never break the tool call
    that produced it, so every failure is swallowed after a warning.
    """
    try:
        draft = tool.activity_event(session=session, result=result, **kwargs)
        if draft is None:
            return
        draft.session_id = draft.session_id or session.session_id
        draft.expert_id = draft.expert_id or session.expert_id
        draft.organization_id = draft.organization_id or session.organization_id
        # Minted once, so the client's resend after a lost answer records the
        # event once.
        await activity_event_db().create_activity_event(
            user_id=user_id, draft=draft, event_id=str(uuid.uuid4())
        )
    except LiveResourceAccessRevoked:
        # Refused in its call: the user's access there ended as the tool ran.
        logger.info(
            "Skipped the activity event for tool %s: the user's access to the "
            "chat's workspace is gone",
            tool.name,
        )
    except Exception:
        logger.warning(
            "Failed to record activity event for tool %s", tool.name, exc_info=True
        )


# Passed to ``_execute`` of a tool with a gate subject when the user approved
# this exact call; stripped from the model's own arguments so it cannot be forged.
GATE_APPROVED = "_gate_approved"
# Passed beside it when an active gate reached any verdict on the call: a card,
# a rule, the mode or the supervisor. Stripped the same way.
GATE_DECIDED = "_gate_decided"
# Passed when ``bind_args`` already resolved the call's arguments, so the tool
# runs them as reviewed rather than resolving them a second time. Stripped the
# same way.
ARGS_BOUND = "_args_bound"


def parameters_without(parameters: dict[str, Any], *names: str) -> dict[str, Any]:
    """A copy of a tool's parameter schema without the named arguments."""
    return {
        **parameters,
        "properties": {
            name: spec
            for name, spec in parameters.get("properties", {}).items()
            if name not in names
        },
        "required": [
            name for name in parameters.get("required", []) if name not in names
        ],
    }


def _awaits_the_user(output: StreamToolOutputAvailable) -> bool:
    raw = output.output
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return False
    return isinstance(raw, dict) and raw.get("type") in _AWAITING_THE_USER


class BaseTool:
    """Base class for all chat tools."""

    # Opt-in for the digest: an outline is only readable back in windows, so a
    # tool whose bulk is one long text (a guide, a docs page) must not set it.
    digest_large_output: bool = False
    # True where ``gate_subject`` is implemented; ``_execute`` then accepts
    # GATE_APPROVED.
    has_gate_subject: bool = False
    # True where a call can create, change or delete a file another call in
    # the same message may read (the sandbox or the workspace).  Both engines
    # run such a call on its own, in the order the model wrote it, so a copy
    # made beside the command building the file never stores half of it.
    writes_files: bool = False
    # True where the tool's text echoes values the caller chose that can read
    # as a page in the app (workspace paths, folder names, a docs path): an
    # External API client then gets all of the tool's message and suggestions
    # as written, since a file or folder named /library is not the Library
    # page; its link fields still become full links. `execute` reads it, so a
    # tool another tool's `_execute` calls directly answers under the outer
    # tool's setting.
    echoes_caller_paths: bool = False

    @property
    def name(self) -> str:
        """Tool name for OpenAI function calling."""
        raise NotImplementedError

    @property
    def description(self) -> str:
        """Tool description for OpenAI."""
        raise NotImplementedError

    @property
    def parameters(self) -> dict[str, Any]:
        """Tool parameters schema for OpenAI."""
        raise NotImplementedError

    @property
    def model_parameters(self) -> dict[str, Any]:
        """``parameters`` as the model is sent them: without the card's hints."""
        return without_card_hints(self.parameters)

    @property
    def search_keywords(self) -> tuple[str, ...]:
        """Extra words ``find_capability`` indexes for this tool.

        Index-only: never sent to the model, so they cost no schema budget.
        """
        return ()

    def answers_to(self, args: dict[str, Any] | None) -> tuple[frozenset[str], ...]:
        """The tools a turn has to be allowed for it to make a call with *args*.
        Any one of these sets is enough.

        For a tool whose arguments decide what it does: a call that only does
        what other tools are for may run wherever those may. Without *args* it
        answers for any call at all, which is for showing the tool and never
        for letting a call through.
        """
        return (frozenset({self.name}),)

    @property
    def resource_access(self) -> ResourceAccess:
        return "execute"

    def additional_resource_accesses(self, **kwargs) -> tuple[ResourceAccess, ...]:
        return ()

    @property
    def is_available(self) -> bool:
        """Whether this tool is available in the current environment.

        Override to check required env vars, binaries, or other dependencies.
        Unavailable tools are excluded from the LLM tool list so the model is
        never offered an option that will immediately fail.
        """
        return True

    @property
    def requires_auth(self) -> bool:
        """Whether this tool requires an authenticated end user."""
        return False

    @property
    def allow_external_use(
        self,
    ) -> tuple[Literal[False], None] | tuple[Literal[True], Sequence[APIKeyPermission]]:
        """
        Whether this tool may be used through our external MCP server.
        Returns `True` and the API-key permissions it requires if so.

        Every tool must either override this or be listed with a reason in
        ``EXTERNAL_USE_EXCLUSIONS`` (api/external/v2/mcp_server.py);
        mcp_server_test.py fails otherwise.
        """
        return False, None

    @property
    def external_parameters(self) -> dict[str, Any]:
        """The parameters an external caller may pass; a subset of ``parameters``.

        The MCP server advertises this schema and refuses a call that passes
        anything outside it. Override to keep an argument off the external
        surface when it reaches something the v2 API has no permission for.
        """
        return self.parameters

    @property
    def external_description(self) -> str:
        """The description the MCP server advertises in place of ``description``.

        Override where ``description`` steers Otto through something only its
        chat has, such as a card, so an external client's model isn't sent
        looking for it.
        """
        return self.description

    def external_permissions(self, args: dict[str, Any]) -> list[APIKeyPermission]:
        """Permissions an external call needs on top of ``allow_external_use``'s.

        For a tool whose arguments decide what it does: a branch that writes
        what the tool's own permissions don't cover names that permission
        here, so choosing an argument can't reach past the caller's scopes.
        """
        return []

    @property
    def spends_platform_money(self) -> bool:
        """Whether a call bills the platform's own account, such as a paid model.

        The MCP server checks the caller's paywall and usage allowance before
        running one, as a chat turn does before it spends the same budget.
        """
        return False

    def activity_event(
        self,
        session: ChatSession,
        result: "ToolResponseBase",
        **kwargs,
    ) -> ActivityEventDraft | None:
        """Describe the durable work this call performed.

        Side-effecting tools override this to report what they did (file
        written, schedule created, integration used) for the activity log.
        Read-only tools keep the default None. Called only on successful
        ``_execute`` returns; overrides narrow on their success response
        type, which skips error responses for free.
        """
        return None

    async def gate_subject(
        self, user_id: str, session: ChatSession, args: dict[str, Any]
    ) -> "Subject | None":
        """What this call acts on, where the tool's name alone does not say.

        None leaves the decision to the tool's own effect; a tool that runs a
        block or a workflow names it, so the gate decides on its effect.
        """
        return None

    async def bind_args(
        self, user_id: str | None, session: ChatSession, args: dict[str, Any]
    ) -> dict[str, Any]:
        """The call's arguments as they will run. A tool that resolves part of
        its input at run time (a file reference) resolves it here, once, so the
        approval binds what runs and a changed file asks again."""
        return args

    async def gate_context(self, args: dict[str, Any]) -> "RunFiles | None":
        """The files this call runs, for the supervisor. One that could not be read,
        or told from the call, holds it."""
        return None

    def as_openai_tool(self) -> ChatCompletionToolParam:
        """Convert to OpenAI tool format."""
        return ChatCompletionToolParam(
            type="function",
            function={
                "name": self.name,
                "description": self.description,
                "parameters": self.model_parameters,
            },
        )

    async def execute(
        self,
        user_id: str | None,
        session: ChatSession,
        tool_call_id: str,
        **kwargs,
    ) -> StreamToolOutputAvailable:
        """Execute the tool with authentication check.

        Each call is its own Sentry ``copilot.tool`` transaction, named after
        the tool, in the trace of the turn that made it, and a PostHog
        ``$ai_span`` in the trace of the reply (``copilot.ai_spans``): its
        name, latency and whether it failed, never its input or output.

        Args:
            user_id: User ID (None for anonymous users)
            session_id: Chat session ID
            **kwargs: Tool-specific parameters

        Returns:
            Pydantic response object

        """
        with (
            credential_scope(session.organization_id),
            tool_transaction(self.name, tool_call_id, session.session_id) as span,
            tool_call_context(tool_call_id),
            trial_reads_fresh(),
            answering_external_caller(
                session.external_caller,
                not self.echoes_caller_paths,
                caller_strings(kwargs) if session.external_caller else (),
            ),
            tool_span(
                self.name,
                user_id=user_id,
                session_id=session.session_id,
                tool_call_id=tool_call_id,
            ) as outcome,
        ):
            output = await self._execute_as_its_expert(
                user_id, session, tool_call_id, **kwargs
            )
            span.set_tag("copilot.tool.success", "true" if output.success else "false")
            if not output.success and not _awaits_the_user(output):
                outcome.is_error = True
            return output

    async def _execute_as_its_expert(
        self,
        user_id: str | None,
        session: ChatSession,
        tool_call_id: str,
        **kwargs,
    ) -> StreamToolOutputAvailable:
        """Runs the call as the chat's expert, if a team owns it. Nothing runs
        when it can't be said whose connections the call may use."""
        try:
            expert_id = session.expert_id
            only = session.metadata.run_connection_ids if expert_id else None
            actor = await team_expert_actor(user_id, expert_id, only=only)
        except ExpertNotFoundError as e:
            mark_tool_raised(e)
            return self._refused(
                session, tool_call_id, "expert_unavailable", _EXPERT_GONE
            )
        except Exception as e:
            logger.warning("Whose expert calls %s?", self.name, exc_info=True)
            mark_tool_raised(e)
            return self._refused(
                session,
                tool_call_id,
                "expert_unanswered",
                "Which connections this expert may use could not be checked, so "
                "nothing ran. Try again in a moment.",
            )
        with acting_as(actor):
            return await self._execute_checked(user_id, session, tool_call_id, **kwargs)

    def _refused(
        self, session: ChatSession, tool_call_id: str, error: str, message: str
    ) -> StreamToolOutputAvailable:
        return StreamToolOutputAvailable(
            toolCallId=tool_call_id,
            toolName=self.name,
            output=ErrorResponse(
                message=message, error=error, session_id=session.session_id
            ).model_dump_json(),
            success=False,
        )

    async def _execute_checked(
        self,
        user_id: str | None,
        session: ChatSession,
        tool_call_id: str,
        **kwargs,
    ) -> StreamToolOutputAvailable:
        if not self.requires_auth or not user_id:
            return await self._execute_authorized(
                user_id, session, tool_call_id, **kwargs
            )
        # The tool's accesses are checked before it runs and once a second while
        # it does; a tool can run for minutes, and locks held that long would
        # hold up membership changes. What the tool writes
        # is checked in the call that writes it: it acts for the user there
        # (`acting_for`), for the strictest of its accesses and its turn's own,
        # execute, which the turn needs to run at all (`access_to_act_for`; of
        # two that ask the same, the tool's own), so each write on the
        # database manager's list is refused once that access is gone.
        scope_db = credit_db()
        scope = (user_id, session.organization_id, session.team_id)
        accesses = (self.resource_access, *self.additional_resource_accesses(**kwargs))
        guards = [
            LiveResourceAccessGuard(scope_db, *scope, access) for access in accesses
        ]
        try:
            for guard in guards:
                await guard.validate()
        except LiveResourceAccessUnconfirmed:
            raise
        except LiveResourceAccessRevoked:
            return self._access_denied(session, tool_call_id)
        action = self._execute_authorized(user_id, session, tool_call_id, **kwargs)
        for guard in reversed(guards):
            action = guard.run(action, validated=True)
        with acting_for(*scope, access_to_act_for(*scope, *accesses, "execute")):
            return await action

    async def _execute_authorized(
        self,
        user_id: str | None,
        session: ChatSession,
        tool_call_id: str,
        **kwargs,
    ) -> StreamToolOutputAvailable:
        kwargs.pop(GATE_APPROVED, None)
        kwargs.pop(GATE_DECIDED, None)
        kwargs.pop(ARGS_BOUND, None)
        if self.requires_auth and not user_id:
            logger.warning(
                "Attempted tool call for %s but user not authenticated",
                self.name,
            )
            return StreamToolOutputAvailable(
                toolCallId=tool_call_id,
                toolName=self.name,
                output=NeedLoginResponse(
                    message=f"Please sign in to use {self.name}",
                    session_id=session.session_id,
                ).model_dump_json(),
                success=False,
            )

        if session.metadata.team_expert and acting_team_expert() is None:
            # Its expert is gone, and the chat isn't the person's own instead.
            return self._refused(
                session, tool_call_id, "expert_unavailable", _EXPERT_GONE
            )
        # Hiding a tool from the schema is presentation. This check and the next are
        # the boundary.
        if acting_team_expert() is not None and self.name not in team_expert_tools(
            session
        ):
            return self._refused(
                session,
                tool_call_id,
                "not_for_team_experts",
                "An expert a team owns can't do this in a chat. Say so plainly, and "
                "don't try another way.",
            )
        carry_own_team_only(session)
        # A spawned turn's envelope can only ever be narrower than its spawner's.
        envelope = get_current_envelope()
        allowed_by = self.answers_to(kwargs)
        if envelope is not None and not any(
            all(map(envelope.permits, names)) for names in allowed_by
        ):
            logger.warning(
                "Refusing tool outside turn envelope: tool=%s session=%s depth=%s",
                self.name,
                session.session_id,
                envelope.depth,
            )
            refusal = ErrorResponse(
                message=(
                    f"{self.name} is not available in this delegated turn, "
                    "so the call did not run and nothing was created or "
                    "changed. Say so in your report, and never report that "
                    "it happened."
                ),
                session_id=session.session_id,
            )
            mark_tool_failed(refusal.failure_reason())
            return StreamToolOutputAvailable(
                toolCallId=tool_call_id,
                toolName=self.name,
                output=refusal.model_dump_json(),
                success=False,
            )

        # A deferred tool arrives here resolved out of a ``run_capability``
        # dispatch, so gating it by name has to happen on the way in or it
        # does not happen at all.
        if call_denied(allowed_by):
            denial = gate_denied_error(self.name, session.session_id)
            mark_tool_failed(denial.failure_reason())
            return StreamToolOutputAvailable(
                toolCallId=tool_call_id,
                toolName=self.name,
                output=denial.model_dump_json(),
                success=False,
            )

        # A released read is answered from its row, never re-run, so the bytes
        # the user approved are the bytes the model gets.
        released = await self._released_read(user_id, session, tool_call_id, kwargs)
        if released is not None:
            return released

        # Auto-mode gate. Sits here because both engines funnel every registry
        # tool through this method — baseline via ``execute_tool``, SDK via
        # ``_execute_tool_sync`` — so there is one place to add, not two.
        # Must stay AFTER the envelope and name gates: a call the envelope refuses can
        # never run, so approving it would spend a user's decision on nothing.
        # The gate's model calls quote the call's arguments and result in
        # prompts of their own, so for a Google call their traces are redacted.
        google_call = is_google_call(kwargs)
        # What the call will run, resolved once: the gate reviews, the card
        # shows and the approval binds these values, and the tool runs them.
        # An approved held call replays the arguments it was resolved to.
        replayed = self.has_gate_subject and args_already_bound()
        bound = (
            await self.bind_args(user_id, session, kwargs)
            if self.has_gate_subject and not replayed
            else kwargs
        )
        args_bound = replayed or bound is not kwargs
        with tracing_google_data(google_call):
            gated, decision = await self._gate(
                user_id, session, tool_call_id, bound, args_bound
            )
        if gated is not None:
            return gated
        run_kwargs = {**bound, ARGS_BOUND: True} if args_bound else kwargs
        if decision is not None and self.has_gate_subject:
            if decision.approved:
                run_kwargs = {**run_kwargs, GATE_APPROVED: True}
            if decision.decided:
                run_kwargs = {**run_kwargs, GATE_DECIDED: True}

        # After the gates, so a refused call never looks to a turn-scoped gate
        # like the tool having run, and before the await, because the gates ask
        # whether it was dispatched rather than whether it succeeded.
        session.announce_inflight_tool_call(self.name, kwargs)

        # Returned or raised, the result is screened once, below. A raise after
        # the tool returned Google data still redacts what the judge traces.
        google_data = False
        try:
            result = await answer_for_team_expert(
                await self._execute(user_id, session, **run_kwargs)
            )
            if is_unwatched_run(session):
                note_addresses(result)
            google_data, outside = result.holds_google_data, result.outside
            if result.type == ResponseType.ERROR:
                mark_tool_failed(result.failure_reason())
            if user_id:
                await _record_activity(self, user_id, session, result, kwargs)
            raw_output = full = result.model_dump_json(exclude_none=True)

            digest = (
                self.digest_large_output
                and len(raw_output) > _DIGEST_THRESHOLD
                and user_id is not None
            )
            threshold = _DIGEST_THRESHOLD if digest else _LARGE_OUTPUT_THRESHOLD
            # An External API client can't follow a preview to the copy it
            # points at, so it gets the output itself, trimmed to stay valid
            # JSON within MAX_TOOL_OUTPUT_SIZE, and nothing is written to its
            # workspace.
            oversized_error = False
            if (
                len(raw_output) > threshold
                and user_id
                and session.session_id
                and not session.external_caller
                and result.type.value not in _AWAITING_THE_USER
            ):
                raw_output = await _persist_and_summarize(
                    raw_output,
                    user_id,
                    session.session_id,
                    tool_call_id,
                    digest,
                    google_data=result.holds_google_data,
                )
            elif session.external_caller and len(raw_output) > MAX_TOOL_OUTPUT_SIZE:
                fitted = await asyncio.to_thread(
                    _truncate_external_json, raw_output, MAX_TOOL_OUTPUT_SIZE
                )
                if fitted is None:
                    raw_output = ErrorResponse(
                        message=(
                            "The tool output exceeded the maximum response size "
                            "and could not be shortened safely."
                        )
                    ).model_dump_json(exclude_none=True)
                    oversized_error = True
                else:
                    raw_output = fitted
            output = StreamToolOutputAvailable(
                toolCallId=tool_call_id,
                toolName=self.name,
                output=raw_output,
                # An MCP client reads a refusal from the call's status; chat's
                # engines hand it to the model as the tool's result.
                success=not (
                    session.external_caller
                    and (result.type == ResponseType.ERROR or oversized_error)
                ),
            ).with_image(result.image)
            # Remembered as the model gets it, previews and caps included, so
            # the traces can redact it even where it no longer parses.
            if result.holds_google_data and isinstance(output.output, str):
                remember_google_output(output.output)
        except Exception as e:
            logger.warning("Error in %s", self.name, exc_info=True)
            # A tool that queried Prisma directly instead of over RPC is a bug
            # in the tool, not a failed call, so it is reported as an error. A
            # message, not the exception: its frames hold the tool's arguments.
            if isinstance(e, ClientNotConnectedError):
                sentry_sdk.capture_message(
                    f"{self.name} queried Prisma without a connection",
                    level="error",
                )
            tracing.set_status("internal_error")
            mark_tool_raised(e)
            full = ErrorResponse(
                message=f"An error occurred while executing {self.name}",
                # AutoPilot's model reads the detail to recover; an
                # External API client gets no internal detail.
                error=None if session.external_caller else str(e),
                session_id=session.session_id,
            ).model_dump_json()
            output = StreamToolOutputAvailable(
                toolCallId=tool_call_id,
                toolName=self.name,
                output=full,
                success=False,
            )
            # The detail can quote what the tool was reading, so it is judged
            # like an output that declares nothing: whole.
            outside = None
        with tracing_google_data(google_call or google_data):
            return await self._screen_read(
                user_id,
                session,
                tool_call_id,
                kwargs,
                output,
                outside=outside,
                full=full,
            )

    async def _gate(
        self,
        user_id: str | None,
        session: ChatSession,
        tool_call_id: str,
        kwargs: dict[str, Any],
        args_bound: bool = False,
    ) -> tuple[StreamToolOutputAvailable | None, "Decision | None"]:
        """A refusal to return instead of running (or None to proceed), and
        the gate's decision on a call that proceeds.

        A gate that crashes must not become a gate that passes, so an
        unexpected failure here refuses the call rather than falling through.
        """
        from backend.copilot.gate import DECIDED, check_action
        from backend.copilot.gate.unwatched import why_not_unwatched

        async def subject_of() -> "Subject | None":
            return await self.gate_subject(user_id or "", session, kwargs)

        gate_subject = subject_of if self.has_gate_subject else None
        try:
            if is_unwatched_run(session):
                why = await why_not_unwatched(
                    self.name, kwargs, user_id, session, gate_subject
                )
                if why is None:
                    return None, DECIDED
                return (
                    self._refused(session, tool_call_id, NOT_IN_A_ROUTINES_RUN, why),
                    None,
                )
            decision = await check_action(
                self.name,
                kwargs,
                user_id,
                session,
                tool_call_id,
                subject_of=gate_subject,
                context_of=lambda: self.gate_context(kwargs),
                args_bound=args_bound,
            )
        except Exception:
            logger.warning(f"Action gate failed for {self.name}", exc_info=True)
            return (
                self._refusal(
                    tool_call_id,
                    session,
                    "This action could not be checked against your approval "
                    "settings, so nothing ran. Tell the user and stop.",
                    args=kwargs,
                ),
                None,
            )

        if decision.allowed:
            return None, decision
        return (
            self._refusal(
                tool_call_id,
                session,
                decision.reason,
                review_id=decision.review_id,
                stopped=decision.stopped,
                args=kwargs,
                headline=decision.headline,
            ),
            None,
        )

    async def _released_read(
        self,
        user_id: str | None,
        session: ChatSession,
        tool_call_id: str,
        kwargs: dict[str, Any],
    ) -> StreamToolOutputAvailable | None:
        from backend.copilot.gate.reads import release_held_read

        try:
            release = await release_held_read(self.name, kwargs, user_id, session)
        except Exception:
            logger.warning(f"Held-read lookup failed for {self.name}", exc_info=True)
            return self._refusal(
                tool_call_id,
                session,
                "This read could not be checked against your approvals, so "
                "nothing ran. Tell the user and stop.",
            )
        if release is None:
            return None
        image_result = parse_held_image(release.output) if release.released else None
        return StreamToolOutputAvailable(
            toolCallId=tool_call_id,
            toolName=self.name,
            output=image_result.text if image_result else release.output,
            success=release.success,
        ).with_image(image_result.image if image_result else None)

    async def _screen_read(
        self,
        user_id: str | None,
        session: ChatSession,
        tool_call_id: str,
        kwargs: dict[str, Any],
        result: StreamToolOutputAvailable,
        outside: tuple[Any, ...] | None,
        full: str,
    ) -> StreamToolOutputAvailable:
        """Judge the output as the model will receive it, after every cap: the
        parts ``outside`` declares, or all of it when nothing was declared."""
        from backend.copilot.gate.reads import model_view, readable_parts, screen_read

        seen = (
            result.output
            if isinstance(result.output, str)
            else json.dumps(result.output)
        )
        view = model_view.get()
        if view is not None:
            whole, seen = seen, view(seen, result.success)
            remember_cut_google_output(whole, seen)
        if result.image is not None:
            whole, seen = (
                seen,
                HeldImage(text=seen, image=result.image).model_dump_json(),
            )
            remember_cut_google_output(whole, seen)
        text, images = readable_parts(seen)
        stub = await screen_read(
            self.name,
            kwargs,
            user_id,
            session,
            output=seen,
            success=result.success,
            text=text,
            images=images,
            tool_call_id=tool_call_id,
            outside=outside,
            full=full,
        )
        if stub is None:
            return result
        return StreamToolOutputAvailable(
            toolCallId=tool_call_id, toolName=self.name, output=stub, success=False
        )

    def _refusal(
        self,
        tool_call_id: str,
        session: ChatSession,
        reason: str,
        review_id: str | None = None,
        stopped: Stopped | None = None,
        args: dict[str, Any] | None = None,
        headline: "Headline | None" = None,
    ) -> StreamToolOutputAvailable:
        from backend.copilot.gate import refusal_message
        from backend.copilot.gate.headline import headline_for

        headline = headline or headline_for(self.name, args or {})
        return StreamToolOutputAvailable(
            toolCallId=tool_call_id,
            toolName=self.name,
            output=ApprovalRequiredResponse(
                message=refusal_message(reason, review_id, stopped),
                session_id=session.session_id,
                tool_name=self.name,
                reason=reason,
                review_id=review_id,
                stopped=stopped,
                ask=headline.ask,
                object=headline.object,
            ).model_dump_json(),
            success=False,
        )

    def _access_denied(
        self, session: ChatSession, tool_call_id: str
    ) -> StreamToolOutputAvailable:
        return StreamToolOutputAvailable(
            toolCallId=tool_call_id,
            toolName=self.name,
            output=ErrorResponse(
                message="Your current organization role cannot use this tool",
                session_id=session.session_id,
            ).model_dump_json(),
            success=False,
        )

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        **kwargs,
    ) -> ToolResponseBase:
        """Internal execution logic to be implemented by subclasses.

        Args:
            user_id: User ID (authenticated or anonymous)
            session_id: Chat session ID
            **kwargs: Tool-specific parameters

        Returns:
            Pydantic response object

        """
        raise NotImplementedError


_EXTERNAL_TRUNCATE_MIN_STR = 64
_EXTERNAL_TRUNCATE_STEP2_STR = 512
_FREEFORM_DICT_MIN_KEYS = 25
_PROTECTED_STRING_KEYS = frozenset(
    {"id", "url", "share_url", "webhook_url", "content_base64", "enum"}
)


def _is_protected_string_key(key: str, *, is_root: bool) -> bool:
    return (
        (is_root and key == "type")
        or key in _PROTECTED_STRING_KEYS
        or key.endswith(("_id", "_url"))
    )


def _truncate_external_json(raw_output: str, max_chars: int) -> str | None:
    """Shorten an oversized external JSON reply while keeping it valid JSON
    that still conforms to the tool's output schema.

    Shrinks unprotected string values first (leaving machine-readable values
    such as ``type``, ``enum`` options, IDs, URLs, and base64 payloads intact).
    If still over budget, iteratively trims the largest list or oversized
    nested freeform dictionary instead of emptying unrelated lists. Returns
    ``None`` when the reply cannot be fitted under ``max_chars`` safely.
    """
    try:
        data = json.loads(raw_output)
        if not isinstance(data, dict):
            return None
        return _fit_external_json_dict(data, max_chars)
    except (ValueError, TypeError, RecursionError):
        return None


def _fit_external_json_dict(data: dict[str, Any], max_chars: int) -> str | None:
    def dump(obj: Any) -> str:
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

    if len(dump(data)) <= max_chars:
        return dump(data)

    def shrink_strings(
        node: Any,
        str_limit: int,
        *,
        is_root: bool = False,
        protected: bool = False,
    ) -> Any:
        if isinstance(node, str):
            if protected or len(node) <= str_limit:
                return node
            return truncate(node, str_limit)
        if isinstance(node, list):
            return [
                shrink_strings(item, str_limit, protected=protected) for item in node
            ]
        if isinstance(node, dict):
            return {
                k: shrink_strings(
                    v,
                    str_limit,
                    protected=protected or _is_protected_string_key(k, is_root=is_root),
                )
                for k, v in node.items()
            }
        return node

    # Step 1: shrink unprotected strings only.
    smallest_str = dump(shrink_strings(data, _EXTERNAL_TRUNCATE_MIN_STR, is_root=True))
    if len(smallest_str) <= max_chars:
        lo, hi = _EXTERNAL_TRUNCATE_MIN_STR, max_chars
        best = smallest_str
        while lo < hi:
            mid = (lo + hi + 1) // 2
            candidate = dump(shrink_strings(data, mid, is_root=True))
            if len(candidate) <= max_chars:
                best = candidate
                lo = mid
            else:
                hi = mid - 1
        return best

    # Step 2: iteratively trim the largest list or oversized nested dict.
    working: dict[str, Any] = shrink_strings(
        data, _EXTERNAL_TRUNCATE_STEP2_STR, is_root=True
    )
    if isinstance(working.get("message"), str):
        working["message"] = f"{working['message']} … (omitted items)"

    freeform_dict_ids: set[int] = set()

    def mark_freeform(node: Any, depth: int) -> None:
        if isinstance(node, dict):
            if depth >= 1 and len(node) > _FREEFORM_DICT_MIN_KEYS:
                freeform_dict_ids.add(id(node))
            for v in node.values():
                mark_freeform(v, depth + 1)
        elif isinstance(node, list):
            for item in node:
                mark_freeform(item, depth + 1)

    mark_freeform(working, 0)

    def find_culprit(node: Any) -> tuple[int, list[Any] | dict[str, Any] | None, int]:
        if isinstance(node, str):
            return len(node) + 2, None, 0
        if isinstance(node, list):
            total = 2
            best_child: list[Any] | dict[str, Any] | None = None
            best_child_size = 0
            for item in node:
                sz, child, child_sz = find_culprit(item)
                total += sz + 1
                if child is not None and child_sz > best_child_size:
                    best_child, best_child_size = child, child_sz
            if best_child is not None and best_child_size * 2 >= total:
                return total, best_child, best_child_size
            if len(node) > 0:
                return total, node, total
            return total, best_child, best_child_size
        if isinstance(node, dict):
            total = 2
            best_child = None
            best_child_size = 0
            for k, v in node.items():
                sz, child, child_sz = find_culprit(v)
                total += len(k) + sz + 4
                if child is not None and child_sz > best_child_size:
                    best_child, best_child_size = child, child_sz
            if best_child is not None and best_child_size * 2 >= total:
                return total, best_child, best_child_size
            if id(node) in freeform_dict_ids and len(node) > 0:
                return total, node, total
            return total, best_child, best_child_size
        return 8, None, 0

    while len(dump(working)) > max_chars:
        _, culprit, _ = find_culprit(working)
        if culprit is None:
            break
        new_len = len(culprit) // 2
        if isinstance(culprit, list):
            del culprit[new_len:]
        else:
            for key in list(culprit)[new_len:]:
                del culprit[key]

    fitted = dump(working)
    if len(fitted) <= max_chars:
        return fitted
    shrunk = dump(shrink_strings(working, _EXTERNAL_TRUNCATE_MIN_STR, is_root=True))
    return shrunk if len(shrunk) <= max_chars else None


# Read by the approval card (gate/review.py, gate/references.py), never by the
# model: a label, how to show the value, and what platform thing an id names.
CARD_HINTS = frozenset({"title", "format", "entity"})


def without_card_hints(schema: dict[str, Any]) -> dict[str, Any]:
    properties = schema.get("properties")
    if not properties:
        return schema
    return {
        **schema,
        "properties": {
            key: {k: v for k, v in spec.items() if k not in CARD_HINTS}
            for key, spec in properties.items()
        },
    }
