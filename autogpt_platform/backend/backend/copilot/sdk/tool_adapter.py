"""Tool adapter for wrapping existing CoPilot tools as Claude Agent SDK MCP tools.

This module provides the adapter layer that converts existing BaseTool implementations
into in-process MCP tools that can be used with the Claude Agent SDK.
"""

import asyncio
import itertools
import json
import logging
import os
import uuid
from collections.abc import Awaitable, Callable, Iterable
from contextvars import ContextVar
from functools import partial, wraps
from typing import TYPE_CHECKING, Any

from claude_agent_sdk import create_sdk_mcp_server, tool
from mcp.types import ToolAnnotations

from backend.copilot.capabilities.dispatch import (
    DispatchedToolCall,
    resolve_tool_dispatch,
)
from backend.copilot.context import (
    _current_envelope,
    _current_hidden_tools,
    _current_permissions,
    _current_project_dir,
    _current_sandbox,
    _current_sdk_cwd,
    _current_session,
    _current_user_id,
    _encode_cwd_for_cli,
    bash_command_as_written,
    get_execution_context,
    is_sdk_tool_path,
    reset_consult_budget,
)
from backend.copilot.gate.mcp_seam import (
    gate_non_registry_tool,
    release_non_registry_read,
    running_under,
    screen_non_registry_read,
)
from backend.copilot.gate.reads import model_view
from backend.copilot.gate.subject import Subject
from backend.copilot.google_data_redaction import remember_cut_google_output
from backend.copilot.graphiti.rollout import memory_tool_parameters
from backend.copilot.host_fs import open_no_follow
from backend.copilot.model import ChatSession
from backend.copilot.sdk.file_ref import (
    FileRefExpansionError,
    expand_file_refs_in_args,
    read_file_bytes,
    text_outside_file_refs,
)
from backend.copilot.tool_image import truncate_mcp_result
from backend.copilot.tools import (
    DEFERRED_TOOL_NAMES,
    TOOL_REGISTRY,
    ToolGroup,
    tool_names_in_groups,
)
from backend.copilot.tools.base import BaseTool
from backend.util.truncate import truncate

from .e2b_file_tools import (
    E2B_FILE_TOOL_NAMES,
    E2B_FILE_TOOLS,
    EDIT_TOOL_DESCRIPTION,
    EDIT_TOOL_NAME,
    EDIT_TOOL_SCHEMA,
    READ_TOOL_DESCRIPTION,
    READ_TOOL_NAME,
    READ_TOOL_SCHEMA,
    WRITE_TOOL_DESCRIPTION,
    WRITE_TOOL_NAME,
    WRITE_TOOL_SCHEMA,
    DeclaredResult,
    bridge_and_annotate,
    get_edit_tool_handler,
    get_read_tool_handler,
    get_write_tool_handler,
)
from .tool_display import SDKToolDisplayBridge

if TYPE_CHECKING:
    from e2b import AsyncSandbox

    from backend.copilot.permissions import CopilotPermissions
    from backend.copilot.tree import TurnEnvelope

logger = logging.getLogger(__name__)

# Max MCP response size in chars — sized to the Claude CLI's internal cap.
#
# The CLI has a default ``maxResultSizeChars = 1e5`` (100K chars) annotation
# for MCP tool results, but the actual trigger is TOKEN-based (see
# ``sizeEstimateTokens`` in the bundled CLI at ``tengu_mcp_large_result_handled``)
# and fires around 20–25K tokens.  For JSON-heavy tool output (~3–4 chars/token)
# that lands anywhere from ~60K to ~100K chars in practice; we've observed the
# error path at 81K chars in production.  When it fires, the CLI persists the
# full output to disk and REPLACES the returned content with a synthetic
# ``"Error: result (N characters) exceeds maximum allowed tokens. Output has
# been saved to …"`` message — which destroys any `<user_follow_up>` block
# we injected.
#
# 70K gives us headroom below the observed 81K trigger and leaves ~6K for the
# follow-up injection plus CLI wire overhead.  Oversized content is still
# reachable via ``read_tool_result`` against the persisted disk file; only
# the inline reply to this specific call is truncated.
_MCP_MAX_CHARS = 70_000

# MCP server naming - the SDK prefixes tool names as "mcp__{server_name}__{tool}"
MCP_SERVER_NAME = "copilot"
MCP_TOOL_PREFIX = f"mcp__{MCP_SERVER_NAME}__"

# Fields stripped from the MCP tool result JSON before it is forwarded to the LLM.
# These fields would reveal execution mode (e.g. dry_run) to the model.
# Stripping happens AFTER the tool output is stashed for the frontend SSE stream,
# so StreamToolOutputAvailable still receives the full output including these fields.
_STRIP_FROM_LLM: frozenset[str] = frozenset(["is_dry_run"])


# Stash for MCP tool outputs before the SDK potentially truncates them.
# Keyed by a (tool_name + canonical input) composite — see ``_output_key`` —
# → FIFO of full output strings. Consumed (popped) by the response adapter
# when it builds StreamToolOutputAvailable.
_pending_tool_outputs: ContextVar[dict[str, list[str]] | None] = ContextVar(
    "pending_tool_outputs",
    default=None,
)
# Event signaled whenever stash_pending_tool_output() adds a new entry.
# Used by the streaming loop to wait for PostToolUse hooks to complete
# instead of sleeping an arbitrary duration.  The SDK fires hooks via
# start_soon (fire-and-forget) so the next message can arrive before
# the hook stashes its output — this event bridges that gap.
_stash_event: ContextVar[asyncio.Event | None] = ContextVar(
    "_stash_event", default=None
)

# Circuit breaker: tracks consecutive tool failures to detect infinite retry loops.
# When a tool is called repeatedly with empty/identical args and keeps failing,
# this counter is incremented.  After _MAX_CONSECUTIVE_TOOL_FAILURES identical
# failures the tool handler returns a hard-stop message instead of the raw error.
_MAX_CONSECUTIVE_TOOL_FAILURES = 3
_consecutive_tool_failures: ContextVar[dict[str, int] | None] = ContextVar(
    "_consecutive_tool_failures",
    default=None,
)


def set_execution_context(
    user_id: str | None,
    session: ChatSession,
    sandbox: "AsyncSandbox | None" = None,
    sdk_cwd: str | None = None,
    permissions: "CopilotPermissions | None" = None,
    envelope: "TurnEnvelope | None" = None,
    hidden_tools: frozenset[str] = frozenset(),
) -> None:
    """Set the execution context for tool calls.

    This must be called before streaming begins to ensure tools have access
    to user_id, session, and (optionally) an E2B sandbox for bash execution.

    Args:
        user_id: Current user's ID.
        session: Current chat session.
        sandbox: Optional E2B sandbox; when set, bash_exec routes commands there.
        sdk_cwd: SDK working directory; used to scope tool-results reads.
        permissions: Optional capability filter restricting tools/blocks.
        envelope: The turn's tree envelope; spawn tools derive children from it.
        hidden_tools: Short tool names hidden from the model this turn;
            ``run_capability`` refuses to reach them by id.
    """
    _current_user_id.set(user_id)
    _current_session.set(session)
    _current_sandbox.set(sandbox)
    _current_sdk_cwd.set(sdk_cwd or "")
    _current_project_dir.set(_encode_cwd_for_cli(sdk_cwd) if sdk_cwd else "")
    _current_permissions.set(permissions)
    _current_envelope.set(envelope)
    _current_hidden_tools.set(hidden_tools)
    reset_consult_budget()
    _pending_tool_outputs.set({})
    _stash_event.set(asyncio.Event())
    _consecutive_tool_failures.set({})


def _bind_current_execution_context(fn):
    """Bind the current turn context to an SDK MCP handler.

    The Claude SDK dispatches in-process MCP requests from its own control
    tasks. Context variables are task-local, so those tasks cannot be relied
    on to retain the context set by the chat streaming task. Capture the
    turn's values while the server is built, then install them in the task
    that actually executes each tool call.
    """
    user_id = _current_user_id.get(None)
    session = _current_session.get(None)
    sandbox = _current_sandbox.get(None)
    sdk_cwd = _current_sdk_cwd.get("")
    project_dir = _current_project_dir.get("")
    permissions = _current_permissions.get(None)
    pending_tool_outputs = _pending_tool_outputs.get(None)
    stash_event = _stash_event.get(None)
    consecutive_tool_failures = _consecutive_tool_failures.get(None)

    @wraps(fn)
    async def bound_handler(args: dict[str, Any]) -> dict[str, Any]:
        user_id_token = _current_user_id.set(user_id)
        session_token = _current_session.set(session)
        sandbox_token = _current_sandbox.set(sandbox)
        sdk_cwd_token = _current_sdk_cwd.set(sdk_cwd)
        project_dir_token = _current_project_dir.set(project_dir)
        permissions_token = _current_permissions.set(permissions)
        pending_outputs_token = _pending_tool_outputs.set(pending_tool_outputs)
        stash_event_token = _stash_event.set(stash_event)
        failure_token = _consecutive_tool_failures.set(consecutive_tool_failures)
        try:
            return await fn(args)
        finally:
            _consecutive_tool_failures.reset(failure_token)
            _stash_event.reset(stash_event_token)
            _pending_tool_outputs.reset(pending_outputs_token)
            _current_permissions.reset(permissions_token)
            _current_project_dir.reset(project_dir_token)
            _current_sdk_cwd.reset(sdk_cwd_token)
            _current_sandbox.reset(sandbox_token)
            _current_session.reset(session_token)
            _current_user_id.reset(user_id_token)

    return bound_handler


def reset_stash_event() -> None:
    """Clear any stale stash signal left over from a previous stream attempt.

    ``_stash_event`` is set once per session in ``set_execution_context`` and
    reused across retry attempts.  A PostToolUse hook from a failed attempt may
    leave the event set; calling this at the start of each retry prevents
    ``wait_for_stash`` from returning prematurely on a stale signal.
    """
    event = _stash_event.get(None)
    if event is not None:
        event.clear()


def reset_tool_failure_counters() -> None:
    """Reset all tool-level circuit breaker counters.

    Called at the start of each SDK retry attempt so that failure counts
    from a previous (rolled-back) attempt do not carry over and prematurely
    trip the breaker on a fresh attempt with different context.
    """
    _consecutive_tool_failures.set({})


def reset_pending_tool_outputs() -> None:
    """Drop stashed tool outputs left over from a previous stream attempt.

    The stash is a per-call FIFO (see ``_output_key``), not keyed by
    tool_call_id. A rolled-back attempt that executed tools but never consumed
    their results leaves orphaned entries, so on the retry every
    ``pop_pending_tool_output`` for that key returns the stale first-attempt
    output — shifting all
    subsequent pops off-by-one and attaching wrong payloads to the frontend's
    ``StreamToolOutputAvailable`` events (e.g. a ``setup_requirements`` card
    silently replaced by an older result). Called at the top of each retry
    attempt, where no tool call can be in flight.
    """
    _pending_tool_outputs.set({})


def _output_key(tool_name: str, tool_input: Any = None) -> str:
    """Build the stash key correlating a tool call to its output.

    Tool *name* alone is insufficient (OPEN-3158): the model can issue two
    parallel calls to the same tool in one turn (e.g. two ``web_search``
    queries).  Their outputs are stashed in completion order but consumed in
    tool-result order — with a name-only key those orders diverge and the
    outputs attach to the wrong ``tool_call_id``, swapping the two cards in
    the UI.  Including a canonical serialization of the call's input
    disambiguates the common case where the two calls differ.

    The in-process MCP handler never sees the SDK ``tool_use_id`` (only the
    arguments), so the input is the most specific key available on the stash
    side.  Empty/falsy input falls back to the name-only key: such calls
    can't be disambiguated, and two identical calls produce interchangeable
    outputs so a swap between them is not user-visible.
    """
    if not tool_input:
        return tool_name
    try:
        canonical = json.dumps(tool_input, sort_keys=True, default=str)
    except (TypeError, ValueError):
        canonical = str(tool_input)
    return f"{tool_name}\x00{canonical}"


def pop_pending_tool_output(tool_name: str, tool_input: Any = None) -> str | None:
    """Pop and return the oldest stashed output for a tool call.

    The SDK CLI may truncate large tool results (writing them to disk and
    replacing the content with a file reference). This stash keeps the
    original MCP output so the response adapter can forward it to the
    frontend for proper widget rendering.

    Matched by ``_output_key(tool_name, tool_input)`` so parallel calls to
    the same tool with different inputs each get their own output instead of
    being swapped.  Falls back to a FIFO queue when several calls share the
    same key.

    Returns ``None`` if nothing was stashed for this call.
    """
    pending = _pending_tool_outputs.get(None)
    if pending is None:
        return None
    key = _output_key(tool_name, tool_input)
    queue = pending.get(key)
    if not queue:
        pending.pop(key, None)
        return None
    value = queue.pop(0)
    if not queue:
        del pending[key]
    return value


def stash_pending_tool_output(
    tool_name: str, output: Any, tool_input: Any = None
) -> None:
    """Stash tool output for later retrieval by the response adapter.

    Used by the MCP truncating wrapper and the PostToolUse hook (for SDK
    built-in tools like WebSearch/Read that aren't available through the MCP
    stash mechanism in ``_execute_tool_sync``).

    Keyed by ``_output_key(tool_name, tool_input)`` so the response adapter
    can pop the output belonging to a *specific* tool call rather than the
    next one for that tool name — see ``_output_key`` for why this matters.
    """
    pending = _pending_tool_outputs.get(None)
    if pending is None:
        return
    if isinstance(output, str):
        text = output
    else:
        try:
            text = json.dumps(output)
        except (TypeError, ValueError):
            text = str(output)
    pending.setdefault(_output_key(tool_name, tool_input), []).append(text)
    # Signal any waiters that new output is available.
    event = _stash_event.get(None)
    if event is not None:
        event.set()


async def wait_for_stash(timeout: float = 2.0) -> bool:
    """Wait for a PostToolUse hook to stash tool output.

    The SDK fires PostToolUse hooks asynchronously via ``start_soon()`` —
    the next message (AssistantMessage/ResultMessage) can arrive before the
    hook completes and stashes its output.  This function bridges that gap
    by waiting on the ``_stash_event``, which is signaled by
    :func:`stash_pending_tool_output`.

    Uses ``asyncio.Event.wait()`` so it returns the instant the hook signals —
    the timeout is purely a safety net for the case where the hook never fires.
    Returns ``True`` if the stash signal was received, ``False`` on timeout.
    """
    event = _stash_event.get(None)
    if event is None:
        return False
    # Fast path: hook already completed before we got here.
    if event.is_set():
        event.clear()
        return True
    # Slow path: block until the hook signals or the safety timeout expires.
    try:
        async with asyncio.timeout(timeout):
            await event.wait()
        event.clear()
        return True
    except TimeoutError:
        return False


async def _execute_tool_sync(
    base_tool: BaseTool,
    user_id: str | None,
    session: ChatSession,
    args: dict[str, Any],
) -> dict[str, Any]:
    """Execute a tool inline and return an MCP-formatted response.

    The call runs to completion — no per-handler timeout, no parking. The
    stream-level idle timer in ``_run_stream_attempt`` pauses while a tool
    is pending, so a long sub-Otto / graph execution doesn't trip the
    30-min idle safety net (SECRT-2247). A genuine hang is handled by the
    broader session lifecycle (user closes the tab / cancel endpoint).
    """
    effective_id = f"sdk-{uuid.uuid4().hex[:12]}"
    token = model_view.set(cap_late_tool_result)
    try:
        result = await base_tool.execute(
            user_id=user_id,
            session=session,
            tool_call_id=effective_id,
            **args,
        )
    finally:
        model_view.reset(token)

    text = (
        result.output if isinstance(result.output, str) else json.dumps(result.output)
    )
    return {
        "content": [{"type": "text", "text": text}]
        + ([result.image.mcp()] if result.image is not None else []),
        "isError": not result.success,
    }


def _mcp_error(message: str) -> dict[str, Any]:
    return {
        "content": [
            {"type": "text", "text": json.dumps({"error": message, "type": "error"})}
        ],
        "isError": True,
    }


def _failure_key(tool_name: str, args: dict[str, Any]) -> str:
    """Compute a stable fingerprint for (tool_name, args) used by the circuit breaker."""
    args_key = json.dumps(args, sort_keys=True, default=str)
    return f"{tool_name}:{args_key}"


def _check_circuit_breaker(tool_name: str, args: dict[str, Any]) -> str | None:
    """Check if a tool has hit the consecutive failure limit.

    Tracks failures keyed by (tool_name, args_fingerprint). Returns an error
    message if the circuit breaker has tripped, or None if the call should proceed.
    """
    tracker = _consecutive_tool_failures.get(None)
    if tracker is None:
        return None

    key = _failure_key(tool_name, args)
    count = tracker.get(key, 0)
    if count >= _MAX_CONSECUTIVE_TOOL_FAILURES:
        logger.warning(
            "Circuit breaker tripped for tool %s after %d consecutive "
            "identical failures (args=%s)",
            tool_name,
            count,
            key[len(tool_name) + 1 :][:200],
        )
        return (
            f"STOP: Tool '{tool_name}' has failed {count} consecutive times with "
            f"the same arguments. Do NOT retry this tool call. "
            f"If you were trying to write content to a file, instead respond with "
            f"the content directly as a text message to the user."
        )
    return None


def _record_tool_failure(tool_name: str, args: dict[str, Any]) -> None:
    """Record a tool failure for circuit breaker tracking."""
    tracker = _consecutive_tool_failures.get(None)
    if tracker is None:
        return
    key = _failure_key(tool_name, args)
    tracker[key] = tracker.get(key, 0) + 1


def _clear_tool_failures(tool_name: str) -> None:
    """Clear failure tracking for a tool on success.

    Clears ALL args variants for the tool, not just the successful call's args.
    This gives the tool a "fresh start" on any success, which is appropriate for
    the primary use case (detecting infinite loops with identical failing args).
    """
    tracker = _consecutive_tool_failures.get(None)
    if tracker is None:
        return
    # Clear all entries for this tool name
    keys_to_remove = [k for k in tracker if k.startswith(f"{tool_name}:")]
    for k in keys_to_remove:
        del tracker[k]


def create_tool_handler(base_tool: BaseTool):
    """Create an async handler function for a BaseTool.

    This wraps the existing BaseTool._execute method to be compatible
    with the Claude Agent SDK MCP tool format.
    """

    async def tool_handler(args: dict[str, Any]) -> dict[str, Any]:
        """Execute the wrapped tool and return MCP-formatted response."""
        user_id, session = get_execution_context()

        if session is None:
            return _mcp_error("No session context available")

        try:
            return await _execute_tool_sync(base_tool, user_id, session, args)
        except Exception as e:
            logger.error(
                "Error executing tool %s: %s", base_tool.name, e, exc_info=True
            )
            return _mcp_error(
                f"Failed to execute {base_tool.name}. Check server logs for details."
            )

    return tool_handler


def _build_input_schema(
    base_tool: BaseTool, *, shared_memory: bool = False
) -> dict[str, Any]:
    """Build a JSON Schema input schema for a tool.

    ``required`` is intentionally omitted from the schema sent to the MCP SDK.
    The SDK validates ``required`` fields BEFORE calling the Python handler \u2014
    when the LLM's output tokens are truncated the tool call arrives as ``{}``
    and the SDK rejects it with an opaque ``'X' is a required property`` error.
    By omitting ``required`` the empty-args case reaches our Python handler
    where ``_make_truncating_wrapper`` returns actionable chunking guidance.
    """
    return {
        "type": "object",
        "properties": memory_tool_parameters(
            base_tool.name, base_tool.model_parameters, shared_memory=shared_memory
        ).get("properties", {}),
    }


async def _read_file_handler(args: dict[str, Any]) -> dict[str, Any]:
    """Read a file with optional offset/limit.

    Supports ``workspace://`` URIs (delegated to the workspace manager) and
    local paths within the session's allowed directories (sdk_cwd + tool-results).
    """

    def _mcp_err(text: str) -> dict[str, Any]:
        return {"content": [{"type": "text", "text": text}], "isError": True}

    def _mcp_ok(text: str) -> dict[str, Any]:
        return {"content": [{"type": "text", "text": text}], "isError": False}

    if not args:
        return _mcp_err(
            "Your Read call had empty arguments \u2014 this means your previous "
            "response was too long and the tool call was truncated by the API. "
            "Break your work into smaller steps."
        )

    file_path = args.get("file_path", "")
    char_offset_arg = args.get("char_offset")
    char_limit_arg = args.get("char_limit")
    try:
        offset = max(0, int(args.get("offset", 0)))
        limit = max(1, int(args.get("limit", 2000)))
        char_offset = (
            max(0, int(char_offset_arg)) if char_offset_arg is not None else None
        )
        char_limit = max(1, int(char_limit_arg)) if char_limit_arg is not None else None
    except (ValueError, TypeError):
        return _mcp_err("Invalid offset/limit \u2014 must be integers.")

    if not file_path:
        if "offset" in args or "limit" in args:
            return _mcp_err(
                "Your Read call was truncated (file_path missing but "
                "offset/limit were present). Resend with the full file_path."
            )
        return _mcp_err("file_path is required")

    if file_path.startswith("workspace://"):
        user_id, session = get_execution_context()
        if session is None:
            return _mcp_err("workspace:// file references require an active session")
        try:
            raw = await read_file_bytes(file_path, user_id, session)
        except ValueError as exc:
            return _mcp_err(str(exc))
        lines = raw.decode("utf-8", errors="replace").splitlines(keepends=True)
        selected = list(itertools.islice(lines, offset, offset + limit))
        numbered = "".join(
            f"{i + offset + 1:>6}\t{line}" for i, line in enumerate(selected)
        )
        return _mcp_ok(numbered)

    # Use is_sdk_tool_path (not is_allowed_local_path) to restrict this tool
    # to only SDK-internal tool-results/tool-outputs paths.  is_sdk_tool_path
    # validates session membership via _current_project_dir, preventing
    # cross-session reads.  sdk_cwd files (workspace outputs) are NOT allowed
    # here — they are served by the e2b_file_tools Read handler instead.
    if not is_sdk_tool_path(file_path):
        # A truncation notice's workspace_path ("tool-outputs/<id>.json")
        # names a workspace file, not a host one; point the model at the
        # tool that can read it instead of a bare rejection.
        workspace_path = file_path.lstrip("/")
        if workspace_path.startswith("tool-outputs/"):
            return _mcp_err(
                f"{workspace_path} is a workspace file, not an SDK tool-result "
                f"file. Read it with read_workspace_file("
                f'path="{workspace_path}", offset={char_offset or 0}, '
                f"length={char_limit or 50000})."
            )
        return _mcp_err(f"Path not allowed: {os.path.basename(file_path)}")

    resolved = os.path.realpath(os.path.expanduser(file_path))
    try:
        # Read the whole file: tool-result envelopes are usually small JSON
        # but the payload inside is often one massive minified line, so
        # line-based offset/limit applied to the raw bytes is useless.
        # _navigable_tool_result_text() unwraps the envelope and pretty-
        # prints inner JSON so line offsets actually slice the payload.
        with open(
            resolved, encoding="utf-8", errors="replace", opener=open_no_follow
        ) as f:
            raw = f.read()
        navigable = _navigable_tool_result_text(raw)
        if char_offset is not None or char_limit is not None:
            # Character-mode slicing: precise control for huge payloads
            # where even the pretty-printed inner JSON has multi-KB lines
            # (e.g. base64 blobs in tool results).
            start = char_offset or 0
            end = start + char_limit if char_limit is not None else len(navigable)
            text = navigable[start:end]
        else:
            lines = navigable.splitlines(keepends=True)
            text = "".join(lines[offset : offset + limit])
        # Cleanup happens in _cleanup_sdk_tool_results after session ends;
        # don't delete here — the SDK may read in multiple chunks.
        #
        # When E2B is active, also copy the file into the sandbox so
        # bash_exec can process it (the model often uses Read then bash).
        # The copy holds ``navigable``, the unwrapped text the model's line
        # offsets point into, not the raw MCP envelope on disk, so bash
        # sees the same lines the model just read. Char-mode slices skip
        # the bridge: the model can read again with offsets, or pipe a
        # slice via ``@@agptfile:<path>[<start>-<end>]``.
        sandbox = _current_sandbox.get(None)
        if sandbox is not None and char_offset is None and char_limit is None:
            annotation = await bridge_and_annotate(
                sandbox, resolved, offset, limit, navigable
            )
            if annotation:
                text = f"{annotation.lstrip()}\n{text}"
        return _mcp_ok(text)
    except FileNotFoundError:
        return _mcp_err(f"File not found: {file_path}")
    except Exception as e:
        return _mcp_err(f"Error reading file: {e}")


def _navigable_tool_result_text(raw: str) -> str:
    """Return *raw* in a form the model can actually slice with offset/limit.

    Tool-result files are stored as the MCP envelope ``[{"type":"text",
    "text": "<payload>"}]``. The outer list is pretty-printed but the
    inner ``text`` field is one giant minified string, so line-based
    offset/limit on the raw file content slices the *envelope* — useless.

    This helper unwraps the envelope (when the shape matches) and
    pretty-prints the inner payload (when it parses as JSON) so the model
    can navigate ``execution.node_executions[…].error`` etc. with normal
    line offsets. Falls back to the raw text on any mismatch.
    """
    try:
        outer = json.loads(raw)
    except (ValueError, TypeError):
        return raw
    inner = _extract_single_text_block(outer)
    if inner is None:
        return raw
    try:
        return json.dumps(json.loads(inner), indent=2, ensure_ascii=False)
    except (ValueError, TypeError):
        # Inner text wasn't JSON (e.g. a bash command's stdout) — return
        # it raw so the model sees the payload without the envelope noise.
        return inner


def _extract_single_text_block(envelope: object) -> str | None:
    """Return the text of a single-text-block MCP envelope, else None.

    Matches ``[{"type": "text", "text": <str>}]`` exactly. Returns None
    for envelopes with images, multiple blocks, or any other shape.
    """
    if not isinstance(envelope, list) or len(envelope) != 1:
        return None
    block = envelope[0]
    if not isinstance(block, dict) or block.get("type") != "text":
        return None
    text = block.get("text")
    return text if isinstance(text, str) else None


_READ_TOOL_NAME = "read_tool_result"
_READ_TOOL_DESCRIPTION = (
    "Read an SDK-internal tool-result file or a workspace:// URI. "
    "Use this tool only for host paths under ~/.claude/projects/.../tool-results/ or .../tool-outputs/, and for workspace:// URIs returned by other tools. "
    "Workspace tool-outputs/<id>.json: use read_workspace_file. "
    "For files in the working directory use read_file instead. "
    "In SDK result files, MCP envelopes are auto-unwrapped and JSON payloads pretty-printed, so offset/limit (line-based) slice into the actual payload, not the envelope wrapper. "
    "workspace:// URIs return raw lines; for character ranges use read_workspace_file. "
    "To pipe a slice into another tool, use `@@agptfile:<absolute-path>[<start>-<end>]` in its argument (works in bash_exec). "
    "Ranges are 1-indexed, inclusive raw file lines, which can differ from the lines shown here."
)
_READ_TOOL_SCHEMA = {
    "type": "object",
    "properties": {
        "file_path": {
            "type": "string",
            "description": "The absolute path to the file to read",
        },
        "offset": {
            "type": "integer",
            "description": "Line number to start reading from (0-indexed). Default: 0",
        },
        "limit": {
            "type": "integer",
            "description": "Number of lines to read. Default: 2000",
        },
        "char_offset": {
            "type": "integer",
            "description": (
                "Character offset to start reading from (0-indexed). "
                "Overrides `offset`. Use when even pretty-printed lines "
                "are too long to slice with line offsets (e.g. base64 "
                "blobs in a tool result)."
            ),
        },
        "char_limit": {
            "type": "integer",
            "description": (
                "Number of characters to read. Pairs with `char_offset` "
                "and overrides `limit`."
            ),
        },
    },
}


# ---------------------------------------------------------------------------
# MCP result helpers
# ---------------------------------------------------------------------------


def cap_late_tool_result(text: str, success: bool = True) -> str:
    """A tool result, cut exactly as the MCP wrapper cuts a direct one: what
    the held-read judge reads and what a late result delivers."""
    result = {"content": [{"type": "text", "text": text}], "isError": not success}
    return _text_from_mcp_result(truncate(result, _MCP_MAX_CHARS))


def _text_from_mcp_result(result: dict[str, Any]) -> str:
    """Extract concatenated text from an MCP response's content blocks."""
    content = result.get("content", [])
    if not isinstance(content, list):
        return ""
    return "".join(
        b.get("text", "")
        for b in content
        if isinstance(b, dict) and b.get("type") == "text"
    )


_PARALLEL_ANNOTATION = ToolAnnotations(read_only_hint=True)
_MUTATING_ANNOTATION = ToolAnnotations(read_only_hint=False)


def _strip_llm_fields(result: dict[str, Any]) -> dict[str, Any]:
    """Strip fields in *_STRIP_FROM_LLM* from every JSON text block in *result*.

    Called by *_truncating* AFTER the output has been stashed for the frontend
    SSE stream, so StreamToolOutputAvailable still receives the full payload
    (including ``is_dry_run``).  The returned dict is what the LLM sees.

    Non-JSON blocks, non-dict JSON values, and error results are returned unchanged.

    Note: only top-level keys are stripped. Nested occurrences of _STRIP_FROM_LLM
    fields (e.g. inside an ``outputs`` sub-dict) are not removed. Current tool
    responses only set these fields at the top level.
    """
    if result.get("isError"):
        return result
    content = result.get("content", [])
    new_content = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            raw = block.get("text", "")
            # Skip JSON parse/re-serialise round-trip when no stripped field
            # appears in the raw text — fast path for the common non-dry-run case.
            if not any(field in raw for field in _STRIP_FROM_LLM):
                new_content.append(block)
                continue
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                logger.debug("_strip_llm_fields: skipping non-JSON block: %s", exc)
                new_content.append(block)
                continue
            if isinstance(parsed, dict):
                for field in _STRIP_FROM_LLM:
                    parsed.pop(field, None)
                block = {**block, "text": json.dumps(parsed)}
        new_content.append(block)
    return {**result, "content": new_content}


# What a call of an MCP tool outside ``TOOL_REGISTRY`` acts on, where its name
# alone does not say: the ``gate_subject`` of a registry tool.
GateSubject = Callable[[dict[str, Any]], Awaitable[Subject | None]]
# The Local PC tools that act on the user's machine, which the CLI serialises.
_LOCAL_PC_MUTATING_TOOLS = frozenset({"local_pc_computer", "dry_run_skill"})
McpHandler = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


def _make_truncating_wrapper(
    fn,
    tool_name: str,
    input_schema: dict[str, Any] | None = None,
    required_args: list[str] | None = None,
    tool_display_bridge: SDKToolDisplayBridge | None = None,
    gate_subject: GateSubject | None = None,
):
    """Return a wrapper around *fn* that truncates output, stashes it for the
    frontend SSE stream, and strips LLM-revealing fields before returning.

    Extracted from ``create_copilot_mcp_server`` so it can be tested directly.

    ``required_args`` is the tool's original list of required parameter names
    (before ``_build_input_schema`` stripped ``required`` from the SDK-visible
    schema). It's used to distinguish a truncated empty call from a legitimate
    no-arg invocation on a tool whose params are all optional (e.g.
    ``list_schedules``). When the list is empty/None the empty-args truncation
    guard is skipped — the model is free to call the tool with no arguments.

    WARNING: ``stash_pending_tool_output`` must be called BEFORE
    ``_strip_llm_fields`` so the frontend SSE stream receives the full payload
    (including ``is_dry_run``) while the LLM sees a cleaned version.
    Swapping this order would cause the frontend to lose ``is_dry_run``.
    """

    # The CLI goes by the hint on the dispatcher, so it runs several dispatches in
    # one message side by side. Those of a tool that ``writes_files`` take turns
    # here, in the order they came.
    dispatched_turn = asyncio.Lock()

    async def in_turn(args: dict[str, Any]) -> dict[str, Any]:
        # A dispatch of a platform tool IS a call to that tool: resolve it once,
        # here, so the circuit breaker, the file-ref expansion, the output stash
        # and the handler below all see the call the model made rather than the
        # dispatcher it arrived through.  The display bridge stays bound to the
        # dispatcher in ``wrapper`` below, which is what the hook registered.
        dispatch = resolve_tool_dispatch(tool_name, args)
        if dispatch is None or not dispatch.tool.writes_files:
            return await execute(args, dispatch)
        async with dispatched_turn:
            return await execute(args, dispatch)

    async def execute(
        args: dict[str, Any], dispatch: DispatchedToolCall | None
    ) -> dict[str, Any]:
        if dispatch is not None:
            name, args = dispatch.name, dispatch.args
            run = create_tool_handler(dispatch.tool)
            schema = dispatch.tool.parameters
            required = list(schema.get("required") or ())
        else:
            name, run = tool_name, fn
            schema, required = input_schema, required_args

        # Detect empty-args truncation: args is empty AND the original tool
        # declared at least one *required* property. Tools whose params are all
        # optional (filters-only tools like list_schedules) legitimately accept
        # no args, so we skip the guard for them.
        # NOTE: _build_input_schema intentionally omits "required" from the
        # SDK-visible schema to avoid SDK-side validation rejecting truncated
        # calls before reaching this handler. We carry required_args through
        # the wrapper instead.
        if not args and required:
            logger.warning(
                f"[MCP] {name} called with empty args (truncated or "
                f"schema-rejected input) — returning guidance"
            )
            stop_msg = _check_circuit_breaker(name, args)
            _record_tool_failure(name, args)
            if stop_msg:
                return _mcp_error(stop_msg)
            return _mcp_error(
                f"Your call to {name} arrived with empty arguments. "
                f"This means the arguments were dropped in transit: either "
                f"your response hit the output-token limit mid-call, or an "
                f"argument value did not match the parameter's declared "
                f"type. Do NOT retry the same call — it will fail the same "
                f"way. Instead, write the large argument value to a file "
                f"first (bash_exec with cat >>, appending section by "
                f"section, or reuse a file you already wrote), then call "
                f'{name} again passing the string "@@agptfile:<path>" '
                f"as that argument's value. Object parameters such as "
                f"agent_json accept this file-reference string directly."
            )

        original_args = args
        stop_msg = _check_circuit_breaker(name, original_args)
        if stop_msg:
            return _mcp_error(stop_msg)

        user_id, session = get_execution_context()
        if session is not None:
            try:
                args = await expand_file_refs_in_args(
                    args, user_id, session, input_schema=schema
                )
            except FileRefExpansionError as exc:
                _record_tool_failure(name, original_args)
                return _mcp_error(
                    f"@@agptfile: reference could not be resolved: {exc}. "
                    "Ensure the file exists before referencing it. "
                    "For sandbox paths use bash_exec to verify the file exists first; "
                    "for workspace files use a workspace:// URI."
                )

        # Second gate seam. The file handlers from ``e2b_file_tools`` are
        # registered straight onto the MCP server, so they are not BaseTool
        # subclasses and never reach the seam in ``BaseTool.execute``. The
        # handler runs under the gate's verdict on its call.
        verdict = None
        if session is not None and name not in TOOL_REGISTRY:
            refusal, verdict = await gate_non_registry_tool(
                name,
                args,
                user_id,
                session,
                subject_of=(
                    partial(gate_subject, args)
                    if gate_subject is not None and name == tool_name
                    else None
                ),
            )
            if refusal is not None:
                return refusal
            released = await release_non_registry_read(
                name, original_args, user_id, session
            )
            if released is not None:
                if not released.get("isError"):
                    # A release is the read succeeding, late.
                    _clear_tool_failures(name)
                return released

        command = original_args.get("command") if name == "bash_exec" else None
        as_written = (
            text_outside_file_refs(command) if isinstance(command, str) else None
        )
        with bash_command_as_written(as_written), running_under(verdict):
            result = await run(args)
        truncated = truncate_mcp_result(result, _MCP_MAX_CHARS)
        remember_cut_google_output(
            _text_from_mcp_result(result), _text_from_mcp_result(truncated)
        )
        # Registry tools were judged inside ``BaseTool.execute`` on this cap.
        if session is not None and name not in TOOL_REGISTRY:
            truncated = await screen_non_registry_read(
                name,
                original_args,
                user_id,
                session,
                truncated,
                outside=(
                    result.outside if isinstance(result, DeclaredResult) else None
                ),
                full=result,
            )

        if truncated.get("isError"):
            _record_tool_failure(name, original_args)
        else:
            _clear_tool_failures(name)

        # Stash the raw tool output for the frontend SSE stream so widgets
        # (bash, tool viewers) receive clean JSON.  Mid-turn user follow-up
        # injection for MCP + built-in tools is now handled uniformly by
        # the ``PostToolUse`` hook via ``additionalContext`` so Claude sees
        # the follow-up attached to the tool_result without mutating the
        # frontend-facing payload.
        if not truncated.get("isError"):
            text = _text_from_mcp_result(truncated)
            if text:
                # Key by the model's ORIGINAL args (pre file-ref expansion) so
                # it matches the ToolUseBlock.input the response adapter pops
                # with — see ``_output_key`` (OPEN-3158).
                stash_pending_tool_output(name, text, original_args)

        # Strip is_dry_run only when the session itself is in dry_run mode.
        # In that case the LLM must not know it is simulating — it should act
        # as if every tool call produced real results.
        # In normal (non-session-dry_run) mode, is_dry_run=True is intentionally
        # left visible to the LLM so it knows a specific tool was simulated and
        # can reason about the reliability of that output.
        if session is not None and session.dry_run:
            truncated = _strip_llm_fields(truncated)

        return truncated

    async def wrapper(args: dict[str, Any]) -> dict[str, Any]:
        if tool_display_bridge is None:
            return await in_turn(args)
        with tool_display_bridge.execution_context(tool_name, args) as clean_args:
            return await in_turn(clean_args)

    return wrapper


def held_call_handlers(
    *,
    use_local_pc_computer: bool,
    use_recording: bool,
    local_pc_computer_tool_names: Iterable[str] | None = None,
    hidden_tool_names: Iterable[str] = (),
) -> dict[str, McpHandler]:
    """The MCP tools outside ``TOOL_REGISTRY`` that the gate can hold and this
    turn offers, wrapped as :func:`create_copilot_mcp_server` registers them,
    so an approved held call replays through the same seam, which spends the
    card the fold read just before the call runs (``spent_approval.FoldPass``).
    A call of a tool the turn doesn't offer (computer use turned off since, a
    permission taken away) has no handler here, so it doesn't run. Each
    handler also re-checks its Local PC executor, capability and consent."""
    return {
        name: _make_truncating_wrapper(handler, name, gate_subject=subject)
        for name, _desc, _schema, handler, subject in _offered_local_pc_tools(
            hidden=frozenset(hidden_tool_names),
            use_local_pc_computer=use_local_pc_computer,
            local_pc_computer_tool_names=local_pc_computer_tool_names,
            use_recording=use_recording,
        )
    }


def _offered_local_pc_tools(
    *,
    hidden: frozenset[str],
    use_local_pc_computer: bool,
    local_pc_computer_tool_names: Iterable[str] | None,
    use_recording: bool,
) -> list[tuple[str, str, dict[str, Any], McpHandler, GateSubject | None]]:
    """The Local PC computer-use and workflow-recording tools a turn offers,
    each with its gate subject: the one list the turn registers and replays
    held calls from, so the two can't disagree."""
    from .computer_use_tools import LOCAL_PC_COMPUTER_SUBJECTS, LOCAL_PC_COMPUTER_TOOLS
    from .recording_tools import RECORDING_SUBJECTS, RECORDING_TOOLS

    consented = (
        frozenset(local_pc_computer_tool_names)
        if local_pc_computer_tool_names is not None
        else None
    )
    offered: list[tuple[str, str, dict[str, Any], McpHandler, GateSubject | None]] = []
    if use_local_pc_computer:
        offered += [
            (name, desc, schema, handler, LOCAL_PC_COMPUTER_SUBJECTS.get(name))
            for name, desc, schema, handler in LOCAL_PC_COMPUTER_TOOLS
            if name not in hidden and (consented is None or name in consented)
        ]
    if use_recording:
        offered += [
            (name, desc, schema, handler, RECORDING_SUBJECTS.get(name))
            for name, desc, schema, handler in RECORDING_TOOLS
            if name not in hidden
        ]
    return offered


_SDK_FILE_TOOL_ALIASES = ("Read", "Write", "Edit", "Glob", "Grep")


def _normalize_hidden_tool_names(
    hidden_tool_names: Iterable[str], *, use_e2b: bool
) -> frozenset[str]:
    hidden = set(hidden_tool_names)
    if use_e2b:
        mapped_names = E2B_FILE_TOOL_NAMES
        aliases = _SDK_FILE_TOOL_ALIASES
    else:
        mapped_names = [READ_TOOL_NAME, WRITE_TOOL_NAME, EDIT_TOOL_NAME]
        aliases = _SDK_FILE_TOOL_ALIASES[:3]
    hidden.update(
        mapped
        for alias, mapped in zip(aliases, mapped_names, strict=True)
        if alias in hidden
    )
    return frozenset(hidden)


def create_copilot_mcp_server(
    *,
    use_e2b: bool = False,
    hidden_tool_names: Iterable[str] = (),
    shared_memory: bool = False,
    use_local_pc_computer: bool = False,
    local_pc_computer_tool_names: Iterable[str] | None = None,
    use_recording: bool = False,
    tool_display_bridge: SDKToolDisplayBridge | None = None,
):
    """Create an in-process MCP server configuration for CoPilot tools.

    Tools are annotated with ``readOnlyHint=True`` so the SDK CLI runs the
    calls in one message in parallel, even tools with side effects.  The
    exception is a tool that ``writes_files``: the CLI runs a call without
    the hint on its own, after the calls written before it and before the
    ones after, so a copy of a file never starts while the command that
    builds it is still running (SECRT-3178). One that is reached through
    ``run_capability`` waits only for others like it
    (``_make_truncating_wrapper``).

    When *use_e2b* is True, five additional MCP file tools are registered
    that route directly to the E2B sandbox filesystem; the SDK built-ins they
    stand in for are disabled in both modes by :func:`get_sdk_disallowed_tools`.

    When *use_local_pc_computer* is True, the two ``local_pc_computer*`` MCP
    tools over the shim's cua-driver are registered. The caller should set this only
    when the active executor is a connected ``LocalPCShim`` AND that
    shim advertised the ``computer_use`` capability in HELLO — gating
    happens at the handler level too so a misconfigured caller still
    fails closed.

    When *use_recording* is True, reviewed-workflow MCP tools
    (``list_recordings``, ``generate_skill_from_recording``, and
    ``dry_run_skill``) are registered. Recording and review are UI-owned.
    Set this only when the active executor is a connected ``LocalPCShim``
    AND that shim advertised the ``recording`` capability in HELLO — same
    fail-closed handler-level gating as the computer-use tools.

    Short tool names in *hidden_tool_names* are not registered at all — the
    model never sees them.  ``allowed_tools``/``disallowed_tools`` alone are
    insufficient because the CLI auto-rejects calls to denied tools with a
    canned "Permission to use ... has been denied" string that the model
    then narrates as a Claude-Code-style approval prompt (no such UI exists
    in copilot).  Hiding the tool removes the temptation entirely.
    """

    hidden = _normalize_hidden_tool_names(hidden_tool_names, use_e2b=use_e2b)
    sdk_tools = []

    for tool_name, base_tool in TOOL_REGISTRY.items():
        # Baseline-only wrappers (TodoWrite) must not be registered here:
        # SDK mode uses the CLI-native built-ins, and these names are
        # excluded from ``allowed_tools`` — advertising an MCP copy the CLI
        # can never approve makes the model call it, receive a permission
        # denial, and silently abandon the feature (e.g. the task checklist).
        # Deferred tools are reached through run_capability, not by name.
        # ``is_available`` is the env check the baseline path applies in
        # ``get_available_tools``; without it this engine offers browser
        # tools on a box with no agent-browser binary.
        if (
            tool_name in hidden
            or tool_name in BASELINE_ONLY_MCP_TOOLS
            or tool_name in DEFERRED_TOOL_NAMES
            or not base_tool.is_available
        ):
            continue
        handler = create_tool_handler(base_tool)
        schema = _build_input_schema(base_tool, shared_memory=shared_memory)
        required = list(base_tool.parameters.get("required", []))
        decorated = tool(
            tool_name,
            base_tool.description,
            schema,
            annotations=(
                _MUTATING_ANNOTATION if base_tool.writes_files else _PARALLEL_ANNOTATION
            ),
        )(
            _bind_current_execution_context(
                _make_truncating_wrapper(
                    handler,
                    tool_name,
                    input_schema=schema,
                    required_args=required,
                    tool_display_bridge=tool_display_bridge,
                )
            )
        )
        sdk_tools.append(decorated)

    # E2B file tools replace SDK built-in Read/Write/Edit/Glob/Grep.
    # All E2B file tools have at least one required arg (the path), so empty
    # args is always truncation — passing a sentinel non-empty required_args
    # list keeps the truncation guard active for them.
    _MUTATING_E2B_TOOLS = {"write_file", "edit_file"}
    if use_e2b:
        for name, desc, schema, handler in E2B_FILE_TOOLS:
            if name in hidden:
                continue
            ann = (
                _MUTATING_ANNOTATION
                if name in _MUTATING_E2B_TOOLS
                else _PARALLEL_ANNOTATION
            )
            decorated = tool(
                name,
                desc,
                schema,
                annotations=ann,
            )(
                _bind_current_execution_context(
                    _make_truncating_wrapper(handler, name, required_args=["path"])
                )
            )
            sdk_tools.append(decorated)

    # LocalPC computer-use tools, only when the connected shim advertised the
    # ``computer_use`` capability, and workflow-recording tools, only when it
    # advertised ``recording``. ``local_pc_computer`` usually acts (clicks,
    # types, launches) and ``dry_run_skill`` drives replay on the user's
    # machine, so they carry ``readOnlyHint=False`` and the CLI serialises
    # them: two actions on one screen must not race. Reading the tool list,
    # list_recordings and generate_skill_from_recording stay parallel.
    for name, desc, schema, handler, subject in _offered_local_pc_tools(
        hidden=hidden,
        use_local_pc_computer=use_local_pc_computer,
        local_pc_computer_tool_names=local_pc_computer_tool_names,
        use_recording=use_recording,
    ):
        ann = (
            _MUTATING_ANNOTATION
            if name in _LOCAL_PC_MUTATING_TOOLS
            else _PARALLEL_ANNOTATION
        )
        decorated = tool(name, desc, schema, annotations=ann)(
            _make_truncating_wrapper(handler, name, gate_subject=subject)
        )
        sdk_tools.append(decorated)

    # Unified Write/Read/Edit tools — replace the CLI's built-in versions
    # which have no defence against output-token truncation.
    # Skip in E2B mode: E2B_FILE_TOOLS already registers "write_file",
    # "read_file", and "edit_file".  Registering both would give the LLM
    # duplicate tools per operation.
    if not use_e2b:
        if WRITE_TOOL_NAME not in hidden:
            write_handler = get_write_tool_handler()
            write_tool = tool(
                WRITE_TOOL_NAME,
                WRITE_TOOL_DESCRIPTION,
                WRITE_TOOL_SCHEMA,
                annotations=_MUTATING_ANNOTATION,
            )(
                _bind_current_execution_context(
                    _make_truncating_wrapper(
                        write_handler,
                        WRITE_TOOL_NAME,
                        input_schema=WRITE_TOOL_SCHEMA,
                        required_args=["file_path", "content"],
                    )
                )
            )
            sdk_tools.append(write_tool)

        if READ_TOOL_NAME not in hidden:
            read_file_handler = get_read_tool_handler()
            read_file_tool = tool(
                READ_TOOL_NAME,
                READ_TOOL_DESCRIPTION,
                READ_TOOL_SCHEMA,
                annotations=_PARALLEL_ANNOTATION,
            )(
                _bind_current_execution_context(
                    _make_truncating_wrapper(
                        read_file_handler,
                        READ_TOOL_NAME,
                        input_schema=READ_TOOL_SCHEMA,
                        required_args=["file_path"],
                    )
                )
            )
            sdk_tools.append(read_file_tool)

        if EDIT_TOOL_NAME not in hidden:
            edit_handler = get_edit_tool_handler()
            edit_tool = tool(
                EDIT_TOOL_NAME,
                EDIT_TOOL_DESCRIPTION,
                EDIT_TOOL_SCHEMA,
                annotations=_MUTATING_ANNOTATION,
            )(
                _bind_current_execution_context(
                    _make_truncating_wrapper(
                        edit_handler,
                        EDIT_TOOL_NAME,
                        input_schema=EDIT_TOOL_SCHEMA,
                        required_args=["file_path", "old_string", "new_string"],
                    )
                )
            )
            sdk_tools.append(edit_tool)

    # Read tool for SDK-truncated tool results (always needed, read-only).
    if _READ_TOOL_NAME not in hidden:
        read_tool = tool(
            _READ_TOOL_NAME,
            _READ_TOOL_DESCRIPTION,
            _READ_TOOL_SCHEMA,
            annotations=_PARALLEL_ANNOTATION,
        )(
            _bind_current_execution_context(
                _make_truncating_wrapper(
                    _read_file_handler, _READ_TOOL_NAME, required_args=["file_path"]
                )
            )
        )
        sdk_tools.append(read_tool)

    return create_sdk_mcp_server(
        name=MCP_SERVER_NAME,
        version="1.0.0",
        tools=sdk_tools,
    )


# SDK built-in tools allowed within the workspace directory.
# Security hooks validate that file paths stay within sdk_cwd.
# Bash is NOT included — use the sandboxed MCP bash_exec tool instead,
# which provides kernel-level network isolation via unshare --net.
# Task/Agent allows spawning sub-agents (rate-limited by security hooks).
#   The CLI renamed "Task" → "Agent" in v2.x; both are listed for compat.
# WebSearch uses Brave Search via Anthropic's API — safe, no SSRF risk.
# TodoWrite manages the task checklist shown in the UI — no security concern.
# The five file tools are disabled in both modes; the MCP file tools and bash_exec
# replace them.
_SDK_BUILTIN_FILE_TOOLS = ["Read", "Write", "Edit", "Glob", "Grep"]
# WebSearch moved to ``SDK_DISALLOWED_TOOLS`` — routed through
# ``mcp__copilot__web_search`` so cost tracking is unified across paths.
_SDK_BUILTIN_ALWAYS = ["Task", "Agent", "TodoWrite"]
_SDK_BUILTIN_TOOLS = [*_SDK_BUILTIN_FILE_TOOLS, *_SDK_BUILTIN_ALWAYS]

# SDK built-in tools that must be explicitly blocked.
# Bash: dangerous — agent uses mcp__copilot__bash_exec with kernel-level
#   network isolation (unshare --net) instead.
# WebFetch: SSRF risk — can reach internal network (localhost, 10.x, etc.).
#   Agent uses the SSRF-protected mcp__copilot__web_fetch tool instead.
# AskUserQuestion: interactive CLI tool — no terminal in copilot context.
# Write: the CLI's built-in Write tool has no defence against output-token
#   truncation.  When the LLM generates a very large `content` argument the
#   API truncates the response mid-JSON and Ajv rejects it with the opaque
#   "'file_path' is a required property" error, losing the user's work.
#   All writes go through our MCP Write tool (e2b_file_tools.py) where we
#   control validation and return actionable guidance.
# Edit: same truncation risk as Write — the CLI's built-in Edit has no
#   defence against output-token truncation.  All edits go through our
#   MCP Edit tool (e2b_file_tools.py).
# Read: already disallowed in E2B mode (prod/dev) via
#   _SDK_BUILTIN_FILE_TOOLS.  Disallow in non-E2B too for consistency
#   — our MCP read_file handles tool-results paths via
#   is_allowed_local_path() and has been the only Read available in
#   prod without issues.
# ScheduleWakeup: no /loop runtime in copilot turns; the handler returns
#   {"scheduledFor": 0} and nothing is scheduled.
# CronCreate/CronList/CronDelete: same failure mode as ScheduleWakeup, but
#   worse because CronCreate *confirms* success ("Persisted to
#   .claude/scheduled_tasks.json").  Those jobs belong to the CLI process,
#   which exits with the turn; nothing here ever reads or runs that file, and
#   sdk_cwd is a per-session /tmp dir that is never restored.  Leaving them
#   exposed lets the model promise unattended monitoring that silently never
#   fires — `schedule_followup` is the primitive that actually persists.
# ListAgents/SendMessage: reach other CLI sessions in the same pod.
# NotebookEdit: writes files outside the MCP Write/Edit tools.
# Skill: Claude Code's own skills; copilot skills go through read_skill.
# Workflow: spawns multi-agent runs with no copilot budget or UI.  With
#   slash commands disabled its description also grows from ~5K to ~20K
#   chars on every request.
# EnterWorktree/ExitWorktree/ReportFindings: Claude Code dev-loop tools.
# TaskStop: unused here, and permissions cannot name it, so filtered sessions
#   would drop it anyway.
# Monitor: runs a shell command or watches a WebSocket in the background, the
#   way Bash runs one in the foreground. The CLI offers it only beside Bash,
#   so cli_builtin_tools_test.py never sees it; it is named here so that
#   staying off does not depend on that.
# DesignSync/PushNotification: act for the CLI user's own claude.ai account
#   (design files, phone notifications), which a copilot or graph turn has
#   not got. The CLI offers them with its nonessential traffic on, as the
#   orchestrator block's CLI had it.
# A built-in in neither this list nor _SDK_BUILTIN_* is denied by
# security_hooks and fails cli_builtin_tools_test.py.
SDK_DISALLOWED_TOOLS = [
    "Bash",
    "PowerShell",  # the CLI's Windows shell; same reason as Bash
    "WebFetch",
    "WebSearch",
    "AskUserQuestion",
    "Write",
    "Edit",
    "Read",
    "ScheduleWakeup",
    "CronCreate",
    "CronList",
    "CronDelete",
    "ListAgents",
    "SendMessage",
    "NotebookEdit",
    "Skill",
    "Workflow",
    "EnterWorktree",
    "ExitWorktree",
    "ReportFindings",
    "TaskStop",
    "Monitor",
    "DesignSync",
    "PushNotification",
]

# Tools that are blocked entirely in security hooks (defence-in-depth).
# Includes SDK_DISALLOWED_TOOLS plus common aliases/synonyms.
BLOCKED_TOOLS = {
    *SDK_DISALLOWED_TOOLS,
    "bash",
    "shell",
    "exec",
    "terminal",
    "command",
}

# Allowed Glob/Grep calls must also stay within the session's local paths.
# Native Read/Write/Edit stay blocked; MCP handlers provide file access.
WORKSPACE_SCOPED_TOOLS = {"Glob", "Grep"}

# Platform-tool names whose MCP wrappers must NOT be exposed to SDK mode.
# Baseline ships an MCP ``TodoWrite`` for model-flexibility parity; SDK mode
# keeps using the CLI-native built-in listed in ``_SDK_BUILTIN_ALWAYS`` so
# there is no double exposure.  These names are both excluded from
# ``allowed_tools`` (see ``_registry_mcp_tools``) AND skipped during MCP
# server registration in ``create_copilot_mcp_server`` — filtering the
# allowed list alone still advertises the tool to the model, which then
# calls it and hits an unapprovable permission prompt.  Public (no leading
# underscore) so a future refactor renaming it is visible at both call
# sites — ``permissions.apply_tool_permissions`` maps short tool names back
# to the CLI built-in form for SDK mode.
BASELINE_ONLY_MCP_TOOLS: frozenset[str] = frozenset({"TodoWrite"})


def _registry_mcp_tools(*, hidden: frozenset[str] = frozenset()) -> list[str]:
    return [
        f"{MCP_TOOL_PREFIX}{name}"
        for name in TOOL_REGISTRY.keys()
        if name not in BASELINE_ONLY_MCP_TOOLS
        and name not in DEFERRED_TOOL_NAMES
        and name not in hidden
    ]


# Static tool name list for the non-E2B case (backward compatibility).
# Includes all capability-gated tools; per-user filtering happens in
# ``get_copilot_tool_names`` when the caller passes ``disabled_groups``.
COPILOT_TOOL_NAMES = [
    *_registry_mcp_tools(),
    f"{MCP_TOOL_PREFIX}{WRITE_TOOL_NAME}",
    f"{MCP_TOOL_PREFIX}{READ_TOOL_NAME}",
    f"{MCP_TOOL_PREFIX}{EDIT_TOOL_NAME}",
    f"{MCP_TOOL_PREFIX}{_READ_TOOL_NAME}",
    *_SDK_BUILTIN_ALWAYS,
]


def get_copilot_tool_names(
    *,
    use_e2b: bool = False,
    disabled_groups: Iterable[ToolGroup] = (),
    hidden_tool_names: Iterable[str] = (),
    use_local_pc_computer: bool = False,
    local_pc_computer_tool_names: Iterable[str] | None = None,
    use_recording: bool = False,
) -> list[str]:
    """Build the ``allowed_tools`` list for :class:`ClaudeAgentOptions`.

    When *use_e2b* is True the SDK built-in file tools are replaced by MCP
    equivalents that route to the E2B sandbox.  Tools belonging to any of
    *disabled_groups* are filtered out — see ``ToolGroup`` / ``TOOL_GROUPS``
    in ``backend.copilot.tools`` for the full list.

    When *use_local_pc_computer* is True the ``local_pc_*`` MCP tool names
    are appended so the CLI's ``allowed_tools`` whitelist includes them —
    otherwise the CLI silently rejects tool calls registered in the MCP
    server but missing from the allow-list. Caller must pass the same
    boolean to :func:`create_copilot_mcp_server`.

    When *use_recording* is True the workflow-recording MCP tool names
    (``list_recordings`` etc.) are appended under the same allow-list
    contract — pass the same boolean to :func:`create_copilot_mcp_server`.
    """
    hidden_short_names = _normalize_hidden_tool_names(
        tool_names_in_groups(disabled_groups) | frozenset(hidden_tool_names),
        use_e2b=use_e2b,
    )
    hidden_mcp_names = {f"{MCP_TOOL_PREFIX}{n}" for n in hidden_short_names}

    local_pc_names: list[str] = []
    if use_local_pc_computer:
        from .computer_use_tools import LOCAL_PC_COMPUTER_TOOL_NAMES

        advertised_computer_tools = (
            frozenset(local_pc_computer_tool_names)
            if local_pc_computer_tool_names is not None
            else frozenset(LOCAL_PC_COMPUTER_TOOL_NAMES)
        )
        local_pc_names = [
            f"{MCP_TOOL_PREFIX}{name}"
            for name in LOCAL_PC_COMPUTER_TOOL_NAMES
            if name not in hidden_short_names and name in advertised_computer_tools
        ]

    recording_names: list[str] = []
    if use_recording:
        from .recording_tools import RECORDING_TOOL_NAMES

        recording_names = [
            f"{MCP_TOOL_PREFIX}{name}"
            for name in RECORDING_TOOL_NAMES
            if name not in hidden_short_names
        ]

    if not use_e2b:
        base = (
            list(COPILOT_TOOL_NAMES)
            if not hidden_mcp_names
            else [n for n in COPILOT_TOOL_NAMES if n not in hidden_mcp_names]
        )
        return [*base, *local_pc_names, *recording_names]

    # In E2B mode, Write/Edit are NOT registered (E2B uses write_file/edit_file
    # from E2B_FILE_TOOLS instead), so don't include them here.
    # _READ_TOOL_NAME is still needed for SDK tool-result reads.
    return [
        *_registry_mcp_tools(hidden=hidden_short_names),
        f"{MCP_TOOL_PREFIX}{_READ_TOOL_NAME}",
        *[
            f"{MCP_TOOL_PREFIX}{name}"
            for name in E2B_FILE_TOOL_NAMES
            if name not in hidden_short_names
        ],
        *local_pc_names,
        *recording_names,
        *_SDK_BUILTIN_ALWAYS,
    ]


def get_sdk_disallowed_tools() -> list[str]:
    """Build the ``disallowed_tools`` list for :class:`ClaudeAgentOptions`."""
    return list(dict.fromkeys([*SDK_DISALLOWED_TOOLS, *_SDK_BUILTIN_FILE_TOOLS]))


def get_sdk_builtin_tools() -> list[str]:
    """Every Claude Code built-in this module knows about, blocked or kept.

    For callers that want *no* built-ins at all — the orchestrator block hands
    its model graph MCP tools only — so a built-in that is new here (a CLI
    scheduler, say) is blocked there without a second, hand-synced edit.
    """
    return list(dict.fromkeys([*SDK_DISALLOWED_TOOLS, *_SDK_BUILTIN_TOOLS]))
