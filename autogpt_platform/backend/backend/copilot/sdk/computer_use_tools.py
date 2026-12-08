"""Otto's computer use on a Local PC: two MCP tools over the shim's cua-driver.

The shim relays cua-driver's own tools (window-targeted, in the background,
accessibility first; autogpt-local-executor ``docs/CUA_DRIVER.md``).
``local_pc_computer_tools`` returns the driver's operating guidance and the
tools this computer offers, with full input schemas for the ones named;
``local_pc_computer`` calls one. Registering each driver tool as its own MCP
tool would put ~40 large schemas in every turn; Otto reads the ones it needs.

Every call re-checks that a shim is connected and offers computer use, and
that this chat can ask the user to approve it: where it cannot, computer use
is off for the chat and both tools say so. ``local_pc_computer`` then runs
only on the approval system's word: a verdict the gate reached on what the
call acts on, or the user's approval of the exact call
(``computer_use_approval``). No chat keeps an answer of its own. A reconnect
in between fails closed: each request to the computer carries the connection
it was checked on, and the shim refuses one from another.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict

from backend.api.features.local_executor.gating import is_computer_use_enabled
from backend.copilot import gate
from backend.copilot.context import (
    get_current_sandbox,
    get_execution_context,
    is_local_pc_executor,
)
from backend.copilot.gate.mcp_seam import CallRefused, approved_for
from backend.copilot.gate.review import CARD_ARGUMENT_CHARS, card_shows_whole
from backend.copilot.gate.subject import Subject
from backend.copilot.local_pc_access import LocalPCAccess, OffReason, off_refusal
from backend.copilot.local_pc_problems import not_working_refusal
from backend.copilot.sdk.computer_use_approval import (
    Computer,
    computer_subject,
    tool_spec,
    used_approval_arguments,
)
from backend.copilot.sdk.computer_use_policy import (
    LOCAL_PC_COMPUTER_TOOL,
    LOCAL_PC_COMPUTER_TOOLS_TOOL,
    guard_scope,
)
from backend.copilot.sdk.computer_use_results import catalog_view, err, mcp_result, ok
from backend.copilot.tools.local_pc_shim import (
    LocalPCShim,
    ShimComputerUseError,
    ShimConnectionGuard,
)

logger = logging.getLogger(__name__)

_TOOL_NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")
_MAX_TIMEOUT_SECONDS = 600

# A connected computer that offers computer use, and the connection it was
# checked on.
Connected = tuple[LocalPCShim, ShimConnectionGuard]


class _Call(BaseModel):
    """A call of ``local_pc_computer`` that can run: well formed, for a
    connected computer that offers computer use and the tool it names."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    tool: str
    arguments: dict[str, Any]
    timeout: int | None
    shim: LocalPCShim
    guard: ShimConnectionGuard

    @property
    def computer(self) -> Computer:
        return Computer.of(self.shim, self.guard)


async def _h_computer_tools(args: dict[str, Any]) -> dict[str, Any]:
    connected = await _require_computer_use(LOCAL_PC_COMPUTER_TOOLS_TOOL)
    if isinstance(connected, dict):
        return connected
    shim, guard = connected
    try:
        catalog = await shim.computer.tools(_guard=guard)
    except ShimComputerUseError as exc:
        return err(exc.code, str(exc), exc.details)
    requested = args.get("tools") or []
    if not isinstance(requested, list) or not all(
        isinstance(t, str) for t in requested
    ):
        return err("INVALID_ARGUMENT", "tools must be a list of tool names")
    return ok(catalog_view(catalog, requested))


async def _h_computer(args: dict[str, Any]) -> dict[str, Any]:
    call = await _call_of(args)
    if isinstance(call, dict):
        return call
    try:
        catalog = await call.shim.computer.tools(_guard=call.guard)
        spec = tool_spec(catalog, call.tool)
        used = used_approval_arguments(spec, call.arguments)
        # The subject as this computer's tool list reads now. The gate
        # decided on the one it read: a verdict on another, or none at all,
        # lets nothing through.
        subject = computer_subject(call.tool, call.arguments, spec, call.computer)
        if not approved_for(subject.key):
            return err(
                "APPROVAL_REQUIRED",
                not_what_was_approved(call.tool),
                {"tool": call.tool, "arguments": used},
            )
        result = await call.shim.computer.call(
            call.tool,
            call.arguments,
            timeout_seconds=call.timeout,
            approved_arguments=used,
            _guard=call.guard,
        )
    except ShimComputerUseError as exc:
        return err(exc.code, str(exc), exc.details)
    return mcp_result(result)


async def computer_use_subject(args: dict[str, Any]) -> Subject:
    """What a ``local_pc_computer`` call acts on, for the gate
    (``computer_use_approval``).

    A call that cannot run is refused here, before the gate decides anything:
    the tool is in the turn's list whether computer use is on or not, and the
    gate would otherwise ask the user to approve an action that cannot run.
    That holds while the computer's tool list cannot be read: the handler
    needs it to run the call, and only it says which subject the call is. So
    the call answers here as it would there, with the computer's own error,
    and every card is for a subject somebody could read."""
    call = await _call_of(args)
    if isinstance(call, dict):
        raise CallRefused(call)
    try:
        catalog = await call.shim.computer.tools(_guard=call.guard)
    except ShimComputerUseError as exc:
        raise CallRefused(err(exc.code, str(exc), exc.details)) from exc
    spec = tool_spec(catalog, call.tool)
    subject = computer_subject(call.tool, call.arguments, spec, call.computer)
    # The user approves what the card shows, and the call runs whole: a
    # script or a list of paths past what a card shows would run its unseen
    # tail on that approval. Computer use and the clipboard are asked about
    # as abilities, and under the user's rule no card opens at all, so a long
    # text to type is not refused for its length.
    if used_approval_arguments(spec, call.arguments) and not card_shows_whole(args):
        raise CallRefused(
            err(
                "TOO_LONG_TO_APPROVE",
                f"`{call.tool}` waits for the user's approval on a card, and "
                f"this call is too long for the card to show whole: its "
                f"arguments run to {len(json.dumps(call.arguments)):,} "
                f"characters, and a card shows about {CARD_ARGUMENT_CHARS:,}. "
                "Nothing ran. Make it shorter, a script that does less or "
                "fewer files or arguments at a time, and call again.",
                {"tool": call.tool},
            )
        )
    return subject


async def _call_of(args: dict[str, Any]) -> _Call | dict[str, Any]:
    """The call *args* make, or the MCP error they are answered with: they
    are malformed, computer use is off, or the computer does not offer the
    tool they name. Checked before the gate decides and again when the call
    runs, which may be a turn later."""
    tool, arguments, timeout = (
        args.get("tool"),
        args.get("arguments"),
        args.get("timeout_seconds"),
    )
    if not isinstance(tool, str) or _TOOL_NAME.fullmatch(tool) is None:
        return err(
            "INVALID_ARGUMENT", "tool must be a tool name from local_pc_computer_tools"
        )
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        return err("INVALID_ARGUMENT", "arguments must be an object")
    if timeout is not None and (
        not isinstance(timeout, int) or not 1 <= timeout <= _MAX_TIMEOUT_SECONDS
    ):
        return err("INVALID_ARGUMENT", "timeout_seconds must be 1-600")
    connected = await _require_computer_use(LOCAL_PC_COMPUTER_TOOL)
    if isinstance(connected, dict):
        return connected
    shim, guard = connected
    if tool not in guard.computer_use_tools:
        return err(
            "FEATURE_NOT_SUPPORTED",
            f"`{tool}` isn't offered on this computer. Call "
            f"`{LOCAL_PC_COMPUTER_TOOLS_TOOL}` to see the tools it offers.",
            {"tool": tool},
        )
    return _Call(
        tool=tool, arguments=arguments, timeout=timeout, shim=shim, guard=guard
    )


async def _require_computer_use(name: str) -> Connected | dict[str, Any]:
    """The shim and its connection guard, or the MCP error to return to a
    call of the tool *name*.

    The two tools are registered wherever the feature is rolled out to the
    account, so registering them grants nothing. This check says whether
    computer use is on for this chat at all, in the order a turn reads the
    same when it begins (``sdk/service._local_pc_screen_off``): the rollout,
    what the computer offers, and whether the chat can ask the user to
    approve. A call it refuses says why computer use is off and what the user
    does (``local_pc_access.off_sentence``). Whether the user allows a call
    is the gate's to say.
    """
    flag_user, _ = get_execution_context()
    sandbox = get_current_sandbox()
    shim = sandbox if is_local_pc_executor(sandbox) else None
    # A held call replays here on a later turn, maybe after the flag changed.
    if not flag_user or not await is_computer_use_enabled(flag_user):
        return _off(name, "COMPUTER_USE_DISABLED", "not_rolled_out", shim)
    if not isinstance(shim, LocalPCShim):
        return err(
            "NO_CONNECTED_COMPUTER",
            "This chat is not working on a computer of the user's right now, so "
            "nothing ran. Computer use needs a chat that works on the user's "
            "own computer, with AutoGPT running there.",
        )
    guard = shim.capture_connection_guard()
    if guard_scope(guard, shim.capability_set) is None:
        return _off(
            name,
            "CAPABILITY_NOT_GRANTED",
            "not_offered",
            shim,
            {"capabilities": list(shim.capabilities or [])},
        )
    if not await chat_can_ask():
        return _off(name, "APPROVAL_REQUIRED", "cannot_ask", shim)
    return shim, guard


async def chat_can_ask() -> bool:
    """Whether this chat can ask the user to approve computer use: the
    account has the approval system, and a card opened here can be answered.
    Where it cannot, no call could ever be approved, so computer use is off
    for the chat."""
    user_id, session = get_execution_context()
    return session is not None and await gate.gate_active(user_id, session)


def not_what_was_approved(called: str) -> str:
    """What a call no verdict of the gate covers is answered with, in a chat
    that can ask: the gate ruled on what the call was when it was checked,
    and it is something else now (the tool list reads differently, or the
    chat works on another computer). *called* is the tool the model named."""
    return (
        f"`{called}` did not run: the call no longer matches what was "
        "approved, so nothing approved it as it stands. Nothing ran. Make the "
        "call again."
    )


def _off(
    name: str,
    code: str,
    reason: OffReason,
    shim: LocalPCShim | None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The error for a call of the tool *name* refused because computer use
    is off."""
    computer = LocalPCAccess(
        name=shim.display_name if shim is not None else "",
        platform=shim.platform if shim is not None else "",
    )
    # The computer's own word for why computer use, turned on there, is not
    # working, read from the connection when the call is made. A computer
    # from before the word gives none, and the call says what it knows.
    problem = shim.computer_use_problem if shim is not None else ""
    if reason == "not_offered" and problem:
        return err(code, not_working_refusal(name, problem, computer.computer), details)
    return err(code, off_refusal(name, "screen", reason, computer), details)


LOCAL_PC_COMPUTER_TOOLS: list[
    tuple[str, str, dict[str, Any], Callable[[dict[str, Any]], Any]]
] = [
    (
        LOCAL_PC_COMPUTER_TOOLS_TOOL,
        "Computer use on the user's Local PC, through cua-driver. Returns the "
        "driver's operating guidance (read it before acting: it works window by "
        "window, in the background, by accessibility element), the tools this "
        "computer offers, and the input schemas of the tools you name in `tools`. "
        "Computer use can be off on that computer: a call then says so, and "
        "what the user does.",
        {
            "type": "object",
            "properties": {
                "tools": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Tool names whose input schemas to return.",
                },
            },
        },
        _h_computer_tools,
    ),
    (
        LOCAL_PC_COMPUTER_TOOL,
        "Call one cua-driver tool on the user's Local PC, such as list_windows, "
        "get_window_state, run_steps, click or type_text, with the arguments its "
        f"schema from `{LOCAL_PC_COMPUTER_TOOLS_TOOL}` describes. Returns what the "
        "driver said, screenshots included. An error result is the driver's own "
        "verdict: read it and adjust. Never repeat an action that may have "
        "happened without reading the window's state first. If computer use "
        "is off, the call says why and what the user does.",
        {
            "type": "object",
            "properties": {
                "tool": {"type": "string", "description": "The cua-driver tool."},
                "arguments": {
                    "type": "object",
                    "description": "The tool's arguments; leave out `session`.",
                },
                "timeout_seconds": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": _MAX_TIMEOUT_SECONDS,
                    "description": "How long the call may run (default 120).",
                },
            },
            "required": ["tool"],
        },
        _h_computer,
    ),
]


LOCAL_PC_COMPUTER_TOOL_NAMES: list[str] = [name for name, *_ in LOCAL_PC_COMPUTER_TOOLS]

# What a call acts on, for the gate's seam in ``tool_adapter``.
LOCAL_PC_COMPUTER_SUBJECTS = {LOCAL_PC_COMPUTER_TOOL: computer_use_subject}
