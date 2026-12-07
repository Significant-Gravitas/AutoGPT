"""Otto's computer use on a Local PC: two MCP tools over the shim's cua-driver.

The shim relays cua-driver's own tools (window-targeted, in the background,
accessibility first; autogpt-local-executor ``docs/CUA_DRIVER.md``).
``local_pc_computer_tools`` returns the driver's operating guidance and the
tools this computer offers, with full input schemas for the ones named;
``local_pc_computer`` calls one. Registering each driver tool as its own MCP
tool would put ~40 large schemas in every turn; Otto reads the ones it needs.

Every call re-checks that a shim is connected and offers computer use, and
that the user approved computer use in this session for this machine, driver
release and tool set. A reconnect in between fails closed. A call that reaches
the disk also waits for the user's approval of that call
(``computer_use_approval``).
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import Any

from backend.api.features.local_executor.consent import get_computer_use_consent
from backend.api.features.local_executor.gating import is_computer_use_enabled
from backend.copilot.context import (
    get_current_sandbox,
    get_execution_context,
    is_local_pc_executor,
)
from backend.copilot.gate.mcp_seam import CallRefused, approved_for
from backend.copilot.gate.policy import Effect
from backend.copilot.gate.review import CARD_ARGUMENT_CHARS, card_shows_whole
from backend.copilot.gate.subject import Subject
from backend.copilot.local_pc_access import LocalPCAccess, OffReason, off_refusal
from backend.copilot.local_pc_problems import not_working_refusal
from backend.copilot.sdk.computer_use_approval import (
    UNREADABLE,
    computer_subject,
    disk_subject_key,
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

Gate = tuple[LocalPCShim, ShimConnectionGuard]


async def _h_computer_tools(args: dict[str, Any]) -> dict[str, Any]:
    gate = await _require_computer_use(LOCAL_PC_COMPUTER_TOOLS_TOOL)
    if isinstance(gate, dict):
        return gate
    shim, guard = gate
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
    gate = await _require_computer_use(LOCAL_PC_COMPUTER_TOOL)
    if isinstance(gate, dict):
        return gate
    shim, guard = gate
    if tool not in guard.computer_use_tools:
        return err(
            "FEATURE_NOT_SUPPORTED",
            f"`{tool}` isn't offered on this computer. Call "
            f"`{LOCAL_PC_COMPUTER_TOOLS_TOOL}` to see the tools it offers.",
            {"tool": tool},
        )
    try:
        catalog = await shim.computer.tools(_guard=guard)
        used = used_approval_arguments(tool_spec(catalog, tool), arguments)
        if used and not approved_for(disk_subject_key(tool, used)):
            return err(
                "APPROVAL_REQUIRED",
                f"`{tool}` with `{used[0]}` reaches the user's disk, so it runs "
                "only once the user approves that call, and nobody approved this "
                "one: this chat may not be able to ask. Nothing ran. Tell the "
                "user what you wanted to do, or do the task without it.",
                {"tool": tool, "arguments": used},
            )
        result = await shim.computer.call(
            tool,
            arguments,
            timeout_seconds=timeout,
            approved_arguments=used,
            _guard=guard,
        )
    except ShimComputerUseError as exc:
        return err(exc.code, str(exc), exc.details)
    return mcp_result(result)


async def computer_use_subject(args: dict[str, Any]) -> Subject | None:
    """What a ``local_pc_computer`` call acts on, for the gate: a call that
    reaches the disk asks on its own card. None for a call too malformed to
    name one, which leaves the tool's own effect.

    A call made while computer use is off is refused here, before the gate
    decides anything: the tool is in the turn's list whether computer use is
    on or not, and the gate would otherwise ask the user to approve, or pay a
    supervisor to judge, an action that cannot run."""
    tool, arguments = args.get("tool"), args.get("arguments") or {}
    if not isinstance(tool, str) or not isinstance(arguments, dict):
        return None
    gate = await _require_computer_use(LOCAL_PC_COMPUTER_TOOL)
    if isinstance(gate, dict):
        raise CallRefused(gate)
    shim, guard = gate
    try:
        catalog = await shim.computer.tools(_guard=guard)
    except ShimComputerUseError:
        return UNREADABLE
    subject = computer_subject(tool, arguments, tool_spec(catalog, tool))
    # The user approves what the card shows, and the call runs whole: a
    # script or a list of paths past what a card shows would run its unseen
    # tail on that approval.
    if subject.effect is Effect.EXTERNAL and not card_shows_whole(args):
        raise CallRefused(
            err(
                "TOO_LONG_TO_APPROVE",
                f"`{tool}` waits for the user's approval on a card, and this "
                f"call is too long for the card to show whole: its arguments "
                f"run to {len(json.dumps(arguments)):,} characters, and a card "
                f"shows about {CARD_ARGUMENT_CHARS:,}. Nothing ran. Make it "
                "shorter, a script that does less or fewer files or arguments "
                "at a time, and call again.",
                {"tool": tool},
            )
        )
    return subject


async def _require_computer_use(name: str) -> Gate | dict[str, Any]:
    """The shim and its connection guard, or the MCP error to return to a
    call of the tool *name*.

    The two tools are registered wherever the feature is rolled out to the
    account, so this check, run on every call, is all that lets one through:
    registering them grants nothing. A call it refuses says why screen
    control is off and what the user does (``local_pc_access.off_sentence``).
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
    scope = guard_scope(guard, shim.capability_set)
    if scope is None:
        return _off(
            name,
            "CAPABILITY_NOT_GRANTED",
            "not_offered",
            shim,
            {"capabilities": list(shim.capabilities or [])},
        )
    user_id, session = get_execution_context()
    consent = (
        await get_computer_use_consent(
            session.session_id,
            user_id,
            machine_id=scope.machine_id,
            driver=scope.driver,
            tools=scope.tools,
        )
        if user_id and session is not None
        else "pending"
    )
    if consent != "approved":
        return _off(
            name,
            "COMPUTER_USE_CONSENT_REQUIRED",
            "declined" if consent == "denied" else "not_approved",
            shim,
        )
    if not shim.connection_guard_matches(guard):
        return err(
            "COMPUTER_USE_CONNECTION_CHANGED",
            "The computer reconnected while computer access was being "
            "checked. Retry after the user reviews the reconnected computer.",
        )
    return shim, guard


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
        "Computer use can be off on that computer or not yet allowed for this "
        "chat: a call then says which, and what the user does.",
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
