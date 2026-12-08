"""Otto's computer use on a Local PC: two MCP tools over the shim's cua-driver.

The shim relays cua-driver's own tools (window-targeted, in the background,
accessibility first; autogpt-local-executor ``docs/CUA_DRIVER.md``).
``local_pc_computer_tools`` returns the driver's operating guidance and the
tools this computer offers, with full input schemas for the ones named;
``local_pc_computer`` calls one. Registering each driver tool as its own MCP
tool would put ~40 large schemas in every turn; Otto reads the ones it needs.

Every call re-checks that a shim is connected and offers computer use.
``local_pc_computer`` then runs only on the user's word for what the call
acts on (``computer_use_approval``), asked for by whichever system this chat
has (``computer_use_asking``): the approval gate's verdict or the user's
approval of the exact call on its card, or, where the gate is off, the
user's yes on a review card or for the rest of the chat. No chat keeps an
answer of its own. A reconnect in between fails closed: each request to the
computer carries the connection it was checked on, and the shim refuses one
from another.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import Any

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

from backend.api.features.local_executor.gating import is_computer_use_enabled
from backend.copilot.context import (
    get_current_sandbox,
    get_execution_context,
    is_local_pc_executor,
)
from backend.copilot.gate.mcp_seam import CallRefused
from backend.copilot.gate.review import CARD_ARGUMENT_CHARS, card_shows_whole
from backend.copilot.gate.subject import Subject
from backend.copilot.local_pc_access import LocalPCAccess, OffReason, off_refusal
from backend.copilot.local_pc_problems import not_working_refusal
from backend.copilot.sdk.computer_use_approval import (
    ActsOn,
    Computer,
    acts_on,
    tool_spec,
)
from backend.copilot.sdk.computer_use_asking import (
    Approval,
    Asks,
    ComputerUseReview,
    already_run,
    answer_unless_allowed,
    how_this_chat_asks,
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

# A connected computer that offers computer use, the connection it was
# checked on, and how this chat asks its user about a call.
Connected = tuple[LocalPCShim, ShimConnectionGuard, Asks]


@dataclass(frozen=True, config=ConfigDict(arbitrary_types_allowed=True))
class _Call:
    """A call of ``local_pc_computer`` that can run: well formed, for a
    connected computer that offers computer use and the tool it names, in a
    chat that can ask its user about it."""

    tool: str
    arguments: dict[str, Any]
    timeout: int | None
    shim: LocalPCShim
    guard: ShimConnectionGuard
    asks: Asks

    @property
    def computer(self) -> Computer:
        return Computer.of(self.shim, self.guard)


async def _h_computer_tools(args: dict[str, Any]) -> dict[str, Any]:
    connected = await _require_computer_use(LOCAL_PC_COMPUTER_TOOLS_TOOL)
    if isinstance(connected, dict):
        return connected
    shim, guard, _ = connected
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
    return await _run(args)


async def resume_computer_call(
    args: dict[str, Any], approval: Approval
) -> dict[str, Any]:
    """Run the call the user approved on a review card, for
    ``resume_capability``: under every check a direct call has, once, and
    only while it is still the subject the card asked about."""
    return await _run(args, approval)


async def _run(args: dict[str, Any], approval: Approval | None = None) -> dict:
    call = await _call_of(args)
    if isinstance(call, dict):
        return call
    try:
        catalog = await call.shim.computer.tools(_guard=call.guard)
        # The subject as this computer's tool list reads now. The user's word
        # was for the one that was read then: a word on another, or none at
        # all, lets nothing through.
        acts = acts_on(
            call.tool, call.arguments, tool_spec(catalog, call.tool), call.computer
        )
        if (
            answer := await _answer_unless_allowed(call, acts, args, approval)
        ) is not None:
            return answer
        if approval is not None and not await approval.claim():
            return already_run(call.tool)
        try:
            result = await call.shim.computer.call(
                call.tool,
                call.arguments,
                timeout_seconds=call.timeout,
                approved_arguments=acts.disk_arguments,
                _guard=call.guard,
            )
        finally:
            # Sent to the computer, so the yes is used up whatever came back:
            # a call that timed out may have run.
            if approval is not None:
                await approval.spend()
    except ShimComputerUseError as exc:
        return err(exc.code, str(exc), exc.details)
    return mcp_result(result)


async def _answer_unless_allowed(
    call: _Call, acts: ActsOn, args: dict[str, Any], approval: Approval | None
) -> dict[str, Any] | None:
    """What the call is answered with in place of running, or None when the
    user's word lets it run now."""
    if approval is None and call.asks == "review":
        # Checked before the gate asks where it is on (computer_use_subject).
        if refusal := _too_long_for_a_card(call, acts, args):
            return refusal
    return await answer_unless_allowed(
        call.tool,
        call.asks,
        acts,
        approval,
        ComputerUseReview.of(
            acts,
            computer=call.computer.shown,
            replays=LOCAL_PC_COMPUTER_TOOL,
            tool=call.tool,
            arguments=call.arguments,
            timeout_seconds=call.timeout,
        ),
        details={"tool": call.tool, "arguments": acts.disk_arguments},
    )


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
    acts = acts_on(
        call.tool, call.arguments, tool_spec(catalog, call.tool), call.computer
    )
    if refusal := _too_long_for_a_card(call, acts, args):
        raise CallRefused(refusal)
    return acts.subject


def _too_long_for_a_card(
    call: _Call, acts: ActsOn, args: dict[str, Any]
) -> dict[str, Any] | None:
    """The refusal of a call that reaches the disk and is longer than a card
    shows. The user approves what the card shows, and the call runs whole: a
    script or a list of paths past what a card shows would run its unseen
    tail on that approval. Computer use and the clipboard are asked about as
    abilities, and under the user's word for them no card opens at all, so a
    long text to type is not refused for its length."""
    if not acts.reaches_disk or card_shows_whole(args):
        return None
    return err(
        "TOO_LONG_TO_APPROVE",
        f"`{call.tool}` waits for the user's approval on a card, and this "
        "call is too long for the card to show whole: its arguments run to "
        f"{len(json.dumps(call.arguments)):,} characters, and a card shows "
        f"about {CARD_ARGUMENT_CHARS:,}. Nothing ran. Make it shorter, a "
        "script that does less or fewer files or arguments at a time, and "
        "call again.",
        {"tool": call.tool},
    )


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
    shim, guard, asks = connected
    if tool not in guard.computer_use_tools:
        return err(
            "FEATURE_NOT_SUPPORTED",
            f"`{tool}` isn't offered on this computer. Call "
            f"`{LOCAL_PC_COMPUTER_TOOLS_TOOL}` to see the tools it offers.",
            {"tool": tool},
        )
    return _Call(
        tool=tool,
        arguments=arguments,
        timeout=timeout,
        shim=shim,
        guard=guard,
        asks=asks,
    )


async def _require_computer_use(name: str) -> Connected | dict[str, Any]:
    """The shim, its connection guard and how this chat asks its user, or the
    MCP error to return to a call of the tool *name*.

    The two tools are registered wherever the feature is rolled out to the
    account, so registering them grants nothing. This check says whether
    computer use is on for this chat at all, in the order a turn reads the
    same when it begins (``sdk/service._local_pc_screen_off``): the rollout,
    what the computer offers, and whether the chat can ask the user to
    approve (``computer_use_asking.how_chat_asks``). A call it refuses says
    why computer use is off and what the user does
    (``local_pc_access.off_sentence``). Whether the user allows a call is
    theirs to say, on whichever card this chat asks with.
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
    asks = await how_this_chat_asks()
    if asks == "cannot":
        return _off(name, "APPROVAL_REQUIRED", "cannot_ask", shim)
    return shim, guard, asks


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
