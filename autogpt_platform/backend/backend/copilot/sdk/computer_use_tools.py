"""Otto's computer use on a Local PC: two MCP tools over the shim's cua-driver.

The shim relays cua-driver's own tools (window-targeted, in the background,
accessibility first; autogpt-local-executor ``docs/CUA_DRIVER.md``).
``local_pc_computer_tools`` returns the driver's operating guidance and the
tools this computer offers, with full input schemas for the ones named;
``local_pc_computer`` calls one. Registering each driver tool as its own MCP
tool would put ~40 large schemas in every turn; Otto reads the ones it needs.

Every call re-checks that the chat's organization lets Otto use its members'
screens, that a shim is connected and offers computer use, and how this chat
asks the user about it (``computer_use_asking``). Where approvals are
enforced, ``local_pc_computer`` runs only on the gate's word on what the call
acts on (``computer_use_approval``). Elsewhere it needs the pop-up's yes for
this machine, driver release and tool set, and a call that reaches the disk is
refused, as nobody can approve it. A reconnect in between fails closed.

What each answer shows of the computer is kept for the calls after it
(``computer_use_seen``), so that the gate's judge can be told what they act on
(``computer_use_told``).
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, ConfigDict

from backend.api.features.local_executor.gating import is_computer_use_enabled
from backend.api.features.local_executor.organization import screens_refused_to_otto
from backend.copilot.context import (
    get_current_sandbox,
    get_execution_context,
    is_local_pc_executor,
)
from backend.copilot.gate.mcp_seam import approved_for
from backend.copilot.gate.review import CARD_ARGUMENT_CHARS, card_shows_whole
from backend.copilot.gate.subject import Subject
from backend.copilot.model import ChatSession
from backend.copilot.sdk.computer_use_approval import (
    computer_subject,
    subject_key,
    tool_spec,
    used_approval_arguments,
)
from backend.copilot.sdk.computer_use_asking import (
    answer_unasked,
    computer_of,
    how_it_asks,
    not_what_was_approved,
    place_of,
)
from backend.copilot.sdk.computer_use_policy import (
    LOCAL_PC_COMPUTER_TOOL,
    LOCAL_PC_COMPUTER_TOOLS_TOOL,
    guard_scope,
)
from backend.copilot.sdk.computer_use_results import catalog_view, err, mcp_result, ok
from backend.copilot.sdk.computer_use_seen import (
    as_asked,
    last,
    remember,
    seen_key,
    with_list,
)
from backend.copilot.sdk.computer_use_told import computer_told
from backend.copilot.tools.local_pc_shim import (
    LocalPCShim,
    ShimComputerUseError,
    ShimConnectionGuard,
)

logger = logging.getLogger(__name__)

_TOOL_NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")
_MAX_TIMEOUT_SECONDS = 600


class _Use(BaseModel):
    """Computer use as this chat may call it right now."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    user_id: str
    session: ChatSession
    shim: LocalPCShim
    # The connection it was checked on.
    guard: ShimConnectionGuard
    on_a_card: bool


class _Call(BaseModel):
    """A well-formed call of a driver tool that the computer offers."""

    model_config = ConfigDict(frozen=True)

    tool: str
    arguments: dict[str, Any]
    timeout: int | None
    use: _Use


async def _h_computer_tools(args: dict[str, Any]) -> dict[str, Any]:
    use = await _require_computer_use()
    if isinstance(use, dict):
        return use
    try:
        catalog = await use.shim.computer.tools(_guard=use.guard)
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
    computer, guard = call.use.shim.computer, call.use.guard
    try:
        spec = tool_spec(await computer.tools(_guard=guard), call.tool)
        used = used_approval_arguments(spec, call.arguments)
        refusal = _unapproved(call, used)
        if refusal is not None:
            return refusal
        # A look asks for the driver's list of elements too, which is what names them.
        sent = with_list(spec, call.tool, call.arguments)
        result = await computer.call(
            call.tool,
            sent,
            timeout_seconds=call.timeout,
            approved_arguments=used,
            _guard=guard,
        )
    except ShimComputerUseError as exc:
        return err(exc.code, str(exc), exc.details)
    place = place_of(guard, call.use.session)
    await remember(
        seen_key(call.use.session.session_id, place), call.tool, sent, result
    )
    return mcp_result(as_asked(result, call.arguments, sent))


async def computer_use_subject(args: dict[str, Any]) -> Subject | None:
    """What a ``local_pc_computer`` call acts on, for the gate. A call that
    cannot run is answered before the gate asks anyone about it, one the
    computer's tool list cannot be read for included: only that list says what
    the call acts on, and the handler needs it too."""
    call = await _call_of(args)
    if isinstance(call, dict):
        await answer_unasked(call)
        return None
    use = call.use
    try:
        catalog = await use.shim.computer.tools(_guard=use.guard)
    except ShimComputerUseError as exc:
        await answer_unasked(err(exc.code, str(exc), exc.details))
        return None
    spec = tool_spec(catalog, call.tool)
    # The user approves what the card shows, and the call runs whole: a
    # script or a list of paths past what a card shows would run its unseen
    # tail on that approval.
    if used_approval_arguments(spec, call.arguments) and not card_shows_whole(args):
        await answer_unasked(_too_long(call))
        return None
    computer = await computer_of(use.shim, use.guard, use.session)
    seen = await last(seen_key(use.session.session_id, computer.place))
    told = computer_told(call.tool, call.arguments, seen, computer)
    return computer_subject(call.tool, call.arguments, spec, computer, told)


def _unapproved(call: _Call, used: list[str]) -> dict[str, Any] | None:
    """The MCP error for a call that nothing approved as what it is now, by the
    computer's tool list as it reads now; None for one that may run. That list
    can change while a card waits, as when the app there is updated: a call asked
    about as computer use could come to reach the disk."""
    use = call.use
    place = place_of(use.guard, use.session)
    key = subject_key(call.tool, used, place)
    details = {"tool": call.tool, "arguments": used}
    if not use.on_a_card:
        # The pop-up's yes covers every call but one that reaches the disk.
        if not used or approved_for(key):
            return None
        return err(
            "APPROVAL_REQUIRED",
            f"`{call.tool}` with `{used[0]}` reaches the user's disk, so it runs "
            "only once the user approves that call, and nobody approved this "
            "one: this chat may not be able to ask. Nothing ran. Tell the "
            "user what you wanted to do, or do the task without it.",
            details,
        )
    if approved_for(key):
        return None
    return err("APPROVAL_REQUIRED", not_what_was_approved(call.tool), details)


def _too_long(call: _Call) -> dict[str, Any]:
    return err(
        "TOO_LONG_TO_APPROVE",
        f"`{call.tool}` waits for the user's approval on a card, and this "
        "call is too long for the card to show whole: its arguments "
        f"run to {len(json.dumps(call.arguments)):,} characters, and a card "
        f"shows about {CARD_ARGUMENT_CHARS:,}. Nothing ran. Make it "
        "shorter, a script that does less or fewer files or arguments "
        "at a time, and call again.",
        {"tool": call.tool},
    )


async def _call_of(args: dict[str, Any]) -> _Call | dict[str, Any]:
    """The call *args* make, or the MCP error that answers them."""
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
    use = await _require_computer_use()
    if isinstance(use, dict):
        return use
    if tool not in use.guard.computer_use_tools:
        return err(
            "FEATURE_NOT_SUPPORTED",
            f"`{tool}` isn't offered on this computer. Call "
            f"`{LOCAL_PC_COMPUTER_TOOLS_TOOL}` to see the tools it offers.",
            {"tool": tool},
        )
    return _Call(tool=tool, arguments=arguments, timeout=timeout, use=use)


async def _require_computer_use() -> _Use | dict[str, Any]:
    """Computer use as this chat may call it, or the MCP error to return."""
    user_id, session = get_execution_context()
    # A held call replays here on a later turn, maybe after the flag changed.
    if not user_id or not await is_computer_use_enabled(user_id):
        return err(
            "COMPUTER_USE_DISABLED",
            "Computer control isn't turned on for this account. Skip computer use.",
        )
    if session is not None:
        refused = await screens_refused_to_otto(session.organization_id)
        if refused is not None:
            return err(*refused)
    sandbox = get_current_sandbox()
    shim = sandbox if is_local_pc_executor(sandbox) else None
    if not isinstance(shim, LocalPCShim):
        return err(
            "NO_LOCAL_PC_EXECUTOR",
            "No Local PC executor is connected for this session. Computer use "
            "needs the autogpt-local-executor daemon running on the user's computer.",
        )
    guard = shim.capture_connection_guard()
    scope = guard_scope(guard, shim.capability_set)
    if scope is None:
        return err(
            "CAPABILITY_NOT_GRANTED",
            "The connected Local PC executor doesn't offer computer use: it wasn't "
            "turned on there, or cua-driver couldn't start. Skip computer use for "
            "this turn.",
            {"capabilities": list(shim.capabilities or [])},
        )
    asking = await how_it_asks(user_id, session, scope) if session else None
    if session is None or asking is None or not asking.may_use:
        return err(
            "COMPUTER_USE_CONSENT_REQUIRED",
            "Computer control is not approved for this chat session. Stop and "
            "ask the user to approve Local PC computer use in the AutoGPT UI.",
        )
    if not shim.connection_guard_matches(guard):
        return err(
            "COMPUTER_USE_CONNECTION_CHANGED",
            "The Local PC executor reconnected while computer access was being "
            "checked. Retry after the user reviews the reconnected computer.",
        )
    return _Use(
        user_id=user_id,
        session=session,
        shim=shim,
        guard=guard,
        on_a_card=asking.on_a_card,
    )


LOCAL_PC_COMPUTER_TOOLS: list[
    tuple[str, str, dict[str, Any], Callable[[dict[str, Any]], Any]]
] = [
    (
        LOCAL_PC_COMPUTER_TOOLS_TOOL,
        "Computer use on the user's Local PC, through cua-driver. Returns the "
        "driver's operating guidance (read it before acting: it works window by "
        "window, in the background, by accessibility element), the tools this "
        "computer offers, and the input schemas of the tools you name in `tools`.",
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
        "happened without reading the window's state first.",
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
