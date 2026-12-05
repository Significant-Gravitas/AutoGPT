"""The per-kind gates that guard capability execution.

``run_capability`` and ``resume_capability`` both run capabilities, so both
answer to the same gates. They live here rather than in either tool so
neither has to reach into the other's privates for them.
"""

from backend.copilot.context import (
    get_current_envelope,
    get_current_hidden_tools,
    get_current_local_pc_access,
    get_current_permissions,
    get_current_sandbox,
    is_local_pc_executor,
    is_unattended_turn,
)
from backend.copilot.local_pc_access import (
    LocalPCAccess,
    called_by_name,
    off_refusal,
    tool_refusal,
    why_unavailable,
)
from backend.copilot.permissions import ALL_TOOL_NAMES, ROUTINE_SELF_ESCALATION_TOOLS

from .models import ErrorResponse


def gate_denied(name: str) -> bool:
    """True when this turn may not use *name* (a tool or a kind gate)."""
    if name in get_current_hidden_tools():
        return True
    envelope = get_current_envelope()
    if envelope is not None and not envelope.permits(name):
        return True
    permissions = get_current_permissions()
    return permissions is not None and name not in permissions.effective_allowed_tools(
        ALL_TOOL_NAMES
    )


def gate_denied_error(
    name: str, session_id: str, *, describing: bool = False
) -> ErrorResponse:
    """The refusal for *name*. A *describing* lookup attempted nothing, so it
    is not told that something did not happen."""
    if describing:
        off_here = local_pc_answer(name, session_id, describing=True)
        if off_here is not None:
            return off_here
        message = (
            f"'{name}' is not available in this session's permissions. "
            "If the task needs it, say so instead of working around it."
        )
    else:
        message = tool_refused_message(name)
    return ErrorResponse(
        message=message, error="tool_disabled", session_id=session_id
    ).from_outside()


def tool_refused_message(name: str) -> str:
    """What the model is told when a turn refuses a call to *name*: from this
    gate, from ``execute_tool``, and from the SDK engine's PreToolUse hook.

    The model reports what it did, and a refusal it reads as a hiccup turns
    into a claim: a routine run refused ``schedule_routine`` and Otto went on
    telling the user the monitoring was running (SECRT-3224). So the message
    says the call did not run, not only that the tool is missing.

    A run nobody is watching is refused anything that schedules more work, so
    it is also told where that work can still be set up: in a chat with the
    user, where the same tool is available.

    A tool the chat's connected computer does not give is answered with why
    (``local_pc_refusal``): "not available in this session" sent Otto telling
    a user to open a chat where desktop access is enabled, which is no such
    thing (SECRT-3953). A tool the turn's own permissions took is not the
    computer's to explain, whatever is off on the computer as well.
    """
    off_here = local_pc_refusal(name)
    if off_here is not None:
        return off_here
    message = (
        f"'{name}' is not available in this session, so the call did not run "
        "and nothing was created or changed. Tell the user it did not happen, "
        "and never say it did. If the task needs it, say so instead of working "
        "around it."
    )
    if name in ROUTINE_SELF_ESCALATION_TOOLS and is_unattended_turn():
        message += (
            " A run nobody is watching, such as a routine's, cannot schedule "
            "more work. Say that it can be set up from a chat with the user, "
            "where it is available."
        )
    return message


def off_on_the_computer(name: str) -> str | None:
    """What a call to *name* is answered with when the turn has the tool and
    the chat's computer does not offer what it needs right now, or None.

    ``bash_exec`` stays in a Local PC chat's tool list whether or not the
    computer offers commands, so the model knows a connected computer can run
    them; this is where a call learns they are off. Read from the connection
    when the call is made, so a switch the user has flipped since counts.
    """
    sandbox = get_current_sandbox()
    if (
        name != "bash_exec"
        or not is_local_pc_executor(sandbox)
        or "shell" in sandbox.capability_set
    ):
        return None
    computer = LocalPCAccess(name=sandbox.display_name, platform=sandbox.platform)
    return off_refusal(name, "commands", "not_offered", computer)


def local_pc_refusal(name: str) -> str | None:
    """The answer to a call of *name* that this turn refused because its
    connected computer does not give the tool, or None: outside a Local PC
    chat, and where something else keeps the tool from the turn.

    Never the answer for ``bash_exec``. The computer leaves it in the tool
    list with commands on or off, so a turn that refuses it does so for its
    permissions, and "turn on Commands" would not help. A call to a tool the
    turn has learns commands are off from ``off_on_the_computer``, which
    ``BaseTool`` asks once the turn's own gates have passed."""
    access = get_current_local_pc_access()
    if access is None:
        return None
    return tool_refusal(name, access, get_current_hidden_tools())


def local_pc_answer(
    capability_id: str, session_id: str, *, describing: bool = False
) -> ErrorResponse | None:
    """The answer to describing or running, by id, a tool of the chat's own
    computer that the registry cannot answer for. None for any other id, and
    outside a Local PC chat.

    One the computer hides gets why, whether or not this deployment has the
    tool at all (a cloud desktop tool without E2B is in no registry). Computer
    use is two tools registered with the model directly, outside the
    registry, and a search lists it (``capabilities/sources/local_pc``): an
    id naming one is told to call it by name.
    """
    access = get_current_local_pc_access()
    if access is None:
        return None
    name = capability_id.strip().removeprefix("tool:")
    turn_hid = get_current_hidden_tools()
    hidden = why_unavailable(name, access, turn_hid)
    if hidden is not None:
        lead = "is not part of this chat" if describing else "did not run"
        return ErrorResponse(
            message=f"`{name}` {lead}. {hidden}",
            error="tool_disabled",
            session_id=session_id,
        ).from_outside()
    # The computer use tools this turn has: one its permissions took away is
    # neither "in your tool list" nor named as the way to use the other.
    tools = access.screen_tools_with(turn_hid)
    if name not in tools:
        return None
    return ErrorResponse(
        message=called_by_name(name, tools),
        error="call_by_name",
        session_id=session_id,
    ).from_outside()
