"""What a chat's connected computer allows, and how Otto is told.

A Local PC chat works on the user's own computer through the AutoGPT app
running there. Three things can be done on it: files, commands, and screen
control (seeing the screen and working its apps). Files are always offered;
the other two can be off, each for its own reason.

Every sentence the model reads about one that is off comes from
:func:`off_sentence`: the per-turn ``<connected_computer>`` block, the answer
to a call of a tool the turn does not have, and the note a capability search
adds. So the reason and the way to turn it on are worded once, and a refusal
never says less than the status did.

The platform cannot tell "switched off on that computer" from "could not
start there": the app's hello lists what it offers and nothing about what it
does not. The ``not_offered`` wording covers both.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from backend.copilot.local_executor import (
    LOCAL_PC_COMPUTER_TOOL,
    LOCAL_PC_COMPUTER_TOOLS_TOOL,
)

CONNECTED_COMPUTER_TAG = "connected_computer"

Capability = Literal["commands", "screen"]
# Why a capability is off, in the order a turn checks them:
# ``not_rolled_out``  the platform's rollout flag is off for the account;
# ``not_offered``     the computer's hello does not offer it;
# ``not_approved``    this chat has asked the user and has no answer yet;
# ``declined``        the user answered no in this chat.
OffReason = Literal["not_rolled_out", "not_offered", "not_approved", "declined"]

# The tools that reach each capability of the chat's own computer, and the
# cloud desktop tools a Local PC chat never has.
COMMAND_TOOLS = frozenset({"bash_exec", "grep"})
SCREEN_TOOLS = frozenset({LOCAL_PC_COMPUTER_TOOLS_TOOL, LOCAL_PC_COMPUTER_TOOL})
CLOUD_DESKTOP_TOOLS = frozenset({"start_desktop", "desktop_browser"})
LOCAL_PC_GATED_TOOLS = COMMAND_TOOLS | SCREEN_TOOLS | CLOUD_DESKTOP_TOOLS

_OS_NAMES = {
    "windows": "Windows",
    "darwin": "macOS",
    "linux": "Linux",
    "wsl2": "Linux (WSL2 on Windows)",
}
_NAME_MAX_CHARS = 64
_FOLDER_MAX_CHARS = 1024
# The entry in the Windows app's menu, and the flag that turns each off for a
# computer started from a command line.
_SWITCH: dict[Capability, tuple[str, str]] = {
    "commands": ("Commands", "--disable-shell"),
    "screen": ("Computer use", "--disable-computer-use"),
}


class LocalPCAccess(BaseModel):
    """One turn's view of the chat's computer. ``None`` for a capability
    means it is on."""

    model_config = ConfigDict(frozen=True)

    name: str = ""
    platform: str = ""
    folder: str = ""
    commands_off: OffReason | None = None
    screen_off: OffReason | None = None

    @property
    def computer(self) -> str:
        """How the computer is named in a sentence."""
        name = _one_line(self.name, _NAME_MAX_CHARS)
        return f'"{name}"' if name else "the user's computer"

    @property
    def is_windows(self) -> bool:
        return self.platform.lower() == "windows"

    def off_reason(self, capability: Capability) -> OffReason | None:
        return self.commands_off if capability == "commands" else self.screen_off

    def hidden_tools(self) -> frozenset[str]:
        """The tools a turn on this computer does not have."""
        hidden = set(CLOUD_DESKTOP_TOOLS)
        if self.commands_off is not None:
            hidden |= COMMAND_TOOLS
        elif self.is_windows:
            # ``grep`` runs the computer's own grep, and Windows has none.
            hidden.add("grep")
        if self.screen_off is not None:
            hidden |= SCREEN_TOOLS
        return frozenset(hidden)


def connected_computer_block(access: LocalPCAccess) -> str:
    """The ``<connected_computer>`` block a Local PC turn's message opens with.

    Sent with every turn and stored with none: what is on can change between
    two messages (the user flips a switch on the computer, or answers this
    chat's request), and a stored copy would go on saying what was true then.
    """
    name = _one_line(access.name, _NAME_MAX_CHARS)
    os_name = _OS_NAMES.get(access.platform.lower(), "")
    folder = _one_line(access.folder, _FOLDER_MAX_CHARS)
    lines = [
        "This chat works on the user's own computer"
        + (f', "{name}"' if name else "")
        + (f" ({os_name})" if os_name else "")
        + (f", in the folder `{folder}`." if folder else "."),
        "- Files are on, inside that folder.",
        f"- {_commands_state(access)}",
        f"- {_screen_state(access)}",
    ]
    body = "\n".join(lines)
    return f"<{CONNECTED_COMPUTER_TAG}>\n{body}\n</{CONNECTED_COMPUTER_TAG}>\n\n"


def off_sentence(capability: Capability, access: LocalPCAccess) -> str:
    """Why *capability* is off on this turn's computer and how the user turns
    it on. Empty when it is on."""
    reason = access.off_reason(capability)
    if reason is None:
        return ""
    if reason == "not_offered":
        return _not_offered(capability, access)
    if reason == "not_rolled_out":
        return (
            "Screen control is not available for this account yet, and there "
            "is nothing the user can switch on to get it."
        )
    if reason == "declined":
        return (
            "Screen control is off because the user was asked to allow it for "
            "this chat and said no (closing the request counts as no). This "
            "chat does not ask again; a new chat on that computer does."
        )
    return (
        "Screen control is off until the user allows it for this chat: the "
        "computer offers it, and this chat asks the user, with the request "
        "showing in the chat itself. Once the user allows it, it works from "
        "the user's next message."
    )


def tool_refusal(name: str, access: LocalPCAccess) -> str | None:
    """What a call to *name* is answered with when this turn's computer does
    not give it. None when *name* is not one of this computer's tools, or the
    turn has it."""
    why = why_unavailable(name, access)
    return None if why is None else f"`{name}` did not run. {why}"


def why_unavailable(name: str, access: LocalPCAccess) -> str | None:
    """Why this turn's computer does not give *name* and what turns it on,
    or None as :func:`tool_refusal` returns it."""
    if name not in access.hidden_tools():
        return None
    if name in CLOUD_DESKTOP_TOOLS:
        tell = "" if access.screen_off is None else f" {_TELL}"
        return f"{_no_cloud_desktop(access)} {_screen_state(access)}{tell}"
    if name in SCREEN_TOOLS:
        return f"{off_sentence('screen', access)} {_TELL}"
    if access.commands_off is None:
        return (
            "A Windows computer has no grep. Find files with `glob`, read one "
            "with `read_file`, or run `findstr` with `bash_exec`."
        )
    return f"{off_sentence('commands', access)} {_TELL}"


def called_by_name(name: str) -> str:
    """What an id naming a screen control tool is answered with on a turn
    that has it: the two are in the model's own tool list, outside the
    registry ``run_capability`` and ``describe_capability`` reach."""
    return (
        f"`{name}` is in your tool list: call it by name, not through "
        f"run_capability or describe_capability. {_screen_how()}"
    )


def search_note(names: frozenset[str], access: LocalPCAccess) -> str:
    """What a capability search adds when the query matched tools this turn's
    computer does not give (*names*). Empty when it has nothing to add."""
    parts: list[str] = []
    if names & CLOUD_DESKTOP_TOOLS:
        parts.append(_no_cloud_desktop(access))
    if names & (SCREEN_TOOLS | CLOUD_DESKTOP_TOOLS):
        parts.append(_screen_state(access))
    if names & COMMAND_TOOLS and access.commands_off is not None:
        parts.append(off_sentence("commands", access))
    if not parts:
        return ""
    off = (names & COMMAND_TOOLS and access.commands_off is not None) or (
        names & (SCREEN_TOOLS | CLOUD_DESKTOP_TOOLS) and access.screen_off is not None
    )
    if off:
        parts.append(
            "Don't use a cloud tool from this list as a stand-in for the "
            f"user's computer. {_TELL}"
        )
    return " ".join(parts)


# What the model does with a capability that is off.
_TELL = (
    "Tell the user what is off and how it is turned on, as said here, and "
    "offer no other way around it."
)


def _commands_state(access: LocalPCAccess) -> str:
    if access.commands_off is not None:
        return off_sentence("commands", access)
    shell = "the Windows command shell" if access.is_windows else "its POSIX shell"
    return (
        f"Commands are on: `bash_exec` runs them with {shell}, as the user's "
        "account, and they are not held to that folder."
    )


def _screen_state(access: LocalPCAccess) -> str:
    if access.screen_off is not None:
        return off_sentence("screen", access)
    return f"Screen control is on. {_screen_how()}"


def _screen_how() -> str:
    return (
        f"Call `{LOCAL_PC_COMPUTER_TOOLS_TOOL}` first, then "
        f"`{LOCAL_PC_COMPUTER_TOOL}` to see a window or act in it."
    )


def _no_cloud_desktop(access: LocalPCAccess) -> str:
    name = _one_line(access.name, _NAME_MAX_CHARS)
    return (
        "This chat works on the user's own computer"
        + (f', "{name}",' if name else ",")
        + " so it has no cloud desktop: screen control on that computer is "
        "the way to see or use the user's screen."
    )


def _not_offered(capability: Capability, access: LocalPCAccess) -> str:
    entry, flag = _SWITCH[capability]
    if capability == "commands":
        what, were, them, after = (
            "Commands are",
            "commands were",
            "them",
            "Commands then work from the user's next message. If that is "
            "already done and commands are still off here, they could not "
            "start, and nothing here says why.",
        )
    else:
        what, were, them, after = (
            "Screen control is",
            "it was",
            "it",
            "This chat then asks the user to allow it, and it works from the "
            "message after the user does. If that is already done and screen "
            "control is still off here, it could not start, and nothing here "
            "says why.",
        )
    if access.is_windows:
        switch = (
            f"To turn {them} on, the user chooses AutoGPT's icon by the clock "
            f'on that computer, then "{entry}"; where AutoGPT was started from '
            f"a command line instead, the user starts it again without `{flag}`."
        )
    else:
        switch = (
            f"To turn {them} on, the user starts AutoGPT on that computer "
            f"again without `{flag}`."
        )
    return (
        f"{what} off on {access.computer}: AutoGPT on that computer is not "
        f"offering {them}, which means {were} turned off there or could not "
        f"start. {switch} {after}"
    )


def _one_line(value: str, limit: int) -> str:
    """*value* as one line that cannot close a quote, a code span or a tag."""
    cleaned = "".join(
        " " if not ch.isprintable() or ch in '"`<>' else ch for ch in value
    )
    return " ".join(cleaned.split())[:limit]
