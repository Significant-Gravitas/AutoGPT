"""What a chat's connected computer gives a turn, and what its tools answer
when the answer is "not now".

A Local PC chat works on the user's own computer through the AutoGPT app
running there. Commands and computer use (seeing the screen and working the
mouse and keyboard) can each be off on it. The model is not told so in its
instructions: the tools are in its list either way, and a call to one that is
off comes back with why it is off and how the user turns it on. Every such
sentence is worded here, so the tool gate, the CLI hook, a capability search
and the computer's own refusals say the same thing.

One name for one thing: what a person is told, the switch they are sent to
and what a search finds all say "computer use". The identifiers here say
``screen`` for the same capability.

The platform cannot tell "switched off on that computer" from "could not
start there": the app's hello lists what it offers and nothing about what it
does not. The ``not_offered`` wording covers both.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict

# The two MCP tools that are computer use on a connected computer
# (``sdk/computer_use_tools.py``). Named here so the text about them needs
# nothing from the modules that run them.
LOCAL_PC_COMPUTER_TOOLS_TOOL = "local_pc_computer_tools"
LOCAL_PC_COMPUTER_TOOL = "local_pc_computer"

Capability = Literal["commands", "screen"]
# Why a capability is off, in the order a call checks them:
# ``not_rolled_out``  the platform's rollout flag is off for the account;
# ``not_offered``     the computer's hello does not offer it;
# ``cannot_ask``      computer use runs on the user's approval, and nothing
#                     in this chat can ask for one.
OffReason = Literal["not_rolled_out", "not_offered", "cannot_ask"]

SCREEN_TOOLS = frozenset({LOCAL_PC_COMPUTER_TOOLS_TOOL, LOCAL_PC_COMPUTER_TOOL})
# A Local PC chat never has these: they start and drive a cloud box, which is
# not the computer every other tool in the chat works on.
CLOUD_DESKTOP_TOOLS = frozenset({"start_desktop", "desktop_browser"})
# The name a turn's permissions take each of these by: the SDK's own name for
# the file tool. A turn that hid either name does not have the tool.
_TAKEN_AS = {"grep": "Grep", "glob": "Glob", "read_file": "Read"}

_NAME_MAX_CHARS = 64
# The entry in the Windows app's menu, and the flag that turns each off for a
# computer started from a command line.
_SWITCH: dict[Capability, tuple[str, str]] = {
    "commands": ("Commands", "--disable-shell"),
    "screen": ("Computer use", "--disable-computer-use"),
}
# What the model does with a capability that is off.
_TELL = (
    "Tell the user what is off and how it is turned on, as said here, and "
    "offer no other way around it."
)
# The same, where there is no switch to send the user to.
_TELL_CANNOT_ASK = (
    "Tell the user that computer use needs their approval and that this chat "
    "cannot ask for it, as said here, and offer no other way around it."
)
STAND_IN = (
    "Don't use a cloud tool from this list as a stand-in for the user's computer."
)


class LocalPCAccess(BaseModel):
    """A turn's view of the chat's computer, read once when the turn begins:
    it decides which tools the turn has. Whether a call then runs is checked
    when the call is made."""

    model_config = ConfigDict(frozen=True)

    name: str = ""
    platform: str = ""
    commands: bool = True
    # Why the turn began without computer use; None when it began with it.
    screen_off: OffReason | None = None

    @property
    def computer(self) -> str:
        """How the computer is named in a sentence."""
        name = one_line(self.name)
        return f'"{name}"' if name else "the user's computer"

    @property
    def is_windows(self) -> bool:
        return self.platform.lower() == "windows"

    @property
    def screen_tools(self) -> bool:
        """Whether the turn has the computer use tools: wherever the
        feature is rolled out to the account, whatever the computer offers.
        A call to one that is off says why."""
        return self.screen_off != "not_rolled_out"

    def screen_tools_with(self, hidden: frozenset[str]) -> frozenset[str]:
        """The computer use tools of a turn that hid *hidden*: both wherever
        the feature is rolled out, less any the turn's permissions took away.
        A sentence that says how to use them names only these."""
        return SCREEN_TOOLS - hidden if self.screen_tools else frozenset()

    def hidden_tools(self) -> frozenset[str]:
        """The tools a turn on this computer does not have."""
        hidden = set(CLOUD_DESKTOP_TOOLS)
        if not self.commands or self.is_windows:
            # ``grep`` runs the computer's own grep: it needs commands, and
            # Windows has no grep.
            hidden.add("grep")
        return frozenset(hidden)


def off_sentence(
    capability: Capability, reason: OffReason, access: LocalPCAccess
) -> str:
    """Why *capability* is off on this computer and how the user turns it on."""
    if reason == "not_offered":
        return _not_offered(capability, access)
    if reason == "not_rolled_out":
        return (
            "Computer use is not available for this account yet, and there "
            "is nothing the user can switch on to get it."
        )
    return (
        "Computer use runs only once the user has approved it, and this chat "
        "cannot ask them: approval requests are not available here. Nothing "
        "the user can switch on changes that."
    )


def off_refusal(
    name: str, capability: Capability, reason: OffReason, access: LocalPCAccess
) -> str:
    """What a call to *name*, a tool the turn has, is answered with while
    *capability* is off."""
    tell = _TELL_CANNOT_ASK if reason == "cannot_ask" else _TELL
    return f"`{name}` did not run. {off_sentence(capability, reason, access)} {tell}"


def tool_refusal(
    name: str, access: LocalPCAccess, hidden: frozenset[str]
) -> str | None:
    """What a call to *name* is answered with when this turn's computer is
    what keeps it from the turn. None when it is not: see
    :func:`why_unavailable`. *hidden* is everything the turn hid, so the
    answer names no tool the turn lacks."""
    why = why_unavailable(name, access, hidden)
    return None if why is None else f"`{name}` did not run. {why}"


def why_unavailable(
    name: str, access: LocalPCAccess, hidden: frozenset[str]
) -> str | None:
    """Why this turn's computer does not give *name*. None for a tool the
    computer does not hide, and for ``grep`` where the turn's permissions took
    it as well: nothing the user turns on would then bring it back, so the
    answer is the one a permission gets."""
    if name not in access.hidden_tools():
        return None
    if name in CLOUD_DESKTOP_TOOLS:
        # True whatever else took the tool: it names no switch.
        return _no_cloud_desktop(access, hidden)
    if _TAKEN_AS["grep"] in hidden:
        return None
    # What turning commands on brings back: ``grep`` itself, or on Windows
    # `findstr` through ``bash_exec``, on a turn that has that tool.
    runs_commands = "bash_exec" not in hidden
    if not access.commands and (runs_commands or not access.is_windows):
        off = off_sentence("commands", "not_offered", access)
        instead = _instead_of_grep(hidden, findstr=False)
        return f"{off} Until then, {instead}." if instead else off
    # Windows from here. `findstr` only where commands are on: sent to
    # ``bash_exec`` with them off, the model is told they are off.
    instead = _instead_of_grep(hidden, findstr=access.commands and runs_commands)
    no_grep = "A Windows computer has no grep."
    return f"{no_grep} {instead[0].upper()}{instead[1:]}." if instead else no_grep


def _instead_of_grep(hidden: frozenset[str], *, findstr: bool) -> str:
    """What does the work of ``grep`` on a turn that hid *hidden*, naming
    only tools the turn has. *findstr* says the turn can run that command.
    The computer always offers files, so only a permission takes the two
    file tools."""
    ways: list[str] = []
    if not {"glob", _TAKEN_AS["glob"]} & hidden:
        ways.append("find files with `glob`")
    if not {"read_file", _TAKEN_AS["read_file"]} & hidden:
        ways.append(f"read {'one' if ways else 'a file'} with `read_file`")
    if findstr:
        ways.append("run `findstr` with `bash_exec`")
    if len(ways) == 3:
        return f"{ways[0]}, {ways[1]}, or {ways[2]}"
    return (" or " if findstr else " and ").join(ways)


def called_by_name(name: str, tools: frozenset[str]) -> str:
    """What an id naming a computer use tool is answered with on a turn that
    has it: the two are in the model's own tool list, outside the registry
    ``run_capability`` and ``describe_capability`` reach. *tools* are the
    ones the turn has."""
    by_name = (
        f"`{name}` is in your tool list: call it by name, not through "
        "run_capability or describe_capability."
    )
    how = _how(tools)
    return f"{by_name} {how}" if how else by_name


def search_note(
    withheld: frozenset[str],
    listed_screen: bool,
    access: LocalPCAccess,
    hidden: frozenset[str],
) -> str:
    """What a capability search adds in a Local PC chat: *withheld* are the
    tools the query matched that the computer hides, *listed_screen* says the
    results hold the user's own screen, and *hidden* is everything the turn
    hid. Empty when the query was about neither."""
    parts: list[str] = []
    if withheld & CLOUD_DESKTOP_TOOLS:
        parts.append(_no_cloud_desktop(access, hidden))
    if parts or listed_screen:
        parts.append(STAND_IN)
    return " ".join(parts)


def _no_cloud_desktop(access: LocalPCAccess, hidden: frozenset[str]) -> str:
    name = one_line(access.name)
    here = (
        "This chat works on the user's own computer"
        + (f', "{name}",' if name else ",")
        + " so it has no cloud desktop."
    )
    how = _how(access.screen_tools_with(hidden))
    if not how:
        # Not rolled out to the account, or the turn may not act on the
        # screen: there is nothing to point at.
        return here
    return (
        f"{here} Computer use on that computer is the way to see or use the "
        f"user's screen. {how} If computer use is off, the call says why."
    )


def _how(tools: frozenset[str]) -> str:
    """How a turn that has *tools* uses the screen, naming only those. Empty
    when it has no tool that acts."""
    if LOCAL_PC_COMPUTER_TOOL not in tools:
        return ""
    if LOCAL_PC_COMPUTER_TOOLS_TOOL not in tools:
        return f"Call `{LOCAL_PC_COMPUTER_TOOL}` to see a window or act in it."
    return (
        f"Call `{LOCAL_PC_COMPUTER_TOOLS_TOOL}` first, then "
        f"`{LOCAL_PC_COMPUTER_TOOL}` to see a window or act in it."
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
            "Computer use is",
            "it was",
            "it",
            "Once it is on, the user is asked to approve computer use on "
            "that computer where they have not already, and then it works. "
            "If it was turned on already and computer use is still off here, "
            "it could not start, and nothing here says why.",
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


def one_line(value: str) -> str:
    """*value* as one line that cannot close a quote, a code span or a tag."""
    cleaned = "".join(
        " " if not ch.isprintable() or ch in '"`<>' else ch for ch in value
    )
    return " ".join(cleaned.split())[:_NAME_MAX_CHARS]
