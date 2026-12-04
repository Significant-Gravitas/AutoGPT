"""What a chat's connected computer adds to a capability search.

Screen control is two MCP tools outside ``TOOL_REGISTRY``, registered only on
a turn that has it, so the platform index holds no entry for it: a search for
"screenshot" in a Local PC chat found the cloud browser's screenshot and
nothing about the user's own screen. This source gives it an entry, layered
on per search by ``find_capability``. The entry is there whether screen
control is on or off: off, the search hides it like any tool the turn does
not have, and so learns that the query was about the user's screen.

``bash_exec`` is listed in this chat's words too: the platform index
describes the cloud sandbox, and here it runs on the user's own computer.
"""

from backend.copilot.capabilities.index import CapabilityIndex
from backend.copilot.capabilities.models import (
    CapabilityEntry,
    Implementation,
    clip_purpose,
)
from backend.copilot.local_executor import (
    LOCAL_PC_COMPUTER_TOOL,
    LOCAL_PC_COMPUTER_TOOLS_TOOL,
)

SCREEN_CONTROL_ID = f"tool:{LOCAL_PC_COMPUTER_TOOL}"
_BASH_EXEC_ID = "tool:bash_exec"

_SCREEN_PURPOSE = (
    "See and use the user's own screen: screenshot a window, click, type, "
    f"work its apps. In your tool list: call `{LOCAL_PC_COMPUTER_TOOLS_TOOL}` "
    "first."
)
# Index only: the words a search for the user's screen is made of.
_SCREEN_DESCRIPTION = (
    "Screen control on the user's own computer. Take a screenshot or screen "
    "capture of a window, see and look at what is on the screen or display, "
    "read a window, list open windows, click, type text, press keys, move "
    "the mouse, scroll, open, launch and use desktop apps and programs. "
    f"Call {LOCAL_PC_COMPUTER_TOOLS_TOOL} first for the tools the computer "
    f"offers, then {LOCAL_PC_COMPUTER_TOOL} to call one."
)
_SCREEN_TAGS = [
    "screen",
    "screenshot",
    "capture",
    "desktop",
    "window",
    "display",
    "monitor",
    "gui",
    "app",
    "click",
    "type",
    "keyboard",
    "mouse",
    "computer",
    "pc",
]


def local_pc_entries(
    base: CapabilityIndex, bash_exec_description: str | None
) -> list[CapabilityEntry]:
    """The entries a Local PC chat layers over *base*.

    *bash_exec_description* is the tool's own description on this turn's
    computer, or None when the turn has no commands.
    """
    entries = [_screen_control_entry()]
    bash_exec = base.get(_BASH_EXEC_ID)
    if bash_exec is not None and bash_exec_description:
        # Only what a listing shows: the indexed text also covers the block
        # folded into this entry, which a workflow still runs in the cloud.
        entries.append(
            bash_exec.model_copy(
                update={"purpose": clip_purpose(bash_exec_description)}
            )
        )
    return entries


def _screen_control_entry() -> CapabilityEntry:
    return CapabilityEntry(
        id=SCREEN_CONTROL_ID,
        kind="tool",
        name=LOCAL_PC_COMPUTER_TOOL,
        purpose=_SCREEN_PURPOSE,
        description=_SCREEN_DESCRIPTION,
        tags=_SCREEN_TAGS,
        context="direct",
        implementations=[
            Implementation(
                kind="tool",
                ref=LOCAL_PC_COMPUTER_TOOL,
                name=LOCAL_PC_COMPUTER_TOOL,
                context="direct",
            )
        ],
        argument_names=["tool", "arguments"],
        eager=True,
        leads=True,
    )
