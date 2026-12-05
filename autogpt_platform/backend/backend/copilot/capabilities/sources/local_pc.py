"""What a chat's connected computer adds to a capability search.

Computer use is two MCP tools outside ``TOOL_REGISTRY``, so the platform
index holds no entry for it: a search for "screenshot" in a Local PC chat
found the cloud browser's screenshot and nothing about the user's own screen.
This source gives it an entry, layered on per search by ``find_capability``
on a turn that has the tool. The entry says nothing of whether computer use
is on: a call does. It is named "computer use", as the switch on the
computer and every sentence about it are, so a search for that name finds it.

``bash_exec`` is listed in this chat's words too: the platform index
describes the cloud sandbox, and here it runs on the user's own computer.
"""

from backend.copilot.capabilities.index import CapabilityIndex
from backend.copilot.capabilities.models import (
    CapabilityEntry,
    Implementation,
    clip_purpose,
)
from backend.copilot.local_pc_access import (
    LOCAL_PC_COMPUTER_TOOL,
    LOCAL_PC_COMPUTER_TOOLS_TOOL,
)

SCREEN_CONTROL_ID = f"tool:{LOCAL_PC_COMPUTER_TOOL}"
_BASH_EXEC_ID = "tool:bash_exec"

_PURPOSE = (
    "Computer use on the user's own computer: see the screen, click, type. May "
    "be off: a call says why. In your tool list."
)
_CATALOG_FIRST = f" Call `{LOCAL_PC_COMPUTER_TOOLS_TOOL}` first."
# Index only: the words a search for the user's screen is made of.
_DESCRIPTION = (
    "Computer use on the user's own computer: see the screen and control the "
    "mouse and keyboard. Take a screenshot or screen capture of a window, see "
    "and look at what is on the screen or display, read a window, list open "
    "windows, click, type text, press keys, move the mouse, scroll, open, "
    "launch and use desktop apps and programs."
)
_TAGS = [
    "computer",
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
    "pc",
]


def local_pc_entries(
    base: CapabilityIndex,
    bash_exec_description: str | None,
    *,
    screen_tools: frozenset[str],
) -> list[CapabilityEntry]:
    """The entries a Local PC chat layers over *base*.

    *bash_exec_description* is the tool's own description on this turn's
    computer. *screen_tools* are the computer use tools the turn has: the
    entry is for the one that acts, and names the other only where the turn
    has it too.
    """
    entries = (
        [_computer_use_entry(screen_tools)]
        if LOCAL_PC_COMPUTER_TOOL in screen_tools
        else []
    )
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


def _computer_use_entry(screen_tools: frozenset[str]) -> CapabilityEntry:
    catalog_first = LOCAL_PC_COMPUTER_TOOLS_TOOL in screen_tools
    return CapabilityEntry(
        id=SCREEN_CONTROL_ID,
        kind="tool",
        name=LOCAL_PC_COMPUTER_TOOL,
        purpose=_PURPOSE + (_CATALOG_FIRST if catalog_first else ""),
        description=_DESCRIPTION,
        tags=_TAGS,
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
