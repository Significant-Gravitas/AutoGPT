"""What a connected computer lets AutoGPT do, in a person's words.

A connected computer has computer use and commands on unless a person
turned one off (config.ShimConfig.enable_computer_use, enable_shell). The
two places that say so when the program starts say it in the same words:
the Windows app's first window (tray.model.welcome) and `autogpt-shim
start` in a terminal (cli). Each adds where its own switches are. The
terminal has them as a sentence (can_do) and the window as a list (CAN,
listed), in the lines of the page that approves the sign-in.

Every word here is read by a person: this computer, AutoGPT, Otto. None
names a part of the program.

One name: where a sentence names what lets a chat see the screen and work
the mouse and keyboard, or says that it is on or off, the name is computer
use, as the menu's entry, `status`, the options and what Otto is told all
have it. That is the product owner's decision: a second name for it in
the sentences read as a second thing. A sentence may still say what it
does (SEES_AND_CONTROLS).
"""

from __future__ import annotations

from collections.abc import Sequence

# What each of the two is called in a sentence. The Windows app's menu has
# an entry for each, by the same name (tray.model.COMPUTER_USE, COMMANDS).
COMPUTER_USE = "computer use"
COMMANDS = "commands"

SEES_AND_CONTROLS = "see the screen and control the mouse and keyboard"
# In the folders chosen for each chat. A connection made for one chat alone
# (session_id) is kept to one folder instead, which its caller names.
WORKS_WITH_FILES = "work with files in the folders you choose"
RUNS_COMMANDS = "run commands"

# The same as a list, for a window: the line that leads into it and a line
# for each thing. They are the lines of the page that approves the sign-in
# (ConnectThisComputer.tsx in the platform's frontend, which a test holds
# these to): a person reads the app's first window, chooses Sign in, and
# reads that page next.
CAN = "While Otto is working for you, AutoGPT can:"
SEES_AND_CONTROLS_LINE = "See your screen and control the mouse and keyboard"
WORKS_WITH_FILES_LINE = "Read and change files in the folders you choose"
RUNS_COMMANDS_LINE = "Run commands"


def can_do(*, computer_use: bool, commands: bool, files: str = WORKS_WITH_FILES) -> str:
    """What AutoGPT can do on this computer, and what is turned off."""
    does = [SEES_AND_CONTROLS] if computer_use else []
    does.append(files)
    if commands:
        does.append(RUNS_COMMANDS)
    said = f"While Otto is working for you, AutoGPT can {_listed(does)} on this computer."
    turned_off = [
        name for name, on in ((COMPUTER_USE, computer_use), (COMMANDS, commands)) if not on
    ]
    if turned_off:
        said += f" {_sentence(off(turned_off))}."
    return said


def listed(*, computer_use: bool, commands: bool) -> tuple[str, ...]:
    """What AutoGPT can do on this computer as the lines of a list, under
    CAN: a line for each thing that is on, and none for one that is off."""
    lines = [SEES_AND_CONTROLS_LINE] if computer_use else []
    lines.append(WORKS_WITH_FILES_LINE)
    if commands:
        lines.append(RUNS_COMMANDS_LINE)
    return tuple(lines)


def off(names: Sequence[str]) -> str:
    """That `names` are off, as the words of a sentence: "computer use
    and commands are off"."""
    return f"{' and '.join(names)} {_are(names)} off"


def beyond_the_folders(
    *, computer_use: bool, commands: bool, folders: str = "those folders"
) -> str | None:
    """What a person should know of the two that files are not: neither is
    kept to the folders a chat was given. None with both off."""
    on = [name for name, is_on in ((COMMANDS, commands), (COMPUTER_USE, computer_use)) if is_on]
    if not on:
        return None
    acts = "it acts" if _are(on) == "is" else "they act"
    return (
        f"{_sentence(' and '.join(on))} {_are(on)} not kept to {folders}: "
        f"{acts} with your own permissions."
    )


def to_turn(names: Sequence[str], on: Sequence[bool]) -> str:
    """The start of the sentence that says where a switch is: "To turn
    computer use or commands off". `on` is whether each is on now, which
    decides what there is to turn it."""
    way = "off" if all(on) else "on" if not any(on) else "on or off"
    return f"To turn {' or '.join(names)} {way}"


def _listed(does: Sequence[str]) -> str:
    """`does` as one list. With a comma before its "and" where an entry
    has an "and" of its own, which would otherwise read as the list's."""
    if len(does) == 1:
        return does[0]
    comma = "," if any(" and " in entry for entry in does) else ""
    return f"{', '.join(does[:-1])}{comma} and {does[-1]}"


def _are(names: Sequence[str]) -> str:
    return "is" if list(names) == [COMPUTER_USE] else "are"


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


__all__ = [
    "CAN",
    "COMMANDS",
    "COMPUTER_USE",
    "RUNS_COMMANDS_LINE",
    "SEES_AND_CONTROLS_LINE",
    "WORKS_WITH_FILES_LINE",
    "beyond_the_folders",
    "can_do",
    "listed",
    "off",
    "to_turn",
]
