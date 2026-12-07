"""What a Mac's first run goes on to once the Mac is connected: the things
macOS has to be told before Otto can see the screen and work in its apps,
a row each, and what the app remembers of them.

Plain data and no OS code, as model.py is: tray/macos.py draws a `Step`,
macos_grants.py finds out what macOS allows (`Found`), and walk.py decides
when the window is up.

The words are the ones the product owner approved on 2026-12-06 (the
heading, the paragraph, the first three rows, each row's line, the two
buttons of a row and its two marks, the proof, Not now and Done). What was
not in that approval says so where it stands.

A row keeps one name whatever the Mac. The line under it names the switch
as that Mac's own System Settings shows it (`names_for`), since macOS has
renamed these between versions and will again.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from .model import MAC_STEP_ENTRY, NAME, NOT_NOW


class Need(StrEnum):
    """One thing macOS has to be told, which is one row."""

    # Accessibility: read what is in a window, and move the mouse and type.
    CONTROL = "control"
    # Screen Recording: take a picture of the screen.
    SEE = "see"
    # Files and Folders: the three folders macOS asks about one by one.
    FOLDERS = "folders"
    # Automation: scripts that work through System Events.
    SCRIPTS = "scripts"


class Standing(StrEnum):
    """Where a row stands."""

    # macOS allows it, and it was checked by doing it.
    DONE = "done"
    # macOS has a question of its own that it has not shown yet.
    NOT_ASKED = "not-asked"
    # macOS has no question to show (any more): a switch in System Settings.
    WAITING = "waiting"


# The window while something is left, and once nothing is.
HEADING = "Let Otto use this Mac's screen"
DONE_HEADING = "Otto can use this Mac's screen"
# With how many rows there are, in a word.
TEXT = (
    "This Mac is connected. macOS has {count} things to ask you before Otto can see the "
    f"screen and work in your apps. {NAME} opens the right place for each and checks that "
    "it worked."
)
COUNTS = {1: "one", 2: "two", 3: "three", 4: "four"}

CONTROL_ROW = "Control the mouse and keyboard"
CONTROL_CHECKED = f"Checked: {NAME} read the name of the front window."
SEE_ROW = "See the screen"
# A row whose switch a person turns on in System Settings, by the names
# that Mac's settings have (Names). Approved for the second row; the first
# row's is the same sentence with its own switch (not in that approval:
# the mock showed that row only once it worked).
SWITCH_ON = (
    f"In {{settings}}, switch on {NAME} under {{switch}}. This row changes by itself when "
    "you have."
)
FOLDERS_ROW = "Desktop, Documents and Downloads"
FOLDERS_LINE = "macOS asks once for each. Better now than in the middle of a chat."
# Not in the approval of 2026-12-06: where macOS was told no for one of
# the three. It does not ask twice.
FOLDERS_SWITCH_ON = (
    f"In {{settings}}, switch on Desktop, Documents and Downloads for {NAME} under {{switch}}. "
    "This row changes by itself when you have."
)
# Not in the approval of 2026-12-06, all three: the row for scripts (the
# owner asked for it on 2026-12-07). macOS asks for each app a script controls, and only when a
# script first controls it, so no question can be set off ahead for an app
# nobody has named: the line says so.
SCRIPTS_ROW = "Control System Events"
SCRIPTS_LINE = (
    "Otto's scripts type and click through it. For any other app a script controls, macOS "
    "asks when that first happens."
)
SCRIPTS_SWITCH_ON = (
    f"In {{settings}}, switch on System Events for {NAME} under {{switch}}. This row changes "
    "by itself when you have."
)

OPEN_SETTINGS, ASK_NOW = "Open Settings", "Ask now"
WORKING, ALLOWED = "Working", "Allowed"
DONE = "Done"

PROOF_TITLE = f"This is what {NAME} sees right now"
PROOF_NOTE = "Taken a moment ago and not kept. Otto only looks while he is working for you."

# Not in the approval of 2026-12-06: the menu's entry that brings the window back while something is
# left. The heading's own words, as an entry that opens a window (kept in
# model.py, which makes the menu).
MENU_ENTRY = MAC_STEP_ENTRY
# The macOS the app is built for: the names used where a Mac's version
# could not be read.
BUILT_FOR = (26, 0)


@dataclass(frozen=True)
class Names:
    """What a Mac's own settings call each switch, and themselves."""

    settings: str
    control: str
    see: str
    folders: str
    scripts: str

    def of(self, need: Need) -> str:
        return {
            Need.CONTROL: self.control,
            Need.SEE: self.see,
            Need.FOLDERS: self.folders,
            Need.SCRIPTS: self.scripts,
        }[need]


def names_for(version: tuple[int, int]) -> Names:
    """The names macOS `version` (major, minor) has. Checked on macOS 15 and
    26, where System Settings was opened and read. The two for macOS 27
    are from press coverage of Apple's developer notes, and were checked
    on no Mac."""
    control = "Accessibility"
    if version >= (27, 3):
        control = "System & App Protection Override"
    elif version >= (27, 0):
        control = "Device Control and Data Access"
    return Names(
        settings="System Settings" if version >= (13, 0) else "System Preferences",
        control=control,
        see="Screen & System Audio Recording" if version >= (15, 0) else "Screen Recording",
        folders="Files & Folders" if version >= (15, 0) else "Files and Folders",
        scripts="Automation",
    )


def macos_asks(need: Need, version: tuple[int, int]) -> bool:
    """Whether macOS `version` has a question of its own to show for `need`
    the first time it is asked for. Where it has none, the row opens the
    right place in System Settings from the start.

    From macOS 27, screen recording is reported to have no question
    (Settings only), and from 27.3 the first row's switch to be given by
    picking the app from a list: neither was checked on a Mac."""
    if need is Need.SEE:
        return version < (27, 0)
    if need is Need.CONTROL:
        return version < (27, 3)
    return True


@dataclass(frozen=True)
class Found:
    """What a look found macOS to allow, and whether the first two were
    then checked by doing them: the front window read, a picture of the
    screen taken. For the folders and for scripts, None while macOS has
    not been asked: looking would ask."""

    control: bool = False
    see: bool = False
    folders: bool | None = None
    scripts: bool | None = None
    read_a_window: bool = False
    took_a_picture: bool = False

    def has(self, need: Need) -> bool:
        return {
            Need.CONTROL: self.control,
            Need.SEE: self.see,
            Need.FOLDERS: self.folders is True,
            Need.SCRIPTS: self.scripts is True,
        }[need]

    def lacks(self, need: Need) -> bool:
        """Whether macOS is known not to allow `need`. Of the folders and
        of scripts that is not known while macOS has not answered: after
        an update it has to be asked again, and nothing was taken back."""
        return {
            Need.CONTROL: not self.control,
            Need.SEE: not self.see,
            Need.FOLDERS: self.folders is False,
            Need.SCRIPTS: self.scripts is False,
        }[need]


@dataclass(frozen=True)
class Row:
    need: Need
    name: str
    # Under the name, in smaller letters; "" for none.
    line: str
    # The mark of a row that is done, or "".
    done: str
    # What the row's button says, or "" for a row that has none.
    button: str
    standing: Standing


@dataclass(frozen=True)
class Step:
    """The window, in the order it is read."""

    heading: str
    # The paragraph under the heading; "" once nothing is left.
    text: str
    # Whether the picture of the screen is shown, with its two lines: once
    # nothing is left, where a picture was taken.
    proof: bool
    rows: tuple[Row, ...]
    buttons: tuple[str, ...]
    # Whether Done can be pressed: once every row is done.
    done_enabled: bool

    @property
    def left(self) -> tuple[Need, ...]:
        return tuple(row.need for row in self.rows if row.standing is not Standing.DONE)


def needs(*, commands: bool) -> tuple[Need, ...]:
    """The rows there are, in order. Scripts are commands that Otto runs:
    with commands turned off there is nothing for macOS to be asked."""
    rows = [Need.CONTROL, Need.SEE, Need.FOLDERS]
    if commands:
        rows.append(Need.SCRIPTS)
    return tuple(rows)


def standing(
    need: Need, found: Found, asked: frozenset[Need], version: tuple[int, int]
) -> Standing:
    if found.has(need):
        return Standing.DONE
    if need in (Need.FOLDERS, Need.SCRIPTS):
        answered = found.folders if need is Need.FOLDERS else found.scripts
        # macOS was told no, and does not ask twice.
        return Standing.NOT_ASKED if answered is None else Standing.WAITING
    if need not in asked and macos_asks(need, version):
        return Standing.NOT_ASKED
    return Standing.WAITING


def step(
    found: Found,
    *,
    asked: frozenset[Need] = frozenset(),
    version: tuple[int, int] = (26, 0),
    commands: bool = True,
) -> Step:
    """The window for what a look found. `asked` is what macOS was already
    asked for from here, which it does not ask twice."""
    names = names_for(version)
    shown = needs(commands=commands)
    stand = {need: standing(need, found, asked, version) for need in shown}
    all_done = all(where is Standing.DONE for where in stand.values())
    titles = {
        Need.CONTROL: CONTROL_ROW,
        Need.SEE: SEE_ROW,
        Need.FOLDERS: FOLDERS_ROW,
        Need.SCRIPTS: SCRIPTS_ROW,
    }
    waiting = {
        Need.CONTROL: SWITCH_ON,
        Need.SEE: SWITCH_ON,
        Need.FOLDERS: FOLDERS_SWITCH_ON,
        Need.SCRIPTS: SCRIPTS_SWITCH_ON,
    }
    not_asked = {
        Need.CONTROL: SWITCH_ON,
        Need.SEE: SWITCH_ON,
        Need.FOLDERS: FOLDERS_LINE,
        Need.SCRIPTS: SCRIPTS_LINE,
    }
    rows = []
    for need in shown:
        where = stand[need]
        line, done, button = "", "", ""
        if where is Standing.DONE:
            # Working is said of what was done: the front window read, a
            # picture taken. What macOS allows and could not be checked by
            # doing it (the part that does it did not start) is allowed.
            checked = (need is Need.CONTROL and found.read_a_window) or (
                need is Need.SEE and found.took_a_picture
            )
            done = WORKING if checked else ALLOWED
            if need is Need.CONTROL and checked and not all_done:
                line = CONTROL_CHECKED
        else:
            said = waiting[need] if where is Standing.WAITING else not_asked[need]
            line = said.format(settings=names.settings, switch=names.of(need))
            button = OPEN_SETTINGS if where is Standing.WAITING else ASK_NOW
        rows.append(Row(need, titles[need], line, done, button, where))
    if all_done:
        return Step(DONE_HEADING, "", found.took_a_picture, tuple(rows), (DONE,), True)
    text = TEXT.format(count=COUNTS[len(shown)])
    return Step(HEADING, text, False, tuple(rows), (NOT_NOW, DONE), False)


# ── What the app remembers ───────────────────────────────────────────────────


@dataclass(frozen=True)
class Kept:
    """What the app keeps of the window between its starts."""

    # How the window was last closed by a person: DONE, NOT_NOW, or None
    # while it never was.
    answered: str | None = None
    # The window was up when the app last ended, and no person closed it:
    # macOS quits and reopens an app whose screen recording was switched
    # on, and the window comes back by itself.
    up: bool = False
    # What macOS was asked for from here. It does not ask twice.
    asked: frozenset[Need] = field(default_factory=frozenset)
    # What worked at the last look: one of these that no longer does was
    # taken back.
    had: frozenset[Need] = field(default_factory=frozenset)
    # The program all of the below was kept for, as macOS tells programs
    # apart (packaged.sealed_program): what macOS was asked, and what it
    # answered, was for that program. Another one (an update) starts with
    # neither.
    program: str | None = None
    # What macOS last answered for the folders and for scripts, where it
    # was asked. macOS has no way to say what it allows of the folders
    # without asking a person, so between two starts of the app this is
    # all there is to go by.
    folders: bool | None = None
    scripts: bool | None = None

    def lost(self, found: Found) -> frozenset[Need]:
        """What worked before and is known not to now."""
        return frozenset(need for need in self.had if found.lacks(need))


def read(path: Path) -> Kept:
    """What was kept, or nothing where the file is not there or is no such
    file: the window is then one that was never answered."""
    try:
        held = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return Kept()
    if not isinstance(held, dict):
        return Kept()

    def some(name: str) -> frozenset[Need]:
        listed = held.get(name)
        known = {need.value for need in Need}
        if not isinstance(listed, list):
            return frozenset()
        return frozenset(Need(entry) for entry in listed if entry in known)

    def yes_or_no(name: str) -> bool | None:
        value = held.get(name)
        return value if isinstance(value, bool) else None

    answered = held.get("answered")
    program = held.get("program")
    return Kept(
        answered=answered if answered in (DONE, NOT_NOW) else None,
        up=held.get("up") is True,
        asked=some("asked"),
        had=some("had"),
        program=program if isinstance(program, str) and program else None,
        folders=yes_or_no("folders"),
        scripts=yes_or_no("scripts"),
    )


def written(kept: Kept) -> bytes:
    return json.dumps(
        {
            "answered": kept.answered,
            "up": kept.up,
            "asked": sorted(kept.asked),
            "had": sorted(kept.had),
            "program": kept.program,
            "folders": kept.folders,
            "scripts": kept.scripts,
        },
        sort_keys=True,
    ).encode("utf-8")


def due(
    kept: Kept,
    found: Found | None,
    *,
    computer_use: bool,
    connected: bool,
    wanted: bool = False,
) -> bool:
    """Whether the window comes up now, by itself or because a person chose
    the menu's entry (`wanted`).

    Never with computer use turned off, and never while the Mac is not
    connected: its first sentence says that it is. By itself where it was
    never answered (the first run goes on to it), where the app ended with
    it up (macOS reopened the app), and where something that worked was
    taken back. Not again for what a person left with Not now."""
    if not computer_use or not connected:
        return False
    if wanted or kept.up or kept.answered is None:
        return True
    return found is not None and bool(kept.lost(found))


__all__ = [
    "ALLOWED",
    "ASK_NOW",
    "BUILT_FOR",
    "DONE",
    "DONE_HEADING",
    "HEADING",
    "MENU_ENTRY",
    "OPEN_SETTINGS",
    "PROOF_NOTE",
    "PROOF_TITLE",
    "WORKING",
    "Found",
    "Kept",
    "Names",
    "Need",
    "Row",
    "Standing",
    "Step",
    "due",
    "macos_asks",
    "names_for",
    "needs",
    "read",
    "standing",
    "step",
    "written",
]
