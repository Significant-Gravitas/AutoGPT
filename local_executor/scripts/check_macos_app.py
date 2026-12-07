#!/usr/bin/env python3
"""Prove the Mac's app that scripts/build_standalone.py made, on a Mac.

    python scripts/check_macos_app.py dist/AutoGPT-macos-arm64.zip --pictures pictures

It unpacks the file with `ditto`, as a person's Mac does, and looks at the
app as it is: what its Info.plist says, its two programs, its signature
and the driver's, the licences. It runs the `autogpt-shim` inside the app
as scripts/check_standalone.py runs the folder's, since the app holds the
same build laid out another way.

Then it opens the app, on this Mac's own desktop, and reads it as a person
without a mouse does: through macOS's accessibility, which is what
VoiceOver reads. The first start's window, its sentences and its buttons;
the icon in the menu bar and what it says of itself; the menu, each row
with its tick. It presses Not now, chooses Start at login in the menu and
sees the account's entry go, quits the app from the outside, and starts it
again to see that the window comes once.

The app is opened from three places, since where it is decides what its
first start does: the account's own Applications folder, where start at
login is turned on with nobody asked; the folder it was unpacked to, where
it is not; and a path such as macOS makes up for a copy it was not told to
trust, where it can't be, the window says to move the app, and the first
start is had again at the next start. And beside an entry of the
terminal's service that the app can't read: both switches are off then,
the app says why once, and what is chosen in the menu afterwards stands.
Where that service's own connection has the Mac (the check stands in for
its daemon), the first window lists what that connection has, and the app
says nothing of switches being off until its own connection is the one
that runs. And beside an entry under the label that service had before,
which the app must hold for as well and leave where it is.

Each of those is also a picture, taken with `screencapture` into
--pictures: nobody is at this Mac, and the pictures are what a person
looks at afterwards.

The app is started for a platform nothing answers at, with a home folder
and a folder of its own in a scratch folder, with keyring's backend that
keeps nothing and with a stand-in for `launchctl` first on PATH: this
account's keychain, its LaunchAgents and its services are not touched.

The last pictures need a connection, which a build machine can't have. For
those the check stands in for the app's own `autogpt-shim`, in a copy of
the app: a small program that stays, while the check writes what a
connection says of itself (STAND_IN). tests/test_tray_macos.py holds what
it writes to what the app reads.

The window that says what macOS has to allow needs a person besides: the
questions are macOS's own, and nothing on a build machine answers one. So
there the stand-in also answers the app's looks at what macOS allows, with
what the check says macOS allows at that moment (STAND_IN_THAT_LOOKS,
check_the_step). The window, its buttons, System Settings opening on a
row's page, the picture and the app coming back after it was ended are
the app's own. One pass asks macOS for real and starts the real driver
(check_the_step_for_real), and a last start is the app's as after an
update, where it must ask macOS nothing by itself
(check_the_step_after_an_update).

macOS only, on Apple silicon.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from build_standalone import (
    APP_DRIVER_FOLDER,
    APP_FILES,
    APP_IMPORTS,
    DRIVER,
    MAC_APP,
    MAC_APP_PROGRAM,
    MAC_BUNDLE_ID,
    NAME,
    RELEASE_FILE,
    RELEASE_TAG,
    STANDALONE,
    app_archive_name,
    app_version,
)
from check_standalone import (
    DRIVER_MAKER_APPLE_TEAM,
    NO_PLATFORM,
    check_report,
    driver_version,
    expect,
    failures,
    hostile_environment,
    pyproject_version,
    read_json,
    run,
    says,
    sha256,
    until,
)

# The file a person downloads. The folder build's archive is 33 MB, and
# this holds the same and a second program.
MAX_MEGABYTES = 64.0
TARGET = "macos-arm64"
ARCH = "arm64"

# What the app says at its first start, signed out, with nothing turned
# off (model.welcome in the Mac's manner; a test holds these to it).
FIRST_WINDOW = [
    "AutoGPT is on this Mac",
    "Sign in to connect it to your AutoGPT account.",
    "While Otto is working for you, AutoGPT can:",
    "See your screen and control the mouse and keyboard",
    "Read and change files in the folders you choose",
    "Run commands",
    "To turn Computer use or Commands off, choose AutoGPT's icon in the menu bar.",
    "AutoGPT now starts when you log in to this Mac. To turn that off, choose AutoGPT's "
    "icon in the menu bar, then Start at login.",
]
FIRST_BUTTONS = ["Sign in", "Not now"]
# The same window where the app is not kept in an Applications folder:
# start at login is not turned on there, and nothing is said of it.
FIRST_WINDOW_ELSEWHERE = FIRST_WINDOW[:-1]
# And where macOS runs the app from a path of its own making: why start at
# login can't be set there, with what to do (CANT_FROM_HERE in
# autogpt_local_executor/tray/macos.py). The menu's entry says the same.
MOVE_IT = (
    "AutoGPT can't start at login from where it is now. Move AutoGPT to the Applications "
    "folder and open it from there."
)
FIRST_WINDOW_MOVED_ASIDE = [*FIRST_WINDOW_ELSEWHERE, MOVE_IT]
# A folder of the kind macOS makes up for such a copy.
MOVED_ASIDE = Path("AppTranslocation", "0B5D7B1C", "d")
# Beside an entry of the terminal's service that the app can't read: what
# the app says in an alert at a later start, and in its first window,
# which then lists files alone.
NOT_READ = (
    "AutoGPT couldn't read the settings it was set up with in a terminal, so computer use "
    "and commands are off."
)
NOT_READ_SAID = (
    f"{NOT_READ} To turn computer use or commands on, choose its icon, then Computer use or "
    "Commands."
)
FIRST_WINDOW_BESIDE = [
    *FIRST_WINDOW[:3],
    FIRST_WINDOW[4],
    f"{NOT_READ} To turn Computer use or Commands on, choose AutoGPT's icon in the menu bar.",
    FIRST_WINDOW[-1],
]
# And where the terminal's service's own connection has the Mac, signed in,
# with computer use and commands on: the window lists what that connection
# has, says nothing of the switches (the menu can't change them there), and
# has the one button of a Mac that is signed in.
FIRST_WINDOW_BESIDE_A_CONNECTION = [
    FIRST_WINDOW[0],
    "This Mac is signed in to AutoGPT.",
    *FIRST_WINDOW[2:6],
    FIRST_WINDOW[-1],
]
SIGNED_IN_BUTTONS = ["OK"]
# The terminal's service's entry in an account (install.macos_launchagent_path).
SERVICE_AGENT = Path("Library", "LaunchAgents", "co.agpt.shim.plist")


def earlier_label() -> str:
    """The label the terminal's service had before this one, read from the
    one line that spells it (FORMER_LAUNCHD_LABEL in
    autogpt_local_executor/install.py): `uninstall` still removes a service
    left under it, and so the app has to know of one."""
    source = Path(__file__).resolve().parent.parent / "autogpt_local_executor" / "install.py"
    found = re.search(
        r'^FORMER_LAUNCHD_LABEL = "([^"]+)"$', source.read_text(encoding="utf-8"), re.MULTILINE
    )
    if found is None:
        raise SystemExit(f"{source} does not say what the service's earlier label was")
    return found[1]


# The menu for a Mac that isn't signed in, and for one that is connected.
SIGNED_OUT_MENU = [
    "Not signed in.",
    "Computer use",
    "Commands",
    "Start at login",
    "Pause",
    "Sign in…",
    "Open logs",
    "Quit AutoGPT",
]
# The connection's own word for computer use that is on and can't work
# (a key of local_state.NO_COMPUTER_USE, which a test holds this to): the
# menu then says why, in a sentence under its state. The sentence is the
# app's to say and is read from the app, never written here.
PROBLEM = "not_starting"
# What the app says, in an alert of macOS's own, where a setting keeps it
# from starting (local_state.WHY, which a test holds this to), and what it
# then ends with.
CANT_START = "A setting or a missing part keeps AutoGPT from starting. The logs say which."
CANT_START_EXIT = 78
CONNECTED_MENU = [
    "Computer use",
    "Commands",
    "Start at login",
    "Pause",
    "Sign out",
    "Open logs",
    "Quit AutoGPT",
]
# The account's entry that starts the app at login (LOGIN_LABEL in
# autogpt_local_executor/tray/macos.py).
LOGIN_AGENT = Path("Library", "LaunchAgents", f"{MAC_BUNDLE_ID}.plist")

# What stands in for the app's own `autogpt-shim` for the pictures of a
# connection. Started as the app starts its daemon, it stays, says which
# process it is, and stops when it is asked as a daemon is: by its
# process's number in the `stop` file of a state folder. Any other command
# (the app runs `auth` and `revoke` for a sign-in) ends at once.
STAND_IN = """#!/bin/sh
case " $* " in
  *" start "*) ;;
  *) exit 0 ;;
esac
echo "$$" > "$AUTOGPT_CHECK_STAND_IN"
while :; do
  for asked in "$AUTOGPT_SHIM_FALLBACK_DIR"/state/*/stop; do
    if [ -f "$asked" ] && [ "$(cat "$asked")" = "$$" ]; then
      rm -f "$asked"
      exit 0
    fi
  done
  sleep 0.2
done
"""
# The same, for the window that says what macOS has to allow. The app asks
# macOS by running its own `autogpt-shim` for one look (macos_grants.py),
# so this stand-in answers those too: with what the check has put in a
# file named after the look, in the folder AUTOGPT_CHECK_LOOKS, and it
# writes down each look it was asked for. Where the check has put the
# app's real program beside it, a look goes to that instead: macOS is
# asked for real, and the driver is started for real.
STAND_IN_THAT_LOOKS = """#!/bin/sh
if [ "$1" = "--packaged-helper" ] && [ "$2" = "macos-look" ]; then
  echo "$3 $4" >> "$AUTOGPT_CHECK_LOOKS/asked"
  if [ -x "$0.real" ] && [ -f "$AUTOGPT_CHECK_LOOKS/for-real" ]; then
    exec "$0.real" "$@"
  fi
  if [ -f "$AUTOGPT_CHECK_LOOKS/$3" ]; then
    cat "$AUTOGPT_CHECK_LOOKS/$3"
    exit 0
  fi
  exit 1
fi
case " $* " in
  *" auth "*)
    # A sign-in is in the browser for as long as the check says so.
    while [ -f "$AUTOGPT_CHECK_LOOKS/signing-in" ]; do sleep 0.2; done
    exit 0 ;;
esac
""" + STAND_IN.split("\n", 1)[1]
# The version of the file a daemon says where it stands in (STATE_VERSION
# in autogpt_local_executor/local_state.py).
STATE_VERSION = 1
# The window that says what macOS has to allow, as the product owner
# approved it (autogpt_local_executor/tray/step.py has the words, and
# tests/test_tray_macos.py holds these to them).
STEP_HEADING = "Let Otto use this Mac's screen"
STEP_DONE_HEADING = "Otto can use this Mac's screen"
STEP_TEXT = (
    "This Mac is connected. macOS has four things to ask you before Otto can see the "
    "screen and work in your apps. AutoGPT opens the right place for each and checks that "
    "it worked."
)
STEP_ROWS = [
    "Control the mouse and keyboard",
    "See the screen",
    "Desktop, Documents and Downloads",
    "Control System Events",
]
STEP_CHECKED = "Checked: AutoGPT read the name of the front window."
STEP_PROOF = [
    "This is what AutoGPT sees right now",
    "Taken a moment ago and not kept. Otto only looks while he is working for you.",
]
STEP_BUTTONS = ["Not now", "Done"]
STEP_ENTRY = "Let Otto use this Mac's screen…"
STEP_LOST = "macOS no longer allows something Otto needs."
SIGNING_IN = "Finish signing in in your browser."
# System Settings' own name for each page a row opens, as its window has
# it on macOS 15 and 26.
SETTINGS_PAGES = {
    "control": "Accessibility",
    "scripts": "Automation",
}


def connection(pid: int, now: float, **more: Any) -> dict[str, Any]:
    """What a daemon that is connected writes of itself, as the stand-in's:
    signed in, computer use and commands on, nothing under way."""
    said: dict[str, Any] = {
        "v": STATE_VERSION,
        "pid": pid,
        "run": "the-checks-stand-in",
        "written_at": now,
        "busy": False,
        "phase": "connected",
        "since": now - 600,
        "why": None,
        "signed_in": True,
        "computer_use": True,
        "commands": True,
        "last_work_at": None,
    }
    said.update(more)
    return said


# ── What macOS's accessibility says ──────────────────────────────────────────

_PROCESS = "(first application process whose unix id is {pid})"
# A script answers with rows of fields. A row may hold a sentence, with
# commas of its own, or text of several lines (a tooltip, a long row of the
# menu), so rows and fields are parted by two characters no text has.
ROW, FIELD = "\x1e", "\x1f"
_BEGIN = (
    'tell application "System Events" to tell '
    + _PROCESS
    + """
    set f to (character id 31)
    set answers to {{}}
"""
)
_END = """
    set AppleScript's text item delimiters to (character id 30)
    return answers as text
end tell
"""
_ICONS = (
    _BEGIN
    + """
    set b to 0
    repeat with bar in menu bars
        set b to b + 1
        set i to 0
        repeat with entry in menu bar items of bar
            set i to i + 1
            set n to ""
            try
                set n to (name of entry) as text
            end try
            set d to ""
            try
                set d to (description of entry) as text
            end try
            set h to ""
            try
                set h to (help of entry) as text
            end try
            set p to {{0, 0}}
            try
                set p to position of entry
            end try
            set s to {{0, 0}}
            try
                set s to size of entry
            end try
            set whereAt to (item 1 of p as text) & f & (item 2 of p as text)
            set howBig to (item 1 of s as text) & f & (item 2 of s as text)
            set end of answers to (b as text) & f & (i as text) & f & n & f & d & f & whereAt & f & howBig & f & h
        end repeat
    end repeat
"""
    + _END
)
_MENU = (
    _BEGIN
    + """
    repeat with entry in menu items of menu 1 of menu bar item {item} of menu bar {bar}
        set n to ""
        try
            set n to (name of entry) as text
        end try
        set e to ""
        try
            set e to (enabled of entry) as text
        end try
        set m to ""
        try
            set m to (value of attribute "AXMenuItemMarkChar" of entry) as text
        end try
        set end of answers to n & f & e & f & m
    end repeat
"""
    + _END
)
_WINDOW = (
    _BEGIN
    + """
    set w to window 1
    set p to position of w
    set s to size of w
    set whereAt to (item 1 of p as text) & "," & (item 2 of p as text)
    set howBig to (item 1 of s as text) & "," & (item 2 of s as text)
    set end of answers to "window" & f & ((name of w) as text) & f & whereAt & "," & howBig
    -- Taken as a list first: a part asked for by its place in "entire
    -- contents" is one System Events can't find again.
    set everything to entire contents of w
    repeat with i from 1 to (count of everything)
        set piece to item i of everything
        set r to ""
        try
            set r to (role of piece) as text
        end try
        set n to ""
        try
            set n to (name of piece) as text
        end try
        set v to ""
        try
            set v to (value of piece) as text
        end try
        set d to ""
        try
            set d to (description of piece) as text
        end try
        set end of answers to r & f & n & f & v & f & d
    end repeat
"""
    + _END
)
_OPEN_MENU = (
    'tell application "System Events" to tell '
    + _PROCESS
    + " to click menu bar item {item} of menu bar {bar}"
)
_CHOOSE = (
    'tell application "System Events" to tell '
    + _PROCESS
    + ' to click menu item "{entry}" of menu 1 of menu bar item {item} of menu bar {bar}'
)
_PRESS = (
    'tell application "System Events" to tell '
    + _PROCESS
    + ' to click (first button of window 1 whose name is "{button}")'
)
# A row's button, by what VoiceOver says of it: what it does, and for
# which row. Two rows can have a button of the same name, and a button
# asked for by its name is the first of that name.
_PRESS_SAID = (
    'tell application "System Events" to tell '
    + _PROCESS
    + ' to click (first button of window 1 whose description is "{said}")'
)
# What VoiceOver says of each button of the window, in order: asked of
# them all at once, which is by their places. (One at a time, out of
# "entire contents", a button is asked for by its name, and every button
# of one name answers as the first.)
_BUTTONS_SAID = (
    'tell application "System Events" to tell '
    + _PROCESS
    + """
    set said to description of every button of window 1
    set AppleScript's text item delimiters to (character id 30)
    return said as text
end tell
"""
)
# The name of System Settings' window, which is the page it is on.
_SETTINGS_PAGE = (
    'tell application "System Events" to tell process "System Settings" '
    "to return name of window 1"
)
_QUIT_SETTINGS = 'tell application "System Settings" to quit'
# What a process has of windows and other things, where one that was
# looked for is not found.
_HAS = (
    'tell application "System Events" to tell '
    + _PROCESS
    + " to return {{count of windows, role of UI elements, subrole of UI elements, frontmost}}"
)
# How a menu that is open is closed with nothing chosen: by the menu's own
# way out, and, where that did nothing, by the Escape key.
_CANCEL = (
    'tell application "System Events" to tell '
    + _PROCESS
    + ' to perform action "AXCancel" of menu 1 of menu bar item {item} of menu bar {bar}'
)
_ESCAPE = 'tell application "System Events" to key code 53'


def osascript(script: str, *, seconds: float = 60) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["/usr/bin/osascript", "-e", script],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=seconds,
        )
    except subprocess.TimeoutExpired as exc:
        return subprocess.CompletedProcess(exc.cmd, 124, "", f"no answer in {seconds:g} s")


def rows(answer: subprocess.CompletedProcess[str]) -> list[list[str]]:
    """A script's answer as rows of fields. AppleScript writes a value
    that isn't there as the words `missing value`, and osascript ends
    what it prints with a new line."""
    if answer.returncode != 0:
        return []
    printed = answer.stdout[:-1] if answer.stdout.endswith("\n") else answer.stdout
    # A row with nothing in any field is left out. (Python counts the two
    # separators as blanks, so `strip` leaves nothing of such a row.)
    return [
        ["" if field == "missing value" else field for field in row.split(FIELD)]
        for row in printed.split(ROW)
        if row.strip()
    ]


def ticked(mark: str) -> bool:
    """Whether a menu's row has a tick, by the mark macOS says it has."""
    return bool(mark.strip())


class App:
    """The app as the check starts it, and what it is asked."""

    def __init__(
        self,
        app: Path,
        scratch: Path,
        at_home: dict[str, str],
        work: Path,
        *,
        own: Path | None = None,
    ) -> None:
        self.app, self.scratch, self.work = app, scratch, work
        self.program = app / "Contents" / "MacOS" / MAC_APP_PROGRAM
        # The folder the app keeps as its own: one for an account, so a
        # start that is to be an account's first is given another.
        self.own = own if own is not None else scratch / "own"
        self.home = Path(at_home["HOME"])
        self.stand_in = scratch / "stand-in.pid"
        self.env = dict(
            at_home,
            AUTOGPT_SHIM_FALLBACK_DIR=str(self.own),
            PYTHON_KEYRING_BACKEND="keyring.backends.null.Keyring",
            AUTOGPT_CHECK_STAND_IN=str(self.stand_in),
        )
        self.arguments = ["--platform-url", NO_PLATFORM]
        self.says = self.own / "tray" / "status.json"
        self.running: subprocess.Popen[bytes] | None = None
        # Which of the menu bar's items is the app's, as macOS counts them.
        self.bar, self.item = 0, 0

    def new_audit_log(self) -> None:
        """Take the daemon's audit log away, so that the next daemon starts
        a new one: the check's keyring keeps nothing, the audit log's key
        among it, and a daemon that finds a log it has no key for says
        that a setting keeps it from starting."""
        for log in [*self.home.rglob("audit.log*"), *self.own.rglob("audit.log*")]:
            log.unlink(missing_ok=True)

    def start(self) -> subprocess.Popen[bytes]:
        self.new_audit_log()
        self.running = subprocess.Popen(
            [str(self.program), *self.arguments],
            env=self.env,
            cwd=self.work,
            stdin=subprocess.DEVNULL,
        )
        return self.running

    def said(self) -> dict[str, Any]:
        return read_json(self.says)

    def menu_said(self) -> list[str]:
        return [str(row.get("label")) for row in self.said().get("menu", [])]

    def row_said(self, label: str) -> tuple[Any, Any]:
        """Whether the menu's entry `label` is ticked and can be chosen."""
        for row in self.said().get("menu", []):
            if row.get("label") == label:
                return row.get("checked"), row.get("enabled")
        return None, None

    def rows_settle(
        self, expected: dict[str, tuple[Any, Any]], seconds: float = 30
    ) -> dict[str, tuple[Any, Any]]:
        """Wait until the menu's entries are ticked and can be chosen as
        `expected` says, and give what they then are. An entry can't be
        chosen while the app is still starting, and the app says that it
        is done with that a moment after its connection has had its say:
        one look right then is a look at a menu that is about to change."""

        def read() -> dict[str, tuple[Any, Any]]:
            return {label: self.row_said(label) for label in expected}

        until(lambda: read() == expected, seconds)
        return read()

    def connection_said(self, *, since: float) -> dict[str, Any] | None:
        """The last word of the connection the app started, where it has
        ended since `since`: what it ran with among it. A start has said
        whatever it had to say by then: the app says it as it starts its
        connection, and the connection takes a while to end."""
        for said in (read_json(path) for path in (self.own / "state").glob("*/status.json")):
            written = said.get("written_at")
            ended = said.get("phase") == "stopped"
            if ended and isinstance(written, (int, float)) and written >= since:
                return said
        return None

    def connection_ran_with(self, *, since: float) -> tuple[Any, Any]:
        """Whether that connection ran with computer use, and with
        commands, once it has said so."""
        until(lambda: self.connection_said(since=since) is not None, 60)
        said = self.connection_said(since=since) or {}
        return said.get("computer_use"), said.get("commands")

    def settles(self, on: str, seconds: float = 120) -> bool:
        """Wait until the app's state line is `on`."""
        return until(lambda: str(self.said().get("tooltip")) == f"AutoGPT\n{on}", seconds)

    def quit(self) -> tuple[int | None, int | None]:
        """Ask the app that runs to quit, as `--quit` does: what the asking
        and the app each ended with."""
        asked = subprocess.Popen(
            [str(self.program), "--quit"], env=self.env, cwd=self.work, stdin=subprocess.DEVNULL
        )
        try:
            answered: int | None = asked.wait(90)
        except subprocess.TimeoutExpired:
            asked.kill()
            answered = None
        ended: int | None = None
        if self.running is not None:
            try:
                ended = self.running.wait(60)
            except subprocess.TimeoutExpired:
                ended = None
        return answered, ended

    def end(self) -> None:
        if self.running is not None and self.running.poll() is None:
            self.running.kill()
            self.running.wait()

    def left_running(self) -> list[str]:
        """The programs still running from the app's folder."""
        listed = subprocess.run(
            ["/bin/ps", "-axo", "pid=,command="], capture_output=True, text=True, check=False
        )
        return [line.strip() for line in listed.stdout.splitlines() if str(self.app) in line]

    # ── Read as VoiceOver reads ──────────────────────────────────────────

    def pid(self) -> int:
        return self.running.pid if self.running is not None else 0

    def icons(self) -> list[list[str]]:
        return rows(osascript(_ICONS.format(pid=self.pid())))

    def find_icon(self) -> list[str] | None:
        """The app's own item in the menu bar: the one that says AutoGPT."""
        for found in self.icons():
            # By what the app has VoiceOver say of it: its name and its
            # state, which no other item of its menu bar says.
            if len(found) >= 9 and any(said.startswith("AutoGPT: ") for said in found[2:4]):
                self.bar, self.item = int(found[0]), int(found[1])
                return found
        return None

    def window(self) -> list[list[str]]:
        return rows(osascript(_WINDOW.format(pid=self.pid())))

    def press(self, button: str) -> subprocess.CompletedProcess[str]:
        return osascript(_PRESS.format(pid=self.pid(), button=button))

    def press_said(self, said: str) -> subprocess.CompletedProcess[str]:
        """Press the button VoiceOver says `said` of."""
        return osascript(_PRESS_SAID.format(pid=self.pid(), said=said))

    def buttons_said(self) -> list[str]:
        """What VoiceOver says of each button of the window, in order."""
        answer = osascript(_BUTTONS_SAID.format(pid=self.pid()))
        if answer.returncode != 0:
            return []
        return answer.stdout.rstrip("\n").split(ROW)

    def step_said(self) -> dict[str, Any]:
        """What the window for what macOS has to allow holds, as the app
        says it: nothing while it is not up."""
        held = self.said().get("step")
        return held if isinstance(held, dict) else {}

    def step_rows(self) -> dict[str, dict[str, Any]]:
        return {str(row.get("need")): row for row in self.step_said().get("rows", [])}

    def open_menu(self) -> subprocess.Popen[bytes]:
        """Open the app's menu, and give it a moment to be drawn. The
        click may answer only once the menu has closed, so it is not
        waited for: whoever opened it closes it (close_menu), or chooses
        from it."""
        script = _OPEN_MENU.format(pid=self.pid(), bar=self.bar, item=self.item)
        opened = subprocess.Popen(
            ["/usr/bin/osascript", "-e", script],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(2.5)
        return opened

    def read_menu(self, what: str) -> list[list[str]]:
        """The open menu's rows as VoiceOver reads them, said in the log."""
        read = self.menu()
        for line in read:
            print(f"note  {what}: " + " | ".join(line), flush=True)
        return read

    def menu(self) -> list[list[str]]:
        return rows(osascript(_MENU.format(pid=self.pid(), bar=self.bar, item=self.item)))

    def choose(self, entry: str) -> subprocess.CompletedProcess[str]:
        return osascript(_CHOOSE.format(pid=self.pid(), bar=self.bar, item=self.item, entry=entry))

    def choose_in_the_menu(
        self, entry: str, opened: subprocess.Popen[bytes]
    ) -> subprocess.CompletedProcess[str]:
        """Choose `entry` in the menu that `opened` opened, as a person
        chooses it, which closes the menu."""
        chosen = self.choose(entry)
        try:
            opened.wait(20)
        except subprocess.TimeoutExpired:
            opened.kill()
            opened.wait()
        return chosen

    def close_menu(self, opened: subprocess.Popen[bytes]) -> None:
        """Close the menu with nothing chosen: by the menu's own way out,
        which is what VoiceOver's Escape is, and by the key as well, for a
        menu the first did not close. Then a moment, for the menu to be
        gone from the screen before anything else is asked of it.

        Whether it closed is not asked here: nothing outside the app says
        so for sure. The next menu that is read says it: one that never
        closed is not made again, and holds the rows from before."""
        cancelled = osascript(
            _CANCEL.format(pid=self.pid(), bar=self.bar, item=self.item), seconds=20
        )
        if cancelled.returncode != 0:
            print(f"note  the menu's own way out: {cancelled.stderr.strip()!r}", flush=True)
            osascript(_ESCAPE, seconds=20)
        try:
            opened.wait(10)
        except subprocess.TimeoutExpired:
            opened.kill()
            opened.wait()
        time.sleep(1.5)


# ── Pictures ─────────────────────────────────────────────────────────────────


# What the folder of pictures says of itself, above the list of them.
TAKEN_BY = (
    "Taken by scripts/check_macos_app.py, with nobody at the machine. The app is "
    "started for a platform nothing answers at. The pictures of a connection are "
    "made with a stand-in for the connection, which the check writes the state of."
)


class Pictures:
    """The pictures the check takes, into one folder, each with a line of
    what it shows, under what the folder says of itself (`says`)."""

    def __init__(self, folder: Path | None, says: str = TAKEN_BY) -> None:
        self.folder, self.says = folder, says
        self.taken: list[tuple[str, str]] = []
        if folder is not None:
            folder.mkdir(parents=True, exist_ok=True)

    def take(self, name: str, shows: str, region: tuple[int, int, int, int] | None = None) -> None:
        """Take a picture of the screen, or of `region` of it (left, top,
        width, height, in points from the screen's top left)."""
        if self.folder is None:
            return
        command = ["/usr/sbin/screencapture", "-x"]
        if region is not None:
            command.append("-R" + ",".join(str(max(part, 0)) for part in region))
        file = self.folder / f"{name}.png"
        taken = subprocess.run([*command, str(file)], capture_output=True, text=True, check=False)
        if taken.returncode == 0 and file.is_file():
            self.taken.append((file.name, shows))
            print(f"note  picture {file.name}: {shows}", flush=True)
        else:
            print(f"note  no picture {file.name}: {taken.stderr.strip()!r}", flush=True)

    def close(self) -> None:
        if self.folder is None:
            return
        listed = "".join(f"- `{name}`: {shows}\n" for name, shows in self.taken)
        (self.folder / "README.md").write_text(
            f"# The Mac app, on the build machine's desktop\n\n{self.says}\n\n{listed}",
            encoding="utf-8",
        )


def around(found: list[str], *, wide: int, high: int) -> tuple[int, int, int, int] | None:
    """The part of the screen under and beside the menu bar's item
    `found`, for a picture that shows the icon and its menu: the menu
    opens under the icon, to its right."""
    try:
        left, top = int(float(found[4])), int(float(found[5]))
    except (IndexError, ValueError):
        return None
    return (left - 150, top, wide, high)


# ── The app as it is ─────────────────────────────────────────────────────────


def check_files(app: Path, release: str | None) -> None:
    """The app without starting it: what macOS reads of it, its programs,
    the signatures, the licences."""
    env = dict(os.environ)
    try:
        info = plistlib.loads((app / "Contents" / "Info.plist").read_bytes())
    except (OSError, ValueError) as exc:
        info = {}
        expect(False, f"{MAC_APP} has an Info.plist that can be read ({exc})")
    expect(
        info.get("CFBundleIdentifier") == MAC_BUNDLE_ID,
        f"macOS knows the app as {MAC_BUNDLE_ID} ({info.get('CFBundleIdentifier')!r})",
    )
    expect(
        (info.get("CFBundleName"), info.get("CFBundleDisplayName")) == ("AutoGPT", "AutoGPT"),
        f"the app's name is AutoGPT ({info.get('CFBundleName')!r}, "
        f"{info.get('CFBundleDisplayName')!r})",
    )
    expect(
        info.get("CFBundleExecutable") == MAC_APP_PROGRAM,
        f"the app's own program is {MAC_APP_PROGRAM} ({info.get('CFBundleExecutable')!r})",
    )
    version = app_version(release)
    expect(
        (info.get("CFBundleShortVersionString"), info.get("CFBundleVersion")) == (version, version),
        f"the app's version is {version} ({info.get('CFBundleShortVersionString')!r}, "
        f"{info.get('CFBundleVersion')!r})",
    )
    expect(
        info.get("LSUIElement") is True and info.get("LSBackgroundOnly") is not True,
        "the app has no icon in the Dock, and may still show a window "
        f"(LSUIElement {info.get('LSUIElement')!r}, LSBackgroundOnly "
        f"{info.get('LSBackgroundOnly')!r})",
    )
    expect(
        info.get("LSArchitecturePriority") == [ARCH] and bool(info.get("LSMinimumSystemVersion")),
        f"the app says it is for Apple silicon ({info.get('LSArchitecturePriority')!r}, from "
        f"macOS {info.get('LSMinimumSystemVersion')!r})",
    )
    icon = app / APP_FILES / str(info.get("CFBundleIconFile"))
    committed = STANDALONE / "macos" / "AutoGPT.icns"
    expect(
        icon.is_file() and icon.read_bytes() == committed.read_bytes(),
        f"the app's icon is {committed.name} ({icon.name})",
    )
    programs = app / "Contents" / "MacOS"
    held = sorted(path.name for path in programs.iterdir()) if programs.is_dir() else []
    expect(
        held == sorted([MAC_APP_PROGRAM, NAME]),
        f"{MAC_APP}/Contents/MacOS holds {MAC_APP_PROGRAM} and {NAME}, and no more ({held})",
    )
    for name in held:
        archs = run(["lipo", "-archs", str(programs / name)], env=env, cwd=app)
        expect(
            archs.stdout.split() == [ARCH] and os.access(programs / name, os.X_OK),
            f"{name} is a program for {ARCH} alone (lipo says {archs.stdout.strip()!r})",
        )
    verified = run(["codesign", "--verify", "--deep", "--strict", str(app)], env=env, cwd=app)
    expect(
        verified.returncode == 0,
        f"the app's signature holds for all of it ({verified.stderr.strip()[-600:]!r})",
    )
    shown = run(["codesign", "--display", "--verbose=2", str(app)], env=env, cwd=app)
    expect(
        f"Identifier={MAC_BUNDLE_ID}" in shown.stderr and "Signature=adhoc" in shown.stderr,
        f"the app is signed ad hoc, as {MAC_BUNDLE_ID} ({shown.stderr[-400:]!r})",
    )
    driver = app / APP_DRIVER_FOLDER / DRIVER
    names = sorted(path.name for path in driver.parent.iterdir()) if driver.parent.is_dir() else []
    expect(
        names == [DRIVER],
        f"{MAC_APP}/{APP_DRIVER_FOLDER.as_posix()} holds the driver's program and no more ({names})",
    )
    if driver.is_file():
        archs = run(["lipo", "-archs", str(driver)], env=env, cwd=app)
        signed = run(["codesign", "--verify", "--strict", str(driver)], env=env, cwd=app)
        maker = run(["codesign", "--display", "--verbose=2", str(driver)], env=env, cwd=app)
        expect(
            archs.stdout.split() == [ARCH]
            and signed.returncode == 0
            and f"TeamIdentifier={DRIVER_MAKER_APPLE_TEAM}" in maker.stderr,
            f"{DRIVER} is for {ARCH} and carries its maker's signature, unbroken "
            f"({archs.stdout.strip()!r} {signed.stderr.strip()!r} {maker.stderr[-300:]!r})",
        )
    files = app / APP_FILES
    expect((files / "LICENSE").is_file(), f"{MAC_APP} holds the licence")
    expect(
        any((files / "licenses").glob("python-*/LICENSE.txt"))
        and any((files / "licenses").glob("pydantic-core-*/*"))
        and any((files / "licenses").glob(f"{DRIVER}-{driver_version()}/LICENSE*"))
        and any((files / "licenses").glob("pyinstaller-*/COPYING.txt"))
        and any((files / "licenses").glob("pyobjc-core-*/*")),
        f"{MAC_APP} holds the licences of Python, the packages, the driver and what made "
        "its programs",
    )
    recorded = app / APP_IMPORTS / RELEASE_FILE.name
    expect(
        recorded.is_file() == (release is not None)
        and (release is None or recorded.read_bytes() == f"{release}\n".encode("ascii")),
        f"{MAC_APP} "
        + (f"records the release {release}" if release else "records no release: it is for none"),
    )


def check_the_shim_inside(
    app: Path, version: str, release: str | None, env: dict[str, str], work: Path
) -> None:
    """The `autogpt-shim` beside the app's own program: the same build as
    the folder's, with its parts where an app keeps them."""
    shim = str(app / "Contents" / "MacOS" / NAME)
    where = "the app's autogpt-shim"
    shown = run([shim, "--version"], env=env, cwd=work)
    expect(
        shown.returncode == 0 and shown.stdout.strip() == says(version, release),
        f"{where}: --version says {says(version, release)} "
        f"(got {shown.stdout.strip()!r} {shown.stderr[-300:]!r})",
    )
    checked = run([shim, "--packaged-helper", "self-check"], env=env, cwd=work)
    expect(checked.returncode == 0, f"{where}: the self-check runs ({checked.stderr[-800:]!r})")
    if checked.returncode == 0:
        print(checked.stdout, flush=True)
        check_report(
            json.loads(checked.stdout), version, release, "macos", where, {}, driver_starts=True
        )


# ── The app, opened ──────────────────────────────────────────────────────────


def read_window(app: App, what: str) -> tuple[list[list[str]], tuple[int, int, int, int] | None]:
    """The app's window as VoiceOver reads it, said in the log, and the
    part of the screen it is on, for its picture: once the window is
    there, and a moment later, when it is drawn."""
    until(lambda: bool(app.window()), 60)
    time.sleep(1.5)
    read = app.window()
    for line in read:
        print(f"note  {what}: " + " | ".join(line), flush=True)
    region = None
    if read and len(read[0]) >= 3 and read[0][0] == "window":
        try:
            left, top, width, height = (int(float(part)) for part in read[0][2].split(","))
            region = (left - 40, top - 40, width + 80, height + 80)
        except ValueError:
            region = None
    return read, region


def sentences(read: list[list[str]]) -> list[str]:
    """The sentences a window holds, in order. (macOS has the window's own
    title among what the window holds; a first window's is the app's
    name, which is none of its sentences.)"""
    texts = [line[2] for line in read if len(line) >= 3 and line[0] == "AXStaticText"]
    return texts[:-1] if texts[-1:] == ["AutoGPT"] else texts


def buttons_of(read: list[list[str]]) -> list[str]:
    return [line[1] for line in read if len(line) >= 2 and line[0] == "AXButton" and line[1]]


def first_window(
    app: App,
    pictures: Pictures,
    expected: list[str],
    picture: str,
    shows: str,
    buttons: list[str] = FIRST_BUTTONS,
) -> list[list[str]]:
    """A first start's window: that it comes, what it says, and its
    picture. What the window holds, as it was read."""
    expect(
        until(lambda: "dialog" in app.said(), 60),
        f"{shows}: the app shows a window ({list(app.said())})",
    )
    dialog = app.said().get("dialog") or {}
    expect(
        (dialog.get("heading"), dialog.get("buttons")) == (expected[0], buttons),
        f"{shows}: the window is headed {expected[0]!r} and has {buttons} "
        f"({dialog.get('heading')!r}, {dialog.get('buttons')!r})",
    )
    read, region = read_window(app, "window")
    if region is not None:
        pictures.take(picture, shows, region)
    expect(
        sentences(read) == expected,
        f"{shows}: VoiceOver reads the window's sentences, in order, and nothing else "
        f"({sentences(read)})",
    )
    return read


def not_now(app: App) -> None:
    """Press Not now, as a person does, and see the window go."""
    pressed = app.press("Not now")
    expect(
        pressed.returncode == 0 and until(lambda: "dialog" not in app.said(), 30),
        f"Not now closes the window ({pressed.stderr.strip()!r})",
    )


def quits(app: App, what: str) -> None:
    answered, ended = app.quit()
    expect(
        (answered, ended) == (0, 0) and not app.says.exists(),
        f"{what} quits when asked, with exit 0 (asked: {answered}, it: {ended})",
    )


def check_first_start(app: App, pictures: Pictures) -> None:
    """The first start on an account, of an app that is kept in the
    account's Applications folder: the window, the icon, the menu, start
    at login, and quitting."""
    where = "the app"
    started = app.start()
    note = app.own / "tray" / "started"
    try:
        expect(
            app.settles("Not signed in.") and app.said().get("pid") == started.pid,
            f"{where} starts, runs the shim beside it and says what that found ({app.said()})",
        )
        said = app.said()
        expect(
            (said.get("icon"), said.get("shown")) == ("disconnected", True),
            f"{where} shows the not-connected icon in the menu bar "
            f"({said.get('icon')!r}, shown {said.get('shown')!r})",
        )
        expect(
            app.menu_said() == SIGNED_OUT_MENU,
            f"{where}'s menu is {SIGNED_OUT_MENU} ({app.menu_said()})",
        )
        switches = app.rows_settle({"Computer use": (True, True), "Commands": (True, True)})
        expect(
            switches == {"Computer use": (True, True), "Commands": (True, True)},
            f"{where}'s menu has computer use and commands ticked from the start ({switches})",
        )
        # From an Applications folder the first start turns start at login
        # on, with the account's own entry, which names this copy of the
        # app and its options.
        entry = app.home / LOGIN_AGENT
        expect(
            until(lambda: app.row_said("Start at login") == (True, True), 30) and entry.is_file(),
            f"{where}'s first start, from an Applications folder, turned start at login on "
            f"({app.row_said('Start at login')}, {entry.name} there: {entry.is_file()})",
        )
        held = plistlib.loads(entry.read_bytes()) if entry.is_file() else {}
        expect(
            held.get("ProgramArguments") == [str(app.program), *app.arguments]
            and held.get("RunAtLoad") is True
            and "KeepAlive" not in held,
            f"the entry starts this app once at login, with its options, and does not start "
            f"it again once it is quit ({held})",
        )
        expect(
            until(lambda: "dialog" in app.said(), 60),
            f"{where}'s first start shows a window ({list(app.said())})",
        )
        pictures.take("1-first-window-on-the-desktop", "the first start: the whole screen")
        read = first_window(app, pictures, FIRST_WINDOW, "2-first-window", "the first start")
        expect(
            buttons_of(read)[:2] == FIRST_BUTTONS,
            f"VoiceOver reads the window's buttons, {FIRST_BUTTONS} ({buttons_of(read)})",
        )
        images = [line[3] for line in read if len(line) >= 4 and line[0] == "AXImage"]
        expect(
            images == ["AutoGPT"], f"the logo is read as AutoGPT, and no other picture ({images})"
        )
        unknown = [line for line in read if line and line[0] == "AXUnknown"]
        expect(not unknown, f"nothing in the window is read as a thing of no kind ({unknown})")
        expect(
            bool(read) and read[0][:2] == ["window", "AutoGPT"],
            f"the window's title is AutoGPT ({read[:1]})",
        )

        found = app.find_icon()
        for line in app.icons():
            print("note  menu bar: " + " | ".join(line), flush=True)
        expect(
            found is not None and "AutoGPT: Not signed in." in found[2:4],
            f"VoiceOver reads the icon as AutoGPT and its state ({found})",
        )
        if found is not None:
            print(f"note  the icon's tooltip, as accessibility has it: {found[8]!r}", flush=True)

        # A start is the first until its window was answered: nothing says
        # that it was had while the window is still up.
        expect(not note.exists(), "with the window up, the first start is not yet one that was had")
        not_now(app)
        expect(
            until(note.is_file, 30),
            "once the window was answered, the first start is one that was had",
        )
        expect(
            app.settles("Not signed in.", 30) and started.poll() is None,
            f"{where} goes on in the menu bar, not signed in",
        )
        if found is not None:
            pictures.take(
                "3-menu-bar-icon",
                "the icon in the menu bar, not connected",
                around(found, wide=420, high=60),
            )
            check_the_menu(app, pictures, found)
        quits(app, where)
    finally:
        app.end()
    expect(
        until(lambda: app.left_running() == [], 20),
        f"nothing {where} started is left running ({app.left_running()})",
    )
    asked = app.scratch / "service-manager-asked"
    asked_for = asked.read_text(encoding="utf-8").splitlines() if asked.exists() else []
    expect(
        all(line.startswith("launchctl print ") for line in asked_for),
        f"{where} asked launchd only whether the command's service is there, of the stand-in, "
        f"and loaded or unloaded nothing ({asked_for})",
    )


def check_the_menu(app: App, pictures: Pictures, found: list[str]) -> None:
    """The open menu, read row by row, and Start at login chosen in it."""
    opened = app.open_menu()
    read = app.read_menu("menu")
    pictures.take(
        "4-menu-not-signed-in",
        "the menu of a Mac that is not signed in",
        around(found, wide=420, high=360),
    )
    names = [line[0] for line in read if line and line[0]]
    expect(names == SIGNED_OUT_MENU, f"VoiceOver reads the menu's rows, in order ({names})")
    marks = {line[0]: ticked(line[2]) for line in read if len(line) >= 3 and line[0]}
    expect(
        [name for name in SIGNED_OUT_MENU if marks.get(name)]
        == ["Computer use", "Commands", "Start at login"],
        f"Computer use, Commands and Start at login are ticked, and no other row ({marks})",
    )
    able = {line[0]: line[1] == "true" for line in read if len(line) >= 2 and line[0]}
    expect(
        able.get("Not signed in.") is False and able.get("Sign in…") is True,
        f"the state's row can't be chosen, and Sign in can ({able})",
    )
    # Chosen as a person chooses it: start at login goes off, and the
    # account's entry with it.
    chosen = app.choose_in_the_menu("Start at login", opened)
    entry = app.home / LOGIN_AGENT
    expect(
        chosen.returncode == 0
        and until(lambda: app.row_said("Start at login") == (False, True), 30)
        and not entry.exists(),
        f"choosing Start at login turns it off and takes the account's entry away "
        f"({chosen.stderr.strip()!r}, {app.row_said('Start at login')}, entry there: "
        f"{entry.exists()})",
    )


def check_a_later_start(app: App) -> None:
    """A start that is not the first: no window, and one copy."""
    began = time.time()
    started = app.start()
    try:
        expect(
            app.settles("Not signed in.") and app.said().get("pid") == started.pid,
            f"the app starts a second time ({app.said().get('tooltip')!r})",
        )
        # Whatever a start has to say, it says by the time its connection
        # has had its say.
        expect(
            until(lambda: app.connection_said(since=began) is not None, 60)
            and "dialog" not in app.said()
            and app.window() == [],
            f"a later start shows no window ({app.said().get('dialog')}, {app.window()})",
        )
        at_login = app.rows_settle({"Start at login": (False, True)})
        expect(
            at_login == {"Start at login": (False, True)},
            f"start at login is as it was left, off ({at_login})",
        )
        again = subprocess.Popen(
            [str(app.program), *app.arguments], env=app.env, cwd=app.work, stdin=subprocess.DEVNULL
        )
        try:
            second: int | None = again.wait(60)
        except subprocess.TimeoutExpired:
            again.kill()
            second = None
        expect(
            second == 0 and started.poll() is None and app.said().get("pid") == started.pid,
            f"a second copy of the app brings nothing up and exits 0 (exit {second})",
        )
        quits(app, "it")
    finally:
        app.end()


def read_alert(
    app: App, pictures: Pictures, expected: str, picture: str, shows: str
) -> list[list[str]]:
    """An alert of the app's: that it comes, that VoiceOver reads the app's
    name, the sentence and OK, and its picture."""
    up = until(lambda: bool(app.window()), 60)
    expect(up, f"{shows}: the app says so in an alert")
    if not up:
        # What the app does have, for whoever reads this log.
        has = osascript(_HAS.format(pid=app.pid()))
        print(f"note  the app has: {has.stdout.strip()!r} {has.stderr.strip()!r}", flush=True)
    read, region = read_window(app, "alert")
    texts = [line[2] for line in read if len(line) >= 3 and line[0] == "AXStaticText"]
    expect(
        [text for text in texts if text in ("AutoGPT", expected)] == ["AutoGPT", expected]
        and "OK" in buttons_of(read),
        f"{shows}: VoiceOver reads the alert: the app's name, the sentence, and OK "
        f"({texts}, {buttons_of(read)})",
    )
    pictures.take(picture, shows, region)
    return read


def check_what_the_app_says(app: App, pictures: Pictures) -> None:
    """What the app says in an alert of macOS's own, which is how it says
    and asks everything but its first window: here, of a config file that
    is not there. It says so, waits for its button, and ends."""
    missing = app.scratch / "no-such-config.toml"
    started = subprocess.Popen(
        [str(app.program), "--config", str(missing)],
        env=app.env,
        cwd=app.work,
        stdin=subprocess.DEVNULL,
    )
    app.running = started
    try:
        read_alert(
            app,
            pictures,
            CANT_START,
            "9-what-the-app-says",
            "how the app says something: here, that a setting keeps it from starting",
        )
        pressed = app.press("OK")
        try:
            ended: int | None = started.wait(60)
        except subprocess.TimeoutExpired:
            ended = None
        expect(
            pressed.returncode == 0 and ended == CANT_START_EXIT,
            f"OK closes it, and the app ends with {CANT_START_EXIT} "
            f"({pressed.stderr.strip()!r}, it: {ended})",
        )
    finally:
        app.end()


def a_terminals_entry(home: Path, holds: str) -> Path:
    """Put an entry of the terminal's service in the account's
    LaunchAgents: one the app can't read what it starts from, since
    `autogpt-shim install` did not write it. (One that `install` wrote is
    read, and the app takes that service's place.) `holds` makes it
    another entry than one before."""
    entry = home / SERVICE_AGENT
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_bytes(plistlib.dumps({"Label": SERVICE_AGENT.stem, "Comment": holds}))
    return entry


def check_beside_a_terminals_entry(app: App, pictures: Pictures) -> None:
    """A Mac where AutoGPT was also set up in a terminal: an entry of that
    service is in the account's LaunchAgents, and the app can't read
    whether it was set up without commands or computer use. The app turns
    both off, says so once, and leaves the entry as it is. What a person
    then chooses in the menu stands at the next start."""
    entry = a_terminals_entry(app.home, "as it was first set up")
    held = entry.read_bytes()
    kept = app.own / "state"
    began = time.time()
    started = app.start()
    try:
        read_alert(
            app,
            pictures,
            NOT_READ_SAID,
            "10-terminal-settings-not-read",
            "beside a connection that was set up in a terminal and can't be read",
        )
        pressed = app.press("OK")
        expect(
            pressed.returncode == 0 and until(lambda: app.window() == [], 30),
            f"OK closes it ({pressed.stderr.strip()!r})",
        )
        expect(
            app.settles("Not signed in.", 60) and started.poll() is None,
            f"the app goes on in the menu bar ({app.said().get('tooltip')!r})",
        )
        switches = app.rows_settle({"Computer use": (False, True), "Commands": (False, True)})
        expect(
            switches == {"Computer use": (False, True), "Commands": (False, True)},
            f"computer use and commands are unticked, and each can be chosen ({switches})",
        )
        ran_with = app.connection_ran_with(since=began)
        expect(
            ran_with == (False, False),
            f"the app's own connection was started without computer use and without commands "
            f"({ran_with})",
        )
        settings = [read_json(path) for path in sorted(kept.glob("*/tray.json"))]
        expect(
            len(settings) == 1
            and (settings[0].get("computer_use"), settings[0].get("commands")) == (False, False)
            and bool(settings[0].get("service_not_read")),
            f"both are written down as off, with which entry that was for ({settings})",
        )
        expect(entry.read_bytes() == held, "the terminal's entry is left as it was")
        # A person turns commands back on, in the menu.
        found = app.find_icon()
        if found is not None:
            chosen = app.choose_in_the_menu("Commands", app.open_menu())
            expect(
                chosen.returncode == 0
                and until(lambda: app.row_said("Commands") == (True, True), 30),
                f"choosing Commands turns it on ({chosen.stderr.strip()!r}, "
                f"{app.row_said('Commands')})",
            )
        quits(app, "the app")

        # The same entry, at the next start: nothing is said, and what was
        # chosen stands.
        began = time.time()
        started = app.start()
        expect(
            app.settles("Not signed in.", 60)
            and until(lambda: app.connection_said(since=began) is not None, 60)
            and app.window() == [],
            f"at the next start, beside the same entry, nothing is said ({app.window()})",
        )
        ran_with = app.connection_ran_with(since=began)
        switches = app.rows_settle({"Computer use": (False, True), "Commands": (True, True)})
        expect(
            switches == {"Computer use": (False, True), "Commands": (True, True)}
            and ran_with == (False, True),
            f"what was chosen in the menu stands: commands on, computer use off ({switches}, "
            f"{ran_with})",
        )
        quits(app, "the app")

        # The entry is written again, with something else in it: it is
        # another entry, and both are off for it again.
        a_terminals_entry(app.home, "set up again, with other options")
        began = time.time()
        started = app.start()
        up = until(lambda: bool(app.window()), 60)
        read, _region = read_window(app, "alert")
        texts = [line[2] for line in read if len(line) >= 3 and line[0] == "AXStaticText"]
        expect(
            up and NOT_READ_SAID in texts,
            f"an entry that was written again is said, and held for, again ({texts})",
        )
        app.press("OK")
        expect(
            until(lambda: app.row_said("Commands") == (False, True), 30),
            f"and commands are off again ({app.row_said('Commands')})",
        )
        quits(app, "the app")
    finally:
        app.end()
        entry.unlink(missing_ok=True)
        for settings_file in kept.glob("*/tray.json"):
            settings_file.unlink()


def check_beside_an_entry_under_the_earlier_label(app: App, pictures: Pictures) -> None:
    """A Mac whose terminal setup is from before the service's label
    changed: the one entry there is under the earlier label, set up
    without commands, and its service is not this version's to read. The
    reading of the service's command says nothing of it, and `uninstall`,
    which the app runs to take a service's place, removes one left under
    that label. The app holds both switches off for it, says so, and
    leaves the entry as it is."""
    entry = app.home / "Library" / "LaunchAgents" / f"{earlier_label()}.plist"
    entry.parent.mkdir(parents=True, exist_ok=True)
    held = plistlib.dumps(
        {
            "Label": earlier_label(),
            "ProgramArguments": [
                "/usr/local/bin/autogpt-shim",
                *app.arguments,
                "start",
                "--disable-shell",
            ],
            "RunAtLoad": True,
        }
    )
    entry.write_bytes(held)
    asked = app.scratch / "service-manager-asked"
    asked_before = len(asked.read_text(encoding="utf-8").splitlines()) if asked.exists() else 0
    kept = app.own / "state"
    began = time.time()
    started = app.start()
    try:
        read_alert(
            app,
            pictures,
            NOT_READ_SAID,
            "18-terminal-settings-not-read-earlier-label",
            "beside an entry of the terminal's service under its earlier label",
        )
        pressed = app.press("OK")
        expect(
            pressed.returncode == 0 and until(lambda: app.window() == [], 30),
            f"OK closes it ({pressed.stderr.strip()!r})",
        )
        ran_with = app.connection_ran_with(since=began)
        expect(
            ran_with == (False, False) and started.poll() is None,
            f"beside it, the app's own connection was started without computer use and "
            f"without commands ({ran_with})",
        )
        expect(
            entry.is_file() and entry.read_bytes() == held,
            f"the entry under the earlier label is left as it was (there: {entry.is_file()})",
        )
        asked_for = (
            asked.read_text(encoding="utf-8").splitlines()[asked_before:] if asked.exists() else []
        )
        expect(
            bool(asked_for) and all(line.startswith("launchctl print ") for line in asked_for),
            f"launchd was asked what it has, and told to unload nothing ({asked_for})",
        )
        quits(app, "the app")
    finally:
        app.end()
        entry.unlink(missing_ok=True)
        for settings_file in kept.glob("*/tray.json"):
            settings_file.unlink()


def check_a_first_start_beside_a_terminals_entry(
    app: Path, pictures: Pictures, scratch: Path, at_home: dict[str, str], work: Path
) -> None:
    """The same at a first start: the window says why both are off, in
    the one window."""
    beside = App(app, scratch, at_home, work, own=scratch / "own-beside-a-terminals-entry")
    entry = a_terminals_entry(beside.home, "there before the app")
    began = time.time()
    beside.start()
    try:
        expect(beside.settles("Not signed in."), "the app starts beside the terminal's entry")
        first_window(
            beside,
            pictures,
            FIRST_WINDOW_BESIDE,
            "11-first-window-beside-a-terminal-setup",
            "the first start beside a connection set up in a terminal that can't be read",
        )
        ran_with = beside.connection_ran_with(since=began)
        expect(
            ran_with == (False, False),
            f"its connection was started without computer use and without commands ({ran_with})",
        )
        not_now(beside)
        expect(beside.window() == [], "and it says so in that window alone")
        quits(beside, "the app")
    finally:
        beside.end()
        entry.unlink(missing_ok=True)
        (beside.home / LOGIN_AGENT).unlink(missing_ok=True)


def check_beside_a_terminals_connection(
    app: Path,
    pictures: Pictures,
    scratch: Path,
    at_home: dict[str, str],
    work: Path,
    address: str,
) -> None:
    """A Mac where the terminal's service runs and has the connection, as
    one is that was set up in a terminal first. The check stands in for
    that service's daemon: it holds the lock of the app's address, as a
    daemon does, and says what a connected daemon says.

    The app's own connection ends at once there. Its first window lists
    what the connection that has the Mac lets AutoGPT do, its menu shows
    that connection's switches and can't change them, and it says nothing
    of switches being off: none is. Once that connection is gone and the
    app's own is started from the menu, the app says that both are off,
    and why, and writes it down."""
    # macOS has it, and the check runs there alone: the tests read this
    # file on every OS.
    import fcntl

    beside = App(app, scratch, at_home, work, own=scratch / "own-beside-a-terminals-connection")
    entry = a_terminals_entry(beside.home, "its daemon runs")
    where = beside.own / "state" / address
    # For their owner alone, as the app makes them.
    for folder in (beside.own, where.parent, where):
        folder.mkdir(mode=0o700)
    settings = where / "tray.json"
    shows = "the first start beside a connection set up in a terminal that has this Mac"
    try:
        with open(where / "lock", "a+b") as lock:
            # As a daemon holds its address's lock (local_state.take_lock).
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with Connection(where, os.getpid()) as theirs:
                started = beside.start()
                connected = until(
                    lambda: str(beside.said().get("tooltip", "")).startswith(
                        "AutoGPT\nConnected since"
                    ),
                    120,
                )
                expect(
                    connected,
                    f"beside the terminal's connection, the app shows that connection "
                    f"({beside.said().get('tooltip')!r})",
                )
                first_window(
                    beside,
                    pictures,
                    FIRST_WINDOW_BESIDE_A_CONNECTION,
                    "15-first-window-beside-a-terminals-connection",
                    shows,
                    SIGNED_IN_BUTTONS,
                )
                pressed = beside.press("OK")
                expect(
                    pressed.returncode == 0 and until(lambda: "dialog" not in beside.said(), 30),
                    f"OK closes the window ({pressed.stderr.strip()!r})",
                )
                switches = {label: beside.row_said(label) for label in ("Computer use", "Commands")}
                expect(
                    switches == {"Computer use": (True, False), "Commands": (True, False)},
                    f"the menu shows the switches as that connection has them, ticked, and "
                    f"neither can be chosen ({switches})",
                )
                found = beside.find_icon()
                if found is not None:
                    opened = beside.open_menu()
                    beside.read_menu("menu, beside the terminal's connection")
                    pictures.take(
                        "16-menu-beside-a-terminals-connection",
                        "the menu beside a connection set up in a terminal that has this Mac "
                        "(a stand-in for that connection)",
                        around(found, wide=420, high=360),
                    )
                    beside.close_menu(opened)
                # The menu was opened, read and closed since the window
                # went: the app has had its ticks to say something in.
                expect(
                    beside.window() == [] and not settings.exists() and started.poll() is None,
                    f"while that connection has the Mac, the app says nothing of switches being "
                    f"off and writes nothing down ({beside.window()}, {settings.name} there: "
                    f"{settings.exists()})",
                )
                # That connection's last word, and its lock let go.
                theirs.say(phase="stopped", why="stopped")
        expect(
            until(lambda: "Connect" in beside.menu_said(), 60),
            f"once that connection is gone, the menu offers Connect ({beside.menu_said()})",
        )
        began = time.time()
        found = beside.find_icon()
        if found is not None:
            chosen = beside.choose_in_the_menu("Connect", beside.open_menu())
            expect(chosen.returncode == 0, f"Connect is chosen ({chosen.stderr.strip()!r})")
            read_alert(
                beside,
                pictures,
                NOT_READ_SAID,
                "17-terminal-settings-not-read-once-the-app-connects",
                "once the app's own connection is the one that runs, beside a terminal's setup "
                "it can't read",
            )
            pressed = beside.press("OK")
            expect(
                pressed.returncode == 0 and until(lambda: beside.window() == [], 30),
                f"OK closes it ({pressed.stderr.strip()!r})",
            )
            ran_with = beside.connection_ran_with(since=began)
            kept = read_json(settings) if settings.exists() else {}
            expect(
                ran_with == (False, False)
                and (kept.get("computer_use"), kept.get("commands")) == (False, False)
                and bool(kept.get("service_not_read")),
                f"the app's own connection was started without computer use and without "
                f"commands, and both are written down as off ({ran_with}, {kept})",
            )
        quits(beside, "the app")
    finally:
        beside.end()
        entry.unlink(missing_ok=True)
        (beside.home / LOGIN_AGENT).unlink(missing_ok=True)


def check_outside_the_applications_folders(
    app: Path, pictures: Pictures, scratch: Path, at_home: dict[str, str], work: Path
) -> None:
    """The app opened from the folder it was unpacked to: start at login is
    not turned on with nobody asked, the window says nothing of it, and
    the menu's entry turns it on."""
    elsewhere = App(app, scratch, at_home, work, own=scratch / "own-outside-applications")
    entry = elsewhere.home / LOGIN_AGENT
    elsewhere.start()
    try:
        expect(elsewhere.settles("Not signed in."), "the app starts from where it was unpacked")
        first_window(
            elsewhere,
            pictures,
            FIRST_WINDOW_ELSEWHERE,
            "12-first-window-outside-applications",
            "the first start from a folder that is no Applications folder",
        )
        at_login = elsewhere.rows_settle({"Start at login": (False, True)})
        expect(
            at_login == {"Start at login": (False, True)} and not entry.exists(),
            f"start at login is off there, and can be chosen "
            f"({at_login}, entry there: {entry.exists()})",
        )
        not_now(elsewhere)
        found = elsewhere.find_icon()
        if found is not None:
            chosen = elsewhere.choose_in_the_menu("Start at login", elsewhere.open_menu())
            held = {}
            if until(entry.is_file, 30):
                held = plistlib.loads(entry.read_bytes())
            expect(
                chosen.returncode == 0
                and until(lambda: elsewhere.row_said("Start at login") == (True, True), 30)
                and held.get("ProgramArguments") == [str(elsewhere.program), *elsewhere.arguments],
                f"choosing Start at login there turns it on, for that copy of the app "
                f"({chosen.stderr.strip()!r}, {held.get('ProgramArguments')})",
            )
        quits(elsewhere, "the app")
    finally:
        elsewhere.end()
        entry.unlink(missing_ok=True)


def check_moved_aside(
    app: Path, pictures: Pictures, scratch: Path, at_home: dict[str, str], work: Path
) -> None:
    """The app run from where macOS runs a copy it was not told to trust: a
    path of macOS's own making, which is another one at every start. The
    window says to move the app, no entry is written, and the first start
    is had again at the next start, as it is once the app was moved."""
    copy = scratch / MOVED_ASIDE / MAC_APP
    copy.parent.mkdir(parents=True)
    shutil.copytree(app, copy, symlinks=True)
    aside = App(copy, scratch, at_home, work, own=scratch / "own-moved-aside")
    entry = aside.home / LOGIN_AGENT
    try:
        for start in ("the first start", "the start after it"):
            aside.start()
            expect(
                aside.settles("Not signed in."), f"{start}: the app starts where it was moved to"
            )
            first_window(
                aside,
                pictures,
                FIRST_WINDOW_MOVED_ASIDE,
                "13-first-window-moved-aside",
                f"{start} from where macOS moved the app to",
            )
            at_login = aside.rows_settle({"Start at login": (False, True)})
            expect(
                at_login == {"Start at login": (False, True)} and not entry.exists(),
                f"{start}: start at login is off, and no entry was written "
                f"({at_login}, entry there: {entry.exists()})",
            )
            not_now(aside)
            if start == "the first start":
                found = aside.find_icon()
                if found is not None:
                    opened = aside.open_menu()
                    chosen = aside.choose_in_the_menu("Start at login", opened)
                    read_alert(
                        aside,
                        pictures,
                        MOVE_IT,
                        "14-start-at-login-moved-aside",
                        "Start at login chosen from where macOS moved the app to",
                    )
                    pressed = aside.press("OK")
                    expect(
                        chosen.returncode == 0
                        and pressed.returncode == 0
                        and until(lambda: aside.window() == [], 30)
                        and not entry.exists(),
                        f"and still no entry is written ({pressed.stderr.strip()!r})",
                    )
            quits(aside, "the app")
    finally:
        aside.end()
        entry.unlink(missing_ok=True)


class Connection:
    """What the stand-in's connection says of itself, written again every
    few seconds as a daemon writes it: a state that is not written again
    is one the app stops believing."""

    def __init__(self, where: Path, pid: int) -> None:
        self.where, self.pid = where, pid
        self.more: dict[str, Any] = {}
        # Since when it is connected: one time for as long as it stands,
        # as a daemon's is. Taken anew at each write, the app's "Connected
        # since 16:23." became 16:24 between two looks at one menu.
        self.since = time.time() - 600
        self._closed = threading.Event()
        self._thread = threading.Thread(target=self._keep, name="stand-in-state", daemon=True)
        # One write at a time: the check says something new while the
        # thread writes what was said before, and each puts its file in
        # the other's place.
        self._writing = threading.Lock()

    def say(self, **more: Any) -> None:
        self.more = more
        self._write()

    def _write(self) -> None:
        with self._writing:
            said = connection(self.pid, time.time(), **{"since": self.since, **self.more})
            held = json.dumps(said).encode("utf-8")
            temp = self.where / "status.json.check"
            temp.write_bytes(held)
            os.replace(temp, self.where / "status.json")

    def _keep(self) -> None:
        while not self._closed.wait(2):
            self._write()

    def __enter__(self) -> Connection:
        self._write()
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._closed.set()
        self._thread.join()


def check_with_a_connection(app: App, pictures: Pictures) -> None:
    """The icon and the menu of a Mac that is connected, in use, paused,
    and connected with computer use that can't work: with the stand-in in
    place of the app's own `autogpt-shim`, in a copy of the app."""
    copy = app.scratch / "with-a-stand-in" / MAC_APP
    shutil.copytree(app.app, copy, symlinks=True)
    shim = copy / "Contents" / "MacOS" / NAME
    shim.unlink()
    shim.write_text(STAND_IN, encoding="utf-8")
    shim.chmod(0o755)
    stood = App(copy, app.scratch, app.env, app.work)
    states = sorted(path for path in (app.own / "state").iterdir() if path.is_dir())
    expect(len(states) == 1, f"the app keeps one connection's state ({[s.name for s in states]})")
    if len(states) != 1:
        return
    where = states[0]
    (where / "paused").unlink(missing_ok=True)
    stood.stand_in.unlink(missing_ok=True)
    # The copy starts at login, as an app that was set to does: the entry
    # names the copy's own program, as the app writes it.
    entry = stood.home / LOGIN_AGENT
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_bytes(
        plistlib.dumps(
            {
                "Label": MAC_BUNDLE_ID,
                "ProgramArguments": [str(stood.program), *stood.arguments],
                "RunAtLoad": True,
            }
        )
    )
    stood.start()
    try:
        expect(
            until(stood.stand_in.is_file, 60),
            "the app starts the program beside it for its connection (the stand-in)",
        )
        if not stood.stand_in.is_file():
            return
        pid = int(stood.stand_in.read_text(encoding="ascii").strip())
        with Connection(where, pid) as says_it:
            connected = until(
                lambda: str(stood.said().get("tooltip", "")).startswith("AutoGPT\nConnected since"),
                60,
            )
            expect(
                connected and stood.said().get("icon") == "connected",
                f"connected, the app says since when and shows the connected icon "
                f"({stood.said().get('tooltip')!r}, {stood.said().get('icon')!r})",
            )
            expect(
                stood.menu_said()[1:] == CONNECTED_MENU,
                f"connected, the menu is {CONNECTED_MENU} under its state ({stood.menu_said()})",
            )
            until(lambda: all(stood.row_said(label)[1] is True for label in CONNECTED_MENU), 30)
            able = {label: stood.row_said(label) for label in CONNECTED_MENU}
            expect(
                all(enabled is True for _ticked, enabled in able.values())
                and [label for label in CONNECTED_MENU if able[label][0]]
                == ["Computer use", "Commands", "Start at login"],
                f"connected, every entry can be chosen, and the three switches are ticked "
                f"({able})",
            )
            found = stood.find_icon()
            if found is not None:
                opened = stood.open_menu()
                read = stood.read_menu("menu, connected")
                pictures.take(
                    "5-menu-connected",
                    "the menu of a Mac that is connected (a stand-in for the connection)",
                    around(found, wide=420, high=360),
                )
                stood.close_menu(opened)
                names = [line[0] for line in read if line and line[0]]
                expect(
                    names[1:] == CONNECTED_MENU and names[:1] == stood.menu_said()[:1],
                    f"VoiceOver reads the menu of a Mac that is connected ({names})",
                )

            says_it.say(computer_use_problem=PROBLEM)
            problem = until(
                lambda: any("Computer use is not working" in row for row in stood.menu_said()), 30
            )
            expect(problem, f"the menu says when computer use can't work ({stood.menu_said()})")
            found = stood.find_icon()
            if found is not None and problem:
                opened = stood.open_menu()
                read = stood.read_menu("menu, computer use not working")
                pictures.take(
                    "6-menu-computer-use-not-working",
                    "the menu when computer use is on and can't work "
                    "(a stand-in for the connection)",
                    around(found, wide=520, high=420),
                )
                stood.close_menu(opened)
                names = [" ".join(line[0].split()) for line in read if line and line[0]]
                said = stood.menu_said()
                expect(
                    names == said and len(said) == len(CONNECTED_MENU) + 2,
                    f"the menu that opens is made from what the app has to say by then, and "
                    f"its sentence about computer use is one row for VoiceOver, whole, however "
                    f"many lines it is drawn in ({names})",
                )

            says_it.say(busy=True)
            in_use = stood.settles("A chat is using this computer.", 30)
            expect(
                in_use and stood.said().get("icon") == "in-use",
                f"while a chat uses the Mac, the icon is the one to notice "
                f"({stood.said().get('tooltip')!r}, {stood.said().get('icon')!r})",
            )
            found = stood.find_icon()
            if found is not None:
                pictures.take(
                    "7-menu-bar-icon-in-use",
                    "the icon while a chat is using this Mac (a stand-in for the connection)",
                    around(found, wide=420, high=60),
                )

            says_it.say()
            (where / "paused").write_bytes(b"")
            paused = stood.settles("Paused.", 30)
            expect(
                paused and stood.said().get("icon") == "paused",
                f"paused, the app says so and shows the paused icon "
                f"({stood.said().get('tooltip')!r}, {stood.said().get('icon')!r})",
            )
            found = stood.find_icon()
            if found is not None:
                pictures.take(
                    "8-menu-bar-icon-paused",
                    "the icon of a Mac that is paused (a stand-in for the connection)",
                    around(found, wide=420, high=60),
                )
            (where / "paused").unlink(missing_ok=True)

            says_it.say()
            answered, ended = stood.quit()
            expect(
                (answered, ended) == (0, 0),
                f"the app quits with a connection up (asked: {answered}, it: {ended})",
            )
            expect(
                until(lambda: stood.left_running() == [], 30),
                f"and stops what it started for the connection ({stood.left_running()})",
            )
    finally:
        stood.end()
        entry.unlink(missing_ok=True)
        for line in stood.left_running():
            subprocess.run(["/bin/kill", "-9", line.split()[0]], check=False)


class Looks:
    """What macOS answers the app's looks with, for the stand-in to say,
    and which looks the app asked for."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.allows: dict[str, Any] = {"accessibility": False, "screen_recording": False}
        # The picture the driver takes, once the check has given one.
        self.picture: bytes | None = None
        self.say()
        # macOS shows its question for the first two, and the look that
        # asked comes back saying that nothing is allowed yet. (For the
        # folders and for scripts the check says what a person answered.)
        self.answer("ask-control", accessibility=False)
        self.answer("ask-see", screen_recording=False)

    def say(self, picture: bytes | None = None, **allows: Any) -> None:
        """macOS allows `allows` from here on, besides what it did. A
        proof is what the driver would find of that: the window read
        where control is allowed, and `picture` taken where seeing is."""
        self.allows.update(allows)
        self.picture = picture or self.picture
        self._put("grants", self.allows)
        proof = {name: self.allows[name] for name in ("accessibility", "screen_recording")}
        if self.allows["accessibility"]:
            proof["read_a_window"] = True
        if self.allows["screen_recording"] and self.picture is not None:
            proof["took_a_picture"] = True
            proof["picture"] = base64.b64encode(self.picture).decode("ascii")
        self._put("prove", proof)

    def answer(self, look: str, **found: Any) -> None:
        """What the look `look` finds, once it is asked for."""
        self._put(look, found)

    def _put(self, look: str, found: dict[str, Any]) -> None:
        temp = self.folder / f"{look}.check"
        temp.write_text(json.dumps(found) + "\n", encoding="utf-8")
        os.replace(temp, self.folder / look)

    def lines(self) -> list[str]:
        """Every look the app asked for, in order: which, and what else it
        was told to look at ("-" for nothing)."""
        try:
            return (self.folder / "asked").read_text(encoding="utf-8").splitlines()
        except OSError:
            return []

    def asked(self, look: str) -> int:
        """How often the app asked for the look `look`."""
        return sum(1 for line in self.lines() if line.split(" ")[0] == look)

    def forget(self, *names: str) -> None:
        """macOS has nothing to say of `names` any more, to a look that
        does not ask."""
        for name in names:
            self.allows.pop(name, None)
        self.say()

    def for_real(self, real: bool) -> None:
        if real:
            (self.folder / "for-real").write_bytes(b"")
        else:
            (self.folder / "for-real").unlink(missing_ok=True)


def a_small_picture(scratch: Path) -> bytes | None:
    """A picture of this screen, made small, as the driver hands one over:
    for the window's proof. None where none could be taken."""
    file = scratch / "a-small-picture.png"
    taken = subprocess.run(
        ["/usr/sbin/screencapture", "-x", "-t", "png", str(file)],
        capture_output=True,
        check=False,
    )
    if taken.returncode != 0 or not file.is_file():
        return None
    subprocess.run(["/usr/bin/sips", "-Z", "480", str(file)], capture_output=True, check=False)
    held = file.read_bytes()
    file.unlink(missing_ok=True)
    return held


def settings_page() -> str:
    """The page System Settings is on, by its window's name: "" while it
    has no window."""
    said = osascript(_SETTINGS_PAGE, seconds=20)
    return said.stdout.strip() if said.returncode == 0 else ""


def step_window(
    app: App, pictures: Pictures, picture: str, shows: str
) -> tuple[list[str], list[str]]:
    """The window for what macOS has to allow, read as VoiceOver reads it
    and photographed: its sentences and its buttons, in order."""
    read, region = read_window(app, "step")
    if region is not None:
        pictures.take(picture, shows, region)
    return sentences(read), buttons_of(read)


def step_expected(held: dict[str, Any]) -> tuple[list[str], list[str]]:
    """The sentences and the buttons the window holds, by what the app
    says it holds (app.Tray writes it down): each row's name, the line
    under it, and its mark or its button."""
    said = [str(held.get("heading"))]
    if held.get("text"):
        said.append(str(held["text"]))
    if held.get("proof"):
        said += STEP_PROOF
    pressed = []
    for row in held.get("rows", []):
        said.append(str(row["name"]))
        if row["line"]:
            said.append(str(row["line"]))
        if row["done"]:
            said.append(str(row["done"]))
        else:
            pressed.append(str(row["button"]))
    return said, [*pressed, *[str(title) for title in held.get("buttons", [])]]


def check_the_step(app: App, pictures: Pictures) -> None:
    """The first run, from its first window to Done, in a copy of the app
    whose own `autogpt-shim` is the stand-in: the sign-in, the connection
    and what macOS answers are the check's, and everything the app does
    with them is the app's own.

    Sign in is pressed, and the window stays; the Mac connects, and the
    same window holds the step; a row's button has macOS asked, or opens
    System Settings on the row's own page (for real); a row changes by
    itself once macOS says yes; the app is ended as macOS ends it for
    screen recording, and comes back on the rows that are left; and once
    nothing is left the window shows a picture, and Done ends it. Then
    something is taken back: the icon is marked, and the window is back
    on that row.

    Nobody answers a question of macOS's here, and macOS quits and reopens
    nothing: those are a person's, at a Mac."""
    states = sorted(path.name for path in (app.own / "state").iterdir() if path.is_dir())
    if len(states) != 1:
        expect(False, f"the app keeps one connection's state ({states})")
        return
    copy = app.scratch / "with-a-step" / MAC_APP
    shutil.copytree(app.app, copy, symlinks=True)
    shim = copy / "Contents" / "MacOS" / NAME
    # The real one stays beside it, for the looks that are made for real.
    shim.rename(shim.with_name(f"{NAME}.real"))
    shim.write_text(STAND_IN_THAT_LOOKS, encoding="utf-8")
    shim.chmod(0o755)
    looks = Looks(app.scratch / "looks")
    stood = App(copy, app.scratch, app.env, app.work, own=app.scratch / "own-with-a-step")
    stood.env["AUTOGPT_CHECK_LOOKS"] = str(looks.folder)
    where = stood.own / "state" / states[0]
    for folder in (stood.own, where.parent, where):
        folder.mkdir(mode=0o700)
    stood.stand_in.unlink(missing_ok=True)
    entry = stood.home / LOGIN_AGENT
    entry.unlink(missing_ok=True)
    picture = a_small_picture(app.scratch)
    expect(picture is not None, "a picture of the screen can be taken, for the proof's stand-in")
    try:
        stood.start()
        if not until(stood.stand_in.is_file, 60):
            expect(False, "the app starts the program beside it for its connection")
            return
        pid = int(stood.stand_in.read_text(encoding="ascii").strip())
        with Connection(where, pid) as says_it:
            says_it.say(phase="stopped", why="signed_out", signed_in=False)
            # From a folder that is no Applications folder: the window
            # says nothing of starting at login.
            first = first_window(
                stood,
                pictures,
                FIRST_WINDOW_ELSEWHERE,
                "19-first-window-before-the-sign-in",
                "the first window, before Sign in is pressed (a stand-in for the connection)",
            )
            was = first[0][2] if first and len(first[0]) >= 3 else ""

            (looks.folder / "signing-in").write_bytes(b"")
            pressed = stood.press("Sign in")
            stays = until(lambda: stood.step_said().get("lead") == SIGNING_IN, 30)
            held = stood.step_said()
            expect(
                pressed.returncode == 0 and stays and "dialog" not in stood.said(),
                f"Sign in is pressed, and the window stays and says that the sign-in is in "
                f"the browser ({pressed.stderr.strip()!r}, {held})",
            )
            expect(
                held.get("buttons") == ["Not now"]
                and held.get("heading") == FIRST_WINDOW_ELSEWHERE[0],
                f"it is the first window still, and Sign in is not offered twice ({held})",
            )
            said, buttons = step_window(
                stood,
                pictures,
                "20-first-window-while-signing-in",
                "the same window after Sign in was pressed, while the sign-in is in the browser",
            )
            expect(
                said == [FIRST_WINDOW_ELSEWHERE[0], SIGNING_IN, *FIRST_WINDOW_ELSEWHERE[2:]]
                and buttons == ["Not now"],
                f"VoiceOver reads the window as it was, with where the sign-in stands in "
                f"place of its first sentence ({said}, {buttons})",
            )

            # The sign-in is made, and the Mac connects: a connection that
            # goes without computer use, as one does that macOS has
            # allowed nothing yet.
            (looks.folder / "signing-in").unlink()
            says_it.say(computer_use_problem="accessibility+screen_recording")
            went_on = until(lambda: stood.step_said().get("heading") == STEP_HEADING, 60)
            held = stood.step_said()
            expect(
                went_on,
                f"connected, the window goes on to what macOS has to allow, by itself ({held})",
            )
            if not went_on:
                return
            rows_held = [(row["name"], row["button"]) for row in held["rows"]]
            expect(
                held["text"] == STEP_TEXT
                and rows_held == [(name, "Ask now") for name in STEP_ROWS]
                and held["buttons"] == STEP_BUTTONS
                and held["done_enabled"] is False,
                f"it has a row for each of the four, each with Ask now, and Done can't be "
                f"pressed yet ({held})",
            )
            said, buttons = step_window(
                stood,
                pictures,
                "21-step-nothing-allowed-yet",
                "the step, in the first window's place, once the Mac is connected "
                "(a stand-in for what macOS allows)",
            )
            expect(
                (said, buttons) == step_expected(held),
                f"VoiceOver reads the step from its heading down, row by row ({said}, {buttons})",
            )
            spoken = stood.buttons_said()[: len(STEP_ROWS)]
            expect(
                spoken == [f"Ask now: {name}" for name in STEP_ROWS],
                f"VoiceOver says of each row's button what it does and for which row "
                f"({spoken})",
            )
            now = stood.window()
            at = now[0][2] if now and len(now[0]) >= 3 else ""
            expect(
                bool(was) and was.split(",")[1] == at.split(",")[1],
                f"it is the same window: its top edge is where the first window's was "
                f"({was!r}, {at!r})",
            )
            menu = stood.menu_said()
            expect(
                STEP_ENTRY in menu
                and not any("Computer use is not working" in row for row in menu),
                f"the menu has the way back to the window, in place of the sentence that "
                f"named a switch ({menu})",
            )

            # A row's button: macOS is asked, and from then on the row
            # opens System Settings on its own page.
            pressed = stood.press_said(f"Ask now: {STEP_ROWS[0]}")
            asked = until(lambda: looks.asked("ask-control") == 1, 30)
            opens = until(lambda: stood.step_rows()["control"]["button"] == "Open Settings", 30)
            expect(
                pressed.returncode == 0 and asked and opens,
                f"Ask now on the first row has macOS asked, once, and the row then offers "
                f"Open Settings ({pressed.stderr.strip()!r}, {looks.asked('ask-control')}, "
                f"{stood.step_rows().get('control')})",
            )
            pressed = stood.press_said(f"Open Settings: {STEP_ROWS[0]}")
            on_page = until(lambda: settings_page() == SETTINGS_PAGES["control"], 60)
            expect(
                pressed.returncode == 0 and on_page,
                f"Open Settings opens System Settings on {SETTINGS_PAGES['control']} "
                f"({pressed.stderr.strip()!r}, {settings_page()!r})",
            )
            time.sleep(2)
            beside = stood.window()
            at_left = beside[0][2].split(",")[0] if beside and len(beside[0]) >= 3 else ""
            expect(
                at_left.isdigit() and int(at_left) <= 40,
                f"once a row's button was pressed the window stands at the screen's left "
                f"edge, out of the way of the switch ({beside[0][2] if beside else None!r})",
            )
            pictures.take(
                "22-step-beside-system-settings",
                "System Settings, opened by the row's button on the row's own page, with the "
                "step beside it at the screen's edge",
            )
            osascript(_QUIT_SETTINGS, seconds=30)

            # macOS says yes: nothing is pressed.
            looks.say(accessibility=True)
            by_itself = until(lambda: stood.step_rows()["control"]["done"] == "Working", 30)
            row = stood.step_rows()["control"]
            expect(
                by_itself and row["line"] == STEP_CHECKED and row["button"] == "",
                f"the row changes by itself once macOS says yes, and says how it was checked "
                f"({row}; proofs asked for: {looks.asked('prove')})",
            )
            held = stood.step_said()
            said, buttons = step_window(
                stood,
                pictures,
                "23-step-first-row-working",
                "the first row done and checked, with nothing pressed for it",
            )
            expect(
                (said, buttons) == step_expected(held),
                f"VoiceOver reads the row's mark and its line ({said}, {buttons})",
            )

            # The second switch goes on, and macOS quits the app, as it
            # does for screen recording (Quit & Reopen): the app is ended
            # with the window up.
            stood.press_said(f"Ask now: {STEP_ROWS[1]}")
            until(lambda: looks.asked("ask-see") == 1, 30)
            looks.say(picture, screen_recording=True)
            nudged = until((where / "look-again").is_file, 30)
            expect(
                nudged,
                "once macOS allows both, the app asks its connection to look at once, for "
                "the chat a person opens next",
            )
            (where / "look-again").unlink(missing_ok=True)
            assert stood.running is not None
            stood.running.terminate()
            exited = stood.running.wait(60)
            print(f"note  the app, ended as macOS ends it, exited with {exited}", flush=True)
            expect(
                until(lambda: stood.left_running() == [], 60),
                f"ended with the window up, the app leaves nothing running "
                f"({stood.left_running()})",
            )

        # Opened again, as macOS reopens it.
        stood.stand_in.unlink(missing_ok=True)
        stood.says.unlink(missing_ok=True)
        stood.start()
        if not until(stood.stand_in.is_file, 60):
            expect(False, "opened again, the app starts its connection")
            return
        pid = int(stood.stand_in.read_text(encoding="ascii").strip())
        with Connection(where, pid) as says_it:
            back = until(lambda: stood.step_said().get("heading") == STEP_HEADING, 60)
            held = stood.step_said()
            expect(
                back and "dialog" not in stood.said(),
                f"opened again, the app comes back on the step by itself, with no first "
                f"window before it ({list(stood.said())}, {held})",
            )
            if not back:
                return
            done = {need: row["done"] for need, row in stood.step_rows().items()}
            left = {need: row["button"] for need, row in stood.step_rows().items()}
            expect(
                done == {"control": "Working", "see": "Working", "folders": "", "scripts": ""}
                and (left["folders"], left["scripts"]) == ("Ask now", "Ask now"),
                f"the two rows macOS has allowed are done, and the two that are left can "
                f"be asked for ({done}, {left})",
            )
            said, buttons = step_window(
                stood,
                pictures,
                "24-step-back-after-the-app-was-reopened",
                "the app opened again after it was ended with the step up: the rows that "
                "are left, and no first window",
            )
            expect(
                (said, buttons) == step_expected(held),
                f"VoiceOver reads the rows that are left ({said}, {buttons})",
            )

            # The folders are allowed, and scripts are answered No. What
            # macOS says of each is there to be found only once it was
            # asked: the app must not look before.
            time.sleep(2 * 2.5)
            expect(
                (stood.step_rows()["folders"]["button"], stood.step_rows()["scripts"]["button"])
                == ("Ask now", "Ask now"),
                f"with nothing pressed, the two rows stay as they are ({stood.step_rows()})",
            )
            looks.answer("ask-folders", folders=True)
            pressed = stood.press_said(f"Ask now: {STEP_ROWS[2]}")
            allowed = until(lambda: stood.step_rows()["folders"]["done"] == "Allowed", 30)
            expect(
                pressed.returncode == 0 and allowed and looks.asked("ask-folders") == 1,
                f"Ask now on the third row has macOS asked for the folders, and the row is "
                f"done once it allows them ({pressed.stderr.strip()!r}, "
                f"{looks.asked('ask-folders')}, {stood.step_rows().get('folders')})",
            )
            looks.say(folders=True)
            looks.answer("ask-scripts", scripts=False)
            pressed = stood.press_said(f"Ask now: {STEP_ROWS[3]}")
            refused = until(lambda: stood.step_rows()["scripts"]["button"] == "Open Settings", 30)
            looks.say(scripts=False)
            row = stood.step_rows()["scripts"]
            expect(
                refused and "switch on System Events for AutoGPT under Automation" in row["line"],
                f"a No to macOS's question is a switch the row names and opens ({row})",
            )
            held = stood.step_said()
            said, buttons = step_window(
                stood,
                pictures,
                "25-step-scripts-answered-no",
                "the fourth row where macOS's question was answered No: its switch, and the "
                "button that opens it",
            )
            expect(
                (said, buttons) == step_expected(held),
                f"VoiceOver reads the row's switch ({said}, {buttons})",
            )
            pressed = stood.press_said(f"Open Settings: {STEP_ROWS[3]}")
            on_page = until(lambda: settings_page() == SETTINGS_PAGES["scripts"], 60)
            expect(
                pressed.returncode == 0 and on_page and looks.asked("ask-scripts") == 1,
                f"its button opens System Settings on {SETTINGS_PAGES['scripts']}, and macOS, "
                f"which has its answer, is asked no second time "
                f"({pressed.stderr.strip()!r}, {settings_page()!r}, {looks.asked('ask-scripts')})",
            )
            osascript(_QUIT_SETTINGS, seconds=30)

            # Switched on there: nothing is left.
            looks.say(scripts=True)
            finished = until(lambda: stood.step_said().get("heading") == STEP_DONE_HEADING, 30)
            held = stood.step_said()
            expect(
                finished
                and held.get("done_enabled") is True
                and held.get("buttons") == ["Done"]
                and held.get("proof") is True
                and held.get("picture_bytes") == len(picture or b""),
                f"once nothing is left the window has the picture that was taken, and Done "
                f"({ {name: held.get(name) for name in ('heading', 'buttons', 'proof')} }, "
                f"{held.get('picture_bytes')} bytes)",
            )
            said, buttons = step_window(
                stood,
                pictures,
                "26-step-all-done-with-the-picture",
                "nothing left: every row with its mark, and a small picture of this screen "
                "(a stand-in for the driver's)",
            )
            expect(
                (said, buttons) == step_expected(held),
                f"VoiceOver reads the two lines beside the picture, and each row's mark "
                f"({said}, {buttons})",
            )
            kept = [
                path.name
                for path in [*stood.own.rglob("*"), *stood.home.rglob("*.png")]
                if path.is_file() and picture is not None and picture[:64] in path.read_bytes()
            ]
            expect(kept == [], f"the picture is in no file of the app's ({kept})")
            pressed = stood.press("Done")
            gone = until(lambda: not stood.step_said(), 30)
            expect(
                pressed.returncode == 0 and gone and STEP_ENTRY not in stood.menu_said(),
                f"Done ends the step: the window goes, and the menu's entry with it "
                f"({pressed.stderr.strip()!r}, {stood.menu_said()})",
            )
            says_it.say()

            # macOS takes one back. A chat's check finds it gone, and the
            # connection says so.
            looks.say(accessibility=False)
            says_it.say(computer_use_problem="accessibility")
            lost = until(lambda: stood.said().get("attention") is True, 60)
            reopened = until(lambda: stood.step_said().get("heading") == STEP_HEADING, 30)
            row = stood.step_rows().get("control", {})
            expect(
                lost and reopened and row.get("button") == "Open Settings",
                f"what macOS took back reopens the window on its row "
                f"({stood.said().get('attention')}, {row})",
            )
            expect(
                str(stood.said().get("tooltip", "")).endswith(f"\n{STEP_LOST}")
                and STEP_ENTRY in stood.menu_said(),
                f"and the icon says what its mark is for ({stood.said().get('tooltip')!r})",
            )
            found = stood.find_icon()
            if found is not None:
                pictures.take(
                    "27-menu-bar-icon-with-its-mark",
                    "the icon where macOS took back something it had allowed",
                    around(found, wide=420, high=60),
                )
                expect(
                    any(STEP_LOST in said for said in found[2:4]),
                    f"VoiceOver is told what the mark is for ({found[2:4]})",
                )
            step_window(
                stood,
                pictures,
                "28-step-reopened-on-the-row-that-was-lost",
                "the window, reopened by itself on the row macOS took back",
            )
            pressed = stood.press("Not now")
            gone = until(lambda: not stood.step_said(), 30)
            unmarked = until(lambda: "attention" not in stood.said(), 30)
            expect(
                pressed.returncode == 0 and gone and unmarked and STEP_ENTRY in stood.menu_said(),
                f"Not now closes it and takes the mark away, and the menu keeps the way "
                f"back ({pressed.stderr.strip()!r}, {stood.menu_said()})",
            )

            check_the_step_for_real(stood, looks, pictures)

            answered, ended = stood.quit()
            expect(
                (answered, ended) == (0, 0),
                f"the app quits after the step (asked: {answered}, it: {ended})",
            )
        check_the_step_after_an_update(stood, looks, where, pictures)
    finally:
        stood.end()
        osascript(_QUIT_SETTINGS, seconds=30)
        for line in stood.left_running():
            subprocess.run(["/bin/kill", "-9", line.split()[0]], check=False)


def check_the_step_after_an_update(
    stood: App, looks: Looks, where: Path, pictures: Pictures
) -> None:
    """The app started as another program than the one its answers were
    kept for, which is what an update is to macOS while the app is not
    signed with an identity that stays. Everything was allowed before.

    The app must ask macOS nothing by itself: a folder listed, or a script
    run, would put macOS's question up at a start nobody is at. So the
    rows for the folders and for scripts are as never asked, until their
    buttons are pressed, and every look the app made was one that can
    have macOS ask nothing. Nothing was taken back, so nothing opens by
    itself and the icon has no mark."""
    kept = stood.own / "tray" / "step.json"
    held = read_json(kept)
    expect(
        isinstance(held.get("program"), str) and len(held["program"]) == 64,
        f"the app keeps which program macOS's answers were for "
        f"({ {name: held.get(name) for name in ('program', 'asked', 'folders', 'scripts')} })",
    )
    everything = ["control", "folders", "scripts", "see"]
    held.update(
        program="the-version-before",
        answered="Done",
        up=False,
        asked=everything,
        had=everything,
        folders=True,
        scripts=True,
    )
    kept.write_text(json.dumps(held), encoding="utf-8")
    # macOS allows the first two. Of the folders and of scripts it says
    # nothing to a look that does not ask.
    looks.say(accessibility=True, screen_recording=True)
    looks.forget("folders", "scripts")
    before = len(looks.lines())
    stood.stand_in.unlink(missing_ok=True)
    stood.says.unlink(missing_ok=True)
    stood.start()
    if not until(stood.stand_in.is_file, 60):
        expect(False, "started as after an update, the app starts its connection")
        return
    pid = int(stood.stand_in.read_text(encoding="ascii").strip())
    with Connection(where, pid):
        offered = until(lambda: STEP_ENTRY in stood.menu_said(), 60)
        time.sleep(3)
        expect(
            offered and not stood.step_said() and "attention" not in stood.said(),
            f"after an update the menu has the way to the window, and nothing opens or is "
            f"marked by itself: nothing was taken back ({stood.menu_said()}, "
            f"{list(stood.said())})",
        )
        if stood.find_icon() is None:
            expect(False, "the app's icon is in the menu bar, for its entry to be chosen")
            return
        stood.choose_in_the_menu(STEP_ENTRY, stood.open_menu())
        want = {
            "control": ("Working", ""),
            "see": ("Working", ""),
            "folders": ("", "Ask now"),
            "scripts": ("", "Ask now"),
        }

        def rows_now() -> dict[str, tuple[str, str]]:
            return {
                need: (str(row["done"]), str(row["button"]))
                for need, row in stood.step_rows().items()
            }

        settled = until(lambda: rows_now() == want, 60)
        expect(
            settled,
            f"the first two rows are as macOS has them, and the folders and scripts are to "
            f"be asked for again ({rows_now()})",
        )
        step_window(
            stood,
            pictures,
            "30-step-after-an-update",
            "the app started as after an update, with everything allowed before: the two "
            "rows macOS can't be asked about without a question are to be asked for again",
        )
        time.sleep(2 * 2.5)
        since = looks.lines()[before:]
        expect(
            bool(since) and set(since) <= {"grants -", "prove -"},
            f"and every look the app made by itself was one that can have macOS ask nothing "
            f"({sorted(set(since))}, {len(since)} looks)",
        )
        held = read_json(kept)
        expect(
            held.get("program") not in (None, "the-version-before")
            and held.get("asked") == []
            and (held.get("folders"), held.get("scripts")) == (None, None),
            f"what was kept for the program before is not this one's "
            f"({ {name: held.get(name) for name in ('asked', 'folders', 'scripts')} })",
        )
        stood.press("Not now")
        until(lambda: not stood.step_said(), 30)
        answered, ended = stood.quit()
        expect(
            (answered, ended) == (0, 0),
            f"the app quits after that (asked: {answered}, it: {ended})",
        )


def check_the_step_for_real(stood: App, looks: Looks, pictures: Pictures) -> None:
    """The same window with nothing standing in for macOS or the driver:
    each look is made by the app's real program, which asks macOS for
    real, starts the driver the app comes with, reads the front window
    through accessibility and takes a picture of this screen.

    What macOS allows here is what it allows the build machine's own
    shell, which started the check: so this shows that the real thing
    runs and what the window makes of it, and not a person's yes."""
    shim = stood.program.with_name(f"{NAME}.real")
    direct = run(
        [str(shim), "--packaged-helper", "macos-look", "prove", "-", "-"],
        env=stood.env,
        cwd=stood.work,
    )
    lines = direct.stdout.splitlines()
    try:
        proved = json.loads(lines[-1]) if lines else {}
    except ValueError:
        proved = {}
    shown = {name: value for name, value in proved.items() if name != "picture"}
    expect(
        direct.returncode == 0 and isinstance(proved.get("accessibility"), bool),
        f"the app's own program asks macOS what it allows, and the driver proves it "
        f"(exit {direct.returncode}: {shown}, a picture of "
        f"{len(base64.b64decode(proved.get('picture', '')))} bytes; "
        f"{direct.stderr.strip()[-300:] if direct.returncode else ''})",
    )
    if direct.returncode != 0 or not isinstance(proved.get("accessibility"), bool):
        return
    # The look the app makes by itself, for real: macOS's two answers, and
    # of scripts what macOS says to a call that asks no person. Nothing of
    # the folders, which it is not told to list.
    quiet = run(
        [str(shim), "--packaged-helper", "macos-look", "grants", "-", "-"],
        env=stood.env,
        cwd=stood.work,
    )
    try:
        told = json.loads(quiet.stdout.splitlines()[-1])
    except (ValueError, IndexError):
        told = None
    expect(
        quiet.returncode == 0
        and isinstance(told, dict)
        and {"accessibility", "screen_recording"}
        <= set(told)
        <= {"accessibility", "screen_recording", "scripts", "scripts_unasked"},
        f"the look nobody presses for asks macOS, for real, only what it answers with nobody "
        f"asked: its two answers, and what it says of scripts, which here is "
        f"{ {name: told[name] for name in ('scripts', 'scripts_unasked') if name in told} if isinstance(told, dict) else None} "
        f"(exit {quiet.returncode}: {told})",
    )
    # The window first, by the menu's entry, and then the real looks: it
    # looks every two seconds while it is up, and its rows follow.
    if stood.find_icon() is None:
        expect(False, "the app's icon is in the menu bar, for its entry to be chosen")
        return
    chosen = stood.choose_in_the_menu(STEP_ENTRY, stood.open_menu())
    up = until(lambda: bool(stood.step_said().get("rows")), 60)
    expect(
        chosen.returncode == 0 and up,
        f"the menu's entry brings the window back ({chosen.stderr.strip()!r}, {stood.menu_said()})",
    )
    if not up:
        return

    def mark(allowed: object, done: object) -> str:
        return "Working" if done is True else "Allowed" if allowed is True else ""

    want = {
        "control": mark(proved.get("accessibility"), proved.get("read_a_window")),
        "see": mark(proved.get("screen_recording"), proved.get("took_a_picture")),
    }

    def marks() -> dict[str, str]:
        held = stood.step_rows()
        return {need: str(held.get(need, {}).get("done")) for need in want}

    looks.for_real(True)
    try:
        settled = until(lambda: marks() == want, 120)
        expect(
            settled,
            f"asked for real, the window's first two rows say what the real proof found "
            f"({marks()}, the proof: {shown})",
        )
        held = stood.step_said()
        step_window(
            stood,
            pictures,
            "29-step-with-macos-asked-for-real",
            "the step with nothing standing in for macOS or the driver: what the build "
            "machine's own shell is allowed",
        )
        if held.get("proof"):
            expect(
                int(held.get("picture_bytes", 0)) > 1000,
                f"and the picture in it is one the driver took of this screen "
                f"({held.get('picture_bytes')} bytes)",
            )
    finally:
        looks.for_real(False)
        for title in ("Not now", "Done"):
            if title in stood.step_said().get("buttons", []):
                stood.press(title)
                break
        until(lambda: not stood.step_said(), 30)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("archive", type=Path)
    parser.add_argument("--max-megabytes", type=float, default=MAX_MEGABYTES)
    parser.add_argument(
        "--release",
        metavar="TAG",
        help="the release the build was made for (build_standalone.py --release)",
    )
    parser.add_argument(
        "--pictures", type=Path, metavar="FOLDER", help="where the pictures of the app go"
    )
    args = parser.parse_args()
    release: str | None = args.release
    if release is not None and not RELEASE_TAG.fullmatch(release):
        parser.error(f"{release!r} is not a release's tag as a build records one")
    if sys.platform != "darwin":
        raise SystemExit("The Mac's app is checked on a Mac.")
    archive: Path = args.archive.resolve()
    if archive.name != app_archive_name(TARGET):
        raise SystemExit(f"{archive.name} is not named {app_archive_name(TARGET)}")
    version = pyproject_version()
    megabytes = archive.stat().st_size / 1_000_000
    expect(
        megabytes <= args.max_megabytes,
        f"the download is {megabytes:.1f} MB, within {args.max_megabytes:g} MB",
    )
    pictures = Pictures(args.pictures.resolve() if args.pictures else None)
    scratch = Path(tempfile.mkdtemp(prefix="autogpt-app-check-")).resolve()
    try:
        unpacked = scratch / "unpacked"
        subprocess.run(["/usr/bin/ditto", "-x", "-k", str(archive), str(unpacked)], check=True)
        expect(
            sorted(path.name for path in unpacked.iterdir()) == [MAC_APP],
            f"the download holds one thing, {MAC_APP}",
        )
        app = unpacked / MAC_APP
        check_files(app, release)
        env, at_home, work, marker = hostile_environment(scratch)
        check_the_shim_inside(app, version, release, env, work)
        # As a person keeps it: in the account's own Applications folder.
        kept = Path(at_home["HOME"]) / "Applications" / MAC_APP
        kept.parent.mkdir(parents=True)
        shutil.copytree(app, kept, symlinks=True)
        opened = App(kept, scratch, at_home, work)
        before = len(failures)
        try:
            check_first_start(opened, pictures)
            check_a_later_start(opened)
            check_with_a_connection(opened, pictures)
            check_the_step(opened, pictures)
            check_beside_a_terminals_entry(opened, pictures)
            check_beside_an_entry_under_the_earlier_label(opened, pictures)
            check_what_the_app_says(opened, pictures)
            check_a_first_start_beside_a_terminals_entry(kept, pictures, scratch, at_home, work)
            # The app's address has one folder for its state, named after
            # the address: another account's is named the same.
            addresses = [path.name for path in (opened.own / "state").iterdir() if path.is_dir()]
            expect(len(addresses) == 1, f"the app keeps one address's state ({addresses})")
            if len(addresses) == 1:
                check_beside_a_terminals_connection(
                    kept, pictures, scratch, at_home, work, addresses[0]
                )
            check_outside_the_applications_folders(app, pictures, scratch, at_home, work)
            check_moved_aside(app, pictures, scratch, at_home, work)
        finally:
            opened.end()
            if len(failures) > before:
                for log in sorted(opened.home.rglob("*.log")):
                    text = log.read_text(encoding="utf-8", errors="replace")
                    print(f"--- {log.name}\n{text[-4000:]}", flush=True)
        expect(not marker.exists(), "nothing of this machine's Python settings was read")
    finally:
        pictures.close()
        shutil.rmtree(scratch, ignore_errors=True)

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as file:
            file.write(f"### {archive.name}\n\n{megabytes:.1f} MB, sha256 `{sha256(archive)}`\n\n")
    if failures:
        raise SystemExit(f"\n{len(failures)} check(s) failed:\n- " + "\n- ".join(failures))
    print(f"\n{archive.name}: every check passed ({megabytes:.1f} MB)")


if __name__ == "__main__":
    main()
