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

macOS only, on Apple silicon.
"""

from __future__ import annotations

import argparse
import json
import os
import plistlib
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
# The version of the file a daemon says where it stands in (STATE_VERSION
# in autogpt_local_executor/local_state.py).
STATE_VERSION = 1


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

    def __init__(self, app: Path, scratch: Path, at_home: dict[str, str], work: Path) -> None:
        self.app, self.scratch, self.work = app, scratch, work
        self.program = app / "Contents" / "MacOS" / MAC_APP_PROGRAM
        self.own = scratch / "own"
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


class Pictures:
    """The pictures the check takes, into one folder, each with a line of
    what it shows."""

    def __init__(self, folder: Path | None) -> None:
        self.folder = folder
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
            "# The Mac app, on the build machine's desktop\n\n"
            "Taken by scripts/check_macos_app.py, with nobody at the machine. The app is "
            "started for a platform nothing answers at. The pictures of a connection are "
            "made with a stand-in for the connection, which the check writes the state of.\n\n"
            + listed,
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


def check_first_start(app: App, pictures: Pictures) -> None:
    """The first start on an account: the window, the icon, the menu,
    start at login, and quitting."""
    where = "the app"
    started = app.start()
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
        switches = {label: app.row_said(label) for label in ("Computer use", "Commands")}
        expect(
            switches == {"Computer use": (True, True), "Commands": (True, True)},
            f"{where}'s menu has computer use and commands ticked from the start ({switches})",
        )
        # The first start turns start at login on, with the account's own
        # entry, which names this copy of the app and its options.
        entry = app.home / LOGIN_AGENT
        expect(
            until(lambda: app.row_said("Start at login") == (True, True), 30) and entry.is_file(),
            f"{where}'s first start turned start at login on "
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
            until(lambda: "dialog" in app.said(), 30),
            f"{where}'s first start shows a window ({list(app.said())})",
        )
        dialog = app.said().get("dialog") or {}
        expect(
            (dialog.get("heading"), dialog.get("buttons")) == (FIRST_WINDOW[0], FIRST_BUTTONS),
            f"the window is headed {FIRST_WINDOW[0]!r} and has {FIRST_BUTTONS} "
            f"({dialog.get('heading')!r}, {dialog.get('buttons')!r})",
        )
        # Up, and drawn: a moment for the window server.
        time.sleep(3)
        read = app.window()
        for line in read:
            print("note  window: " + " | ".join(line), flush=True)
        if read and len(read[0]) >= 3 and read[0][0] == "window":
            try:
                left, top, width, height = (int(float(part)) for part in read[0][2].split(","))
                region: tuple[int, int, int, int] | None = (
                    left - 40,
                    top - 40,
                    width + 80,
                    height + 80,
                )
            except ValueError:
                region = None
        else:
            region = None
        pictures.take("1-first-window-on-the-desktop", "the first start: the whole screen")
        if region is not None:
            pictures.take("2-first-window", "the first start's window", region)
        # macOS has the window's own title among what the window holds.
        texts = [line[2] for line in read if len(line) >= 3 and line[0] == "AXStaticText"]
        expect(
            [text for text in texts if text in FIRST_WINDOW] == FIRST_WINDOW
            and set(texts) - set(FIRST_WINDOW) <= {"AutoGPT"},
            f"VoiceOver reads the window's sentences, in order, and nothing else ({texts})",
        )
        buttons = [line[1] for line in read if len(line) >= 2 and line[0] == "AXButton"]
        expect(
            [name for name in buttons if name in FIRST_BUTTONS] == FIRST_BUTTONS,
            f"VoiceOver reads the window's buttons, {FIRST_BUTTONS} ({buttons})",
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

        pressed = app.press("Not now")
        expect(
            pressed.returncode == 0 and until(lambda: "dialog" not in app.said(), 30),
            f"Not now closes the window ({pressed.stderr.strip()!r})",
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
        answered, ended = app.quit()
        expect(
            (answered, ended) == (0, 0) and not app.says.exists(),
            f"{where} quits when asked, with exit 0 (asked: {answered}, it: {ended})",
        )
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
    chosen = app.choose("Start at login")
    try:
        opened.wait(20)
    except subprocess.TimeoutExpired:
        opened.kill()
        opened.wait()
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
    started = app.start()
    try:
        expect(
            app.settles("Not signed in.") and app.said().get("pid") == started.pid,
            f"the app starts a second time ({app.said().get('tooltip')!r})",
        )
        time.sleep(3)
        expect(
            "dialog" not in app.said() and app.window() == [],
            f"a later start shows no window ({app.said().get('dialog')}, {app.window()})",
        )
        expect(
            app.row_said("Start at login") == (False, True),
            f"start at login is as it was left, off ({app.row_said('Start at login')})",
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
        answered, ended = app.quit()
        expect((answered, ended) == (0, 0), f"it quits when asked (asked: {answered}, it: {ended})")
    finally:
        app.end()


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
        up = until(lambda: bool(app.window()), 60)
        expect(up, "with a config file that is not there, the app says so in an alert")
        if not up:
            # What the app does have, for whoever reads this log.
            has = osascript(_HAS.format(pid=app.pid()))
            print(f"note  the app has: {has.stdout.strip()!r} {has.stderr.strip()!r}", flush=True)
        time.sleep(2)
        read = app.window()
        for line in read:
            print("note  alert: " + " | ".join(line), flush=True)
        texts = [line[2] for line in read if len(line) >= 3 and line[0] == "AXStaticText"]
        buttons = [line[1] for line in read if len(line) >= 2 and line[0] == "AXButton"]
        expect(
            [text for text in texts if text in ("AutoGPT", CANT_START)] == ["AutoGPT", CANT_START]
            and "OK" in buttons,
            f"VoiceOver reads the alert: the app's name, what keeps it from starting, and OK "
            f"({texts}, {buttons})",
        )
        region = None
        if read and len(read[0]) >= 3 and read[0][0] == "window":
            try:
                left, top, width, height = (int(float(part)) for part in read[0][2].split(","))
                region = (left - 40, top - 40, width + 80, height + 80)
            except ValueError:
                region = None
        pictures.take(
            "9-what-the-app-says",
            "how the app says something: here, that a setting keeps it from starting",
            region,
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


class Connection:
    """What the stand-in's connection says of itself, written again every
    few seconds as a daemon writes it: a state that is not written again
    is one the app stops believing."""

    def __init__(self, where: Path, pid: int) -> None:
        self.where, self.pid = where, pid
        self.more: dict[str, Any] = {}
        self._closed = threading.Event()
        self._thread = threading.Thread(target=self._keep, name="stand-in-state", daemon=True)

    def say(self, **more: Any) -> None:
        self.more = more
        self._write()

    def _write(self) -> None:
        held = json.dumps(connection(self.pid, time.time(), **self.more)).encode("utf-8")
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
        opened = App(app, scratch, at_home, work)
        before = len(failures)
        try:
            check_first_start(opened, pictures)
            check_a_later_start(opened)
            check_with_a_connection(opened, pictures)
            check_what_the_app_says(opened, pictures)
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
