"""The Mac's app: the icon in the menu bar (tray.macos), what it says in
the Mac's manner (tray.model), and how it is built and proved.

What decides anything is plain data, and is tested on every OS: the order
of the menu, the first window's sentences, a menu's rows, the entry that
starts the app at login, the build's description, what the check on the
build machine expects. The calls into AppKit are tested on a Mac, where
the test jobs make them for real: the menu's rows and the window's parts
as AppKit holds them, which is what a person sees and VoiceOver reads."""

from __future__ import annotations

import contextlib
import fnmatch
import functools
import hashlib
import importlib
import inspect
import itertools
import json
import os
import plistlib
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any, get_args

import pytest

from autogpt_local_executor import install, local_state, packaged, supervise
from autogpt_local_executor.local_state import STOPPED, State
from autogpt_local_executor.tray import app, hooks, macos, model, step
from autogpt_local_executor.tray.app import CantStartAtLogin
from autogpt_local_executor.tray.model import (
    Action,
    Allowed,
    Asked,
    Entry,
    Facts,
    Icon,
    Manner,
    View,
    view,
    welcome,
)
from autogpt_local_executor.tray.step import Found, Need
from autogpt_local_executor.tray.walk import Shown
from tests.test_tray_app import (
    ARGUMENTS,
    _a_desk_for,
    _daemon_says,
    _Desk,
    _first_start,
    _no_sign_in,
    _the_stand_ins_run,
    _until,
)

ROOT = Path(__file__).resolve().parent.parent
REPOSITORY = ROOT.parent
STANDALONE = ROOT / "packaging" / "standalone"
SPEC = (STANDALONE / "autogpt-shim.spec").read_text(encoding="utf-8")
WORKFLOWS = REPOSITORY / ".github" / "workflows"
on_a_mac = pytest.mark.skipif(sys.platform != "darwin", reason="calls into AppKit")
not_on_windows = pytest.mark.skipif(sys.platform == "win32", reason="POSIX processes")

NOW = 1_700_000_000.0
# Each thing the first start's window can have to say of the two switches.
EVERY_ALLOWED = [
    Allowed(computer_use=computer_use, commands=commands, **in_menu)
    for computer_use in (True, False)
    for commands in (True, False)
    for in_menu in (
        {},
        {"computer_use_in_menu": False},
        {"commands_in_menu": False},
        {"computer_use_in_menu": False, "commands_in_menu": False},
    )
]
# Words only Windows has for where things are, and for the program's parts.
NOT_A_MACS = ("by the clock", "notification area", "start menu", "windows", "this computer")
PARTS = ("shim", "daemon", "executor", "cua-driver", "websocket", "token", "velopack", "setup")
THE_ICON = "choose AutoGPT's icon in the menu bar"
# Where macOS runs a copy of an app that it was not told to trust.
MOVED_ASIDE = (
    "/private/var/folders/zz/T/AppTranslocation/0B5D7B1C/d/AutoGPT.app/Contents/MacOS/AutoGPT"
)


def _state(phase: str, **more: Any) -> State:
    fields: dict[str, Any] = {
        "phase": phase,
        "since": NOW - 600,
        "why": None,
        "signed_in": True,
        "computer_use": True,
        "commands": True,
        "busy": False,
        "last_work_at": None,
        "pid": 1,
        "written_at": NOW,
        "live": phase != STOPPED,
    }
    return State(**{**fields, **more})


def _facts(state: State | None = None, **more: Any) -> Facts:
    facts: dict[str, Any] = {
        "state": state,
        "now": NOW,
        "keeping": True,
        "paused": False,
        "signed_in": True,
        "computer_use": True,
        "start_at_login": True,
        "doing": None,
    }
    return Facts(**{**facts, **more})


CONNECTED = _facts(_state(local_state.CONNECTED))
SIGNED_OUT = _facts(
    _state(STOPPED, why="signed_out", signed_in=None), keeping=False, signed_in=False
)
# Why computer use can't work, by the daemon's word for it: the one whose
# sentence is the longest there is to draw.
PROBLEM = max(local_state.NO_COMPUTER_USE, key=lambda key: len(local_state.NO_COMPUTER_USE[key]))
NOT_WORKING = _facts(_state(local_state.CONNECTED, computer_use_problem=PROBLEM))
UPDATE_WAITS = _facts(_state(local_state.CONNECTED), update="0.12.4")


@pytest.fixture
def scripts(monkeypatch: pytest.MonkeyPatch) -> dict[str, ModuleType]:
    """The build's scripts, imported as they import each other: from their
    own folder."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    names = (
        "build_standalone",
        "check_standalone",
        "check_macos_app",
        "make_macos_icon",
        "pack_windows_setup",
    )
    return {name: importlib.import_module(name) for name in names}


@pytest.fixture
def desk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Desk]:
    """A tray program whose stand-in for the OS's tray is a Mac's."""
    monkeypatch.setattr(supervise, "FIRST_PAUSE_SECONDS", 0.0)
    made = _Desk(tmp_path)
    made.shell.manner = Manner.MAC  # type: ignore[attr-defined]
    made.tray.end()
    made.tray = made.again()
    _the_stand_ins_run(made, monkeypatch)
    yield made
    made.tray.end()


# ── The menu, in the Mac's order ─────────────────────────────────────────────


def test_a_macs_menu_keeps_the_switches_together_and_names_the_app_on_quit() -> None:
    labels = [entry.label for entry in view(CONNECTED, Manner.MAC).menu]

    assert labels == [
        local_state.describe(CONNECTED.state, NOW),
        "",
        "Computer use",
        "Commands",
        "Start at login",
        "",
        "Pause",
        "Sign out",
        "Open logs",
        "",
        "Quit AutoGPT",
    ]
    ticked = [entry.label for entry in view(CONNECTED, Manner.MAC).menu if entry.checked]
    assert ticked == ["Computer use", "Commands", "Start at login"]
    signed_out = [entry.label for entry in view(SIGNED_OUT, Manner.MAC).menu if entry.label]
    assert signed_out[4:6] == ["Pause", "Sign in…"]


@pytest.mark.parametrize("facts", [CONNECTED, SIGNED_OUT, NOT_WORKING, UPDATE_WAITS])
def test_a_macs_menu_holds_what_windows_holds_and_differs_only_in_its_order(facts: Facts) -> None:
    """The states, the entries and what each does are one program's. A Mac
    arranges them its own way and puts the app's name on Quit."""
    mac, windows = view(facts, Manner.MAC), view(facts)

    assert (mac.icon, mac.tooltip) == (windows.icon, windows.tooltip)
    assert view(facts, Manner.WINDOWS) == windows

    def offered(shown: View) -> dict[Action | None, Entry]:
        return {entry.action: entry for entry in shown.menu if entry.action is not None}

    ours, theirs = offered(mac), offered(windows)
    assert ours.keys() == theirs.keys()
    for action, entry in ours.items():
        if action is Action.QUIT:
            assert (entry.label, theirs[action].label) == ("Quit AutoGPT", "Quit")
        else:
            assert entry == theirs[action]
    # What is only text, and its place at the top, is the same.
    said = [entry for entry in mac.menu if entry.label and entry.action is None]
    assert said == [entry for entry in windows.menu if entry.label and entry.action is None]
    top = list(itertools.takewhile(lambda entry: entry.label, mac.menu))
    assert top == list(itertools.takewhile(lambda entry: entry.label, windows.menu))


def test_an_update_that_waits_is_at_the_top_of_a_macs_menu_too() -> None:
    labels = [entry.label for entry in view(UPDATE_WAITS, Manner.MAC).menu]

    assert labels[1:3] == [model.UPDATE_READY, ""]


# ── The first window's sentences ─────────────────────────────────────────────


def test_the_first_window_says_what_the_accepted_picture_has() -> None:
    """Not signed in, nothing turned off, and start at login not turned on
    by this start: the picture the product owner accepted, word for word."""
    said = welcome(signed_in=False, starts_at_login=False, manner=Manner.MAC)

    assert (said.title, said.heading) == ("AutoGPT", "AutoGPT is on this Mac")
    assert said.window == model.Window(
        lead="Sign in to connect it to your AutoGPT account.",
        intro="While Otto is working for you, AutoGPT can:",
        does=(
            "See your screen and control the mouse and keyboard",
            "Read and change files in the folders you choose",
            "Run commands",
        ),
        notes=(f"To turn Computer use or Commands off, {THE_ICON}.",),
    )
    assert said.buttons == ("Sign in", "Not now")


def test_the_windows_three_lines_are_the_ones_the_approval_page_has() -> None:
    """A person reads the window, chooses Sign in, and reads the page that
    asks them to connect this computer: the same three lines on both."""
    page = (
        REPOSITORY
        / "autogpt_platform"
        / "frontend"
        / "src"
        / "app"
        / "(platform)"
        / "auth"
        / "authorize"
        / "components"
        / "ConnectThisComputer.tsx"
    )
    if not page.is_file():
        pytest.skip("the platform's pages are not beside this package")
    text = page.read_text(encoding="utf-8")
    lines = re.findall(r'text:\s*"([^"]+)"', text)

    assert lines == [
        model.MAC_SEES_AND_CONTROLS,
        model.MAC_WORKS_WITH_FILES,
        model.MAC_RUNS_COMMANDS,
    ]


def test_a_first_start_that_turned_start_at_login_on_says_so_under_the_list() -> None:
    said = welcome(signed_in=False, starts_at_login=True, manner=Manner.MAC)

    assert said.window is not None
    assert said.window.notes == (
        f"To turn Computer use or Commands off, {THE_ICON}.",
        "AutoGPT now starts when you log in to this Mac. To turn that off, "
        f"{THE_ICON}, then Start at login.",
    )
    # And where it could not, that, with where to try again: never both.
    could_not = welcome(signed_in=False, starts_at_login=False, could_not=True, manner=Manner.MAC)
    assert could_not.window is not None
    assert could_not.window.notes[1:] == (
        "AutoGPT could not be set to start when you log in to this Mac. To try again, "
        f"{THE_ICON}, then Start at login.",
    )
    assert welcome(
        signed_in=False, starts_at_login=True, could_not=True, manner=Manner.MAC
    ) == welcome(signed_in=False, starts_at_login=True, manner=Manner.MAC)


def test_a_mac_that_is_signed_in_already_is_told_so_and_offered_no_sign_in() -> None:
    said = welcome(signed_in=True, starts_at_login=False, manner=Manner.MAC)

    assert said.window is not None
    assert said.window.lead == "This Mac is signed in to AutoGPT."
    assert said.buttons == ("OK",)
    assert said.heading == "AutoGPT is on this Mac"


@pytest.mark.parametrize(
    ("allowed", "does", "note"),
    [
        (
            Allowed(commands=False),
            [model.MAC_SEES_AND_CONTROLS, model.MAC_WORKS_WITH_FILES],
            f"Commands are off. To turn Computer use or Commands on or off, {THE_ICON}.",
        ),
        (
            Allowed(computer_use=False),
            [model.MAC_WORKS_WITH_FILES, model.MAC_RUNS_COMMANDS],
            f"Computer use is off. To turn Computer use or Commands on or off, {THE_ICON}.",
        ),
        (
            Allowed(computer_use=False, commands=False),
            [model.MAC_WORKS_WITH_FILES],
            f"Computer use and commands are off. To turn Computer use or Commands on, {THE_ICON}.",
        ),
        (
            # Turned off by the Mac's own settings, which the menu can't change.
            Allowed(commands=False, commands_in_menu=False),
            [model.MAC_SEES_AND_CONTROLS, model.MAC_WORKS_WITH_FILES],
            f"Commands are off. To turn Computer use off, {THE_ICON}.",
        ),
        (
            Allowed(computer_use_in_menu=False),
            [model.MAC_SEES_AND_CONTROLS, model.MAC_WORKS_WITH_FILES, model.MAC_RUNS_COMMANDS],
            f"To turn Commands off, {THE_ICON}.",
        ),
        (
            Allowed(
                computer_use=False,
                commands=False,
                computer_use_in_menu=False,
                commands_in_menu=False,
            ),
            [model.MAC_WORKS_WITH_FILES],
            "Computer use and commands are off.",
        ),
    ],
)
def test_the_window_lists_what_is_on_and_says_what_is_off(
    allowed: Allowed, does: list[str], note: str
) -> None:
    """The list holds what a connected Mac lets AutoGPT do, so a switch
    that is off is not on it: it is said off under the list, with the
    entries that turn a switch on or off, where the menu has them."""
    said = welcome(signed_in=False, starts_at_login=False, allowed=allowed, manner=Manner.MAC)

    assert said.window is not None
    assert list(said.window.does) == does
    assert said.window.notes == (note,)


def test_with_both_on_and_fixed_by_the_settings_the_window_names_no_entry() -> None:
    fixed = Allowed(computer_use_in_menu=False, commands_in_menu=False)

    said = welcome(signed_in=False, starts_at_login=False, allowed=fixed, manner=Manner.MAC)

    assert said.window is not None and said.window.notes == ()


def test_the_window_says_why_both_are_off_beside_a_connection_that_cant_be_read() -> None:
    """Of the switches the menu can change, which are the ones held off
    for it. One the Mac's own settings turn off is off for another reason,
    and is still said to be off."""
    why = "AutoGPT couldn't read the settings it was set up with in a terminal"

    def notes(allowed: Allowed) -> tuple[str, ...]:
        said = welcome(
            signed_in=False,
            starts_at_login=False,
            allowed=allowed,
            manner=Manner.MAC,
            service_not_read=True,
        )
        assert said.window is not None
        return said.window.notes

    both_off = Allowed(computer_use=False, commands=False)
    assert notes(both_off) == (
        f"{why}, so computer use and commands are off. To turn Computer use or Commands on, "
        f"{THE_ICON}.",
    )
    fixed_off = Allowed(computer_use=False, commands=False, commands_in_menu=False)
    assert notes(fixed_off) == (
        f"{why}, so computer use is off. Commands are off. To turn Computer use on, {THE_ICON}.",
    )
    neither = Allowed(
        computer_use=False, commands=False, computer_use_in_menu=False, commands_in_menu=False
    )
    assert notes(neither) == ("Computer use and commands are off.",)
    # With nothing off there is nothing to say why of.
    assert notes(Allowed()) == (f"To turn Computer use or Commands off, {THE_ICON}.",)


def test_the_window_says_the_trays_own_reason_start_at_login_could_not_be_set() -> None:
    """The reason says what to do. Without it the window says that it
    could not be set, and where to try again."""
    reason = "AutoGPT can't start at login from where it is now. Move it."

    def notes(**more: Any) -> tuple[str, ...]:
        said = welcome(signed_in=False, manner=Manner.MAC, **more)
        assert said.window is not None
        return said.window.notes

    assert notes(starts_at_login=False, could_not=True, why_not_at_login=reason)[-1] == reason
    assert notes(starts_at_login=False, could_not=True)[-1] == model.MAC_WELCOME_NOT_AT_LOGIN
    # Start at login that is on is said as that, whatever else is given.
    on = notes(starts_at_login=True, could_not=True, why_not_at_login=reason)
    assert on[-1] == model.MAC_WELCOME_AT_LOGIN and reason not in on


def test_windows_dialog_takes_neither_of_the_two() -> None:
    """Windows' dialog leaves why start at login could not be set to the
    menu's entry, and has no entry that can't be read."""
    plain = welcome(signed_in=False, starts_at_login=False, could_not=True)

    assert plain == welcome(
        signed_in=False,
        starts_at_login=False,
        could_not=True,
        why_not_at_login="The options are longer than Windows runs at login.",
        service_not_read=True,
    )


def _every_mac_welcome() -> list[Asked]:
    return [
        welcome(
            signed_in=signed_in,
            starts_at_login=at_login,
            could_not=could_not,
            allowed=allowed,
            manner=Manner.MAC,
            why_not_at_login=why,
            service_not_read=not_read,
        )
        for signed_in in (True, False)
        for at_login in (True, False)
        for could_not in (True, False)
        for allowed in EVERY_ALLOWED
        for why in (None, macos.CANT_FROM_HERE)
        for not_read in (False, True)
    ]


def test_no_word_of_the_macs_window_is_windows_own_or_names_a_part_of_the_program() -> None:
    for said in _every_mac_welcome():
        words = [said.title, said.heading, said.text, *said.buttons]
        assert not [
            word for word in words for other in (*NOT_A_MACS, *PARTS) if other in word.lower()
        ], said.text
        # The one name: where it is named or said to be off, it is computer use.
        assert "screen control" not in " ".join(said.text.lower().split())


def test_the_windows_text_is_its_parts_one_under_the_other() -> None:
    """The text is what the program writes down of a window that is up
    (status.json), and what a plain dialog would show: every sentence the
    window draws, in the window's order."""
    for said in _every_mac_welcome():
        window = said.window
        assert window is not None
        parts = [window.lead, "\n".join([window.intro, *window.does]), *window.notes]
        assert said.text == "\n\n".join(parts)
        assert [text for _kind, text in macos.window_parts(said)] == [
            said.heading,
            window.lead,
            window.intro,
            *window.does,
            *window.notes,
        ]


def test_the_windows_dialog_is_what_it_was() -> None:
    """Windows' first dialog is not a window of parts, and its words did
    not move."""
    said = welcome(signed_in=False, starts_at_login=True)

    assert said.window is None and said == welcome(
        signed_in=False, starts_at_login=True, manner=Manner.WINDOWS
    )
    assert "by the clock" in said.text and said.heading == "AutoGPT is on this computer"
    assert macos.window_parts(said) == [("heading", said.heading), ("text", said.text)]


# ── A menu's rows ────────────────────────────────────────────────────────────


def test_a_menus_rows_are_ticked_and_greyed_as_the_view_says() -> None:
    shown = view(SIGNED_OUT, Manner.MAC)

    assert macos.menu_rows(shown) == [
        # The state: text, which can't be chosen.
        macos.Row("Not signed in."),
        macos.Row(),
        macos.Row("Computer use", 3, True, True),
        macos.Row("Commands", 4, True, True),
        macos.Row("Start at login", 5, True, True),
        macos.Row(),
        # Not offered to a Mac that isn't signed in: greyed, and it does nothing.
        macos.Row("Pause"),
        macos.Row("Sign in…", 8, True),
        macos.Row("Open logs", 9, True),
        macos.Row(),
        # With the key a Mac's Quit has.
        macos.Row("Quit AutoGPT", 11, True, False, "q"),
    ]


def test_a_row_names_its_entry_by_its_place_in_the_view() -> None:
    shown = view(CONNECTED, Manner.MAC)

    for row in macos.menu_rows(shown):
        if row.place:
            entry = shown.menu[row.place - 1]
            assert (entry.label, entry.enabled) == (row.title, True)
            assert entry.action is not None


def test_a_sentence_in_the_menu_is_broken_into_lines_and_stays_one_row() -> None:
    """A menu is as wide as its longest row, and the sentence that says
    why computer use is not working would make one that crosses the
    screen. It is one row still: VoiceOver reads it whole."""
    shown = view(NOT_WORKING, Manner.MAC)
    sentence = local_state.NO_COMPUTER_USE[PROBLEM]

    rows = [row for row in macos.menu_rows(shown) if "not working" in row.title]

    assert len(rows) == 1 and rows[0].place == 0 and not rows[0].enabled
    lines = rows[0].title.split("\n")
    assert len(lines) > 1 and max(map(len, lines)) <= macos.TEXT_CHARACTERS
    assert " ".join(lines) == sentence
    # A short one is left as it is.
    assert macos.menu_rows(shown)[0].title == local_state.describe(NOT_WORKING.state, NOW)


def test_voiceover_is_told_the_apps_name_and_its_state() -> None:
    assert macos.spoken(view(SIGNED_OUT, Manner.MAC)) == "AutoGPT: Not signed in."
    assert macos.spoken(View(Icon.PAUSED, "AutoGPT\nPaused.", ())) == "AutoGPT: Paused."


def test_each_line_of_the_windows_list_has_a_picture_of_macos_own() -> None:
    assert set(macos.SYMBOLS) == {
        model.MAC_SEES_AND_CONTROLS,
        model.MAC_WORKS_WITH_FILES,
        model.MAC_RUNS_COMMANDS,
    }


# ── Start at login ───────────────────────────────────────────────────────────


@pytest.fixture
def mac_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """The app's own program, as a build's is found."""
    program = str(Path(os.sep, "Applications", "AutoGPT.app", "Contents", "MacOS", "AutoGPT"))
    monkeypatch.setattr(packaged, "tray_command", lambda: [program])
    return program


def test_what_starts_the_app_at_login_is_the_accounts_own_launchagent(
    tmp_path: Path, mac_app: str
) -> None:
    shell = macos.MacShell(ARGUMENTS, home=tmp_path)
    entry = tmp_path / "Library" / "LaunchAgents" / "co.agpt.autogpt.localpc.plist"
    assert macos.login_agent_file(tmp_path) == entry

    assert shell.start_at_login() is False and shell.why_not_at_login() is None
    shell.set_start_at_login(True)

    held = plistlib.loads(entry.read_bytes())
    assert held == {
        "Label": "co.agpt.autogpt.localpc",
        # The app's program, with the options that say which platform.
        "ProgramArguments": [mac_app, *ARGUMENTS],
        "RunAtLoad": True,
        "ProcessType": "Interactive",
        "LimitLoadToSessionType": "Aqua",
        "AssociatedBundleIdentifiers": ["co.agpt.autogpt.localpc"],
    }
    assert shell.start_at_login() is True

    shell.set_start_at_login(False)
    assert not entry.exists() and shell.start_at_login() is False
    # Turned off where it is off already: nothing to do, and no error.
    shell.set_start_at_login(False)


def test_the_entry_does_not_start_the_app_again_once_it_is_quit() -> None:
    """The command's service is kept running by launchd. The app is a
    person's to quit, from its menu: an entry that started it again would
    make Quit do nothing."""
    entry = macos.login_agent(["/Applications/AutoGPT.app/Contents/MacOS/AutoGPT"])

    assert "KeepAlive" not in entry and entry["RunAtLoad"] is True
    # And not the label of the command's own service, which the app replaces.
    assert macos.LOGIN_LABEL != install.LAUNCHD_LABEL
    assert macos.LOGIN_LABEL not in (install.FORMER_LAUNCHD_LABEL,)


def test_an_entry_for_another_copy_or_other_options_is_not_this_apps(
    tmp_path: Path, mac_app: str
) -> None:
    shell = macos.MacShell(ARGUMENTS, home=tmp_path)
    entry = macos.login_agent_file(tmp_path)
    entry.parent.mkdir(parents=True)

    def holds(command: list[str], **more: Any) -> bool | None:
        entry.write_bytes(plistlib.dumps({**macos.login_agent(command), **more}))
        return shell.start_at_login()

    assert holds([mac_app, *ARGUMENTS]) is True
    assert holds(["/Users/me/Downloads/AutoGPT.app/Contents/MacOS/AutoGPT", *ARGUMENTS]) is False
    assert holds([mac_app]) is False
    assert holds([mac_app, "--platform-url", "https://another.example.test"]) is False
    # One a person turned off in the file starts nothing.
    assert holds([mac_app, *ARGUMENTS], Disabled=True) is False
    # Turned on, it is this copy's from then on.
    shell.set_start_at_login(True)
    assert plistlib.loads(entry.read_bytes())["ProgramArguments"] == [mac_app, *ARGUMENTS]


@pytest.mark.parametrize("held", [b"", b"not a property list", plistlib.dumps(["a", "list"])])
def test_a_file_that_is_no_entry_starts_nothing(tmp_path: Path, mac_app: str, held: bytes) -> None:
    shell = macos.MacShell(ARGUMENTS, home=tmp_path)
    entry = macos.login_agent_file(tmp_path)
    entry.parent.mkdir(parents=True)
    entry.write_bytes(held)

    assert shell.start_at_login() is False


def test_an_app_macos_runs_from_a_path_of_its_own_making_cant_start_at_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """macOS runs an app it was not told to trust from a copy at a path
    that is another one each time. An entry that named it would read as on
    here and start nothing at the next login: none is written, and the
    person is told what to do."""
    monkeypatch.setattr(packaged, "tray_command", lambda: [MOVED_ASIDE])
    shell = macos.MacShell(ARGUMENTS, home=tmp_path)

    assert shell.why_not_at_login() == macos.CANT_FROM_HERE
    assert macos.CANT_FROM_HERE == (
        "AutoGPT can't start at login from where it is now. Move AutoGPT to the Applications "
        "folder and open it from there."
    )
    with pytest.raises(CantStartAtLogin, match="Applications folder"):
        shell.set_start_at_login(True)
    assert not macos.login_agent_file(tmp_path).exists()
    # Turning it off needs no entry to be writable.
    shell.set_start_at_login(False)
    assert macos.why_not_at_login_from("/Applications/AutoGPT.app/Contents/MacOS/AutoGPT") is None


def test_the_sentence_about_moving_the_app_does_not_end_with_choosing_the_entry_again() -> None:
    """Opened from an Applications folder, the app's first start turns
    start at login on. A person told to choose the entry after that would
    turn it off."""
    assert "choose Start at login" not in macos.CANT_FROM_HERE
    assert macos.CANT_FROM_HERE.endswith("and open it from there.")


def test_launchd_is_asked_nothing_to_start_the_app_at_login(
    tmp_path: Path, mac_app: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The entry is a file launchd reads at the next login. Loaded now, it
    would start a second copy of the app; taken out of launchd now, it
    would end the app that runs, where launchd started it."""
    started: list[Any] = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: started.append(a))
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: started.append(a))
    shell = macos.MacShell(ARGUMENTS, home=tmp_path)

    shell.set_start_at_login(True)
    shell.set_start_at_login(False)

    assert started == []


@pytest.mark.parametrize(
    ("program", "kept"),
    [
        ("/Applications/AutoGPT.app/Contents/MacOS/AutoGPT", True),
        ("/Applications/Utilities/AutoGPT.app/Contents/MacOS/AutoGPT", True),
        ("/Users/me/Applications/AutoGPT.app/Contents/MacOS/AutoGPT", True),
        # Where it was unpacked or downloaded to, and where anyone may write.
        ("/Users/me/Downloads/AutoGPT.app/Contents/MacOS/AutoGPT", False),
        ("/Users/me/AutoGPT.app/Contents/MacOS/AutoGPT", False),
        ("/tmp/AutoGPT.app/Contents/MacOS/AutoGPT", False),
        ("/Users/Shared/AutoGPT.app/Contents/MacOS/AutoGPT", False),
        # A volume it was only opened from, and another account's folder.
        ("/Volumes/AutoGPT/AutoGPT.app/Contents/MacOS/AutoGPT", False),
        ("/Users/other/Applications/AutoGPT.app/Contents/MacOS/AutoGPT", False),
        # A folder whose name only begins like the one apps are kept in.
        ("/ApplicationsToo/AutoGPT.app/Contents/MacOS/AutoGPT", False),
        # The command-line download, and a run from source: no app at all.
        ("/Applications/autogpt-shim/autogpt-shim", False),
        ("/usr/bin/python3", False),
    ],
)
def test_an_app_is_kept_where_apps_are_only_in_an_applications_folder(
    program: str, kept: bool
) -> None:
    assert macos.in_applications(program, Path("/Users/me")) is kept


def test_where_macos_moved_the_app_to_is_no_applications_folder() -> None:
    assert macos.in_applications(MOVED_ASIDE, Path("/Users/me")) is False


@pytest.mark.parametrize(
    ("program", "by_itself"),
    [
        ("/Users/me/Applications/AutoGPT.app/Contents/MacOS/AutoGPT", True),
        ("/Users/me/Downloads/AutoGPT.app/Contents/MacOS/AutoGPT", False),
    ],
)
def test_start_at_login_is_turned_on_unasked_only_for_an_app_in_an_applications_folder(
    monkeypatch: pytest.MonkeyPatch, program: str, by_itself: bool
) -> None:
    """An entry written with nobody asked names where the app is. One that
    names the folder a copy was unpacked or downloaded to stays behind when
    the copy is thrown away. A person can still choose the entry there."""
    monkeypatch.setattr(packaged, "tray_command", lambda: [program])
    shell = macos.MacShell(ARGUMENTS, home=Path("/Users/me"))

    assert shell.at_login_by_itself() is by_itself
    assert shell.why_not_at_login() is None


# ── The app ends what it started, however it ends ────────────────────────────

# An app that owns a process (the first argument), lets go of it or not
# (the second), gives a process that is asked to stop so many seconds (the
# third), says which process its watcher is, and waits to be ended.
_OWNS = """
import sys, time
from autogpt_local_executor.tray import macos
shell = macos.MacShell()
shell.stop_grace_seconds = int(sys.argv[3])
owned = int(sys.argv[1])
shell.own(owned)
watcher = shell._watchers[owned][0].pid
if sys.argv[2] == "lets-go":
    shell.leave_running(owned)
print(watcher, flush=True)
time.sleep(120)
"""
# What the app owns: a process that says once it is ready, and then ends
# when it is asked to (the signal's own doing), takes a moment to stop in
# order and says so, or says that it was asked and stays.
_STOPS_WHEN_ASKED = "import time; print('ready', flush=True); time.sleep(120)"
_STOPS_IN_ORDER = """
import signal, sys, time

def stop(*_signal):
    time.sleep(1.5)
    print("stopped in order", flush=True)
    sys.exit(0)

signal.signal(signal.SIGTERM, stop)
print("ready", flush=True)
time.sleep(120)
"""
_TAKES_NO_NOTICE = (
    "import signal, time; "
    "signal.signal(signal.SIGTERM, lambda *_: print('asked', flush=True)); "
    "print('ready', flush=True); time.sleep(120)"
)
# And one that also answers a signal of a test's own, in order with the
# rest: what it says first after that is all that was ever sent to it.
_SAYS_WHAT_IT_WAS_SENT = (
    "import signal, time; "
    "signal.signal(signal.SIGTERM, lambda *_: print('asked', flush=True)); "
    "signal.signal(signal.SIGUSR1, lambda *_: print('here', flush=True)); "
    "print('ready', flush=True); time.sleep(120)"
)


def _runs(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@contextlib.contextmanager
def _owned_by_an_app_that_is_killed(
    *, lets_go: bool = False, stays: bool = False, grace: int = 2, does: str | None = None
) -> Iterator[tuple[subprocess.Popen[bytes], int]]:
    """A process an app owns, after that app was ended with no chance to
    do anything, and the number of the watcher the app had for it. Both
    processes are ended and waited for afterwards, and their pipes closed."""
    owned = subprocess.Popen(
        [sys.executable, "-c", does or (_TAKES_NO_NOTICE if stays else _STOPS_WHEN_ASKED)],
        stdout=subprocess.PIPE,
    )
    owner: subprocess.Popen[bytes] | None = None
    try:
        assert owned.stdout is not None and owned.stdout.readline().strip() == b"ready"
        owner = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _OWNS,
                str(owned.pid),
                "lets-go" if lets_go else "keeps",
                str(grace),
            ],
            stdout=subprocess.PIPE,
            cwd=ROOT,
        )
        assert owner.stdout is not None
        watcher = int(owner.stdout.readline())
        owner.send_signal(signal.SIGKILL)
        owner.wait(30)
        yield owned, watcher
    finally:
        for process in (owner, owned):
            if process is None:
                continue
            if process.poll() is None:
                process.kill()
            process.wait(30)
            if process.stdout is not None:
                process.stdout.close()


@not_on_windows
def test_what_the_app_owns_is_asked_to_stop_when_the_app_is_killed() -> None:
    """macOS ends nothing with the app that started it: a daemon left
    behind by an app that crashed, or was ended from Activity Monitor,
    kept the Mac connected with no icon to say so."""
    with _owned_by_an_app_that_is_killed() as (owned, _watcher):
        # Asked as its service manager would ask: the signal a daemon
        # stops in order for.
        assert owned.wait(30) == -signal.SIGTERM


@not_on_windows
def test_what_takes_no_notice_of_being_asked_is_ended_after_a_while() -> None:
    """A daemon that goes on after it was asked to stop would stay
    connected with no icon, which is what the watcher is there to prevent.
    It is asked first, and ended only then."""
    with _owned_by_an_app_that_is_killed(stays=True, grace=1) as (owned, _watcher):
        assert owned.stdout is not None
        assert owned.stdout.readline().strip() == b"asked"
        assert owned.wait(30) == -signal.SIGKILL


@not_on_windows
def test_what_stops_in_order_has_the_time_it_was_given_to_do_so() -> None:
    """A daemon that is asked to stop ends what it has under way first.
    Ended the moment after it was asked, it could not: it has the seconds
    its watcher was given."""
    with _owned_by_an_app_that_is_killed(does=_STOPS_IN_ORDER, grace=20) as (owned, _watcher):
        assert owned.stdout is not None
        assert owned.stdout.readline().strip() == b"stopped in order"
        assert owned.wait(30) == 0


@not_on_windows
def test_what_an_ended_daemon_left_is_let_go_and_runs_on() -> None:
    """Once its daemon has ended the app asks nothing of that number any
    more: whatever process has it next is not the app's to stop. Its
    watcher is gone by the time the app says so, and nothing is left that
    could ask."""
    with _owned_by_an_app_that_is_killed(lets_go=True) as (owned, watcher):
        _until(lambda: not _runs(watcher), "the watcher is gone")
        assert owned.poll() is None


@not_on_windows
def test_letting_go_of_a_process_the_app_never_owned_does_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def never(*_given: Any, **_options: Any) -> None:
        raise AssertionError("nothing is signalled and nothing is started")

    monkeypatch.setattr(macos.os, "kill", never)
    monkeypatch.setattr(macos.subprocess, "Popen", never)
    shell = macos.MacShell()

    shell.leave_running(999_999)

    assert shell._watchers == {}


def _a_ps(folder: Path, says: str) -> Path:
    """A stand-in for `ps`, whose text is `says`."""
    ps = folder / "ps"
    ps.write_text(f"#!/bin/sh\n{says}\n", encoding="utf-8")
    ps.chmod(0o755)
    return ps


@contextlib.contextmanager
def _watched(
    does: str, ps: Path, grace: int
) -> Iterator[tuple[subprocess.Popen[bytes], subprocess.Popen[bytes]]]:
    """A process that runs `does`, and the app's watcher for it with `ps`
    in the place of the system's: the process, and the watcher, whose
    input is the app's end of the pipe. Both are ended and waited for
    afterwards, and their pipes closed."""
    script = macos._END_WITH_THE_APP.replace("/bin/ps", str(ps))
    assert script.count(str(ps)) == 3
    owned = subprocess.Popen([sys.executable, "-c", does], stdout=subprocess.PIPE)
    watcher: subprocess.Popen[bytes] | None = None
    try:
        assert owned.stdout is not None and owned.stdout.readline().strip() == b"ready"
        watcher = subprocess.Popen(
            ["/bin/sh", "-c", script, "sh", str(owned.pid), str(grace)], stdin=subprocess.PIPE
        )
        yield owned, watcher
    finally:
        for process in (watcher, owned):
            if process is None:
                continue
            if process.poll() is None:
                process.kill()
            process.wait(30)
            for pipe in (process.stdin, process.stdout):
                if pipe is not None:
                    pipe.close()


# A `ps` that says the process of any number began at one time, and at
# another once the mark is there: the number has another process.
def _a_ps_for_a_number_that_changes_hands(folder: Path, more: str = "") -> tuple[Path, Path]:
    mark = folder / "another-process-has-the-number"
    ps = _a_ps(
        folder,
        f'if [ -e "{mark}" ]; then echo "Mon Jan  1 00:00:01 2001"; '
        f'else echo "Mon Jan  1 00:00:00 2001"; fi\n{more}',
    )
    return ps, mark


@not_on_windows
def test_a_process_that_took_the_number_is_not_asked_to_stop(tmp_path: Path) -> None:
    """A number is given out again once its process is gone. The app takes
    the watcher away when its process has ended, and an app that died
    between those two left a watcher that would signal whatever had the
    number next. The watcher notes when its process began, and signals
    only a process of that number that began then."""
    asked = tmp_path / "asked"
    # This `ps` also writes down each time it was asked.
    ps, mark = _a_ps_for_a_number_that_changes_hands(tmp_path, f'echo asked >> "{asked}"')

    def times_asked() -> int:
        return len(asked.read_text(encoding="utf-8").splitlines()) if asked.exists() else 0

    with _watched(_SAYS_WHAT_IT_WAS_SENT, ps, grace=1) as (another, watcher):
        assert watcher.stdin is not None and another.stdout is not None
        # Asked twice as it starts: of its process, and of itself.
        _until(lambda: times_asked() == 2, "the watcher noted when its process began")
        mark.write_bytes(b"")

        # The app is gone.
        watcher.stdin.close()

        assert watcher.wait(30) == 0
        # Asked once more, and nothing after it found another process:
        # what has the number now was sent nothing.
        assert times_asked() == 3
        another.send_signal(signal.SIGUSR1)
        assert another.stdout.readline().strip() == b"here"


@not_on_windows
def test_where_ps_says_nothing_the_watcher_goes_by_the_number_alone(tmp_path: Path) -> None:
    """When a process began can't be told there, and a watcher that then
    stopped nothing would leave a connection with no icon."""
    with _watched(_STOPS_WHEN_ASKED, _a_ps(tmp_path, "exit 0"), grace=20) as (owned, watcher):
        assert watcher.stdin is not None
        # The app is gone.
        watcher.stdin.close()

        assert owned.wait(30) == -signal.SIGTERM
        assert watcher.wait(30) == 0


@not_on_windows
def test_where_ps_said_nothing_as_the_watcher_began_it_goes_by_the_number_from_then_on(
    tmp_path: Path,
) -> None:
    """A `ps` that said nothing of the watcher itself as it began gave it
    no time to hold a later answer to. It goes by the number from then on,
    whatever `ps` says afterwards: held against no time at all, any answer
    would read as another process, and the watcher would stop nothing."""
    asked, answers = tmp_path / "asked", tmp_path / "ps-answers"
    ps = _a_ps(
        tmp_path,
        f'echo asked >> "{asked}"\n'
        f'if [ -e "{answers}" ]; then echo "Mon Jan  1 00:00:00 2001"; fi',
    )
    with _watched(_STOPS_WHEN_ASKED, ps, grace=20) as (owned, watcher):
        assert watcher.stdin is not None
        # Its two looks as it began: at its process, and at itself.
        deadline = time.monotonic() + 30
        while not asked.exists() or len(asked.read_text(encoding="utf-8").splitlines()) < 2:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        answers.write_bytes(b"")
        # The app is gone.
        watcher.stdin.close()

        assert owned.wait(30) == -signal.SIGTERM
        assert watcher.wait(30) == 0


@not_on_windows
def test_a_process_that_took_the_number_after_the_first_signal_is_not_ended(
    tmp_path: Path,
) -> None:
    """The process that was asked to stop can end, and its number go to
    another, while the watcher waits to end it: the watcher looks again
    before the second signal as before the first."""
    ps, mark = _a_ps_for_a_number_that_changes_hands(tmp_path)
    with _watched(_SAYS_WHAT_IT_WAS_SENT, ps, grace=5) as (another, watcher):
        assert watcher.stdin is not None and another.stdout is not None
        watcher.stdin.close()
        # Asked to stop, as the process the watcher was given.
        assert another.stdout.readline().strip() == b"asked"
        mark.write_bytes(b"")

        assert watcher.wait(30) == 0
        # Left alone: it is there, and was sent nothing more.
        another.send_signal(signal.SIGUSR1)
        assert another.stdout.readline().strip() == b"here"


def test_a_process_has_as_long_to_stop_as_launchd_gives_a_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The watcher is given the process and how long it has: what launchd
    gives a service after its own signal."""
    started: list[list[str]] = []

    class Watcher:
        def __init__(self, command: list[str], **_options: Any) -> None:
            started.append(command)

        def kill(self) -> None:
            pass

        def wait(self, _seconds: float) -> int:
            return 0

    monkeypatch.setattr(macos.subprocess, "Popen", Watcher)
    shell = macos.MacShell()

    shell.own(4321)
    shell.leave_running(4321)

    assert macos.MacShell.stop_grace_seconds == macos.STOP_GRACE_SECONDS == 20
    assert started == [["/bin/sh", "-c", macos._END_WITH_THE_APP, "sh", "4321", "20"]]


# ── The program, in the Mac's manner ─────────────────────────────────────────


def test_a_tray_whose_os_says_it_is_a_mac_shows_the_macs_menu(desk: _Desk) -> None:
    desk.begin()

    shown = desk.view()

    assert [entry.label for entry in shown.menu][-1] == "Quit AutoGPT"
    assert shown == view(desk.tray.facts(), Manner.MAC)
    # What the program writes down of its menu is the menu it shows.
    said = json.loads((desk.own / "status.json").read_bytes())
    assert [row["label"] for row in said["menu"]] == [
        entry.label for entry in shown.menu if entry.label
    ]


def test_each_os_tray_says_whose_manner_the_program_speaks_in(tmp_path: Path) -> None:
    """The program asks its tray, in one place, and takes no manner for
    granted: a tray that says none is no tray."""
    from autogpt_local_executor.tray import windows

    assert windows.WindowsShell.manner is Manner.WINDOWS
    assert macos.MacShell.manner is Manner.MAC
    made = _Desk(tmp_path)
    try:
        assert made.tray._manner is Manner.WINDOWS
    finally:
        made.tray.end()

    class SaysNone:
        pass

    with pytest.raises(AttributeError):
        app.Tray(SaysNone(), ARGUMENTS, tmp_path / "s", own=tmp_path / "o", logs=tmp_path / "l")  # type: ignore[arg-type]


def test_the_first_start_on_a_mac_shows_the_macs_window_and_starts_at_login(desk: _Desk) -> None:
    desk.shell.presses = model.NOT_NOW

    _first_start(desk)
    desk.settled()

    assert desk.shell.at_login is True
    (asked,) = desk.shell.dialogs
    assert asked == welcome(signed_in=False, starts_at_login=True, manner=Manner.MAC)
    assert asked.window is not None and asked.heading == "AutoGPT is on this Mac"
    assert desk.programs.ran("auth") == [] and desk.shell.told == []


def test_a_first_start_from_outside_an_applications_folder_leaves_start_at_login_off(
    desk: _Desk,
) -> None:
    """Not turned on with nobody asked where the app is not kept as an app
    is. The window then says nothing of starting at login, and the menu's
    entry is there to choose."""
    desk.shell.presses = model.NOT_NOW
    desk.shell.by_itself = False

    _first_start(desk)
    desk.settled()

    assert not desk.shell.at_login
    (asked,) = desk.shell.dialogs
    assert asked == welcome(signed_in=False, starts_at_login=False, manner=Manner.MAC)
    assert desk.shell.told == []

    desk.choose(Action.START_AT_LOGIN)

    assert desk.shell.at_login is True and desk.shell.told == []


@pytest.mark.parametrize("by_itself", [False, True])
def test_a_first_start_from_where_macos_moved_the_app_says_to_move_it(
    desk: _Desk, by_itself: bool
) -> None:
    """The window said that start at login could not be set and to try the
    menu's entry, which only says to move the app. The window says to move
    it, in the tray's own sentence."""
    desk.shell.presses = model.NOT_NOW
    desk.shell.by_itself = by_itself
    desk.shell.cant_at_login = macos.CANT_FROM_HERE

    _first_start(desk)
    desk.settled()

    (asked,) = desk.shell.dialogs
    assert asked == welcome(
        signed_in=False,
        starts_at_login=False,
        could_not=True,
        manner=Manner.MAC,
        why_not_at_login=macos.CANT_FROM_HERE,
    )
    assert asked.window is not None
    assert asked.window.notes[-1] == macos.CANT_FROM_HERE
    assert model.MAC_WELCOME_NOT_AT_LOGIN not in asked.window.notes
    assert not desk.shell.at_login and desk.shell.told == []

    desk.choose(Action.START_AT_LOGIN)

    assert desk.shell.told == [("AutoGPT", macos.CANT_FROM_HERE)]


def test_where_the_os_refused_the_window_says_where_to_try_again(desk: _Desk) -> None:
    """That the OS refused is nothing a person can do something about: the
    window says that it could not be set, and where to try again."""
    desk.shell.presses = model.NOT_NOW
    desk.shell.at_login_refused = OSError(1, "Operation not permitted")

    _first_start(desk)
    desk.settled()

    (asked,) = desk.shell.dialogs
    assert asked == welcome(
        signed_in=False, starts_at_login=False, could_not=True, manner=Manner.MAC
    )
    assert asked.window is not None and model.MAC_WELCOME_NOT_AT_LOGIN in asked.window.notes
    assert app.START_AT_LOGIN_FAILED not in asked.text


def test_sign_in_in_the_macs_window_is_the_menus_sign_in(desk: _Desk) -> None:
    desk.shell.presses = model.SIGN_IN_NOW

    _first_start(desk)
    _until(lambda: desk.programs.ran("auth"), "the sign-in was started")


# ── The first start is one until its window was answered ─────────────────────


def _answered(desk: _Desk) -> None:
    _until(lambda: desk.tray._dialogs_up == 0, "the first start's window was answered")


def test_the_first_start_is_noted_once_its_window_was_answered_and_not_before(
    desk: _Desk,
) -> None:
    """Noted when the start was made, a start that ended before the window
    was answered (the app crashed, the Mac was shut down) was a first
    start that was had: the window never came again."""
    noted: list[str] = []
    desk.shell.presses = model.NOT_NOW
    desk.shell.held.clear()

    _first_start(desk, greeted=lambda: noted.append("answered"))
    desk.settled()
    assert noted == [], "the window is up, and nobody has answered it"

    desk.shell.held.set()
    _answered(desk)

    assert noted == ["answered"]


def test_a_window_closed_without_a_button_is_answered_too(desk: _Desk) -> None:
    noted: list[str] = []
    desk.shell.presses = None

    _first_start(desk, greeted=lambda: noted.append("answered"))
    _answered(desk)

    assert noted == ["answered"]


def test_a_window_the_apps_end_took_away_is_not_one_that_was_answered(desk: _Desk) -> None:
    noted: list[str] = []
    desk.shell.held.clear()

    _first_start(desk, greeted=lambda: noted.append("answered"))
    desk.tray.end()
    desk.shell.held.set()
    _answered(desk)

    assert noted == []


def test_a_window_that_could_not_be_shown_comes_again(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    noted: list[str] = []

    def no_window(_asked: Asked) -> str | None:
        raise RuntimeError("no window server")

    monkeypatch.setattr(desk.shell, "ask", no_window)
    desk.tray.end()
    desk.tray = desk.again(first_start=True, greeted=lambda: noted.append("answered"))
    _no_sign_in(desk)
    desk.tray.begin()
    desk.settled()
    _answered(desk)

    assert noted == []


def test_from_where_macos_moved_the_app_the_first_start_is_not_noted(desk: _Desk) -> None:
    """The window there says to move the app. Its first start is had once
    it is opened from where it was moved to: noted here, neither the
    window nor start at login came again after the move."""
    noted: list[str] = []
    desk.shell.presses = model.NOT_NOW
    desk.shell.by_itself = False
    desk.shell.cant_at_login = macos.CANT_FROM_HERE

    _first_start(desk, greeted=lambda: noted.append("answered"))
    _answered(desk)

    assert noted == [] and len(desk.shell.dialogs) == 1


def test_a_note_that_cant_be_kept_does_not_stop_the_sign_in(desk: _Desk) -> None:
    def full() -> None:
        raise OSError(28, "No space left on device")

    desk.shell.presses = model.SIGN_IN_NOW

    _first_start(desk, greeted=full)
    _until(lambda: desk.programs.ran("auth"), "the sign-in was started")


def test_a_start_is_the_first_until_the_note_is_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    own = tmp_path / "tray"

    assert hooks.started_before(own) is False
    assert hooks.started_before(own) is False, "asking leaves no note"
    hooks.note_started(own)
    assert (own / hooks.STARTED).is_file() and hooks.started_before(own) is True

    def refused(*_given: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(local_state, "write_file", refused)
    with pytest.raises(OSError):
        hooks.note_started(tmp_path / "another")


@pytest.fixture
def program(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Desk:
    """`main`, with the stand-ins in place of this OS's tray, of the
    programs it starts and of the service manager, and logs of its own."""
    monkeypatch.setattr(supervise, "FIRST_PAUSE_SECONDS", 0.0)
    monkeypatch.setenv("AUTOGPT_SHIM_FALLBACK_DIR", str(tmp_path / "own"))
    logs = tmp_path / "logs"
    monkeypatch.setattr(install, "default_stdout_log", lambda: logs / "shim.out.log")
    monkeypatch.setattr(install, "default_stderr_log", lambda: logs / "shim.err.log")
    made = _Desk(tmp_path)
    made.tray.end()
    made.own = tmp_path / "own" / "tray"
    monkeypatch.setattr(app, "_shell", lambda _arguments: made.shell)
    return made


def _starts_of(program: _Desk, monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Have `main` say what kind of start each is, with the stand-ins for
    the programs it starts and for the service manager."""
    starts: list[bool] = []
    real = app.Tray

    def tray(*given: Any, **options: Any) -> Any:
        starts.append(options["first_start"])
        program.programs.where = given[2]
        program.tray = real(
            *given,
            popen=program.programs,
            remove_service=program._remove_service,
            service_arguments=program._service_arguments,
            service_seen=lambda: program.service_entry,
            service_beside=lambda: program.service_beside,
            **options,
        )
        return program.tray

    monkeypatch.setattr(app, "Tray", tray)
    return starts


def test_on_a_mac_a_start_is_the_first_until_its_window_was_answered(
    program: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No installer leaves a note on a Mac yet: the app is opened from
    where it was put, and it says that it is here until a person has seen
    it say so."""
    program.shell.manner = Manner.MAC  # type: ignore[misc]
    program.shell.presses = model.NOT_NOW
    # No daemon says anything here: the window does not wait long for one.
    monkeypatch.setattr(app, "FIRST_WORD_SECONDS", 0.05)
    starts = _starts_of(program, monkeypatch)
    # The app is quit with the window still up, the first time.
    program.shell.held.clear()

    assert app.main(ARGUMENTS) == 0
    # The window comes in a thread of its own, which the app's end does
    # not wait for: it is up by the time it is let go.
    _until(lambda: len(program.shell.dialogs) == 1, "the window came")
    program.shell.held.set()
    _until(lambda: program.tray._dialogs_up == 0, "the window went with the app")
    assert not (program.own / hooks.STARTED).exists()

    def until_answered(tick: Callable[[], None], _chosen: Callable[[Action], None]) -> None:
        tick()
        # First that it came, then that it went: no window is up before
        # the start has shown one, either.
        _until(lambda: len(program.shell.dialogs) == 2, "the window came again")
        _until(lambda: program.tray._dialogs_up == 0, "the window was answered")

    monkeypatch.setattr(program.shell, "run", until_answered)
    assert app.main(ARGUMENTS) == 0
    assert (program.own / hooks.STARTED).is_file()
    assert app.main(ARGUMENTS) == 0

    assert starts == [True, True, False]
    assert len(program.shell.dialogs) == 2


def test_on_windows_only_setups_note_makes_a_first_start(
    program: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    starts = _starts_of(program, monkeypatch)

    assert app.main(ARGUMENTS) == 0
    assert app.main(ARGUMENTS) == 0

    assert starts == [False, False]
    assert not (program.own / hooks.STARTED).exists() and program.shell.dialogs == []


def test_a_mac_gets_the_macs_shell_where_appkit_is_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(macos, "has_appkit", lambda: True)

    shell = app._shell(ARGUMENTS)

    assert isinstance(shell, macos.MacShell) and shell.manner is Manner.MAC
    # An install of the package alone on a Python has no AppKit to draw with.
    monkeypatch.setattr(macos, "has_appkit", lambda: False)
    assert app._shell(ARGUMENTS) is None


@pytest.mark.skipif(sys.platform == "darwin", reason="a Mac's test job has AppKit")
def test_the_macs_shell_is_importable_and_says_so_where_there_is_no_appkit() -> None:
    assert macos.has_appkit() is False


# ── Beside a connection that was set up in a terminal and can't be read ──────

BOTH_OFF = Allowed(computer_use=False, commands=False)
NOT_READ = (
    "AutoGPT couldn't read the settings it was set up with in a terminal, so computer use "
    "and commands are off. To turn computer use or commands on, choose its icon, then "
    "Computer use or Commands."
)


def _a_service_that_cant_be_read(desk: _Desk, entry: str | None = "a" * 64) -> None:
    """An entry of the terminal's service that is there (`entry`, its
    name), whose command this program can't read: every such entry on a
    Mac, today."""
    desk.service_starts_with = ValueError("the autostart entry's command is not read on darwin")
    desk.service_entry = entry


def _its_daemon_says(desk: _Desk) -> None:
    """The daemon the program keeps says that it runs, and the program
    takes a look, as it does every second."""
    _daemon_says(desk)
    desk.tray.tick()


def _told(desk: _Desk, *said: str) -> None:
    """Wait until the program has said `said` and nothing else, each in a
    dialog of its own."""
    expected = [("AutoGPT", text) for text in said]
    _until(lambda: desk.shell.told == expected, f"the program said {said}")


def _nothing_written(desk: _Desk) -> bool:
    return not (desk.where / "tray.json").exists()


def _the_terminals_connection(desk: _Desk, **runs_with: bool) -> local_state.DaemonState:
    """The daemon the terminal's service started has this Mac's
    connection, and says so: this process stands in for it."""
    theirs = local_state.DaemonState(desk.where, **runs_with)
    theirs.set(local_state.CONNECTED, signed_in=True)
    theirs._put(theirs._payload())
    return theirs


def _switched(desk: _Desk, switch: Action) -> Any:
    """Choose a switch in the menu, to where the daemon that runs was
    started again with it: that daemon."""
    before = len(desk.programs.daemons)
    desk.choose(switch)
    return desk.programs.daemon(before + 1)


def _started_again(desk: _Desk) -> Any:
    """The program, quit and started afresh, to where its daemon runs: the
    daemon it started."""
    before = len(desk.programs.daemons)
    desk.tray.end()
    desk.shell.told.clear()
    desk.tray = desk.again()
    desk.tray.begin()
    daemon = desk.programs.daemon(before + 1)
    desk.settled()
    return daemon


def _kept(desk: _Desk) -> dict[str, Any]:
    return dict(json.loads((desk.where / "tray.json").read_bytes()))


def _switches(desk: _Desk) -> dict[str, tuple[bool | None, bool]]:
    shown = desk.view()
    return {
        entry.label: (entry.checked, entry.enabled)
        for entry in shown.menu
        if entry.action in (Action.COMPUTER_USE, Action.COMMANDS)
    }


WITHOUT_BOTH = ["start", "--disable-computer-use", "--disable-shell"]
ONLY_COMPUTER_USE_IS_OFF = (
    "AutoGPT couldn't read the settings it was set up with in a terminal, so computer use is "
    "off. To turn computer use on, choose its icon, then Computer use."
)


def test_the_sentence_for_a_connection_that_cant_be_read_says_what_is_off_and_why() -> None:
    assert model.service_not_read(BOTH_OFF) == NOT_READ
    # Of the switches the menu can change, as for saved settings.
    fixed_off = Allowed(computer_use=False, commands=False, commands_in_menu=False)
    assert model.service_not_read(fixed_off) == ONLY_COMPUTER_USE_IS_OFF
    fixed = Allowed(
        computer_use=False, commands=False, computer_use_in_menu=False, commands_in_menu=False
    )
    assert model.service_not_read(fixed) is None
    # And of those, only of what is off by the time it is said.
    assert model.service_not_read(Allowed(computer_use=False)) == ONLY_COMPUTER_USE_IS_OFF
    assert model.service_not_read(Allowed()) is None
    # The sentence for saved settings is what it was, whatever is on: both
    # are off wherever it is said.
    for allowed in (BOTH_OFF, Allowed()):
        assert model.settings_not_read(allowed) == (
            "AutoGPT couldn't read its saved settings, so computer use and commands are off. "
            "To turn computer use or commands on, choose its icon, then Computer use or Commands."
        )


def test_beside_a_service_that_cant_be_read_both_switches_are_off_and_the_person_is_told(
    desk: _Desk,
) -> None:
    """A Mac's service may have been set up without commands
    (`install --disable-shell`), and the app can't read what it starts.
    With nothing held off, the app's own connection ran commands wherever
    it had the computer. "Can't be read" is never "turns nothing off"."""
    _a_service_that_cant_be_read(desk)

    daemon = desk.begin()

    assert daemon.command == [*packaged.shim_command(), *ARGUMENTS, *WITHOUT_BOTH]
    # Each is unticked, and the person's to turn on.
    assert _switches(desk) == {"Computer use": (False, True), "Commands": (False, True)}
    # Said, and written down, once the app's own daemon has said
    # something of itself: its connection is then the one this Mac has.
    assert desk.shell.told == [] and _nothing_written(desk)
    _its_daemon_says(desk)
    _told(desk, NOT_READ)
    assert _kept(desk) == {"computer_use": False, "commands": False, "service_not_read": "a" * 64}
    # Once.
    for _second in range(3):
        desk.tray.tick()
    assert desk.shell.told == [("AutoGPT", NOT_READ)]
    # The entry stays: it is not known to be this address's to replace.
    assert desk.services_removed == 0


def test_a_daemon_that_stopped_for_having_no_sign_in_has_said_something_too(desk: _Desk) -> None:
    """A Mac that is not signed in: the app's daemon ends at once, and its
    last word is its own all the same."""
    _a_service_that_cant_be_read(desk)
    daemon = desk.begin()
    last = local_state.DaemonState(desk.where)
    last._pid = daemon.pid
    last.close("signed_out")
    daemon.exit(77)
    _until(lambda: not desk.tray.keeper.keeping, "the daemon is no longer kept")

    desk.tray.tick()

    _told(desk, NOT_READ)
    assert _kept(desk)["service_not_read"] == "a" * 64


def test_while_the_terminals_connection_has_the_mac_nothing_is_said_of_switches_being_off(
    desk: _Desk,
) -> None:
    """The service's own daemon runs and has the connection, as on a Mac
    that was set up in a terminal first. The app's daemon ends at once
    there, what runs is as the terminal set it up, and the menu shows
    that, with entries that can't be chosen. "Computer use and commands
    are off" would be untrue, and "choose Computer use" could not be done.
    It is said once the app's own connection is the one the Mac has."""
    _a_service_that_cant_be_read(desk)
    theirs = _the_terminals_connection(desk)

    own = desk.begin()

    # Off in this run, whichever daemon comes to have the connection.
    assert own.command[-3:] == WITHOUT_BOTH
    own.exit(78)
    _until(lambda: not desk.tray.keeper.keeping, "the app's own daemon found the other there")
    for _second in range(3):
        desk.tray.tick()
    assert desk.shell.told == [] and _nothing_written(desk)
    assert _switches(desk) == {"Computer use": (True, False), "Commands": (True, False)}

    # That connection ends, and the person connects from the app's menu.
    theirs.close("stopped")
    desk.choose(Action.CONNECT)
    mine = desk.programs.daemon(2)
    assert mine.command[-3:] == WITHOUT_BOTH
    desk.tray.tick()
    # The last word there is the other daemon's, not yet this one's.
    assert desk.shell.told == [] and _nothing_written(desk)
    _its_daemon_says(desk)
    _told(desk, NOT_READ)
    assert _kept(desk) == {"computer_use": False, "commands": False, "service_not_read": "a" * 64}
    assert _switches(desk) == {"Computer use": (False, True), "Commands": (False, True)}


def test_the_first_window_beside_the_terminals_connection_lists_what_that_connection_has(
    desk: _Desk,
) -> None:
    """What this Mac lets AutoGPT do is what the connection that has it
    was started with. The app's own switches, off for this run and not
    yet said to be, are no part of it."""
    desk.shell.manner = Manner.MAC  # type: ignore[misc]
    _a_service_that_cant_be_read(desk)
    desk.tray.end()
    desk.tray = desk.again(first_start=True)
    theirs = _the_terminals_connection(desk)

    desk.tray.begin()
    own = desk.programs.daemon(1)
    own.exit(78)
    _until(lambda: desk.shell.dialogs, "the first start's window is up")
    desk.settled()

    (asked,) = desk.shell.dialogs
    assert asked == welcome(
        signed_in=True,
        starts_at_login=True,
        allowed=Allowed(computer_use_in_menu=False, commands_in_menu=False),
        manner=Manner.MAC,
    )
    assert asked.window is not None
    assert asked.window.does == (
        model.MAC_SEES_AND_CONTROLS,
        model.MAC_WORKS_WITH_FILES,
        model.MAC_RUNS_COMMANDS,
    )
    assert asked.window.notes == (model.MAC_WELCOME_AT_LOGIN,)
    _until(lambda: desk.tray._dialogs_up == 0, "the window was answered")
    for _second in range(3):
        desk.tray.tick()
    assert desk.shell.told == [] and _nothing_written(desk)

    # At a later start the app's own connection has the Mac, and says it.
    theirs.close("stopped")
    daemon = _started_again(desk)
    assert daemon.command[-3:] == WITHOUT_BOTH
    _its_daemon_says(desk)
    _told(desk, NOT_READ)


def test_a_connection_that_runs_without_one_is_listed_without_it(desk: _Desk) -> None:
    desk.shell.manner = Manner.MAC  # type: ignore[misc]
    _a_service_that_cant_be_read(desk)
    desk.tray.end()
    desk.tray = desk.again(first_start=True)
    _the_terminals_connection(desk, commands=False)

    desk.tray.begin()
    desk.programs.daemon(1).exit(78)
    _until(lambda: desk.shell.dialogs, "the first start's window is up")

    (asked,) = desk.shell.dialogs
    assert asked.window is not None
    assert asked.window.does == (model.MAC_SEES_AND_CONTROLS, model.MAC_WORKS_WITH_FILES)
    assert asked.window.notes == ("Commands are off.", model.MAC_WELCOME_AT_LOGIN)


def test_it_is_not_said_over_a_dialog_that_is_up(desk: _Desk) -> None:
    _a_service_that_cant_be_read(desk)
    desk.begin()
    desk.shell.cant_at_login = "Move it."
    desk.shell.plain_held.clear()
    desk.tray.choose(Action.START_AT_LOGIN)
    _until(lambda: desk.shell.told == [("AutoGPT", "Move it.")], "a dialog is up")

    _its_daemon_says(desk)

    assert desk.shell.told == [("AutoGPT", "Move it.")] and _nothing_written(desk)
    desk.shell.plain_held.set()
    _until(lambda: desk.tray._dialogs_up == 0, "the dialog was closed")
    desk.tray.tick()
    _told(desk, "Move it.", NOT_READ)


def test_a_switch_turned_on_again_before_it_is_said_is_not_said_to_be_off(desk: _Desk) -> None:
    _a_service_that_cant_be_read(desk)
    desk.begin()

    _switched(desk, Action.COMMANDS)
    _its_daemon_says(desk)

    _told(desk, ONLY_COMPUTER_USE_IS_OFF)
    assert _kept(desk) == {"computer_use": False, "commands": True, "service_not_read": "a" * 64}


def test_with_both_turned_on_again_before_it_is_said_nothing_is_said(desk: _Desk) -> None:
    _a_service_that_cant_be_read(desk)
    desk.begin()

    _switched(desk, Action.COMMANDS)
    _switched(desk, Action.COMPUTER_USE)
    _its_daemon_says(desk)

    # The entry is one that was met: what was chosen stands.
    assert _kept(desk) == {"computer_use": True, "commands": True, "service_not_read": "a" * 64}
    daemon = _started_again(desk)
    _its_daemon_says(desk)
    assert daemon.command[-1] == "start" and desk.shell.told == []


def test_what_a_person_then_chose_in_the_menu_stands_at_the_next_start(desk: _Desk) -> None:
    """Held once for an entry. Held at every start, a person could never
    keep a switch on while the terminal's service is there."""
    _a_service_that_cant_be_read(desk)
    desk.begin()
    _its_daemon_says(desk)
    _told(desk, NOT_READ)

    _switched(desk, Action.COMMANDS)
    daemon = _started_again(desk)
    _its_daemon_says(desk)

    assert daemon.command[-2:] == ["start", "--disable-computer-use"]
    assert desk.shell.told == []
    assert _kept(desk) == {"computer_use": False, "commands": True, "service_not_read": "a" * 64}
    assert _switches(desk) == {"Computer use": (False, True), "Commands": (True, True)}


def test_an_entry_that_was_written_again_is_held_for_again(desk: _Desk) -> None:
    """`install` run again, perhaps with `--disable-shell` this time: the
    entry holds something else, and what was chosen for the one before
    says nothing of it."""
    _a_service_that_cant_be_read(desk)
    desk.begin()
    _its_daemon_says(desk)
    _told(desk, NOT_READ)
    _switched(desk, Action.COMMANDS)
    _switched(desk, Action.COMPUTER_USE)
    assert _kept(desk)["commands"] is True and _kept(desk)["computer_use"] is True

    desk.service_entry = "b" * 64
    daemon = _started_again(desk)
    _its_daemon_says(desk)

    assert daemon.command[-3:] == WITHOUT_BOTH
    _told(desk, NOT_READ)
    assert _kept(desk)["service_not_read"] == "b" * 64


def test_an_entry_that_cant_be_opened_is_held_for_at_every_start(desk: _Desk) -> None:
    """It has no name to know it by, so it is never one met before."""
    _a_service_that_cant_be_read(desk, entry="")
    desk.begin()
    _its_daemon_says(desk)
    _told(desk, NOT_READ)
    assert "service_not_read" not in _kept(desk)

    _switched(desk, Action.COMMANDS)
    daemon = _started_again(desk)
    _its_daemon_says(desk)

    assert daemon.command[-3:] == WITHOUT_BOTH
    # Computer use was off already: said of both all the same.
    _told(desk, NOT_READ)


def test_a_look_for_the_entry_that_failed_is_an_entry_with_no_name(desk: _Desk) -> None:
    """Whether one is there can't be told, which is not "none is"."""
    _a_service_that_cant_be_read(desk)

    def cant_look() -> str | None:
        raise PermissionError(13, "Permission denied")

    desk.tray.end()
    desk.tray = desk.again(service_seen=cant_look)

    daemon = desk.begin()
    _its_daemon_says(desk)

    assert daemon.command[-3:] == WITHOUT_BOTH
    _told(desk, NOT_READ)
    assert "service_not_read" not in _kept(desk)


def test_a_command_that_cant_be_read_with_no_entry_to_be_seen_holds_nothing(desk: _Desk) -> None:
    """Windows, where the entry is a task and no file: Task Scheduler that
    could not be asked says nothing of a task being there. As it was."""
    _a_service_that_cant_be_read(desk, entry=None)

    daemon = desk.begin()
    _its_daemon_says(desk)

    assert daemon.command[-1] == "start"
    assert desk.shell.told == [] and _nothing_written(desk)


@pytest.mark.parametrize(("entry", "held"), [("c" * 64, True), (None, False)])
def test_an_entry_whose_command_cant_be_worked_out_is_one_that_cant_be_read(
    desk: _Desk, entry: str | None, held: bool
) -> None:
    desk.service_starts_with = ["--no-such-option", "start"]
    desk.service_entry = entry

    daemon = desk.begin()
    _its_daemon_says(desk)

    assert (daemon.command[-1] == "--disable-shell") is held
    _told(desk, *([NOT_READ] if held else []))
    assert desk.services_removed == 0


def test_no_entry_and_an_entry_that_is_read_hold_nothing_for_this(desk: _Desk) -> None:
    """With no service, and with one whose command is read (here, one for
    another AutoGPT address, which is left in place), nothing is held off
    for not being read, whatever name an entry has."""
    desk.service_entry = "d" * 64

    daemon = desk.begin()
    _its_daemon_says(desk)

    assert daemon.command[-1] == "start" and desk.shell.told == []

    desk.service_starts_with = [*ARGUMENTS, "start"]
    assert app.read_command(desk.service_starts_with) is not None
    looked = desk.services_removed
    daemon = _started_again(desk)
    _its_daemon_says(desk)

    assert daemon.command[-1] == "start" and desk.shell.told == []
    assert _nothing_written(desk) and desk.services_removed == looked


def test_the_first_start_says_in_its_window_why_both_are_off(desk: _Desk) -> None:
    """In the one window, and in no dialog beside it."""
    desk.shell.presses = model.NOT_NOW
    _a_service_that_cant_be_read(desk)

    _first_start(desk)
    desk.settled()

    (asked,) = desk.shell.dialogs
    assert asked == welcome(
        signed_in=False,
        starts_at_login=True,
        allowed=BOTH_OFF,
        manner=Manner.MAC,
        service_not_read=True,
    )
    assert asked.window is not None
    assert asked.window.does == (model.MAC_WORKS_WITH_FILES,)
    assert asked.window.notes[0] == (
        "AutoGPT couldn't read the settings it was set up with in a terminal, so computer "
        "use and commands are off. To turn Computer use or Commands on, choose AutoGPT's "
        "icon in the menu bar."
    )
    assert desk.programs.daemon(1).command[-3:] == WITHOUT_BOTH
    # Written down as the window says it, and said in no dialog after it.
    assert _kept(desk) == {"computer_use": False, "commands": False, "service_not_read": "a" * 64}
    _until(lambda: desk.tray._dialogs_up == 0, "the window was answered")
    _its_daemon_says(desk)
    assert desk.shell.told == []


def test_switches_a_person_had_turned_off_are_not_said_to_be_off_for_the_service(
    desk: _Desk,
) -> None:
    (desk.where / "tray.json").parent.mkdir(parents=True, exist_ok=True)
    (desk.where / "tray.json").write_bytes(b'{"computer_use": false, "commands": false}')
    desk.tray.end()
    desk.tray = desk.again()
    _a_service_that_cant_be_read(desk)

    desk.begin()
    _its_daemon_says(desk)

    assert desk.shell.told == []
    # The entry is one that was met, all the same.
    assert _kept(desk)["service_not_read"] == "a" * 64


def test_saved_settings_that_cant_be_read_are_not_written_over_for_the_service(
    desk: _Desk,
) -> None:
    """Both are off already, and said to be. What the file held may be a
    person's own choices, which a later start may read."""
    (desk.where / "tray.json").parent.mkdir(parents=True, exist_ok=True)
    (desk.where / "tray.json").write_bytes(b"not what the program wrote")
    desk.tray.end()
    desk.tray = desk.again()
    _a_service_that_cant_be_read(desk)

    daemon = desk.begin()
    _its_daemon_says(desk)

    assert daemon.command[-3:] == WITHOUT_BOTH
    assert desk.shell.told == [("AutoGPT", model.settings_not_read(BOTH_OFF))]
    assert (desk.where / "tray.json").read_bytes() == b"not what the program wrote"


def test_an_entry_met_when_start_at_login_is_chosen_stops_the_connection_that_runs(
    desk: _Desk,
) -> None:
    """With a daemon of the app's own running already: it is started
    again without the two, and the person is told once that one says it
    runs."""
    first = desk.begin()
    assert first.command[-1] == "start"
    _its_daemon_says(desk)
    _a_service_that_cant_be_read(desk)
    looked = desk.services_removed

    desk.choose(Action.START_AT_LOGIN)

    second = desk.programs.daemon(2)
    assert first.returncode is not None
    assert second.command[-3:] == WITHOUT_BOTH
    # What is there to read is the first daemon's word, which ran with both.
    desk.tray.tick()
    assert desk.shell.told == [] and _nothing_written(desk)
    _its_daemon_says(desk)
    _told(desk, NOT_READ)
    # The entry stays, and the app starts at login beside it.
    assert desk.shell.at_login is True and desk.services_removed == looked


def test_switches_that_could_not_be_written_down_are_off_and_held_for_again(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    _a_service_that_cant_be_read(desk)
    real = local_state.write_file

    def not_the_settings(path: Path, data: bytes) -> None:
        if path.name == "tray.json":
            raise OSError(28, "No space left on device")
        real(path, data)

    monkeypatch.setattr(local_state, "write_file", not_the_settings)

    daemon = desk.begin()
    _its_daemon_says(desk)

    assert daemon.command[-3:] == WITHOUT_BOTH
    _told(desk, NOT_READ)
    monkeypatch.setattr(local_state, "write_file", real)
    desk.tray._unsaved = False
    again = _started_again(desk)
    _its_daemon_says(desk)
    assert again.command[-3:] == WITHOUT_BOTH
    _told(desk, NOT_READ)


def test_an_entry_has_a_name_that_changes_with_what_it_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Linux's and Windows' entries go where these say, when they are set,
    # and not under the home folder given: unset, every entry here is in
    # this test's own folder.
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setattr(install, "_user_id", lambda: 501)
    seen = functools.partial(install.autostart_entry_seen, run=_Launchd())
    entry = install.macos_launchagent_path(tmp_path)

    assert seen(home=tmp_path, platform_name="darwin") is None
    entry.parent.mkdir(parents=True)
    entry.write_bytes(b"<plist>start</plist>")
    first = seen(home=tmp_path, platform_name="darwin")
    assert first is not None and re.fullmatch(r"[0-9a-f]{64}", first)
    assert seen(home=tmp_path, platform_name="darwin") == first
    entry.write_bytes(b"<plist>start --disable-shell</plist>")
    assert seen(home=tmp_path, platform_name="darwin") not in (None, first)
    # An entry that is there and can't be opened has the empty name.
    entry.unlink()
    entry.mkdir()
    assert seen(home=tmp_path, platform_name="darwin") == ""
    # Windows' entry is a task that is registered, and no file: the copy
    # of its XML that `install` keeps is no entry to be seen.
    copy = install.windows_task_xml_path(tmp_path)
    assert tmp_path in copy.parents
    copy.parent.mkdir(parents=True)
    copy.write_bytes(b"<Task/>")
    assert seen(home=tmp_path, platform_name="windows") is None
    assert seen(home=tmp_path, platform_name="windows", beside=True) is None
    # Linux's is a file as well: the one entry, whose command is the one read.
    unit = install.linux_systemd_unit_path(tmp_path)
    assert tmp_path in unit.parents
    assert seen(home=tmp_path, platform_name="linux") is None
    unit.parent.mkdir(parents=True)
    unit.write_bytes(b"[Service]\nExecStart=autogpt-shim start\n")
    assert re.fullmatch(r"[0-9a-f]{64}", seen(home=tmp_path, platform_name="linux") or "")
    assert seen(home=tmp_path, platform_name="linux", beside=True) is None
    unit.unlink()
    unit.mkdir()
    assert seen(home=tmp_path, platform_name="linux") == ""


class _Launchd:
    """What `launchctl` answers of an account's services: `loaded` are the
    labels launchd has, in the account's login session (`gui`) or its
    background one. It keeps what it was asked, and unloads what it is
    told to."""

    def __init__(self, *loaded: str, session: str = "gui", answers: bool = True) -> None:
        self.loaded = set(loaded)
        self.session = session
        self.answers = answers
        self.asked: list[list[str]] = []
        # How long each ask was given, in order.
        self.given: list[float] = []

    def __call__(self, argv: Sequence[str], timeout: float) -> Any:
        assert timeout > 0 and argv[0] == "launchctl"
        self.asked.append(list(argv))
        self.given.append(timeout)
        if not self.answers:
            return install.CommandResult(None, failure="`launchctl` was not found on PATH")
        session, _user, label = argv[2].split("/")
        there = label in self.loaded and session == self.session
        if argv[1] == "bootout" and there:
            self.loaded.discard(label)
        return install.CommandResult(0 if there else 113, "" if there else "Could not find service")

    @property
    def only_asked(self) -> bool:
        """Whether launchd was only ever asked what it has: nothing was
        loaded or unloaded."""
        return all(argv[:2] == ["launchctl", "print"] for argv in self.asked)


EARLIER = install.FORMER_LAUNCHD_LABEL


def _earlier_entry(home: Path) -> Path:
    """The terminal's service's entry under the label it had before."""
    return home / "Library" / "LaunchAgents" / f"{EARLIER}.plist"


def _named(held: bytes) -> str:
    return hashlib.sha256(held).hexdigest()


def _the_real_install(desk: _Desk, home: Path, launchd: _Launchd) -> None:
    """The program, with the package's own reading of a Mac's service, its
    own look for the entries and its own removal of them, in `home` and
    with `launchd` for the service manager."""
    mac: dict[str, Any] = {"home": home, "platform_name": "darwin"}
    desk.tray.end()
    desk.tray = desk.again(
        service_arguments=functools.partial(install.autostart_arguments, **mac),
        service_seen=functools.partial(install.autostart_entry_seen, run=launchd, **mac),
        service_beside=functools.partial(
            install.autostart_entry_seen, run=launchd, beside=True, **mac
        ),
        remove_service=functools.partial(install.uninstall_autostart, run=launchd, **mac),
    )


@pytest.fixture
def a_mac_account(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """An account's home folder on a Mac, and its number for launchd."""
    monkeypatch.setattr(install, "_user_id", lambda: 501)
    home = tmp_path / "home"
    (home / "Library" / "LaunchAgents").mkdir(parents=True)
    return home


def test_a_macs_own_entry_that_cant_be_read_is_held_for(desk: _Desk, a_mac_account: Path) -> None:
    """With the real reading of a Mac's entry: one in the account's
    LaunchAgents that `install` did not write is there, can't be read, and
    has a name."""
    entry = install.macos_launchagent_path(a_mac_account)
    entry.write_bytes(b"not a property list")
    with pytest.raises(ValueError):
        install.autostart_arguments(home=a_mac_account, platform_name="darwin")
    launchd = _Launchd()
    _the_real_install(desk, a_mac_account, launchd)

    daemon = desk.begin()
    _its_daemon_says(desk)

    assert daemon.command[-3:] == WITHOUT_BOTH
    _told(desk, NOT_READ)
    assert entry.read_bytes() == b"not a property list"
    assert _kept(desk)["service_not_read"] == _named(b"not a property list")
    assert launchd.only_asked


def test_a_service_under_the_earlier_label_is_held_for_and_left_where_it_is(
    desk: _Desk, a_mac_account: Path
) -> None:
    """The terminal's service had another label once, and `uninstall`
    still removes one left under it. The reading of the service's command
    looks at this version's label alone: with only the earlier one's file
    there, the app found no service, removed that file, and started its
    own connection with commands and computer use on, whatever the service
    had been set up without."""
    entry = _earlier_entry(a_mac_account)
    held = plistlib.dumps(
        {
            "Label": EARLIER,
            "ProgramArguments": [
                "/usr/local/bin/autogpt-shim",
                *ARGUMENTS,
                "start",
                "--disable-shell",
            ],
            "RunAtLoad": True,
        }
    )
    entry.write_bytes(held)
    # Its service is loaded, as a login loads it.
    launchd = _Launchd(EARLIER)
    # By the reading of the service's command there is no service at all.
    assert install.autostart_arguments(home=a_mac_account, platform_name="darwin") is None
    _the_real_install(desk, a_mac_account, launchd)

    daemon = desk.begin()
    _its_daemon_says(desk)

    assert daemon.command[-3:] == WITHOUT_BOTH
    _told(desk, NOT_READ)
    # Neither its file nor its service was touched.
    assert entry.read_bytes() == held
    assert launchd.only_asked and launchd.loaded == {EARLIER}
    assert _kept(desk)["service_not_read"] == f"{EARLIER}={_named(held)}"


@pytest.mark.parametrize("label", [install.LAUNCHD_LABEL, EARLIER], ids=["this", "earlier"])
def test_a_service_launchd_has_loaded_whose_file_is_gone_is_held_for_and_not_unloaded(
    desk: _Desk, a_mac_account: Path, label: str
) -> None:
    """A service that was loaded and whose file was then deleted runs
    until the next logout as it was set up, and nothing is left to read
    that from. `uninstall` unloads a service by its label, file or none:
    the app, which found no file, took that for no service and unloaded
    it."""
    launchd = _Launchd(label)
    _the_real_install(desk, a_mac_account, launchd)

    daemon = desk.begin()
    _its_daemon_says(desk)

    assert daemon.command[-3:] == WITHOUT_BOTH
    _told(desk, NOT_READ)
    assert launchd.only_asked and launchd.loaded == {label}
    assert _kept(desk)["service_not_read"] == f"loaded:{label}"


def test_with_no_entry_and_nothing_loaded_a_mac_holds_nothing(
    desk: _Desk, a_mac_account: Path
) -> None:
    """The real functions again, for a Mac that never had the terminal's
    service: nothing is held off, and launchd is only asked."""
    launchd = _Launchd()
    _the_real_install(desk, a_mac_account, launchd)

    daemon = desk.begin()
    _its_daemon_says(desk)

    assert daemon.command[-1] == "start" and desk.shell.told == []
    assert _nothing_written(desk) and launchd.only_asked


def test_a_macs_entries_are_each_counted_in_what_is_seen(a_mac_account: Path) -> None:
    home = a_mac_account
    current, earlier = install.macos_launchagent_path(home), _earlier_entry(home)
    launchd = _Launchd()
    seen = functools.partial(
        install.autostart_entry_seen, home=home, platform_name="darwin", run=launchd
    )

    assert seen() is None
    # Asked of each label that has no file, in both of the account's
    # sessions, and nothing but asked.
    assert [argv[1:] for argv in launchd.asked] == [
        ["print", f"gui/501/{install.LAUNCHD_LABEL}"],
        ["print", f"user/501/{install.LAUNCHD_LABEL}"],
        ["print", f"gui/501/{EARLIER}"],
        ["print", f"user/501/{EARLIER}"],
    ]
    # Each of them briefly: they come before the connection is started,
    # one after another, and only look.
    assert set(launchd.given) == {install._LOOK_SECONDS}
    assert install._LOOK_SECONDS * 4 < install._ASK_SECONDS * 2
    assert seen(beside=True) is None

    # The entry under the earlier label, alone: none of it is read.
    earlier.write_bytes(b"<plist>start --disable-shell</plist>")
    alone = seen()
    assert alone == f"{EARLIER}={_named(b'<plist>start --disable-shell</plist>')}"
    assert seen(beside=True) == alone
    earlier.write_bytes(b"<plist>start</plist>")
    assert seen() == f"{EARLIER}={_named(b'<plist>start</plist>')}" != alone

    # Beside this version's entry both are counted, and the earlier one
    # is what the reading of the service's command leaves out.
    current.write_bytes(b"<plist>start --disable-computer-use</plist>")
    this = _named(b"<plist>start --disable-computer-use</plist>")
    assert seen() == f"{install.LAUNCHD_LABEL}={this} {EARLIER}={_named(b'<plist>start</plist>')}"
    assert seen(beside=True) == f"{EARLIER}={_named(b'<plist>start</plist>')}"
    # A label whose file is there is not asked about.
    launchd.asked.clear()
    seen()
    assert launchd.asked == []

    # This version's entry alone has the name it had, and nothing is
    # beside it.
    earlier.unlink()
    assert seen() == this and seen(beside=True) is None
    # One that can't be opened has no name, whichever it is.
    earlier.mkdir()
    assert seen() == "" and seen(beside=True) == ""
    assert launchd.only_asked


@pytest.mark.parametrize("session", ["gui", "user"])
def test_an_entry_launchd_has_loaded_with_no_file_is_an_entry_seen(
    a_mac_account: Path, session: str
) -> None:
    seen = functools.partial(
        install.autostart_entry_seen, home=a_mac_account, platform_name="darwin"
    )

    for label in (install.LAUNCHD_LABEL, EARLIER):
        launchd = _Launchd(label, session=session)
        assert seen(run=launchd) == f"loaded:{label}"
        assert seen(run=launchd, beside=True) == f"loaded:{label}"
        assert launchd.only_asked
    both = _Launchd(install.LAUNCHD_LABEL, EARLIER, session=session)
    assert seen(run=both) == f"loaded:{install.LAUNCHD_LABEL} loaded:{EARLIER}"
    # One with a file beside one without.
    install.macos_launchagent_path(a_mac_account).write_bytes(b"<plist>start</plist>")
    assert seen(run=_Launchd(EARLIER, session=session)) == (
        f"{install.LAUNCHD_LABEL}={_named(b'<plist>start</plist>')} loaded:{EARLIER}"
    )
    # Where launchd can't be asked, whether one is there can't be told,
    # which is not "none is".
    nobody = _Launchd(answers=False)
    assert seen(run=nobody) == "" and seen(run=nobody, beside=True) == ""


@pytest.fixture
def beside_a_service_that_is_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A program beside the terminal's service for its own address, set up
    without commands, whose command the program reads: as on a Mac, where
    a LaunchAgent that `install` wrote is read, and on Windows."""
    made = _a_desk_for(tmp_path, monkeypatch, [*ARGUMENTS, "start", "--disable-shell"])
    _the_stand_ins_run(made, monkeypatch)
    yield made
    made.tray.end()


def test_a_first_start_outside_the_applications_folders_leaves_a_service_in_place(
    beside_a_service_that_is_read: _Desk,
) -> None:
    """From a folder the app does not turn Start at login on from with
    nobody asked, it took a service's place all the same: the service was
    removed, and Start at login turned on with an entry that names the
    folder the app was unpacked to. The service stays there, what it was
    set up without is off in the app, and Start at login is the person's
    to choose."""
    desk = beside_a_service_that_is_read
    desk.shell.manner = Manner.MAC  # type: ignore[misc]
    desk.shell.by_itself = False
    desk.shell.presses = model.NOT_NOW
    looked = desk.services_removed

    _first_start(desk)
    desk.settled()

    assert desk.services_removed == looked and desk.shell.at_login is False
    assert desk.programs.daemon(1).command[-2:] == ["start", "--disable-shell"]
    (asked,) = desk.shell.dialogs
    assert asked.window is not None
    assert model.MAC_RUNS_COMMANDS not in asked.window.does
    # Nothing of starting at login, either way.
    assert model.MAC_WELCOME_AT_LOGIN not in asked.window.notes
    assert model.MAC_WELCOME_NOT_AT_LOGIN not in asked.window.notes

    # Chosen in the menu, it is what the person asked for: the app takes
    # the service's place, there too.
    desk.choose(Action.START_AT_LOGIN)

    assert desk.services_removed == looked + 1 and desk.shell.at_login is True


def test_a_later_start_outside_the_applications_folders_leaves_a_service_in_place(
    beside_a_service_that_is_read: _Desk,
) -> None:
    desk = beside_a_service_that_is_read
    desk.shell.by_itself = False
    looked = desk.services_removed

    daemon = desk.begin()

    assert desk.services_removed == looked and desk.shell.at_login is False
    assert daemon.command[-2:] == ["start", "--disable-shell"]
    assert desk.shell.told == []


def test_a_start_from_where_it_starts_at_login_by_itself_takes_a_services_place(
    beside_a_service_that_is_read: _Desk,
) -> None:
    """As it was, where the app is kept as an installed one is: the
    service goes, and the app starts at login in its place."""
    desk = beside_a_service_that_is_read
    looked = desk.services_removed

    daemon = desk.begin()

    assert desk.services_removed == looked + 1 and desk.shell.at_login is True
    assert daemon.command[-2:] == ["start", "--disable-shell"]


def test_what_taking_a_services_place_came_to_is_not_replaced_at_a_first_start(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A first start outside the Applications folders asks the shell why
    it can't start at login, for its window. That answer took the place
    of whatever taking the service's place had come to: a write that
    failed there was said to nobody."""
    desk.shell.manner = Manner.MAC  # type: ignore[misc]
    desk.shell.by_itself = False
    desk.shell.presses = model.NOT_NOW
    desk.tray.end()
    desk.tray = desk.again(first_start=True)
    _no_sign_in(desk)
    monkeypatch.setattr(
        desk.tray, "_take_the_services_place", lambda **_asked: app.START_AT_LOGIN_FAILED
    )

    desk.tray.begin()
    _until(lambda: desk.shell.dialogs, "the first start's window is up")

    (asked,) = desk.shell.dialogs
    assert asked.window is not None
    assert model.MAC_WELCOME_NOT_AT_LOGIN in asked.window.notes


def test_the_program_looks_for_a_macs_entries_with_the_packages_own_look() -> None:
    """What the program is given where nobody gives it anything: the name
    of all that is there, and of what the reading leaves out."""
    given = inspect.signature(app.Tray.__init__).parameters

    assert given["service_arguments"].default is install.autostart_arguments
    assert given["service_seen"].default is install.autostart_entry_seen
    beside = given["service_beside"].default
    assert isinstance(beside, functools.partial)
    assert (beside.func, beside.args, beside.keywords) == (
        install.autostart_entry_seen,
        (),
        {"beside": True},
    )
    assert given["remove_service"].default is install.uninstall_autostart


def test_an_entry_the_reading_leaves_out_is_held_for_whatever_was_read(desk: _Desk) -> None:
    """A Mac's own entry is read, and one under the earlier label can be
    there beside it. What was read is this address's service,
    which the app would take the place of and remove, and removing it
    takes the other with it, unread. Both stay, and both switches are
    off, under the name of all that is there."""
    desk.service_found = True
    desk.service_starts_with = [*ARGUMENTS, "start", "--disable-shell"]
    desk.service_entry = "all that is there"
    desk.service_beside = "the earlier one"
    looked = desk.services_removed

    daemon = desk.begin()
    _its_daemon_says(desk)

    assert daemon.command[-3:] == WITHOUT_BOTH
    _told(desk, NOT_READ)
    assert desk.services_removed == looked
    assert _kept(desk)["service_not_read"] == "all that is there"


def test_an_entry_met_where_the_reading_found_no_service_has_its_own_name(desk: _Desk) -> None:
    desk.service_beside = "the earlier one"
    looked = desk.services_removed

    daemon = desk.begin()
    _its_daemon_says(desk)

    assert daemon.command[-3:] == WITHOUT_BOTH
    _told(desk, NOT_READ)
    assert desk.services_removed == looked
    assert _kept(desk)["service_not_read"] == "the earlier one"


def test_a_second_look_that_failed_is_an_entry_with_no_name(desk: _Desk) -> None:
    def cant_look() -> str | None:
        raise PermissionError(13, "Permission denied")

    desk.tray.end()
    desk.tray = desk.again(service_beside=cant_look)
    looked = desk.services_removed

    daemon = desk.begin()
    _its_daemon_says(desk)

    assert daemon.command[-3:] == WITHOUT_BOTH
    _told(desk, NOT_READ)
    assert desk.services_removed == looked and "service_not_read" not in _kept(desk)


def test_that_switches_are_off_for_an_entry_is_noted_under_the_lock_it_is_taken_under(
    desk: _Desk,
) -> None:
    """The thread that meets the entry and the tick that says it are two."""
    _a_service_that_cant_be_read(desk)
    tray = desk.tray
    real = tray._saying_of_a_service
    noted_inside: list[tuple[bool, bool]] = []

    class Watched:
        def __enter__(self) -> None:
            real.acquire()
            self.before = tray._off_for_service_not_read

        def __exit__(self, *_exc: object) -> None:
            noted_inside.append((self.before, tray._off_for_service_not_read))
            real.release()

    tray._saying_of_a_service = Watched()  # type: ignore[assignment]

    desk.begin()

    # Went from not noted to noted while the lock was held.
    assert (False, True) in noted_inside


def test_the_login_entry_is_read_again_only_when_its_file_has_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It is asked at every tick, on the thread that draws: a home folder
    that is slow to read made the menu stutter once a second."""
    shell = macos.MacShell(ARGUMENTS, home=tmp_path)
    file = macos.login_agent_file(tmp_path)
    real = plistlib.loads
    read: list[int] = []

    def loads(data: bytes, **options: Any) -> Any:
        read.append(len(data))
        return real(data, **options)

    monkeypatch.setattr(macos.plistlib, "loads", loads)

    # No file: nothing to read, however often it is asked.
    assert shell.start_at_login() is False and shell.start_at_login() is False
    assert read == []
    shell.set_start_at_login(True)
    assert [shell.start_at_login() for _tick in range(5)] == [True] * 5
    assert len(read) == 1
    # Changed by another hand: turned off in the file.
    held = real(file.read_bytes())
    file.write_bytes(plistlib.dumps({**held, "Disabled": True}))
    assert [shell.start_at_login() for _tick in range(3)] == [False] * 3
    assert len(read) == 2
    # The same size at another time is another file to read.
    os.utime(file, ns=(1_000_000_000, 1_000_000_000))
    assert shell.start_at_login() is False and len(read) == 3
    # Written again by the app, and gone.
    shell.set_start_at_login(True)
    assert shell.start_at_login() is True and len(read) == 4
    shell.set_start_at_login(False)
    assert shell.start_at_login() is False and len(read) == 4


def test_every_kind_of_part_is_one_the_window_draws() -> None:
    """A kind is a word, and one that was misspelled was drawn as plain
    text: the kinds are a type."""
    kinds = set(get_args(macos.PartKind))
    windows = [
        welcome(signed_in=False, starts_at_login=True, manner=Manner.MAC),
        welcome(signed_in=True, starts_at_login=False, could_not=True, manner=Manner.MAC),
        Asked("AutoGPT", "A heading", "What it says.", ("OK",)),
    ]

    given = {kind for asked in windows for kind, _text in macos.window_parts(asked)}

    # Every kind there is comes up, and none that is no kind. That the
    # window draws each is the type checker's to hold (assert_never).
    assert given == kinds


# ── The build's programs, inside the app ─────────────────────────────────────


def _in_the_app(monkeypatch: pytest.MonkeyPatch, program: str) -> Path:
    programs = Path(os.sep, "Applications", "AutoGPT.app", "Contents", "MacOS").absolute()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(programs / program))
    return programs


def test_the_apps_own_program_runs_the_shim_beside_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """In the app the tray program is named for the app. It has no command
    line of the shim's: `AutoGPT start` would start a second app."""
    programs = _in_the_app(monkeypatch, "AutoGPT")
    shim = str(programs / "autogpt-shim")

    assert packaged.in_a_mac_app()
    assert packaged.shim_command() == [shim]
    assert packaged.tray_command() == [str(programs / "AutoGPT")]
    assert supervise.daemon_command(["start"]) == [shim, "start"]
    assert packaged.script_command("consent-dialog") == [
        shim,
        "--packaged-helper",
        "consent-dialog",
    ]


def test_the_shim_inside_the_app_names_the_apps_program_beside_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    programs = _in_the_app(monkeypatch, "autogpt-shim")

    assert packaged.shim_command() == [str(programs / "autogpt-shim")]
    assert packaged.tray_command() == [str(programs / "AutoGPT")]


def test_a_program_is_in_a_mac_app_only_in_its_contents_macos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app_folder = str(Path(os.sep, "Applications", "AutoGPT.app"))
    inside = str(Path(app_folder, "Contents", "MacOS", "AutoGPT"))

    assert packaged.mac_app_of(inside) == app_folder
    for elsewhere in (
        str(Path(os.sep, "opt", "autogpt-shim", "autogpt-shim")),
        str(Path(os.sep, "opt", "MacOS", "autogpt-shim")),
        str(Path(app_folder, "Contents", "Frameworks", "cua_driver", "bin", "cua-driver")),
        str(Path(app_folder, "Contents", "Frameworks", "a-program")),
        str(Path(app_folder, "Resources", "MacOS", "a-program")),
        str(Path(os.sep, "Applications", "AutoGPT", "Contents", "MacOS", "AutoGPT")),
    ):
        assert packaged.mac_app_of(elsewhere) is None
    # The folder download is not an app: its program is the shim itself.
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(Path(os.sep, "opt", "autogpt-shim", "AutoGPT")))
    assert not packaged.in_a_mac_app() and packaged.shim_command() == [sys.executable]


# ── The build ────────────────────────────────────────────────────────────────


def test_the_app_has_one_name_and_one_identifier_everywhere(
    scripts: dict[str, ModuleType],
) -> None:
    build = scripts["build_standalone"]

    assert build.MAC_BUNDLE_ID == macos.BUNDLE_ID == packaged.MAC_BUNDLE_ID
    assert packaged.MAC_BUNDLE_ID == "co.agpt.autogpt.localpc"
    assert build.MAC_APP_PROGRAM == packaged.MAC_APP_PROGRAM == "AutoGPT"
    assert build.MAC_APP == "AutoGPT.app" and 'name="AutoGPT.app"' in SPEC
    assert f'name="{packaged.MAC_APP_PROGRAM}",' in SPEC
    assert '"CFBundleName": "AutoGPT"' in SPEC and '"CFBundleDisplayName": "AutoGPT"' in SPEC
    assert model.NAME == "AutoGPT"
    # In the menu bar alone.
    assert '"LSUIElement": True' in SPEC and "LSBackgroundOnly" not in SPEC


def test_what_macos_knows_the_app_by_is_written_down_once(
    scripts: dict[str, ModuleType],
) -> None:
    """The identifier never changes, and was written in three places that
    only a test held to each other. It is the package's to say, once: the
    app has it from there, the build reads it from that file and hands it
    to the build's description, and the check has it from the build."""
    build, check = scripts["build_standalone"], scripts["check_macos_app"]
    written = [
        path.relative_to(ROOT).as_posix()
        for folder in ("autogpt_local_executor", "scripts", "packaging")
        for path in sorted((ROOT / folder).rglob("*"))
        if path.suffix in (".py", ".spec")
        and packaged.MAC_BUNDLE_ID in path.read_text(encoding="utf-8")
    ]

    assert written == ["autogpt_local_executor/packaged.py"]
    assert build._of_the_package("MAC_BUNDLE_ID") == packaged.MAC_BUNDLE_ID
    assert check.MAC_BUNDLE_ID == macos.LOGIN_LABEL == packaged.MAC_BUNDLE_ID
    # The name of the app's program is the package's the same way: it is a
    # word the files hold for other things too, so it is held by where the
    # build takes it from.
    source = (ROOT / "scripts" / "build_standalone.py").read_text(encoding="utf-8")
    for name in ("MAC_APP_PROGRAM", "MAC_BUNDLE_ID"):
        assert f'{name} = _of_the_package("{name}")' in source
    assert build.MAC_APP_PROGRAM == packaged.MAC_APP_PROGRAM
    # The description takes it from the build, and makes no app without it.
    assert f'MAC_BUNDLE_ID = os.environ.get("{build.MAC_APP_BUNDLE_ID}")' in SPEC
    assert "bundle_identifier=MAC_BUNDLE_ID," in SPEC
    assert "if MAC_APP_VERSION and not MAC_BUNDLE_ID:\n    raise SystemExit(" in SPEC


def test_the_app_is_made_for_apple_silicon_alone(scripts: dict[str, ModuleType]) -> None:
    build = scripts["build_standalone"]

    assert {target for target in build.TARGETS if build.has_app(target)} == {"macos-arm64"}
    assert build.app_archive_name("macos-arm64") == "AutoGPT-macos-arm64.zip"
    assert '"LSArchitecturePriority": ["arm64"]' in SPEC


def test_the_command_line_download_holds_no_app_and_no_second_program() -> None:
    """The folder is what the terminal's install and Linux take: the app is
    made beside it, from the same description, and nothing of it goes in."""
    made = SPEC[SPEC.index("if MAC_APP_VERSION:\n") : SPEC.index("COLLECT(  # noqa: F821\n")]

    assert 'analysed("tray_entry.py", UPDATER)' in made and "BUNDLE(  # noqa: F821" in made
    # Nor does what the installed app updates itself with: the folder's
    # own program is analysed without it.
    assert 'analysis = analysed("entry.py")\n' in SPEC
    # The app's program is not among the folder's programs.
    assert "programs.append" not in made and "files +=" not in made
    assert "programs, files = [executable], [analysis.binaries, analysis.datas]" in SPEC
    # The shim beside the app's program is the folder's own file.
    assert '[("autogpt-shim", executable.name, "EXECUTABLE")]' in made
    # And the app's program comes first: the first is the app's own.
    assert made.index("app_program,") < made.index('("autogpt-shim", executable.name')


def test_the_spec_makes_the_app_only_when_it_is_given_its_version(
    scripts: dict[str, ModuleType],
) -> None:
    build = scripts["build_standalone"]

    assert f'os.environ.get("{build.MAC_APP_VERSION}") if ON_MACOS else None' in SPEC
    assert "version=MAC_APP_VERSION," in SPEC and '"CFBundleVersion": MAC_APP_VERSION' in SPEC


@pytest.mark.parametrize(
    ("release", "version"),
    [
        ("autogpt-platform-beta-v0.12.3", "0.12.3"),
        ("autogpt-platform-v1.0.0", "1.0.0"),
        (None, "0.0.1"),
        # No platform release's tag: a build someone made by hand.
        ("a-test-tag", "0.0.1"),
        ("autogpt-platform-beta-v0.12.3-rc1", "0.0.1"),
    ],
)
def test_the_apps_version_is_the_releases(
    scripts: dict[str, ModuleType], release: str | None, version: str
) -> None:
    assert scripts["build_standalone"].app_version(release) == version


def test_the_app_and_the_windows_app_read_a_releases_version_alike(
    scripts: dict[str, ModuleType],
) -> None:
    build, pack = scripts["build_standalone"], scripts["pack_windows_setup"]

    assert build.RELEASE_VERSION.pattern == pack._RELEASE_VERSION.pattern
    assert build.app_version("autogpt-platform-beta-v0.12.3") == pack.version_of_release(
        "autogpt-platform-beta-v0.12.3"
    )
    # Below every release's, as the Windows app's is for no release.
    assert build.NO_RELEASE_VERSION == "0.0.1"


def test_the_build_is_told_to_make_the_app_for_apple_silicon_and_stops_if_unsigned(
    scripts: dict[str, ModuleType], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = scripts["build_standalone"]
    given: list[dict[str, str]] = []

    def run(*_command: object, env: dict[str, str] | None = None) -> None:
        given.append(dict(env or {}))
        # What PyInstaller leaves.
        (tmp_path / "dist" / build.NAME).mkdir(parents=True, exist_ok=True)
        programs = tmp_path / "dist" / build.MAC_APP / "Contents" / "MacOS"
        programs.mkdir(parents=True, exist_ok=True)
        for name in (build.MAC_APP_PROGRAM, build.NAME):
            (programs / name).write_bytes(b"")

    monkeypatch.setattr(build, "run", run)
    # A setting of the shell the build is run in decides nothing.
    monkeypatch.setenv(build.MAC_APP_VERSION, "9.9.9")
    monkeypatch.setenv(build.MAC_APP_BUNDLE_ID, "com.example.another")

    build.build(Path("python"), tmp_path, "macos-arm64", "autogpt-platform-beta-v0.12.3")
    build.build(Path("python"), tmp_path, "macos-x86_64", "autogpt-platform-beta-v0.12.3")
    build.build(Path("python"), tmp_path, "linux-x86_64")

    assert [env.get(build.MAC_APP_VERSION) for env in given] == ["0.12.3", None, None]
    # With what macOS knows the app by, which the description has from here.
    assert [env.get(build.MAC_APP_BUNDLE_ID) for env in given] == [
        packaged.MAC_BUNDLE_ID,
        None,
        None,
    ]
    assert given[0]["PYINSTALLER_STRICT_BUNDLE_CODESIGN_ERROR"] == "1"


def test_a_build_that_left_no_app_stops(
    scripts: dict[str, ModuleType], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = scripts["build_standalone"]

    def run(*_command: object, env: dict[str, str] | None = None) -> None:
        (tmp_path / "dist" / build.NAME).mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(build, "run", run)

    with pytest.raises(SystemExit, match="AutoGPT"):
        build.build(Path("python"), tmp_path, "macos-arm64")


def _a_built_app(build: ModuleType, tmp_path: Path) -> tuple[Path, Path]:
    """An app as PyInstaller leaves one, and the driver's wheel unpacked."""
    made = tmp_path / "dist" / build.MAC_APP
    for folder in ("MacOS", "Frameworks", "Resources"):
        (made / "Contents" / folder).mkdir(parents=True)
    unpacked = tmp_path / "driver"
    (unpacked / "cua_driver" / "bin").mkdir(parents=True)
    (unpacked / "cua_driver-0.38.0.dist-info").mkdir()
    # A program for one architecture, as `thin` leaves it alone.
    program = bytes.fromhex("cffaedfe") + (0x0100000C).to_bytes(4, "little") + b"the driver"
    (unpacked / "cua_driver" / "bin" / "cua-driver").write_bytes(program)
    (unpacked / "cua_driver" / "libcua_driver_sdk.dylib").write_bytes(b"a library")
    return made, unpacked


@not_on_windows
def test_what_the_build_adds_to_the_app_goes_where_macos_wants_it_and_is_signed(
    scripts: dict[str, ModuleType], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The driver's program among the libraries, where the shim looks for
    it; the licences and the release's tag in the app's resources. Then
    the app is signed again, since PyInstaller signed it before these were
    there: ad hoc, and not `--deep`, which would sign the driver's program
    over its maker's signature."""
    build = scripts["build_standalone"]
    made, unpacked = _a_built_app(build, tmp_path)
    licence = tmp_path / "LICENSE.txt"
    licence.write_text("a licence", encoding="utf-8")
    ran: list[list[str]] = []
    monkeypatch.setattr(
        build, "run", lambda *command, env=None: ran.append(list(map(str, command)))
    )

    build.finish_app(
        made,
        unpacked,
        "macos-arm64",
        {"a-package-1.0": [str(licence)], "cua-driver-0.38.0": []},
        "autogpt-platform-beta-v0.12.3",
    )

    contents = made / "Contents"
    driver = contents / "Frameworks" / "cua_driver" / "bin" / "cua-driver"
    assert driver.read_bytes().endswith(b"the driver") and os.access(driver, os.X_OK)
    assert sorted(path.name for path in driver.parent.iterdir()) == ["cua-driver"]
    assert not list(contents.rglob("libcua_driver_sdk*"))
    assert (contents / "Resources" / "LICENSE").is_file()
    assert (contents / "Resources" / "licenses" / "a-package-1.0" / "LICENSE.txt").is_file()
    assert any((contents / "Resources" / "licenses").glob("cua-driver-0.38.0/*"))
    # The tag is a file among the resources, linked from where the shim
    # reads it: beside what it imports.
    kept = contents / "Resources" / packaged.RELEASE_FILE
    read_at = contents / "Frameworks" / packaged.RELEASE_FILE
    assert kept.read_bytes() == b"autogpt-platform-beta-v0.12.3\n" and not kept.is_symlink()
    assert read_at.is_symlink() and os.readlink(read_at) == os.path.join(
        "..", "Resources", packaged.RELEASE_FILE
    )
    assert read_at.read_bytes() == kept.read_bytes()
    assert ran == [
        ["codesign", "--force", "--sign", "-", str(made)],
        ["codesign", "--verify", "--deep", "--strict", str(made)],
    ]


def test_an_app_for_no_release_records_none(
    scripts: dict[str, ModuleType], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = scripts["build_standalone"]
    made, unpacked = _a_built_app(build, tmp_path)
    monkeypatch.setattr(build, "run", lambda *command, env=None: None)

    build.finish_app(made, unpacked, "macos-arm64", {"cua-driver-0.38.0": []}, None)

    assert not list(made.rglob(packaged.RELEASE_FILE))


def test_the_shim_looks_for_the_driver_where_the_app_has_it(
    scripts: dict[str, ModuleType],
) -> None:
    """Inside an app, what Python imports from is `Contents/Frameworks`:
    the shim looks for the driver under each folder it imports from."""
    from autogpt_local_executor.computer_use import driver

    build = scripts["build_standalone"]
    source = Path(driver.__file__).read_text(encoding="utf-8")

    assert build.APP_DRIVER_FOLDER == Path("Contents", "Frameworks", "cua_driver", "bin")
    assert build.APP_DRIVER_FOLDER.parts[2:] == build.DRIVER_FOLDER.parts[1:]
    assert '"cua_driver"' in source and '"bin"' in source


def test_the_app_is_packed_with_ditto_which_keeps_its_links(
    scripts: dict[str, ModuleType], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plain zip follows an app's links and drops its programs' modes:
    what comes out is no app."""
    build = scripts["build_standalone"]
    ran: list[list[str]] = []
    monkeypatch.setattr(
        build, "run", lambda *command, env=None: ran.append(list(map(str, command)))
    )
    out = tmp_path / "out"
    stale = out / "AutoGPT-macos-arm64.zip"
    out.mkdir()
    stale.write_bytes(b"an earlier build's")

    packed = build.archive_app(tmp_path / "AutoGPT.app", out, "macos-arm64")

    assert packed == stale and not stale.exists()
    assert ran == [
        ["ditto", "-c", "-k", "--keepParent", str(tmp_path / "AutoGPT.app"), str(packed)]
    ]


def test_the_apps_icon_is_the_file_its_script_packs(scripts: dict[str, ModuleType]) -> None:
    """The file is committed, with the script that packed it: each picture
    in it is kept whole, under the names macOS has for its size."""
    icon = scripts["make_macos_icon"]
    packed = icon.ICON.read_bytes()

    held = icon.pictures_of(packed)

    assert {name: icon.width_of(picture) for name, picture in held.items()} == {
        b"icp4": 16,
        b"icp5": 32,
        b"ic11": 32,
        b"ic08": 256,
        b"ic13": 256,
    }
    pictures = {icon.width_of(picture): picture for picture in held.values()}
    assert icon.icns(list(pictures.values())) == packed
    assert icon.icns(list(reversed(pictures.values()))) == packed
    assert 'icon=str(HERE / "macos" / "AutoGPT.icns")' in SPEC
    assert icon.ICON == STANDALONE / "macos" / "AutoGPT.icns"


def test_a_picture_that_is_no_square_png_or_of_no_size_macos_has_is_refused(
    scripts: dict[str, ModuleType],
) -> None:
    icon = scripts["make_macos_icon"]
    (picture,) = {
        p for name, p in icon.pictures_of(icon.ICON.read_bytes()).items() if name == b"icp4"
    }

    with pytest.raises(SystemExit):
        icon.icns([b"not a picture"])
    with pytest.raises(SystemExit):
        icon.icns([picture, picture])
    # 20 pixels wide: a size the tile is drawn at, and macOS has no icon of.
    twenty = picture[:16] + (20).to_bytes(4, "big") * 2 + picture[24:]
    with pytest.raises(SystemExit):
        icon.icns([twenty])
    with pytest.raises(ValueError):
        icon.pictures_of(icon.ICON.read_bytes()[:-1])


# ── The check on the build machine ───────────────────────────────────────────


def test_the_check_expects_the_first_window_the_app_shows(scripts: dict[str, ModuleType]) -> None:
    check = scripts["check_macos_app"]

    def window(**more: Any) -> list[str]:
        said = welcome(signed_in=False, manner=Manner.MAC, **more)
        assert check.FIRST_BUTTONS == list(said.buttons)
        return [text for _kind, text in macos.window_parts(said)]

    # From an Applications folder, from elsewhere, from where macOS moved
    # the app to, and beside an entry of the terminal's service.
    assert check.FIRST_WINDOW == window(starts_at_login=True)
    assert check.FIRST_WINDOW_ELSEWHERE == window(starts_at_login=False)
    assert check.MOVE_IT == macos.CANT_FROM_HERE
    assert check.FIRST_WINDOW_MOVED_ASIDE == window(
        starts_at_login=False, could_not=True, why_not_at_login=macos.CANT_FROM_HERE
    )
    assert check.FIRST_WINDOW_BESIDE == window(
        starts_at_login=True, allowed=BOTH_OFF, service_not_read=True
    )
    assert check.NOT_READ_SAID == model.service_not_read(BOTH_OFF)
    # Beside the terminal's own connection, which is signed in and has
    # both on: what it has, and nothing of switches the menu can't change.
    beside = welcome(
        signed_in=True,
        starts_at_login=True,
        allowed=Allowed(computer_use_in_menu=False, commands_in_menu=False),
        manner=Manner.MAC,
    )
    assert check.FIRST_WINDOW_BESIDE_A_CONNECTION == [
        text for _kind, text in macos.window_parts(beside)
    ]
    assert check.SIGNED_IN_BUTTONS == list(beside.buttons)


@not_on_windows
def test_the_checks_stand_in_for_the_terminals_daemon_holds_the_lock_a_daemon_takes(
    tmp_path: Path,
) -> None:
    """The check stands in for a daemon that has the connection: the app's
    own daemon must find the address's lock held, as it would."""
    import fcntl

    source = (ROOT / "scripts" / "check_macos_app.py").read_text(encoding="utf-8")
    assert 'with open(where / "lock", "a+b") as lock:' in source
    assert "fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)" in source
    where = tmp_path / "state" / "an-address"
    where.mkdir(parents=True)

    with open(where / "lock", "a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert local_state.take_lock(where / "lock") == (None, False)

    held, free = local_state.take_lock(where / "lock")
    assert held is not None and free
    held.close()


def test_the_checks_stand_in_connection_is_connected_since_one_time(
    scripts: dict[str, ModuleType], tmp_path: Path
) -> None:
    """A daemon says since when it is connected, and that does not move.
    Taken anew at each write, the app's "Connected since 16:23." turned
    16:24 between two looks at one menu, and the check failed for it."""
    check = scripts["check_macos_app"]
    says = check.Connection(tmp_path, 4321)

    says.say()
    first = json.loads((tmp_path / "status.json").read_bytes())
    says.say(busy=True)
    second = json.loads((tmp_path / "status.json").read_bytes())

    assert first["since"] == second["since"] == says.since
    assert second["busy"] is True and second["written_at"] >= first["written_at"]
    assert not (tmp_path / "status.json.check").exists()


def test_the_check_puts_its_stand_ins_where_the_app_looks(
    scripts: dict[str, ModuleType], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A path such as macOS makes up for a copy it moved aside, an entry of
    the terminal's service that can't be read, and the account's own
    Applications folder, as the app takes each."""
    check = scripts["check_macos_app"]
    home = tmp_path / "home"

    def program_in(folder: Path) -> str:
        """The app's program in `folder`, as a Mac writes a path: the app
        reads one for what a Mac puts in it, on a Mac alone."""
        return (folder / "AutoGPT.app" / "Contents" / "MacOS" / "AutoGPT").as_posix()

    moved = program_in(tmp_path / check.MOVED_ASIDE)
    assert macos.why_not_at_login_from(moved) == macos.CANT_FROM_HERE
    assert not macos.in_applications(moved, home)
    assert macos.in_applications(program_in(home / "Applications"), home)
    assert not macos.in_applications(program_in(tmp_path / "unpacked"), home)

    assert home / check.SERVICE_AGENT == install.macos_launchagent_path(home)
    # The label the service had before, from its one place, and its entry.
    assert check.earlier_label() == install.FORMER_LAUNCHD_LABEL
    source = (ROOT / "scripts" / "check_macos_app.py").read_text(encoding="utf-8")
    assert 'app.home / "Library" / "LaunchAgents" / f"{earlier_label()}.plist"' in source
    assert _earlier_entry(home) == home / "Library" / "LaunchAgents" / f"{EARLIER}.plist"
    entry = check.a_terminals_entry(home, "as it was first set up")
    with pytest.raises(ValueError):
        install.autostart_arguments(home=home, platform_name="darwin")
    monkeypatch.setattr(install, "_user_id", lambda: 501)
    seen = functools.partial(
        install.autostart_entry_seen, home=home, platform_name="darwin", run=_Launchd()
    )
    first = seen()
    check.a_terminals_entry(home, "set up again, with other options")
    again = seen()
    assert first and again and first != again and entry.is_file()
    # What the app writes down for it, where the check looks for it.
    assert app.SERVICE_SEEN == "service_not_read"
    source = (ROOT / "scripts" / "check_macos_app.py").read_text(encoding="utf-8")
    assert f'settings[0].get("{app.SERVICE_SEEN}")' in source
    assert f'kept.get("{app.SERVICE_SEEN}")' in source
    assert f'"tray" / "{hooks.STARTED}"' in source


def test_the_check_takes_a_connections_last_word_for_what_it_ran_with(
    scripts: dict[str, ModuleType], tmp_path: Path
) -> None:
    """The check reads what the app's own connection ran with from what a
    daemon says of itself as it ends."""
    check = scripts["check_macos_app"]
    opened = check.App(tmp_path / "AutoGPT.app", tmp_path, {"HOME": str(tmp_path)}, tmp_path)
    says = local_state.DaemonState(opened.own / "state" / "a-name", computer_use=False)

    says.set(local_state.CONNECTING)
    assert opened.connection_said(since=0.0) is None, "it has not ended"
    says.close("signed_out")

    said = opened.connection_said(since=0.0)
    assert said is not None and (said["computer_use"], said["commands"]) == (False, True)
    assert opened.connection_ran_with(since=0.0) == (False, True)
    assert opened.connection_said(since=time.time() + 60) is None, "one from before the start"


def test_the_check_expects_the_menus_the_app_shows(scripts: dict[str, ModuleType]) -> None:
    check = scripts["check_macos_app"]
    signed_out = view(SIGNED_OUT, Manner.MAC)
    connected = view(CONNECTED, Manner.MAC)
    not_working = view(NOT_WORKING, Manner.MAC)

    assert check.SIGNED_OUT_MENU == [entry.label for entry in signed_out.menu if entry.label]
    assert signed_out.tooltip == "AutoGPT\nNot signed in."
    assert check.CONNECTED_MENU == [entry.label for entry in connected.menu if entry.label][1:]
    # The check gives the connection a word for computer use that can't
    # work, and reads the sentence for it from the app.
    assert check.PROBLEM in local_state.NO_COMPUTER_USE
    assert not_working.menu[1].label == local_state.NO_COMPUTER_USE[PROBLEM]
    # What the app says, in an alert, of a config file it can't load.
    assert check.CANT_START == local_state.WHY["setting"]
    source = Path(app.__file__).read_text(encoding="utf-8")
    assert (
        source.count('shell.tell(model.NAME, local_state.WHY["setting"])\n        return 78') == 2
    )
    assert (check.CANT_START_EXIT, model.NAME) == (78, "AutoGPT")
    assert Path(check.LOGIN_AGENT) == macos.login_agent_file(Path("home")).relative_to("home")
    assert check.MAC_BUNDLE_ID == macos.BUNDLE_ID


def test_what_the_checks_stand_in_says_is_what_a_connection_says(
    scripts: dict[str, ModuleType], tmp_path: Path
) -> None:
    """The check writes the state of a connection it has none of. Read as
    the app reads a daemon's, it is a Mac that is connected, in use, or
    connected with computer use that macOS has not allowed."""
    check = scripts["check_macos_app"]
    assert check.STATE_VERSION == local_state.STATE_VERSION

    def read(**more: Any) -> State:
        said = check.connection(4321, NOW, **more)
        (tmp_path / "status.json").write_bytes(json.dumps(said).encode("utf-8"))
        state = local_state.read(tmp_path, clock=lambda: NOW, runs=lambda pid: pid == 4321)
        assert state is not None
        return state

    connected = read()
    assert connected.live and connected.connected and connected.signed_in is True
    assert (connected.computer_use, connected.commands, connected.pid) == (True, True, 4321)
    assert connected.computer_use_problem is None and not connected.in_use(NOW)
    shown = view(_facts(connected), Manner.MAC)
    assert shown.icon is Icon.CONNECTED and shown.tooltip.startswith("AutoGPT\nConnected since ")

    assert view(_facts(read(busy=True)), Manner.MAC).icon is Icon.IN_USE
    problem = read(computer_use_problem=check.PROBLEM)
    said = view(_facts(problem), Manner.MAC).menu[1]
    assert said.label == local_state.NO_COMPUTER_USE[check.PROBLEM] and said.action is None
    # A sentence long enough to be drawn in lines.
    assert len(said.label) > macos.TEXT_CHARACTERS


@not_on_windows
def test_the_checks_stand_in_stays_and_stops_when_it_is_asked_as_a_daemon_is(
    scripts: dict[str, ModuleType], tmp_path: Path
) -> None:
    check = scripts["check_macos_app"]
    stand_in = tmp_path / "autogpt-shim"
    stand_in.write_text(check.STAND_IN, encoding="utf-8")
    stand_in.chmod(0o755)
    # Two addresses' state folders, of which the stand-in looks in the
    # first one first.
    another = tmp_path / "own" / "state" / "0000000000000000"
    its_own = tmp_path / "own" / "state" / "ffffffffffffffff"
    says = tmp_path / "pid"
    env = dict(
        os.environ,
        AUTOGPT_SHIM_FALLBACK_DIR=str(tmp_path / "own"),
        AUTOGPT_CHECK_STAND_IN=str(says),
    )

    # Any other command of the shim's ends at once, with nothing said.
    once = subprocess.run([str(stand_in), "--platform-url", "x", "auth"], env=env, timeout=30)
    assert once.returncode == 0 and not says.exists()

    started = subprocess.Popen([str(stand_in), "--platform-url", "x", "start"], env=env)
    try:
        _until(says.is_file, "the stand-in said which process it is")
        _until(lambda: says.read_text(encoding="ascii").strip() != "", "and wrote the number")
        assert int(says.read_text(encoding="ascii")) == started.pid
        # A stop asked of another process, where the stand-in looks first,
        # and then its own: it ends for its own, having looked at the
        # other's and left it where it was.
        local_state.ask_to_stop(another, started.pid + 1)
        local_state.ask_to_stop(its_own, started.pid)
        assert started.wait(30) == 0
        assert (another / "stop").read_text(encoding="ascii") == str(started.pid + 1)
        assert not (its_own / "stop").exists()
    finally:
        if started.poll() is None:
            started.kill()
        started.wait(30)


def test_the_check_reads_rows_that_hold_sentences_and_text_of_several_lines(
    scripts: dict[str, ModuleType],
) -> None:
    check = scripts["check_macos_app"]
    row, field = check.ROW, check.FIELD
    printed = (
        f"1{field}1{field}missing value{field}AutoGPT: Not signed in.{field}900{field}0"
        f"{field}24{field}24{field}AutoGPT\nNot signed in.{row}"
        f"AXStaticText{field}{field}To turn that off, choose its icon.{field}\n"
    )

    read = check.rows(subprocess.CompletedProcess([], 0, printed, ""))

    assert read == [
        [
            "1",
            "1",
            "",
            "AutoGPT: Not signed in.",
            "900",
            "0",
            "24",
            "24",
            "AutoGPT\nNot signed in.",
        ],
        ["AXStaticText", "", "To turn that off, choose its icon.", ""],
    ]
    # A script that failed answers nothing, which is not "no rows found".
    assert check.rows(subprocess.CompletedProcess([], 1, "", "not allowed")) == []
    assert check.around(read[0], wide=420, high=60) == (750, 0, 420, 60)
    assert check.around(["1", "1"], wide=420, high=60) is None
    assert check.ticked("✓") and not check.ticked("") and not check.ticked(" ")


def test_the_check_starts_the_app_where_it_reaches_nothing_of_the_persons(
    scripts: dict[str, ModuleType],
) -> None:
    source = (ROOT / "scripts" / "check_macos_app.py").read_text(encoding="utf-8")

    # Keyring's backend that keeps nothing, a folder of the app's own, a
    # home of its own, and the stand-in for launchctl first on PATH.
    assert 'PYTHON_KEYRING_BACKEND="keyring.backends.null.Keyring"' in source
    assert "AUTOGPT_SHIM_FALLBACK_DIR=str(self.own)" in source
    assert "hostile_environment(scratch)" in source
    assert 'line.startswith("launchctl print ")' in source
    assert '"keyring.backends.null"' in SPEC


# ── CI ───────────────────────────────────────────────────────────────────────


def _standalone_workflow() -> str:
    return (WORKFLOWS / "local-executor-standalone.yml").read_text(encoding="utf-8")


def test_ci_checks_the_app_on_the_mac_that_built_it_and_keeps_its_pictures() -> None:
    workflow = _standalone_workflow()

    checked = workflow.index("python scripts/check_macos_app.py dist/AutoGPT-macos-arm64.zip")
    assert workflow.index("python scripts/build_standalone.py --out dist") < checked
    assert "--pictures dist/app-pictures" in workflow
    # Before the build's own check, whose `doctor` leaves a window of
    # macOS's own about the keychain in front of everything on the desktop:
    # the app's window was photographed behind it.
    assert checked < workflow.index('python scripts/check_standalone.py "$ARCHIVE"')
    # The app and its pictures are kept, the pictures also where a check failed.
    assert "name: local-executor-app-macos-arm64" in workflow
    assert "path: local_executor/dist/AutoGPT-macos-arm64.zip" in workflow
    pictures = workflow[workflow.index("name: local-executor-app-pictures-macos-arm64") - 400 :]
    assert "if: always() && matrix.target == 'macos-arm64'" in pictures
    assert "path: local_executor/dist/app-pictures" in pictures
    assert workflow.count("matrix.target == 'macos-arm64'") >= 3


def test_the_app_is_not_among_what_a_release_attaches() -> None:
    """A release attaches what the build jobs kept under the downloads'
    own names, and stops for a file none of them hashed. The app is not
    attached to a release yet: it is kept under a name of its own."""
    release = (WORKFLOWS / "local-executor-release.yml").read_text(encoding="utf-8")
    (pattern,) = re.findall(r"pattern: (\S+)", release)

    for kept in re.findall(r"name: (local-executor-app-\S+)", _standalone_workflow()):
        assert not fnmatch.fnmatch(kept.replace("${{ matrix.target }}", "macos-arm64"), pattern)
    assert not fnmatch.fnmatch("AutoGPT-macos-arm64.zip", "autogpt-shim-*")


# ── The calls, on a Mac ──────────────────────────────────────────────────────


def _in_the_menu_bar(shell: macos.MacShell) -> Callable[[], None]:
    """Put the shell's icon in the menu bar without running the app's
    loop, and give what takes it out again."""
    appkit = macos._appkit()
    shell._app()
    shell._target = macos._target_class().alloc().initWithShell_(shell)
    bar = appkit.NSStatusBar.systemStatusBar()
    shell._item = bar.statusItemWithLength_(appkit.NSVariableStatusItemLength)
    shell._menu = appkit.NSMenu.alloc().initWithTitle_("AutoGPT")
    shell._menu.setAutoenablesItems_(False)
    shell._menu.setDelegate_(shell._target)
    shell._item.setMenu_(shell._menu)

    def out() -> None:
        bar.removeStatusItem_(shell._item)
        shell._item = shell._menu = None

    return out


@on_a_mac
def test_the_menu_appkit_holds_is_the_views() -> None:
    pytest.importorskip("AppKit")
    shell = macos.MacShell(ARGUMENTS)
    out = _in_the_menu_bar(shell)
    try:
        shown = view(CONNECTED, Manner.MAC)

        assert shell.show(shown) is True

        items = list(shell._menu.itemArray())
        expected = macos.menu_rows(shown)
        assert len(items) == len(expected)
        for item, row in zip(items, expected):
            assert bool(item.isSeparatorItem()) == (not row.title)
            if not row.title:
                continue
            assert str(item.title()) == row.title
            assert bool(item.isEnabled()) == row.enabled
            assert bool(item.state()) == row.ticked
            assert int(item.tag()) == row.place
            assert str(item.keyEquivalent()) == row.key
        button = shell._item.button()
        assert str(button.toolTip()) == shown.tooltip
        assert str(button.accessibilityLabel()) == macos.spoken(shown)
        image = button.image()
        assert image is not None, "the icon's picture was loaded"
        assert (image.size().width, image.size().height) == (macos.ICON_POINTS, macos.ICON_POINTS)
    finally:
        out()


@on_a_mac
@pytest.mark.parametrize("icon", list(Icon))
def test_each_icons_picture_is_one_appkit_can_draw(icon: Icon) -> None:
    pytest.importorskip("AppKit")
    shell = macos.MacShell()

    image = shell._image(icon)

    assert image is not None and len(image.representations()) >= 1
    assert image.isTemplate() is False


@on_a_mac
def test_what_is_chosen_is_the_entry_the_menu_showed() -> None:
    """The view can move while the menu is open. The rows stay as they
    were, and a row chosen is what it said it was."""
    pytest.importorskip("AppKit")
    shell = macos.MacShell(ARGUMENTS)
    chosen: list[Action] = []
    shell._chosen = chosen.append
    out = _in_the_menu_bar(shell)
    try:
        shown = view(CONNECTED, Manner.MAC)
        shell.show(shown)
        before = [str(item.title()) for item in shell._menu.itemArray()]
        rows = {str(item.title()): item for item in shell._menu.itemArray()}
        pause, state = rows["Pause"], shell._menu.itemArray()[0]

        # The menu opens, and the state moves under it.
        shell._target.menuWillOpen_(shell._menu)
        shell.show(view(SIGNED_OUT, Manner.MAC))
        assert [str(item.title()) for item in shell._menu.itemArray()] == before

        # Closed, the menu is made again as it is about to open: opened
        # again before the next tick, it showed the rows from before.
        shell._target.menuDidClose_(shell._menu)
        shell._target.menuNeedsUpdate_(shell._menu)
        titles = [str(item.title()) for item in shell._menu.itemArray()]
        assert "Sign in…" in titles and "Sign out" not in titles
        # And at a tick.
        shell.show(view(CONNECTED, Manner.MAC))
        shell._view = view(UPDATE_WAITS, Manner.MAC)
        shell._on_tick()
        assert model.UPDATE_READY in [str(item.title()) for item in shell._menu.itemArray()]
        # The row that was chosen is still Pause, though the menu holds
        # other rows by now.
        shell._target.chosen_(pause)
        assert chosen == [Action.PAUSE]
        # A row that is only text does nothing.
        shell._target.chosen_(state)
        assert chosen == [Action.PAUSE]
    finally:
        out()


@on_a_mac
def test_a_sentence_in_the_menu_is_drawn_in_lines_and_read_whole() -> None:
    pytest.importorskip("AppKit")
    shell = macos.MacShell(ARGUMENTS)
    out = _in_the_menu_bar(shell)
    try:
        shell.show(view(NOT_WORKING, Manner.MAC))

        item = shell._menu.itemArray()[1]

        said = str(item.title())
        assert " ".join(said.split()) == local_state.NO_COMPUTER_USE[PROBLEM]
        assert "\n" in str(item.attributedTitle().string()) and not item.isEnabled()
    finally:
        out()


def test_the_app_finishes_launching_once_before_it_says_anything() -> None:
    """What the app says before its loop runs (a setting that keeps it from
    starting) was on the screen and was no window of the app's to what
    reads the screen. The app finishes launching first, as its loop would
    have it do, and only where the loop has not."""

    class App:
        def __init__(self, running: bool) -> None:
            self.running, self.finished = running, 0

        def isRunning(self) -> bool:  # noqa: N802
            return self.running

        def finishLaunching(self) -> None:  # noqa: N802
            self.finished += 1

    shell, before_its_loop = macos.MacShell(), App(running=False)
    shell._launch(before_its_loop)
    shell._launch(before_its_loop)
    assert before_its_loop.finished == 1

    in_its_loop = App(running=True)
    macos.MacShell()._launch(in_its_loop)
    assert in_its_loop.finished == 0


@on_a_mac
def test_an_alert_is_shown_once_the_app_has_launched_and_answers_with_its_button(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    appkit = pytest.importorskip("AppKit")
    shell = macos.MacShell(ARGUMENTS)
    order: list[str] = []
    shown: list[tuple[str, str, list[str]]] = []
    first = int(appkit.NSAlertFirstButtonReturn)
    answers = iter([first + 1, first, first, int(appkit.NSModalResponseAbort), first])

    def modal(alert: Any) -> int:
        order.append("shown")
        titles = [str(button.title()) for button in alert.buttons()]
        shown.append((str(alert.messageText()), str(alert.informativeText()), titles))
        return next(answers)

    monkeypatch.setattr(shell, "_launch", lambda _app: order.append("launched"))
    monkeypatch.setattr(shell, "_modal", modal)

    # A question: No is the first button, which a stray Return presses.
    assert shell.confirm("Install the update now?", "A chat is using this Mac.") is True
    assert shell.confirm("Install the update now?", "A chat is using this Mac.") is False
    assert order[:2] == ["launched", "shown"]
    assert shown[0] == ("Install the update now?", "A chat is using this Mac.", ["No", "Yes"])
    # A question with buttons of its own and no parts is an alert too.
    plain = Asked("AutoGPT", "A heading", "What it says.", ("Sign in", "Not now"))
    assert shell.ask(plain) == "Sign in"
    assert shown[2] == ("AutoGPT", "A heading\n\nWhat it says.", ["Sign in", "Not now"])
    # One that the app's end took away is no button chosen.
    assert shell.confirm("Install the update now?", "A chat is using this Mac.") is False
    shell.tell("AutoGPT", "Said while the app runs.")
    # And nothing is shown once the app has quit.
    shell._ended = True
    shell.tell("AutoGPT", "Never shown.")
    assert [said[1] for said in shown][-1] == "Said while the app runs." and len(shown) == 5


def _all_views(view_: Any) -> list[Any]:
    """A view and every view in it, but for what a button is made of: its
    title is drawn by a label of AppKit's own, which is the button's."""
    found = [view_]
    if isinstance(view_, macos._appkit().NSButton):
        return found
    for child in view_.subviews():
        found += _all_views(child)
    return found


@on_a_mac
def test_the_first_window_holds_its_sentences_and_buttons_in_order() -> None:
    """Labels and buttons of AppKit's own, from the top: what a person
    sees, and what VoiceOver reads, in this order."""
    appkit = pytest.importorskip("AppKit")
    shell = macos.MacShell(ARGUMENTS)
    shell._app()
    shell._target = macos._target_class().alloc().initWithShell_(shell)
    asked = welcome(signed_in=False, starts_at_login=True, manner=Manner.MAC)

    window, held = shell._window(asked)

    try:
        assert [str(button.title()) for button in held] == ["Sign in", "Not now"]
        assert str(window.title()) == "AutoGPT"
        views = _all_views(window.contentView())
        # Of a control, the cell is what VoiceOver reads.
        labels = [
            str(found.stringValue())
            for found in views
            if isinstance(found, appkit.NSTextField) and found.cell().isAccessibilityElement()
        ]
        assert labels == [text for _kind, text in macos.window_parts(asked)]
        buttons = [found for found in views if isinstance(found, appkit.NSButton)]
        assert [str(button.title()) for button in buttons] == ["Sign in", "Not now"]
        # Return presses Sign in, and Escape Not now.
        assert [str(button.keyEquivalent()) for button in buttons] == ["\r", "\x1b"]
        images = [found for found in views if isinstance(found, appkit.NSImageView)]
        named = [
            str(found.cell().accessibilityLabel())
            for found in images
            if found.cell().isAccessibilityElement()
        ]
        assert named == ["AutoGPT"], "the logo is named, and VoiceOver passes the list's pictures"
        # Once: a picture's view says nothing of its own beside its cell.
        assert not [found for found in images if found.isAccessibilityElement()]
        # The logo, and macOS's own picture before each line of the list.
        assert asked.window is not None and len(images) == 1 + len(asked.window.does)
        # As wide as it is made, and as tall as what it holds.
        frame = window.contentView().frame()
        assert frame.size.width == macos.WINDOW_WIDTH and frame.size.height > 300
    finally:
        window.close()


@on_a_mac
def test_a_button_of_the_window_answers_its_question() -> None:
    pytest.importorskip("AppKit")
    shell = macos.MacShell(ARGUMENTS)
    shell._app()
    shell._target = macos._target_class().alloc().initWithShell_(shell)
    asked = welcome(signed_in=False, starts_at_login=False, manner=Manner.MAC)
    question = macos._Question(asked)

    assert shell._open(question) is True
    appkit = macos._appkit()
    buttons = [
        found
        for found in _all_views(question.window.contentView())
        if isinstance(found, appkit.NSButton)
    ]
    shell._on_pressed(buttons[1])

    assert question.answered.is_set() and question.answer == "Not now"
    assert shell._questions == []

    # Closed by the button in its corner, it is answered with nothing.
    closed = macos._Question(asked)
    shell._open(closed)
    closed.window.close()
    assert closed.answered.is_set() and closed.answer is None


# ── The window for what macOS has to allow ───────────────────────────────────

PART_WAY = step.step(Found(control=True, read_a_window=True), asked=frozenset({Need.SEE}))
ALL_DONE = step.step(
    Found(
        control=True,
        see=True,
        folders=True,
        scripts=True,
        read_a_window=True,
        took_a_picture=True,
    )
)


def _a_png(width: int = 8, height: int = 5) -> bytes:
    """A picture AppKit can draw, as the driver hands one over."""
    import struct
    import zlib

    def chunk(kind: bytes, data: bytes) -> bytes:
        check = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", check)

    rows = b"".join(b"\x00" + b"\x40\x80\xc0" * width for _row in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def test_the_step_is_read_from_its_heading_down_row_by_row() -> None:
    """What the window holds, in the order VoiceOver reads it: a row is
    its name, the line under it, and its mark or its button."""
    assert macos.step_parts(PART_WAY) == [
        ("heading", "Let Otto use this Mac's screen"),
        ("text", PART_WAY.text),
        ("row", "Control the mouse and keyboard"),
        ("line", "Checked: AutoGPT read the name of the front window."),
        ("mark", "Working"),
        ("row", "See the screen"),
        ("line", PART_WAY.rows[1].line),
        ("row-button", "Open Settings"),
        ("row", "Desktop, Documents and Downloads"),
        ("line", "macOS asks once for each. Better now than in the middle of a chat."),
        ("row-button", "Ask now"),
        ("row", "Control System Events"),
        ("line", PART_WAY.rows[3].line),
        ("row-button", "Ask now"),
        ("button", "Not now"),
        ("button", "Done"),
    ]
    assert macos.step_parts(ALL_DONE) == [
        ("heading", "Otto can use this Mac's screen"),
        ("proof", "This is what AutoGPT sees right now"),
        (
            "proof-note",
            "Taken a moment ago and not kept. Otto only looks while he is working for you.",
        ),
        ("row", "Control the mouse and keyboard"),
        ("mark", "Working"),
        ("row", "See the screen"),
        ("mark", "Working"),
        ("row", "Desktop, Documents and Downloads"),
        ("mark", "Allowed"),
        ("row", "Control System Events"),
        ("mark", "Allowed"),
        ("button", "Done"),
    ]


def test_a_rows_button_is_said_with_its_row() -> None:
    """Two rows can have the same button. VoiceOver says which is which."""
    said = [macos.row_button_said(row) for row in PART_WAY.rows if row.button]

    assert said == [
        "Open Settings: See the screen",
        "Ask now: Desktop, Documents and Downloads",
        "Ask now: Control System Events",
    ]
    assert len(set(said)) == len(said)


def test_each_row_has_a_picture_of_macos_own() -> None:
    assert set(macos.STEP_SYMBOLS) == set(Need)
    assert all(re.fullmatch(r"[a-z0-9.]+", name) for name in macos.STEP_SYMBOLS.values())


def test_voiceover_is_told_what_the_icons_mark_is_for() -> None:
    lost = view(CONNECTED, Manner.MAC)
    lost = View(lost.icon, f"{lost.tooltip}\n{model.MAC_LOST}", lost.menu, attention=True)

    said = macos.spoken(lost)

    assert said.startswith("AutoGPT: Connected since ")
    assert said.endswith(". macOS no longer allows something Otto needs.")
    assert "\n" not in said and ".:" not in said


def _said_of(held: step.Step, picture: bytes | None = None) -> dict[str, Any]:
    """What the app writes down of a window that holds `held`."""
    from autogpt_local_executor.tray.walk import Walk

    walk = Walk(lambda _shown: None, own=Path("unused"), where=Path("unused"))
    walk._drawn = Shown(step=held, picture=picture)
    said = walk.said()
    assert said is not None
    return said


def test_the_check_expects_the_step_the_app_shows(scripts: dict[str, ModuleType]) -> None:
    """The check on the build machine has the window's words written out,
    and reads the window as VoiceOver does. Both are held here to what the
    app says and draws."""
    check = scripts["check_macos_app"]
    nothing = step.step(Found())

    assert (check.STEP_HEADING, check.STEP_DONE_HEADING) == (step.HEADING, step.DONE_HEADING)
    assert check.STEP_TEXT == nothing.text
    assert check.STEP_ROWS == [row.name for row in nothing.rows]
    assert check.STEP_CHECKED == step.CONTROL_CHECKED
    assert check.STEP_PROOF == [step.PROOF_TITLE, step.PROOF_NOTE]
    assert check.STEP_BUTTONS == list(nothing.buttons)
    assert (check.STEP_ENTRY, check.STEP_LOST) == (model.MAC_STEP_ENTRY, model.MAC_LOST)
    assert check.SIGNING_IN == model.Doing.SIGNING_IN.value
    # A row's button is pressed by what VoiceOver says of it.
    assert f"Ask now: {check.STEP_ROWS[0]}" == macos.row_button_said(nothing.rows[0])
    waiting = step.step(Found(), asked=frozenset({Need.CONTROL}))
    assert f"Open Settings: {check.STEP_ROWS[0]}" == macos.row_button_said(waiting.rows[0])
    # The pages the check sees System Settings open on are the rows' own.
    from autogpt_local_executor import macos_grants

    assert set(check.SETTINGS_PAGES) <= set(macos_grants.SETTINGS)
    assert macos_grants.SETTINGS["control"].endswith("Privacy_" + check.SETTINGS_PAGES["control"])
    assert macos_grants.SETTINGS["scripts"].endswith("Privacy_" + check.SETTINGS_PAGES["scripts"])
    # What the check expects VoiceOver to read is what the window is made
    # of, by what the app writes down of it.
    for held in (PART_WAY, ALL_DONE, nothing):
        parts = macos.step_parts(held)
        assert check.step_expected(_said_of(held, _a_png())) == (
            [text for kind, text in parts if kind not in ("row-button", "button")],
            [text for kind, text in parts if kind in ("row-button", "button")],
        )


@not_on_windows
def test_the_checks_stand_in_answers_a_look_as_the_app_reads_one(
    scripts: dict[str, ModuleType], tmp_path: Path
) -> None:
    """On the build machine the app asks its own program what macOS
    allows, and the check's stand-in for that program answers. What it
    prints is read by the app's own reader, and each look it is asked for
    is written down."""
    from autogpt_local_executor import macos_grants

    check = scripts["check_macos_app"]
    shim = tmp_path / "autogpt-shim"
    shim.write_text(check.STAND_IN_THAT_LOOKS, encoding="utf-8")
    shim.chmod(0o755)
    looks = check.Looks(tmp_path / "looks")
    env = {**os.environ, "AUTOGPT_CHECK_LOOKS": str(looks.folder)}

    def look(what: str, also: str = "-") -> subprocess.CompletedProcess[bytes]:
        command = [str(shim), packaged.HELPER_OPTION, macos_grants.LOOK, what, also, "-"]
        return subprocess.run(command, env=env, capture_output=True, timeout=60, check=False)

    nothing = look("grants")
    assert macos_grants.read_answer(nothing.stdout) == macos_grants.Looked(
        accessibility=False, screen_recording=False
    )
    # A proof of what macOS does not allow has read no window.
    assert macos_grants.read_answer(look("prove").stdout) == macos_grants.Looked(
        accessibility=False, screen_recording=False
    )
    picture = _a_png()
    looks.say(picture, accessibility=True, screen_recording=True, folders=True)
    assert macos_grants.read_answer(look("grants", "folders").stdout) == macos_grants.Looked(
        accessibility=True, screen_recording=True, folders=True
    )
    assert macos_grants.read_answer(look("prove").stdout) == macos_grants.Looked(
        accessibility=True,
        screen_recording=True,
        read_a_window=True,
        took_a_picture=True,
        picture=picture,
    )
    # macOS's question for the first two: asked, and not allowed yet.
    assert macos_grants.read_answer(look("ask-control").stdout) == macos_grants.Looked(
        accessibility=False
    )
    assert macos_grants.read_answer(look("ask-see").stdout) == macos_grants.Looked(
        screen_recording=False
    )
    # A look the check has no answer for could not be made.
    assert look("ask-folders").returncode == 1
    looks.answer("ask-folders", folders=False)
    assert macos_grants.read_answer(look("ask-folders").stdout) == macos_grants.Looked(
        folders=False
    )
    assert (looks.asked("grants"), looks.asked("prove"), looks.asked("ask-folders")) == (2, 2, 2)
    assert looks.asked("ask-scripts") == 0
    assert looks.lines()[:2] == ["grants -", "prove -"] and "grants folders" in looks.lines()
    # What macOS no longer says to a look that does not ask.
    looks.forget("folders")
    assert macos_grants.read_answer(look("grants").stdout) == macos_grants.Looked(
        accessibility=True, screen_recording=True
    )

    # With the app's real program beside it, and the check's word, a look
    # goes to that program, as it was asked.
    real = shim.with_name("autogpt-shim.real")
    real.write_text('#!/bin/sh\necho "the real one: $*"\n', encoding="utf-8")
    real.chmod(0o755)
    assert macos_grants.read_answer(look("grants").stdout) is not None
    looks.for_real(True)
    assert look("prove").stdout == b"the real one: --packaged-helper macos-look prove - -\n"
    looks.for_real(False)
    assert macos_grants.read_answer(look("prove").stdout) is not None


@not_on_windows
def test_the_checks_stand_in_holds_a_sign_in_for_as_long_as_the_check_says(
    scripts: dict[str, ModuleType], tmp_path: Path
) -> None:
    check = scripts["check_macos_app"]
    shim = tmp_path / "autogpt-shim"
    shim.write_text(check.STAND_IN_THAT_LOOKS, encoding="utf-8")
    shim.chmod(0o755)
    looks = check.Looks(tmp_path / "looks")
    env = {**os.environ, "AUTOGPT_CHECK_LOOKS": str(looks.folder)}
    in_the_browser = looks.folder / "signing-in"
    in_the_browser.write_bytes(b"")

    signing_in = subprocess.Popen([str(shim), "--platform-url", "http://x", "auth"], env=env)
    try:
        time.sleep(0.6)
        assert signing_in.poll() is None
        in_the_browser.unlink()
        assert signing_in.wait(30) == 0
    finally:
        if signing_in.poll() is None:
            signing_in.kill()
    # Any other command ends at once, as with the plain stand-in.
    revoked = subprocess.run([str(shim), "revoke"], env=env, timeout=30, check=False)
    assert revoked.returncode == 0


def _a_shell_that_draws() -> macos.MacShell:
    shell = macos.MacShell(ARGUMENTS)
    shell._app()
    shell._target = macos._target_class().alloc().initWithShell_(shell)
    return shell


def _read_aloud(window: Any) -> list[str]:
    """The window's sentences, as VoiceOver comes to them."""
    appkit = macos._appkit()
    return [
        str(found.stringValue())
        for found in _all_views(window.contentView())
        if isinstance(found, appkit.NSTextField) and found.cell().isAccessibilityElement()
    ]


def _buttons(window: Any) -> list[Any]:
    appkit = macos._appkit()
    return [
        found for found in _all_views(window.contentView()) if isinstance(found, appkit.NSButton)
    ]


@on_a_mac
@pytest.mark.parametrize("held", [PART_WAY, ALL_DONE])
def test_the_steps_window_holds_its_rows_and_buttons_in_order(held: step.Step) -> None:
    """Labels and buttons of AppKit's own, from the top: what a person
    sees and what VoiceOver reads, in the order step_parts has."""
    appkit = pytest.importorskip("AppKit")
    shell = _a_shell_that_draws()
    pressed: list[str] = []

    shell.walk(Shown(step=held, picture=_a_png() if held.proof else None), pressed.append)

    window = shell._walk_window
    try:
        assert window is not None and str(window.title()) == "AutoGPT"
        assert window.isVisible() and int(window.level()) == int(appkit.NSFloatingWindowLevel)
        parts = macos.step_parts(held)
        said = [text for kind, text in parts if kind not in ("row-button", "button")]
        assert _read_aloud(window) == said
        buttons = _buttons(window)
        assert [str(button.title()) for button in buttons] == [
            text for kind, text in parts if kind in ("row-button", "button")
        ]
        # A row's button is found by its row, and one under the rows by
        # what it says.
        waiting = [row for row in held.rows if row.button]
        assert [str(button.identifier()) for button in buttons] == [
            *[row.need.value for row in waiting],
            *held.buttons,
        ]
        assert [str(button.accessibilityLabel()) for button in buttons[: len(waiting)]] == [
            macos.row_button_said(row) for row in waiting
        ]
        done = buttons[-1]
        assert str(done.title()) == "Done" and bool(done.isEnabled()) == held.done_enabled
        assert str(done.keyEquivalent()) == ("\r" if held.done_enabled else "")
        if len(held.buttons) == 2:
            assert str(buttons[-2].keyEquivalent()) == "\x1b"
        # No picture says anything the words beside it don't.
        images = [
            found
            for found in _all_views(window.contentView())
            if isinstance(found, appkit.NSImageView)
        ]
        assert not [found for found in images if found.isAccessibilityElement()]
        assert not [found for found in images if found.cell().isAccessibilityElement()]
        ticks = sum(1 for row in held.rows if row.done)
        assert len(images) == len(held.rows) + ticks + (1 if held.proof else 0)
        frame = window.contentView().frame()
        assert frame.size.width == macos.STEP_WIDTH and frame.size.height > 200
    finally:
        shell.walk(None, pressed.append)
    assert shell._walk_window is None and pressed == [], "taken away, nobody pressed anything"


@on_a_mac
def test_the_picture_of_the_screen_is_drawn_small_from_the_bytes_in_hand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    appkit = pytest.importorskip("AppKit")
    monkeypatch.chdir(tmp_path)
    shell = _a_shell_that_draws()

    shell.walk(Shown(step=ALL_DONE, picture=_a_png(160, 100)), lambda _name: None)

    window = shell._walk_window
    try:
        pictures = [
            found
            for found in _all_views(window.contentView())
            if isinstance(found, appkit.NSImageView) and found.wantsLayer()
        ]
        (picture,) = pictures
        size = picture.image().size()
        assert (size.width, size.height) == (160.0, 100.0)
        frame = picture.frame()
        assert frame.size.width == macos.PICTURE_POINTS
        assert abs(frame.size.height - macos.PICTURE_POINTS * 100 / 160) < 1
        assert list(tmp_path.iterdir()) == [], "nothing of the picture is written anywhere"
    finally:
        shell.walk(None, lambda _name: None)

    # Without a picture AppKit can draw, the two lines stand alone.
    shell.walk(Shown(step=ALL_DONE, picture=b"not a picture"), lambda _name: None)
    try:
        assert _read_aloud(shell._walk_window)[1:3] == [step.PROOF_TITLE, step.PROOF_NOTE]
    finally:
        shell.walk(None, lambda _name: None)


@on_a_mac
def test_a_button_of_the_step_says_which_it_is_and_the_window_stays() -> None:
    pytest.importorskip("AppKit")
    shell = _a_shell_that_draws()
    pressed: list[str] = []
    shell.walk(Shown(step=PART_WAY), pressed.append)
    window = shell._walk_window
    try:
        for button in _buttons(window):
            shell._on_pressed(button)

        assert pressed == ["see", "folders", "scripts", "Not now", "Done"]
        assert shell._walk_window is window and window.isVisible()

        # Closed by the button in its corner: said once, as nothing pressed.
        window.close()
        assert pressed[5:] == [""] and shell._walk_window is None
    finally:
        shell.walk(None, pressed.append)
    assert pressed[5:] == [""]


@on_a_mac
def test_the_first_window_stays_up_and_becomes_the_step() -> None:
    """Sign in is pressed: the question is answered, for the thread that
    asked, and the window stays where it is with its buttons out of use.
    What follows is drawn in that window, which keeps its top edge and
    its middle."""
    pytest.importorskip("AppKit")
    shell = _a_shell_that_draws()
    asked = welcome(signed_in=False, starts_at_login=True, manner=Manner.MAC)
    asked = Asked(
        asked.title,
        asked.heading,
        asked.text,
        asked.buttons,
        asked.window,
        goes_on=frozenset({"Sign in"}),
    )
    question = macos._Question(asked)
    assert shell._open(question) is True
    window = question.window
    sign_in, not_now = question.buttons

    shell._on_pressed(sign_in)

    try:
        assert question.answered.is_set() and question.answer == "Sign in"
        assert window.isVisible() and shell._questions == []
        assert shell._walk_window is window
        assert not sign_in.isEnabled() and not not_now.isEnabled()
        was = window.frame()

        pressed: list[str] = []
        waiting = Asked(asked.title, asked.heading, asked.text, ("Not now",), asked.window)
        shell.walk(Shown(asked=waiting), pressed.append)
        assert shell._walk_window is window
        assert [str(button.title()) for button in _buttons(window)] == ["Not now"]
        # Alone in the window, Not now is still not what Return presses.
        assert str(_buttons(window)[0].keyEquivalent()) == "\x1b"
        shell._on_pressed(_buttons(window)[0])
        assert pressed == ["Not now"] and question.answer == "Sign in"

        shell.walk(Shown(step=PART_WAY), pressed.append)
        assert shell._walk_window is window and window.isVisible()
        assert _read_aloud(window)[0] == "Let Otto use this Mac's screen"
        now = window.frame()
        assert abs((now.origin.y + now.size.height) - (was.origin.y + was.size.height)) < 1
        assert abs((now.origin.x + now.size.width / 2) - (was.origin.x + was.size.width / 2)) < 1
        assert window.contentView().frame().size.width == macos.STEP_WIDTH
    finally:
        shell.walk(None, lambda _name: None)
    assert not window.isVisible()


@on_a_mac
def test_the_window_stands_aside_once_and_stays_where_a_person_puts_it() -> None:
    appkit = pytest.importorskip("AppKit")
    shell = _a_shell_that_draws()
    shell.walk(Shown(step=PART_WAY), lambda _name: None)
    window = shell._walk_window
    try:
        screen = window.screen() or appkit.NSScreen.mainScreen()
        left = screen.visibleFrame().origin.x + macos.ASIDE_POINTS
        in_the_middle = window.frame()
        assert in_the_middle.origin.x > left

        shell.walk(Shown(step=PART_WAY, aside=True), lambda _name: None)
        aside = window.frame()
        assert abs(aside.origin.x - left) < 1
        assert abs(aside.origin.y - in_the_middle.origin.y) < 1
        assert aside.size.width == in_the_middle.size.width

        # Moved back by a person, it is not moved again.
        window.setFrameOrigin_((in_the_middle.origin.x, in_the_middle.origin.y))
        shell.walk(Shown(step=ALL_DONE, aside=True), lambda _name: None)
        assert abs(window.frame().origin.x - in_the_middle.origin.x) < 1
    finally:
        shell.walk(None, lambda _name: None)
    assert shell._walk_aside is False


@on_a_mac
def test_a_button_that_does_not_go_on_closes_the_first_window_as_before() -> None:
    pytest.importorskip("AppKit")
    shell = _a_shell_that_draws()
    asked = welcome(signed_in=False, starts_at_login=True, manner=Manner.MAC)
    asked = Asked(
        asked.title,
        asked.heading,
        asked.text,
        asked.buttons,
        asked.window,
        goes_on=frozenset({"Sign in"}),
    )
    question = macos._Question(asked)
    shell._open(question)

    shell._on_pressed(question.buttons[1])

    assert question.answer == "Not now" and not question.window.isVisible()
    assert shell._walk_window is None


@on_a_mac
@pytest.mark.parametrize("icon", list(Icon))
def test_the_icon_with_its_mark_is_another_picture_of_the_same_size(icon: Icon) -> None:
    pytest.importorskip("AppKit")
    shell = macos.MacShell()

    plain, marked = shell._image(icon), shell._image(icon, True)

    assert marked is not None and marked is not plain
    assert (marked.size().width, marked.size().height) == (macos.ICON_POINTS, macos.ICON_POINTS)
    assert marked.isTemplate() is False
    assert bytes(marked.TIFFRepresentation()) != bytes(plain.TIFFRepresentation())
    assert shell._image(icon, True) is marked, "made once"


# ── The programs that run from the app ───────────────────────────────────────


@not_on_windows
def test_the_programs_that_run_from_the_app_are_told_from_every_other(tmp_path: Path) -> None:
    """Before an update: by the file each process's program is, under the
    app or not. A path with a space in it is one path, an app beside this
    one whose name begins the same is another app, and the process that
    asks is left out."""
    app = tmp_path / "Applications" / "AutoGPT.app"
    beside = tmp_path / "Applications" / "AutoGPT.app.old" / "Contents" / "MacOS" / "AutoGPT"
    spaced = tmp_path / "My Apps" / "AutoGPT.app"
    listing = "\n".join(
        [
            f"  101 {app}/Contents/MacOS/AutoGPT",
            f"  102 {app}/Contents/MacOS/autogpt-shim",
            f" 4242 {app}/Contents/Frameworks/cua_driver/bin/cua-driver",
            f"  103 {beside}",
            "  104 /usr/sbin/cfprefsd",
            f"  105 {spaced}/Contents/MacOS/autogpt-shim",
            "not a process's line",
            "",
        ]
    )

    found = macos.programs_running_from(str(app), but=101, listed=lambda: listing)

    assert found == [
        f"{app}/Contents/MacOS/autogpt-shim (process 102)",
        f"{app}/Contents/Frameworks/cua_driver/bin/cua-driver (process 4242)",
    ]
    assert macos.programs_running_from(str(spaced), but=1, listed=lambda: listing) == [
        f"{spaced}/Contents/MacOS/autogpt-shim (process 105)"
    ]
    assert macos.programs_running_from(str(app) + "/", but=102, listed=lambda: listing)[0] == (
        f"{app}/Contents/MacOS/AutoGPT (process 101)"
    )


def test_processes_that_cant_be_listed_are_an_error_and_never_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Taken for "nothing runs from the app", a version would go in under
    a connection that a chat is using."""

    def no_list() -> str:
        raise OSError("ps ended with 1")

    with pytest.raises(OSError, match="ps ended with 1"):
        macos.programs_running_from(str(tmp_path), but=1, listed=no_list)

    ran: list[tuple[list[str], dict[str, Any]]] = []

    def ps(command: list[str], **how: Any) -> subprocess.CompletedProcess[str]:
        ran.append((command, how))
        return subprocess.CompletedProcess(command, 1, "", "ps: no")

    monkeypatch.setattr(macos.subprocess, "run", ps)
    with pytest.raises(OSError, match="ps ended with 1: ps: no"):
        macos.programs_running_from(str(tmp_path), but=1)
    ((command, how),) = ran
    # By its whole path, every process, each with the file its program is.
    assert command == ["/bin/ps", "-axo", "pid=,comm="]
    assert how["stdin"] is subprocess.DEVNULL and how["timeout"] == 30


@not_on_windows
def test_only_a_path_that_could_be_the_apps_is_resolved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Asked several times a second of every process there is, while the
    app waits to be alone. A program whose path is under the app as it is
    written is the app's with nothing looked up, one whose path holds the
    app's name is looked up (a home reached through a link), and no other
    path is."""
    real = tmp_path / "the home" / "Applications"
    (real / "AutoGPT.app" / "Contents" / "MacOS").mkdir(parents=True)
    (tmp_path / "home").symlink_to(tmp_path / "the home")
    app = tmp_path / "home" / "Applications" / "AutoGPT.app"
    another = tmp_path / "another home" / "Applications" / "AutoGPT.app" / "Contents" / "MacOS"
    another.mkdir(parents=True)
    listing = "\n".join(
        [
            f"  101 {app}/Contents/MacOS/AutoGPT",
            f"  102 {real}/AutoGPT.app/Contents/MacOS/autogpt-shim",
            f"  103 {another}/AutoGPT",
            "  104 /usr/sbin/cfprefsd",
            "  105 /System/Library/CoreServices/Finder.app/Contents/MacOS/Finder",
        ]
    )
    looked_up: list[str] = []
    resolve = os.path.realpath

    def realpath(path: str) -> str:
        looked_up.append(path)
        return resolve(path)

    monkeypatch.setattr(macos.os.path, "realpath", realpath)

    found = macos.programs_running_from(str(app), but=1, listed=lambda: listing)

    assert found == [
        f"{app}/Contents/MacOS/AutoGPT (process 101)",
        f"{real}/AutoGPT.app/Contents/MacOS/autogpt-shim (process 102)",
    ]
    # The folder itself, and the one program that is in an app of the same
    # name somewhere else.
    assert looked_up == [str(app), f"{another}/AutoGPT"]


@not_on_windows
def test_an_app_reached_through_a_link_is_found_by_its_name(tmp_path: Path) -> None:
    """The app is asked for as it resolves, and its connection's program
    is listed by the link: neither path begins with the other, and the
    app's name in it has it looked up."""
    real = tmp_path / "the home" / "Applications" / "AutoGPT.app"
    (real / "Contents" / "MacOS").mkdir(parents=True)
    (real / "Contents" / "MacOS" / "autogpt-shim").write_bytes(b"")
    (tmp_path / "home").symlink_to(tmp_path / "the home")
    by_the_link = tmp_path / "home" / "Applications" / "AutoGPT.app" / "Contents" / "MacOS"
    listing = f"  102 {by_the_link}/autogpt-shim\n"

    assert macos.programs_running_from(str(real), but=1, listed=lambda: listing) == [
        f"{by_the_link}/autogpt-shim (process 102)"
    ]


@not_on_windows
def test_the_list_of_processes_is_what_ps_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        macos.subprocess,
        "run",
        lambda command, **how: subprocess.CompletedProcess(command, 0, "  7 /bin/zsh\n", ""),
    )

    assert macos.programs_running_from("/bin", but=1) == ["/bin/zsh (process 7)"]
