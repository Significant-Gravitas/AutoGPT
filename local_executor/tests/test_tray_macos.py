"""The Mac's app: the icon in the menu bar (tray.macos), what it says in
the Mac's manner (tray.model), and how it is built and proved.

What decides anything is plain data, and is tested on every OS: the order
of the menu, the first window's sentences, a menu's rows, the entry that
starts the app at login, the build's description, what the check on the
build machine expects. The calls into AppKit are tested on a Mac, where
the test jobs make them for real: the menu's rows and the window's parts
as AppKit holds them, which is what a person sees and VoiceOver reads."""

from __future__ import annotations

import fnmatch
import importlib
import itertools
import json
import os
import plistlib
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from autogpt_local_executor import install, local_state, packaged, supervise
from autogpt_local_executor.local_state import STOPPED, State
from autogpt_local_executor.tray import app, hooks, macos, model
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
from tests.test_tray_app import ARGUMENTS, _Desk, _first_start, _the_stand_ins_run, _until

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


def _every_mac_welcome() -> list[Asked]:
    return [
        welcome(
            signed_in=signed_in,
            starts_at_login=at_login,
            could_not=could_not,
            allowed=allowed,
            manner=Manner.MAC,
        )
        for signed_in in (True, False)
        for at_login in (True, False)
        for could_not in (True, False)
        for allowed in EVERY_ALLOWED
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
    aside = (
        "/private/var/folders/zz/T/AppTranslocation/0B5D7B1C/d/AutoGPT.app/Contents/MacOS/AutoGPT"
    )
    monkeypatch.setattr(packaged, "tray_command", lambda: [aside])
    shell = macos.MacShell(ARGUMENTS, home=tmp_path)

    assert shell.why_not_at_login() == macos.CANT_FROM_HERE
    assert "Applications folder" in macos.CANT_FROM_HERE
    with pytest.raises(CantStartAtLogin, match="Applications folder"):
        shell.set_start_at_login(True)
    assert not macos.login_agent_file(tmp_path).exists()
    # Turning it off needs no entry to be writable.
    shell.set_start_at_login(False)
    assert macos.why_not_at_login_from("/Applications/AutoGPT.app/Contents/MacOS/AutoGPT") is None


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


# ── The app ends what it started, however it ends ────────────────────────────

_OWNS = """
import sys, time
from autogpt_local_executor.tray import macos
shell = macos.MacShell()
shell.own(int(sys.argv[1]))
if sys.argv[2] == "lets-go":
    shell.leave_running(int(sys.argv[1]))
print("ready", flush=True)
time.sleep(120)
"""


def _owned_by_an_app_that_is_killed(lets_go: bool) -> subprocess.Popen[bytes]:
    """A process an app owns, after that app was ended with no chance to
    do anything: the process, to see what became of it."""
    owned = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    owner = subprocess.Popen(
        [sys.executable, "-c", _OWNS, str(owned.pid), "lets-go" if lets_go else "keeps"],
        stdout=subprocess.PIPE,
        cwd=ROOT,
    )
    try:
        assert owner.stdout is not None and owner.stdout.readline().strip() == b"ready"
        owner.send_signal(signal.SIGKILL)
        owner.wait(30)
    except BaseException:
        owner.kill()
        owned.kill()
        raise
    return owned


@not_on_windows
def test_what_the_app_owns_is_asked_to_stop_when_the_app_is_killed() -> None:
    """macOS ends nothing with the app that started it: a daemon left
    behind by an app that crashed, or was ended from Activity Monitor,
    kept the Mac connected with no icon to say so."""
    owned = _owned_by_an_app_that_is_killed(lets_go=False)
    try:
        # Asked as its service manager would ask: the signal a daemon
        # stops in order for.
        assert owned.wait(30) == -signal.SIGTERM
    finally:
        owned.kill()


@not_on_windows
def test_what_an_ended_daemon_left_is_let_go_and_runs_on() -> None:
    """Once its daemon has ended the app asks nothing of that number any
    more: whatever process has it next is not the app's to stop."""
    owned = _owned_by_an_app_that_is_killed(lets_go=True)
    try:
        time.sleep(1.5)
        assert owned.poll() is None
    finally:
        owned.kill()
        owned.wait()


@not_on_windows
def test_letting_go_of_a_process_the_app_never_owned_does_nothing() -> None:
    macos.MacShell().leave_running(999_999)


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


def test_a_tray_whose_os_says_nothing_is_windows(tmp_path: Path) -> None:
    made = _Desk(tmp_path)
    try:
        assert made.tray._manner is Manner.WINDOWS
        assert macos.MacShell.manner is Manner.MAC
    finally:
        made.tray.end()


def test_the_first_start_on_a_mac_shows_the_macs_window_and_starts_at_login(desk: _Desk) -> None:
    desk.shell.presses = model.NOT_NOW

    _first_start(desk)
    desk.settled()

    assert desk.shell.at_login is True
    (asked,) = desk.shell.dialogs
    assert asked == welcome(signed_in=False, starts_at_login=True, manner=Manner.MAC)
    assert asked.window is not None and asked.heading == "AutoGPT is on this Mac"
    # What is written down of the window that is up has every sentence.
    assert desk.programs.ran("auth") == []


def test_a_mac_that_cant_start_at_login_says_so_in_the_window_and_in_the_menu(
    desk: _Desk,
) -> None:
    """Run from where macOS moved it aside: the window says that it could
    not be set, and the menu's entry, chosen, says what to do."""
    desk.shell.presses = model.NOT_NOW
    desk.shell.cant_at_login = macos.CANT_FROM_HERE

    _first_start(desk)
    desk.settled()

    (asked,) = desk.shell.dialogs
    assert asked.window is not None
    assert model.MAC_WELCOME_NOT_AT_LOGIN in asked.window.notes
    assert not desk.shell.at_login and desk.shell.told == []

    desk.choose(Action.START_AT_LOGIN)

    assert desk.shell.told == [("AutoGPT", macos.CANT_FROM_HERE)]


def test_sign_in_in_the_macs_window_is_the_menus_sign_in(desk: _Desk) -> None:
    desk.shell.presses = model.SIGN_IN_NOW

    _first_start(desk)
    _until(lambda: desk.programs.ran("auth"), "the sign-in was started")


def test_the_first_time_the_app_starts_on_an_account_is_asked_once(tmp_path: Path) -> None:
    own = tmp_path / "tray"

    assert hooks.first_on_this_account(own) is True
    assert (own / hooks.STARTED).is_file()
    assert hooks.first_on_this_account(own) is False
    assert hooks.first_on_this_account(own) is False


def test_a_start_that_cant_be_noted_is_not_a_first_start_every_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Where the note can't be kept, the window that says the app is here
    would come up at every start."""

    def refused(*_given: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(local_state, "write_file", refused)

    assert hooks.first_on_this_account(tmp_path / "tray") is False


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
    """Have `main` say what kind of start each is, and start nothing."""
    starts: list[bool] = []
    real = app.Tray

    def tray(*given: Any, **options: Any) -> Any:
        starts.append(options["first_start"])
        options["first_start"] = False
        program.programs.where = given[2]
        return real(
            *given,
            popen=program.programs,
            remove_service=program._remove_service,
            service_arguments=program._service_arguments,
            **options,
        )

    monkeypatch.setattr(app, "Tray", tray)
    return starts


def test_on_a_mac_the_apps_first_start_on_the_account_is_its_first_start(
    program: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No installer leaves a note on a Mac yet: the app is opened from
    where it was put, and the first time is the one that greets."""
    program.shell.manner = Manner.MAC  # type: ignore[attr-defined]
    starts = _starts_of(program, monkeypatch)

    assert app.main(ARGUMENTS) == 0
    assert app.main(ARGUMENTS) == 0

    assert starts == [True, False]


def test_on_windows_only_setups_note_makes_a_first_start(
    program: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    starts = _starts_of(program, monkeypatch)

    assert app.main(ARGUMENTS) == 0

    assert starts == [False]
    assert not (program.own / hooks.STARTED).exists()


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

    assert build.MAC_BUNDLE_ID == macos.BUNDLE_ID == "co.agpt.autogpt.localpc"
    assert f'bundle_identifier="{macos.BUNDLE_ID}"' in SPEC
    assert build.MAC_APP_PROGRAM == packaged.MAC_APP_PROGRAM == "AutoGPT"
    assert build.MAC_APP == "AutoGPT.app" and 'name="AutoGPT.app"' in SPEC
    assert f'name="{packaged.MAC_APP_PROGRAM}",' in SPEC
    assert '"CFBundleName": "AutoGPT"' in SPEC and '"CFBundleDisplayName": "AutoGPT"' in SPEC
    assert model.NAME == "AutoGPT"
    # In the menu bar alone.
    assert '"LSUIElement": True' in SPEC and "LSBackgroundOnly" not in SPEC


def test_the_app_is_made_for_apple_silicon_alone(scripts: dict[str, ModuleType]) -> None:
    build = scripts["build_standalone"]

    assert {target for target in build.TARGETS if build.has_app(target)} == {"macos-arm64"}
    assert build.app_archive_name("macos-arm64") == "AutoGPT-macos-arm64.zip"
    assert '"LSArchitecturePriority": ["arm64"]' in SPEC


def test_the_command_line_download_holds_no_app_and_no_second_program() -> None:
    """The folder is what the terminal's install and Linux take: the app is
    made beside it, from the same description, and nothing of it goes in."""
    made = SPEC[SPEC.index("if MAC_APP_VERSION:\n") : SPEC.index("COLLECT(  # noqa: F821\n")]

    assert 'analysed("tray_entry.py")' in made and "BUNDLE(  # noqa: F821" in made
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

    build.build(Path("python"), tmp_path, "macos-arm64", "autogpt-platform-beta-v0.12.3")
    build.build(Path("python"), tmp_path, "macos-x86_64", "autogpt-platform-beta-v0.12.3")
    build.build(Path("python"), tmp_path, "linux-x86_64")

    assert [env.get(build.MAC_APP_VERSION) for env in given] == ["0.12.3", None, None]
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
    said = welcome(signed_in=False, starts_at_login=True, manner=Manner.MAC)

    assert check.FIRST_WINDOW == [text for _kind, text in macos.window_parts(said)]
    assert check.FIRST_BUTTONS == list(said.buttons)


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
    where = tmp_path / "own" / "state" / "0123456789abcdef"
    where.mkdir(parents=True)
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
        # Another process's stop is not its own.
        local_state.ask_to_stop(where, started.pid + 1)
        time.sleep(0.6)
        assert started.poll() is None
        local_state.ask_to_stop(where, started.pid)
        assert started.wait(30) == 0
    finally:
        started.kill()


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

    window = shell._window(asked)

    try:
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
