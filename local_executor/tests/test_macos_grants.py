"""What macOS allows the app, asked afresh (macos_grants.py).

No test here asks macOS anything: what a look's own process would find is
a stand-in, and so is the driver. What is real is every process a look is
made in, the look's own script, and the calls a look makes to the driver,
which go to the fake one over the bridge the daemon uses.
"""

from __future__ import annotations

import asyncio
import base64
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from autogpt_local_executor import macos_grants, packaged
from autogpt_local_executor.computer_use.driver import DriverUnavailable
from autogpt_local_executor.computer_use.mcp_client import McpError
from tests.cua_fakes import fake_bridge, fake_log, records

__all__ = ["fake_log"]  # a fixture, used by name

PICTURE = b"\x89PNG\r\n\x1a\n" + b"a picture of the screen"
# The daemon's look as it is: every test is kept away from it (conftest),
# and the ones below are of the look itself.
_look_within = macos_grants.look_within


def _says(**found: Any) -> bytes:
    return (json.dumps(found) + "\n").encode("utf-8")


# ── A look, from the app or the daemon ───────────────────────────────────────


def test_a_look_is_a_process_of_its_own_that_is_told_what_to_look_at() -> None:
    """A process that was already running goes on hearing the "no" macOS
    told it: each look is a process started for the one look, by the
    script a packaged app runs by name."""
    command = macos_grants.command(macos_grants.PROVE, ["folders", "scripts"], "/opt/cua-driver")
    script = packaged.script_command(macos_grants.LOOK)
    assert command[: len(script)] == script
    assert command[len(script) : len(script) + 3] == ["prove", "folders,scripts", "/opt/cua-driver"]
    # On a Python the import path follows, since `-I` leaves the script none.
    assert command[len(script) + 3 :] == [entry for entry in sys.path if entry]
    # With nothing else to look at, and the driver found the usual way.
    assert macos_grants.command(macos_grants.GRANTS)[len(script) : len(script) + 3] == [
        "grants",
        "-",
        "-",
    ]


def test_a_packaged_app_runs_the_look_by_its_name_and_three_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(packaged, "is_packaged", lambda: True)
    monkeypatch.setattr(packaged, "shim_command", lambda: ["/Applications/AutoGPT.app/shim"])
    assert macos_grants.command(macos_grants.GRANTS) == [
        "/Applications/AutoGPT.app/shim",
        packaged.HELPER_OPTION,
        "macos-look",
        "grants",
        "-",
        "-",
    ]
    assert packaged.SCRIPTS["macos-look"][2] == 3


def test_the_looks_own_script_runs_and_ends_as_the_look_says() -> None:
    """The script as a process runs it, on this computer: it finds the
    package by the path it is given and hands the look its three words. A
    look that is not one ends with 2 and prints no answer."""
    done = subprocess.run(
        macos_grants.command("no-such-look"),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 2
    assert "no look is named 'no-such-look'" in done.stderr
    assert done.stdout == ""


def test_what_a_look_printed_is_read_from_its_last_line_of_json() -> None:
    printed = (
        b"a warning some library printed\n"
        + _says(accessibility=True, screen_recording=False, folders=True, scripts=False, why="x")
        + b"\n"
    )
    assert macos_grants.read_answer(printed) == macos_grants.Looked(
        accessibility=True, screen_recording=False, folders=True, scripts=False, why="x"
    )
    assert macos_grants.read_answer(printed.decode()) == macos_grants.read_answer(printed)


@pytest.mark.parametrize("printed", [b"", b"nothing of the kind\n", b"[1, 2]\n", b'"yes"\n'])
def test_a_look_that_printed_no_answer_is_none(printed: bytes) -> None:
    assert macos_grants.read_answer(printed) is None


def test_what_is_not_a_yes_or_a_no_is_not_known_and_never_allowed() -> None:
    """A look that could not tell says so with something else than true or
    false. None of it is read as allowed."""
    found = macos_grants.read_answer(
        _says(
            accessibility=None,
            screen_recording="true",
            read_a_window=1,
            took_a_picture="yes",
            folders=[],
            scripts=0,
            why=7,
        )
    )
    assert found == macos_grants.Looked()


def test_the_picture_comes_back_as_its_bytes_and_a_broken_one_as_none() -> None:
    sent = base64.b64encode(PICTURE).decode()
    found = macos_grants.read_answer(_says(took_a_picture=True, picture=sent))
    assert found is not None and found.picture == PICTURE
    for broken in ("not base64 at all!", "", 12):
        found = macos_grants.read_answer(_says(took_a_picture=True, picture=broken))
        assert found is not None and found.picture is None


class _Ran:
    """A stand-in for subprocess.run: what was run, and how it ended."""

    def __init__(self, returncode: int = 0, stdout: bytes = b"", stderr: bytes = b"") -> None:
        self.calls: list[tuple[list[str], dict[str, Any]]] = []
        self._done = (returncode, stdout, stderr)
        self.raises: BaseException | None = None

    def __call__(self, command: list[str], **how: Any) -> subprocess.CompletedProcess[Any]:
        self.calls.append((list(command), how))
        if self.raises is not None:
            raise self.raises
        code, out, err = self._done
        if how.get("text"):
            return subprocess.CompletedProcess(command, code, out.decode(), err.decode())
        return subprocess.CompletedProcess(command, code, out, err)


@pytest.mark.parametrize(
    ("what", "seconds"),
    [
        (macos_grants.GRANTS, macos_grants.GRANTS_SECONDS),
        (macos_grants.PROVE, macos_grants.PROVE_SECONDS),
        (macos_grants.ASK_FOLDERS, macos_grants.ASK_SECONDS),
    ],
)
def test_a_look_is_waited_for_as_long_as_its_kind_takes(what: str, seconds: float) -> None:
    """A question of macOS's waits for a person, who may be reading it; a
    look at the two answers is done in a moment."""
    run = _Ran(stdout=_says(accessibility=True, screen_recording=True))
    found = macos_grants.look(what, ["folders"], run=run)
    assert found is not None and found.accessibility is True
    ((command, how),) = run.calls
    assert command == macos_grants.command(what, ["folders"])
    assert how["timeout"] == seconds
    assert how["stdin"] == subprocess.DEVNULL


def test_a_look_that_could_not_be_made_is_none_and_raises_nothing() -> None:
    ended_badly = _Ran(returncode=1, stdout=_says(accessibility=True), stderr=b"Traceback")
    assert macos_grants.look(run=ended_badly) is None
    for error in (OSError("no such program"), subprocess.TimeoutExpired("look", 20)):
        could_not_start = _Ran()
        could_not_start.raises = error
        assert macos_grants.look(run=could_not_start) is None


def _a_look_that_runs(monkeypatch: pytest.MonkeyPatch, code: str) -> list[tuple[Any, ...]]:
    """Have the daemon's look be a process that runs `code`, and say what
    each was asked for."""
    asked: list[tuple[Any, ...]] = []

    def command(what: str, also: Any = (), driver: str | None = None) -> list[str]:
        asked.append((what, tuple(also), driver))
        return [sys.executable, "-I", "-c", code]

    monkeypatch.setattr(macos_grants, "command", command)
    return asked


async def test_the_daemons_look_reads_what_its_process_printed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _a_look_that_runs(
        monkeypatch, 'print(\'{"accessibility": true, "screen_recording": false}\')'
    )
    found = await _look_within(30)
    assert found == macos_grants.Looked(accessibility=True, screen_recording=False)
    # The two answers and nothing more: no driver is started for it.
    assert asked == [(macos_grants.GRANTS, (), None)]


async def test_the_daemons_look_that_ended_badly_or_could_not_start_is_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _a_look_that_runs(monkeypatch, "print('{\"accessibility\": true}'); raise SystemExit(3)")
    assert await _look_within(30) is None
    monkeypatch.setattr(macos_grants, "command", lambda *_a, **_k: [str(tmp_path / "not-there")])
    assert await _look_within(30) is None


async def test_the_daemons_look_that_takes_too_long_is_ended_and_not_left_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The daemon waits for the look on the way to a connection. One that
    does not come back is stopped: a process a minute, each waiting on
    macOS for ever, would be left otherwise."""
    began = tmp_path / "began"
    _a_look_that_runs(
        monkeypatch,
        "import os, pathlib, sys, time\n"
        f"pathlib.Path({str(began)!r}).write_text(str(os.getpid()))\n"
        "time.sleep(600)\n",
    )
    # Within its own time, and not when the look would have ended: the
    # wait around it is only so that a look left running fails here, and
    # not ten minutes on.
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(30):
            await _look_within(3)
    pid = int(began.read_text(encoding="ascii"))
    for _ in range(100):
        if not Path(f"/proc/{pid}").exists() or sys.platform != "linux":
            break
        await asyncio.sleep(0.05)
    if sys.platform == "linux":
        assert not Path(f"/proc/{pid}").exists(), "the look that overran was left running"


# ── What this Mac is, and its settings ───────────────────────────────────────


@pytest.mark.parametrize(
    ("said", "version"),
    [
        ("26.6.2\n", (26, 6)),
        ("15.8", (15, 8)),
        ("27", (27, 0)),
        ("", (0, 0)),
        ("macOS", (0, 0)),
        ("26.x", (0, 0)),
    ],
)
def test_the_macs_version_is_read_from_what_sw_vers_says(
    said: str, version: tuple[int, int]
) -> None:
    assert macos_grants.version_of(said) == version
    run = _Ran(stdout=said.encode())
    assert macos_grants.macos_version(run) == version
    assert run.calls[0][0] == ["/usr/bin/sw_vers", "-productVersion"]


def test_a_mac_whose_version_cant_be_asked_is_one_of_no_version() -> None:
    run = _Ran()
    run.raises = OSError("no sw_vers")
    assert macos_grants.macos_version(run) == (0, 0)


@pytest.mark.parametrize(
    ("page", "pane"),
    [
        ("control", "Privacy_Accessibility"),
        ("see", "Privacy_ScreenCapture"),
        ("folders", "Privacy_FilesAndFolders"),
        ("scripts", "Privacy_Automation"),
    ],
)
def test_each_row_opens_its_own_page_of_system_settings(page: str, pane: str) -> None:
    run = _Ran()
    assert macos_grants.open_settings(page, run) is True
    assert run.calls[0][0] == [
        "/usr/bin/open",
        f"x-apple.systempreferences:com.apple.preference.security?{pane}",
    ]


def test_settings_that_did_not_open_say_so() -> None:
    assert macos_grants.open_settings("see", _Ran(returncode=1)) is False
    assert macos_grants.open_settings("no-such-page", _Ran()) is False
    failing = _Ran()
    failing.raises = OSError("no open")
    assert macos_grants.open_settings("see", failing) is False


# ── In the look's own process ────────────────────────────────────────────────


@pytest.fixture
def looks(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Stand-ins for everything a look asks macOS, and which were asked."""
    made: list[str] = []

    def stand_in(name: str, found: Any) -> Any:
        def look(*_args: Any) -> Any:
            made.append(name)
            return dict(found) if isinstance(found, dict) else found

        return look

    two = {"accessibility": True, "screen_recording": False}
    monkeypatch.setattr(macos_grants, "_the_two_answers", stand_in("answers", two))
    monkeypatch.setattr(
        macos_grants, "_ask_to_control", stand_in("ask-control", {"accessibility": False})
    )
    monkeypatch.setattr(
        macos_grants, "_ask_to_see", stand_in("ask-see", {"screen_recording": False})
    )
    monkeypatch.setattr(macos_grants, "_into_the_folders", stand_in("folders", True))
    monkeypatch.setattr(macos_grants, "_scripts_may", stand_in("scripts", False))
    monkeypatch.setattr(macos_grants, "_scripts_quietly", stand_in("quietly", {}))
    return made


def _printed(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1, "a look prints its answer as one line"
    found = json.loads(lines[0])
    assert isinstance(found, dict)
    return found


def test_a_look_nobody_pressed_for_runs_nothing_that_can_have_macos_ask(
    looks: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    """Listing Desktop, Documents or Downloads is what has macOS ask, and
    so is a script that controls another app. The look the app and the
    connection make by themselves does neither: it asks macOS for its two
    answers, and of scripts what it says with nobody asked."""
    assert macos_grants.answer("grants", "-", "-") == 0
    assert _printed(capsys) == {"accessibility": True, "screen_recording": False}
    assert looks == ["answers", "quietly"]


def test_a_look_lists_the_folders_only_where_it_is_told_to_and_never_runs_a_script(
    looks: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    """The app tells a look to list the folders once macOS has answered
    for them, when listing can ask nothing. No look but the one a row's
    button sets off runs a script, whatever it is told."""
    assert macos_grants.answer("grants", "folders,scripts,something-else", "-") == 0
    assert _printed(capsys) == {
        "accessibility": True,
        "screen_recording": False,
        "folders": True,
    }
    assert looks == ["answers", "quietly", "folders"]
    # Told to look at scripts alone, it lists no folder either.
    assert macos_grants.answer("grants", "scripts", "-") == 0
    assert "folders" not in _printed(capsys)
    assert looks == ["answers", "quietly", "folders", "answers", "quietly"]


def test_what_macos_says_of_scripts_with_nobody_asked_is_part_of_the_answer(
    looks: list[str], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(macos_grants, "_scripts_quietly", lambda: {"scripts": False})
    assert macos_grants.answer("grants", "-", "-") == 0
    assert _printed(capsys)["scripts"] is False
    monkeypatch.setattr(macos_grants, "_scripts_quietly", lambda: {"scripts_unasked": True})
    assert macos_grants.answer("grants", "-", "-") == 0
    assert macos_grants.read_answer(json.dumps(_printed(capsys))) == macos_grants.Looked(
        accessibility=True, screen_recording=False, scripts_unasked=True
    )
    assert looks == ["answers", "answers"]


def test_a_proof_lists_no_folder_and_runs_no_script(
    looks: list[str], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def through(driver: str | None, bridge: Any = None) -> dict[str, Any]:
        return {"accessibility": True}

    monkeypatch.setattr(macos_grants, "_through_the_driver", through)
    monkeypatch.setattr(packaged, "restore_environment_for_children", lambda: None)
    assert macos_grants.answer("prove", "folders,scripts", "-") == 0
    assert _printed(capsys) == {"accessibility": True}
    assert looks == []


def test_that_macos_would_have_to_ask_about_scripts_is_read_as_that() -> None:
    assert macos_grants.read_answer(_says(scripts_unasked=True)) == macos_grants.Looked(
        scripts_unasked=True
    )
    for other in (False, "true", 1, None):
        assert macos_grants.read_answer(_says(scripts_unasked=other)) == macos_grants.Looked()


class _Call:
    """A stand-in for one function of a library that ctypes loaded: it
    takes the settings such a function takes, and keeps what it was
    called with."""

    def __init__(self, answers: int) -> None:
        self.answers = answers
        self.calls: list[tuple[Any, ...]] = []

    def __call__(self, *arguments: Any) -> int:
        self.calls.append(arguments)
        return self.answers


class _Services:
    """macOS's own library, as far as the look calls it."""

    def __init__(self, status: int, named: int = 0) -> None:
        self.AECreateDesc = _Call(named)
        self.AEDeterminePermissionToAutomateTarget = _Call(status)
        self.AEDisposeDesc = _Call(0)


@pytest.mark.parametrize(
    ("status", "found"),
    [
        (0, {"scripts": True}),
        (-1743, {"scripts": False}),
        (-1744, {"scripts_unasked": True}),
        # System Events is not running, or anything else: nothing is said.
        (-600, {}),
        (-1, {}),
    ],
)
def test_macos_is_asked_of_scripts_in_the_way_that_asks_no_person(
    status: int, found: dict[str, Any]
) -> None:
    """macOS says whether the app's scripts may control System Events, to
    a call that tells it not to ask a person: yes, no, that it would have
    to ask, or nothing. The call's last word is that "do not ask"."""
    services = _Services(status)

    assert macos_grants._scripts_quietly(services) == found

    ((target, event_class, event_id, ask_a_person),) = (
        services.AEDeterminePermissionToAutomateTarget.calls
    )
    assert ask_a_person == 0
    any_event = int.from_bytes(b"****", "big")
    assert (event_class, event_id) == (any_event, any_event)
    ((kind, app, length, into),) = services.AECreateDesc.calls
    assert (kind, app, length) == (int.from_bytes(b"bund", "big"), b"com.apple.systemevents", 22)
    assert into is target
    assert services.AEDisposeDesc.calls == [(target,)]


def test_where_macos_cant_name_the_app_it_is_asked_nothing() -> None:
    services = _Services(0, named=-50)

    assert macos_grants._scripts_quietly(services) == {}
    assert services.AEDeterminePermissionToAutomateTarget.calls == []


def test_on_a_computer_without_macos_library_nothing_is_said_of_scripts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(macos_grants, "_CORE_SERVICES", "/no/such/library")
    assert macos_grants._scripts_quietly() == {}


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS's own library")
def test_on_a_mac_the_real_call_answers_in_a_process_of_its_own() -> None:
    """The call itself, as a look makes it, on this Mac: it ends, and says
    one of the four things. (That it asks nobody is macOS's word for the
    call; a test can't see a question that is not there.)"""
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json; from autogpt_local_executor import macos_grants; "
            "print(json.dumps(macos_grants._scripts_quietly()))",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-600:]
    found = json.loads(done.stdout.splitlines()[-1])
    assert found in ({}, {"scripts": True}, {"scripts": False}, {"scripts_unasked": True})


@pytest.mark.parametrize(
    ("what", "made", "found"),
    [
        ("ask-control", ["ask-control"], {"accessibility": False}),
        ("ask-see", ["ask-see"], {"screen_recording": False}),
        ("ask-folders", ["folders"], {"folders": True}),
        ("ask-scripts", ["scripts"], {"scripts": False}),
    ],
)
def test_each_question_of_macos_is_set_off_by_its_own_look(
    looks: list[str],
    capsys: pytest.CaptureFixture[str],
    what: str,
    made: list[str],
    found: dict[str, Any],
) -> None:
    """One question a look, and no other: a row's button has macOS ask
    what that row is for, whatever else is still left."""
    assert macos_grants.answer(what, "folders,scripts", "-") == 0
    assert _printed(capsys) == found
    assert looks == made


def test_a_proof_starts_the_driver_named_in_the_settings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    started: list[str | None] = []

    async def through(driver: str | None, bridge: Any = None) -> dict[str, Any]:
        started.append(driver)
        return {"accessibility": True}

    monkeypatch.setattr(macos_grants, "_through_the_driver", through)
    monkeypatch.setattr(packaged, "restore_environment_for_children", lambda: None)
    assert macos_grants.answer("prove", "-", "/opt/cua-driver") == 0
    assert macos_grants.answer("prove", "-", "-") == 0
    assert started == ["/opt/cua-driver", None]
    capsys.readouterr()


def test_the_three_folders_are_each_listed_and_one_refusal_is_a_no(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """macOS asks about Desktop, Documents and Downloads one by one, and
    refuses the listing of one it was told no for. A folder that is not
    there is none macOS refused."""
    for name in ("Desktop", "Downloads"):
        (tmp_path / name).mkdir()
    assert macos_grants._into_the_folders(tmp_path) is True

    listed: list[str] = []
    real = macos_grants.os.listdir

    def listdir(folder: Any) -> list[str]:
        listed.append(Path(folder).name)
        if Path(folder).name == "Desktop":
            raise PermissionError(1, "Operation not permitted")
        return real(folder)

    monkeypatch.setattr(macos_grants.os, "listdir", listdir)
    assert macos_grants._into_the_folders(tmp_path) is False
    # Each is asked for all the same: macOS has a question for every one.
    assert listed == ["Desktop", "Documents", "Downloads"]


def test_a_script_asks_system_events_and_a_no_is_told_from_a_failure() -> None:
    """macOS's no to scripts is error -1743. Anything else a script ends
    with is not known, and not a no: the row then stays as it was."""
    allowed = _Ran()
    assert macos_grants._scripts_may(allowed) is True
    # The script has less time than the look that runs it, which then ends
    # by reading the script's answer and not by being ended.
    assert allowed.calls[0][1]["timeout"] == macos_grants.SCRIPT_SECONDS
    assert 0 < macos_grants.SCRIPT_SECONDS < macos_grants.ASK_SECONDS
    assert allowed.calls[0][0] == [
        "/usr/bin/osascript",
        "-e",
        'tell application "System Events" to count processes',
    ]
    refused = _Ran(
        returncode=1,
        stderr=b"execution error: Not authorized to send Apple events to System Events. (-1743)",
    )
    assert macos_grants._scripts_may(refused) is False
    nobody_answered = _Ran(returncode=1, stderr=b"execution error: AppleEvent timed out. (-1712)")
    assert macos_grants._scripts_may(nobody_answered) is None
    for error in (OSError("no osascript"), subprocess.TimeoutExpired("osascript", 570)):
        failing = _Ran()
        failing.raises = error
        assert macos_grants._scripts_may(failing) is None


# ── Through computer use's driver ────────────────────────────────────────────


def _windows(*windows: dict[str, Any]) -> dict[str, Any]:
    return {"content": [], "structuredContent": {"windows": list(windows)}}


def test_the_front_window_is_the_highest_ordinary_one() -> None:
    """Menu bar items and the Dock are windows too, on layers of their
    own: the one a person is looking at is the highest on layer 0."""
    behind = {"pid": 10, "window_id": 1, "z_index": 3, "layer": 0, "title": "Notes"}
    front = {"pid": 11, "window_id": 2, "z_index": 9, "layer": 0, "title": "Safari"}
    menu_bar = {"pid": 12, "window_id": 3, "z_index": 40, "layer": 25, "title": "Menubar"}
    unplaced = {"pid": 13, "window_id": 4, "layer": 0, "title": "no z_index"}
    assert macos_grants.front_window(_windows(behind, menu_bar, front, unplaced)) == front
    # With no ordinary window open there is still something to read: the
    # app's own window, which floats above the others, or the menu bar.
    floating = {"pid": 14, "window_id": 5, "z_index": 12, "layer": 3, "title": "AutoGPT"}
    assert macos_grants.front_window(_windows(floating, menu_bar)) == menu_bar
    assert macos_grants.front_window(_windows(floating, unplaced)) == floating
    assert macos_grants.front_window(_windows(unplaced)) is None
    # The order a proof tries them in: ordinary windows from the front,
    # then the others from the front.
    assert macos_grants.windows_to_read(_windows(floating, behind, menu_bar, front, unplaced)) == [
        front,
        behind,
        menu_bar,
        floating,
    ]
    for nothing in ({}, {"structuredContent": None}, {"structuredContent": {"windows": "none"}}):
        assert macos_grants.front_window(nothing) is None


def test_the_picture_is_the_image_a_tools_answer_holds() -> None:
    answer = {
        "content": [
            {"type": "text", "text": "the desktop"},
            {"type": "image", "data": "aGVsbG8=", "mimeType": "image/png"},
        ]
    }
    assert macos_grants.picture_in(answer) == "aGVsbG8="
    assert macos_grants.picture_in({"content": [{"type": "text", "text": "no picture"}]}) is None
    assert macos_grants.picture_in({"content": [{"type": "image", "data": ""}]}) is None
    assert macos_grants.picture_in({}) is None


class _Driver:
    """A stand-in for the bridge to computer use's driver: what it was
    asked, in order, and the answer it gives to each."""

    def __init__(self, **answers: Any) -> None:
        self.asked: list[tuple[str, dict[str, Any]]] = []
        self.closed = False
        self.answers: dict[str, Any] = {
            "check_permissions": {
                "structuredContent": {"accessibility": True, "screen_recording": True}
            },
            "list_windows": _windows(
                {"pid": 41, "window_id": 7, "z_index": 2, "layer": 0, "title": "Safari"}
            ),
            "get_window_state": {"content": [{"type": "text", "text": '- [0] AXWindow "Safari"'}]},
            "get_desktop_state": {
                "content": [{"type": "image", "data": base64.b64encode(PICTURE).decode()}]
            },
            **answers,
        }

    async def snapshot(self) -> None:
        self.asked.append(("start", {}))
        if isinstance(self.answers.get("start"), BaseException):
            raise self.answers["start"]

    async def call_tool(self, name: str, arguments: dict[str, Any], **_how: Any) -> Any:
        self.asked.append((name, arguments))
        answer = self.answers[name]
        if isinstance(answer, BaseException):
            raise answer
        return answer

    async def close(self) -> None:
        self.closed = True


async def test_a_proof_does_what_a_chats_computer_use_does_first() -> None:
    """A row is marked as working because the thing was done, by the calls
    a chat's computer use makes and through the same driver: the driver's
    own check, the windows listed, the front one read, a picture of the
    screen taken. That a chat was given computer use is not that computer
    use works; this is."""
    driver = _Driver()
    found = await macos_grants._through_the_driver(None, driver)
    assert driver.asked == [
        ("start", {}),
        ("check_permissions", {"prompt": False}),
        ("list_windows", {"on_screen_only": True}),
        (
            "get_window_state",
            {"pid": 41, "window_id": 7, "include_screenshot": False, "max_elements": 5},
        ),
        ("get_desktop_state", {"max_image_dimension": macos_grants.PICTURE_PIXELS}),
    ]
    assert found == {
        "accessibility": True,
        "screen_recording": True,
        "read_a_window": True,
        "took_a_picture": True,
        "picture": base64.b64encode(PICTURE).decode(),
    }
    assert driver.closed, "the driver started for the look ends with it"


async def test_a_proof_tries_only_what_macos_allows() -> None:
    """Nothing is read through accessibility, and no picture is asked for,
    where the driver says macOS has not allowed it: the driver's attempt
    would be what puts macOS's own question up, unasked."""
    driver = _Driver(
        check_permissions={"structuredContent": {"accessibility": False, "screen_recording": True}}
    )
    found = await macos_grants._through_the_driver(None, driver)
    assert [name for name, _arguments in driver.asked] == [
        "start",
        "check_permissions",
        "get_desktop_state",
    ]
    assert (found["accessibility"], found["read_a_window"]) == (False, None)
    assert found["took_a_picture"] is True

    driver = _Driver(
        check_permissions={"structuredContent": {"accessibility": True, "screen_recording": False}}
    )
    found = await macos_grants._through_the_driver(None, driver)
    assert "get_desktop_state" not in [name for name, _arguments in driver.asked]
    assert (found["read_a_window"], found["took_a_picture"]) == (True, None)
    assert "picture" not in found


@pytest.mark.parametrize(
    ("answers", "read", "took"),
    [
        # No window the driver could place.
        ({"list_windows": _windows()}, False, True),
        # The driver refused to list them, or to read the one in front.
        ({"list_windows": {"isError": True, "content": []}}, False, True),
        ({"get_window_state": {"isError": True, "content": []}}, False, True),
        # No picture came back, or the driver refused it, whatever else
        # its refusal holds.
        ({"get_desktop_state": {"content": [{"type": "text", "text": "none"}]}}, True, False),
        ({"get_desktop_state": {"isError": True, "content": []}}, True, False),
        (
            {
                "get_desktop_state": {
                    "isError": True,
                    "content": [{"type": "image", "data": "aGVsbG8="}],
                }
            },
            True,
            False,
        ),
    ],
)
async def test_what_the_driver_was_allowed_and_could_not_do_is_not_working(
    answers: dict[str, Any], read: bool, took: bool
) -> None:
    """macOS's yes is not the proof. A driver that is allowed and still
    reads no window, or takes no picture, leaves the row as not working."""
    found = await macos_grants._through_the_driver(None, _Driver(**answers))
    assert (found["accessibility"], found["screen_recording"]) == (True, True)
    assert (found["read_a_window"], found["took_a_picture"]) == (read, took)


class _DriverThatReadsSome(_Driver):
    """A driver that reads only the windows of the processes it is told."""

    def __init__(self, reads: set[int], windows: int, slow: set[int] = frozenset()) -> None:
        super().__init__(
            list_windows=_windows(
                *[
                    {"pid": 100 + place, "window_id": place, "z_index": 50 - place, "layer": 0}
                    for place in range(windows)
                ]
            )
        )
        self._reads, self._slow = reads, set(slow)

    async def call_tool(self, name: str, arguments: dict[str, Any], **how: Any) -> Any:
        if name != "get_window_state":
            return await super().call_tool(name, arguments, **how)
        self.asked.append((name, arguments))
        if arguments["pid"] in self._slow:
            raise TimeoutError
        if arguments["pid"] in self._reads:
            return {"content": [{"type": "text", "text": "- [0] AXWindow"}]}
        return {"isError": True, "content": [{"type": "text", "text": "no accessibility tree"}]}


async def test_a_window_that_cant_be_read_is_not_the_end_of_the_proof() -> None:
    """The window in front can be one of macOS's own that accessibility
    reads nothing of (the menu bar, on a desktop with nothing open). The
    proof goes on to the next, up to four, and has worked once one was
    read."""
    driver = _DriverThatReadsSome({102}, windows=6)
    found = await macos_grants._through_the_driver(None, driver)
    read = [arguments["pid"] for name, arguments in driver.asked if name == "get_window_state"]
    assert found["read_a_window"] is True and read == [100, 101, 102]

    none_reads = _DriverThatReadsSome(set(), windows=6)
    found = await macos_grants._through_the_driver(None, none_reads)
    tried = [name for name, _arguments in none_reads.asked if name == "get_window_state"]
    assert found["read_a_window"] is False and len(tried) == macos_grants.WINDOWS_TRIED == 4
    assert found["took_a_picture"] is True, "the picture is taken all the same"


async def test_with_no_window_on_the_screen_one_that_is_off_it_is_read() -> None:
    """A desktop with every window minimized lists nothing as on the
    screen (the build machine's bare desktop showed this). A window that
    is not on the screen is read the same way, so the driver is asked for
    those before the proof gives up."""

    class _NothingOnScreen(_Driver):
        async def call_tool(self, name: str, arguments: dict[str, Any], **how: Any) -> Any:
            if name == "list_windows" and arguments.get("on_screen_only"):
                self.asked.append((name, arguments))
                return _windows()
            return await super().call_tool(name, arguments, **how)

    driver = _NothingOnScreen()
    found = await macos_grants._through_the_driver(None, driver)
    assert [arguments for name, arguments in driver.asked if name == "list_windows"] == [
        {"on_screen_only": True},
        {"on_screen_only": False},
    ]
    assert found["read_a_window"] is True

    # With something on the screen, the driver is asked once.
    driver = _Driver()
    await macos_grants._through_the_driver(None, driver)
    assert [arguments for name, arguments in driver.asked if name == "list_windows"] == [
        {"on_screen_only": True}
    ]

    # And where there is no window anywhere, nothing was read.
    nowhere = _Driver(list_windows=_windows())
    found = await macos_grants._through_the_driver(None, nowhere)
    assert found["read_a_window"] is False and found["took_a_picture"] is True


async def test_a_window_that_gives_nothing_in_time_ends_the_reading() -> None:
    """The driver is stopped for a call that overran: no other window is
    asked of it, and the proof goes on to the picture."""
    driver = _DriverThatReadsSome({101}, windows=3, slow={100})
    found = await macos_grants._through_the_driver(None, driver)
    read = [arguments["pid"] for name, arguments in driver.asked if name == "get_window_state"]
    assert found["read_a_window"] is False and read == [100]
    assert found["took_a_picture"] is True and "why" not in found
    assert macos_grants.READ_SECONDS * macos_grants.WINDOWS_TRIED < macos_grants.PROVE_SECONDS


@pytest.mark.parametrize(
    "error",
    [
        DriverUnavailable("cua-driver is not installed"),
        McpError(-32603, "the driver said something else"),
        TimeoutError(),
    ],
)
async def test_a_driver_that_cant_be_asked_proves_nothing_and_says_why(
    error: BaseException,
) -> None:
    for answers in ({"start": error}, {"check_permissions": error}, {"list_windows": error}):
        driver = _Driver(**answers)
        found = await macos_grants._through_the_driver(None, driver)
        assert found["why"] == (str(error) or "TimeoutError")
        assert found["read_a_window"] is not True and found["took_a_picture"] is None
        assert driver.closed


async def test_a_driver_that_does_not_say_what_macos_allows_proves_nothing() -> None:
    for said in ({"isError": True, "content": []}, {"content": []}, {"structuredContent": "yes"}):
        driver = _Driver(check_permissions=said)
        found = await macos_grants._through_the_driver(None, driver)
        assert found["why"] == "cua-driver did not say what macOS allows"
        assert (found["accessibility"], found["screen_recording"]) == (None, None)
        assert [name for name, _arguments in driver.asked] == ["start", "check_permissions"]


async def test_a_proof_goes_over_the_bridge_the_daemon_uses(
    fake_log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same with the bridge itself and a driver that is a process, as
    the daemon has it: the calls go out as tool calls of the driver's, and
    the driver is gone when the look is done."""
    monkeypatch.setenv("FAKE_CUA_PERMISSIONS", json.dumps({"accessibility": True}))
    found = await macos_grants._through_the_driver(None, fake_bridge(platform="darwin"))
    assert (found["accessibility"], found["screen_recording"]) == (True, False)
    # The fake lists no window, on the screen or off it: allowed, and
    # nothing was read.
    assert (found["read_a_window"], found["took_a_picture"]) == (False, None)
    calls = records(fake_log, "call")
    assert [record["tool"] for record in calls] == [
        "check_permissions",
        "list_windows",
        "list_windows",
    ]
    assert [record["arguments"] for record in calls[1:]] == [
        {"on_screen_only": True},
        {"on_screen_only": False},
    ]
