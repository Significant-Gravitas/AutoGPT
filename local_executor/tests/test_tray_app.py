"""What the tray program does (tray.app), with a stand-in for the OS's
tray and for the programs it starts: it keeps the daemon running by
supervise's rules, does what the menu's entries say, and is one for an
account."""

from __future__ import annotations

import itertools
import json
import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from autogpt_local_executor import install, local_state, packaged, supervise
from autogpt_local_executor.local_state import CONNECTED, DaemonState
from autogpt_local_executor.tray import app
from autogpt_local_executor.tray.app import Tray
from autogpt_local_executor.tray.model import Action, Icon, View

ARGUMENTS = ["--platform-url", "https://autogpt.example.test"]
# Before tests/conftest.py puts a stand-in in its place for every test.
_real_run_command = install.run_command
_pids = itertools.count(40_000)


def _until(holds: Callable[[], bool], what: str) -> None:
    give_up = time.monotonic() + 30
    while not holds():
        assert time.monotonic() < give_up, f"never happened: {what}"
        time.sleep(0.005)


class _Process:
    """A program the tray program started. A daemon runs until it is told
    to exit, or until it finds a stop asked of it, as the real one does."""

    def __init__(self, programs: _Programs, command: list[str], options: dict[str, Any]) -> None:
        self.command, self.options = command, options
        self.pid = next(_pids)
        self.returncode: int | None = None
        self.terminated = False
        self._programs = programs
        self._exited = threading.Event()

    def exit(self, code: int) -> None:
        self.returncode = code
        self._exited.set()

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.exit(1)

    def _does_as_asked(self) -> None:
        """One look at the stop in its folder, and one thing done about it:
        taken away unread where the stand-in is set to lose one, obeyed
        otherwise. By one thread at a time, since the keeper and whoever
        stops the daemon both wait on it. And in one look: taken as two (is
        there one to lose, then is one asked), a stop written between them
        was obeyed with one still to lose."""
        with self._programs.stopping:
            stop = self._programs.where / "stop"
            if self.returncode is not None or not stop.exists():
                return
            if self._programs.stops_lost:
                stop.unlink()
                self._programs.stops_lost -= 1
            elif self._programs.daemons_obey and local_state.stop_asked(
                self._programs.where, self.pid
            ):
                self._programs.order.append("the daemon stopped")
                self.exit(0)

    def wait(self, timeout: float | None = None) -> int:
        give_up = None if timeout is None else time.monotonic() + timeout
        while not self._exited.wait(0.005):
            self._does_as_asked()
            if self.returncode is None and give_up is not None and time.monotonic() >= give_up:
                raise subprocess.TimeoutExpired(self.command, timeout)
        assert self.returncode is not None
        return self.returncode


class _Programs:
    """Stands in for subprocess.Popen. `auth` and `revoke` end at once with
    the status set for them."""

    def __init__(self, where: Path) -> None:
        self.where = where
        self.started: list[_Process] = []
        self.status = {"auth": 0, "revoke": 0}
        self.daemons_obey = True
        # How many stops a daemon takes away unread, as one that is still
        # starting does with what it finds in its folder.
        self.stops_lost = 0
        self.order: list[str] = []
        self.stopping = threading.Lock()

    def __call__(self, command: list[str], **options: Any) -> _Process:
        process = _Process(self, list(command), options)
        self.started.append(process)
        if command[-1] in self.status:
            self.order.append(command[-1])
            process.exit(self.status[command[-1]])
        return process

    @property
    def daemons(self) -> list[_Process]:
        return [process for process in self.started if "start" in process.command]

    def ran(self, command: str) -> list[_Process]:
        return [process for process in self.started if process.command[-1] == command]

    def daemon(self, number: int) -> _Process:
        _until(lambda: len(self.daemons) >= number, f"daemon {number} started")
        return self.daemons[number - 1]


class _Shell:
    """An OS's tray that draws nothing and remembers what it was asked."""

    def __init__(self) -> None:
        self.shown: list[View] = []
        self.shows = True
        self.asked: list[tuple[str, str]] = []
        self.answer = True
        self.told: list[tuple[str, str]] = []
        self.opened: list[Path] = []
        self.at_login: bool | None = False
        # What setting it raises, for an OS that refuses.
        self.at_login_refused: Exception | None = None
        # Why the program can't start at login as it was started, if it can't.
        self.cant_at_login: str | None = None
        self.owned: list[int] = []
        # The daemons whose leftovers were let go, in order.
        self.left_running: list[int] = []
        # What taking `own` back raises, for an OS that refuses.
        self.cant_leave_running: Exception | None = None
        self.quits = 0

    def show(self, view: View) -> bool:
        self.shown.append(view)
        return self.shows

    def confirm(self, title: str, text: str) -> bool:
        self.asked.append((title, text))
        return self.answer

    def tell(self, title: str, text: str) -> None:
        self.told.append((title, text))

    def open_folder(self, folder: Path) -> None:
        self.opened.append(folder)

    def start_at_login(self) -> bool | None:
        return self.at_login

    def why_not_at_login(self) -> str | None:
        return self.cant_at_login

    def set_start_at_login(self, on: bool) -> None:
        if self.at_login_refused is not None:
            raise self.at_login_refused
        self.at_login = on

    def own(self, pid: int) -> None:
        self.owned.append(pid)

    def leave_running(self, pid: int) -> None:
        if self.cant_leave_running is not None:
            raise self.cant_leave_running
        self.left_running.append(pid)

    def run(self, tick: Callable[[], None], chosen: Callable[[Action], None]) -> None:
        tick()

    def quit(self) -> None:
        self.quits += 1


def _no_service(found: bool = False) -> install.Uninstalled:
    return install.Uninstalled(
        status=install.status_for("linux", Path("home")),
        entry_installed=found,
        service=install.ServiceStop(found=found, said="Stopped the service."),
    )


class _Desk:
    """A tray program with its stand-ins, and the folders it uses."""

    def __init__(self, tmp_path: Path, *, service_found: bool = False) -> None:
        self.where = tmp_path / "state"
        self.own = tmp_path / "tray"
        self.logs = tmp_path / "logs"
        self.shell = _Shell()
        self.programs = _Programs(self.where)
        self.service_found = service_found
        self.services_removed = 0
        # What the installed service starts the shim with: None for no
        # entry, or what reading it raises.
        self.service_starts_with: list[str] | Exception | None = None
        self.tray = self.again()

    def again(self) -> Tray:
        """The program, started afresh."""
        return Tray(
            self.shell,
            ARGUMENTS,
            self.where,
            own=self.own,
            logs=self.logs,
            popen=self.programs,
            remove_service=self._remove_service,
            service_arguments=self._service_arguments,
        )

    def _remove_service(self) -> install.Uninstalled:
        self.services_removed += 1
        return _no_service(self.service_found)

    def _service_arguments(self) -> list[str] | None:
        if isinstance(self.service_starts_with, Exception):
            raise self.service_starts_with
        return self.service_starts_with

    def begin(self) -> _Process:
        """Start it, to where its daemon runs and nothing is under way."""
        self.tray.begin()
        daemon = self.programs.daemon(1)
        self.settled()
        return daemon

    def settled(self) -> None:
        _until(lambda: self.tray._doing is None, "what was asked is done")

    def choose(self, action: Action) -> None:
        self.tray.choose(action)
        self.settled()

    def view(self) -> View:
        self.tray.tick()
        return self.shell.shown[-1]

    def said(self) -> str:
        return self.view().menu[0].label


@pytest.fixture
def desk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    # No waits between two runs of a daemon that is started again.
    monkeypatch.setattr(supervise, "FIRST_PAUSE_SECONDS", 0.0)
    made = _Desk(tmp_path)
    yield made
    made.tray.end()


# ── The daemon is kept by supervise's rules ──────────────────────────────────


@pytest.mark.parametrize(
    ("code", "again"), [(75, True), (1, True), (-9, True), (0, False), (77, False), (78, False)]
)
def test_the_daemon_is_started_again_after_the_exits_supervise_says(
    desk: _Desk, code: int, again: bool
) -> None:
    assert again is (code not in supervise.STOP_CODES)
    first = desk.begin()

    first.exit(code)

    if again:
        assert desk.programs.daemon(2).command == first.command
        assert desk.tray.keeper.keeping
    else:
        _until(lambda: not desk.tray.keeper.keeping, "the daemon is no longer kept")
        assert len(desk.programs.daemons) == 1


def test_the_rules_are_supervises_own_and_no_copy_of_them(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whatever supervise.supervise decides is what happens: with a loop
    that runs the daemon twice and stops, the tray program runs it twice."""
    runs: list[int] = []

    def twice(run: Callable[[], int], stop: supervise.Stop) -> int:
        runs.extend([run(), run()])
        return 0

    monkeypatch.setattr(supervise, "supervise", twice)
    desk.tray.begin()

    desk.programs.daemon(1).exit(0)
    desk.programs.daemon(2).exit(0)

    _until(lambda: not desk.tray.keeper.keeping, "the loop ended")
    assert runs == [0, 0] and len(desk.programs.daemons) == 2


def test_the_daemon_is_the_command_lines_own_start(desk: _Desk) -> None:
    daemon = desk.begin()

    assert daemon.command == [*packaged.shim_command(), *ARGUMENTS, "start"]
    assert daemon.command == supervise.daemon_command([*ARGUMENTS, "start"])
    assert daemon.options["stdin"] == subprocess.DEVNULL
    # No console window for it, and its output where a service's goes.
    assert daemon.options["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)
    assert Path(daemon.options["stdout"].name) == desk.logs / install.default_stdout_log().name
    assert Path(daemon.options["stderr"].name) == desk.logs / install.default_stderr_log().name
    # The OS ends it with the tray program, however that ends. It is told
    # once the process is there, which is after `begin` has seen it start.
    _until(lambda: daemon.pid in desk.shell.owned, "the daemon was handed to the OS")
    assert desk.shell.owned == [daemon.pid]


def test_stopping_asks_the_daemon_and_waits_for_it(desk: _Desk) -> None:
    daemon = desk.begin()

    desk.tray.keeper.stop()

    assert daemon.returncode == 0 and not daemon.terminated
    assert not desk.tray.keeper.keeping and len(desk.programs.daemons) == 1


def test_a_daemon_that_doesnt_stop_when_asked_is_ended(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app, "STOP_SECONDS", 0.05)
    desk.programs.daemons_obey = False
    daemon = desk.begin()

    desk.tray.keeper.stop()

    assert daemon.terminated and not desk.tray.keeper.keeping


def test_what_a_daemon_that_stopped_when_asked_left_running_is_left_running(desk: _Desk) -> None:
    """The OS ends the daemon and all it started with the tray program
    (Shell.own), and that took in what the daemon had left running on
    purpose: an app that computer use opened for a person, a program a
    command started to outlive it. Quit closed them, and so would an
    update of the tray program."""
    daemon = desk.begin()
    assert desk.shell.left_running == []

    desk.tray.end()

    assert daemon.returncode == 0 and not daemon.terminated
    assert desk.shell.left_running == [daemon.pid]


def test_what_a_daemon_that_had_to_be_ended_left_is_let_go_too(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A command it was running ended with it, by the command's own job.
    What is left is what was opened for a person, as after any daemon."""
    monkeypatch.setattr(app, "STOP_SECONDS", 0.05)
    desk.programs.daemons_obey = False
    daemon = desk.begin()

    desk.tray.end()

    assert daemon.terminated
    assert desk.shell.left_running == [daemon.pid]


def test_a_daemon_that_had_to_be_ended_decides_nothing_for_the_one_after_it(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ended at a sign-out, say, with a later daemon that stops when it is
    asked. Remembered to the tray program's end, the first decided for
    both, and Quit closed what a chat had opened in the days since."""
    monkeypatch.setattr(app, "STOP_SECONDS", 0.05)
    desk.programs.daemons_obey = False
    first = desk.begin()
    desk.tray.keeper.stop()
    assert first.terminated and desk.shell.left_running == [first.pid]
    desk.programs.daemons_obey = True
    desk.tray.keeper.start()
    second = desk.programs.daemon(2)

    desk.tray.end()

    assert not second.terminated
    assert desk.shell.left_running == [first.pid, second.pid]


@pytest.mark.parametrize("code", [75, 1, 3])
def test_what_a_daemon_left_is_let_go_when_it_ends_and_not_at_the_tray_programs_end(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    """One that ends to be started again, or that crashed, or that
    something else ended: what it left is let go then, so that a tray
    program that ends any other way later doesn't take it."""
    monkeypatch.setattr(supervise, "FIRST_PAUSE_SECONDS", 0.0)
    first = desk.begin()

    first.exit(code)
    second = desk.programs.daemon(2)

    _until(lambda: desk.shell.left_running == [first.pid], "what the first left was let go")
    assert second.returncode is None


def test_a_daemon_that_still_runs_is_not_let_go(desk: _Desk) -> None:
    """Let go, it would run on after a tray program that crashed."""
    daemon = desk.begin()

    desk.tray.keeper._settle(daemon)

    assert daemon.returncode is None and desk.shell.left_running == []


def test_an_os_that_wont_let_go_of_them_doesnt_keep_the_tray_program_from_ending(
    desk: _Desk, caplog: pytest.LogCaptureFixture
) -> None:
    desk.begin()
    desk.shell.cant_leave_running = OSError(5, "Access is denied")

    with caplog.at_level(logging.WARNING, logger=app.logger.name):
        desk.tray.end()

    assert "ends with the tray program" in caplog.text
    assert not desk.tray.keeper.keeping and not (desk.own / "status.json").exists()


def test_a_stop_that_a_starting_daemon_took_away_is_asked_for_again(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A daemon that is starting removes a stop it finds in its folder,
    which would be an earlier daemon's. Quit in that moment, and the one
    stop the tray program asked for was gone: it waited ten seconds and
    ended the daemon the hard way."""
    monkeypatch.setattr(app, "STOP_AGAIN_SECONDS", 0.05)
    desk.programs.stops_lost = 2
    daemon = desk.begin()

    desk.tray.keeper.stop()

    assert daemon.returncode == 0 and not daemon.terminated
    assert desk.programs.stops_lost == 0 and not desk.tray.keeper.keeping


def test_a_daemon_that_cant_be_started_shows_as_not_connected(desk: _Desk) -> None:
    def gone(_command: list[str], **_options: Any) -> None:
        raise FileNotFoundError(2, "the shim beside the tray program is gone")

    desk.tray.keeper._popen = gone
    desk.tray.begin()
    desk.settled()
    _until(lambda: not desk.tray.keeper.keeping, "the daemon is no longer kept")

    assert desk.said() == "Not connected."
    assert [e.label for e in desk.view().menu if e.action is Action.CONNECT] == ["Connect"]


def test_the_service_manager_is_asked_with_no_console_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tray program has no console: schtasks, a console program, would
    open one of its own each time the tray program looked for the service."""
    asked: list[dict[str, Any]] = []

    def ran(_command: list[str], **options: Any) -> subprocess.CompletedProcess[bytes]:
        asked.append(options)
        return subprocess.CompletedProcess([], 0, b"")

    monkeypatch.setattr(subprocess, "run", ran)

    assert _real_run_command(["schtasks", "/Query"], 5.0).succeeded
    assert asked[0]["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)
    assert asked[0]["stdin"] == subprocess.DEVNULL


def test_quitting_leaves_nothing_running(desk: _Desk) -> None:
    daemon = desk.begin()
    desk.tray.tick()
    assert (desk.own / "status.json").exists()

    desk.tray.choose(Action.QUIT)
    assert desk.shell.quits == 1
    desk.tray.end()

    assert daemon.returncode == 0
    assert not (desk.own / "status.json").exists()
    # And what was still under way starts nothing after it.
    desk.tray.keeper.start()
    assert len(desk.programs.daemons) == 1 and not desk.tray.keeper.keeping
    assert desk.tray._command("revoke") == 1 and desk.programs.ran("revoke") == []


def test_quitting_while_a_sign_out_waits_for_the_daemon_revokes_nothing(desk: _Desk) -> None:
    """The sign-out waited for the daemon to stop, and went on to revoke the
    sign-in after the program had quit, in a process nothing ended.

    The daemon here stops only once the program has begun to quit, so the
    order is the one the test is named for, however slow the machine: no
    wait of the program's is cut short to get there."""
    desk.programs.daemons_obey = False
    daemon = desk.begin()

    desk.tray.choose(Action.SIGN_OUT)
    _until(lambda: (desk.where / "stop").exists(), "the sign-out asked the daemon to stop")
    quitting = threading.Thread(target=desk.tray.end)
    quitting.start()
    _until(lambda: desk.tray._ended, "the program began to quit")
    # Only now does the daemon stop, and the sign-out that waited for it go on.
    desk.programs.daemons_obey = True
    quitting.join(30)
    desk.settled()

    assert not quitting.is_alive()
    assert daemon.returncode == 0 and not daemon.terminated
    assert desk.programs.ran("revoke") == [] and desk.shell.told == []
    assert not desk.tray.keeper.keeping and len(desk.programs.daemons) == 1


# ── One or the other: the tray program, or the service ───────────────────────


@pytest.mark.parametrize("found", [True, False])
def test_the_tray_program_takes_the_place_of_the_autostart_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, found: bool
) -> None:
    """A service `autogpt-shim install` set up is stopped and removed before
    the tray program's daemon starts, and the tray program starts at login
    in its place: never two daemons for one computer."""
    desk = _Desk(tmp_path, service_found=found)
    try:
        desk.begin()

        assert desk.services_removed == 1
        assert desk.shell.at_login is found
    finally:
        desk.tray.end()


def _a_desk_for(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, service: Any) -> _Desk:
    """A tray program for ARGUMENTS' address, on an account whose installed
    service starts the shim with `service`."""
    monkeypatch.setattr(supervise, "FIRST_PAUSE_SECONDS", 0.0)
    desk = _Desk(tmp_path, service_found=True)
    where = app.where_of([*ARGUMENTS, "start"])
    assert where is not None
    desk.where = desk.programs.where = where
    desk.service_starts_with = service
    desk.tray = desk.again()
    return desk


def test_a_service_for_this_address_is_the_one_whose_place_the_tray_program_takes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk = _a_desk_for(tmp_path, monkeypatch, [*ARGUMENTS, "start", "--supervise"])
    try:
        desk.begin()

        assert desk.services_removed == 1 and desk.shell.at_login is True
    finally:
        desk.tray.end()


@pytest.mark.parametrize(
    "service",
    [
        ["--platform-url", "https://my-own.example.test", "start", "--supervise"],
        ["--config", "no-such-folder/config.toml", "start", "--supervise"],
        ["--no-such-option", "start"],
        ValueError("not the task's file as `install` writes it"),
    ],
    ids=["another address", "a config file that is gone", "options nobody reads", "unreadable"],
)
def test_a_service_for_another_address_is_left_where_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, service: Any
) -> None:
    """The account's one autostart task was removed whatever it was
    installed for. Someone who had installed it for a platform of their own
    and then started the tray program lost that computer's connection to
    it, and from the next login the computer connected to the tray
    program's address instead. Each address has a state and a lock of its
    own, so such a service is no second daemon for this connection: it
    stays, and so does one whose address can't be told."""
    desk = _a_desk_for(tmp_path, monkeypatch, service)
    try:
        desk.begin()

        assert desk.services_removed == 0 and desk.shell.at_login is False
        assert desk.shell.told == [] and len(desk.programs.daemons) == 1

        # Asked for in the menu, the tray program starts at login as well:
        # for its own address, beside the service for the other.
        desk.choose(Action.START_AT_LOGIN)

        assert desk.services_removed == 0 and desk.shell.at_login is True
    finally:
        desk.tray.end()


def test_a_service_is_not_taken_for_this_address_on_the_word_of_this_programs_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A service installed with no options is for the hosted platform. The
    tray program started from a shell that has a preview's address in its
    environment read the service's options with that environment, took the
    service for one of its own address, and removed it. The service's own
    start, at the account's login, has no such variable."""
    monkeypatch.setenv("AUTOGPT_SHIM_PLATFORM_URL", "https://preview.example.test")
    monkeypatch.setattr(supervise, "FIRST_PAUSE_SECONDS", 0.0)
    desk = _Desk(tmp_path, service_found=True)
    where = app.where_of(["--platform-url", "https://preview.example.test", "start"])
    assert where is not None
    desk.where = desk.programs.where = where
    desk.service_starts_with = ["start", "--supervise"]
    desk.tray = desk.again()
    try:
        assert app.where_of(["start", "--supervise"]) is None

        desk.begin()

        assert desk.services_removed == 0
    finally:
        desk.tray.end()


def test_a_commands_address_is_the_command_lines_own_reading_of_its_options(
    tmp_path: Path,
) -> None:
    from autogpt_local_executor.config import load_config

    hosted = local_state.folder(load_config(config_path=None, overrides={}))
    own = local_state.folder(
        load_config(config_path=None, overrides={"platform_url": "https://autogpt.example.test"})
    )

    assert app.where_of(["start", "--supervise"]) == hosted
    assert app.where_of([*ARGUMENTS, "start", "--supervise"]) == own != hosted
    assert app.where_of(["--no-such-option", "start"]) is None
    assert app.where_of(["--config", str(tmp_path / "gone.toml"), "start"]) is None


def test_a_service_manager_that_cant_be_asked_doesnt_stop_the_tray_program(
    tmp_path: Path,
) -> None:
    desk = _Desk(tmp_path)

    def unreachable() -> install.Uninstalled:
        raise OSError("no service manager here")

    desk.tray._remove_service = unreachable
    try:
        assert desk.begin().returncode is None
    finally:
        desk.tray.end()


# ── What the tray shows ──────────────────────────────────────────────────────


def test_the_tray_shows_what_the_daemon_says(desk: _Desk) -> None:
    desk.begin()
    daemon_says = DaemonState(desk.where)
    daemon_says.set(CONNECTED, signed_in=True)
    daemon_says._put(daemon_says._payload())

    shown = desk.view()

    assert shown.icon is Icon.CONNECTED
    assert shown.menu[0].label == local_state.describe(local_state.read(desk.where))
    # Drawn once for a state, not once a second.
    desk.tray.tick()
    assert len(desk.shell.shown) == 1

    daemon_says.work_started()
    daemon_says._put(daemon_says._payload())
    assert desk.view().icon is Icon.IN_USE
    daemon_says.close("stopped")


def test_the_tray_program_says_what_it_shows_in_its_own_folder(desk: _Desk) -> None:
    desk.begin()
    shown = desk.view()

    said = json.loads((desk.own / "status.json").read_bytes())

    assert said["pid"] == os.getpid() and said["shown"] is True
    assert (said["icon"], said["tooltip"]) == (shown.icon.value, shown.tooltip)
    assert [row["label"] for row in said["menu"]] == [e.label for e in shown.menu if e.label]


def test_an_icon_the_os_didnt_take_is_shown_again(desk: _Desk) -> None:
    desk.begin()
    desk.shell.shows = False
    desk.tray.tick()
    written = (desk.own / "status.json").stat().st_mtime_ns
    said = (desk.own / "status.json").read_bytes()
    desk.tray.tick()
    assert len(desk.shell.shown) == 2
    assert json.loads(said)["shown"] is False
    # Asked again each second, and written down once.
    assert (desk.own / "status.json").read_bytes() == said
    assert (desk.own / "status.json").stat().st_mtime_ns == written

    desk.shell.shows = True
    desk.tray.tick()
    desk.tray.tick()
    assert len(desk.shell.shown) == 3


# ── What the menu's entries do ───────────────────────────────────────────────


def _signed_out(desk: _Desk) -> None:
    """The daemon found no sign-in: it says so and exits 77."""
    daemon = desk.begin()
    DaemonState(desk.where).close("signed_out")
    daemon.exit(77)
    _until(lambda: not desk.tray.keeper.keeping, "the daemon is no longer kept")


def test_sign_in_runs_the_command_lines_auth_and_then_connects(desk: _Desk) -> None:
    _signed_out(desk)
    assert desk.said() == "Not signed in."

    desk.choose(Action.SIGN_IN)

    [auth] = desk.programs.ran("auth")
    assert auth.command == [*packaged.shim_command(), *ARGUMENTS, "auth"]
    assert auth.options["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)
    assert desk.programs.daemon(2).returncode is None
    assert desk.shell.told == []
    # Not handed to the OS to end with the tray program, as the daemon is:
    # the browser it opens for the sign-in, where none was running, is its
    # child, and would be ended with the tray program too.
    assert auth.pid not in desk.shell.owned


def test_a_sign_in_that_didnt_finish_says_so_and_connects_nothing(desk: _Desk) -> None:
    _signed_out(desk)
    desk.programs.status["auth"] = 1

    desk.choose(Action.SIGN_IN)

    assert desk.shell.told == [("AutoGPT", app.SIGN_IN_FAILED)]
    assert len(desk.programs.daemons) == 1
    assert desk.said() == "Not signed in."


def test_sign_out_stops_the_daemon_and_then_revokes(desk: _Desk) -> None:
    desk.begin()

    desk.choose(Action.SIGN_OUT)

    assert desk.programs.order == ["the daemon stopped", "revoke"]
    [revoke] = desk.programs.ran("revoke")
    assert revoke.command == [*packaged.shim_command(), *ARGUMENTS, "revoke"]
    assert not desk.tray.keeper.keeping
    # The daemon's last word is from before the sign-out.
    shown = desk.view()
    assert shown.menu[0].label == "Not signed in."
    assert [e.label for e in shown.menu if e.action is Action.SIGN_IN and e.enabled] == ["Sign in…"]


def test_a_sign_in_made_elsewhere_is_seen_after_a_sign_out_from_the_menu(desk: _Desk) -> None:
    """Signed out from the menu, then signed in at a terminal, where a
    daemon was started too: the menu went on saying "Not signed in.", with
    no Pause, for a computer that was connected."""
    desk.begin()
    desk.choose(Action.SIGN_OUT)
    assert desk.said() == "Not signed in."

    elsewhere = DaemonState(desk.where)
    elsewhere.set(CONNECTED, signed_in=True)
    elsewhere._put(elsewhere._payload())
    shown = desk.view()

    assert shown.icon is Icon.CONNECTED
    assert [e.label for e in shown.menu if e.action in (Action.SIGN_OUT, Action.PAUSE)] == [
        "Sign out",
        "Pause",
    ]
    elsewhere.close("stopped")


def test_a_sign_out_that_failed_says_so_and_connects_again(desk: _Desk) -> None:
    desk.begin()
    desk.programs.status["revoke"] = 1

    desk.choose(Action.SIGN_OUT)

    assert desk.shell.told == [("AutoGPT", app.SIGN_OUT_FAILED)]
    assert desk.programs.daemon(2).returncode is None


def test_pause_and_resume_set_and_clear_the_daemons_pause(desk: _Desk) -> None:
    daemon = desk.begin()

    desk.choose(Action.PAUSE)
    assert local_state.is_paused(desk.where)
    assert desk.view().icon is Icon.PAUSED
    # The daemon is the one that closes its connection: it keeps running.
    assert daemon.returncode is None

    desk.choose(Action.RESUME)
    assert not local_state.is_paused(desk.where)
    assert len(desk.programs.daemons) == 1


def test_a_pause_outlasts_the_tray_program(desk: _Desk) -> None:
    desk.begin()
    desk.choose(Action.PAUSE)
    desk.tray.end()

    desk.tray = desk.again()
    desk.tray.begin()
    desk.programs.daemon(2)
    desk.settled()

    assert desk.view().icon is Icon.PAUSED
    assert [e.label for e in desk.view().menu if e.action is Action.RESUME] == ["Resume"]


def test_connect_starts_the_daemon_that_stopped(desk: _Desk) -> None:
    daemon = desk.begin()
    DaemonState(desk.where).close("replaced")
    daemon.exit(0)
    _until(lambda: not desk.tray.keeper.keeping, "the daemon is no longer kept")
    assert desk.said() == "Another copy of AutoGPT connected as this computer."

    desk.choose(Action.CONNECT)

    assert desk.programs.daemon(2).returncode is None


def test_turning_computer_use_on_asks_once_in_the_docs_words(desk: _Desk) -> None:
    first = desk.begin()
    desk.shell.answer = False

    desk.choose(Action.COMPUTER_USE)

    assert desk.shell.asked == [(app.COMPUTER_USE_TITLE, app.COMPUTER_USE_TEXT)]
    assert first.returncode is None and len(desk.programs.daemons) == 1
    assert not desk.tray._with_computer_use
    # What it allows, as docs/COMPUTER_USE.md puts it.
    allows = (
        "operates apps on this computer: it reads windows, clicks, types, fills forms, "
        "runs menus and drives Chromium pages"
    )
    doc = Path(__file__).parent.parent / "docs" / "COMPUTER_USE.md"
    assert allows in " ".join(doc.read_text(encoding="utf-8").split())
    assert allows in app.COMPUTER_USE_TEXT


def test_no_dialog_names_a_part_of_the_program() -> None:
    dialogs = [
        app.COMPUTER_USE_TITLE,
        app.COMPUTER_USE_TEXT,
        app.SIGN_IN_FAILED,
        app.SIGN_OUT_FAILED,
        app.START_AT_LOGIN_FAILED,
        local_state.WHY["setting"],
    ]
    parts = ("shim", "daemon", "executor", "cua-driver")

    assert not [text for text in dialogs for part in parts if part in text.lower()]


def test_computer_use_is_a_setting_the_daemon_is_started_again_with(desk: _Desk) -> None:
    first = desk.begin()

    desk.choose(Action.COMPUTER_USE)

    second = desk.programs.daemon(2)
    assert first.returncode == 0
    assert second.command == [*first.command, "--enable-computer-use"]
    assert [e.checked for e in desk.view().menu if e.action is Action.COMPUTER_USE] == [True]
    # It is kept: the program started afresh starts the daemon with it.
    assert desk.again()._daemon_command() == second.command

    desk.choose(Action.COMPUTER_USE)

    assert len(desk.shell.asked) == 1, "turning it off asks nothing"
    assert desk.programs.daemon(3).command == first.command
    assert desk.again()._daemon_command() == first.command


def test_computer_use_goes_off_even_when_the_setting_cant_be_saved(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The setting's file couldn't be written, and the daemon was left
    running with computer use: turned off, it has to be off now, and the
    person told that the setting may not have been kept."""
    desk.begin()
    desk.choose(Action.COMPUTER_USE)
    assert "--enable-computer-use" in desk.programs.daemon(2).command

    write = local_state.write_file

    def the_setting_cant_be_written(path: Path, data: bytes) -> None:
        if path.name == "tray.json":
            raise PermissionError(13, "read-only", str(path))
        write(path, data)

    monkeypatch.setattr(local_state, "write_file", the_setting_cant_be_written)
    stopped_when_told: list[bool] = []
    tell = desk.shell.tell

    def told(title: str, text: str) -> None:
        stopped_when_told.append(desk.programs.daemon(2).returncode is not None)
        tell(title, text)

    desk.shell.tell = told  # type: ignore[method-assign]
    desk.choose(Action.COMPUTER_USE)

    assert "--enable-computer-use" not in desk.programs.daemon(3).command
    assert desk.shell.told == [("AutoGPT", app.SETTING_NOT_SAVED)]
    # The dialog waits for its button: the daemon that ran with computer
    # use had stopped before it was shown, not when it was dismissed.
    assert stopped_when_told == [True]


def test_a_choice_made_while_the_question_stood_is_the_one_that_counts(desk: _Desk) -> None:
    """The question has no window of the tray's to block: the menu still
    opens under it. What was chosen there is under way when it is answered."""
    desk.begin()

    def answered_late(_title: str, _text: str) -> bool:
        desk.tray._doing = app.Doing.SIGNING_OUT
        return True

    desk.shell.confirm = answered_late  # type: ignore[method-assign]
    desk.tray.choose(Action.COMPUTER_USE)

    assert not desk.tray._with_computer_use and len(desk.programs.daemons) == 1
    desk.tray._doing = None


def test_open_logs_opens_the_folder_whatever_is_under_way(desk: _Desk) -> None:
    desk.begin()
    desk.tray._doing = app.Doing.SIGNING_IN

    desk.tray.choose(Action.OPEN_LOGS)
    desk.tray.choose(Action.PAUSE)

    assert desk.shell.opened == [desk.logs] and desk.logs.is_dir()
    assert not local_state.is_paused(desk.where), "one thing at a time"
    desk.tray._doing = None


def test_start_at_login_makes_the_tray_program_what_starts(desk: _Desk) -> None:
    desk.begin()
    assert desk.services_removed == 1

    desk.choose(Action.START_AT_LOGIN)
    # The daemon alone no longer starts at login: the tray program does.
    assert desk.shell.at_login is True and desk.services_removed == 2

    desk.choose(Action.START_AT_LOGIN)
    assert desk.shell.at_login is False and desk.services_removed == 2


@pytest.mark.parametrize(
    ("refused", "told"),
    [
        (app.CantStartAtLogin("Too long for this OS."), "Too long for this OS."),
        (PermissionError(5, "Access is denied"), app.START_AT_LOGIN_FAILED),
    ],
    ids=["for a reason a person can act on", "by the OS"],
)
def test_start_at_login_that_couldnt_be_set_is_said(
    desk: _Desk, refused: Exception, told: str
) -> None:
    desk.begin()
    desk.shell.at_login_refused = refused

    desk.choose(Action.START_AT_LOGIN)

    assert desk.shell.told == [("AutoGPT", told)]
    assert desk.shell.at_login is False


def test_the_daemon_starts_though_the_services_place_at_login_couldnt_be_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The service was removed, and the entry that starts the tray program
    at login in its place was refused. That ended the program's start
    before its daemon: nothing connected, and nothing said why."""
    monkeypatch.setattr(supervise, "FIRST_PAUSE_SECONDS", 0.0)
    desk = _Desk(tmp_path, service_found=True)
    desk.shell.at_login_refused = PermissionError(5, "Access is denied")
    kept_when_told: list[bool] = []
    tell = desk.shell.tell

    def told(title: str, text: str) -> None:
        kept_when_told.append(desk.tray.keeper.keeping)
        tell(title, text)

    desk.shell.tell = told  # type: ignore[method-assign]
    try:
        desk.begin()

        assert desk.shell.told == [("AutoGPT", app.START_AT_LOGIN_FAILED)]
        # Said once the daemon is being kept: the dialog waits for a button.
        assert kept_when_told == [True]
    finally:
        desk.tray.end()


def test_a_service_stays_where_the_tray_program_cant_start_at_login_in_its_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The service was removed first, and the tray program's own entry
    tried after. Where that entry can't be (a command too long for Windows
    to run at login), the computer was left with nothing that starts its
    connection at the next login. Nothing is taken away that can't be
    replaced: the service stays, asked for in the menu or not."""
    monkeypatch.setattr(supervise, "FIRST_PAUSE_SECONDS", 0.0)
    desk = _Desk(tmp_path, service_found=True)
    desk.shell.cant_at_login = "Too long for this OS."
    try:
        desk.begin()

        assert desk.services_removed == 0 and desk.shell.at_login is False
        # Nothing was lost, so nothing is said: the person asked for nothing.
        assert desk.shell.told == []

        desk.choose(Action.START_AT_LOGIN)

        assert desk.services_removed == 0 and desk.shell.at_login is False
        assert desk.shell.told == [("AutoGPT", "Too long for this OS.")]
    finally:
        desk.tray.end()


def test_what_the_tray_shows_is_written_again_until_it_is_kept(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A view that couldn't be written down was taken for said, and with
    nothing changing no write was tried again: `--quit` then found no
    tray program, though one ran and held the lock."""
    desk.begin()
    write = local_state.write_file
    fails = True

    def a_folder_that_takes_nothing_for_a_while(path: Path, data: bytes) -> None:
        if fails and path == desk.own / "status.json":
            raise OSError(28, "No space left on device")
        write(path, data)

    (desk.own / "status.json").unlink()
    monkeypatch.setattr(local_state, "write_file", a_folder_that_takes_nothing_for_a_while)
    desk.tray._said = None
    desk.tray.tick()
    drawn = len(desk.shell.shown)
    assert not (desk.own / "status.json").exists()

    fails = False
    desk.tray.tick()

    assert json.loads((desk.own / "status.json").read_bytes())["pid"] == os.getpid()
    # Written again, and not drawn again: nothing it shows had changed.
    assert len(desk.shell.shown) == drawn


def test_a_stop_asked_of_the_tray_program_quits_it(desk: _Desk) -> None:
    desk.begin()
    local_state.ask_to_stop(desk.own, os.getpid() + 1)
    desk.tray.tick()
    assert desk.shell.quits == 0

    local_state.ask_to_stop(desk.own, os.getpid())
    desk.tray.tick()

    assert desk.shell.quits == 1


def test_a_log_that_grew_large_is_set_aside_once(tmp_path: Path) -> None:
    log = tmp_path / install.default_stdout_log().name
    log.write_bytes(b"x" * 10)

    app._set_large_logs_aside(tmp_path)
    assert log.read_bytes() == b"x" * 10

    log.write_bytes(b"x" * (app.LOG_BYTES + 1))
    app._set_large_logs_aside(tmp_path)

    assert not log.exists() and log.with_name(log.name + ".1").stat().st_size == app.LOG_BYTES + 1


def test_a_log_is_set_aside_before_each_run_of_the_daemon(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tray program stays up for weeks, and its daemon is started again
    many times in them: the size is looked at then, not only at the start."""
    monkeypatch.setattr(app, "LOG_BYTES", 10)
    first = desk.begin()
    log = desk.logs / install.default_stdout_log().name
    log.write_bytes(b"x" * 11)

    first.exit(75)
    desk.programs.daemon(2)

    assert log.with_name(log.name + ".1").read_bytes() == b"x" * 11


@pytest.mark.parametrize(("platform", "named"), [("win32", True), ("linux", False)])
def test_a_second_daemon_is_told_of_the_tray_program_where_there_is_one(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    platform: str,
    named: bool,
) -> None:
    from autogpt_local_executor import cli

    monkeypatch.setattr(sys, "platform", platform)

    assert cli._already_running(4321) == 78

    said = capsys.readouterr().err
    assert "(process 4321)" in said and ("tray program" in said) is named


# ── The program itself ───────────────────────────────────────────────────────


@pytest.fixture
def program(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Desk:
    """`main`, with the stand-ins in place of this OS's tray, of the
    programs it starts and of the service manager, and logs of its own."""
    monkeypatch.setattr(supervise, "FIRST_PAUSE_SECONDS", 0.0)
    monkeypatch.setenv("AUTOGPT_SHIM_FALLBACK_DIR", str(tmp_path / "own"))
    logs = tmp_path / "logs"
    monkeypatch.setattr(install, "default_stdout_log", lambda: logs / "shim.out.log")
    monkeypatch.setattr(install, "default_stderr_log", lambda: logs / "shim.err.log")
    desk = _Desk(tmp_path)
    desk.tray.end()
    desk.own = tmp_path / "own" / "tray"
    monkeypatch.setattr(app, "_shell", lambda _arguments: desk.shell)

    def tray(*given: Any, **options: Any) -> Tray:
        desk.programs.where = given[2]
        desk.tray = Tray(
            *given,
            popen=desk.programs,
            remove_service=desk._remove_service,
            service_arguments=desk._service_arguments,
            **options,
        )
        return desk.tray

    monkeypatch.setattr(app, "Tray", tray)
    return desk


def test_the_program_runs_until_its_tray_quits_and_stops_its_daemon(program: _Desk) -> None:
    def run(tick: Callable[[], None], chosen: Callable[[Action], None]) -> None:
        daemon = program.programs.daemon(1)
        tick()
        assert daemon.command == [*packaged.shim_command(), *ARGUMENTS, "start"]
        assert json.loads((program.own / "status.json").read_bytes())["pid"] == os.getpid()

    program.shell.run = run  # type: ignore[method-assign]

    assert app.main(ARGUMENTS) == 0

    assert [daemon.returncode for daemon in program.programs.daemons] == [0]
    assert program.shell.shown and not (program.own / "status.json").exists()
    # The lock went with it: the next start is the one tray program again.
    lock, free = local_state.take_lock(program.own / "lock")
    assert free and lock is not None
    lock.close()


def test_computer_use_from_the_computers_settings_is_not_the_menus_to_turn_off(
    program: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The daemon reads the config file and the environment for itself, so
    one started without the option still runs with computer use. The entry
    is ticked and can't be chosen, whatever the program's own setting."""
    monkeypatch.setenv("AUTOGPT_SHIM_ENABLE_COMPUTER_USE", "true")
    seen: list[View] = []

    def run(tick: Callable[[], None], chosen: Callable[[Action], None]) -> None:
        program.programs.daemon(1)
        program.settled()
        seen.append(program.view())

    program.shell.run = run  # type: ignore[method-assign]

    assert app.main(ARGUMENTS) == 0

    [entry] = [entry for entry in seen[0].menu if entry.action is Action.COMPUTER_USE]
    assert (entry.checked, entry.enabled) == (True, False)
    assert not program.tray._with_computer_use


def test_a_config_file_named_from_here_is_named_in_full_for_a_login(
    program: _Desk, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The entry that starts the program at login keeps its options, and a
    login starts it in another folder: `--config settings.toml` named no
    file there, and the program ended 78 at every login."""
    (tmp_path / "settings.toml").write_text("", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    kept: list[list[str]] = []
    shell = program.shell

    def this_os_tray(arguments: list[str]) -> _Shell:
        kept.append(list(arguments))
        return shell

    monkeypatch.setattr(app, "_shell", this_os_tray)
    shell.run = lambda tick, chosen: program.programs.daemon(1) and None  # type: ignore[method-assign]

    assert app.main(["--config", "settings.toml"]) == 0

    [[option, named]] = kept
    assert option == "--config" and Path(named).is_absolute()
    assert Path(named).resolve() == (tmp_path / "settings.toml").resolve()
    assert program.programs.daemons[0].command[-3:] == ["--config", named, "start"]


def test_a_second_tray_program_brings_nothing_up_and_exits_0(
    program: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One tray program for an account: the second finds the first one's
    lock, starts no daemon and draws no icon."""

    def no_tray(_arguments: list[str]) -> None:
        raise AssertionError("a second tray program drew a tray")

    monkeypatch.setattr(app, "_shell", no_tray)
    first, free = local_state.take_lock(program.own / "lock")
    assert free and first is not None
    try:
        assert app.main(ARGUMENTS) == 0
        assert app.main([]) == 0
    finally:
        first.close()

    assert program.programs.started == []


def test_quit_asks_the_tray_program_that_runs_and_waits_for_it(program: _Desk) -> None:
    running, free = local_state.take_lock(program.own / "lock")
    assert free and running is not None
    pid = 54_321
    local_state.write_file(program.own / "status.json", json.dumps({"pid": pid}).encode())

    def the_one_that_runs() -> None:
        _until(lambda: local_state.stop_asked(program.own, pid), "it was asked to quit")
        running.close()

    quitting = threading.Thread(target=the_one_that_runs)
    quitting.start()
    try:
        assert app.main(["--quit"]) == 0
    finally:
        quitting.join()

    assert program.programs.started == []


def test_quit_with_no_tray_program_running_is_done(program: _Desk) -> None:
    assert app.main(["--quit"]) == 0
    assert program.programs.started == [] and program.shell.shown == []


def test_a_tray_program_that_doesnt_quit_is_reported(
    program: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app, "QUIT_SECONDS", 0.05)
    running, free = local_state.take_lock(program.own / "lock")
    assert free and running is not None
    try:
        # Nothing says which process it is.
        assert app.main(["--quit"]) == 1
        local_state.write_file(program.own / "status.json", json.dumps({"pid": 54_321}).encode())
        assert app.main(["--quit"]) == 1
    finally:
        running.close()


def test_a_configuration_that_cant_be_loaded_is_said_in_a_dialog(
    program: _Desk, tmp_path: Path
) -> None:
    assert app.main(["--config", str(tmp_path / "no-such.toml")]) == 78

    assert program.shell.told == [("AutoGPT", local_state.WHY["setting"])]
    assert program.programs.started == []


def test_a_configuration_for_one_chats_session_is_not_run_from_the_tray(
    program: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `session_id` set, `autogpt-shim start` connects one chat's
    session, which says nothing of itself where the tray reads and looks
    for no pause: the tray showed a computer that wasn't connected while
    it was, and its Pause did nothing."""
    monkeypatch.setenv("AUTOGPT_SHIM_SESSION_ID", "session-1")

    assert app.main(ARGUMENTS) == 78

    assert program.shell.told == [("AutoGPT", local_state.WHY["setting"])]
    assert program.programs.started == []


def test_an_os_with_no_tray_yet_says_so(
    program: _Desk, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(app, "_shell", lambda _arguments: None)

    assert app.main([]) == 1

    assert "autogpt-shim start" in capsys.readouterr().err
    assert program.programs.started == []


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has a tray")
def test_only_windows_has_a_tray_so_far() -> None:
    assert app._shell([]) is None


# ── The build's two programs ─────────────────────────────────────────────────


def _as_packaged(monkeypatch: pytest.MonkeyPatch, program: str) -> Path:
    folder = Path(os.sep, "opt", "autogpt-shim").absolute()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(folder / program))
    return folder


@pytest.mark.parametrize("suffix", ["", ".exe"])
def test_the_packaged_tray_program_runs_the_shim_beside_it(
    monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    """In a build `sys.executable` is the program itself, and the tray
    program has no command line of the shim's: `autogpt-tray start` would
    start a second tray program."""
    folder = _as_packaged(monkeypatch, "autogpt-tray" + suffix)
    shim = str(folder / ("autogpt-shim" + suffix))

    assert packaged.shim_command() == [shim]
    assert packaged.script_command("consent-dialog") == [
        shim,
        "--packaged-helper",
        "consent-dialog",
    ]
    assert packaged.tray_command() == [str(folder / ("autogpt-tray" + suffix))]
    assert supervise.daemon_command(["start"]) == [shim, "start"]


def test_the_packaged_shim_names_the_tray_program_beside_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    folder = _as_packaged(monkeypatch, "autogpt-shim.exe")

    assert packaged.shim_command() == [str(folder / "autogpt-shim.exe")]
    assert packaged.tray_command() == [str(folder / "autogpt-tray.exe")]


def test_on_a_python_the_tray_program_is_a_module() -> None:
    assert packaged.tray_command() == [sys.executable, "-m", "autogpt_local_executor.tray"]
