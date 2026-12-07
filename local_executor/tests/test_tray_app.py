"""What the tray program does (tray.app), with a stand-in for the OS's
tray and for the programs it starts: it keeps the daemon running by
supervise's rules, does what the menu's entries say, and is one for an
account."""

from __future__ import annotations

import contextlib
import inspect
import itertools
import json
import logging
import logging.handlers
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autogpt_local_executor import install, local_state, packaged, supervise
from autogpt_local_executor.auth import KeychainTokenStore
from autogpt_local_executor.config import load_config
from autogpt_local_executor.local_state import CONNECTED, DaemonState
from autogpt_local_executor.tray import app, hooks, model, updates
from autogpt_local_executor.tray.app import Tray
from autogpt_local_executor.tray.model import Action, Asked, Icon, View
from autogpt_local_executor.tray.updates import Fetched, Updates

ARGUMENTS = ["--platform-url", "https://autogpt.example.test"]
# The menu's two switches: the option the daemon is started with when one
# is off, its name in the program's own settings file, and in a sentence.
SWITCHES = [
    (Action.COMPUTER_USE, "--disable-computer-use", "computer_use", "computer use"),
    (Action.COMMANDS, "--disable-shell", "commands", "commands"),
]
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
    to exit, or until it finds a stop asked of it, as the real one does.
    Asked to stop if nothing is using the computer, it does what
    `_Programs.if_idle` says, once it says of itself what a daemon says
    (`says`, which _daemon_says gives it)."""

    def __init__(self, programs: _Programs, command: list[str], options: dict[str, Any]) -> None:
        self.command, self.options = command, options
        self.pid = next(_pids)
        self.returncode: int | None = None
        self.terminated = False
        # What this daemon says of itself, and answers an ask through.
        self.says: DaemonState | None = None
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
            if self.returncode is not None:
                continue
            if (
                self.says is not None
                and self._programs.if_idle == "is replaced"
                and (self._programs.where / "stop-if-idle").exists()
            ):
                # Ended for something else while it was asked, without ever
                # coming to the ask: as cleanly as for a stop.
                with self._programs.stopping:
                    if self.returncode is None:
                        self._programs.order.append("the daemon's connection was taken")
                        self.says.close("replaced")
                        self.exit(0)
            elif (
                self.says is not None
                and self._programs.if_idle not in ("never looks", "is replaced")
                and (
                    ask := local_state.stop_if_idle_asked(
                        self._programs.where, self.pid, self.says.run
                    )
                )
            ):
                with self._programs.stopping:
                    self._programs.answer(self, ask)
            elif give_up is not None and time.monotonic() >= give_up:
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
        # What a daemon does when it is asked to stop if nothing is using
        # the computer: "stops", "says no", "says nothing" (it takes the
        # ask, and gives no word), "never looks", "is replaced" (it ends
        # for another reason, the ask not taken), "is revoked" (it takes
        # the ask, and then ends for another reason) or "stops for another
        # ask" (it takes the ask, and its last word says yes to one before).
        self.if_idle = "stops"
        self.asked_if_idle: list[local_state.IdleStop] = []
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

    def answer(self, daemon: _Process, ask: local_state.IdleStop) -> None:
        self.asked_if_idle.append(ask)
        assert daemon.says is not None
        if self.if_idle == "stops" and daemon.returncode is None:
            self.order.append("the daemon stopped, with nothing using the computer")
            # As the real one says yes: by what it ends with, and in its
            # last word, by the ask's name.
            daemon.says.accept(ask)
            daemon.says.close("stopped")
            daemon.exit(supervise.IDLE_STOP)
        elif self.if_idle == "stops and can't say so" and daemon.returncode is None:
            self.order.append("the daemon stopped, and its last word could not be written")
            daemon.exit(supervise.IDLE_STOP)
        elif self.if_idle == "says no":
            self.order.append("the daemon said the computer is in use")
            daemon.says.decline(ask)
        elif self.if_idle == "is revoked" and daemon.returncode is None:
            self.order.append("the daemon's sign-in was taken away")
            daemon.says.close("revoked")
            daemon.exit(0)
        elif self.if_idle == "stops for another ask" and daemon.returncode is None:
            self.order.append("the daemon stopped for an ask before this one")
            earlier = local_state.IdleStop(quiet=ask.quiet, by=ask.by, id="an-earlier-ask")
            daemon.says.accept(earlier)
            daemon.says.close("stopped")
            daemon.exit(supervise.IDLE_STOP)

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
        # The dialogs with buttons of their own, and the button pressed in
        # each: None closes it. A dialog stays up while `held` is set.
        self.dialogs: list[Asked] = []
        self.presses: str | None = None
        self.held = threading.Event()
        self.held.set()
        # And the plain dialogs, a question or a word, while this is set.
        self.plain_held = threading.Event()
        self.plain_held.set()

    def show(self, view: View) -> bool:
        self.shown.append(view)
        return self.shows

    def confirm(self, title: str, text: str) -> bool:
        self.asked.append((title, text))
        self.plain_held.wait(30)
        return self.answer

    def tell(self, title: str, text: str) -> None:
        self.told.append((title, text))
        self.plain_held.wait(30)

    def ask(self, asked: Asked) -> str | None:
        self.dialogs.append(asked)
        self.held.wait(30)
        return self.presses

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
        # Whether a service that is there can't be taken away.
        self.service_stays = False
        self.services_removed = 0
        # What the installed service starts the shim with: None for no
        # entry, or what reading it raises.
        self.service_starts_with: list[str] | Exception | None = None
        self.tray = self.again()

    def again(self, **more: Any) -> Tray:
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
            **more,
        )

    def _remove_service(self) -> install.Uninstalled:
        self.services_removed += 1
        if self.service_stays:
            return install.Uninstalled(
                status=install.status_for("linux", Path("home")),
                entry_installed=True,
                service=install.ServiceStop(found=True, problem="it would not stop"),
            )
        if self.service_found and not isinstance(self.service_starts_with, Exception):
            # Gone, and its command with it.
            self.service_starts_with = None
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


def _the_stand_ins_run(desk: _Desk, monkeypatch: pytest.MonkeyPatch) -> None:
    """Have the programs the desk started count as running for as long as
    they haven't exited: a reader of a daemon's state asks whether the
    process that wrote it still runs, and theirs are made-up numbers, which
    this computer may or may not have given a process."""
    really_runs = local_state.process_runs

    def runs(pid: int) -> bool:
        ours = [process for process in desk.programs.started if process.pid == pid]
        return any(process.returncode is None for process in ours) if ours else really_runs(pid)

    monkeypatch.setattr(local_state, "process_runs", runs)


@pytest.fixture
def desk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    # No waits between two runs of a daemon that is started again.
    monkeypatch.setattr(supervise, "FIRST_PAUSE_SECONDS", 0.0)
    made = _Desk(tmp_path)
    _the_stand_ins_run(made, monkeypatch)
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


def _settings(tmp_path: Path, text: str = "") -> str:
    """A config file of the test's own, for a service to name: the one of
    whoever runs the tests stays out of what the service is read to say."""
    path = tmp_path / "service.toml"
    path.write_text(text, encoding="utf-8")
    return str(path)


@pytest.mark.parametrize(
    ("service", "off"),
    [
        (["start", "--disable-shell", "--supervise"], ["--disable-shell"]),
        (["start", "--supervise", "--disable-computer-use"], ["--disable-computer-use"]),
        (
            ["start", "--disable-computer-use", "--disable-shell"],
            ["--disable-computer-use", "--disable-shell"],
        ),
        # Off wins in a service's command as it does in any other.
        (["start", "--enable-shell", "--disable-shell"], ["--disable-shell"]),
        (["start", "--supervise"], []),
        (["start", "--enable-shell", "--enable-computer-use"], []),
    ],
)
def test_what_a_service_for_this_address_ran_without_the_app_runs_without(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, service: list[str], off: list[str]
) -> None:
    """`autogpt-shim install --disable-shell` sets up a service that runs
    no commands. The app takes that service's place, for the same
    connection: started with nothing of its own kept, it ran its daemon
    with commands on, and a person who had turned them off for their
    service had them back by opening the app. The switch goes off as if
    chosen in the menu, where it can be chosen again."""
    arguments = [*ARGUMENTS, "--config", _settings(tmp_path), *service]
    desk = _a_desk_for(tmp_path, monkeypatch, arguments)
    try:
        daemon = desk.begin()

        assert desk.services_removed == 1
        assert daemon.command == [*packaged.shim_command(), *ARGUMENTS, "start", *off]
        for action, option, kept_as, _named in SWITCHES:
            assert _switch(desk.view(), action) == (option not in off, True)
            if off:
                kept = json.loads((desk.where / "tray.json").read_bytes())
                assert kept[kept_as] is (option not in off)
        if not off:
            assert not (desk.where / "tray.json").exists()
        # Nothing is asked and nothing told: the menu shows it.
        assert desk.shell.told == [] and desk.shell.asked == []
    finally:
        desk.tray.end()


def test_what_the_service_ran_without_is_the_persons_to_turn_on_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Carried over once, when the service's place is taken: the service
    is gone after that, and what a person then chooses in the menu holds
    at the next start."""
    arguments = [*ARGUMENTS, "--config", _settings(tmp_path), "start", "--disable-shell"]
    desk = _a_desk_for(tmp_path, monkeypatch, arguments)
    _the_stand_ins_run(desk, monkeypatch)
    try:
        first = desk.begin()
        assert "--disable-shell" in first.command
        # Removed: there is no service to read from here on.
        desk.service_starts_with, desk.service_found = None, False

        desk.choose(Action.COMMANDS)

        assert "--disable-shell" not in desk.programs.daemon(2).command
        desk.tray.end()
        desk.tray = desk.again()
        desk.tray.begin()
        desk.settled()
        assert desk.programs.daemon(3).command == [*packaged.shim_command(), *ARGUMENTS, "start"]
    finally:
        desk.tray.end()


def test_a_service_stays_where_what_it_ran_without_could_not_be_written_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Commands are off for this run. Removed, the service would have left
    nothing to say so at the next start, and they would have been back on:
    it stays, is found again then, and says it again."""
    arguments = [*ARGUMENTS, "--config", _settings(tmp_path), "start", "--disable-shell"]
    desk = _a_desk_for(tmp_path, monkeypatch, arguments)
    write = local_state.write_file

    def the_setting_cant_be_written(path: Path, data: bytes) -> None:
        if path.name == "tray.json":
            raise PermissionError(13, "read-only", str(path))
        write(path, data)

    monkeypatch.setattr(local_state, "write_file", the_setting_cant_be_written)
    try:
        daemon = desk.begin()

        assert "--disable-shell" in daemon.command
        assert desk.services_removed == 0
        assert not (desk.where / "tray.json").exists()
        # The next start, with still nothing kept, finds it and is told again.
        desk.tray.end()
        desk.tray = desk.again()
        desk.tray.begin()
        desk.settled()
        assert "--disable-shell" in desk.programs.daemon(2).command
    finally:
        desk.tray.end()


def test_a_service_that_names_a_config_file_ran_without_what_that_file_turns_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The app is not started with the service's config file, and would
    read nothing of it."""
    config = _settings(tmp_path, "enable_computer_use = false\n")
    desk = _a_desk_for(tmp_path, monkeypatch, [*ARGUMENTS, "--config", config, "start"])
    try:
        daemon = desk.begin()

        assert daemon.command[-2:] == ["start", "--disable-computer-use"]
    finally:
        desk.tray.end()


def test_a_service_is_read_without_this_programs_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The service never sees the environment the app was started in: a
    variable there that asks for commands says nothing of a service whose
    own command turns them off, and one that turns them off says nothing
    of a service that has them."""
    without = [*ARGUMENTS, "--config", _settings(tmp_path), "start", "--disable-shell"]
    monkeypatch.setenv("AUTOGPT_SHIM_ENABLE_SHELL", "true")
    assert app.started_without(without) == {"enable_shell"}

    monkeypatch.setenv("AUTOGPT_SHIM_ENABLE_SHELL", "false")
    assert app.started_without([*without[:-1]]) == set()


def test_a_command_that_cant_be_read_is_not_one_that_turns_nothing_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ "Can't tell" is its own answer. Taken for "turns nothing off", a
    service whose settings could not be read was removed, and replaced by
    a daemon with commands on."""
    assert app.started_without(["--no-such-option", "start"]) is None
    assert app.started_without(["--config", str(tmp_path / "gone.toml"), "start"]) is None
    assert app.read_command(["--no-such-option", "start"]) is None


def test_a_services_address_and_what_it_runs_without_come_from_one_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read apart, the settings were read after the address, and a config
    file that could be read for the one and not, a moment later, for the
    other gave a service for this address that turns nothing off: removed,
    and replaced with commands on. With the second reading failing, the
    service is not this program's to replace at all, and stays."""
    from autogpt_local_executor import cli

    arguments = [*ARGUMENTS, "--config", _settings(tmp_path), "start", "--disable-shell"]
    desk = _a_desk_for(tmp_path, monkeypatch, arguments)
    build, readings = cli._build_config, []

    def counted(options: Any, **how: Any) -> Any:
        readings.append(how)
        return build(options, **how)

    monkeypatch.setattr(cli, "_build_config", counted)
    try:
        daemon = desk.begin()

        # Once with this program's environment and once without, for the
        # address; the second of them is what the settings are read from.
        assert readings == [{"environment": False}, {}]
        assert "--disable-shell" in daemon.command and desk.services_removed == 1
    finally:
        desk.tray.end()


def test_a_service_that_cant_be_read_stays_and_is_not_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    arguments = [*ARGUMENTS, "--config", _settings(tmp_path), "start", "--disable-shell"]
    desk = _a_desk_for(tmp_path, monkeypatch, arguments)
    monkeypatch.setattr(app, "read_command", lambda _arguments: None)
    try:
        desk.begin()

        assert desk.services_removed == 0
    finally:
        desk.tray.end()


def test_a_service_for_another_address_turns_nothing_off_here(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = ["--platform-url", "https://my-own.example.test", "--config", _settings(tmp_path)]
    desk = _a_desk_for(tmp_path, monkeypatch, [*other, "start", "--disable-shell"])
    try:
        daemon = desk.begin()

        assert desk.services_removed == 0
        assert daemon.command == [*packaged.shim_command(), *ARGUMENTS, "start"]
        assert not (desk.where / "tray.json").exists()
    finally:
        desk.tray.end()


@pytest.mark.parametrize(("action", "option", "kept_as", "_named"), SWITCHES)
def test_what_a_service_ran_without_stays_off_where_the_computers_settings_turn_it_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: Action,
    option: str,
    kept_as: str,
    _named: str,
) -> None:
    """`install --disable-shell` over a config file that says
    `enable_shell = true` set up a service that ran no commands: an option
    outranks the file. The app that took its place handed its daemon
    nothing for a switch the settings fix, so the daemon read the file and
    ran them. What the service ran without is held off here, and handed to
    the daemon as the same option: off, whatever the file says, until a
    person chooses the entry."""
    arguments = [*ARGUMENTS, "--config", _settings(tmp_path), "start", option]
    desk = _a_desk_for(tmp_path, monkeypatch, arguments)
    _the_stand_ins_run(desk, monkeypatch)
    desk.tray.end()
    fixed = "computer_use_fixed" if action is Action.COMPUTER_USE else "commands_fixed"
    desk.tray = desk.again(**{fixed: True})
    try:
        daemon = desk.begin()

        assert desk.services_removed == 1
        assert daemon.command == [*packaged.shim_command(), *ARGUMENTS, "start", option]
        assert json.loads((desk.where / "tray.json").read_bytes())[kept_as] is False
        # The service is gone, and the entry is what turns it on again.
        assert _switch(desk.view(), action) == (False, True)
        # At the next start too, with no service left to say so.
        assert desk.again(**{fixed: True})._daemon_command() == daemon.command

        desk.choose(action)

        assert option not in desk.programs.daemon(2).command
        assert _switch(desk.view(), action) == (True, False)
    finally:
        desk.tray.end()


def test_a_service_that_stays_holds_its_switch_off_and_the_menu_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A service that could not be taken away is found again at every
    start, and says off again. The entry could be chosen meanwhile, and
    what was chosen was gone at the next start with nothing said. While
    the service is there the entry is greyed, as for a switch the
    computer's settings turn off: it is turned on where it was turned
    off. Written down all the same, for when the service is gone."""
    arguments = [*ARGUMENTS, "--config", _settings(tmp_path), "start", "--disable-shell"]
    desk = _a_desk_for(tmp_path, monkeypatch, arguments)
    desk.service_stays = True
    try:
        daemon = desk.begin()

        assert desk.services_removed == 1 and desk.service_starts_with == arguments
        assert "--disable-shell" in daemon.command
        assert json.loads((desk.where / "tray.json").read_bytes())["commands"] is False
        assert _switch(desk.view(), Action.COMMANDS) == (False, False)
        assert _switch(desk.view(), Action.COMPUTER_USE) == (True, True)

        desk.choose(Action.COMMANDS)

        assert len(desk.programs.daemons) == 1, "a greyed entry changes nothing"

        # The service is taken away some other way (`autogpt-shim
        # uninstall`). Its off is still held here, and is now the menu's.
        desk.service_starts_with, desk.service_stays, desk.service_found = None, False, False
        desk.tray.end()
        desk.tray = desk.again()
        desk.tray.begin()
        desk.settled()
        assert "--disable-shell" in desk.programs.daemon(2).command
        assert _switch(desk.view(), Action.COMMANDS) == (False, True)
    finally:
        desk.tray.end()


def test_a_service_that_cant_be_asked_about_at_a_later_try_still_holds_its_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The service could not be removed, and holds Commands off, greyed.
    At a later try (Start at login, in the menu) Task Scheduler can't be
    asked what the task is. What the service held was let go of before it
    was asked, so the entry could be chosen with the task still there:
    "can't be read" is not "gone"."""
    arguments = [*ARGUMENTS, "--config", _settings(tmp_path), "start", "--disable-shell"]
    desk = _a_desk_for(tmp_path, monkeypatch, arguments)
    desk.service_stays = True
    try:
        desk.begin()
        assert _switch(desk.view(), Action.COMMANDS) == (False, False)

        desk.service_starts_with = ValueError("Task Scheduler could not be asked")
        desk.shell.at_login = False
        desk.choose(Action.START_AT_LOGIN)

        assert _switch(desk.view(), Action.COMMANDS) == (False, False)

        # Asked again and gone: the switch is the menu's.
        desk.service_starts_with, desk.service_stays, desk.service_found = None, False, False
        desk.shell.at_login = False
        desk.choose(Action.START_AT_LOGIN)

        assert _switch(desk.view(), Action.COMMANDS) == (False, True)
    finally:
        desk.tray.end()


def test_a_service_is_not_removed_until_what_it_ran_without_is_written_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first try could not write it down, and the service stayed. The
    switch was off in the program by then, so a second try (Start at
    login, in the menu) found nothing new to carry over, took that for
    done, and removed the service: with nothing written, the next start
    had commands on. Written down is read from the file, and written
    again where the file doesn't say it."""
    arguments = [*ARGUMENTS, "--config", _settings(tmp_path), "start", "--disable-shell"]
    desk = _a_desk_for(tmp_path, monkeypatch, arguments)
    _the_stand_ins_run(desk, monkeypatch)
    write, refused = local_state.write_file, [True]

    def the_setting_cant_be_written(path: Path, data: bytes) -> None:
        if path.name == "tray.json" and refused[0]:
            raise PermissionError(13, "read-only", str(path))
        write(path, data)

    monkeypatch.setattr(local_state, "write_file", the_setting_cant_be_written)
    try:
        daemon = desk.begin()
        assert "--disable-shell" in daemon.command and desk.services_removed == 0
        assert _switch(desk.view(), Action.COMMANDS) == (False, False)

        # Tried again, and still not written: still not removed.
        desk.shell.at_login = False
        desk.choose(Action.START_AT_LOGIN)
        assert desk.services_removed == 0 and not (desk.where / "tray.json").exists()

        # The file can be written now: it is, and only then is the service
        # removed.
        refused[0] = False
        desk.shell.at_login = False
        desk.choose(Action.START_AT_LOGIN)

        assert json.loads((desk.where / "tray.json").read_bytes())["commands"] is False
        assert desk.services_removed == 1 and desk.service_starts_with is None
        assert _switch(desk.view(), Action.COMMANDS) == (False, True)
        assert "--disable-shell" in desk.again()._daemon_command()
    finally:
        desk.tray.end()


def test_a_switch_that_could_not_be_written_down_is_written_when_the_program_ends(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Turned off in the menu while the file could not be written: the
    person is told that it may be back on at the next start. It is tried
    once more as the program ends, when what kept the file from being
    written may be gone."""
    desk.begin()
    write, refused = local_state.write_file, [True]

    def the_setting_cant_be_written(path: Path, data: bytes) -> None:
        if path.name == "tray.json" and refused[0]:
            raise PermissionError(13, "read-only", str(path))
        write(path, data)

    monkeypatch.setattr(local_state, "write_file", the_setting_cant_be_written)
    desk.choose(Action.COMMANDS)
    assert len(desk.shell.told) == 1 and not (desk.where / "tray.json").exists()

    refused[0] = False
    desk.tray.end()

    assert json.loads((desk.where / "tray.json").read_bytes())["commands"] is False
    assert "--disable-shell" in desk.again()._daemon_command()


def test_a_service_found_from_the_menu_has_the_daemon_started_again_without_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Start at login, chosen in the menu, takes a service's place as the
    start does. The app's daemon runs already then, with commands: it is
    started again without them."""
    desk = _a_desk_for(tmp_path, monkeypatch, None)
    desk.service_found = False
    _the_stand_ins_run(desk, monkeypatch)
    try:
        first = desk.begin()
        assert first.command == [*packaged.shim_command(), *ARGUMENTS, "start"]
        desk.service_starts_with = [
            *ARGUMENTS,
            "--config",
            _settings(tmp_path),
            "start",
            "--disable-shell",
        ]
        desk.service_found = True
        # (The start looked for one too, and found none.)
        looked = desk.services_removed

        desk.choose(Action.START_AT_LOGIN)

        assert first.returncode == 0 and desk.services_removed == looked + 1
        assert desk.programs.daemon(2).command == [*first.command, "--disable-shell"]
        assert _switch(desk.view(), Action.COMMANDS) == (False, True)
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


def _switch(view: View, action: Action) -> tuple[bool | None, bool]:
    [entry] = [entry for entry in view.menu if entry.action is action]
    return entry.checked, entry.enabled


def test_a_connected_computer_starts_with_computer_use_and_commands_on(desk: _Desk) -> None:
    """Nothing chosen and nothing kept: the daemon is started with no
    option that turns either off, and both entries are ticked."""
    daemon = desk.begin()

    assert daemon.command == [*packaged.shim_command(), *ARGUMENTS, "start"]
    assert _switch(desk.view(), Action.COMPUTER_USE) == (True, True)
    assert _switch(desk.view(), Action.COMMANDS) == (True, True)
    assert not (desk.where / "tray.json").exists()


@pytest.mark.parametrize(("action", "option", "kept_as", "_named"), SWITCHES)
def test_a_switch_turns_off_and_on_again_with_no_question(
    desk: _Desk, action: Action, option: str, kept_as: str, _named: str
) -> None:
    """The daemon takes the setting when it starts, so it is started again
    without what was turned off, and with it when it is turned on again.
    Nothing is asked either way."""
    first = desk.begin()
    other = next(switch for switch, *_rest in SWITCHES if switch is not action)

    desk.choose(action)

    second = desk.programs.daemon(2)
    assert first.returncode == 0
    assert second.command == [*first.command, option]
    assert _switch(desk.view(), action) == (False, True)
    assert _switch(desk.view(), other) == (True, True), "only the one chosen"
    # It is kept: the program started afresh starts the daemon without it.
    assert json.loads((desk.where / "tray.json").read_bytes())[kept_as] is False
    assert desk.again()._daemon_command() == second.command

    desk.choose(action)

    assert desk.programs.daemon(3).command == first.command
    assert _switch(desk.view(), action) == (True, True)
    assert desk.again()._daemon_command() == first.command
    assert desk.shell.asked == [] and desk.shell.told == [] and desk.shell.dialogs == []


def test_both_switches_off_are_both_kept_and_both_reach_the_daemon(desk: _Desk) -> None:
    """The settings file is replaced whole: turning the second off must
    not lose the first."""
    first = desk.begin()

    desk.choose(Action.COMPUTER_USE)
    desk.choose(Action.COMMANDS)

    off = ["--disable-computer-use", "--disable-shell"]
    assert desk.programs.daemon(3).command == [*first.command, *off]
    assert json.loads((desk.where / "tray.json").read_bytes()) == {
        "computer_use": False,
        "commands": False,
    }
    assert desk.again()._daemon_command() == [*first.command, *off]

    desk.choose(Action.COMPUTER_USE)

    assert desk.programs.daemon(4).command == [*first.command, "--disable-shell"]
    assert desk.again()._daemon_command() == [*first.command, "--disable-shell"]


@pytest.mark.parametrize(
    ("kept", "off"),
    [
        # Nothing kept yet: a connected computer has both on.
        (None, []),
        (b"{}", []),
        # Something kept that can't be read may hold a no: both are off.
        (b"not json", ["--disable-computer-use", "--disable-shell"]),
        (b"[]", ["--disable-computer-use", "--disable-shell"]),
        (b"", ["--disable-computer-use", "--disable-shell"]),
        (b"\xff\xfe not text", ["--disable-computer-use", "--disable-shell"]),
        # What the program kept when computer use was off unless it was
        # turned on: a choice a person made in the menu, either way. It
        # says nothing of commands, which are on.
        (b'{"computer_use": true}', []),
        (b'{"computer_use": false}', ["--disable-computer-use"]),
        (b'{"commands": false}', ["--disable-shell"]),
        (
            b'{"computer_use": false, "commands": false}',
            ["--disable-computer-use", "--disable-shell"],
        ),
        # What is kept of one and is no plain yes or no may be a no.
        (b'{"computer_use": null, "commands": 0}', ["--disable-computer-use", "--disable-shell"]),
        (b'{"computer_use": "yes", "commands": true}', ["--disable-computer-use"]),
    ],
)
def test_what_was_kept_decides_what_the_daemon_is_started_without(
    desk: _Desk, kept: bytes | None, off: list[str]
) -> None:
    desk.where.mkdir(parents=True, exist_ok=True)
    if kept is not None:
        (desk.where / "tray.json").write_bytes(kept)

    command = desk.again()._daemon_command()

    assert command == [*packaged.shim_command(), *ARGUMENTS, "start", *off]


def _settings_that_cant_be_opened(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch, *, times: int
) -> list[float]:
    """Have the program's own settings refuse to be opened `times` times,
    as a file another program has open does on Windows, with no waiting
    between the tries. The waits that were asked for."""
    desk.where.mkdir(parents=True, exist_ok=True)
    (desk.where / "tray.json").write_bytes(b'{"computer_use": true, "commands": false}')
    read, left, waits = Path.read_bytes, [times], []

    def held(self: Path) -> bytes:
        if self.name == "tray.json" and left[0] > 0:
            left[0] -= 1
            raise PermissionError(13, "The process cannot access the file", str(self))
        return read(self)

    monkeypatch.setattr(Path, "read_bytes", held)
    monkeypatch.setattr(app.time, "sleep", waits.append)
    return waits


def test_settings_another_program_has_open_for_a_moment_are_read_at_the_next_try(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Taken for "nothing kept", a file that could not be opened that
    instant turned back on what a person had turned off."""
    # Undone before anything else runs: the waits are the whole program's.
    with monkeypatch.context() as held:
        waits = _settings_that_cant_be_opened(desk, held, times=app.SAVED_TRIES - 1)
        command = desk.again()._daemon_command()

    assert command == [*packaged.shim_command(), *ARGUMENTS, "start", "--disable-shell"]
    assert waits == [app.SAVED_PAUSE_SECONDS] * (app.SAVED_TRIES - 1)


def test_settings_that_cant_be_read_start_both_off_and_say_so(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """They are there, so a person may have turned one off, and they can't
    be read: both are off, the daemon is started without them, and the
    person is told, with where to turn one on. Not on, without a word:
    that is for a computer that has kept nothing."""
    desk.tray.end()
    with monkeypatch.context() as unreadable:
        _settings_that_cant_be_opened(desk, unreadable, times=10_000)
        with caplog.at_level(logging.WARNING, logger="autogpt_local_executor.tray.app"):
            desk.tray = desk.again()
    daemon = desk.begin()

    off = ["--disable-computer-use", "--disable-shell"]
    assert daemon.command == [*packaged.shim_command(), *ARGUMENTS, "start", *off]
    assert _switch(desk.view(), Action.COMPUTER_USE) == (False, True)
    assert _switch(desk.view(), Action.COMMANDS) == (False, True)
    assert desk.shell.told == [
        (
            "AutoGPT",
            "AutoGPT couldn't read its saved settings, so computer use and commands are off. "
            "To turn computer use or commands on, choose its icon, then Computer use or "
            "Commands.",
        )
    ]
    assert "The program's own settings can't be read" in caplog.text

    # Chosen in the menu, a switch is on, and what is kept is written anew.
    desk.choose(Action.COMMANDS)

    assert json.loads((desk.where / "tray.json").read_bytes()) == {
        "computer_use": False,
        "commands": True,
    }
    assert desk.again()._daemon_command() == [
        *packaged.shim_command(),
        *ARGUMENTS,
        "start",
        "--disable-computer-use",
    ]


def test_a_computer_that_has_kept_nothing_is_told_nothing(desk: _Desk) -> None:
    daemon = desk.begin()

    assert daemon.command == [*packaged.shim_command(), *ARGUMENTS, "start"]
    assert desk.shell.told == []


BOTH_ARE_OFF = (
    "AutoGPT couldn't read its saved settings, so computer use and commands are off. To "
    "turn computer use or commands on, choose its icon, then Computer use or Commands."
)


@pytest.mark.parametrize(
    ("fixed", "off", "told"),
    [
        # A setting that turns one on takes nothing back that is held off
        # here, and what can't be read is held off: both are off, and the
        # menu is where each is turned on.
        ({"commands_fixed": True}, ["--disable-computer-use", "--disable-shell"], BOTH_ARE_OFF),
        (
            {"computer_use_fixed": True, "commands_fixed": True},
            ["--disable-computer-use", "--disable-shell"],
            BOTH_ARE_OFF,
        ),
        # One that the settings turn off is off by them, and not the
        # menu's to turn on: the dialog sends nobody to its entry.
        (
            {"computer_use_fixed": False},
            ["--disable-computer-use", "--disable-shell"],
            "AutoGPT couldn't read its saved settings, so commands are off. To turn commands "
            "on, choose its icon, then Commands.",
        ),
        (
            {"computer_use_fixed": False, "commands_fixed": False},
            ["--disable-computer-use", "--disable-shell"],
            None,
        ),
    ],
)
def test_settings_that_cant_be_read_leave_nothing_on_whatever_the_computers_settings_say(
    desk: _Desk,
    monkeypatch: pytest.MonkeyPatch,
    fixed: dict[str, bool],
    off: list[str],
    told: str | None,
) -> None:
    desk.where.mkdir(parents=True, exist_ok=True)
    (desk.where / "tray.json").write_bytes(b"not what the program wrote")
    desk.tray.end()
    desk.tray = desk.again(**fixed)
    daemon = desk.begin()

    assert daemon.command == [*packaged.shim_command(), *ARGUMENTS, "start", *off]
    assert [text for _title, text in desk.shell.told] == ([told] if told else [])
    for action, _option, _kept_as, _named in SWITCHES:
        assert _switch(desk.view(), action)[0] is False


def test_the_first_start_says_what_is_off_in_its_own_dialog_and_in_no_second_one(
    desk: _Desk,
) -> None:
    desk.where.mkdir(parents=True, exist_ok=True)
    (desk.where / "tray.json").write_bytes(b"not what the program wrote")
    desk.shell.presses = model.NOT_NOW

    _first_start(desk)
    desk.settled()

    [asked] = desk.shell.dialogs
    assert "Computer use and commands are off. To turn computer use or commands on" in (asked.text)
    assert desk.shell.told == []


def test_the_options_the_daemon_is_started_with_are_ones_start_takes() -> None:
    """The command line's own parser reads them, as the settings they are."""
    from autogpt_local_executor import cli

    for _action, option, _kept_as, _named in SWITCHES:
        args = cli._build_parser().parse_args([*ARGUMENTS, "start", option])
        assert list(cli._switches_given(args).values()) == [False], option


def test_no_dialog_names_a_part_of_the_program() -> None:
    first = model.welcome(signed_in=False, starts_at_login=True)
    dialogs = [
        *(app.SETTING_NOT_SAVED.format(named) for _action, _option, _kept, named in SWITCHES),
        app.SIGN_IN_FAILED,
        app.SIGN_OUT_FAILED,
        app.START_AT_LOGIN_FAILED,
        local_state.WHY["setting"],
        first.heading,
        first.text,
        *first.buttons,
        model.welcome(signed_in=True, starts_at_login=True).text,
        model.UPDATE_TITLE,
        model.UPDATE_TEXT,
        model.UPDATE_UNSURE_TEXT,
        model.UPDATE_OTHER_TEXT,
        model.UPDATE_READY,
    ]
    parts = ("shim", "daemon", "executor", "cua-driver", "velopack")

    assert not [text for text in dialogs for part in parts if part in text.lower()]


@pytest.mark.parametrize(("action", "option", "_kept_as", "named"), SWITCHES)
def test_a_switch_goes_off_even_when_the_setting_cant_be_saved(
    desk: _Desk,
    monkeypatch: pytest.MonkeyPatch,
    action: Action,
    option: str,
    _kept_as: str,
    named: str,
) -> None:
    """The setting's file couldn't be written, and the daemon was left
    running with what was turned off: turned off, it has to be off now,
    and the person told that the setting may not have been kept."""
    desk.begin()
    assert option not in desk.programs.daemon(1).command

    write = local_state.write_file

    def the_setting_cant_be_written(path: Path, data: bytes) -> None:
        if path.name == "tray.json":
            raise PermissionError(13, "read-only", str(path))
        write(path, data)

    monkeypatch.setattr(local_state, "write_file", the_setting_cant_be_written)
    stopped_when_told: list[bool] = []
    tell = desk.shell.tell

    def told(title: str, text: str) -> None:
        stopped_when_told.append(desk.programs.daemon(1).returncode is not None)
        tell(title, text)

    desk.shell.tell = told  # type: ignore[method-assign]
    desk.choose(action)

    assert option in desk.programs.daemon(2).command
    assert desk.shell.told == [
        (
            "AutoGPT",
            f"The {named} setting couldn't be saved. It is as you set it now, and may be as "
            "it was before the next time AutoGPT starts.",
        )
    ]
    # The dialog waits for its button: the daemon that ran with it had
    # stopped before the dialog was shown, not when it was dismissed.
    assert stopped_when_told == [True]


@pytest.mark.parametrize(("action", "option", "kept_as", "_named"), SWITCHES)
def test_a_switch_the_computers_settings_turn_off_is_left_to_the_daemon(
    desk: _Desk, action: Action, option: str, kept_as: str, _named: str
) -> None:
    """The daemon reads the config file and the environment for itself.
    Off there is off, whatever the program had kept: nothing of that
    switch is handed to the daemon, the entry is greyed, and a choice
    that reached it all the same changes nothing."""
    desk.where.mkdir(parents=True, exist_ok=True)
    (desk.where / "tray.json").write_bytes(json.dumps({kept_as: True}).encode())
    desk.tray.end()
    fixed = "computer_use_fixed" if action is Action.COMPUTER_USE else "commands_fixed"
    desk.tray = desk.again(**{fixed: False})
    daemon = desk.begin()

    assert daemon.command == [*packaged.shim_command(), *ARGUMENTS, "start"]
    assert _switch(desk.view(), action) == (False, False)

    desk.choose(action)

    assert len(desk.programs.daemons) == 1 and daemon.returncode is None
    assert json.loads((desk.where / "tray.json").read_bytes()) == {kept_as: True}


@pytest.mark.parametrize(("action", "option", "kept_as", "_named"), SWITCHES)
def test_a_switch_the_computers_settings_turn_on_cant_be_turned_off_in_the_menu(
    desk: _Desk, action: Action, option: str, kept_as: str, _named: str
) -> None:
    """On in the config file or the environment, and on: the entry is
    ticked and greyed, as it was. It is changed where it was set."""
    desk.tray.end()
    fixed = "computer_use_fixed" if action is Action.COMPUTER_USE else "commands_fixed"
    desk.tray = desk.again(**{fixed: True})
    daemon = desk.begin()

    assert daemon.command == [*packaged.shim_command(), *ARGUMENTS, "start"]
    assert _switch(desk.view(), action) == (True, False)

    desk.choose(action)

    assert len(desk.programs.daemons) == 1 and daemon.returncode is None
    assert not (desk.where / "tray.json").exists()


@pytest.mark.parametrize(("action", "option", "kept_as", "_named"), SWITCHES)
def test_what_is_held_off_here_stays_off_where_the_computers_settings_turn_it_on(
    desk: _Desk, action: Action, option: str, kept_as: str, _named: str
) -> None:
    """A person turned commands off in the menu. A config file or a
    variable that turns them on, set since, left the daemon started with
    nothing said of commands, so they ran: the entry showed them ticked
    and greyed, and the person's off was gone without their choosing.

    Off held here is handed to the daemon whatever the settings say: the
    option outranks them. The entry is unticked, and is what turns it on:
    chosen, the switch is on, as the settings have it, and greyed."""
    desk.where.mkdir(parents=True, exist_ok=True)
    (desk.where / "tray.json").write_bytes(json.dumps({kept_as: False}).encode())
    desk.tray.end()
    fixed = "computer_use_fixed" if action is Action.COMPUTER_USE else "commands_fixed"
    desk.tray = desk.again(**{fixed: True})
    first = desk.begin()

    assert first.command == [*packaged.shim_command(), *ARGUMENTS, "start", option]
    assert _switch(desk.view(), action) == (False, True)

    desk.choose(action)

    assert desk.programs.daemon(2).command == [*packaged.shim_command(), *ARGUMENTS, "start"]
    assert _switch(desk.view(), action) == (True, False)
    assert json.loads((desk.where / "tray.json").read_bytes())[kept_as] is True


def test_a_choice_made_while_the_question_stood_is_the_one_that_counts(desk: _Desk) -> None:
    """The question has no window of the tray's to block: the menu still
    opens under it. What was chosen there is under way when it is answered."""
    installed = _with_updates(desk)
    daemon = desk.begin()
    says = _daemon_says(desk, busy=True)

    def answered_late(_title: str, _text: str) -> bool:
        desk.tray._doing = app.Doing.SIGNING_OUT
        return True

    desk.shell.confirm = answered_late  # type: ignore[method-assign]
    desk.tray.choose(Action.UPDATE)

    assert installed.handed_over == [] and daemon.returncode is None
    desk.tray._doing = None
    says.close("stopped")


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


# ── The first start after Setup ──────────────────────────────────────────────


def _no_sign_in(desk: _Desk) -> None:
    """The daemon's last word: this computer has no sign-in."""
    says = DaemonState(desk.where)
    says.close("signed_out")


def _first_start(desk: _Desk, **more: Any) -> None:
    desk.tray.end()
    desk.tray = desk.again(first_start=True, **more)
    _no_sign_in(desk)
    desk.tray.begin()
    _until(lambda: desk.shell.dialogs, "the first start's dialog is up")


def test_the_first_start_turns_start_at_login_on_and_says_so(desk: _Desk) -> None:
    """A person has just opened Setup, and Windows keeps a new icon out of
    sight: one dialog says that the program is here and where."""
    desk.shell.presses = model.NOT_NOW

    _first_start(desk)
    desk.settled()

    assert desk.shell.at_login is True
    (asked,) = desk.shell.dialogs
    assert asked == model.welcome(signed_in=False, starts_at_login=True)
    assert "by the clock" in asked.text and "now starts when you sign in" in asked.text
    assert asked.buttons == (model.SIGN_IN_NOW, model.NOT_NOW)
    # "Not now" closes it, and nothing more.
    assert desk.programs.ran("auth") == []
    # (Started by the thread that keeps it, a moment after the dialog.)
    desk.programs.daemon(1)
    assert len(desk.programs.daemons) == 1, "the daemon is started as at any start"


@pytest.mark.parametrize("how", ["the OS refuses", "the command is too long"])
def test_a_first_start_that_cant_start_at_login_says_so_in_its_dialog(
    desk: _Desk, how: str
) -> None:
    """The first start turns start at login on. Where that could not be,
    what it came to was dropped: the dialog said nothing of starting at
    login, and no other dialog did."""
    desk.shell.presses = model.NOT_NOW
    if how == "the OS refuses":
        desk.shell.at_login_refused = OSError(5, "Access is denied")
    else:
        desk.shell.cant_at_login = "The options are longer than Windows runs at login."

    _first_start(desk)
    desk.settled()

    assert not desk.shell.at_login
    (asked,) = desk.shell.dialogs
    assert asked == model.welcome(signed_in=False, starts_at_login=False, could_not=True)
    assert model.WELCOME_NOT_AT_LOGIN in asked.text
    assert "now starts when you sign in" not in asked.text
    # In the one dialog, and in no second one beside it.
    assert desk.shell.told == []


def test_sign_in_in_the_first_starts_dialog_is_the_menus_sign_in(desk: _Desk) -> None:
    desk.shell.presses = model.SIGN_IN_NOW

    _first_start(desk)

    _until(lambda: desk.programs.ran("auth"), "the sign-in was started")
    desk.settled()
    assert desk.programs.ran("auth")[0].command == [*packaged.shim_command(), *ARGUMENTS, "auth"]
    assert len(desk.programs.ran("auth")) == 1


def test_a_dialog_closed_by_its_corner_starts_nothing(desk: _Desk) -> None:
    desk.shell.presses = None

    _first_start(desk)
    desk.settled()

    assert desk.programs.ran("auth") == []


def test_later_starts_show_nothing(desk: _Desk) -> None:
    _no_sign_in(desk)

    desk.begin()
    desk.settled()

    assert desk.shell.dialogs == []
    assert desk.shell.at_login is False, "and start at login is as a person left it"


def test_the_menu_is_there_while_the_dialog_stands(desk: _Desk) -> None:
    """The dialog says where the icon is: a person goes and looks."""
    desk.shell.held.clear()

    _first_start(desk)
    desk.settled()

    try:
        assert desk.tray._doing is None
        said = json.loads((desk.own / "status.json").read_bytes())
        assert "dialog" not in said or said["dialog"]["buttons"] == ["Sign in", "Not now"]
        desk.tray.tick()
        said = json.loads((desk.own / "status.json").read_bytes())
        # What a check without a mouse reads the dialog by.
        assert said["dialog"] == {
            "heading": "AutoGPT is on this computer",
            "text": model.welcome(signed_in=False, starts_at_login=True).text,
            "buttons": ["Sign in", "Not now"],
        }
        desk.choose(Action.PAUSE)
        assert local_state.is_paused(desk.where)
    finally:
        desk.shell.held.set()
    _until(lambda: desk.tray._asking is None, "the dialog closed")
    desk.tray.tick()
    assert "dialog" not in json.loads((desk.own / "status.json").read_bytes())


def test_the_first_starts_dialog_says_what_is_on_for_this_computer(desk: _Desk) -> None:
    """What the dialog says AutoGPT can do is what the daemon this program
    starts will let it do: not computer use that this computer's settings
    turn off, nor commands a person turned off in the menu before. And it
    names the menu's entry only for the one the menu can change."""
    desk.where.mkdir(parents=True, exist_ok=True)
    (desk.where / "tray.json").write_bytes(b'{"commands": false}')
    desk.shell.presses = model.NOT_NOW

    _first_start(desk, computer_use_fixed=False)
    desk.settled()

    [asked] = desk.shell.dialogs
    assert asked == model.welcome(
        signed_in=False,
        starts_at_login=True,
        allowed=model.Allowed(computer_use=False, commands=False, computer_use_in_menu=False),
    )
    assert (
        "AutoGPT can work with files in the folders you choose on this computer. Computer "
        "use and commands are off. To turn commands on, choose its icon, then Commands."
    ) in asked.text


def test_a_computer_already_signed_in_is_not_asked_to_sign_in(desk: _Desk) -> None:
    desk.tray.end()
    desk.tray = desk.again(first_start=True)
    says = DaemonState(desk.where)
    says.set(CONNECTED, signed_in=True)
    says._put(says._payload())
    desk.shell.presses = model.OK

    desk.tray.begin()
    _until(lambda: desk.shell.dialogs, "the first start's dialog is up")
    desk.settled()

    assert desk.shell.dialogs == [model.welcome(signed_in=True, starts_at_login=True)]
    assert desk.programs.ran("auth") == []
    says.close("stopped")


def test_a_start_at_login_that_cant_be_set_is_not_claimed_and_stops_nothing(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(on: bool) -> None:
        raise PermissionError("the registry said no")

    desk.shell.set_start_at_login = refused  # type: ignore[method-assign]
    desk.shell.presses = model.NOT_NOW

    _first_start(desk)
    desk.settled()

    assert desk.shell.dialogs == [
        model.welcome(signed_in=False, starts_at_login=False, could_not=True)
    ]
    assert "now starts when you sign in" not in desk.shell.dialogs[0].text
    desk.programs.daemon(1)
    assert len(desk.programs.daemons) == 1
    # One dialog, not two: a person who just opened Setup didn't ask for
    # start at login, and is told in that one that it couldn't be had.
    assert desk.shell.told == []


def _ready_at_a_first_start(desk: _Desk) -> tuple[Any, Updates]:
    """The program as Setup installed it, with a newer version fetched
    already: Setup is from before the newest release."""
    installed = _with_updates(desk)
    keeps = desk.tray.updates
    assert keeps is not None
    return installed, keeps


def _no_daemon_is_kept(desk: _Desk) -> None:
    """Not signed in: the daemon ended for want of a sign-in, and none
    runs. Nothing is using this computer."""
    desk.programs.daemon(1).exit(77)
    _until(lambda: not desk.tray.keeper.keeping, "the daemon is no longer kept")
    desk.settled()


def test_an_update_waits_while_the_first_starts_dialog_is_up(desk: _Desk) -> None:
    """Somebody opened a Setup from before the newest release. Not signed
    in, so no daemon runs and nothing is using the computer: the newer
    version went in a moment after it was fetched, and the program ended
    with the dialog open. The program the updater starts is at no first
    start, so the dialog, with its Sign in, never came again."""
    installed, keeps = _ready_at_a_first_start(desk)
    desk.shell.held.clear()
    desk.shell.presses = model.NOT_NOW

    _first_start(desk, updates=keeps)
    _no_daemon_is_kept(desk)

    try:
        for _second in range(3):
            desk.tray.tick()
            desk.settled()
        assert installed.handed_over == [] and desk.shell.quits == 0
        facts = desk.tray.facts()
        assert facts.dialog_up and model.idle(facts) and not model.by_itself(facts)
        assert desk.view().menu[1].label == "An update is ready: install now"
    finally:
        desk.shell.held.set()

    # Answered, the version goes in as with nothing in the way.
    _until(lambda: not desk.tray.facts().dialog_up, "the dialog closed")
    desk.tray.tick()
    _until(lambda: installed.handed_over, "the update went in")
    assert desk.shell.dialogs == [model.welcome(signed_in=False, starts_at_login=True)]


def test_an_update_waits_from_a_first_start_on_until_its_dialog_was_answered(
    desk: _Desk,
) -> None:
    """The dialog waits a moment for the daemon's first word, to say
    whether this computer is signed in. A version that went in during
    that moment took the first start with it just the same."""
    installed, keeps = _ready_at_a_first_start(desk)
    desk.shell.presses = model.NOT_NOW
    desk.tray.end()
    desk.tray = desk.again(first_start=True, updates=keeps)

    desk.tray.begin()
    # Ended, having said nothing yet.
    _no_daemon_is_kept(desk)
    for _second in range(3):
        desk.tray.tick()
        desk.settled()

    assert desk.shell.dialogs == [], "the dialog is not up yet"
    assert installed.handed_over == [] and desk.shell.quits == 0
    assert model.idle(desk.tray.facts())

    _no_sign_in(desk)
    _until(lambda: desk.shell.dialogs, "the first start's dialog is up")
    _until(lambda: not desk.tray.facts().dialog_up, "the dialog closed")
    desk.tray.tick()
    _until(lambda: installed.handed_over, "the update went in")


def test_an_update_waits_while_a_question_of_the_programs_is_up(desk: _Desk) -> None:
    """Windows goes on ticking the program while its question stands, and
    nothing is under way yet: the answer has not been given.

    The question is the update's own, asked because a chat was using the
    computer. The chat ends while it stands: nothing is using the computer
    then, and the version must still not go in under the question."""
    installed = _with_updates(desk)
    desk.begin()
    says = _daemon_says(desk, busy=True)
    desk.shell.plain_held.clear()
    desk.shell.answer = False

    asking = threading.Thread(target=desk.tray.choose, args=(Action.UPDATE,), daemon=True)
    asking.start()
    _until(lambda: desk.shell.asked, "the question is up")
    try:
        # The chat's work ended, long enough ago to count for nothing.
        says.work_ended()
        says._fields["last_work_at"] = time.time() - 2 * model.HELD_SECONDS
        says._put(says._payload())
        assert model.idle(desk.tray.facts())
        for _second in range(3):
            desk.tray.tick()
        assert desk.tray._doing is None
        assert installed.handed_over == [] and desk.shell.quits == 0
        assert desk.programs.asked_if_idle == []
    finally:
        desk.shell.plain_held.set()
    asking.join(30)
    desk.settled()
    # Answered no: the version waits, and now goes in by itself.
    assert installed.handed_over == []

    desk.tray.tick()
    _until(lambda: installed.handed_over, "the update went in")
    says.close("stopped")


@pytest.mark.parametrize("dialog", ["the first start's", "a question", "a word"])
def test_every_dialog_of_the_programs_counts_as_a_person_at_this_computer(
    desk: _Desk, dialog: str
) -> None:
    """Whichever it is, for as long as it is up, and no longer."""
    if dialog == "the first start's":
        desk.shell.held.clear()
        _first_start(desk)
    elif dialog == "a question":
        # The one the menu still asks: an update chosen while a chat is
        # using the computer. (The switches ask nothing.)
        _with_updates(desk)
        desk.begin()
        says = _daemon_says(desk, busy=True)
        desk.shell.plain_held.clear()
        threading.Thread(target=desk.tray.choose, args=(Action.UPDATE,), daemon=True).start()
        _until(lambda: desk.shell.asked, f"{dialog} is up")
    else:
        _signed_out(desk)
        desk.shell.plain_held.clear()
        desk.programs.status["auth"] = 1
        threading.Thread(target=desk.tray.choose, args=(Action.SIGN_IN,), daemon=True).start()
        _until(lambda: desk.shell.told, f"{dialog} is up")

    assert desk.tray.facts().dialog_up is True

    desk.shell.answer = False
    desk.shell.held.set()
    desk.shell.plain_held.set()
    _until(lambda: not desk.tray.facts().dialog_up, "the dialog closed")
    desk.settled()
    assert desk.tray._dialogs_up == 0
    if dialog == "a question":
        says.close("stopped")


def test_each_kind_of_dialog_is_shown_in_one_place_which_counts_it() -> None:
    """A dialog shown from anywhere else would be one the program can end
    under: every kind goes through the one place that counts it."""
    tray = inspect.getsource(Tray)

    for kind in ("ask", "confirm", "tell"):
        assert tray.count(f"self.shell.{kind}(") == 1, kind
    for counted in ("_confirm", "_show"):
        shown = tray[tray.index(f"    def {counted}(") :]
        shown = shown[: shown.index("\n\n")]
        assert "with self._a_dialog():\n            " in shown, counted
    # The first start's is counted from the start that will show it.
    start = tray[tray.index("    def _start(") : tray.index("    def _welcome(")]
    assert start.index("self._count_dialogs(1)") < start.index("welcome.start()")
    welcome = tray[tray.index("    def _welcome(") : tray.index("    def _count_dialogs(")]
    assert "        finally:\n" in welcome and welcome.count("self._count_dialogs(-1)") == 1


# ── Updates ──────────────────────────────────────────────────────────────────


class _Install:
    """Stands in for Velopack: an install that has a version fetched, or is
    offered one at a look, and writes down what it was handed."""

    def __init__(self, desk: _Desk) -> None:
        self.desk = desk
        self.waiting: Fetched | None = None
        self.offers: Fetched | None = None
        self.refuses = False
        self.handed_over: list[tuple[str, list[str]]] = []
        # What had last happened each time it was asked what is fetched.
        self.asked_after: list[str | None] = []

    def version(self) -> str:
        return "0.12.1"

    def fetched(self) -> Fetched | None:
        order = self.desk.programs.order
        self.asked_after.append(order[-1] if order else None)
        return self.waiting

    def look(self) -> Fetched | None:
        return self.offers

    def put_in_place(self, fetched: Fetched, arguments: Any) -> None:
        self.desk.programs.order.append("handed to the updater")
        if self.refuses:
            raise RuntimeError("the updater is not where it should be")
        self.handed_over.append((fetched.version, list(arguments)))


def _with_updates(desk: _Desk, *, ready: str | None = "0.12.2", **more: Any) -> _Install:
    """The program as Setup installed it, with a version fetched."""
    install_ = _Install(desk)
    keeps = Updates(install_, looks=False, in_a_thread=lambda work: work(), **more)
    # Fetched, as Velopack says when it is asked, and known to the program.
    install_.waiting = keeps.ready = Fetched(ready) if ready else None
    desk.tray.end()
    desk.tray = desk.again(updates=keeps)
    return install_


def _daemon_says(desk: _Desk, phase: str = CONNECTED, **fields: Any) -> DaemonState:
    """What a daemon says of itself: the one the tray program keeps, where
    it keeps one that runs, and otherwise one that something else started
    (this process)."""
    running = [daemon for daemon in desk.programs.daemons if daemon.returncode is None]
    kept = running[-1] if desk.tray.keeper.keeping and running else None
    # As a daemon says it: on, but for what it was started without.
    command = kept.command if kept is not None else []
    says = DaemonState(
        desk.where,
        computer_use="--disable-computer-use" not in command,
        commands="--disable-shell" not in command,
    )
    if kept is not None:
        says._pid = kept.pid
        kept.says = says
    says.set(phase, signed_in=True)
    for name, value in fields.items():
        if name == "busy" and value:
            says.work_started()
        else:
            says._fields[name] = value
    says._put(says._payload())
    return says


def test_an_update_goes_in_once_nothing_is_using_the_computer(desk: _Desk) -> None:
    """The daemon is asked to stop if nothing is using the computer, and
    says for itself that nothing is. Then: hand over to the updater, end.
    The updater starts the program again, with its options."""
    installed = _with_updates(desk)
    daemon = desk.begin()
    says = _daemon_says(desk)

    desk.tray.tick()
    _until(lambda: desk.shell.quits, "the program ends for the updater")

    assert installed.handed_over == [("0.12.2", ARGUMENTS)]
    assert desk.programs.order[-2:] == [
        "the daemon stopped, with nothing using the computer",
        "handed to the updater",
    ]
    # Asked whether, and not told to: a stop is the daemon's to refuse.
    [asked] = desk.programs.asked_if_idle
    assert asked.quiet == model.HELD_SECONDS == 300
    assert "the daemon stopped" not in desk.programs.order and not daemon.terminated
    assert desk.shell.quits == 1
    # Nothing more is started while the program ends.
    desk.tray.tick()
    desk.tray.tick()
    assert len(installed.handed_over) == 1 and len(desk.programs.daemons) == 1
    says.close("stopped")


def test_an_update_waits_while_a_chat_is_using_the_computer(desk: _Desk) -> None:
    installed = _with_updates(desk)
    daemon = desk.begin()
    says = _daemon_says(desk, busy=True)

    for _second in range(3):
        desk.tray.tick()

    assert installed.handed_over == [] and daemon.returncode is None
    assert desk.programs.asked_if_idle == [], "what it wrote says it is in use: not asked yet"
    shown = desk.view()
    assert shown.icon is Icon.IN_USE
    assert shown.menu[1].label == "An update is ready: install now"

    # The chat's request ends, and it asks no more for a good while.
    says.work_ended()
    says._fields["last_work_at"] = time.time() - model.HELD_SECONDS
    says._put(says._payload())
    desk.tray.tick()
    _until(lambda: installed.handed_over, "the update went in")
    says.close("stopped")


def test_an_update_waits_while_a_chat_is_between_two_requests(desk: _Desk) -> None:
    installed = _with_updates(desk)
    desk.begin()
    says = _daemon_says(desk, last_work_at=time.time() - 30)

    desk.tray.tick()
    desk.settled()

    assert installed.handed_over == []
    says.close("stopped")


def _a_look_under_way(desk: _Desk) -> threading.Event:
    """Have the program be in the middle of a look for a newer version, as
    it is for the whole of a fetch: until the event that is returned is
    set."""
    keeps = desk.tray.updates
    assert keeps is not None
    begun, over = threading.Event(), threading.Event()

    def fetching() -> None:
        begun.set()
        over.wait(30)

    keeps._source.look = fetching  # type: ignore[method-assign,assignment]
    threading.Thread(target=keeps.look, daemon=True).start()
    assert begun.wait(30)
    return over


def _the_look_ends(desk: _Desk, over: threading.Event) -> None:
    keeps = desk.tray.updates
    assert keeps is not None
    over.set()
    _until(lambda: not keeps._looking.locked(), "the look is over")


def test_an_update_waits_for_a_look_that_is_under_way_and_the_daemon_is_not_asked(
    desk: _Desk, caplog: pytest.LogCaptureFixture
) -> None:
    """A look can take as long as a download. A daemon stopped for a
    version that then waited behind the look left this computer
    disconnected for all of it. So the look is asked about first, without
    waiting, and with one under way nothing is asked of the daemon: the
    version is put off, as after the daemon's own no."""
    now = [1000.0]
    installed = _with_updates(desk, clock=lambda: now[0])
    daemon = desk.begin()
    says = _daemon_says(desk)
    over = _a_look_under_way(desk)
    caplog.set_level("INFO")

    desk.tray.tick()
    desk.settled()

    assert desk.programs.asked_if_idle == [] and not (desk.where / "stop-if-idle").exists()
    assert daemon.returncode is None and desk.tray.keeper.keeping
    assert len(desk.programs.daemons) == 1
    assert installed.handed_over == [] and desk.shell.quits == 0
    assert installed.asked_after == [], "nothing was begun"
    assert "Version 0.12.2 waits: the app is looking for a newer one right now" in caplog.text
    assert desk.view().menu[1].label == "An update is ready: install now"
    # Not at every tick: about a minute on, as after a daemon's no.
    desk.tray.tick()
    desk.settled()
    assert caplog.text.count("is looking for a newer one right now") == 1

    _the_look_ends(desk, over)
    now[0] += updates.ASK_AGAIN_SECONDS - 1
    desk.tray.tick()
    desk.settled()
    assert installed.handed_over == [] and desk.programs.asked_if_idle == []
    now[0] += 1
    desk.tray.tick()
    _until(lambda: installed.handed_over, "the update went in")
    assert len(desk.programs.asked_if_idle) == 1
    says.close("stopped")


def test_an_update_chosen_in_the_menu_stops_nothing_while_a_look_is_under_way(
    desk: _Desk, caplog: pytest.LogCaptureFixture
) -> None:
    installed = _with_updates(desk)
    daemon = desk.begin()
    # In use, so that the program does not try by itself meanwhile.
    says = _daemon_says(desk, busy=True)
    over = _a_look_under_way(desk)
    caplog.set_level("INFO")

    desk.choose(Action.UPDATE)

    assert daemon.returncode is None and "the daemon stopped" not in desk.programs.order
    assert desk.tray.keeper.keeping and len(desk.programs.daemons) == 1
    assert installed.handed_over == [] and desk.shell.quits == 0
    assert "Version 0.12.2 waits: the app is looking for a newer one right now" in caplog.text
    assert desk.view().menu[1].label == "An update is ready: install now"
    # A person chose it: they are told why nothing came of it.
    assert desk.shell.told == [(model.NAME, app.UPDATE_AFTER_A_LOOK)]

    # With the look over, choosing it puts it in place.
    _the_look_ends(desk, over)
    desk.tray.choose(Action.UPDATE)
    _until(lambda: installed.handed_over, "the update went in")
    assert daemon.returncode == 0
    says.close("stopped")


def test_from_the_daemons_stop_to_the_hand_over_no_look_starts_and_velopack_is_asked_again(
    desk: _Desk,
) -> None:
    """A look that began after the daemon had stopped would have the
    version wait behind it, with this computer disconnected. And what is
    handed over is what is fetched once the daemon has stopped: a look
    that ended a moment before may have fetched a later version, and
    taken this one's package away."""
    looked: list[bool] = []

    def others() -> list[str]:
        # The daemon has stopped, and is waited for: a look comes due.
        keeps = desk.tray.updates
        assert keeps is not None
        keeps.look()
        return []

    installed = _with_updates(desk, others=others)
    installed.look = lambda: looked.append(True)  # type: ignore[method-assign,assignment,return-value]
    desk.begin()
    says = _daemon_says(desk)
    # Fetched by a look whose word the program has not taken in.
    installed.waiting = Fetched("0.12.3")

    desk.tray.tick()
    _until(lambda: desk.shell.quits, "the program ends for the updater")

    assert looked == []
    assert installed.asked_after == ["the daemon stopped, with nothing using the computer"]
    assert installed.handed_over == [("0.12.3", ARGUMENTS)]
    says.close("stopped")


def test_a_paused_computer_is_updated_and_is_still_paused(desk: _Desk) -> None:
    installed = _with_updates(desk)
    desk.begin()
    desk.choose(Action.PAUSE)
    _daemon_says(desk, local_state.PAUSED)

    desk.tray.tick()
    _until(lambda: installed.handed_over, "the update went in")

    assert local_state.is_paused(desk.where), "the pause is kept outside the program"
    # The paused daemon was asked like any other, and said nothing was using it.
    assert len(desk.programs.asked_if_idle) == 1


def test_a_daemon_that_has_said_nothing_yet_is_not_asked(desk: _Desk) -> None:
    """Still starting: it would not find the ask, and the app would wait
    out its time for an answer that can't come."""
    installed = _with_updates(desk)
    desk.begin()

    for _second in range(3):
        desk.tray.tick()
        desk.settled()

    assert desk.programs.asked_if_idle == [] and installed.handed_over == []
    says = _daemon_says(desk)
    desk.tray.tick()
    _until(lambda: installed.handed_over, "the update went in")
    says.close("stopped")


def test_a_signed_out_computer_is_updated(desk: _Desk) -> None:
    """Its daemon ended for want of a sign-in: there is none to ask, and
    nothing to cut off."""
    installed = _with_updates(desk)
    _no_sign_in(desk)
    desk.begin().exit(77)
    _until(lambda: not desk.tray.keeper.keeping, "the daemon is no longer kept")

    desk.tray.tick()

    _until(lambda: installed.handed_over, "the update went in")
    assert desk.programs.asked_if_idle == []


def _another_daemon(desk: _Desk, **fields: Any) -> DaemonState:
    """A daemon from a terminal has the connection, and the tray program's
    own stopped for it."""
    desk.begin().exit(78)
    _until(lambda: not desk.tray.keeper.keeping, "the program's own daemon stopped")
    return _daemon_says(desk, **fields)


def test_an_update_never_goes_in_by_itself_while_a_daemon_something_else_started_runs(
    desk: _Desk,
) -> None:
    """The updater ends every program that runs from the app's folder,
    which that daemon may be, and it is not the app's to stop unasked:
    not while it works, and not while it has nothing to do."""
    installed = _with_updates(desk)
    says = _another_daemon(desk, busy=True)

    desk.tray.tick()
    desk.settled()
    assert installed.handed_over == []

    says.work_ended()
    says._fields["last_work_at"] = None
    says._put(says._payload())
    for _second in range(3):
        desk.tray.tick()
        desk.settled()

    assert installed.handed_over == [] and desk.shell.quits == 0
    # Nothing was asked of it, either way.
    assert not (desk.where / "stop").exists() and not (desk.where / "stop-if-idle").exists()
    assert desk.view().menu[1].label == "An update is ready: install now"

    # Once that daemon has ended, the version goes in as with no daemon.
    says.close("stopped")
    desk.tray.tick()
    _until(lambda: installed.handed_over, "the update went in")
    assert len(desk.programs.daemons) == 1


def test_the_daemon_and_not_what_it_wrote_says_whether_the_computer_is_in_use(
    desk: _Desk,
) -> None:
    """What the daemon wrote is a moment old: a request can have begun
    since. Asked, the daemon says it is in use, and is left running, with
    its work. It is asked again later, and not at every tick."""
    now = [1000.0]
    installed = _with_updates(desk, clock=lambda: now[0])
    daemon = desk.begin()
    says = _daemon_says(desk)
    desk.programs.if_idle = "says no"

    desk.tray.tick()
    desk.settled()

    assert len(desk.programs.asked_if_idle) == 1
    assert installed.handed_over == [] and desk.shell.quits == 0
    assert daemon.returncode is None and not daemon.terminated
    assert desk.tray.keeper.keeping and len(desk.programs.daemons) == 1
    assert desk.view().menu[1].label == "An update is ready: install now"
    now[0] += updates.ASK_AGAIN_SECONDS - 1
    desk.tray.tick()
    desk.settled()
    assert len(desk.programs.asked_if_idle) == 1

    # Left alone since: asked again, it stops, and the version goes in.
    desk.programs.if_idle = "stops"
    now[0] += 1
    desk.tray.tick()
    _until(lambda: installed.handed_over, "the update went in")
    assert len(desk.programs.asked_if_idle) == 2
    says.close("stopped")


def test_a_daemon_that_gives_no_answer_is_left_running(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """One that hangs, or one from before there was such an ask. The ask
    is taken back: a daemon that came to it later would stop with nothing
    to take its place."""
    monkeypatch.setattr(local_state, "ANSWER_SECONDS", 0.05)
    installed = _with_updates(desk)
    daemon = desk.begin()
    says = _daemon_says(desk)
    desk.programs.if_idle = "never looks"

    desk.tray.tick()
    desk.settled()

    assert installed.handed_over == [] and desk.shell.quits == 0
    assert daemon.returncode is None and not daemon.terminated
    assert not (desk.where / "stop-if-idle").exists()
    assert "The daemon gave no answer when asked to stop if it is idle" in caplog.text
    says.close("stopped")


def _asked_with_no_word_in_the_time(desk: _Desk, monkeypatch: pytest.MonkeyPatch) -> None:
    """Have the program ask its daemon, the daemon take the ask and say
    nothing, and the program's wait for a word run out.

    Over by the program's own clock, which is moved on once the daemon
    has the ask and not before. With the time for an answer itself cut to
    a twentieth of a second, a daemon whose thread was held up for that
    long never took the ask: the program took it back unread, and the test
    failed before it came to what it is about."""
    moved_on = [0.0]
    clock = SimpleNamespace(
        time=lambda: time.time() + moved_on[0], monotonic=time.monotonic, sleep=time.sleep
    )
    monkeypatch.setattr(app, "time", clock)
    monkeypatch.setattr(app, "STOP_SECONDS", 0.05)
    desk.programs.if_idle = "says nothing"

    desk.tray.tick()
    _until(lambda: desk.programs.asked_if_idle, "the daemon took the ask")
    moved_on[0] = local_state.ANSWER_SECONDS + 60
    desk.settled()


def test_a_daemon_that_stops_after_the_program_stopped_waiting_is_started_again(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It took the ask and gave no word in the time: a no that couldn't be
    written, or a stop that takes long. If it then stops for that ask, by
    its own last word, it stopped for an update that didn't go in, and
    nothing has taken its place."""
    installed = _with_updates(desk)
    daemon = desk.begin()
    says = _daemon_says(desk)

    _asked_with_no_word_in_the_time(desk, monkeypatch)
    assert installed.handed_over == [] and daemon.returncode is None
    [ask] = desk.programs.asked_if_idle

    says.accept(ask)
    says.close("stopped")
    daemon.exit(supervise.IDLE_STOP)

    assert desk.programs.daemon(2).command == daemon.command
    assert desk.tray.keeper.keeping
    assert installed.handed_over == [], "a yes nobody waited for puts nothing in place"
    # A stop of the one started in its place is a stop: it stays stopped.
    desk.programs.daemon(2).exit(0)
    _until(lambda: not desk.tray.keeper.keeping, "the daemon is no longer kept")
    assert len(desk.programs.daemons) == 2


def test_a_daemon_that_ends_for_another_reason_after_the_wait_is_not_started_again(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Any clean end within two minutes of such an ask was taken for a
    late stop for it, and the daemon started again: one whose connection
    another copy had taken connected again, and took it back. Whether a
    daemon is started again after it ended for another reason is the
    supervisor's rule, as at any other time."""
    installed = _with_updates(desk)
    daemon = desk.begin()
    says = _daemon_says(desk)

    _asked_with_no_word_in_the_time(desk, monkeypatch)
    assert len(desk.programs.asked_if_idle) == 1 and daemon.returncode is None

    says.close("replaced")
    daemon.exit(0)

    _until(lambda: not desk.tray.keeper.keeping, "the daemon is no longer kept")
    assert len(desk.programs.daemons) == 1 and installed.handed_over == []


@pytest.mark.parametrize("how", ["is replaced", "is revoked", "is told to stop", "says nothing"])
def test_a_daemon_that_ends_for_another_reason_while_asked_has_not_said_the_computer_is_idle(
    desk: _Desk, how: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The daemon ended, cleanly, while it was asked to stop if nothing is
    using the computer: another copy took its connection, its sign-in was
    taken away, it was told to stop, or it ended with no last word at all.
    None of these is the daemon saying that nothing is using the computer.
    (Any clean end used to be taken for a yes, and the version handed
    over.) The update waits, and the ask does not stay behind."""
    caplog.set_level("INFO")
    installed = _with_updates(desk)
    daemon = desk.begin()
    says = _daemon_says(desk)
    desk.programs.if_idle = how if how.startswith("is re") else "never looks"

    desk.tray.tick()
    if how == "is told to stop":
        _until(lambda: (desk.where / "stop-if-idle").exists(), "the daemon was asked")
        local_state.ask_to_stop(desk.where, daemon.pid)
        _until(lambda: daemon.returncode == 0, "the daemon stopped as it was told")
        says.close("stopped")
    elif how == "says nothing":
        # Ended as cleanly, and its last word was never written.
        _until(lambda: (desk.where / "stop-if-idle").exists(), "the daemon was asked")
        daemon.exit(0)
    desk.settled()

    assert daemon.returncode == 0 and not daemon.terminated
    assert installed.handed_over == [] and desk.shell.quits == 0
    assert "handed to the updater" not in desk.programs.order
    assert not (desk.where / "stop-if-idle").exists(), "the ask outlived the wait for it"
    assert "ended while it was asked to stop if it is idle, and not for that" in caplog.text
    assert "Version 0.12.2 waits" in caplog.text
    # Whether it is started again is the supervisor's rule for that end: not after a stop.
    assert not desk.tray.keeper.keeping and len(desk.programs.daemons) == 1
    assert desk.view().menu[1].label == "An update is ready: install now"


def test_a_yes_to_another_ask_is_no_yes_to_this_one(desk: _Desk) -> None:
    """The daemon's last word names the ask it stopped for. A stop for one
    that was asked earlier, whose asker has stopped waiting, puts nothing
    in place: the daemon is started again, as after any such late stop."""
    installed = _with_updates(desk)
    daemon = desk.begin()
    _daemon_says(desk)
    desk.programs.if_idle = "stops for another ask"

    desk.tray.tick()
    second = desk.programs.daemon(2)
    desk.settled()

    assert daemon.returncode == supervise.IDLE_STOP
    assert installed.handed_over == [] and desk.shell.quits == 0
    assert second.returncode is None and desk.tray.keeper.keeping
    assert not (desk.where / "stop-if-idle").exists()


def test_a_yes_whose_last_word_could_not_be_written_is_still_the_daemons_yes(
    desk: _Desk,
) -> None:
    """The daemon's yes was in its last word alone. In a home folder that
    stalls, or on a full disk, that word is not written: the daemon had
    decided that nothing was using the computer and stopped, the program
    took its end for none of its asking, the update did not go in, and
    nothing started the daemon again. The computer stayed disconnected
    until a person came by. What the daemon ends with says yes as well."""
    installed = _with_updates(desk)
    daemon = desk.begin()
    _daemon_says(desk)
    desk.programs.if_idle = "stops and can't say so"

    desk.tray.tick()
    desk.settled()

    assert daemon.returncode == supervise.IDLE_STOP
    assert local_state.stopped_for(desk.where, daemon.pid) is None, "no last word"
    assert installed.handed_over == [("0.12.2", ARGUMENTS)]
    assert len(desk.programs.daemons) == 1


def test_a_yes_nobody_waits_for_starts_the_daemon_again_with_or_without_its_last_word(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other side of the same end: the program gave up on the ask, and
    the daemon then stops for it. With no last word either, it is still a
    daemon that stopped for an update that didn't go in."""
    installed = _with_updates(desk)
    daemon = desk.begin()
    _daemon_says(desk)

    _asked_with_no_word_in_the_time(desk, monkeypatch)
    assert installed.handed_over == [] and daemon.returncode is None

    daemon.exit(supervise.IDLE_STOP)

    assert desk.programs.daemon(2).command == daemon.command
    assert desk.tray.keeper.keeping and installed.handed_over == []


@pytest.mark.parametrize("answer", ["stops", "says no", "says nothing", "never looks"])
def test_an_ask_is_gone_from_the_folder_however_the_wait_for_it_ended(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    """Yes, no, taken with no word, never come to: the program takes its
    ask back when it stops waiting, if it is still there."""
    monkeypatch.setattr(local_state, "ANSWER_SECONDS", 0.05)
    monkeypatch.setattr(app, "STOP_SECONDS", 0.05)
    installed = _with_updates(desk)
    desk.begin()
    says = _daemon_says(desk)
    desk.programs.if_idle = answer

    desk.tray.tick()
    desk.settled()

    assert not (desk.where / "stop-if-idle").exists()
    assert bool(installed.handed_over) is (answer == "stops")
    assert desk.tray.keeper._waited is None
    says.close("stopped")


def test_an_ask_another_asker_put_in_its_place_is_not_taken_back(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its own, and no other: the file is one for the folder."""
    monkeypatch.setattr(local_state, "ANSWER_SECONDS", 0.05)
    monkeypatch.setattr(app, "STOP_SECONDS", 0.05)
    _with_updates(desk)
    daemon = desk.begin()
    says = _daemon_says(desk)
    desk.programs.if_idle = "never looks"
    wrote = local_state.ask_to_stop_if_idle
    others: list[local_state.IdleStop] = []

    def and_then_another(*given: Any, **more: Any) -> local_state.IdleStop:
        mine = wrote(*given, **more)
        others.append(wrote(desk.where, daemon.pid, says.run, 0.0))
        return mine

    monkeypatch.setattr(local_state, "ask_to_stop_if_idle", and_then_another)

    desk.tray.tick()
    desk.settled()

    [other] = others
    assert json.loads((desk.where / "stop-if-idle").read_bytes())["id"] == other.id
    says.close("stopped")


def test_a_program_that_quits_while_it_waits_for_an_answer_takes_its_ask_with_it(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The thread that waits is not waited for when the program ends, so
    the stop itself takes the ask back: a daemon that came to it later
    would stop for a program that is gone."""
    installed = _with_updates(desk)
    daemon = desk.begin()
    says = _daemon_says(desk)
    desk.programs.if_idle = "never looks"
    held = threading.Event()
    waits = app.Keeper._wait_for_an_answer

    def never_returns_in_time(keeper: app.Keeper, *given: Any) -> None:
        # As a thread the program's end overtakes: it gets no further.
        held.wait(30)
        waits(keeper, *given)

    monkeypatch.setattr(app.Keeper, "_wait_for_an_answer", never_returns_in_time)
    desk.tray.tick()
    _until(lambda: (desk.where / "stop-if-idle").exists(), "the daemon was asked")

    try:
        desk.tray.end()

        assert not (desk.where / "stop-if-idle").exists(), "the ask outlived the program"
        assert daemon.returncode == 0 and installed.handed_over == []
    finally:
        held.set()
    desk.settled()
    assert installed.handed_over == [] and desk.shell.quits == 0
    says.close("stopped")


def test_only_a_daemon_that_has_said_which_run_it_is_is_asked(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ask names the daemon's process and the name it gave this run of
    itself. Before the daemon has said that, or with a state in the folder
    that another process wrote, there is nobody to name: nothing is
    written, and the update waits."""
    installed = _with_updates(desk)
    daemon = desk.begin()
    asked: list[Any] = []
    wrote = local_state.ask_to_stop_if_idle
    monkeypatch.setattr(
        local_state,
        "ask_to_stop_if_idle",
        lambda *given, **more: asked.append(given) or wrote(*given, **more),
    )

    assert desk.tray.keeper.stop_if_idle(300.0) is False, "no state yet"
    another = DaemonState(desk.where)
    another.set(CONNECTED, signed_in=True)
    another._put(another._payload())
    assert desk.tray.keeper.stop_if_idle(300.0) is False, "another process's state"
    assert asked == [] and not (desk.where / "stop-if-idle").exists()
    assert daemon.returncode is None and installed.handed_over == []

    says = _daemon_says(desk)
    assert desk.tray.keeper.stop_if_idle(300.0) is True
    assert asked == [(desk.where, daemon.pid, says.run, 300.0)]


def test_a_daemon_that_ended_just_before_it_was_asked_has_not_said_yes(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The program saw that it keeps a daemon, and the daemon ended for a
    reason of its own before it could be asked: another copy took its
    connection, say, which a chat may be using. None to ask was taken for
    a yes, and the version went in at once, with the look for a connection
    the program didn't start left out too. The version waits, and what
    there is then is looked at afresh."""
    installed = _with_updates(desk)
    daemon = desk.begin()
    says = _daemon_says(desk)
    ask_it = desk.tray.keeper.stop_if_idle

    def ended_first(quiet: float) -> bool:
        daemon.exit(0)
        _until(lambda: not desk.tray.keeper.keeping, "the daemon is kept no more")
        return ask_it(quiet)

    monkeypatch.setattr(desk.tray.keeper, "stop_if_idle", ended_first)
    desk.tray.tick()
    desk.settled()

    assert installed.handed_over == [] and desk.programs.asked_if_idle == []
    assert not desk.shell.quits and not desk.tray.updates.due(True), "put off"
    says.close("stopped")


def test_no_version_goes_in_by_itself_over_what_began_while_the_tray_looked(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tray reads what is under way and then decides. The first
    start's sign-in begins on its dialog's thread, and can begin between
    the two: the version then went in under the sign-in, and whichever of
    the two ended first said that nothing was under way."""
    installed = _with_updates(desk)
    desk.begin()
    says = _daemon_says(desk)
    due = desk.tray.updates.due

    def began_meanwhile(idle: bool) -> bool:
        desk.tray._doing = app.Doing.SIGNING_IN
        return due(idle)

    monkeypatch.setattr(desk.tray.updates, "due", began_meanwhile)
    desk.tray.tick()

    assert desk.tray._doing is app.Doing.SIGNING_IN
    assert installed.handed_over == [] and desk.programs.asked_if_idle == []
    desk.tray._doing = None
    says.close("stopped")


def _the_other_stops_when_asked(
    desk: _Desk, says: DaemonState, monkeypatch: pytest.MonkeyPatch, *, obeys: bool = True
) -> threading.Event:
    """Have the daemon that something else started (it says it is this
    process) end when a stop is asked of it, as far as the tray program
    can tell."""
    gone = threading.Event()
    monkeypatch.setattr(local_state, "process_runs", lambda pid: pid > 0 and not gone.is_set())

    def daemon() -> None:
        while not local_state.stop_asked(desk.where, os.getpid()):
            time.sleep(0.005)
        desk.programs.order.append("the other daemon was asked to stop")
        if obeys:
            says.close("stopped")
            gone.set()

    threading.Thread(target=daemon, daemon=True).start()
    return gone


def test_choosing_the_update_stops_a_daemon_something_else_started_only_after_asking(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In words that say the connection that is running will be stopped,
    whether or not a chat is using it."""
    installed = _with_updates(desk)
    says = _another_daemon(desk)
    _the_other_stops_when_asked(desk, says, monkeypatch)
    desk.shell.answer = False

    desk.choose(Action.UPDATE)

    assert desk.shell.asked == [(model.UPDATE_TITLE, model.UPDATE_OTHER_TEXT)]
    assert "stops that connection" in model.UPDATE_OTHER_TEXT
    assert installed.handed_over == [] and "handed to the updater" not in desk.programs.order
    assert not (desk.where / "stop").exists()

    desk.shell.answer = True
    desk.tray.choose(Action.UPDATE)
    _until(lambda: installed.handed_over, "the update went in")

    # Asked to stop, and waited for, before anything is handed over.
    assert desk.programs.order[-2:] == [
        "the other daemon was asked to stop",
        "handed to the updater",
    ]
    assert len(desk.programs.daemons) == 1, "the updater starts the program, and it its daemon"


def test_a_daemon_something_else_started_that_doesnt_stop_holds_the_update(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(app, "STOP_SECONDS", 0.05)
    installed = _with_updates(desk)
    says = _another_daemon(desk)
    _the_other_stops_when_asked(desk, says, monkeypatch, obeys=False)

    desk.choose(Action.UPDATE)

    assert desk.programs.order[-1] == "the other daemon was asked to stop"
    assert installed.handed_over == [] and desk.shell.quits == 0
    assert "version 0.12.2 is not put in place" in caplog.text
    assert desk.shell.told == [(model.NAME, app.UPDATE_OTHER_STAYS)]
    says.close("stopped")


def test_a_daemon_nobody_was_asked_about_is_not_stopped_for_an_update(desk: _Desk) -> None:
    """One that came up between the question and the update, say: the
    question that was asked said nothing of stopping it."""
    installed = _with_updates(desk)
    says = _another_daemon(desk)

    desk.tray._update(False)

    assert installed.handed_over == [] and not (desk.where / "stop").exists()
    says.close("stopped")


def test_an_update_is_not_handed_over_while_another_program_of_the_app_still_runs(
    desk: _Desk, caplog: pytest.LogCaptureFixture
) -> None:
    """The updater ends every program it finds in the app's folder,
    whatever that program is doing. The daemon, stopped for the update, is
    started again."""
    now = [1000.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    installed = _with_updates(
        desk,
        clock=lambda: now[0],
        sleep=sleep,
        others=lambda: ["autogpt-shim.exe (process 4242)"],
    )
    desk.begin()
    says = _daemon_says(desk)

    desk.tray.tick()
    second = desk.programs.daemon(2)
    desk.settled()

    assert installed.handed_over == [] and desk.shell.quits == 0
    assert "handed to the updater" not in desk.programs.order
    assert second.returncode is None and desk.tray.keeper.keeping
    assert "still running from the app's folder: autogpt-shim.exe (process 4242)" in caplog.text
    says.close("stopped")


def test_choosing_the_update_puts_it_in_place_at_once(desk: _Desk) -> None:
    installed = _with_updates(desk)
    _no_sign_in(desk)
    desk.tray.begin()
    desk.settled()
    # As a daemon with no sign-in ends: with a code that is not started again.
    desk.programs.daemon(1).exit(78)
    _until(lambda: not desk.tray.keeper.keeping, "no daemon is kept")

    desk.tray.choose(Action.UPDATE)

    _until(lambda: installed.handed_over, "the update went in")
    assert desk.shell.asked == [], "nothing is using the computer: no question"


def test_choosing_the_update_asks_first_while_a_chat_is_using_the_computer(desk: _Desk) -> None:
    installed = _with_updates(desk)
    daemon = desk.begin()
    says = _daemon_says(desk, busy=True)
    desk.shell.answer = False

    desk.choose(Action.UPDATE)

    assert desk.shell.asked == [(model.UPDATE_TITLE, model.UPDATE_TEXT)]
    assert installed.handed_over == [] and daemon.returncode is None

    desk.shell.answer = True
    desk.tray.choose(Action.UPDATE)
    _until(lambda: installed.handed_over, "the update went in")
    assert daemon.returncode == 0
    says.close("stopped")


def _begun(desk: _Desk) -> _Process:
    """Start the program, to where its daemon runs as far as the keeper
    has it: `begin` goes by the stand-in's own list, which has the process
    a moment before the keeper does, and a test of what the program does
    with a daemon that runs would otherwise find none."""
    daemon = desk.begin()
    _until(lambda: desk.tray.keeper.runs, "the keeper has its daemon")
    return daemon


def test_an_update_chosen_while_nothing_is_using_the_computer_asks_the_daemon_and_nobody_else(
    desk: _Desk,
) -> None:
    """Nobody is asked where nothing was using the computer when the
    update was chosen. That is by what the daemon had written, a moment
    before: the daemon says for itself whether it is still so, and stops
    only if it is."""
    installed = _with_updates(desk)
    daemon = _begun(desk)
    says = _daemon_says(desk)

    desk.tray.choose(Action.UPDATE)
    _until(lambda: installed.handed_over, "the update went in")

    assert desk.shell.asked == []
    [asked] = desk.programs.asked_if_idle
    assert asked.quiet == model.HELD_SECONDS
    assert desk.programs.order[-2:] == [
        "the daemon stopped, with nothing using the computer",
        "handed to the updater",
    ]
    assert not daemon.terminated and "the daemon stopped" not in desk.programs.order
    says.close("stopped")


def test_work_that_began_after_the_update_was_chosen_is_asked_about_first(desk: _Desk) -> None:
    """A chat's request that began between the menu's look and the stop
    was cut off, and nobody had been asked: the question is only put
    where a chat was using the computer when the update was chosen. The
    daemon says no, and the person is asked then."""
    installed = _with_updates(desk)
    daemon = _begun(desk)
    says = _daemon_says(desk)
    desk.programs.if_idle = "says no"
    desk.shell.answer = False

    desk.choose(Action.UPDATE)

    # In the words for not knowing: the app was not told that a chat is.
    assert desk.shell.asked == [(model.UPDATE_TITLE, model.UPDATE_UNSURE_TEXT)]
    assert "A chat may be using this computer." in model.UPDATE_UNSURE_TEXT
    assert len(desk.programs.asked_if_idle) == 1
    assert installed.handed_over == [] and daemon.returncode is None
    assert desk.tray.updates.ready is not None, "still there to choose"

    # And on a yes, it goes in as any update a person agreed to.
    desk.shell.answer = True
    desk.tray.choose(Action.UPDATE)
    _until(lambda: installed.handed_over, "the update went in")
    assert len(desk.shell.asked) == 2 and daemon.returncode == 0
    assert "the daemon stopped" in desk.programs.order
    says.close("stopped")


@pytest.mark.parametrize("phase", [local_state.CONNECTING, local_state.PAUSED])
def test_a_daemon_with_no_connection_says_so_for_itself_before_a_chosen_update(
    desk: _Desk, phase: str
) -> None:
    """A daemon that is paused or connecting has nothing under way, and
    says yes when it is asked: nobody is asked anything. But it is asked.
    What it wrote of itself is a moment old, and one that is connecting
    again can have taken a chat's request since: where it says no, the
    person is asked, as for any other."""
    installed = _with_updates(desk)
    _begun(desk)
    says = _daemon_says(desk, phase)

    desk.tray.choose(Action.UPDATE)

    _until(lambda: installed.handed_over, "the update went in")
    assert desk.shell.asked == [] and len(desk.programs.asked_if_idle) == 1
    says.close("stopped")


@pytest.mark.parametrize("word", ["none", "one that has gone stale", "that it is connecting"])
def test_a_daemon_that_runs_and_does_not_say_yes_is_not_stopped_with_nobody_asked(
    desk: _Desk, word: str
) -> None:
    """Its state could not be read, or stopped being written under a
    daemon that is still at work (a home folder that stalls), or says
    that it is connecting: it was taken for one with no connection, and
    stopped under a chat's request."""
    installed = _with_updates(desk)
    daemon = _begun(desk)
    if word == "that it is connecting":
        _daemon_says(desk, local_state.CONNECTING)
    elif word != "none":
        says = _daemon_says(desk)
        written = json.loads(says._payload())
        says._put(json.dumps({**written, "written_at": time.time() - 3600}).encode("utf-8"))
        stale = local_state.read(desk.where)
        assert stale is not None and not stale.live
    # It does not say that nothing is using the computer.
    desk.programs.if_idle = "says no"
    desk.shell.answer = False

    desk.choose(Action.UPDATE)

    assert desk.shell.asked == [(model.UPDATE_TITLE, model.UPDATE_UNSURE_TEXT)]
    assert installed.handed_over == [] and daemon.returncode is None


def test_between_two_runs_of_its_daemon_there_is_none_to_ask_and_nothing_to_cut_off(
    desk: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    _begun(desk)
    monkeypatch.setattr(desk.tray.keeper, "stop_if_idle", lambda _quiet: False)
    assert desk.tray.keeper.runs and not desk.tray._stops_unasked()

    monkeypatch.setattr(app.Keeper, "runs", property(lambda _keeper: False))

    assert desk.tray._stops_unasked()


def test_nothing_is_begun_once_the_program_is_handed_to_the_updater(desk: _Desk) -> None:
    """The program's window is asked to close, and is not closed yet: a
    pause chosen in that moment was kept, for the program the updater
    starts to find."""
    installed = _with_updates(desk)
    _begun(desk)
    says = _daemon_says(desk)
    desk.tray.choose(Action.UPDATE)
    _until(lambda: installed.handed_over, "the update went in")
    desk.settled()

    desk.tray.choose(Action.PAUSE)
    desk.tray.choose(Action.SIGN_OUT)

    assert desk.tray._doing is None and not local_state.is_paused(desk.where)
    assert desk.programs.ran("revoke") == []
    says.close("stopped")


def test_a_version_the_updater_did_not_take_leaves_the_menu_as_it_was(desk: _Desk) -> None:
    installed = _with_updates(desk)
    installed.refuses = True
    _begun(desk)
    says = _daemon_says(desk)
    desk.choose(Action.UPDATE)
    assert installed.handed_over == [] and not desk.tray._leaving
    # And the person, who chose it, is told that it did not go in: the
    # menu would only go back to offering it.
    assert desk.shell.told == [(model.NAME, app.UPDATE_NOT_INSTALLED)]

    desk.choose(Action.PAUSE)

    assert local_state.is_paused(desk.where)
    says.close("stopped")


def test_what_is_said_of_an_update_that_did_not_go_in_is_in_a_persons_words() -> None:
    """This computer, AutoGPT, the connection: and none of the names the
    program has for its own parts."""
    parts = ("shim", "daemon", "executor", "cua-driver", "websocket", "token", "velopack", "setup")
    for said in (app.UPDATE_AFTER_A_LOOK, app.UPDATE_OTHER_STAYS, app.UPDATE_NOT_INSTALLED):
        assert not [part for part in parts if part in said.lower()], said
        assert "update" in said and said.endswith(".")
    # What the last one points to is what the menu calls it.
    assert "Open logs" in app.UPDATE_NOT_INSTALLED
    assert "Open logs" in [entry.label for entry in _a_menu()]


def _a_menu() -> list[Any]:
    from autogpt_local_executor.tray.model import Facts

    facts = Facts(
        state=None,
        now=0.0,
        keeping=False,
        paused=False,
        signed_in=None,
        computer_use=True,
        start_at_login=None,
        doing=None,
        update=None,
        dialog_up=False,
    )
    return list(model.view(facts).menu)


def test_the_code_that_starts_the_daemon_again_is_none_that_stops_it() -> None:
    """The keeper answers a daemon that stopped for an update nobody
    waits with by this code, and the supervisor starts a daemon again
    for any code that is not one of its stop codes."""
    assert app.START_AGAIN not in supervise.STOP_CODES
    assert supervise.IDLE_STOP not in supervise.STOP_CODES


def test_an_update_the_updater_doesnt_take_leaves_the_computer_connected(
    desk: _Desk, caplog: pytest.LogCaptureFixture
) -> None:
    """Quiet for the person: no dialog, the daemon started again, and the
    program goes on as the version it is."""
    installed = _with_updates(desk)
    installed.refuses = True
    desk.begin()
    says = _daemon_says(desk)

    desk.tray.tick()
    second = desk.programs.daemon(2)
    desk.settled()

    assert installed.handed_over == [] and desk.shell.quits == 0
    assert desk.shell.told == [] and desk.shell.dialogs == []
    assert second.returncode is None and desk.tray.keeper.keeping
    assert "Version 0.12.2 could not be put in place" in caplog.text
    # Not tried again at the next tick, and still offered in the menu.
    desk.tray.tick()
    desk.settled()
    assert len(desk.programs.daemons) == 2
    assert desk.view().menu[1].label == "An update is ready: install now"
    says.close("stopped")


def test_a_program_setup_didnt_install_has_no_update_entry_and_never_looks(desk: _Desk) -> None:
    desk.begin()
    says = _daemon_says(desk)

    shown = desk.view()

    assert desk.tray.updates is None
    assert Action.UPDATE not in [entry.action for entry in shown.menu]
    assert "version" not in json.loads((desk.own / "status.json").read_bytes())
    says.close("stopped")


def test_the_program_says_which_version_it_is_and_looks_when_one_is_due(desk: _Desk) -> None:
    installed = _with_updates(desk, ready=None)
    now = [0.0]
    looked: list[bool] = []
    installed.look = lambda: looked.append(True)  # type: ignore[method-assign,assignment,return-value]
    desk.tray.end()
    desk.tray = desk.again(
        updates=Updates(installed, clock=lambda: now[0], in_a_thread=lambda work: work())
    )
    desk.begin()

    desk.tray.tick()
    assert looked == []
    now[0] += updates.FIRST_LOOK_SECONDS
    desk.tray.tick()

    assert looked == [True]
    assert json.loads((desk.own / "status.json").read_bytes())["version"] == "0.12.1"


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


@pytest.mark.parametrize(
    ("setting", "action", "other"),
    [
        ("ENABLE_COMPUTER_USE", Action.COMPUTER_USE, Action.COMMANDS),
        ("ENABLE_SHELL", Action.COMMANDS, Action.COMPUTER_USE),
    ],
)
@pytest.mark.parametrize("fixed_to", [True, False], ids=["fixed on", "fixed off"])
@pytest.mark.parametrize("where", ["the environment", "the config file"])
def test_what_the_computers_settings_fix_is_not_the_menus_to_change(
    program: _Desk,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
    action: Action,
    other: Action,
    fixed_to: bool,
    where: str,
) -> None:
    """The daemon reads the config file and the environment for itself, so
    it runs as they say whatever option the program starts it with. The
    entry shows what they say, on or off, and can't be chosen; the other
    switch, which they don't name, stays the menu's."""
    arguments = list(ARGUMENTS)
    word = "true" if fixed_to else "false"
    if where == "the environment":
        monkeypatch.setenv(f"AUTOGPT_SHIM_{setting}", word)
    else:
        settings = tmp_path / "settings.toml"
        settings.write_text(f"{setting.lower()} = {word}\n", encoding="utf-8")
        arguments += ["--config", str(settings)]
    seen: list[View] = []
    started_with: list[list[str]] = []

    def run(tick: Callable[[], None], chosen: Callable[[Action], None]) -> None:
        started_with.append(program.programs.daemon(1).command)
        program.settled()
        seen.append(program.view())

    program.shell.run = run  # type: ignore[method-assign]

    assert app.main(arguments) == 0

    assert _switch(seen[0], action) == (fixed_to, False)
    assert _switch(seen[0], other) == (True, True)
    # Nothing of either switch is handed to the daemon, which reads its own.
    assert not [word for word in started_with[0] if word.startswith(("--enable-", "--disable-"))]


def test_with_nothing_set_both_switches_are_the_menus(program: _Desk) -> None:
    seen: list[View] = []

    def run(tick: Callable[[], None], chosen: Callable[[Action], None]) -> None:
        program.programs.daemon(1)
        program.settled()
        seen.append(program.view())

    program.shell.run = run  # type: ignore[method-assign]

    assert app.main(ARGUMENTS) == 0

    assert _switch(seen[0], Action.COMPUTER_USE) == (True, True)
    assert _switch(seen[0], Action.COMMANDS) == (True, True)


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


# ── What is logged before the program has its log ────────────────────────────


def _said_on_the_way_to_the_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Have Windows refuse each folder the program's lock needs made for
    the account by name, as only Windows can: the folder is then made by
    its mode, and local_state says what that can come to. For the one
    function alone, whatever OS this is."""
    from autogpt_local_executor import windows_private

    real = local_state._make_for_the_account

    def refused(_folder: Path) -> None:
        raise OSError("refused")

    def as_on_windows(folder: Path) -> None:
        with monkeypatch.context() as only_here:
            only_here.setattr(local_state, "sys", SimpleNamespace(platform="win32"))
            only_here.setattr(windows_private, "make", refused)
            real(folder)

    monkeypatch.setattr(local_state, "_make_for_the_account", as_on_windows)


@contextlib.contextmanager
def _no_other_log() -> Iterator[logging.Logger]:
    """The root logger as a program finds it at its start: with nothing on
    it, where the test runner keeps handlers of its own for as long as a
    test runs (and with one there, the program's log is never set up).
    What is left on it afterwards is closed and taken off, and the
    runner's are put back."""
    root = logging.getLogger()
    kept, level = root.handlers[:], root.level
    for handler in kept:
        root.removeHandler(handler)
    try:
        yield root
    finally:
        for handler in root.handlers[:]:
            root.removeHandler(handler)
            handler.close()
        for handler in kept:
            root.addHandler(handler)
        root.setLevel(level)


def test_what_is_logged_on_the_way_to_the_lock_is_in_the_programs_log(
    program: _Desk,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The program has its log only once it holds its lock, and taking the
    lock is what makes its folders: what that has to say is kept, and
    written into the log once there is one, before anything else is. A
    program with no console has nowhere else for it to go. And the log is
    set up as it was: one file, with everything from INFO up."""
    _said_on_the_way_to_the_lock(monkeypatch)

    def run(tick: Callable[[], None], chosen: Callable[[Action], None]) -> None:
        program.programs.daemon(1)

    program.shell.run = run  # type: ignore[method-assign]
    assert not (tmp_path / "own").exists()

    with _no_other_log() as root:
        assert app.main(ARGUMENTS) == 0

        [log] = root.handlers
        assert isinstance(log, logging.FileHandler)
        assert Path(log.baseFilename) == tmp_path / "logs" / "tray.log"
        assert root.level == logging.INFO
        logging.getLogger("autogpt_local_executor.tray.app").info("said once the log is there")
        log.flush()
        written = (tmp_path / "logs" / "tray.log").read_text(encoding="utf-8").splitlines()

    # The two folders on the way to the lock, outermost first, as they
    # were logged: the first lines of the log.
    assert len(written) >= 3
    assert str(tmp_path / "own") in written[0] and str(program.own) not in written[0]
    assert str(program.own) in written[1]
    for line in written[:2]:
        assert " WARNING autogpt_local_executor.local_state: Windows would not make " in line
        assert "(refused)" in line and "may not be able to open the folder" in line
    # Each is there once, and not also where it would have gone with no log.
    assert sum(str(program.own) in line for line in written) == 1
    assert "Windows would not make" not in capsys.readouterr().err
    assert written[-1].endswith(" INFO autogpt_local_executor.tray.app: said once the log is there")


@pytest.mark.parametrize("asked", [[], ["--quit"]], ids=["a second start", "--quit"])
def test_a_start_that_has_no_log_writes_nothing_into_the_one_that_is_there(
    program: _Desk,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    asked: list[str],
) -> None:
    """The log is the one tray program's that runs. A second start, which
    finds the lock taken, and `--quit` leave it as it is: what they logged
    on the way to the lock goes to the error stream, as it did before
    anything kept it."""
    real = local_state.take_lock

    def take_lock(path: Path) -> Any:
        local_state.logger.warning("said on the way to the lock")
        return real(path)

    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "tray.log").write_bytes(b"what the tray program that runs wrote\n")
    running = None
    if not asked:
        running, free = real(program.own / "lock")
        assert free and running is not None
    monkeypatch.setattr(local_state, "take_lock", take_lock)
    try:
        assert app.main([*ARGUMENTS, *asked]) == 0
    finally:
        if running is not None:
            running.close()

    assert (logs / "tray.log").read_bytes() == b"what the tray program that runs wrote\n"
    assert "said on the way to the lock" in capsys.readouterr().err
    assert program.programs.started == []
    assert not [
        one
        for one in logging.getLogger().handlers
        if isinstance(one, logging.handlers.MemoryHandler)
    ]


def test_a_lock_that_cant_be_taken_still_says_what_was_logged_on_the_way(
    program: _Desk, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The start fails as it did, with what was logged before it not lost
    and nothing left holding the log."""

    def take_lock(path: Path) -> Any:
        local_state.logger.warning("said on the way to the lock")
        raise PermissionError(13, "Access is denied", str(path.parent))

    monkeypatch.setattr(local_state, "take_lock", take_lock)

    with pytest.raises(PermissionError):
        app.main(ARGUMENTS)

    assert "said on the way to the lock" in capsys.readouterr().err
    assert not [
        one
        for one in logging.getLogger().handlers
        if isinstance(one, logging.handlers.MemoryHandler)
    ]


@pytest.mark.parametrize(
    "in_the_way", ["logs", "logs/tray.log"], ids=["no folder for the log", "no log file"]
)
def test_a_log_that_cant_be_opened_still_says_what_was_logged_on_the_way(
    program: _Desk,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    in_the_way: str,
) -> None:
    """A start that holds the lock and cannot have its log fails as it
    did. What was logged before it is on the error stream, as it was
    before anything kept it, and nothing is left holding the log."""
    real = local_state.take_lock

    def take_lock(path: Path) -> Any:
        local_state.logger.warning("said on the way to the lock")
        return real(path)

    monkeypatch.setattr(local_state, "take_lock", take_lock)
    # A file where the log's folder would be, or a folder where the log would.
    if in_the_way == "logs":
        (tmp_path / "logs").write_bytes(b"")
    else:
        (tmp_path / "logs" / "tray.log").mkdir(parents=True)

    with pytest.raises(OSError):
        app.main(ARGUMENTS)

    assert "said on the way to the lock" in capsys.readouterr().err
    assert program.programs.started == []
    assert not [
        one
        for one in logging.getLogger().handlers
        if isinstance(one, logging.handlers.MemoryHandler)
    ]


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


# ── The program, as Setup installed it ───────────────────────────────────────


def _installed_as(
    monkeypatch: pytest.MonkeyPatch, program: _Desk, *, waiting: str | None
) -> tuple[_Install, list[str | None]]:
    """`main` with a stand-in for Velopack's install."""
    install_ = _Install(program)
    install_.waiting = Fetched(waiting) if waiting else None
    sources: list[str | None] = []

    def installed(setting: str | None = None) -> Updates:
        sources.append(setting)
        return Updates(install_, looks=False)

    monkeypatch.setattr(updates, "installed", installed)
    return install_, sources


def test_a_version_fetched_earlier_goes_in_before_the_daemon_starts(
    program: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_, _sources = _installed_as(monkeypatch, program, waiting="0.12.2")

    assert app.main(ARGUMENTS) == 0

    assert install_.handed_over == [("0.12.2", ARGUMENTS)]
    assert program.programs.started == [], "no daemon, and nothing else"
    assert program.shell.shown == [] and program.shell.dialogs == []
    # The lock went with the program: the updater's start is the one tray.
    lock, free = local_state.take_lock(program.own / "lock")
    assert free and lock is not None
    lock.close()


def test_the_start_the_updater_makes_doesnt_hand_the_same_version_over_again(
    program: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After an update that didn't go in, the package still waits: handed
    over again at once, the program would start and end without end."""
    install_, _sources = _installed_as(monkeypatch, program, waiting="0.12.2")
    monkeypatch.setenv("VELOPACK_RESTART", "true")
    seen: dict[str, Any] = {}

    def run(tick: Callable[[], None], chosen: Callable[[Action], None]) -> None:
        program.programs.daemon(1)
        program.settled()
        tick()
        seen["menu"] = [entry.label for entry in program.shell.shown[-1].menu]
        seen["environment"] = os.environ.get("VELOPACK_RESTART")

    program.shell.run = run  # type: ignore[method-assign]

    assert app.main(ARGUMENTS) == 0

    assert install_.handed_over == []
    assert "An update is ready: install now" in seen["menu"]
    assert seen["environment"] is None, "what the program starts is not told"


def test_a_version_fetched_earlier_waits_at_the_start_while_a_daemon_runs(
    program: _Desk, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The program has started no daemon yet, so one that runs for this
    computer's connection was started somewhere else, and a chat may be
    using the computer through it. The version waits as any other does."""
    install_, _sources = _installed_as(monkeypatch, program, waiting="0.12.2")
    config = load_config(overrides={"platform_url": ARGUMENTS[1]})
    program.where = local_state.folder(config)
    says = _daemon_says(program, busy=True)
    seen: dict[str, Any] = {}

    def run(tick: Callable[[], None], chosen: Callable[[Action], None]) -> None:
        program.programs.daemon(1).exit(78)
        program.settled()
        tick()
        seen["menu"] = [entry.label for entry in program.shell.shown[-1].menu]

    program.shell.run = run  # type: ignore[method-assign]
    caplog.set_level("INFO")

    assert app.main(ARGUMENTS) == 0

    assert install_.handed_over == []
    assert "An update is ready: install now" in seen["menu"]
    assert "so it is not put in place now" in caplog.text
    says.close("stopped")

    # With none running, the next start hands it over before anything else.
    assert app.main(ARGUMENTS) == 0
    assert install_.handed_over == [("0.12.2", ARGUMENTS)]


def test_the_programs_setting_says_where_it_looks(
    program: _Desk, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install, sources = _installed_as(monkeypatch, program, waiting=None)
    config = tmp_path / "config.toml"
    config.write_text('update_source = "https://updates.example.test/next/"\n', encoding="utf-8")

    assert app.main(["--config", str(config)]) == 0

    assert sources == ["https://updates.example.test/next/"]


def test_the_first_start_is_the_one_after_the_install_and_the_start_is_remembered(
    program: _Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    starts: list[bool] = []
    real = app.Tray

    def tray(*given: Any, **options: Any) -> Tray:
        starts.append(options["first_start"])
        options["first_start"] = False
        return real(*given, **options)

    monkeypatch.setattr(app, "Tray", tray)
    assert app.main([hooks.AFTER_INSTALL, "0.12.1"]) == 0
    assert starts == []

    assert app.main(ARGUMENTS) == 0
    assert app.main(ARGUMENTS) == 0

    assert starts == [True, False]
    # Where the sign-in for that address is kept, for the app's removal.
    config = load_config(overrides={"platform_url": ARGUMENTS[1]})
    assert hooks.remembered(program.own) == [KeychainTokenStore(config).kept()]
