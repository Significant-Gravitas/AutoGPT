"""`autogpt-shim connect`: the one command that connects a Mac or a Linux
computer, after the install.

It signs the computer in if it isn't, sets AutoGPT to start at login, starts
it, and waits until it says it is connected. Where it can't do one of those
itself it says what, why, what is true of the computer now, and the one
command that goes on from there.

Nothing here reaches a keychain, a browser or a service manager. `connect`
is handed everything it reaches of the computer, and each is a stand-in:
`Systemd` and `Launchd` answer as `systemctl --user` and `launchctl` do and
write down what they were asked, the daemon's state is what the stand-in
says a start comes to, and the clock is one the test moves. So the same
tests run on Linux, macOS and Windows.
"""

from __future__ import annotations

import argparse
import logging
import os
import plistlib
import re
import shlex
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import keyring.errors
import pytest

from autogpt_local_executor import auth, cli, connect, install, local_state
from autogpt_local_executor.config import ShimConfig
from tests.test_uninstall import real_service_manager_asked_for

# Before tests/conftest.py puts a refusal in its place for every test.
_REAL_RUN_COMMAND = install.run_command

UNIT = "autogpt-shim.service"
LABEL = "co.agpt.shim"
UID = 501
PROGRAM = "/opt/autogpt/bin/autogpt-shim"
ADDRESS = "https://platform.example.com/auth/authorize?client_id=autogpt-local-executor"
PORT = 41899
BACKEND = "https://backend.example.com"
SIGN_IN_PAGES = "https://app.example.com/auth"
# What no line a person reads may name: a part of the program, or what the
# sign-in is made of.
_PARTS = re.compile(r"shim|daemon|executor|token", re.IGNORECASE)
# What a line may hold of those words all the same: the command's own name,
# where a person has to type it or a file is named after it, and the name
# of a setting's variable.
_NAMES = re.compile(r"autogpt-shim|autogpt-local-executor|AUTOGPT_SHIM_[A-Z_]+")


def _result(code: int | None, text: str = "", failure: str | None = None) -> Any:
    return install.CommandResult(code, text, failure)


class Clock:
    """The time of day and the time that only goes forward, as one number
    the test moves: a wait here takes no time."""

    def __init__(self) -> None:
        self.now = 1_700_000_000.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class Daemon:
    """What the daemon says of itself in its state file. A start is what
    `comes_to` says of it: where the daemon is, by how long after the start."""

    def __init__(self, clock: Clock) -> None:
        self._clock = clock
        self.starts = 0
        self._started_at: float | None = None
        # What its file held before any start of this run.
        self.before: local_state.State | None = None
        # For each start in turn (the last one for every later start): what
        # the daemon says, and from how many seconds after the start.
        self.comes_to: list[list[tuple[float, str, str | None]]] = [
            [(0.0, local_state.STARTING, None), (1.0, local_state.CONNECTED, None)]
        ]

    def state(self, phase: str, why: str | None = None, *, at: float | None = None) -> Any:
        return local_state.State(
            phase=phase,
            since=self._clock.now,
            why=why,
            signed_in=None,
            computer_use=False,
            busy=False,
            last_work_at=None,
            pid=4242,
            written_at=self._clock.now if at is None else at,
            live=phase != local_state.STOPPED,
        )

    def started(self) -> None:
        self.starts += 1
        self._started_at = self._clock.now

    def read(self) -> local_state.State | None:
        if self._started_at is None:
            return self.before
        said = self.comes_to[min(self.starts, len(self.comes_to)) - 1]
        since = self._clock.now - self._started_at
        reached = [(after, phase, why) for after, phase, why in said if after <= since]
        after, phase, why = reached[-1]
        return self.state(phase, why, at=self._started_at + after)


class Systemd:
    """systemd's manager for the account, as `systemctl --user` answers."""

    def __init__(self, daemon: Daemon) -> None:
        self.daemon = daemon
        # What systemctl says where it can't reach the manager.
        self.no_manager: str | None = None
        # No systemctl on this computer.
        self.missing = False
        self.enabled = False
        self.active = "inactive"
        # What it says to a verb it refuses.
        self.refuses: dict[str, str] = {}
        self.linger = "no"
        self.calls: list[str] = []

    def __call__(self, argv: Sequence[str], timeout: float) -> Any:
        self.calls.append(" ".join(argv))
        if argv[0] == "loginctl":
            assert list(argv) == ["loginctl", "show-user", str(UID), "--property=Linger"]
            return _result(0, f"Linger={self.linger}\n")
        assert list(argv[:2]) == ["systemctl", "--user"], argv
        if self.missing:
            return _result(None, failure="`systemctl` was not found on PATH")
        if self.no_manager is not None:
            return _result(1, self.no_manager)
        verb = argv[2]
        if verb in self.refuses:
            return _result(1, self.refuses[verb])
        if verb == "show":
            assert list(argv[3:]) == ["--property=ActiveState", UNIT]
            return _result(0, f"ActiveState={self.active}\n")
        if verb == "is-enabled":
            assert list(argv[3:]) == [UNIT]
            return _result(0, "enabled\n") if self.enabled else _result(1, "disabled\n")
        if verb == "daemon-reload":
            return _result(0)
        if verb == "enable":
            assert list(argv[3:]) == ["--now", UNIT]
            self.enabled = True
            if self.active != "active":
                self._start()
            return _result(0, "Created symlink default.target.wants/autogpt-shim.service.\n")
        if verb == "restart":
            assert list(argv[3:]) == [UNIT]
            self._start()
            return _result(0)
        raise AssertionError(f"systemctl was asked for something `connect` has no use for: {argv}")

    def _start(self) -> None:
        self.active = "active"
        self.daemon.started()

    def did(self) -> list[str]:
        """What it was told to do, without what it was only asked."""
        asked = ("show", "is-enabled")
        return [call for call in self.calls if call.split()[2] not in asked]


class Launchd:
    """launchd, as `launchctl` answers for the account 501."""

    def __init__(self, daemon: Daemon) -> None:
        self.daemon = daemon
        # The sessions the service is loaded in: gui/501, user/501.
        self.loaded: set[str] = set()
        # Whether somebody is logged in at the Mac's screen as the account.
        self.login = True
        self.missing = False
        self.refuses: dict[str, tuple[int, str]] = {}
        self.calls: list[str] = []

    def __call__(self, argv: Sequence[str], timeout: float) -> Any:
        self.calls.append(" ".join(argv))
        assert argv[0] == "launchctl", argv
        if self.missing:
            return _result(None, failure="`launchctl` was not found on PATH")
        verb = argv[1]
        if verb in self.refuses:
            return _result(*self.refuses[verb])
        if verb == "print":
            if argv[2].count("/") == 1:
                # The session itself.
                assert argv[2] == f"gui/{UID}", argv
                return _result(0, "gui/501 = {\n}\n") if self.login else self._no_session()
            session, _slash, label = argv[2].rpartition("/")
            if label == LABEL and session in self.loaded:
                return _result(0, f"{argv[2]} = {{\n\tstate = running\n}}\n")
            return _result(113, "Could not find service")
        if verb == "enable":
            assert list(argv[2:]) == [f"gui/{UID}/{LABEL}"]
            return _result(0)
        if verb == "bootstrap":
            session, plist = argv[2], argv[3]
            assert session == f"gui/{UID}", argv
            if not self.login:
                return _result(
                    125, "Bootstrap failed: 125: Domain does not support specified action"
                )
            # launchd reads the file it is handed.
            assert plistlib.loads(Path(plist).read_bytes())["Label"] == LABEL
            self.loaded.add(session)
            self.daemon.started()
            return _result(0)
        if verb == "bootout":
            self.loaded.discard(argv[2].rpartition("/")[0])
            return _result(0)
        if verb == "kickstart":
            assert argv[-1] == f"gui/{UID}/{LABEL}", argv
            self.daemon.started()
            return _result(0)
        raise AssertionError(f"launchctl was asked for something `connect` has no use for: {argv}")

    @staticmethod
    def _no_session() -> Any:
        return _result(113, "Could not find domain for user gui: 501")

    def did(self) -> list[str]:
        return [call for call in self.calls if call.split()[1] != "print"]


class SignIn:
    """The sign-in in a browser: what it was handed to send the person to
    its page with is called, as the real one calls it, and then it ends as
    the test says."""

    def __init__(self) -> None:
        self.times = 0
        self.ends_with: BaseException | None = None

    def __call__(self, ask: Callable[[str, int], None]) -> None:
        self.times += 1
        ask(ADDRESS, PORT)
        if self.ends_with is not None:
            raise self.ends_with


class World:
    """A computer `connect` runs on, with everything it reaches stood in."""

    def __init__(self, home: Path, platform: str) -> None:
        self.home = home
        self.platform = platform
        self.clock = Clock()
        self.daemon = Daemon(self.clock)
        self.systemd = Systemd(self.daemon)
        self.launchd = Launchd(self.daemon)
        self.manager: Any = self.launchd if platform == "darwin" else self.systemd
        self.sign_in = SignIn()
        # Whether a sign-in is kept, or what the keychain fails with.
        self.kept: bool | BaseException = False
        self.keychain_read = 0
        self.environ: dict[str, str] = {"DISPLAY": ":0"} if platform != "darwin" else {}
        self.browser: list[str] = []
        self.browser_opens: bool | BaseException = True
        self.said: list[str] = []
        self.options: tuple[str, ...] = ()
        self.notes: tuple[str, ...] = ()
        self.log = home / "logs" / "autogpt.err.log"

    def _kept(self) -> bool:
        self.keychain_read += 1
        if isinstance(self.kept, BaseException):
            raise self.kept
        if self.sign_in.times and self.sign_in.ends_with is None:
            return True
        return self.kept

    def _open(self, address: str) -> bool:
        self.browser.append(address)
        if isinstance(self.browser_opens, BaseException):
            raise self.browser_opens
        return self.browser_opens

    def typed(self, command: str) -> str:
        return shlex.join(["autogpt-shim", *self.options, command])

    @property
    def entry(self) -> connect.Entry:
        return connect.wanted_entry(
            self.platform, None, self.options, run=self.manager, home=self.home
        )

    def connect(self) -> int:
        computer = connect.Computer(
            platform=self.platform,
            run=self.manager,
            say=self.said.append,
            uid=UID,
            environ=self.environ,
            clock=self.clock,
            monotonic=self.clock,
            sleep=self.clock.sleep,
            open_browser=self._open,
        )
        return connect.Connect(
            computer,
            entry=self.entry,
            kept=self._kept,
            sign_in=self.sign_in,
            state=self.daemon.read,
            typed=self.typed,
            log=self.log,
            notes=self.notes,
        ).run()

    def connected_before(self) -> None:
        """As a first run left it: signed in, the entry written and taken
        by the service manager, and the daemon connected."""
        self.kept = True
        assert self.connect() == connect.CONNECTED
        self.said.clear()
        self.manager.calls.clear()
        self.browser.clear()
        self.keychain_read = 0


@pytest.fixture(autouse=True)
def _a_computer_of_stand_ins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The entry `connect` writes names the program, a config file where
    one is there, and the logs, each by a path under the home folder of
    whoever runs the tests: here they are the test's own."""
    monkeypatch.setattr(install, "resolve_shim_command", lambda: (PROGRAM,))
    monkeypatch.setattr(install, "default_config_path", lambda: tmp_path / "no-config.toml")
    monkeypatch.setattr(install, "default_stdout_log", lambda: tmp_path / "logs" / "out.log")
    monkeypatch.setattr(install, "default_stderr_log", lambda: tmp_path / "logs" / "err.log")
    monkeypatch.setattr(install, "_user_id", lambda: UID)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    # A read of the keychain here answers at once, and a runner that stalls
    # for seconds must not make `connect` say that it is waiting for one.
    monkeypatch.setattr(connect, "KEYCHAIN_HINT_SECONDS", 120.0)
    monkeypatch.setattr(connect, "KEYCHAIN_SECONDS", 240.0)


@pytest.fixture
def linux(tmp_path: Path) -> Iterator[World]:
    world = World(tmp_path / "home", "linux")
    yield world
    _names_no_part(_without_the_tests_folder(world))


@pytest.fixture
def mac(tmp_path: Path) -> Iterator[World]:
    world = World(tmp_path / "home", "darwin")
    yield world
    _names_no_part(_without_the_tests_folder(world))


def _without_the_tests_folder(world: World) -> list[str]:
    """What it said, with the home folder as a word: pytest names a test's
    folder after the test, and a test may be about a daemon."""
    return [line.replace(str(world.home), "<home>") for line in world.said]


def _names_no_part(lines: Sequence[str]) -> None:
    """Every line a person reads says AutoGPT and this computer: never a
    part of the program. A command's name is there to be typed."""
    for line in lines:
        assert not _PARTS.search(_NAMES.sub("", line)), line


def _unit(world: World) -> str:
    return (world.home / ".config" / "systemd" / "user" / UNIT).read_text(encoding="utf-8")


def _plist(world: World) -> Path:
    return world.home / "Library" / "LaunchAgents" / f"{LABEL}.plist"


# ── Linux: the steps ─────────────────────────────────────────────────────────


def test_a_first_run_signs_in_starts_at_login_and_says_when_it_is_connected(
    linux: World,
) -> None:
    linux.options = ("--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES)

    assert linux.connect() == connect.CONNECTED

    # 1. It signed the computer in, in a browser it opened.
    assert linux.sign_in.times == 1
    assert linux.browser == [ADDRESS]
    # 2. It wrote the entry, for the AutoGPT it was given, and had systemd
    # read it and take it; 3. which also starts it.
    assert (
        f"ExecStart={PROGRAM} --platform-url {BACKEND} --platform-oauth-url {SIGN_IN_PAGES} start\n"
        in _unit(linux)
    )
    assert linux.systemd.did() == [
        "systemctl --user daemon-reload",
        f"systemctl --user enable --now {UNIT}",
    ]
    # Everything it said, in order: one line says that it is connected.
    assert linux.said == [
        "Opening your browser to sign this computer in to AutoGPT. If no browser opens, open "
        "this address yourself:",
        f"  {ADDRESS}",
        "Waiting for you to sign in there, for up to 5 minutes...",
        "Signed in.",
        "Waiting for this computer to connect to AutoGPT...",
        "This computer is connected to AutoGPT, and connects by itself each time you log in. "
        "You can close this terminal.",
    ]


def test_a_computer_that_is_signed_in_is_not_sent_to_sign_in(linux: World) -> None:
    linux.kept = True

    assert linux.connect() == connect.CONNECTED

    assert linux.sign_in.times == 0
    assert linux.browser == []
    assert linux.said == [connect.SAYS_WAITING_TO_CONNECT, connect.SAYS_CONNECTED]


def test_it_waits_for_the_daemon_to_say_connected_and_not_for_it_to_start(linux: World) -> None:
    """Started is not connected: the line is said only once the daemon's
    own state says it, however long it is on the way."""
    linux.kept = True
    linux.daemon.comes_to = [
        [
            (0.0, local_state.STARTING, None),
            (4.0, local_state.CONNECTING, None),
            (20.0, local_state.CONNECTING, "retrying"),
            (45.0, local_state.CONNECTED, None),
        ]
    ]
    began = linux.clock.now

    assert linux.connect() == connect.CONNECTED

    assert linux.clock.now - began >= 45.0
    assert linux.said[-1] == connect.SAYS_CONNECTED


def test_a_second_run_changes_nothing_and_says_so(linux: World) -> None:
    linux.connected_before()
    unit = linux.home / ".config" / "systemd" / "user" / UNIT
    written = (unit.read_bytes(), unit.stat().st_mtime_ns)

    assert linux.connect() == connect.CONNECTED

    assert linux.said == [connect.SAYS_ALREADY_CONNECTED]
    # It asked systemd two things and told it nothing.
    assert linux.systemd.calls == [
        f"systemctl --user show --property=ActiveState {UNIT}",
        f"systemctl --user is-enabled {UNIT}",
    ]
    assert (unit.read_bytes(), unit.stat().st_mtime_ns) == written
    # A computer that is connected is signed in: the keychain, which may
    # ask the person for a password, is not read.
    assert linux.keychain_read == 0
    assert linux.sign_in.times == 0 and linux.browser == []
    assert linux.daemon.starts == 1


def test_an_entry_that_holds_what_is_wanted_is_one_install_would_write(linux: World) -> None:
    """`connect` compares the file with what it would hold, and leaves it
    alone where they match. Were the two to be rendered apart, every run
    would write the entry and start AutoGPT again."""
    entry = linux.entry
    assert not entry.as_wanted

    entry.write()

    assert entry.as_wanted
    assert entry.path == linux.home / ".config" / "systemd" / "user" / UNIT


def test_connected_to_another_autogpt_it_is_started_again_for_this_one(linux: World) -> None:
    """The entry names the AutoGPT to connect to, and systemd goes by what
    it read: the service that runs is started again with the new one."""
    linux.options = ("--platform-url", "https://first.example.com")
    linux.connected_before()
    linux.options = ("--platform-url", BACKEND)
    # Its state is kept for each AutoGPT apart: of this one there is none.
    linux.daemon = Daemon(linux.clock)
    linux.systemd.daemon = linux.daemon

    assert linux.connect() == connect.CONNECTED

    assert f"--platform-url {BACKEND} start" in _unit(linux)
    assert linux.systemd.did() == [
        "systemctl --user daemon-reload",
        f"systemctl --user restart {UNIT}",
    ]
    assert linux.said[-1] == connect.SAYS_CONNECTED


def test_a_service_that_is_enabled_and_stopped_is_started(linux: World) -> None:
    """After a sign-in it lacked the service ended, and systemd doesn't
    start it again after that end (77)."""
    linux.connected_before()
    linux.systemd.active = "failed"
    linux.daemon = Daemon(linux.clock)
    linux.daemon.before = linux.daemon.state(
        local_state.STOPPED, "signed_out", at=linux.clock.now - 3600
    )
    linux.systemd.daemon = linux.daemon

    assert linux.connect() == connect.CONNECTED

    assert linux.systemd.did() == [f"systemctl --user enable --now {UNIT}"]
    assert linux.said == [connect.SAYS_WAITING_TO_CONNECT, connect.SAYS_CONNECTED]


def test_what_the_state_file_held_before_the_start_is_not_this_starts_word(
    linux: World,
) -> None:
    """The daemon's last word from an earlier run (it had no sign-in then)
    is still in its file when the service is started. Read as this start's,
    it would send a person who is signed in to sign in again."""
    linux.kept = True
    linux.daemon.before = linux.daemon.state(
        local_state.STOPPED, "signed_out", at=linux.clock.now - 60
    )
    # The new daemon takes a few seconds to write its first word.
    linux.daemon.comes_to = [
        [(5.0, local_state.STARTING, None), (8.0, local_state.CONNECTED, None)]
    ]
    read = linux.daemon.read

    def before_until_it_writes() -> local_state.State | None:
        started = linux.daemon._started_at
        if started is not None and linux.clock.now - started < 5.0:
            return linux.daemon.before
        return read()

    linux.daemon.read = before_until_it_writes  # type: ignore[method-assign]

    assert linux.connect() == connect.CONNECTED

    assert linux.sign_in.times == 0
    assert linux.said == [connect.SAYS_WAITING_TO_CONNECT, connect.SAYS_CONNECTED]


# ── The sign-in ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "environ",
    [{}, {"SSH_CONNECTION": "203.0.113.7 51000 198.51.100.4 22"}],
    ids=["no display", "over SSH"],
)
def test_with_no_screen_to_open_a_browser_on_it_prints_the_address_and_waits(
    linux: World, environ: dict[str, str]
) -> None:
    linux.environ = environ

    assert linux.connect() == connect.CONNECTED

    # No browser: with no display Python's own would be a text browser in
    # this terminal, which it then waits for.
    assert linux.browser == []
    assert linux.said[:4] == [
        "To sign this computer in to AutoGPT, open this address in a browser:",
        f"  {ADDRESS}",
        f"The sign-in ends by sending that browser to http://localhost:{PORT} on this computer. "
        "If the browser is on another computer, connect to this one from it with "
        f'"ssh -L {PORT}:localhost:{PORT}" first.',
        "Waiting for you to sign in there, for up to 5 minutes...",
    ]
    assert linux.sign_in.times == 1


def test_a_display_forwarded_over_ssh_is_a_screen_the_browser_opens_on(linux: World) -> None:
    """The browser then runs on this computer, where the sign-in comes back to."""
    linux.environ = {
        "SSH_CONNECTION": "203.0.113.7 51000 198.51.100.4 22",
        "DISPLAY": "localhost:10.0",
    }

    assert linux.connect() == connect.CONNECTED

    assert linux.browser == [ADDRESS]


@pytest.mark.parametrize("opens", [False, OSError("no browser")], ids=["none found", "fails"])
def test_a_browser_that_does_not_open_leaves_the_address_and_how_to_use_it(
    linux: World, opens: bool | BaseException
) -> None:
    linux.browser_opens = opens

    assert linux.connect() == connect.CONNECTED

    assert linux.browser == [ADDRESS]
    assert f"  {ADDRESS}" in linux.said
    assert any(f"http://localhost:{PORT}" in line for line in linux.said)


_TRY_AGAIN = [connect.SAYS_NOT_SIGNED_IN, "To try again:", "  autogpt-shim connect"]


@pytest.mark.parametrize(
    ("ends_with", "says"),
    [
        (
            auth.OAuthDenied("access_denied: Local PC isn't available for this account yet."),
            "AutoGPT refused the sign-in: access_denied: Local PC isn't available for this "
            "account yet.",
        ),
        (auth.SignInTimedOut("OAuth callback timed out"), "Nobody signed in within 5 minutes."),
        (
            auth.CallbackPortsBusy("Could not bind OAuth callback on ports 41899-41910"),
            "The sign-in comes back to one of the ports 41899 to 41910 on this computer, and "
            "every one of them is in use.",
        ),
        (
            auth.SignInBusyError(auth._BUSY),
            f"You signed in, but the sign-in could not be kept. {auth._BUSY}",
        ),
        (
            RuntimeError("401 from the platform: access-secret refresh-secret"),
            "The sign-in did not finish. Check that this computer can reach AutoGPT.",
        ),
    ],
    ids=["refused", "nobody signed in", "ports in use", "busy", "anything else"],
)
def test_a_sign_in_that_does_not_go_through_leaves_the_computer_as_it_was_and_says_so(
    linux: World, ends_with: BaseException, says: str
) -> None:
    linux.sign_in.ends_with = ends_with

    assert linux.connect() == connect.NOT_CONNECTED

    # What went wrong, what is true of the computer, and the one command.
    assert linux.said[3:] == [says, *_TRY_AGAIN]
    # Nothing was half done: no entry, and systemd was told nothing.
    assert not (linux.home / ".config").exists()
    assert linux.systemd.did() == []
    assert linux.daemon.starts == 0
    # Never the failure's own text, which can hold what AutoGPT answered.
    assert "secret" not in "\n".join(linux.said)


def test_the_command_to_try_again_names_the_same_autogpt(linux: World) -> None:
    linux.options = ("--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES)
    linux.sign_in.ends_with = auth.OAuthDenied("access_denied")

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said[-1] == (
        f"  autogpt-shim --platform-url {BACKEND} --platform-oauth-url {SIGN_IN_PAGES} connect"
    )


def test_ctrl_c_while_it_waits_for_the_sign_in_ends_it_with_the_command_to_go_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def interrupted(_flow: object, *, ask: object = None) -> None:
        raise KeyboardInterrupt

    systemd = _through_the_command_line(tmp_path, monkeypatch, sign_in=interrupted)

    assert _main(tmp_path, "connect") == connect.INTERRUPTED

    said = capsys.readouterr().out
    go_on = shlex.join(["autogpt-shim", "--config", str(tmp_path / "config.toml"), "connect"])
    assert said.endswith(f"\nStopped before this computer was connected. To go on:\n  {go_on}\n")
    assert systemd.did() == []


# ── The keychain ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("problem", "says"),
    [
        (
            keyring.errors.NoKeyringError("No recommended backend was available."),
            [
                "This computer has no keychain, and one is where AutoGPT keeps its sign-in. On "
                "Linux the keychain is the Secret Service, which GNOME Keyring and KWallet "
                "provide and a login at the computer's own desktop unlocks.",
                connect.SAYS_NOT_SIGNED_IN,
                "Run this from a terminal on that desktop, or set a keychain up, then run:",
            ],
        ),
        (
            keyring.errors.KeyringLocked("Failed to unlock the collection!"),
            [
                "This computer's keychain is locked, and it is where AutoGPT keeps its sign-in.",
                connect.SAYS_NOT_SIGNED_IN,
                "Unlock the keychain by logging in at this computer's own desktop, then run "
                "this again:",
            ],
        ),
        (
            RuntimeError("org.freedesktop.DBus.Error.ServiceUnknown: secret-value"),
            [
                "This computer's keychain could not be read (RuntimeError), and it is where "
                "AutoGPT keeps its sign-in. It may be locked.",
                connect.SAYS_NOT_SIGNED_IN,
                "Unlock the keychain by logging in at this computer's own desktop, then run "
                "this again:",
            ],
        ),
    ],
    ids=["none", "locked", "cannot be read"],
)
def test_a_keychain_it_cannot_read_ends_it_before_anything_is_changed(
    linux: World, problem: BaseException, says: list[str]
) -> None:
    linux.kept = problem

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said == [*says, "  autogpt-shim connect"]
    # The person is not sent to sign in for a sign-in that can't be kept.
    assert linux.sign_in.times == 0 and linux.browser == []
    assert not (linux.home / ".config").exists()
    assert linux.systemd.did() == []
    assert "secret-value" not in "\n".join(linux.said)


def test_a_keychain_that_does_not_answer_is_given_up_and_said_to_be_waited_for(
    linux: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A locked keychain may ask for its password on the computer's screen,
    which nobody may be at: the read then never returns."""
    monkeypatch.setattr(connect, "KEYCHAIN_HINT_SECONDS", 0.05)
    monkeypatch.setattr(connect, "KEYCHAIN_SECONDS", 0.2)
    unlocked = threading.Event()

    def never_answers() -> bool:
        unlocked.wait(60)
        return False

    linux._kept = never_answers  # type: ignore[method-assign]
    try:
        assert linux.connect() == connect.NOT_CONNECTED
    finally:
        unlocked.set()

    assert linux.said == [
        "Waiting for this computer's keychain, which may be asking for your password on its "
        "screen...",
        "This computer's keychain did not answer within 0.2 seconds, and it is where AutoGPT "
        "keeps its sign-in. It may be waiting, on this computer's screen, for your password.",
        connect.SAYS_NOT_SIGNED_IN,
        "Unlock the keychain by logging in at this computer's own desktop, then run this again:",
        "  autogpt-shim connect",
    ]
    assert linux.sign_in.times == 0
    assert linux.systemd.did() == []


def test_the_read_of_the_keychain_is_in_a_thread_the_programs_end_does_not_wait_for(
    linux: World,
) -> None:
    seen: list[threading.Thread] = []

    def kept() -> bool:
        seen.append(threading.current_thread())
        return True

    linux._kept = kept  # type: ignore[method-assign]

    assert linux.connect() == connect.CONNECTED

    (reader,) = seen
    assert reader is not threading.main_thread()
    assert reader.daemon


def test_a_sign_in_the_keychain_will_not_keep_is_said_to_be_the_keychains(linux: World) -> None:
    """The keychain answered that nothing is kept, and then refused the
    new sign-in: it locked meanwhile, say."""
    linux.sign_in.ends_with = keyring.errors.PasswordSetError("Can't store password: secret")

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said[3:] == [
        "This computer's keychain could not be written to (PasswordSetError), and it is where "
        "AutoGPT keeps its sign-in. It may be locked.",
        connect.SAYS_NOT_SIGNED_IN,
        "Unlock the keychain by logging in at this computer's own desktop, then run this again:",
        "  autogpt-shim connect",
    ]
    assert "secret" not in "\n".join(linux.said)
    assert linux.systemd.did() == []


# ── No service manager ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("answer", "said"),
    [
        ("no_manager", "Failed to connect to bus: No medium found"),
        ("missing", "`systemctl` was not found on PATH"),
    ],
    ids=["no user manager", "no systemd"],
)
def test_with_no_service_manager_it_signs_in_and_says_how_to_start_it(
    linux: World, answer: str, said: str
) -> None:
    """A container, or a session that is no login. The computer is left
    installed and signed in, which is said, with the one command that
    connects it."""
    if answer == "missing":
        linux.systemd.missing = True
    else:
        linux.systemd.no_manager = said

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.sign_in.times == 1
    assert linux.said[3:] == [
        "Signed in.",
        "AutoGPT is installed and signed in on this computer, but was not set to start at "
        "login, and is not running: the service manager that would start it (systemd's, for "
        f"your account) can't be reached from this terminal ({said}). That is usual in a "
        'container, and in a session that is no login of your own ("su", say).',
        "To connect this computer now, start AutoGPT yourself. It stays connected for as long "
        "as this runs:",
        "  autogpt-shim start",
    ]
    # No entry is left that nothing would ever start.
    assert not (linux.home / ".config").exists()
    assert linux.daemon.starts == 0


def test_a_computer_connected_by_hand_is_not_said_to_be_stopped_nor_told_to_start(
    linux: World,
) -> None:
    """Somebody ran `autogpt-shim start` in a terminal, in a container say,
    and then pastes the card's command. What connects the computer runs."""
    linux.systemd.no_manager = "Failed to connect to bus: No medium found"
    linux.daemon.before = linux.daemon.state(local_state.CONNECTED)

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said == [
        "This computer is connected to AutoGPT now, by an AutoGPT that was started by hand, "
        "but it could not be set to start at login: the service manager that would start it "
        "(systemd's, for your account) can't be reached from this terminal (Failed to connect "
        "to bus: No medium found). That is usual in a container, and in a session that is no "
        'login of your own ("su", say).'
    ]
    # Connected is signed in: nobody is sent to a browser, or asked by a keychain.
    assert linux.keychain_read == 0 and linux.sign_in.times == 0
    assert linux.daemon.starts == 0


def test_a_computer_connected_by_hand_is_set_to_start_at_login_all_the_same(
    linux: World,
) -> None:
    linux.daemon.before = linux.daemon.state(local_state.CONNECTED)
    # The service's own start finds the connection kept, and ends (78).
    linux.daemon.started = lambda: None  # type: ignore[method-assign]

    assert linux.connect() == connect.CONNECTED

    assert linux.systemd.did() == [
        "systemctl --user daemon-reload",
        f"systemctl --user enable --now {UNIT}",
    ]
    assert linux.said == [connect.SAYS_WAITING_TO_CONNECT, connect.SAYS_CONNECTED]
    assert linux.keychain_read == 0


def test_on_a_mac_connected_by_hand_with_nobody_at_the_screen_it_says_so(mac: World) -> None:
    mac.launchd.login = False
    mac.daemon.before = mac.daemon.state(local_state.CONNECTED)

    assert mac.connect() == connect.NOT_CONNECTED

    assert mac.said == [
        "This computer is connected to AutoGPT now, by an AutoGPT that was started by hand, "
        "and AutoGPT starts by itself the next time you log in at this Mac's screen."
    ]
    assert _plist(mac).is_file()


def test_a_systemd_that_refuses_the_service_is_quoted_and_the_computer_left_signed_in(
    linux: World,
) -> None:
    linux.kept = True
    linux.systemd.refuses["enable"] = "Failed to enable unit: Access denied"

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said == [
        "AutoGPT is installed and signed in on this computer, but could not be set to start at "
        "login and started: systemd did not turn it on. It said: Failed to enable unit: Access "
        "denied",
        connect.SAYS_START_IT_YOURSELF,
        "  autogpt-shim start",
    ]


def test_an_entry_that_cannot_be_written_is_said_with_its_file(linux: World) -> None:
    linux.kept = True
    # A file where the folder of the entry has to be.
    (linux.home / ".config").mkdir(parents=True)
    (linux.home / ".config" / "systemd").write_text("in the way", encoding="utf-8")

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said[0].startswith(
        "AutoGPT is installed and signed in on this computer, but could not be set to start at "
        f"login: {linux.home / '.config' / 'systemd' / 'user' / UNIT} could not be written ("
    )
    assert linux.said[1:] == [connect.SAYS_START_IT_YOURSELF, "  autogpt-shim start"]
    assert linux.systemd.did() == []


# ── A daemon that starts and does not connect ────────────────────────────────


@pytest.mark.parametrize("why", sorted(local_state.NO_SIGN_IN))
def test_a_sign_in_autogpt_no_longer_takes_is_made_again(linux: World, why: str) -> None:
    """The keychain keeps a sign-in, and AutoGPT refuses it or took it
    away. Signing in again is something this run can do itself."""
    linux.kept = True
    linux.daemon.comes_to = [
        [(0.0, local_state.STARTING, None), (2.0, local_state.STOPPED, why)],
        [(0.0, local_state.STARTING, None), (2.0, local_state.CONNECTED, None)],
    ]

    assert linux.connect() == connect.CONNECTED

    assert linux.sign_in.times == 1
    assert linux.systemd.did() == [
        "systemctl --user daemon-reload",
        f"systemctl --user enable --now {UNIT}",
        f"systemctl --user restart {UNIT}",
    ]
    assert linux.said == [
        connect.SAYS_WAITING_TO_CONNECT,
        "AutoGPT no longer accepts the sign-in this computer had, so it has to sign in again.",
        "Opening your browser to sign this computer in to AutoGPT. If no browser opens, open "
        "this address yourself:",
        f"  {ADDRESS}",
        "Waiting for you to sign in there, for up to 5 minutes...",
        "Signed in.",
        connect.SAYS_WAITING_TO_CONNECT,
        connect.SAYS_CONNECTED,
    ]


def test_a_new_sign_in_autogpt_does_not_accept_is_not_made_a_second_time(linux: World) -> None:
    linux.daemon.comes_to = [
        [(0.0, local_state.STARTING, None), (2.0, local_state.STOPPED, "refused")]
    ]

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.sign_in.times == 1
    assert linux.said[-2:] == [
        "AutoGPT is signed in on this computer and starts each time you log in, but AutoGPT "
        "did not accept its sign-in, so it is not connected. Its log says why:",
        f"  {linux.log}",
    ]


def test_a_second_sign_in_that_is_refused_says_the_computer_is_set_to_start(linux: World) -> None:
    """By then the entry is written and taken: what is true of the computer
    is no longer that it is not set to start at login."""
    linux.kept = True
    linux.daemon.comes_to = [
        [(0.0, local_state.STARTING, None), (2.0, local_state.STOPPED, "revoked")]
    ]
    linux.sign_in.ends_with = auth.OAuthDenied("access_denied")

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said[-4:] == [
        "AutoGPT refused the sign-in: access_denied",
        "AutoGPT is installed on this computer and set to start at login, but it is not signed "
        "in, so it does not connect.",
        "To try again:",
        "  autogpt-shim connect",
    ]


def test_a_daemon_that_has_not_connected_in_time_is_said_to_keep_trying(linux: World) -> None:
    linux.kept = True
    linux.daemon.comes_to = [
        [(0.0, local_state.STARTING, None), (3.0, local_state.CONNECTING, "retrying")]
    ]
    began = linux.clock.now

    assert linux.connect() == connect.NOT_CONNECTED

    assert connect.CONNECT_SECONDS <= linux.clock.now - began < connect.CONNECT_SECONDS + 5
    assert linux.said == [
        connect.SAYS_WAITING_TO_CONNECT,
        "AutoGPT is signed in on this computer and starts each time you log in, but it has not "
        'connected yet. It says: "Can\'t reach AutoGPT right now. Trying again." It keeps '
        "trying. To see how it is doing:",
        "  autogpt-shim status",
    ]


@pytest.mark.parametrize(
    ("why", "says"),
    [
        ("setting", "A setting or a missing part keeps AutoGPT from starting. The logs say which."),
        ("outdated", "This version doesn't match AutoGPT's. Install the newest one."),
        ("replaced", "Another copy of AutoGPT connected as this computer."),
    ],
)
def test_a_stop_no_wait_clears_is_said_at_once_with_the_log(
    linux: World, why: str, says: str
) -> None:
    linux.kept = True
    linux.daemon.comes_to = [[(0.0, local_state.STARTING, None), (2.0, local_state.STOPPED, why)]]
    began = linux.clock.now

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.clock.now - began < 10
    assert linux.said == [
        connect.SAYS_WAITING_TO_CONNECT,
        "AutoGPT is signed in on this computer and starts each time you log in, but it is not "
        f'connected. It says: "{says}" Its log:',
        f"  {linux.log}",
    ]


def test_a_stop_that_a_restart_may_clear_is_waited_out(linux: World) -> None:
    """A keychain that isn't up yet ends the daemon to be started again
    (75), and systemd does: its last word is not the end of the wait."""
    linux.kept = True
    linux.daemon.comes_to = [
        [
            (0.0, local_state.STARTING, None),
            (1.0, local_state.STOPPED, "waiting"),
            (7.0, local_state.STARTING, None),
            (9.0, local_state.CONNECTED, None),
        ]
    ]

    assert linux.connect() == connect.CONNECTED


def test_a_service_that_says_nothing_of_its_start_is_said_not_to_run(linux: World) -> None:
    linux.kept = True
    linux.daemon.read = lambda: None  # type: ignore[method-assign]

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said == [
        connect.SAYS_WAITING_TO_CONNECT,
        "AutoGPT is signed in on this computer and starts each time you log in, but it is not "
        "running. Its log says why:",
        f"  {linux.log}",
    ]


def test_a_paused_computer_is_left_paused_and_told_how_to_connect(linux: World) -> None:
    """A pause is the person's own, and outlasts restarts until `resume`."""
    linux.kept = True
    linux.daemon.comes_to = [[(0.0, local_state.STARTING, None), (1.0, local_state.PAUSED, None)]]
    began = linux.clock.now

    assert linux.connect() == connect.NOT_CONNECTED

    # Said as soon as the daemon says it: no wait ends a pause.
    assert linux.clock.now - began < 10
    assert linux.said == [
        connect.SAYS_WAITING_TO_CONNECT,
        "AutoGPT is set to start at login on this computer, but it is paused, so it is not "
        "connected. To connect it:",
        "  autogpt-shim resume",
    ]


@pytest.mark.parametrize(
    ("environ", "linger", "noted"),
    [
        ({"SSH_CONNECTION": "203.0.113.7 51000 198.51.100.4 22"}, "no", True),
        ({"SSH_CONNECTION": "203.0.113.7 51000 198.51.100.4 22"}, "yes", False),
        ({"DISPLAY": ":0"}, "no", False),
    ],
    ids=["over SSH", "over SSH, lingering", "at the desktop"],
)
def test_over_ssh_it_says_that_autogpt_ends_with_the_login(
    linux: World, environ: dict[str, str], linger: str, noted: bool
) -> None:
    """systemd ends an account's services with its last session, unless
    the account lingers. At the desktop that is the login the line names."""
    linux.kept = True
    linux.environ = environ
    linux.systemd.linger = linger

    assert linux.connect() == connect.CONNECTED

    note = (
        "AutoGPT runs here while you are logged in to this computer. To keep it running after "
        "you log out, run: loginctl enable-linger"
    )
    assert linux.said[1:] == [connect.SAYS_CONNECTED, *([note] if noted else [])]
    asked = [call for call in linux.systemd.calls if call.startswith("loginctl")]
    assert bool(asked) is ("SSH_CONNECTION" in environ)


def test_a_setting_only_this_terminal_has_is_named(linux: World) -> None:
    linux.kept = True
    linux.notes = ("Note: AUTOGPT_SHIM_MAX_CONCURRENT is set in this terminal.",)

    assert linux.connect() == connect.CONNECTED

    assert linux.said[0] == linux.notes[0]


# ── macOS ────────────────────────────────────────────────────────────────────


def test_on_a_mac_it_loads_the_entry_in_the_login_session(mac: World) -> None:
    mac.options = ("--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES)

    assert mac.connect() == connect.CONNECTED

    entry = plistlib.loads(_plist(mac).read_bytes())
    assert entry["ProgramArguments"] == [
        PROGRAM,
        "--platform-url",
        BACKEND,
        "--platform-oauth-url",
        SIGN_IN_PAGES,
        "start",
    ]
    # Turned on, in case it was turned off before, and loaded in the
    # session at the Mac's screen, which starts it (RunAtLoad).
    assert mac.launchd.did() == [
        f"launchctl enable gui/{UID}/{LABEL}",
        f"launchctl bootstrap gui/{UID} {_plist(mac)}",
    ]
    assert mac.launchd.loaded == {f"gui/{UID}"}
    assert mac.browser == [ADDRESS]
    assert mac.said[-2:] == [connect.SAYS_WAITING_TO_CONNECT, connect.SAYS_CONNECTED]


def test_on_a_mac_a_second_run_changes_nothing_and_says_so(mac: World) -> None:
    mac.connected_before()
    written = (_plist(mac).read_bytes(), _plist(mac).stat().st_mtime_ns)

    assert mac.connect() == connect.CONNECTED

    assert mac.said == [connect.SAYS_ALREADY_CONNECTED]
    assert mac.launchd.calls == [
        f"launchctl print gui/{UID}/{LABEL}",
        f"launchctl print user/{UID}/{LABEL}",
    ]
    assert (_plist(mac).read_bytes(), _plist(mac).stat().st_mtime_ns) == written
    assert mac.keychain_read == 0


def test_on_a_mac_a_service_that_is_loaded_and_not_running_is_started(mac: World) -> None:
    """It ended for a sign-in it lacked, and launchd doesn't start it
    again by itself after that (`start` ends 0 for it there)."""
    mac.connected_before()
    mac.daemon = Daemon(mac.clock)
    mac.daemon.before = mac.daemon.state(local_state.STOPPED, "signed_out", at=mac.clock.now - 60)
    mac.launchd.daemon = mac.daemon

    assert mac.connect() == connect.CONNECTED

    assert mac.launchd.did() == [f"launchctl kickstart gui/{UID}/{LABEL}"]


def test_on_a_mac_nobody_is_logged_in_at_it_starts_at_the_next_login_there(mac: World) -> None:
    """Over SSH, with nobody at the screen: launchd has no session to load
    the entry in. The entry is written, and launchd loads it at that login."""
    mac.kept = True
    mac.launchd.login = False

    assert mac.connect() == connect.NOT_CONNECTED

    assert _plist(mac).is_file()
    assert mac.said == [
        "AutoGPT is installed and signed in on this Mac, and starts the next time you log in at "
        "its screen. It is not running now: nobody is logged in there as you, and that login "
        "is where it runs.",
        connect.SAYS_START_IT_YOURSELF,
        "  autogpt-shim start",
    ]
    assert mac.daemon.starts == 0


def test_on_a_mac_what_launchd_says_of_an_entry_it_does_not_take_is_quoted(mac: World) -> None:
    mac.kept = True
    mac.launchd.refuses["bootstrap"] = (5, "Bootstrap failed: 5: Input/output error")

    assert mac.connect() == connect.NOT_CONNECTED

    assert mac.said[0] == (
        "AutoGPT is installed and signed in on this computer, but could not be set to start at "
        "login and started: launchd said: Bootstrap failed: 5: Input/output error"
    )
    assert mac.said[1:] == [connect.SAYS_START_IT_YOURSELF, "  autogpt-shim start"]


def test_on_a_mac_with_no_launchctl_it_says_launchd_could_not_be_asked(mac: World) -> None:
    mac.kept = True
    mac.launchd.missing = True

    assert mac.connect() == connect.NOT_CONNECTED

    assert mac.said[0] == (
        "AutoGPT is installed and signed in on this Mac, but was not set to start at login, "
        "and is not running: launchd, which would start it, could not be asked (`launchctl` "
        "was not found on PATH)."
    )
    assert not _plist(mac).exists()


def test_on_a_mac_one_loaded_in_the_background_session_is_moved_to_the_login(mac: World) -> None:
    """Loaded over SSH with `launchctl load`, it runs where there is no
    keychain and no screen."""
    mac.connected_before()
    mac.launchd.loaded = {f"user/{UID}"}
    mac.daemon = Daemon(mac.clock)
    mac.launchd.daemon = mac.daemon

    assert mac.connect() == connect.CONNECTED

    assert mac.launchd.did() == [
        f"launchctl bootout user/{UID}/{LABEL}",
        f"launchctl enable gui/{UID}/{LABEL}",
        f"launchctl bootstrap gui/{UID} {_plist(mac)}",
    ]
    assert mac.launchd.loaded == {f"gui/{UID}"}


def test_on_a_mac_an_entry_that_changed_is_loaded_again(mac: World) -> None:
    mac.options = ("--platform-url", "https://first.example.com")
    mac.connected_before()
    mac.options = ("--platform-url", BACKEND)
    mac.daemon = Daemon(mac.clock)
    mac.launchd.daemon = mac.daemon

    assert mac.connect() == connect.CONNECTED

    assert plistlib.loads(_plist(mac).read_bytes())["ProgramArguments"][1:3] == [
        "--platform-url",
        BACKEND,
    ]
    assert mac.launchd.did() == [
        f"launchctl bootout gui/{UID}/{LABEL}",
        f"launchctl enable gui/{UID}/{LABEL}",
        f"launchctl bootstrap gui/{UID} {_plist(mac)}",
    ]


def test_on_a_mac_a_sign_in_autogpt_no_longer_takes_is_made_again(mac: World) -> None:
    mac.kept = True
    mac.daemon.comes_to = [
        [(0.0, local_state.STARTING, None), (2.0, local_state.STOPPED, "revoked")],
        [(0.0, local_state.STARTING, None), (2.0, local_state.CONNECTED, None)],
    ]

    assert mac.connect() == connect.CONNECTED

    assert mac.sign_in.times == 1
    assert mac.launchd.did()[-1] == f"launchctl kickstart -k gui/{UID}/{LABEL}"


@pytest.mark.parametrize("variable", ["SSH_CONNECTION", "SSH_TTY"])
def test_on_a_mac_over_ssh_no_browser_is_opened(mac: World, variable: str) -> None:
    """It would open on the Mac's screen, or nowhere."""
    mac.environ = {variable: "203.0.113.7 51000 198.51.100.4 22"}

    assert mac.connect() == connect.CONNECTED

    assert mac.browser == []
    assert mac.said[0] == "To sign this computer in to AutoGPT, open this address in a browser:"


def test_on_a_mac_a_locked_keychain_says_how_to_unlock_it_there(mac: World) -> None:
    mac.kept = keyring.errors.KeyringLocked("Can't get password from locked keyring")

    assert mac.connect() == connect.NOT_CONNECTED

    assert mac.said == [
        "This computer's keychain is locked, and it is where AutoGPT keeps its sign-in.",
        connect.SAYS_NOT_SIGNED_IN,
        "Unlock the keychain by logging in at this Mac's screen, or in this terminal with "
        '"security unlock-keychain", then run this again:',
        "  autogpt-shim connect",
    ]
    assert mac.launchd.did() == []
    assert not _plist(mac).exists()


# ── The command line ─────────────────────────────────────────────────────────


# The addresses the command opened its stand-in for a browser on.
_OPENED: list[str] = []


@pytest.fixture(autouse=True)
def _no_browser_opened_yet() -> None:
    _OPENED.clear()


def _through_the_command_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    platform: str = "linux",
    sign_in: Callable[..., None] | None = None,
) -> Systemd:
    """Stand in for what `autogpt-shim connect` reaches of the computer
    when it is run as the command: the service manager, the keychain's
    answer and the sign-in. Returns the stand-in for systemd, with a daemon
    whose state no start changes: the real file says what the daemon is."""
    monkeypatch.setattr(install, "_current_platform_for_install", lambda: platform)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    monkeypatch.setattr("shutil.which", lambda name, path=None: PROGRAM)
    monkeypatch.setattr(connect, "_same_file", lambda one, other: one == other)
    monkeypatch.setattr(auth.KeychainTokenStore, "signed_in", lambda self: False)
    monkeypatch.setattr("webbrowser.open", lambda address: _OPENED.append(address) or True)

    def signs_in(flow: auth.OAuthFlow, *, ask: Callable[[str, int], None] | None = None) -> None:
        assert ask is not None, "`connect` sends the person to the page in its own words"
        ask(flow._build_auth_url("challenge", state="state", redirect_port=PORT), PORT)

    monkeypatch.setattr(auth.OAuthFlow, "run", sign_in or signs_in)
    systemd = Systemd(Daemon(Clock()))
    systemd.daemon.started = lambda: None  # type: ignore[method-assign]
    monkeypatch.setattr(install, "run_command", systemd)
    (tmp_path / "config.toml").write_text("", encoding="utf-8")
    return systemd


def _main(tmp_path: Path, *arguments: str, config: bool = True) -> int:
    """Run `autogpt-shim <arguments>` as its command line does. Returns
    the exit status."""
    named = ["--config", str(tmp_path / "config.toml")] if config else []
    argv = ["autogpt-shim", *named, *arguments]
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as ended:
            cli.main()
    code = ended.value.code
    return code if isinstance(code, int) else 1


def _a_daemon_that_is_connected(config: ShimConfig) -> local_state.DaemonState:
    """The real state file of a daemon for `config`'s AutoGPT that is this
    process, and says it is connected."""
    state = local_state.DaemonState.open(config)
    state.set(local_state.CONNECTED, signed_in=True)
    state._put(state._payload())
    return state


def test_the_command_connects_the_computer_for_the_addresses_it_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """As the setup card's command runs it: `connect`, then the two
    addresses. Everything is real but the service manager, the keychain's
    answer and the browser."""
    systemd = _through_the_command_line(tmp_path, monkeypatch)
    config = ShimConfig(platform_url=BACKEND, platform_oauth_url=SIGN_IN_PAGES)
    daemon = _a_daemon_that_is_connected(config)
    try:
        status = _main(
            tmp_path, "connect", "--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES
        )
    finally:
        daemon.close("stopped")

    assert status == connect.CONNECTED
    unit = tmp_path / "home" / ".config" / "systemd" / "user" / UNIT
    starts = [
        PROGRAM,
        "--config",
        str(tmp_path / "config.toml"),
        "--platform-url",
        BACKEND,
        "--platform-oauth-url",
        SIGN_IN_PAGES,
        "start",
    ]
    # Each word as a systemd unit holds it, which a Windows path is not as it is.
    assert (
        f"ExecStart={' '.join(install._systemd_word(word) for word in starts)}\n"
        in unit.read_text(encoding="utf-8")
    )
    assert systemd.did() == [
        "systemctl --user daemon-reload",
        f"systemctl --user enable --now {UNIT}",
    ]
    said = capsys.readouterr().out
    # After the program's own warning, which every command prints, and
    # which ends with an empty line whatever it says.
    assert said.startswith("WARNING: ")
    lines = said.split("\n\n", 1)[1].splitlines()
    assert lines == [
        connect.SAYS_WAITING_TO_CONNECT,
        connect.SAYS_CONNECTED,
    ]
    _names_no_part(lines)


def test_the_command_signs_in_at_the_address_it_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    systemd = _through_the_command_line(tmp_path, monkeypatch)
    systemd.no_manager = "Failed to connect to bus: No medium found"

    status = _main(
        tmp_path, "--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES, "connect"
    )

    assert status == connect.NOT_CONNECTED
    said = capsys.readouterr().out
    assert f"\n  {SIGN_IN_PAGES}/authorize?response_type=code&client_id=" in said
    assert f"redirect_uri=http%3A%2F%2Flocalhost%3A{PORT}%2Fcallback" in said
    # The browser it opened, a stand-in here, was opened on that address.
    (opened,) = _OPENED
    assert f"\n  {opened}\n" in said
    # The command that goes on from there names the same AutoGPT.
    start = shlex.join(
        [
            "autogpt-shim",
            "--config",
            str(tmp_path / "config.toml"),
            "--platform-url",
            BACKEND,
            "--platform-oauth-url",
            SIGN_IN_PAGES,
            "start",
        ]
    )
    assert said.endswith(f"\n  {start}\n")


@pytest.mark.parametrize(
    ("option", "does"),
    [("--platform-url", "connect to"), ("--platform-oauth-url", "sign in at")],
)
@pytest.mark.parametrize(
    "address",
    [
        "http://platform.example.com",
        "https://user:secret-value@platform.example.com",
        "https://platform.example.com:secret-value",
        "ftp://platform.example.com",
        "platform.example.com",
        "https://platform.example.com/?next=secret-value",
        "https://platform.example.com/#secret-value",
        "https://plat form.example.com",
        "",
    ],
)
@pytest.mark.parametrize("after_the_command", [True, False], ids=["after", "before"])
def test_an_address_autogpt_cannot_use_is_refused_by_the_name_of_its_option(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    option: str,
    does: str,
    address: str,
    after_the_command: bool,
) -> None:
    """As `--platform-url` and `--platform-oauth-url` are checked for every
    command (config), and before anything is signed in or started."""
    systemd = _through_the_command_line(tmp_path, monkeypatch)
    given = ["connect", option, address] if after_the_command else [option, address, "connect"]

    assert _main(tmp_path, *given) == connect.SETTING

    said = capsys.readouterr()
    assert said.err == (
        f"{option} is not an address AutoGPT can {does}. It has to start with https:// (or with "
        "http://, for an address on this computer itself) and hold no space, user name, "
        'password, "?" or "#". Nothing was signed in or started.\n'
    )
    # An address may hold a password: it is named by its option and not shown.
    assert "secret-value" not in said.out + said.err
    assert "Traceback" not in said.out + said.err
    assert systemd.calls == []
    assert not (tmp_path / "home" / ".config").exists()


@pytest.mark.parametrize(
    "address",
    [
        "https://backend.example.com",
        "http://localhost:8006",
        "http://127.0.0.1:8006",
        "http://[::1]:8006",
    ],
)
def test_an_address_the_other_commands_take_is_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, address: str
) -> None:
    systemd = _through_the_command_line(tmp_path, monkeypatch)
    systemd.no_manager = "Failed to connect to bus: No medium found"

    assert _main(tmp_path, "connect", "--platform-url", address) == connect.NOT_CONNECTED


def test_an_address_the_config_file_has_wrong_is_named_as_the_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _through_the_command_line(tmp_path, monkeypatch)
    (tmp_path / "config.toml").write_text(
        'platform_url = "http://platform.example.com"\n', encoding="utf-8"
    )

    assert _main(tmp_path, "connect") == connect.SETTING

    said = capsys.readouterr().err
    assert said.startswith("Configuration error (platform_url): ")
    assert "--platform-url" not in said


def test_a_session_of_one_chat_is_not_what_connect_is_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    systemd = _through_the_command_line(tmp_path, monkeypatch)

    assert _main(tmp_path, "--session-id", "chat-1", "connect") == connect.SETTING

    assert capsys.readouterr().err == (
        '"connect" is for this computer\'s own connection to AutoGPT, and a session_id is set '
        "(with --session-id, AUTOGPT_SHIM_SESSION_ID or in the config file), which ties it to "
        "one chat. Take it out, then run this again.\n"
    )
    assert systemd.calls == []


def test_a_setting_the_service_would_not_get_ends_it_before_the_sign_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """As `install` refuses them: the service starts without this
    terminal's environment, and would look for another AutoGPT's sign-in."""
    signed_in: list[object] = []
    systemd = _through_the_command_line(
        tmp_path, monkeypatch, sign_in=lambda flow, ask=None: signed_in.append(flow)
    )
    monkeypatch.setenv("AUTOGPT_SHIM_OAUTH_CLIENT_ID", "another-client")

    assert _main(tmp_path, "connect") == connect.SETTING

    assert capsys.readouterr().err == (
        "Configuration error: AUTOGPT_SHIM_OAUTH_CLIENT_ID is set in this terminal, but AutoGPT "
        "started at login doesn't get this terminal's settings, so it would look for another "
        f"AutoGPT's sign-in. Set it in {tmp_path / 'config.toml'} instead.\n"
    )
    assert signed_in == [] and systemd.calls == []


def test_a_relative_root_from_the_config_file_ends_it_before_the_sign_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    systemd = _through_the_command_line(tmp_path, monkeypatch)
    (tmp_path / "config.toml").write_text('allowed_root = "work"\n', encoding="utf-8")

    assert _main(tmp_path, "connect") == connect.SETTING

    assert "allowed_root in " in capsys.readouterr().err
    assert systemd.calls == []


def test_a_setting_of_this_terminal_the_service_will_not_see_is_noted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    systemd = _through_the_command_line(tmp_path, monkeypatch)
    systemd.no_manager = "Failed to connect to bus: No medium found"
    monkeypatch.setenv("AUTOGPT_SHIM_MAX_CONCURRENT", "2")
    # One the service is handed as an option is not noted.
    monkeypatch.setenv("AUTOGPT_SHIM_PLATFORM_URL", BACKEND)

    assert _main(tmp_path, "connect") == connect.NOT_CONNECTED

    said = capsys.readouterr().out
    assert (
        "Note: AUTOGPT_SHIM_MAX_CONCURRENT is set in this terminal, but AutoGPT started at "
        "login doesn't get this terminal's settings. Set it in "
        f"{tmp_path / 'config.toml'} to keep it.\n"
    ) in said
    assert "AUTOGPT_SHIM_PLATFORM_URL" not in said


def test_on_windows_it_says_that_autogpt_is_an_app_there_and_does_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    signed_in: list[object] = []
    systemd = _through_the_command_line(
        tmp_path,
        monkeypatch,
        platform="windows",
        sign_in=lambda flow, ask=None: signed_in.append(flow),
    )

    assert _main(tmp_path, "connect") == connect.NOT_CONNECTED

    assert capsys.readouterr().out.endswith(
        "\nOn Windows, AutoGPT is an app, which signs this computer in and starts at login by "
        "itself. Download it from the Local PC setup in AutoGPT. This command is for a Mac or a "
        "Linux computer.\n"
    )
    assert signed_in == [] and systemd.calls == []


def test_on_a_computer_it_has_no_start_at_login_for_it_gives_the_two_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    systemd = _through_the_command_line(tmp_path, monkeypatch, platform="freebsd")

    assert _main(tmp_path, "connect", config=False) == connect.NOT_CONNECTED

    assert capsys.readouterr().out.endswith(
        "\nAutoGPT can't set itself to start at login on this kind of computer (freebsd). Sign "
        "this computer in, then start it:\n  autogpt-shim auth\n  autogpt-shim start\n"
    )
    assert systemd.calls == []


def test_no_test_opens_a_real_browser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """tests/conftest.py puts a refusal in place of `webbrowser.open` for
    every test. The command has to open what is there when it runs: a
    browser it had kept from when its module was read is the real one, and
    a test of the command then opens a tab on the desktop of whoever runs
    the tests, for an address the test made up."""
    import webbrowser

    refusal = webbrowser.open
    with pytest.raises(pytest.fail.Exception, match="a test opened a real browser"):
        webbrowser.open("https://platform.example.com/")
    _through_the_command_line(tmp_path, monkeypatch)
    monkeypatch.setattr("webbrowser.open", refusal)

    # Not caught on its way out and said as a sign-in that did not finish.
    with pytest.raises(pytest.fail.Exception, match="a test opened a real browser: https://"):
        _main(tmp_path, "connect")


def test_the_real_service_manager_is_reached_only_through_the_runner_tests_stand_in_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """tests/conftest.py puts a runner that refuses in place of the real
    one for every test. `connect` must go through it and through nothing
    else: a `subprocess` call of its own would reach this account's systemd."""
    guard = install.run_command
    _through_the_command_line(tmp_path, monkeypatch)
    monkeypatch.setattr(install, "run_command", guard)

    with pytest.raises(AssertionError, match="a test reached the real service manager"):
        _main(tmp_path, "connect")


def test_the_command_is_typed_by_its_path_where_its_name_does_not_run_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Straight after a first install the terminal that ran the install
    script has no `autogpt-shim` on its PATH yet."""
    arguments = argparse.Namespace(
        config=tmp_path / "my config.toml",
        platform_url=BACKEND,
        platform_oauth_url=None,
        allowed_root=None,
        session_id=None,
    )
    home = "/home/alex person/.local/bin/autogpt-shim"
    monkeypatch.setattr(install, "resolve_shim_command", lambda: (home,))
    monkeypatch.setattr(connect, "_same_file", lambda one, other: one == other)

    monkeypatch.setattr("shutil.which", lambda name, path=None: None)
    not_on_path = connect._typed_with(arguments)("connect")
    monkeypatch.setattr("shutil.which", lambda name, path=None: "/usr/bin/autogpt-shim")
    another_first = connect._typed_with(arguments)("connect")
    monkeypatch.setattr("shutil.which", lambda name, path=None: home)
    on_path = connect._typed_with(arguments)("connect")

    options = ["--config", str(tmp_path / "my config.toml"), "--platform-url", BACKEND]
    assert shlex.split(not_on_path) == [home, *options, "connect"]
    assert another_first == not_on_path
    assert shlex.split(on_path) == ["autogpt-shim", *options, "connect"]


def test_the_requests_of_the_sign_in_are_not_logged_to_the_terminal() -> None:
    """Each would be a line that names the address the sign-in is
    exchanged at, between the lines a person reads."""
    loggers = [logging.getLogger(name) for name in ("httpx", "httpcore")]
    root = logging.getLogger()
    before = (root.level, [logger.level for logger in loggers])
    try:
        root.setLevel(logging.INFO)
        connect._quiet_the_request_log()
        assert [logger.level for logger in loggers] == [logging.WARNING, logging.WARNING]

        for logger in loggers:
            logger.setLevel(logging.NOTSET)
        root.setLevel(logging.DEBUG)
        connect._quiet_the_request_log()
        # Somebody asked for more: they get it.
        assert [logger.level for logger in loggers] == [logging.NOTSET, logging.NOTSET]
    finally:
        root.setLevel(before[0])
        for logger, level in zip(loggers, before[1], strict=True):
            logger.setLevel(level)


def test_the_words_it_says_name_no_part_of_the_program() -> None:
    said = [value for name, value in vars(connect).items() if name.startswith("SAYS_")]
    said += [connect.says_refused_address(option) for option in connect.ADDRESS_OPTIONS.values()]
    said += [connect.says_how_to_unlock(platform) for platform in ("darwin", "linux")]
    assert len(said) > 15

    _names_no_part(said)
    with pytest.raises(AssertionError):
        _names_no_part(["The shim daemon is not running."])
    _names_no_part(["Run: autogpt-shim connect"])


# ── The sign-in's own two hooks ──────────────────────────────────────────────


def _flow(tmp_path: Path) -> auth.OAuthFlow:
    """A sign-in whose callback listens on one port, which nothing else on
    this computer has: outside the registered range, so it tries no other."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])
    config = ShimConfig(
        platform_url="https://platform.example.com",
        oauth_redirect_port=port,
        allowed_root=tmp_path,
        audit_log_path=tmp_path / "audit.log",
    )
    return auth.OAuthFlow(config=config, token_store=auth.KeychainTokenStore(config))


def test_a_sign_in_that_is_handed_how_to_ask_prints_nothing_and_opens_no_browser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`connect` sends the person to the page in its own words, and opens
    no browser where there is no screen."""
    flow = _flow(tmp_path)
    stored: list[tuple[str, str]] = []
    asked: list[tuple[str, int]] = []

    async def exchanged(code: str, verifier: str, *, redirect_port: int | None = None) -> dict:
        return {"access_token": "access-secret", "refresh_token": "refresh-secret"}

    async def store(access: str, refresh: str) -> None:
        stored.append((access, refresh))

    def waited(server: Any, codes: list[str], errors: list[str], **_more: object) -> str:
        server.server_close()
        return "the-code"

    monkeypatch.setattr(flow, "_wait_for_callback", waited)
    monkeypatch.setattr(flow, "_exchange_code", exchanged)
    monkeypatch.setattr(flow.token_store, "store_tokens", store)
    monkeypatch.setattr(
        "webbrowser.open", lambda address: pytest.fail("a browser was opened for it")
    )

    flow.run(ask=lambda address, port: asked.append((address, port)))

    ((address, port),) = asked
    assert address.startswith("https://platform.example.com/auth/authorize?")
    assert f"redirect_uri=http%3A%2F%2Flocalhost%3A{port}%2Fcallback" in address
    assert stored == [("access-secret", "refresh-secret")]
    assert capsys.readouterr().out == ""


def test_a_sign_in_whose_asking_fails_lets_go_of_its_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl+C while `connect` says where to sign in, say. The wait that
    follows is what closes the port otherwise, and it is never reached."""
    flow = _flow(tmp_path)
    bind = flow._bind_callback_server
    # Kept here, as a traceback keeps it: a server nothing holds any longer
    # is closed by being collected, whatever the sign-in did.
    listening: list[Any] = []

    def bound(*, expected_state: str) -> Any:
        made = bind(expected_state=expected_state)
        listening.append(made[0])
        return made

    monkeypatch.setattr(flow, "_bind_callback_server", bound)

    def fails(address: str, port: int) -> None:
        assert listening[0].socket.fileno() != -1
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        flow.run(ask=fails)

    (server,) = listening
    assert server.socket.fileno() == -1
    assert server.companion is None or server.companion.socket.fileno() == -1


def test_auth_still_prints_the_address_and_opens_a_browser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    flow = _flow(tmp_path)
    opened: list[str] = []

    async def exchanged(code: str, verifier: str, *, redirect_port: int | None = None) -> dict:
        return {"access_token": "a", "refresh_token": "r"}

    async def store(access: str, refresh: str) -> None:
        return None

    def waited(server: Any, codes: list[str], errors: list[str], **_more: object) -> str:
        server.server_close()
        return "the-code"

    monkeypatch.setattr(flow, "_wait_for_callback", waited)
    monkeypatch.setattr(flow, "_exchange_code", exchanged)
    monkeypatch.setattr(flow.token_store, "store_tokens", store)
    monkeypatch.setattr("webbrowser.open", lambda address: opened.append(address) or True)

    flow.run()

    said = capsys.readouterr().out
    assert said.startswith("\nOpening browser for AutoGPT authentication...\n")
    assert f"If it doesn't open automatically, visit:\n  {opened[0]}\n" in said
    assert said.endswith("Authentication successful. Tokens stored in OS keychain.\n")


def test_a_wait_nobody_signs_in_during_ends_as_its_own_failure(tmp_path: Path) -> None:
    """Still the ValueError it was, for what catches that."""
    flow = _flow(tmp_path)
    server, codes, errors, _port = flow._bind_callback_server(expected_state="state")

    with pytest.raises(auth.SignInTimedOut, match="OAuth callback timed out") as ended:
        flow._wait_for_callback(server, codes, errors, timeout=0.05)

    assert isinstance(ended.value, ValueError)
    assert not isinstance(ended.value, auth.OAuthDenied)
    assert issubclass(auth.CallbackPortsBusy, RuntimeError)


@pytest.mark.parametrize(
    ("stored", "kept"),
    [(None, False), ("not a record", False), ("a record", True)],
    ids=["nothing", "what is no sign-in", "a sign-in"],
)
def test_whether_a_sign_in_is_kept_is_read_in_the_callers_own_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stored: str | None, kept: bool
) -> None:
    config = ShimConfig(platform_url="https://platform.example.com", allowed_root=tmp_path)
    store = auth.KeychainTokenStore(config)
    if stored == "a record":
        stored = store._record("access", "refresh")
    readers: list[threading.Thread] = []

    def read(service: str, name: str) -> str | None:
        readers.append(threading.current_thread())
        return stored

    monkeypatch.setattr("autogpt_local_executor.auth.keyring.get_password", read)

    assert store.signed_in() is kept

    assert readers == [threading.current_thread()]


# ── The real service managers, on a service of the test's own ────────────────

# These register a throwaway service with the OS, under a name no other
# has, so they run where that is expected: in CI, or where
# AUTOGPT_SHIM_TEST_SERVICE_MANAGER is 1. They hold the stand-ins above to
# what `systemctl --user` and `launchctl` do.
_real_manager = pytest.mark.skipif(
    not real_service_manager_asked_for(),
    reason="registers a throwaway service with the OS: runs in CI, or with "
    "AUTOGPT_SHIM_TEST_SERVICE_MANAGER=1",
)

# What the throwaway service runs: it writes down that it started, by its
# process, and then stays or ends at once with status 0.
_WRITES_DOWN_ITS_START = (
    "import os, time\n"
    "with open({starts!r}, 'a', encoding='utf-8') as file:\n"
    "    file.write(str(os.getpid()) + '\\n')\n"
    "{then}\n"
)


def _a_program(folder: Path, *, stays: bool) -> tuple[Path, Callable[[], list[str]]]:
    """A script for a service to run, and how to read the starts of it."""
    starts = folder / "starts"
    script = folder / "service.py"
    script.write_text(
        _WRITES_DOWN_ITS_START.format(starts=str(starts), then="time.sleep(3600)" if stays else ""),
        encoding="utf-8",
    )

    def started() -> list[str]:
        try:
            return starts.read_text(encoding="utf-8").split()
        except OSError:
            return []

    return script, started


def _until(holds: Callable[[], bool], what: str, seconds: float = 120) -> None:
    deadline = time.monotonic() + seconds
    while not holds():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.05)


def _really(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(argv),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=120,
        check=False,
    )


def _a_computer(platform: str, uid: int) -> connect.Computer:
    return connect.Computer(
        platform=platform, run=_REAL_RUN_COMMAND, say=lambda line: None, uid=uid
    )


@_real_manager
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="systemd is Linux's")
def test_real_systemd_takes_a_unit_starts_it_and_starts_it_again(tmp_path: Path) -> None:
    """What `connect` asks of `systemctl --user`, of the real one: whether
    the unit starts at login and runs, to take it and start it, and to
    start it again where its entry changed while it ran."""
    if _really(["systemctl", "--user", "show-environment"]).returncode != 0:
        pytest.skip("no systemd user manager to ask")
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if not runtime:
        pytest.skip("no XDG_RUNTIME_DIR to keep a throwaway unit in")
    unit = f"autogpt-shim-test-{uuid.uuid4().hex[:12]}.service"
    # The user manager reads units from here too, and it is gone at logout.
    unit_file = Path(runtime) / "systemd" / "user" / unit
    unit_file.parent.mkdir(parents=True, exist_ok=True)
    script, started = _a_program(tmp_path, stays=True)
    entry = connect.Entry(path=unit_file, text="", write=lambda: None)
    service = connect.Systemd(_a_computer("linux", os.getuid()), entry)
    service.unit = unit

    # A unit systemd has never heard of: it can be asked, and has nothing.
    nothing = service.look()
    assert nothing == connect.Service(reachable=True)

    unit_file.write_text(
        "[Service]\n"
        f'ExecStart="{sys.executable}" "{script}"\n'
        "[Install]\nWantedBy=default.target\n",
        encoding="utf-8",
    )
    try:
        assert service.start(nothing, entry_changed=True, live=False) is None
        _until(lambda: len(started()) == 1, "the unit to start")
        running = service.look()
        assert running == connect.Service(reachable=True, at_login=True, running=True)

        # Enabled and running, with the entry as it was: it is told nothing.
        assert service.start(running, entry_changed=False, live=True) is None
        # An entry that changed while it ran: it is started again.
        assert service.start(running, entry_changed=True, live=True) is None
        _until(lambda: len(started()) == 2, "the unit to be started again")
        assert service.start_again() is None
        _until(lambda: len(started()) == 3, "the unit to be started a third time")

        # Enabled and stopped, as after an end systemd doesn't restart.
        assert _really(["systemctl", "--user", "stop", unit]).returncode == 0
        stopped = service.look()
        assert stopped == connect.Service(reachable=True, at_login=True, running=False)
        assert service.start(stopped, entry_changed=False, live=False) is None
        _until(lambda: len(started()) == 4, "the stopped unit to start")
        assert len(set(started())) == 4
    finally:
        _really(["systemctl", "--user", "disable", "--now", unit])
        unit_file.unlink(missing_ok=True)
        _really(["systemctl", "--user", "daemon-reload"])


@_real_manager
@pytest.mark.skipif(sys.platform != "darwin", reason="launchd is macOS's")
def test_real_launchd_loads_an_agent_in_the_login_session_and_starts_it(tmp_path: Path) -> None:
    """What `connect` asks of `launchctl`, of the real one, in the session
    at the Mac's screen: to load an agent, which starts it; to start one
    that is loaded and not running; to load one again whose entry changed;
    and to move one that is loaded in the background session."""
    uid = os.getuid()
    if _really(["launchctl", "print", f"gui/{uid}"]).returncode != 0:
        pytest.skip("nobody is logged in at this Mac's screen as this account")
    label = f"co.agpt.shim.test-{uuid.uuid4().hex[:12]}"
    plist = tmp_path / f"{label}.plist"
    script, started = _a_program(tmp_path, stays=False)
    service = connect.Launchd(
        _a_computer("darwin", uid), connect.Entry(path=plist, text="", write=lambda: None)
    )
    service.label = label

    nothing = service.look()
    assert nothing == connect.Service(reachable=True)

    plist.write_bytes(
        plistlib.dumps(
            {
                "Label": label,
                "ProgramArguments": [sys.executable, str(script)],
                "RunAtLoad": True,
                # As the program's own entry: an end with 0 is not started again.
                "KeepAlive": {"SuccessfulExit": False},
            }
        )
    )
    try:
        # Loaded, which starts it (RunAtLoad).
        assert service.start(nothing, entry_changed=True, live=False) is None
        _until(lambda: len(started()) >= 1, "the agent to start")
        loaded = service.look()
        assert loaded == connect.Service(reachable=True, at_login=True)

        # Loaded and not running, having ended with 0: it is started.
        assert service.start(loaded, entry_changed=False, live=False) is None
        _until(lambda: len(started()) >= 2, "the loaded agent to be started")
        # An entry that changed: launchd lets go of it and loads it again.
        assert service.start(loaded, entry_changed=True, live=True) is None
        _until(lambda: len(started()) >= 3, "the agent to be loaded again")
        assert service.look() == connect.Service(reachable=True, at_login=True)
        assert service.start_again() is None
        _until(lambda: len(started()) >= 4, "the agent to be started again")

        # One loaded in the background session, as over SSH, is moved.
        assert _really(["launchctl", "bootout", f"gui/{uid}/{label}"]).returncode in (0, 36)
        _until(
            lambda: _really(["launchctl", "print", f"gui/{uid}/{label}"]).returncode != 0,
            "launchd to let go of the agent",
        )
        if _really(["launchctl", "bootstrap", f"user/{uid}", str(plist)]).returncode == 0:
            elsewhere = service.look()
            assert elsewhere == connect.Service(reachable=True, elsewhere=True)
            assert service.start(elsewhere, entry_changed=False, live=False) is None
            assert service.look() == connect.Service(reachable=True, at_login=True)
    finally:
        for session in (f"gui/{uid}", f"user/{uid}"):
            _really(["launchctl", "bootout", f"{session}/{label}"])


@_real_manager
@pytest.mark.skipif(sys.platform != "darwin", reason="launchd is macOS's")
def test_real_launchd_has_no_login_session_for_an_account_nobody_is_logged_in_as(
    tmp_path: Path,
) -> None:
    """What `connect` reads as nobody being logged in at the Mac's screen:
    launchd doesn't take the entry, and has no such session to print."""
    nobody = 399_999_999
    if _really(["launchctl", "print", f"gui/{nobody}"]).returncode == 0:
        pytest.skip("launchd has a login session for the account this test made up")
    label = f"co.agpt.shim.test-{uuid.uuid4().hex[:12]}"
    plist = tmp_path / f"{label}.plist"
    script, started = _a_program(tmp_path, stays=False)
    plist.write_bytes(
        plistlib.dumps({"Label": label, "ProgramArguments": [sys.executable, str(script)]})
    )
    service = connect.Launchd(
        _a_computer("darwin", nobody), connect.Entry(path=plist, text="", write=lambda: None)
    )
    service.label = label

    seen = service.look()
    assert seen == connect.Service(reachable=True)
    try:
        why = service.start(seen, entry_changed=True, live=False)
    finally:
        _really(["launchctl", "bootout", f"gui/{nobody}/{label}"])

    assert why == connect.NO_LOGIN_AT_THE_SCREEN
    assert started() == []
