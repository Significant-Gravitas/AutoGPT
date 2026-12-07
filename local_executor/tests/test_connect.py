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
import io
import json
import logging
import os
import plistlib
import re
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import keyring.errors
import pytest

from autogpt_local_executor import as_root, auth, cli, connect, install, local_state, supervise
from autogpt_local_executor.config import ShimConfig, environment_variable
from tests.connect_world import (
    ADDRESS,
    BACKEND,
    BY_HAND,
    FORMER_LABEL,
    LABEL,
    PORT,
    PROGRAM,
    SIGN_IN_PAGES,
    UID,
    UNIT,
    Systemd,
    World,
)
from tests.test_uninstall import real_service_manager_asked_for

# Before tests/conftest.py puts a refusal in its place for every test.
_REAL_RUN_COMMAND = install.run_command

# What no line a person reads may name: a part of the program, or what the
# sign-in is made of.
_PARTS = re.compile(r"shim|daemon|executor|token", re.IGNORECASE)
# What a line may hold of those words all the same: the command's own name,
# where a person has to type it or a file is named after it, the name of a
# setting's variable, and the names launchd knows the service by.
_NAMES = re.compile(
    r"autogpt-shim|autogpt-local-executor|AUTOGPT_SHIM_[A-Z_]+|co\.agpt\.shim|net\.autogpt\.shim"
)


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


def _a_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str) -> World:
    world = World(tmp_path / "home", platform)
    # A job launchd is waited for to let go of takes no time here either.
    monkeypatch.setattr(install, "_monotonic", world.clock)
    monkeypatch.setattr(install, "_sleep", world.clock.sleep)
    return world


@pytest.fixture
def linux(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    world = _a_world(tmp_path, monkeypatch, "linux")
    yield world
    _names_no_part(_without_the_tests_folder(world))


@pytest.fixture
def mac(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    world = _a_world(tmp_path, monkeypatch, "darwin")
    yield world
    _names_no_part(_without_the_tests_folder(world))


def _without_the_tests_folder(world: World) -> list[str]:
    """What it said, with the home folder as a word: pytest names a test's
    folder after the test, and a test may be about a daemon."""
    return [line.replace(str(world.home), "<home>") for line in world.said]


def _names_no_part(lines: Sequence[str]) -> None:
    """Every line a person reads says AutoGPT and this computer: never a
    part of the program. A command's name is there to be typed, and the
    address of the sign-in page is an address, whatever AutoGPT calls the
    permission it asks for in it."""
    for line in lines:
        if re.fullmatch(r"\s+https?://\S+", line):
            continue
        assert not _PARTS.search(_NAMES.sub("", line)), line


# What `connect` asks systemd, in one question, and what it tells it to do
# wherever something is left to do: all of it, each time.
_ASKED = (
    f"systemctl --user show --property=ActiveState,UnitFileState,NeedDaemonReload,MainPID {UNIT}"
)
_THE_WHOLE_OF_IT = [
    "systemctl --user daemon-reload",
    f"systemctl --user enable {UNIT}",
    f"systemctl --user restart {UNIT}",
]


def _unit(world: World) -> str:
    return (world.home / ".config" / "systemd" / "user" / UNIT).read_text(encoding="utf-8")


def test_systemd_is_told_each_step_for_the_unit_it_was_asked_about() -> None:
    """The steps name the unit this manager is for. The one test of a real
    systemd makes a unit of its own name, and telling systemd `install`'s
    name there enables a unit that does not exist."""
    told: list[str] = []

    def run(argv: Sequence[str], timeout: float) -> install.CommandResult:
        told.append(" ".join(argv))
        return install.CommandResult(returncode=0)

    computer = connect.Computer(platform="linux", run=run, say=lambda line: None, uid=UID)
    service = connect.Systemd(computer, _an_entry(Path("another.service")))
    service.unit = "another.service"

    assert service.start(connect.Service(reachable=True)) is None
    assert told == [
        "systemctl --user daemon-reload",
        "systemctl --user enable another.service",
        "systemctl --user restart another.service",
    ]


def test_what_install_prints_for_systemd_is_what_connect_tells_it(linux: World) -> None:
    """One list of steps (install.SYSTEMD_ACTIVATE_STEPS). `install` prints
    it as one line for a person to run, and `connect` tells systemd each
    step itself, in that order: a step added to one is added to both."""
    assert install.SYSTEMD_ACTIVATE == " && ".join(_THE_WHOLE_OF_IT)
    assert [
        " ".join(["systemctl", "--user", *step]) for step in install.SYSTEMD_ACTIVATE_STEPS
    ] == _THE_WHOLE_OF_IT
    # Each has its time and its sentence where it fails.
    assert [step[0] for step in install.SYSTEMD_ACTIVATE_STEPS] == list(connect.Systemd._STEPS)

    assert linux.connect() == connect.CONNECTED

    assert linux.systemd.did() == _THE_WHOLE_OF_IT


def test_the_minutes_a_sign_in_is_waited_for_are_the_waits_own() -> None:
    """The two sentences that give the time give the time the sign-in
    waits (auth.CALLBACK_TIMEOUT_SECONDS). With another wait, in a process
    of its own, they give that one."""
    assert connect.SIGN_IN_MINUTES * 60 == auth.CALLBACK_TIMEOUT_SECONDS
    assert f"for up to {connect.SIGN_IN_MINUTES} minutes..." in connect.SAYS_WAITING_FOR_SIGN_IN
    assert connect.SAYS_NOBODY_SIGNED_IN == (
        f"Nobody signed in within {connect.SIGN_IN_MINUTES} minutes."
    )
    with_another_wait = subprocess.run(
        [
            sys.executable,
            "-c",
            "import autogpt_local_executor.auth as auth\n"
            "auth.CALLBACK_TIMEOUT_SECONDS = 600.0\n"
            "from autogpt_local_executor import connect\n"
            "print(connect.SAYS_WAITING_FOR_SIGN_IN)\n"
            "print(connect.SAYS_NOBODY_SIGNED_IN)\n",
        ],
        cwd=Path(__file__).resolve().parent.parent,
        capture_output=True,
        text=True,
        check=True,
    )
    assert with_another_wait.stdout.splitlines() == [
        "Waiting for you to sign in there, for up to 10 minutes...",
        "Nobody signed in within 10 minutes.",
    ]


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
    # read it and turn it on; 3. and start it.
    assert (
        f"ExecStart={PROGRAM} --platform-url {BACKEND} --platform-oauth-url {SIGN_IN_PAGES} start\n"
        in _unit(linux)
    )
    assert linux.systemd.did() == _THE_WHOLE_OF_IT
    # What runs is what systemd runs, for the AutoGPT it was given.
    assert linux.systemd.runs == (BACKEND, linux.daemon.pid)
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
    # It asked systemd one thing and told it nothing.
    assert linux.systemd.calls == [_ASKED]
    assert (unit.read_bytes(), unit.stat().st_mtime_ns) == written
    # A computer that is connected is signed in: the keychain, which may
    # ask the person for a password, is not read.
    assert linux.keychain_read == 0
    assert linux.sign_in.times == 0 and linux.browser == []
    assert linux.daemon.starts == 1


def test_an_entry_that_holds_what_is_wanted_is_one_install_would_write(linux: World) -> None:
    """`connect` compares the file with what it would hold, and writes it
    only where they differ. Were the two to be rendered apart, no run would
    find the computer as it would have it, and every run would start
    AutoGPT again."""
    entry = linux.entry
    assert not entry.as_wanted

    entry.write()

    assert entry.as_wanted
    assert entry.path == linux.home / ".config" / "systemd" / "user" / UNIT


async def test_a_daemon_says_it_was_started_as_the_entry_starts_it(
    linux: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The name `connect` holds the service's daemon to is the one a real
    `autogpt-shim start` writes into its state when it is started with the
    entry's own arguments: the two are made by one function, from the
    config each comes to and the arguments each has."""
    linux.options = ("--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES)
    entry = linux.entry
    entry.write()
    started_with = shlex.split(
        next(
            line.removeprefix("ExecStart=")
            for line in _unit(linux).splitlines()
            if line.startswith("ExecStart=")
        )
    )
    assert started_with[0] == PROGRAM
    # As the program reads its own command line when the entry starts it.
    monkeypatch.setattr(sys, "argv", started_with)
    arguments = cli._build_parser().parse_args(started_with[1:])
    config = cli._build_config(arguments)

    class Ran:
        ended_why = "ended"

        def __init__(self, **given: Any) -> None:
            written.append(local_state.read(local_state.folder(config)))

        async def run(self) -> None:
            return None

    written: list[local_state.State | None] = []
    monkeypatch.setattr("autogpt_local_executor.daemon.ShimDaemon", Ran)
    monkeypatch.setattr("autogpt_local_executor.daemon.resolve_machine_id", lambda config: "m")

    assert await cli._cmd_start(config) == 0

    (state,) = written
    assert state is not None and state.live
    assert state.started_as == entry.started_as
    # Its last word says it as well.
    last = local_state.read(local_state.folder(config))
    assert last is not None and last.started_as == entry.started_as
    # And another AutoGPT, other arguments or another version is another name.
    other = ShimConfig(platform_url="https://other.example.com")
    name = local_state.name_of_a_start
    assert name(other, started_with[1:]) != entry.started_as
    assert name(config, [*started_with[1:-1], "--enable-shell", "start"]) != entry.started_as
    monkeypatch.setattr("autogpt_local_executor.packaged.release", lambda: "a-later-release")
    assert name(config, started_with[1:]) != entry.started_as


def _no_service_manager_is_asked(argv: Sequence[str], timeout: float) -> Any:
    raise AssertionError(f"no service manager is asked anything here: {argv}")


async def test_the_name_of_a_start_is_made_from_what_the_service_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With nothing stood in for the settings: the config file is read as
    the program reads it. `connect` is run in a terminal that has a
    setting of its own, which the service does not get, and names the
    entry's start from the file and the entry's options alone. A real
    `start` with those arguments, in the service's environment, writes
    that name. A setting changed in the file is another name."""
    config_file = tmp_path / "config.toml"
    config_file.write_text('display_name = "Office"\n', encoding="utf-8")
    home = tmp_path / "home"

    def entry() -> connect.Entry:
        return connect.wanted_entry(
            "linux",
            config_file,
            ("--platform-url", BACKEND),
            run=_no_service_manager_is_asked,
            home=home,
        )

    # In the terminal `connect` is run in.
    monkeypatch.setenv("AUTOGPT_SHIM_MAX_CONCURRENT", "7")
    monkeypatch.setenv("AUTOGPT_SHIM_DISPLAY_NAME", "As this terminal has it")
    wanted = entry()
    wanted.write()
    started_with = shlex.split(
        next(
            line.removeprefix("ExecStart=")
            for line in wanted.path.read_text(encoding="utf-8").splitlines()
            if line.startswith("ExecStart=")
        )
    )
    assert started_with == [
        PROGRAM,
        "--config",
        str(config_file),
        "--platform-url",
        BACKEND,
        "start",
    ]

    # As systemd starts it: with none of that terminal's settings.
    monkeypatch.delenv("AUTOGPT_SHIM_MAX_CONCURRENT")
    monkeypatch.delenv("AUTOGPT_SHIM_DISPLAY_NAME")
    monkeypatch.setattr(sys, "argv", started_with)
    config = cli._build_config(cli._build_parser().parse_args(started_with[1:]))
    assert config.display_name == "Office"

    class Ran:
        ended_why = "ended"

        def __init__(self, **given: Any) -> None:
            pass

        async def run(self) -> None:
            return None

    monkeypatch.setattr("autogpt_local_executor.daemon.ShimDaemon", Ran)
    # The start gives itself the computer's ID, as the real one does: the
    # name is made before that.
    monkeypatch.setattr(
        "autogpt_local_executor.daemon.resolve_machine_id",
        lambda config: setattr(config, "machine_id", "made-at-this-start") or "m",
    )

    assert await cli._cmd_start(config) == 0

    said = local_state.read(local_state.folder(config))
    assert said is not None
    assert (said.started_as, said.signs_in_as) == (wanted.started_as, wanted.signs_in_as)
    # The file as it is: the same name, however often it is asked.
    assert entry().started_as == wanted.started_as
    # A setting of the file's changed: the name this computer has in AutoGPT.
    config_file.write_text('display_name = "Workshop"\n', encoding="utf-8")
    changed = entry()
    assert changed.text == wanted.text
    assert changed.started_as != wanted.started_as
    assert changed.signs_in_as == wanted.signs_in_as


def test_settings_the_service_cannot_load_end_it_before_the_sign_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The config file holds a setting that can't be used, and this
    terminal a variable that sets it right. This run's own settings load;
    the service, which gets the file and no variable, would end at every
    start."""
    systemd = _through_the_command_line(tmp_path, monkeypatch)
    config_file = tmp_path / "config.toml"
    config_file.write_text("max_concurrent = 0\n", encoding="utf-8")
    monkeypatch.setenv("AUTOGPT_SHIM_MAX_CONCURRENT", "3")

    assert _main(tmp_path, "--config", str(config_file), "connect", config=False) == connect.SETTING

    said = capsys.readouterr()
    assert said.err.startswith(
        "Configuration error: AutoGPT started at login gets the config file and the options of "
        "this command, and nothing this terminal has set. With those alone its settings can't "
        "be used (max_concurrent: "
    )
    assert said.err.rstrip().endswith(f"Set what is missing in {config_file}.")
    assert _OPENED == [] and systemd.did() == []


def test_connected_to_another_autogpt_it_is_started_again_for_this_one(linux: World) -> None:
    """The entry names the AutoGPT to connect to, and systemd goes by what
    it read: the service that runs is started again with the new one."""
    linux.options = ("--platform-url", "https://first.example.com")
    linux.connected_before()
    # Its state is kept for each AutoGPT apart: of this one there is none.
    linux.options = ("--platform-url", BACKEND)

    assert linux.connect() == connect.CONNECTED

    assert f"--platform-url {BACKEND} start" in _unit(linux)
    assert linux.systemd.did() == _THE_WHOLE_OF_IT
    assert linux.systemd.runs == (BACKEND, linux.daemon.pid)
    assert not linux.daemons("https://first.example.com").runs
    assert linux.said[-1] == connect.SAYS_CONNECTED


def test_a_service_that_is_enabled_and_stopped_is_started(linux: World) -> None:
    """After a sign-in it lacked the service ended, and systemd doesn't
    start it again after that end (77)."""
    linux.connected_before()
    linux.daemon.stop("signed_out")
    linux.clock.sleep(3600)

    assert linux.connect() == connect.CONNECTED

    assert linux.systemd.did() == _THE_WHOLE_OF_IT
    assert linux.daemon.starts == 2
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
    # The new daemon takes a few seconds to write its first word: until
    # then its file holds the earlier one.
    linux.daemon.comes_to = [
        [(5.0, local_state.STARTING, None), (8.0, local_state.CONNECTED, None)]
    ]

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
        f'If the browser is on another computer, run "ssh -N -L {PORT}:localhost:{PORT} '
        '<this computer>" there first, and keep it open while you sign in.',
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
            auth.CallbackPortsBusy(41899, 41910),
            "The sign-in comes back to one of the ports 41899 to 41910 on this computer, and "
            "every one of them is in use.",
        ),
        # With `oauth_redirect_port` set, the ports that were tried: from
        # that one up, and that one alone where it is outside the ones
        # AutoGPT lets a sign-in come back to.
        (
            auth.CallbackPortsBusy(41905, 41910),
            "The sign-in comes back to one of the ports 41905 to 41910 on this computer, and "
            "every one of them is in use.",
        ),
        (
            auth.CallbackPortsBusy(42050, 42050),
            "The sign-in comes back to port 42050 on this computer, and it is in use.",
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
    ids=[
        "refused",
        "nobody signed in",
        "ports in use",
        "ports in use, from a port of the settings",
        "the settings' one port in use",
        "busy",
        "anything else",
    ],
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

# Of a computer that is not set to start at login, whose keychain could not
# be read: whether a sign-in is kept there is not known, and not said.
_NOT_SET_UP_AND_NOT_READ = (
    "AutoGPT is installed on this computer, and not set to start at login. Whether it is "
    "signed in can't be read until the keychain can be."
)


@pytest.mark.parametrize(
    ("problem", "says"),
    [
        (
            keyring.errors.NoKeyringError("No recommended backend was available."),
            [
                "No keychain can be reached from this terminal, and one is where AutoGPT keeps "
                "its sign-in. On Linux the keychain is the Secret Service, which GNOME Keyring "
                "and KWallet provide and a login at the computer's own desktop unlocks.",
                _NOT_SET_UP_AND_NOT_READ,
                "Run this from a terminal on that desktop, or set a keychain up, then run:",
            ],
        ),
        (
            keyring.errors.KeyringLocked("Failed to unlock the collection!"),
            [
                "This computer's keychain is locked, and it is where AutoGPT keeps its sign-in.",
                _NOT_SET_UP_AND_NOT_READ,
                "Unlock the keychain by logging in at this computer's own desktop, then run "
                "this again:",
            ],
        ),
        (
            RuntimeError("org.freedesktop.DBus.Error.ServiceUnknown: secret-value"),
            [
                "This computer's keychain could not be read (RuntimeError), and it is where "
                "AutoGPT keeps its sign-in. It may be locked.",
                _NOT_SET_UP_AND_NOT_READ,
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
        "keeps its sign-in. It may be waiting, on this computer's screen, for your password. "
        "If nothing there asks for one, the keychain may have only just been made, at this "
        "account's first login at the desktop: log out there and in again.",
        _NOT_SET_UP_AND_NOT_READ,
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
        "AutoGPT is installed and signed in on this computer, but this run could not set it to "
        "start at login or start it: the service manager that would start it (systemd's, for "
        f"your account) can't be reached from this terminal ({said}). That is usual in a "
        'container, and in a session that is no login of your own ("su", say).',
        "To connect this computer now, start AutoGPT yourself. It stays connected for as long "
        "as this runs:",
        "  autogpt-shim start",
    ]
    # No entry is left that nothing would ever start.
    assert not (linux.home / ".config").exists()
    assert linux.daemon.starts == 0


def test_a_connected_computer_with_no_service_manager_is_not_said_to_be_stopped_nor_by_hand(
    linux: World,
) -> None:
    """Somebody ran `autogpt-shim start` in a terminal, in a container say,
    and then pastes the card's command. What connects the computer runs,
    and is not told to be started. Whose it is, is not said: the service
    manager could not be asked, and from a session that can't reach it
    ("su") the service itself may be what connects the computer."""
    linux.systemd.no_manager = "Failed to connect to bus: No medium found"
    linux.by_hand()

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said == [
        "This computer is connected to AutoGPT now. Whether it connects by itself each time you "
        "log in could not be checked: the service manager that would start it (systemd's, for "
        "your account) can't be reached from this terminal (Failed to connect to bus: No "
        "medium found). That is usual in a container, and in a session that is no login of "
        'your own ("su", say).',
        "To check it and set it, run this again from a terminal of your own login, at this "
        "computer's desktop or over SSH:",
        "  autogpt-shim connect",
    ]
    # Connected is signed in: nobody is sent to a browser, or asked by a keychain.
    assert linux.keychain_read == 0 and linux.sign_in.times == 0
    assert linux.daemon.pid == BY_HAND and linux.daemon.runs


def test_a_computer_connected_by_hand_is_set_to_start_at_login_all_the_same(
    linux: World,
) -> None:
    """The service's own start finds the connection kept and ends (78), so
    what connects the computer is still the one started by hand. Both
    halves of the last line are true, and it does not say that the
    terminal can be closed: the one that connects it may run in it."""
    linux.by_hand()

    assert linux.connect() == connect.CONNECTED

    assert linux.systemd.did() == _THE_WHOLE_OF_IT
    assert linux.systemd.enabled
    assert linux.daemon.pid == BY_HAND and linux.daemon.runs
    assert linux.said == [
        connect.SAYS_WAITING_TO_CONNECT,
        "This computer is connected to AutoGPT now, by an AutoGPT that was started by hand, "
        "and is set to connect by itself each time you log in.",
    ]
    assert linux.keychain_read == 0


def test_on_a_mac_connected_by_hand_with_nobody_at_the_screen_it_says_so(mac: World) -> None:
    mac.launchd.login = False
    mac.by_hand()

    assert mac.connect() == connect.NOT_CONNECTED

    assert mac.said == [
        "This computer is connected to AutoGPT now, by an AutoGPT that was started by hand. "
        f"{_NEXT_LOGIN_NOT_CHECKED}"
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
    # The whole of it, and after the sign-in the whole of it again.
    assert linux.systemd.did() == [*_THE_WHOLE_OF_IT, *_THE_WHOLE_OF_IT]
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


def test_a_service_that_runs_and_has_said_nothing_is_not_said_not_to_run(linux: World) -> None:
    """The service manager runs it, and it has written nothing in its
    minute: on a Mac it was stopped in its first read of the keychain,
    which macOS was asking a person about. It was said not to run, with a
    log as the reason that held nothing."""
    linux.kept = True
    linux.daemon.read = lambda: None  # type: ignore[method-assign]

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said == [
        connect.SAYS_WAITING_TO_CONNECT,
        "AutoGPT is signed in on this computer and starts each time you log in, and it is "
        "running, but it has not connected yet and has not said why. To see how it is doing:",
        "  autogpt-shim status",
    ]
    assert linux.daemon.runs and linux.systemd.did() == _THE_WHOLE_OF_IT


def test_a_service_that_ended_without_a_word_is_said_not_to_run(linux: World) -> None:
    """Where the service manager says it does not run it, that is what is
    said, with the log, which is where a start that failed says why."""
    linux.kept = True
    linux.daemon.comes_to = [[]]

    def gone(_looks_before: int) -> None:
        if linux.daemon.starts:
            linux.daemon.pid = None

    linux.systemd.meanwhile = gone

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said == [
        connect.SAYS_WAITING_TO_CONNECT,
        "AutoGPT is signed in on this computer and starts each time you log in, but it is not "
        "running. Its log says why:",
        f"  {linux.log}",
    ]


def test_a_service_that_waits_for_the_keychain_is_said_to_and_not_to_keep_trying(
    mac: World,
) -> None:
    """The daemon's own word, where it has one: it is asking the keychain,
    and the keychain may be asking a person."""
    mac.kept = True
    mac.daemon.comes_to = [[(0.0, local_state.STARTING, local_state.KEYCHAIN)]]

    assert mac.connect() == connect.NOT_CONNECTED

    assert mac.said == [
        connect.SAYS_WAITING_TO_CONNECT,
        "AutoGPT is signed in on this computer and starts each time you log in, but it has not "
        'connected yet. It says: "Waiting for the keychain, which may be asking on this '
        "computer's screen whether AutoGPT may use it. AutoGPT connects once that is "
        'answered." To see how it is doing:',
        "  autogpt-shim status",
    ]


def test_a_keychain_that_is_answered_within_the_minute_ends_in_the_approved_line(
    mac: World,
) -> None:
    mac.kept = True
    mac.daemon.comes_to = [
        [(0.0, local_state.STARTING, local_state.KEYCHAIN), (20.0, local_state.CONNECTED, None)]
    ]

    assert mac.connect() == connect.CONNECTED

    assert mac.said == [connect.SAYS_WAITING_TO_CONNECT, connect.SAYS_CONNECTED]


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
    # It keeps AutoGPT running after a logout. It does not carry it over
    # a restart: on the computer this was run on, the keychain stayed
    # locked until somebody logged in at the desktop.
    after_a_restart = (
        "After this computer restarts, AutoGPT connects once its keychain is unlocked. A "
        "desktop's own keychain is unlocked by logging in at the desktop."
    )
    assert linux.said[1:] == [connect.SAYS_CONNECTED, *([note, after_a_restart] if noted else [])]
    asked = [call for call in linux.systemd.calls if call.startswith("loginctl")]
    assert bool(asked) is ("SSH_CONNECTION" in environ)


def test_a_setting_only_this_terminal_has_is_named(linux: World) -> None:
    linux.kept = True
    linux.notes = ("Note: AUTOGPT_SHIM_MAX_CONCURRENT is set in this terminal.",)

    assert linux.connect() == connect.CONNECTED

    assert linux.said[0] == linux.notes[0]


# ── macOS ────────────────────────────────────────────────────────────────────

# With nobody logged in at the Mac's screen, launchd has no login session
# to say whether it keeps the job off: that it starts at the next login
# there is not promised.
_NEXT_LOGIN_NOT_CHECKED = (
    "Its start-at-login entry is written. Whether launchd starts it the next time you log in "
    "at this Mac's screen could not be checked: launchd did not say whether it was told to "
    f"keep it off (Could not find domain for user gui: {UID}). Run this again after that login "
    "to be sure."
)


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
    # Loaded there with what the entry holds, and run as launchd's own.
    assert mac.launchd.loaded == {f"gui/{UID}": entry["ProgramArguments"]}
    assert mac.launchd.runs == (f"gui/{UID}", BACKEND, mac.daemon.pid)
    assert mac.browser == [ADDRESS]
    assert mac.said[-2:] == [connect.SAYS_WAITING_TO_CONNECT, connect.SAYS_CONNECTED]


def test_on_a_mac_a_second_run_changes_nothing_and_says_so(mac: World) -> None:
    mac.connected_before()
    written = (_plist(mac).read_bytes(), _plist(mac).stat().st_mtime_ns)

    assert mac.connect() == connect.CONNECTED

    assert mac.said == [connect.SAYS_ALREADY_CONNECTED]
    # It asked launchd three things and told it nothing: whether the job
    # is loaded in each session, and whether it is turned off.
    assert mac.launchd.calls == [
        f"launchctl print gui/{UID}/{LABEL}",
        f"launchctl print user/{UID}/{LABEL}",
        f"launchctl print-disabled gui/{UID}",
    ]
    assert (_plist(mac).read_bytes(), _plist(mac).stat().st_mtime_ns) == written
    assert mac.keychain_read == 0


def test_on_a_mac_a_job_that_is_loaded_and_not_running_is_loaded_again(mac: World) -> None:
    """It ended for a sign-in it lacked, and launchd doesn't start it
    again by itself after that (`start` ends 0 for it there). It is not
    started as it stands: launchd would start it as it was loaded,
    whatever its file says since. It is let go of and loaded from the file."""
    mac.connected_before()
    mac.daemon.stop("signed_out")
    mac.clock.sleep(60)

    assert mac.connect() == connect.CONNECTED

    assert mac.launchd.did() == [
        f"launchctl bootout gui/{UID}/{LABEL}",
        f"launchctl enable gui/{UID}/{LABEL}",
        f"launchctl bootstrap gui/{UID} {_plist(mac)}",
    ]
    assert mac.daemon.starts == 2


def test_on_a_mac_nobody_is_logged_in_at_it_starts_at_the_next_login_there(mac: World) -> None:
    """Over SSH, with nobody at the screen: launchd has no session to load
    the entry in. The entry is written, and launchd loads it at that login."""
    mac.kept = True
    mac.launchd.login = False

    assert mac.connect() == connect.NOT_CONNECTED

    assert _plist(mac).is_file()
    assert mac.said == [
        "AutoGPT is installed and signed in on this Mac. It is not running now: nobody is "
        "logged in at this Mac's screen as you, and that login is where it runs. "
        f"{_NEXT_LOGIN_NOT_CHECKED}",
        connect.SAYS_START_IT_YOURSELF,
        "  autogpt-shim start",
    ]
    assert mac.daemon.starts == 0


def test_on_a_mac_what_launchd_says_of_an_entry_it_does_not_take_is_quoted(mac: World) -> None:
    mac.kept = True
    mac.launchd.refuses["bootstrap"] = (5, "Bootstrap failed: 5: Input/output error")

    assert mac.connect() == connect.NOT_CONNECTED

    # Its entry is in place and launchd does not keep it off, which is
    # asked after the step that failed: only the start now did not happen.
    assert mac.said[0] == (
        "AutoGPT is installed and signed in on this Mac and set to start at login, but it "
        "could not be started now: launchd said: Bootstrap failed: 5: Input/output error"
    )
    assert mac.said[1:] == [connect.SAYS_START_IT_YOURSELF, "  autogpt-shim start"]


def test_on_a_mac_with_no_launchctl_it_says_launchd_could_not_be_asked(mac: World) -> None:
    mac.kept = True
    mac.launchd.missing = True

    assert mac.connect() == connect.NOT_CONNECTED

    assert mac.said[0] == (
        "AutoGPT is installed and signed in on this Mac, but this run could not set it to "
        "start at login or start it: launchd, which would start it, could not be asked "
        "(`launchctl` was not found on PATH)."
    )
    assert not _plist(mac).exists()


def test_on_a_mac_one_loaded_in_the_background_session_is_moved_to_the_login(mac: World) -> None:
    """Loaded over SSH with `launchctl load`, it runs where there is no
    keychain and no screen."""
    mac.connected_before()
    launchd = mac.launchd
    launchd.loaded[f"user/{UID}"] = launchd.loaded.pop(f"gui/{UID}")
    assert launchd.runs is not None
    launchd.runs = (f"user/{UID}", *launchd.runs[1:])

    assert mac.connect() == connect.CONNECTED

    assert launchd.did() == [
        f"launchctl bootout user/{UID}/{LABEL}",
        f"launchctl enable gui/{UID}/{LABEL}",
        f"launchctl bootstrap gui/{UID} {_plist(mac)}",
    ]
    assert set(launchd.loaded) == {f"gui/{UID}"}
    assert launchd.runs == (f"gui/{UID}", mac.address, mac.daemon.pid)


def test_on_a_mac_an_entry_that_changed_is_loaded_again(mac: World) -> None:
    mac.options = ("--platform-url", "https://first.example.com")
    mac.connected_before()
    mac.options = ("--platform-url", BACKEND)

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
    # After the sign-in the whole of it again: let go of, turned on, loaded.
    assert mac.launchd.did()[-3:] == [
        f"launchctl bootout gui/{UID}/{LABEL}",
        f"launchctl enable gui/{UID}/{LABEL}",
        f"launchctl bootstrap gui/{UID} {_plist(mac)}",
    ]
    assert mac.daemon.starts == 2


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
        "AutoGPT is installed on this Mac, and not set to start at login. Whether it is signed "
        "in can't be read until the keychain can be.",
        "Unlock the keychain by logging in at this Mac's screen, or in this terminal with "
        '"security unlock-keychain", then run this again:',
        "  autogpt-shim connect",
    ]
    assert mac.launchd.did() == []
    assert not _plist(mac).exists()


# ── What it must not take for done ───────────────────────────────────────────
#
# The reproductions of the review of pull request #17819, each red on the
# code as it was reviewed. One family: `connect` took what is on disk, or
# that a daemon's state says "connected", for what the service manager
# runs. Its two promises are "connected now, to the AutoGPT this run was
# given" and "connects by itself at each login", and each is read from the
# thing that makes it true: the daemon's own word of what it was started
# as, and what the service manager says it has read, has enabled and runs.

FIRST = "https://first.example.com"


def _connected_to(world: World, address: str) -> None:
    """What both promises come to: the service manager runs a daemon for
    that AutoGPT, as its own process, and that daemon says it is connected."""
    daemon = world.daemons(address)
    state = daemon.read()
    assert state is not None and state.connected, (address, state, world.said)
    runs = world.manager.runs
    assert runs is not None and runs[-2:] == (address, daemon.pid), (runs, daemon.pid)


# ── A. Written is not applied ────────────────────────────────────────────────


def test_an_entry_that_is_written_and_was_never_read_is_read_and_started(linux: World) -> None:
    """`install` for another AutoGPT writes the entry and no more. The file
    then says B while systemd still has A's unit, and runs it."""
    linux.options = ("--platform-url", FIRST)
    linux.connected_before()
    linux.options = ("--platform-url", BACKEND)
    linux.entry.write()
    assert linux.entry.as_wanted

    assert linux.connect() == connect.CONNECTED, linux.said

    _connected_to(linux, BACKEND)
    assert not linux.daemons(FIRST).runs


def test_a_run_after_a_reload_that_failed_reads_the_entry_and_starts_it(linux: World) -> None:
    """The first run wrote B's entry, and systemd then did not read it. A
    second run has to finish what the first could not: nothing it finds on
    disk says that it was done."""
    linux.options = ("--platform-url", FIRST)
    linux.connected_before()
    linux.options = ("--platform-url", BACKEND)
    linux.systemd.refuses["daemon-reload"] = "Failed to reload daemon: Connection timed out"
    assert linux.connect() == connect.NOT_CONNECTED
    assert linux.entry.as_wanted
    del linux.systemd.refuses["daemon-reload"]
    linux.forget()

    assert linux.connect() == connect.CONNECTED, linux.said

    _connected_to(linux, BACKEND)


def test_an_autogpt_changed_inside_the_config_file_is_the_one_started(
    linux: World, tmp_path: Path
) -> None:
    """The entry names the config file, and not what the file names. So
    its text is the same before and after, and the service goes on with
    the AutoGPT it read when it started."""
    linux.config_path = tmp_path / "config.toml"
    linux.config_path.write_text("", encoding="utf-8")
    linux.config_file_names = FIRST
    linux.connected_before()
    unit = (linux.home / ".config" / "systemd" / "user" / UNIT).read_text(encoding="utf-8")
    linux.config_file_names = BACKEND
    assert linux.entry.as_wanted and linux.entry.text == unit

    assert linux.connect() == connect.CONNECTED, linux.said

    _connected_to(linux, BACKEND)
    assert not linux.daemons(FIRST).runs


def test_on_a_mac_a_job_that_could_not_be_unloaded_is_not_started_as_it_was_loaded(
    mac: World,
) -> None:
    """The first run wrote B's entry and launchd did not let go of A's
    job. A second run finds B's file and a job that is loaded: A's, which
    is what launchd starts when it is told to start "it"."""
    mac.options = ("--platform-url", FIRST)
    mac.connected_before()
    mac.options = ("--platform-url", BACKEND)
    mac.launchd.refuses["bootout"] = (5, "Boot-out failed: 5: Input/output error")
    assert mac.connect() == connect.NOT_CONNECTED
    assert mac.entry.as_wanted
    del mac.launchd.refuses["bootout"]
    # A's daemon ends meanwhile: loaded, and not running.
    mac.daemons(FIRST).stop("signed_out")
    mac.forget()

    assert mac.connect() == connect.CONNECTED, mac.said

    assert mac.launchd.loaded[f"gui/{UID}"][1:3] == ["--platform-url", BACKEND]
    _connected_to(mac, BACKEND)
    assert mac.daemons(FIRST).starts == 1


def test_a_service_of_an_earlier_version_is_started_again_as_this_one(linux: World) -> None:
    """The install put a newer build in place, and what runs was started
    before it: connected, and not what this run would start."""
    linux.connected_before()
    linux.daemon.started_as = "what an earlier version says, or nothing"

    assert linux.connect() == connect.CONNECTED, linux.said

    assert linux.daemon.starts == 2
    _connected_to(linux, linux.address)
    assert linux.daemon.read().started_as == linux.entry.started_as


def test_an_entry_another_install_wrote_and_systemd_read_is_written_again(linux: World) -> None:
    """What runs is as this run would start it, and systemd has read the
    unit as its file is. But the file is another AutoGPT's by now (an
    `install` for it, and a reload): the next login starts that one."""
    linux.connected_before()
    wanted = linux.entry.text
    linux.options = ("--platform-url", FIRST)
    another = linux.entry.text
    linux.options = ()
    assert another != wanted
    linux.systemd.file.write_text(another, encoding="utf-8")
    linux.systemd.read = another

    assert linux.connect() == connect.CONNECTED

    assert linux.systemd.file.read_text(encoding="utf-8") == wanted
    assert linux.systemd.did() == _THE_WHOLE_OF_IT
    assert linux.said[-1] == connect.SAYS_CONNECTED
    _connected_to(linux, linux.address)


def test_a_unit_systemd_has_not_read_as_its_file_is_now_is_read(linux: World) -> None:
    """Everything else is as this run would have it. What systemd would
    start, at a login or after a crash, is what it read before."""
    linux.connected_before()
    assert linux.systemd.read is not None
    linux.systemd.read += "# as it was when systemd read it\n"

    assert linux.connect() == connect.CONNECTED

    assert linux.systemd.did() == _THE_WHOLE_OF_IT
    assert linux.systemd.read == linux.entry.text
    assert connect.SAYS_ALREADY_CONNECTED not in linux.said
    assert linux.said[-1] == connect.SAYS_CONNECTED


def test_a_daemon_started_by_hand_as_the_entry_starts_it_is_not_taken_for_the_services(
    linux: World,
) -> None:
    """Typed as the entry has it, a daemon says it was started as the
    entry would start it. What tells it from the service's is its
    process: the one systemd runs is another."""
    linux.connected_before()
    daemon = linux.daemon
    as_the_entry = daemon.started_as
    daemon.stop()
    daemon.comes_to = [[(0.0, local_state.CONNECTED, None)]]
    daemon.start(BY_HAND, as_the_entry)
    # The unit's own start, on its way out: one is connected already.
    linux.systemd.another_process = 5150
    linux.forget()

    assert linux.connect() == connect.CONNECTED

    assert linux.systemd.did() == _THE_WHOLE_OF_IT
    assert linux.said == [connect.SAYS_WAITING_TO_CONNECT, connect.SAYS_BY_HAND_AND_AT_LOGIN]
    assert daemon.pid == BY_HAND and daemon.runs


def test_on_a_mac_a_job_that_is_loaded_in_the_background_session_as_well_is_let_go_of_there(
    mac: World,
) -> None:
    """Loaded and connected in the login session, as this run would have
    it, and loaded once more over SSH, in the background session: two
    that launchd starts for one computer."""
    mac.connected_before()
    launchd = mac.launchd
    launchd.loaded[f"user/{UID}"] = list(launchd.loaded[f"gui/{UID}"])

    assert mac.connect() == connect.CONNECTED

    assert set(launchd.loaded) == {f"gui/{UID}"}
    assert f"launchctl bootout user/{UID}/{LABEL}" in launchd.did()
    assert mac.said[-1] == connect.SAYS_CONNECTED
    _connected_to(mac, mac.address)


# ── B. What was seen before a long wait ──────────────────────────────────────


def _ends_while_the_person_signs_in(world: World) -> None:
    """The service runs, with no sign-in to connect with: its daemon ends
    half a minute in, and the person takes two minutes to sign in."""
    world.connected_before()
    world.kept = False
    world.daemon.comes_to = [
        world.daemon.comes_to[0],
        [(0.0, local_state.STARTING, None), (30.0, local_state.STOPPED, "signed_out")],
        [(0.0, local_state.STARTING, None), (1.0, local_state.CONNECTED, None)],
    ]
    # As at a login: the service manager starts what it has.
    if world.platform == "darwin":
        world.launchd.start(f"gui/{UID}")
    else:
        world.systemd.start()
    world.forget()
    world.sign_in.meanwhile = lambda: world.clock.sleep(120)


def test_a_service_that_ended_while_the_person_signed_in_is_started(linux: World) -> None:
    _ends_while_the_person_signs_in(linux)

    assert linux.connect() == connect.CONNECTED, linux.said

    assert linux.sign_in.times == 1
    assert linux.daemon.starts == 3
    _connected_to(linux, linux.address)


def test_on_a_mac_a_job_that_ended_while_the_person_signed_in_is_started(mac: World) -> None:
    _ends_while_the_person_signs_in(mac)

    assert mac.connect() == connect.CONNECTED, mac.said

    assert mac.sign_in.times == 1
    assert mac.daemon.starts == 3
    _connected_to(mac, mac.address)


def test_a_service_that_runs_without_the_sign_in_just_made_is_started_again(linux: World) -> None:
    """It runs as this run would start it, and was started before the
    person signed in: it ends for the lack of a sign-in, or goes on
    without one. It is started again, not waited for."""
    linux.connected_before()
    linux.daemon.comes_to = [
        linux.daemon.comes_to[0],
        [(0.0, local_state.CONNECTING, "retrying")],
        [(0.0, local_state.STARTING, None), (1.0, local_state.CONNECTED, None)],
    ]
    linux.systemd.start()
    linux.forget()
    linux.kept = False

    assert linux.connect() == connect.CONNECTED

    assert linux.sign_in.times == 1
    assert linux.systemd.did() == _THE_WHOLE_OF_IT
    assert linux.daemon.starts == 3
    assert linux.said[-1] == connect.SAYS_CONNECTED


# ── D. macOS: do no harm ─────────────────────────────────────────────────────


def test_on_a_mac_nobody_is_at_what_runs_in_the_background_is_left_running(mac: World) -> None:
    """Over SSH, with nobody logged in at the screen. The job in the
    background session is all that connects this Mac, and the login
    session it is to move to is not there to take it."""
    mac.connected_before()
    launchd = mac.launchd
    launchd.loaded[f"user/{UID}"] = launchd.loaded.pop(f"gui/{UID}")
    assert launchd.runs is not None
    launchd.runs = (f"user/{UID}", *launchd.runs[1:])
    launchd.login = False
    process = mac.daemon.pid

    status = mac.connect()

    assert [call for call in launchd.calls if "bootout" in call] == []
    assert mac.daemon.runs and mac.daemon.pid == process
    state = mac.daemon.read()
    assert state is not None and state.connected
    assert status == connect.NOT_CONNECTED
    assert not any("by hand" in line for line in mac.said), mac.said


def test_on_a_mac_an_earlier_entry_that_cannot_be_removed_keeps_this_one_from_loading(
    mac: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`install` leaves the earlier version's entry in place where it
    can't remove it, and says so in a note. Loaded beside it, this one
    makes two that start at each login."""
    mac.kept = True
    former = mac.launchd.former_file
    former.parent.mkdir(parents=True)
    former.write_text("<plist/>", encoding="utf-8")
    unlink = Path.unlink

    def refused(path: Path, missing_ok: bool = False) -> None:
        if path == former:
            raise PermissionError(1, "Operation not permitted", str(path))
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", refused)

    assert mac.connect() == connect.NOT_CONNECTED

    assert [call for call in mac.launchd.did() if "bootstrap" in call] == [], mac.launchd.did()
    assert mac.daemon.starts == 0
    assert any("Operation not permitted" in line for line in mac.said), mac.said
    # Nor is it left beside the earlier one for the next login to load
    # both: there was none of this version's before, and there is none now.
    assert former.is_file() and not mac.launchd.file.exists()


def test_on_a_mac_a_job_that_is_turned_off_and_still_loaded_is_turned_on(mac: World) -> None:
    """`launchctl disable` leaves a loaded job running until the login
    ends, and keeps it from loading at the next one."""
    mac.connected_before()
    mac.launchd.off = True

    status = mac.connect()

    assert not mac.launchd.off, mac.said
    assert status == connect.CONNECTED
    assert f"launchctl enable gui/{UID}/{LABEL}" in mac.launchd.did()
    assert mac.said[-1] == connect.SAYS_CONNECTED


def test_a_service_that_does_not_start_again_is_not_said_to_be_started_by_hand(
    linux: World,
) -> None:
    """The daemon that is connected is the service manager's own: its
    process is the one systemd runs."""
    linux.options = ("--platform-url", BACKEND)
    linux.connected_before()
    # The same AutoGPT, with something of its entry changed.
    linux.options = ("--platform-url", BACKEND, "--platform-oauth-url", "https://b.example/auth")
    linux.systemd.refuses["restart"] = "Job for autogpt-shim.service failed."

    assert linux.connect() == connect.NOT_CONNECTED

    assert not any("by hand" in line for line in linux.said), linux.said
    # systemd turned it on and then did not start it: both are said, as
    # systemd has them after the step that failed.
    assert linux.said[0] == (
        "AutoGPT is installed and signed in on this computer and set to start at login, but it "
        "could not be started now: systemd did not start it. It said: Job for "
        "autogpt-shim.service failed."
    )


def test_a_connected_computer_a_step_failed_on_is_said_to_be_connected_and_not_told_to_start(
    linux: World,
) -> None:
    """Connected as an earlier run started it, and systemd does not read
    the entry this run wrote. What ran still runs, and is the service's
    own: it is not told to be started, nor said to be started by hand."""
    linux.options = ("--platform-url", BACKEND)
    linux.connected_before()
    linux.options = ("--platform-url", BACKEND, "--platform-oauth-url", "https://b.example/auth")
    linux.systemd.refuses["daemon-reload"] = "Access denied"

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said == [
        "This computer is connected to AutoGPT now, but it could not be set to start at login: "
        "systemd did not read the new entry. It said: Access denied"
    ]
    assert linux.daemon.starts == 1 and linux.daemon.runs


def test_on_a_mac_an_earlier_version_that_may_still_run_is_looked_for_at_every_start(
    mac: World,
) -> None:
    """Also where this run writes no entry: nothing is unloaded, and this
    one is not loaded again beside what may be running. The computer is
    connected, by launchd's own job, and that is what is said."""
    mac.connected_before()
    mac.launchd.former_file.write_text("<plist/>", encoding="utf-8")
    mac.launchd.former_cannot_be_asked = True

    assert mac.connect() == connect.NOT_CONNECTED

    assert mac.launchd.did() == []
    assert mac.daemon.starts == 1 and mac.daemon.runs
    # Its entry was taken away, so what a login starts is this version
    # alone: that half holds, and is said with what was left undone.
    assert not mac.launchd.former_file.exists()
    assert mac.said == [
        "This computer is connected to AutoGPT now, and is set to connect by itself each time "
        "you log in, but this run did not finish: an earlier version of AutoGPT that starts at "
        "login may still be running, and the two would run together: `launchctl print "
        f"gui/{UID}/{FORMER_LABEL}` did not finish within 10 s. Stop it with: launchctl bootout "
        f"gui/$(id -u)/{FORMER_LABEL}"
    ]


def test_on_a_mac_nobody_is_at_says_what_connects_it_was_left_running(mac: World) -> None:
    mac.connected_before()
    launchd = mac.launchd
    launchd.loaded[f"user/{UID}"] = launchd.loaded.pop(f"gui/{UID}")
    assert launchd.runs is not None
    launchd.runs = (f"user/{UID}", *launchd.runs[1:])
    launchd.login = False

    assert mac.connect() == connect.NOT_CONNECTED

    assert mac.said == [
        "This computer is connected to AutoGPT now, and what connects it was left running: "
        "nobody is logged in at this Mac's screen as you, and that login is where AutoGPT's "
        f"own start loads it. {_NEXT_LOGIN_NOT_CHECKED}"
    ]
    assert launchd.did() == []


def test_on_a_mac_nobody_is_at_an_earlier_version_that_runs_is_left_running(mac: World) -> None:
    """A Mac set up over SSH by an earlier version: its job runs in the
    background session. Writing this version's entry takes the earlier
    one away (`install`), and with nobody logged in at the screen nothing
    would take its place: the Mac would lose what connects it."""
    mac.kept = True
    launchd = mac.launchd
    launchd.login = False
    launchd.former = {f"user/{UID}"}
    launchd.former_file.parent.mkdir(parents=True)
    launchd.former_file.write_text("<plist/>", encoding="utf-8")

    assert mac.connect() == connect.NOT_CONNECTED

    # Nothing was told to launchd, and nothing written or removed.
    assert launchd.did() == []
    assert launchd.former == {f"user/{UID}"}
    assert launchd.former_file.read_text(encoding="utf-8") == "<plist/>"
    assert not launchd.file.exists()
    assert mac.said == [
        "An earlier version of AutoGPT is running on this Mac, and was left as it is. This "
        "version starts where you are logged in at the Mac's screen, and nobody is logged in "
        "there as you, so it could not take the earlier one's place. Log in at the screen, "
        "then run this again:",
        "  autogpt-shim connect",
    ]


def test_on_a_mac_an_earlier_version_that_runs_is_left_where_launchd_gives_no_answer(
    mac: World,
) -> None:
    """launchd does not say whether somebody is logged in at the screen.
    That is no yes: the earlier version, which runs in the background
    session, is not unloaded for an entry that may load nowhere."""
    mac.kept = True
    launchd = mac.launchd
    launchd.session_cannot_be_asked = True
    launchd.former = {f"user/{UID}"}
    launchd.former_file.parent.mkdir(parents=True)
    launchd.former_file.write_text("<plist/>", encoding="utf-8")

    assert mac.connect() == connect.NOT_CONNECTED

    assert launchd.did() == []
    assert launchd.former == {f"user/{UID}"} and launchd.former_file.is_file()
    assert not launchd.file.exists()
    assert mac.said == [
        "An earlier version of AutoGPT is running on this Mac, and was left as it is. This "
        "version starts where you are logged in at the Mac's screen, and launchd could not be "
        f"asked whether you are (`launchctl print gui/{UID}` did not finish within 10 s), so "
        "nothing was put in the earlier one's place. Run this again:",
        "  autogpt-shim connect",
    ]


def test_on_a_mac_nobody_is_at_an_earlier_versions_entry_that_runs_nothing_is_replaced(
    mac: World,
) -> None:
    """Its entry is there and launchd has nothing of it loaded: nothing
    that runs is lost by taking the entry away, and this version's is
    written for the next login at the screen."""
    mac.kept = True
    launchd = mac.launchd
    launchd.login = False
    launchd.former_file.parent.mkdir(parents=True)
    launchd.former_file.write_text("<plist/>", encoding="utf-8")

    assert mac.connect() == connect.NOT_CONNECTED

    assert not launchd.former_file.exists()
    assert launchd.file.is_file()
    assert launchd.did() == []
    assert mac.said[0] == (
        "AutoGPT is installed and signed in on this Mac. It is not running now: nobody is "
        "logged in at this Mac's screen as you, and that login is where it runs. "
        f"{_NEXT_LOGIN_NOT_CHECKED}"
    )


def test_on_a_mac_an_earlier_version_that_may_still_run_keeps_this_one_from_loading(
    mac: World,
) -> None:
    """launchd can't be asked about the earlier version's job, and its
    entry is there: it may be running, and this one is not loaded beside it."""
    mac.kept = True
    mac.launchd.former_file.parent.mkdir(parents=True)
    mac.launchd.former_file.write_text("<plist/>", encoding="utf-8")
    mac.launchd.former_cannot_be_asked = True

    assert mac.connect() == connect.NOT_CONNECTED

    assert [call for call in mac.launchd.did() if "bootstrap" in call] == []
    assert not mac.launchd.former_file.exists()
    assert mac.said == [
        "AutoGPT is installed and signed in on this Mac and set to start at login, but it "
        "could not be started now: an earlier version of AutoGPT that starts at login may "
        "still be running, and the two would run together: `launchctl print "
        f"gui/{UID}/{FORMER_LABEL}` did not finish within 10 s. Stop it with: launchctl bootout "
        f"gui/$(id -u)/{FORMER_LABEL}",
        connect.SAYS_START_IT_YOURSELF,
        "  autogpt-shim start",
    ]


def test_on_a_mac_an_earlier_versions_entry_is_taken_away_before_this_one_is_loaded(
    mac: World,
) -> None:
    """Also on a run that writes no entry: `install` looks for the earlier
    one only when it writes, and a first run may have written and stopped."""
    mac.connected_before()
    mac.launchd.former_file.write_text("<plist/>", encoding="utf-8")
    mac.launchd.former = {f"gui/{UID}"}

    assert mac.connect() == connect.CONNECTED

    assert not mac.launchd.former_file.exists()
    assert mac.launchd.former == set()
    assert mac.launchd.did()[0] == f"launchctl bootout gui/{UID}/{FORMER_LABEL}"
    assert mac.said[-1] == connect.SAYS_CONNECTED


def test_on_a_mac_a_job_launchd_does_not_turn_on_is_said(mac: World) -> None:
    mac.kept = True
    mac.launchd.refuses["enable"] = (1, "Could not enable service: 1: Operation not permitted")

    assert mac.connect() == connect.NOT_CONNECTED

    assert mac.said[0] == (
        "AutoGPT is installed and signed in on this Mac and set to start at login, but it "
        "could not be started now: launchd did not turn it on. It said: Could not enable "
        "service: 1: Operation not permitted"
    )
    assert [call for call in mac.launchd.did() if "bootstrap" in call] == []


@pytest.mark.parametrize(
    ("listed", "off"),
    [
        (f'disabled services = {{\n\t"{LABEL}" => disabled\n}}\n', True),
        (f'disabled services = {{\n\t"{LABEL}" => enabled\n}}\n', False),
        # As launchd wrote the list before: true is turned off.
        (f'disabled services = {{\n\t"{LABEL}" => true\n}}\n', True),
        (f'disabled services = {{\n\t"{LABEL}" => false\n}}\n', False),
        # Not in the list: never turned off.
        ('disabled services = {\n\t"com.apple.Siri.agent" => disabled\n}\n', False),
        # Another job, whose name this one's begins or ends.
        (f'disabled services = {{\n\t"{LABEL}.helper" => disabled\n}}\n', False),
    ],
    ids=["disabled", "enabled", "true", "false", "not listed", "another job"],
)
def test_on_a_mac_whether_the_job_is_turned_off_is_read_from_launchds_list(
    mac: World, listed: str, off: bool
) -> None:
    def run(argv: Sequence[str], timeout: float) -> Any:
        if argv[1] == "print-disabled":
            return install.CommandResult(0, listed)
        return install.CommandResult(113, "Could not find service")

    computer = connect.Computer(platform="darwin", run=run, say=mac.said.append, uid=UID)

    seen = connect.Launchd(computer, mac.entry, mac.home).look()

    assert seen.reachable
    assert seen.at_login is not off
    assert bool(seen.not_at_login) is off


@pytest.mark.parametrize(
    ("printed", "process"),
    [
        ("gui/501/co.agpt.shim = {\n\tstate = running\n\tpid = 4711\n}\n", 4711),
        ("gui/501/co.agpt.shim = {\n    state = running\n    pid = 12\n}\n", 12),
        ("gui/501/co.agpt.shim = {\n\tstate = not running\n\tlast exit code = 0\n}\n", None),
        # Not the number of another thing that is said of the job.
        ("gui/501/co.agpt.shim = {\n\tspawn type = 0\n\tjetsam pid = none\n}\n", None),
    ],
    ids=["running", "running, spaces", "not running", "no such line"],
)
def test_on_a_mac_the_process_of_a_job_is_read_from_what_launchd_prints(
    printed: str, process: int | None
) -> None:
    assert connect._process_of(printed) == process


def test_a_service_that_runs_as_wanted_and_is_on_its_way_is_not_started_over(
    linux: World,
) -> None:
    """Running as this run would start it, enabled, and not connected yet:
    the network is down, say. Nothing is left to start, so nothing is."""
    linux.connected_before()
    linux.daemon.comes_to = [
        linux.daemon.comes_to[0],
        [(0.0, local_state.CONNECTING, "retrying"), (20.0, local_state.CONNECTED, None)],
    ]
    linux.systemd.start()
    linux.forget()

    assert linux.connect() == connect.CONNECTED

    assert linux.systemd.did() == []
    assert linux.daemon.starts == 2
    assert linux.said == [connect.SAYS_WAITING_TO_CONNECT, connect.SAYS_CONNECTED]


def test_the_last_line_says_at_each_login_only_of_what_systemd_says_then(linux: World) -> None:
    """systemd answered that it turned the service on, and does not have
    it turned on: a unit it holds for one that can't be (it says "static",
    or "masked"). The daemon is connected, and that is all that is said."""
    linux.kept = True
    took = Systemd.__call__

    def turns_nothing_on(self: Systemd, argv: Sequence[str], timeout: float) -> Any:
        answer = took(self, argv, timeout)
        if argv[2] == "enable":
            self.enabled = False
        return answer

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(Systemd, "__call__", turns_nothing_on)
        status = linux.connect()

    assert status == connect.NOT_CONNECTED
    assert linux.said == [
        connect.SAYS_WAITING_TO_CONNECT,
        "This computer is connected to AutoGPT now, but it is not set to connect by itself "
        "each time you log in: systemd does not have it turned on.",
    ]


def test_the_last_line_says_at_each_login_only_of_a_unit_systemd_has_read(linux: World) -> None:
    """The unit's file was changed again behind this run, after systemd
    read it: what systemd would start is not what the file says."""
    linux.kept = True
    took = Systemd.__call__

    def written_again_behind_it(self: Systemd, argv: Sequence[str], timeout: float) -> Any:
        answer = took(self, argv, timeout)
        if argv[2] == "restart":
            assert self.read is not None
            self.read += "# as it was when systemd read it\n"
        return answer

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(Systemd, "__call__", written_again_behind_it)
        status = linux.connect()

    assert status == connect.NOT_CONNECTED
    assert linux.said == [
        connect.SAYS_WAITING_TO_CONNECT,
        "This computer is connected to AutoGPT now, but it is not set to connect by itself "
        "each time you log in: systemd has not read its entry as it is now.",
    ]


def test_on_a_mac_the_last_line_says_at_each_login_only_of_a_job_that_is_on(mac: World) -> None:
    mac.kept = True
    took = type(mac.launchd).__call__

    def turns_nothing_on(self: Any, argv: Sequence[str], timeout: float) -> Any:
        answer = took(self, argv, timeout)
        if argv[1] == "bootstrap":
            # Turned off again behind it: by a management profile, say.
            self.off = True
        return answer

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(type(mac.launchd), "__call__", turns_nothing_on)
        status = mac.connect()

    assert status == connect.NOT_CONNECTED
    assert mac.said[-1] == (
        "This computer is connected to AutoGPT now, but it is not set to connect by itself "
        "each time you log in: launchd was told to keep it off."
    )


def test_what_was_seen_before_a_slow_keychain_is_not_acted_on_after_it(linux: World) -> None:
    """The keychain may take a minute to answer. A service that ended in
    that minute is not taken for the one that ran before it."""
    linux.connected_before()
    linux.daemon.comes_to = [
        linux.daemon.comes_to[0],
        [(0.0, local_state.CONNECTING, "retrying")],
        [(0.0, local_state.STARTING, None), (1.0, local_state.CONNECTED, None)],
    ]
    linux.systemd.start()
    linux.forget()
    answers = linux._kept

    def slow() -> bool:
        linux.clock.sleep(50)
        # It ended meanwhile, with a word the wait would hold on for.
        linux.daemon.stop("crashed")
        return answers()

    linux._kept = slow  # type: ignore[method-assign]

    assert linux.connect() == connect.CONNECTED

    assert linux.systemd.did() == _THE_WHOLE_OF_IT
    assert linux.daemon.starts == 3


# ── What it cannot ask, it does not know ─────────────────────────────────────
#
# Seen on a real computer (a Debian 13 desktop, in an end-to-end run of the
# command), and in the second read of pull request #17819. One family
# again: where `connect` could not ask, it said what it would have heard
# from the answer it took for granted. Unknown is said as unknown.

_NO_BUS = (
    "Failed to connect to user scope bus via local transport: $DBUS_SESSION_BUS_ADDRESS and "
    "$XDG_RUNTIME_DIR not defined"
)
_CANNOT_REACH_SYSTEMD = (
    "the service manager that would start it (systemd's, for your account) can't be reached "
    f"from this terminal ({_NO_BUS}). That is usual in a container, and in a session that is "
    'no login of your own ("su", say).'
)
_SIGN_IN_NOT_READ = "Whether it is signed in can't be read until the keychain can be"


def test_from_a_shell_that_cannot_reach_systemd_a_connected_computer_is_said_to_be_connected_only(
    linux: World,
) -> None:
    """`su - you` from another account, on a computer the service
    connects. systemd can't be asked from there, so who started what is
    connected, and whether it starts at login, are both unknown: on the
    computer this was seen on, systemd had started it and the unit was
    enabled, and `connect` said "started by hand" and "could not be set"."""
    linux.connected_before()
    linux.systemd.no_manager = _NO_BUS

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said == [
        "This computer is connected to AutoGPT now. Whether it connects by itself each time you "
        f"log in could not be checked: {_CANNOT_REACH_SYSTEMD}",
        "To check it and set it, run this again from a terminal of your own login, at this "
        "computer's desktop or over SSH:",
        "  autogpt-shim connect",
    ]
    assert linux.keychain_read == 0 and linux.sign_in.times == 0
    assert linux.systemd.did() == []
    assert linux.daemon.starts == 1 and linux.daemon.runs


def test_a_locked_keychain_on_a_computer_that_is_set_up_is_not_said_to_be_signed_out(
    linux: World,
) -> None:
    """After a restart with nobody at the desktop: the unit is enabled,
    the sign-in is kept, and the keychain that keeps it is locked. A login
    at the desktop is all it takes, and nothing has to be run again."""
    linux.connected_before()
    linux.daemon.stop("waiting")
    linux.kept = keyring.errors.KeyringLocked("Failed to unlock the collection!")

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said == [
        "This computer's keychain is locked, and it is where AutoGPT keeps its sign-in.",
        f"AutoGPT is installed on this computer and set to start at login. {_SIGN_IN_NOT_READ}.",
        "Log in at this computer's own desktop, which unlocks the keychain: if AutoGPT is "
        "signed in, it then connects by itself. If it does not, run this again:",
        "  autogpt-shim connect",
    ]
    assert not any("not signed in" in line for line in linux.said)
    assert linux.systemd.did() == []


def test_with_neither_a_keychain_nor_systemd_in_reach_neither_is_said_to_be_missing(
    linux: World,
) -> None:
    """A `su` shell again, on a computer that is set up and not connected
    just now. "This computer has no keychain" and "not set to start at
    login" were both said of one that has both."""
    linux.connected_before()
    linux.daemon.stop("waiting")
    linux.systemd.no_manager = _NO_BUS
    linux.kept = keyring.errors.NoKeyringError("No recommended backend was available.")

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said == [
        "No keychain can be reached from this terminal, and one is where AutoGPT keeps its "
        "sign-in. On Linux the keychain is the Secret Service, which GNOME Keyring and KWallet "
        "provide and a login at the computer's own desktop unlocks.",
        f"AutoGPT is installed on this computer. {_SIGN_IN_NOT_READ}, and whether it is set to "
        "start at login could not be checked from this terminal.",
        "Run this from a terminal on that desktop, or set a keychain up, then run:",
        "  autogpt-shim connect",
    ]


def test_a_sign_in_that_fails_where_systemd_cannot_be_reached_says_nothing_of_the_login(
    linux: World,
) -> None:
    linux.systemd.no_manager = _NO_BUS
    linux.sign_in.ends_with = auth.SignInTimedOut("OAuth callback timed out")

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said[-3:] == [
        "AutoGPT is installed on this computer, but it is not signed in. Whether it is set to "
        "start at login could not be checked from this terminal.",
        "To try again:",
        "  autogpt-shim connect",
    ]


def test_a_sign_in_the_person_cancelled_is_not_said_to_be_refused_by_autogpt(
    linux: World,
) -> None:
    """Cancel on AutoGPT's own page comes back as `access_denied`, with
    these words (the platform's `deny_authorization`)."""
    linux.sign_in.ends_with = auth.OAuthDenied("access_denied: User denied access")

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said[-4:] == [
        "The sign-in was cancelled on AutoGPT's page.",
        connect.SAYS_NOT_SIGNED_IN,
        "To try again:",
        "  autogpt-shim connect",
    ]
    assert not any("refused" in line for line in linux.said)


def test_on_a_mac_a_launchd_that_does_not_say_whether_the_job_is_kept_off_is_not_taken_for_on(
    mac: World,
) -> None:
    """Connected, loaded, its file as wanted, and turned off (`launchctl
    disable`): launchd loads it at no login. Its list of what it keeps
    off did not answer, and that was read as "not kept off"."""
    mac.connected_before()
    mac.launchd.off = True
    no_answer = "`launchctl print-disabled gui/501` did not finish within 10 s"
    mac.launchd.refuses["print-disabled"] = (None, "", no_answer)  # type: ignore[assignment]

    status = mac.connect()

    assert connect.SAYS_ALREADY_CONNECTED not in mac.said
    assert connect.SAYS_CONNECTED not in mac.said
    assert status == connect.NOT_CONNECTED
    # Not known to be on, so the whole of it is done, which turns it on.
    assert f"launchctl enable gui/{UID}/{LABEL}" in mac.launchd.did()
    assert not mac.launchd.off
    assert mac.said == [
        connect.SAYS_WAITING_TO_CONNECT,
        "This computer is connected to AutoGPT now. Whether it connects by itself each time you "
        "log in could not be checked: launchd did not say whether it was told to keep it off "
        f"({no_answer}).",
        "To check it, run this again:",
        "  autogpt-shim connect",
    ]


def test_on_a_mac_a_launchd_that_cannot_be_asked_for_the_login_session_has_nothing_unloaded(
    mac: World,
) -> None:
    """Whether somebody is logged in at the screen is asked before
    anything is let go of. No answer is not a yes."""
    mac.connected_before()
    process = mac.daemon.pid
    mac.launchd.off = True  # something for this run to do
    mac.launchd.session_cannot_be_asked = True

    assert mac.connect() == connect.NOT_CONNECTED

    assert mac.launchd.did() == []
    assert mac.daemon.runs and mac.daemon.pid == process
    # Nor is it said that nobody is logged in there, which is not known.
    assert not any("nobody is logged in" in line.lower() for line in mac.said), mac.said
    assert (
        f"launchd could not be asked for the login session (`launchctl print gui/{UID}` did not "
        "finish within 10 s)."
    ) in mac.said[0]


def test_started_by_hand_is_the_service_managers_word_and_needs_it(linux: World) -> None:
    """A daemon is connected as a process systemd does not run. Where
    systemd answered, that is "by hand". Where it could not be asked, it
    is not: the process it runs is not known to be another."""
    linux.by_hand()
    state = linux.daemon.read()
    assert state is not None and state.connected

    by_hand = connect.Connect._by_hand
    assert by_hand(connect.Service(reachable=True, at_login=True, loaded=True), state)
    assert not by_hand(connect.Service(reachable=True, pid=state.pid, loaded=True), state)
    assert not by_hand(connect.Service(reachable=False, said="no answer"), state)


def test_a_daemon_that_ended_before_the_last_line_is_not_said_to_be_connected(
    linux: World,
) -> None:
    """It said "connected", and was gone by the look that is made for the
    last line. What that look hears of the daemon is what is said."""
    linux.kept = True

    def meanwhile(looks_before: int) -> None:
        # The run's first look, the one after the keychain, and then the
        # one for the last line.
        if looks_before == 2:
            linux.daemon.stop("crashed")

    linux.systemd.meanwhile = meanwhile

    assert linux.connect() == connect.NOT_CONNECTED

    assert connect.SAYS_CONNECTED not in linux.said
    assert linux.said[0] == connect.SAYS_WAITING_TO_CONNECT
    assert linux.said[1].startswith(f"{connect.SAYS_SET_UP}, but it is not connected. It says: ")
    assert linux.said[2:] == [f"  {linux.log}"]


_UNDER_ANOTHER_SIGN_IN = (
    "This computer is connected to AutoGPT under a different sign-in, by an AutoGPT that was "
    "started by hand. Stop that one, then run this again."
)


def _another_sign_in() -> str:
    """The name of a sign-in for the same AutoGPT through other pages."""
    other = ShimConfig(platform_url=BACKEND, platform_oauth_url="https://other.example.com/auth")
    return local_state.name_of_a_sign_in(other)


@pytest.mark.parametrize("kept", [False, True], ids=["none kept", "one kept"])
def test_a_daemon_started_by_hand_under_another_sign_in_is_not_this_runs_connection(
    linux: World, kept: bool
) -> None:
    """One AutoGPT can be signed in to through more than one set of
    pages, and a daemon's state is kept for the address it connects to.
    So a daemon somebody started with another set of pages says
    "connected" where this run reads. That is not this computer connected
    as this run was asked to connect it: it is said, with what to do, and
    nothing is signed in, written or started for it. It was taken for
    this run's connection, and the run ended 0."""
    linux.options = ("--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES)
    linux.daemon.by_hand(_another_sign_in())
    linux.kept = kept

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said == [_UNDER_ANOTHER_SIGN_IN]
    assert connect.SAYS_UNDER_ANOTHER_SIGN_IN == _UNDER_ANOTHER_SIGN_IN
    assert linux.keychain_read == 0 and linux.sign_in.times == 0
    assert linux.systemd.did() == [] and not linux.systemd.file.exists()
    assert linux.daemon.pid == BY_HAND and linux.daemon.runs


_STILL_ON = (
    "This computer is connected to AutoGPT by an AutoGPT that was started by hand, and that "
    "one still has {} on. Stop that one, then run this again."
)


@pytest.mark.parametrize(
    ("switches", "has_on", "still_on"),
    [
        (("--disable-shell",), {"commands": True, "computer_use": True}, "commands"),
        (("--disable-computer-use",), {"commands": True, "computer_use": True}, "computer use"),
        (
            ("--disable-shell", "--disable-computer-use"),
            {"commands": True, "computer_use": True},
            "commands and computer use",
        ),
        # Only what that one has on and this run's entry has off.
        (
            ("--disable-shell", "--disable-computer-use"),
            {"commands": False, "computer_use": True},
            "computer use",
        ),
    ],
    ids=["commands", "computer use", "both", "one of the two it has off itself"],
)
def test_one_started_by_hand_with_more_on_than_this_run_asked_for_is_not_this_runs_connection(
    linux: World, switches: tuple[str, ...], has_on: dict[str, bool], still_on: str
) -> None:
    """`autogpt-shim start` runs in a terminal with commands on, under
    the sign-in this run would use, and the person runs `connect
    --disable-shell`. The entry is written with the word, so commands are
    off from the next login on, and the service's own start ends beside
    the daemon that runs. That daemon still takes a chat's commands. The
    run said "connected now, by an AutoGPT that was started by hand, and
    is set to connect by itself each time you log in", and ended 0."""
    linux.switches = switches
    linux.by_hand(**has_on)

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said == [connect.SAYS_WAITING_TO_CONNECT, _STILL_ON.format(still_on)]
    assert connect.SAYS_BY_HAND_AND_AT_LOGIN not in linux.said
    # Off from the next login on, whatever is done about the one that runs.
    assert linux.systemd.did() == _THE_WHOLE_OF_IT and linux.systemd.enabled
    assert _after_start(linux) == list(switches)
    assert linux.daemon.pid == BY_HAND and linux.daemon.runs
    assert linux.keychain_read == 0 and linux.sign_in.times == 0


def _after_start(world: World) -> list[str]:
    """The words the unit gives the program after `start`."""
    words = install._after_the_program(install._systemd_command(_unit(world).encode()))
    return words[words.index("start") + 1 :]


def test_run_again_after_the_one_started_by_hand_is_stopped_connects_it_as_asked(
    linux: World,
) -> None:
    """What the line says to do. The service's own daemon is then what
    connects the computer, and it runs without what this run turned off."""
    linux.switches = ("--disable-shell",)
    linux.kept = True
    linux.by_hand()
    assert linux.connect() == connect.NOT_CONNECTED
    linux.daemon.stop()
    linux.forget()

    assert linux.connect() == connect.CONNECTED, linux.said

    assert linux.said == [connect.SAYS_WAITING_TO_CONNECT, connect.SAYS_CONNECTED]
    assert linux.daemon.pid != BY_HAND and linux.daemon.runs
    assert linux.daemon.read().commands is False


@pytest.mark.parametrize(
    ("switches", "has_on"),
    [
        # It has on what the entry has on, and no more.
        ((), {"commands": True, "computer_use": True}),
        (("--disable-shell",), {"commands": False, "computer_use": True}),
        # It has less on than the entry: nothing that was turned off runs.
        ((), {"commands": False, "computer_use": False}),
        (("--disable-computer-use",), {"commands": False, "computer_use": False}),
    ],
    ids=["all on in both", "commands off in both", "less on by hand", "less on by hand, one off"],
)
def test_one_started_by_hand_with_no_more_on_than_the_entry_is_this_runs_connection(
    linux: World, switches: tuple[str, ...], has_on: dict[str, bool]
) -> None:
    linux.switches = switches
    linux.by_hand(**has_on)

    assert linux.connect() == connect.CONNECTED

    assert linux.said == [connect.SAYS_WAITING_TO_CONNECT, connect.SAYS_BY_HAND_AND_AT_LOGIN]


def test_one_started_by_hand_with_more_on_is_said_where_the_service_manager_says_it_is(
    linux: World,
) -> None:
    """Who started what is connected is the service manager's word. Where
    it can't be asked, nothing is said to be started by hand, with more
    on or not: the line is the one for a login that could not be checked."""
    linux.switches = ("--disable-shell",)
    linux.by_hand()
    linux.systemd.no_manager = "Failed to connect to bus: No medium found"

    assert linux.connect() == connect.NOT_CONNECTED

    assert not any("started by hand" in line for line in linux.said)
    assert linux.said[0].startswith(f"{connect.SAYS_CONNECTED_NOW}. ")


def test_one_started_by_hand_with_more_on_is_said_after_a_step_that_failed(
    linux: World,
) -> None:
    """systemd does not turn the service on. "Connected now, by an AutoGPT
    that was started by hand, but ..." would be said of a computer that
    still takes what this run turned off."""
    linux.switches = ("--disable-shell",)
    linux.by_hand()
    linux.systemd.refuses["enable"] = "Failed to enable unit: Access denied"

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said == [_STILL_ON.format("commands")]


def test_on_a_mac_nobody_is_at_one_started_by_hand_with_more_on_is_said(mac: World) -> None:
    mac.switches = ("--disable-shell",)
    mac.launchd.login = False
    mac.by_hand()

    assert mac.connect() == connect.NOT_CONNECTED

    assert mac.said == [_STILL_ON.format("commands")]
    assert _plist(mac).is_file()


def test_the_line_for_one_started_by_hand_with_more_on_names_what_a_person_calls_them() -> None:
    assert connect.says_by_hand_with_more_on(["enable_shell"]) == _STILL_ON.format("commands")
    assert connect.says_by_hand_with_more_on(
        ["enable_shell", "enable_computer_use"]
    ) == _STILL_ON.format("commands and computer use")


@pytest.mark.parametrize(
    ("kept", "signs_in"), [(True, 0), (False, 1)], ids=["one kept", "none kept"]
)
def test_a_daemon_started_by_hand_that_names_no_sign_in_has_the_keychain_asked(
    linux: World, kept: bool, signs_in: int
) -> None:
    """A daemon of a version from before it said which sign-in it uses:
    every released one. That it uses another is not known, and is not
    said. The entry this run writes uses this run's own sign-in at the
    next login, so the keychain is asked whether that one is kept, and it
    is made where it is not."""
    linux.options = ("--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES)
    linux.daemon.by_hand(None)
    linux.kept = kept

    assert linux.connect() == connect.CONNECTED, linux.said

    assert linux.keychain_read == 1
    assert linux.sign_in.times == signs_in
    assert linux.said[-1] == connect.SAYS_BY_HAND_AND_AT_LOGIN
    assert _UNDER_ANOTHER_SIGN_IN not in linux.said
    assert linux.daemon.pid == BY_HAND and linux.daemon.runs


def test_one_started_by_hand_under_another_sign_in_while_the_person_signs_in_is_said_too(
    linux: World,
) -> None:
    """It was not there at the run's first look, and is at the one made
    after the sign-in: nothing is written or started beside it."""
    linux.options = ("--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES)
    linux.sign_in.meanwhile = lambda: linux.daemon.by_hand(_another_sign_in())

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.sign_in.times == 1
    assert linux.said[-2:] == [connect.SAYS_SIGNED_IN, _UNDER_ANOTHER_SIGN_IN]
    assert linux.systemd.did() == [] and not linux.systemd.file.exists()


def test_one_started_by_hand_under_another_sign_in_during_the_wait_is_not_reported_connected(
    linux: World,
) -> None:
    """The service this run started says nothing, and while it is waited
    for somebody starts AutoGPT in a terminal, with another set of
    sign-in pages. The last lines are of that one: connected, and not as
    this run was asked."""
    linux.options = ("--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES)
    linux.kept = True
    linux.daemon.comes_to = [[(0.0, local_state.STARTING, None)]]

    def meanwhile(reads_before: int) -> None:
        # Some way into the wait: what systemd started has ended by then.
        if reads_before == 6:
            linux.daemon.stop("crashed")
            linux.daemon.by_hand(_another_sign_in())

    linux.after_a_read = meanwhile

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said == [connect.SAYS_WAITING_TO_CONNECT, _UNDER_ANOTHER_SIGN_IN]
    assert connect.SAYS_BY_HAND_AND_AT_LOGIN not in linux.said


def test_one_started_by_hand_under_another_sign_in_is_said_after_a_step_that_failed(
    linux: World,
) -> None:
    """systemd does not turn the service on, and by the look made after
    that a daemon somebody started under another sign-in is connected:
    "connected now, by an AutoGPT that was started by hand, but ..." would
    be said of a connection that is not this run's."""
    linux.options = ("--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES)
    linux.kept = True
    linux.systemd.refuses["enable"] = "Failed to enable unit: Access denied"

    def meanwhile(looks_before: int) -> None:
        # The first look, the one after the keychain, and the one made
        # after the step that failed.
        if looks_before == 2:
            linux.daemon.by_hand(_another_sign_in())

    linux.systemd.meanwhile = meanwhile

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said == [_UNDER_ANOTHER_SIGN_IN]


def test_on_a_mac_nobody_is_at_one_started_by_hand_under_another_sign_in_is_said(
    mac: World,
) -> None:
    mac.options = ("--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES)
    mac.kept = True
    mac.launchd.login = False

    def meanwhile(reads_before: int) -> None:
        # After the look that follows the keychain: it is there by the
        # one made for the lines of a Mac nobody is logged in at.
        if reads_before == 1:
            mac.daemon.by_hand(_another_sign_in())

    mac.after_a_read = meanwhile

    assert mac.connect() == connect.NOT_CONNECTED

    assert mac.said == [_UNDER_ANOTHER_SIGN_IN]


# ── A look for each line: the answer changes while a person is waited for ────


def test_what_systemd_says_after_the_sign_in_wait_is_what_is_said_of_the_login(
    linux: World,
) -> None:
    """The sign-in can take five minutes. The unit was turned on when the
    browser opened and was turned off by the time nobody had signed in:
    the line said "set to start at login", from the look made before."""
    linux.connected_before()
    linux.daemon.stop("signed_out")
    linux.kept = False
    linux.forget()

    def meanwhile() -> None:
        linux.clock.sleep(300)
        linux.systemd.enabled = False

    linux.sign_in.meanwhile = meanwhile
    linux.sign_in.ends_with = auth.SignInTimedOut("OAuth callback timed out")

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said[-4:] == [
        "Nobody signed in within 5 minutes.",
        connect.SAYS_NOT_SIGNED_IN,
        "To try again:",
        "  autogpt-shim connect",
    ]


def test_a_systemd_out_of_reach_after_the_sign_in_wait_is_said_as_not_checked(
    linux: World,
) -> None:
    linux.connected_before()
    linux.daemon.stop("signed_out")
    linux.kept = False
    linux.forget()

    def meanwhile() -> None:
        linux.systemd.no_manager = _NO_BUS

    linux.sign_in.meanwhile = meanwhile
    linux.sign_in.ends_with = auth.SignInTimedOut("OAuth callback timed out")

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said[-3] == (
        "AutoGPT is installed on this computer, but it is not signed in. Whether it is set to "
        "start at login could not be checked from this terminal."
    )


def test_what_systemd_says_after_the_keychain_wait_is_what_is_said_of_the_login(
    linux: World,
) -> None:
    """The keychain can take a minute to say that it is locked. The unit
    was turned off in that minute: the lines said "set to start at
    login", and that a login at the desktop is all it takes, from the
    look made before."""
    linux.connected_before()
    linux.daemon.stop("waiting")
    linux.kept = keyring.errors.KeyringLocked("Failed to unlock the collection!")
    linux.forget()
    answers = linux._kept

    def slow() -> bool:
        linux.clock.sleep(50)
        linux.systemd.enabled = False
        return answers()

    linux._kept = slow  # type: ignore[method-assign]

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.said == [
        "This computer's keychain is locked, and it is where AutoGPT keeps its sign-in.",
        _NOT_SET_UP_AND_NOT_READ,
        "Unlock the keychain by logging in at this computer's own desktop, then run this again:",
        "  autogpt-shim connect",
    ]


def test_on_a_mac_an_earlier_version_is_not_taken_away_where_the_background_was_not_answered(
    mac: World,
) -> None:
    """An earlier version's agent is loaded at the screen and connects
    this Mac, and launchd gives no answer for this version's job in the
    background session. Writing this version's entry takes the earlier
    one away (`install`), and what loads this one then stops at that
    unanswered ask: the Mac was left with neither until the next login."""
    mac.kept = True
    launchd = mac.launchd
    launchd.former = {f"gui/{UID}"}
    launchd.former_file.parent.mkdir(parents=True)
    launchd.former_file.write_text("<plist/>", encoding="utf-8")
    launchd.background_cannot_be_asked = True

    assert mac.connect() == connect.NOT_CONNECTED

    # Nothing was told to launchd, and nothing written or removed.
    assert launchd.did() == []
    assert launchd.former == {f"gui/{UID}"}
    assert launchd.former_file.read_text(encoding="utf-8") == "<plist/>"
    assert not launchd.file.exists()
    assert mac.said[0] == (
        "AutoGPT is installed and signed in on this computer, but could not be set to start at "
        "login and started: launchd could not be asked whether it has it loaded in the "
        f"background session as well (`launchctl print user/{UID}/{LABEL}` did not finish "
        "within 10 s)."
    )


def test_a_setting_changed_inside_the_config_file_starts_the_service_again(
    linux: World, tmp_path: Path
) -> None:
    """The name this computer has in AutoGPT, say. The entry's text, its
    arguments, the AutoGPT and the version are all as they were, and the
    daemon that runs has the name it read when it started."""
    linux.config_path = tmp_path / "config.toml"
    linux.config_path.write_text("", encoding="utf-8")
    linux.config_file_says = {"display_name": "Office"}
    linux.connected_before()
    assert linux.connect() == connect.CONNECTED
    assert linux.said == [connect.SAYS_ALREADY_CONNECTED]
    linux.forget()
    linux.config_file_says = {"display_name": "Workshop"}
    assert linux.entry.as_wanted

    assert linux.connect() == connect.CONNECTED

    assert connect.SAYS_ALREADY_CONNECTED not in linux.said
    assert linux.systemd.did() == _THE_WHOLE_OF_IT
    assert linux.daemon.starts == 2
    assert linux.said[-1] == connect.SAYS_CONNECTED


def test_on_a_mac_this_versions_entry_is_put_back_where_the_earlier_one_cannot_be_removed(
    mac: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The earlier version's entry stays in ~/Library/LaunchAgents, and
    this version's, written beside it, would be loaded with it at the
    next login: two for one computer. What was there before this run is
    put back: here an entry of this version's own, from an earlier run."""
    mac.kept = True
    launchd = mac.launchd
    launchd.file.parent.mkdir(parents=True)
    launchd.file.write_text("<plist>as an earlier run left it</plist>", encoding="utf-8")
    former = launchd.former_file
    former.write_text("<plist/>", encoding="utf-8")
    unlink = Path.unlink

    def refused(path: Path, missing_ok: bool = False) -> None:
        if path == former:
            raise PermissionError(1, "Operation not permitted", str(path))
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", refused)

    assert mac.connect() == connect.NOT_CONNECTED

    assert launchd.file.read_text(encoding="utf-8") == "<plist>as an earlier run left it</plist>"
    assert former.is_file()
    assert [call for call in launchd.did() if "bootstrap" in call] == []


# ── The third read: the last of the kind ─────────────────────────────────────


def test_a_daemon_that_connected_just_after_the_wait_gave_up_is_said_to_be_connected(
    linux: World,
) -> None:
    """The wait ends after a minute with the daemon still on its way, and
    it connects a moment later, before the look that is made for the last
    lines. What that look hears of the daemon is what is said, in this
    direction as in the other: it was said to be not connected, with
    status 1, of a computer that was."""
    linux.kept = True
    linux.daemon.comes_to = [
        [
            (0.0, local_state.STARTING, None),
            (connect.CONNECT_SECONDS + 0.2, local_state.CONNECTED, None),
        ]
    ]

    def meanwhile(looks_before: int) -> None:
        # The run's first look, the one after the keychain, and then the
        # one for the last lines, a second after the wait gave up.
        if looks_before == 2:
            linux.clock.sleep(1)

    linux.systemd.meanwhile = meanwhile

    assert linux.connect() == connect.CONNECTED, linux.said

    assert linux.said == [connect.SAYS_WAITING_TO_CONNECT, connect.SAYS_CONNECTED]


def test_what_an_earlier_start_left_is_not_the_last_looks_word_either(linux: World) -> None:
    """The daemon's file holds the last word of an earlier run (it had no
    sign-in then), and this start's daemon writes nothing in its minute.
    The look made for the last lines reads that file again: what it holds
    is still not this start's, by the test the wait goes by."""
    linux.kept = True
    daemon = linux.daemon
    daemon.before = daemon.state(local_state.STOPPED, "signed_out", at=linux.clock.now - 3600)
    daemon.comes_to = [[]]

    assert linux.connect() == connect.NOT_CONNECTED

    assert linux.sign_in.times == 0
    # The service runs, and of this start nothing was heard.
    assert linux.said == [
        connect.SAYS_WAITING_TO_CONNECT,
        f"{connect.SAYS_SET_UP}, and {connect.SAYS_RUNS_AND_HAS_NOT_SAID}. To see how it is "
        "doing:",
        "  autogpt-shim status",
    ]


def test_a_stop_written_between_the_look_and_the_wait_is_this_runs_to_hear(linux: World) -> None:
    """The service runs as this run would start it and has not connected
    yet, so nothing is started: it is waited for. AutoGPT refuses its
    sign-in just after the look that found it running. What it wrote then
    is of this run, and is what sends the person to sign in again: the
    wait counted only what was written after a moment that was taken
    after the look, and waited a minute for nothing."""
    linux.connected_before()
    linux.daemon.comes_to = [
        linux.daemon.comes_to[0],
        [(0.0, local_state.CONNECTING, "retrying")],
        [(0.0, local_state.STARTING, None), (1.0, local_state.CONNECTED, None)],
    ]
    linux.systemd.start()
    linux.forget()

    def meanwhile(reads_before: int) -> None:
        # The run's first look, and then the one after the keychain,
        # whose answer is the one it goes by.
        if reads_before == 1:
            linux.clock.sleep(1)
            linux.daemon.stop("refused")
            linux.clock.sleep(1)

    linux.after_a_read = meanwhile

    assert linux.connect() == connect.CONNECTED, linux.said

    assert connect.SAYS_SIGNING_IN_AGAIN in linux.said
    assert linux.sign_in.times == 1
    assert linux.daemon.starts == 3
    assert linux.said[-1] == connect.SAYS_CONNECTED


def test_on_a_mac_a_launchd_that_does_not_answer_for_the_background_session_is_no_not_there(
    mac: World,
) -> None:
    """Loaded and connected in the login session, as this run would have
    it. Whether the job is loaded in the background session as well, a
    second one for the same computer, was asked and not answered: that
    was read as "not there", and the run said nothing was left to do."""
    mac.connected_before()
    process = mac.daemon.pid
    mac.launchd.background_cannot_be_asked = True

    assert mac.connect() == connect.NOT_CONNECTED

    assert connect.SAYS_ALREADY_CONNECTED not in mac.said
    # Nor is anything let go of on no answer: what connects it runs on.
    assert mac.launchd.did() == []
    assert mac.daemon.runs and mac.daemon.pid == process
    assert mac.said == [
        "This computer is connected to AutoGPT now, and is set to connect by itself each time "
        "you log in, but this run did not finish: launchd could not be asked whether it has it "
        f"loaded in the background session as well (`launchctl print user/{UID}/{LABEL}` did "
        "not finish within 10 s)."
    ]


def test_on_a_mac_nobody_is_at_an_earlier_version_launchd_cannot_be_asked_about_is_left(
    mac: World,
) -> None:
    """Nobody is logged in at the screen, and launchd gives no answer for
    the earlier version's job. That it does not run is not known, and
    writing this version's entry would unload it if it does."""
    mac.kept = True
    launchd = mac.launchd
    launchd.login = False
    launchd.former_cannot_be_asked = True

    assert mac.connect() == connect.NOT_CONNECTED

    assert launchd.did() == []
    assert not launchd.file.exists()
    assert mac.said == [
        "Nobody is logged in at this Mac's screen as you, which is where this version of "
        "AutoGPT starts, and launchd could not be asked whether an earlier version runs in the "
        f"background (`launchctl print user/{UID}/{FORMER_LABEL}` did not finish within 10 s). "
        "Nothing was changed, so that one that runs is not stopped. Run this again:",
        "  autogpt-shim connect",
    ]


def test_on_a_mac_an_earlier_version_launchd_cannot_be_asked_about_is_not_taken_for_none(
    mac: World,
) -> None:
    """No entry of an earlier version is in ~/Library/LaunchAgents, and
    launchd gives no answer for its job, which may be loaded all the
    same (from a file that has gone since). That none is, is not known:
    this version is not loaded beside what may run."""
    mac.kept = True
    mac.launchd.former_cannot_be_asked = True

    assert mac.connect() == connect.NOT_CONNECTED

    assert [call for call in mac.launchd.did() if "bootstrap" in call] == [], mac.launchd.did()
    assert mac.daemon.starts == 0
    assert mac.said[0] == (
        "AutoGPT is installed and signed in on this Mac and set to start at login, but it "
        "could not be started now: launchd could not be asked whether an earlier version of "
        f"AutoGPT is loaded (`launchctl print gui/{UID}/{FORMER_LABEL}` did not finish within "
        "10 s)."
    )


@pytest.mark.parametrize("left_out", ["UnitFileState", "NeedDaemonReload"])
def test_what_systemd_does_not_say_is_not_taken_for_said(linux: World, left_out: str) -> None:
    """systemd answers, and its answer lacks whether the unit is turned
    on, or whether it was read as its file is now. Neither is then a yes,
    nor a no."""
    linux.connected_before()
    shown = Systemd._shown

    def without(self: Systemd, asked: str) -> str:
        return "".join(
            line
            for line in shown(self, asked).splitlines(keepends=True)
            if not line.startswith(f"{left_out}=")
        )

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(Systemd, "_shown", without)
        status = linux.connect()

    assert status == connect.NOT_CONNECTED
    assert connect.SAYS_ALREADY_CONNECTED not in linux.said
    assert linux.said[-3:] == [
        "This computer is connected to AutoGPT now. Whether it connects by itself each time you "
        "log in could not be checked: systemd did not say whether it has the unit turned on and "
        "read as its file is now.",
        "To check it, run this again:",
        "  autogpt-shim connect",
    ]


def test_over_ssh_a_login_manager_that_does_not_answer_is_not_taken_for_lingering(
    linux: World,
) -> None:
    """Whether the account lingers was asked and not answered. "You can
    close this terminal" was then said with nothing after it, as of an
    account that lingers."""
    linux.kept = True
    linux.environ = {"SSH_CONNECTION": "203.0.113.7 50000 203.0.113.8 22"}
    linux.systemd.linger = None

    assert linux.connect() == connect.CONNECTED

    assert linux.said[1:] == [
        connect.SAYS_CONNECTED,
        "Whether AutoGPT keeps running here after you log out could not be checked. If it "
        "stops then, run: loginctl enable-linger",
        connect.SAYS_AFTER_A_RESTART,
    ]


# ── The settings only this terminal has ──────────────────────────────────────


def test_every_setting_the_program_reads_from_its_environment_is_decided() -> None:
    """One decision in `connect` for each: carried into the entry, refused,
    or noted. A setting added to the config, or a variable the program
    starts to read, is one more that AutoGPT started at login will not get
    from the terminal, and it fails here until `connect` says what it does
    about that."""
    of_the_config = {environment_variable(setting) for setting in ShimConfig.model_fields}
    # The variables the program's own source names, which are not all of
    # them the config's: it reads four as they are.
    named: set[str] = set()
    package = Path(connect.__file__).parent
    for source in package.rglob("*.py"):
        named |= set(
            re.findall(r"AUTOGPT_SHIM_[A-Z0-9_]*[A-Z0-9]", source.read_text(encoding="utf-8"))
        )
    assert {"AUTOGPT_SHIM_FALLBACK_DIR", "AUTOGPT_SHIM_KEYCHAIN_PASSPHRASE"} <= named

    decided = set(connect.TERMINAL_SETTINGS)
    assert of_the_config - decided == set(), "a setting of the config `connect` does not decide"
    assert named - decided == set(), "a variable the program reads that `connect` does not decide"
    assert decided - of_the_config - named == set(), "a decision for a setting there is not"
    assert len(of_the_config) == len(ShimConfig.model_fields) > 30


def test_what_connect_carries_and_refuses_is_what_install_does() -> None:
    """`install` hands the service some settings as options, and refuses
    the ones that choose the sign-in and that no option carries. `connect`
    writes the same entry."""
    decisions = connect.TERMINAL_SETTINGS

    def variables(decision: connect.Terminal) -> set[str]:
        return {name for name, made in decisions.items() if made is decision}

    options = {environment_variable(setting) for _flag, setting in cli._SERVICE_OPTIONS}
    # A session of one chat is an option of `install`'s, and not `connect`'s.
    assert variables(connect.Terminal.CARRIED) == options - {"AUTOGPT_SHIM_SESSION_ID"}
    assert variables(connect.Terminal.ONE_CHAT) == {"AUTOGPT_SHIM_SESSION_ID"}
    assert variables(connect.Terminal.ANOTHER_AUTOGPT) == {
        environment_variable(setting) for setting in cli._UNCARRIED_DEPLOYMENT_SETTINGS
    }
    assert variables(connect.Terminal.ANOTHER_FOLDER) == {"AUTOGPT_SHIM_FALLBACK_DIR"}
    # The entries set this one themselves.
    for template in ("systemd.service.template", "launchd.plist.template"):
        assert "AUTOGPT_SHIM_SUPERVISOR" in install._read_template(template)
    assert variables(connect.Terminal.THE_ENTRYS_OWN) == {"AUTOGPT_SHIM_SUPERVISOR"}
    # And one is no setting at all: the installer's word to the run it
    # starts, which a service started at login has no use for.
    assert variables(connect.Terminal.THE_INSTALLERS_WORD) == {connect.WARNED_OF_ROOT_BY}
    assert connect.WARNED_OF_ROOT_BY == "AUTOGPT_SHIM_WARNED_OF_ROOT_BY"


def test_a_state_folder_only_this_terminal_names_ends_it_before_the_sign_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The program keeps what it says of itself in that folder. With it
    named only here, the service would connect and say so in the account's
    own folder, and this run would wait on one nothing writes to."""
    signed_in: list[object] = []
    systemd = _through_the_command_line(
        tmp_path, monkeypatch, sign_in=lambda flow, ask=None: signed_in.append(flow)
    )
    monkeypatch.setenv("AUTOGPT_SHIM_FALLBACK_DIR", str(tmp_path / "another-folder"))

    assert _main(tmp_path, "connect") == connect.SETTING

    assert capsys.readouterr().err == (
        "Configuration error: AUTOGPT_SHIM_FALLBACK_DIR is set in this terminal, but AutoGPT "
        "started at login doesn't get this terminal's settings, so it would keep what it says "
        "of itself in another folder than the one this run reads. Take it out of this "
        "terminal, then run this again.\n"
    )
    assert signed_in == [] and systemd.calls == []
    assert not (tmp_path / "another-folder").exists()


def test_a_passphrase_only_this_terminal_has_is_noted_with_no_file_to_put_it_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    systemd = _through_the_command_line(tmp_path, monkeypatch)
    systemd.no_manager = "Failed to connect to bus: No medium found"
    monkeypatch.setenv("AUTOGPT_SHIM_KEYCHAIN_PASSPHRASE", "not-to-be-shown")
    # And one the entry sets for the service itself, which is said nothing of.
    monkeypatch.setenv("AUTOGPT_SHIM_SUPERVISOR", "systemd")

    assert _main(tmp_path, "connect") == connect.NOT_CONNECTED

    said = capsys.readouterr().out
    # The first thing it says: no warning of the program's comes before it.
    assert said.startswith(
        "Note: AUTOGPT_SHIM_KEYCHAIN_PASSPHRASE is set in this terminal, but AutoGPT started "
        "at login doesn't get this terminal's settings.\n"
    )
    assert "not-to-be-shown" not in said
    assert "AUTOGPT_SHIM_SUPERVISOR" not in said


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
    answer and the sign-in. Returns the stand-in for systemd.

    What that systemd starts is the real thing as far as `connect` reads
    it: a daemon's own state file, written as `autogpt-shim start` writes
    it for the arguments the unit gives, by this process."""
    world = _a_world(tmp_path, monkeypatch, platform)
    monkeypatch.setattr(install, "_current_platform_for_install", lambda: platform)
    monkeypatch.setenv("HOME", str(world.home))
    monkeypatch.setenv("USERPROFILE", str(world.home))
    # The program's own folder is the account's, under that home, as the
    # service's is: nothing of this terminal names another.
    monkeypatch.delenv("AUTOGPT_SHIM_FALLBACK_DIR", raising=False)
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

    def started(arguments: Sequence[str]) -> tuple[str, int]:
        """A start by the service manager, as the program reads its own
        command line: it opens its state, says what it was started as, and
        connects."""
        config = cli._build_config(cli._build_parser().parse_args(list(arguments)))
        # Started again, the one that ran for this AutoGPT has ended first.
        for earlier in [state for state in _STARTED if state.where == local_state.folder(config)]:
            _STARTED.remove(earlier)
            earlier.close("stopped")
        state = local_state.DaemonState.open(config)
        _STARTED.append(state)
        state.started_as(local_state.name_of_a_start(config, list(arguments)))
        state.set(local_state.CONNECTED, signed_in=True)
        state._put(state._payload())
        # And the stand-in knows it runs it, as this process.
        daemon = world.daemons(config.platform_url)
        daemon.comes_to = [[(0.0, local_state.CONNECTED, None)]]
        daemon.start(os.getpid(), state._fields["started_as"])
        return (config.platform_url, os.getpid())

    world.start = started  # type: ignore[method-assign,assignment]
    monkeypatch.setattr(install, "run_command", world.systemd)
    (tmp_path / "config.toml").write_text("", encoding="utf-8")
    return world.systemd


# The real states a test's stand-in for systemd opened, which hold a lock.
_STARTED: list[local_state.DaemonState] = []


@pytest.fixture(autouse=True)
def _daemons_end_with_the_test() -> Iterator[None]:
    yield
    while _STARTED:
        _STARTED.pop().close("stopped")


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


def test_the_command_connects_the_computer_for_the_addresses_it_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """As the setup card's command runs it: `connect`, then the two
    addresses. Everything is real but the service manager, the keychain's
    answer and the browser: the config, the entry, and the state a daemon
    writes, which is where `connect` reads that it is connected and what
    it was started as."""
    systemd = _through_the_command_line(tmp_path, monkeypatch)

    status = _main(
        tmp_path, "connect", "--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES
    )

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
    assert systemd.did() == _THE_WHOLE_OF_IT
    said = capsys.readouterr().out
    # With none of the program's warning before them, which every other
    # command prints: the approval page a person signs in at is where
    # they are told what they are giving access to.
    assert "WARNING" not in said and "experimental" not in said
    lines = said.splitlines()
    assert lines[0].startswith("Opening your browser to sign this computer in to AutoGPT.")
    assert lines[-3:] == [
        connect.SAYS_SIGNED_IN,
        connect.SAYS_WAITING_TO_CONNECT,
        connect.SAYS_CONNECTED,
    ]
    _names_no_part(lines)
    # The daemon it read that of is the one its entry started.
    (daemon,) = _STARTED
    written = local_state.read(daemon.where)
    assert written is not None and written.connected and written.pid == os.getpid()

    # And run again, it finds the computer as it would have it.
    systemd.calls.clear()
    assert _main(
        tmp_path, "connect", "--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES
    ) == (connect.CONNECTED)
    assert capsys.readouterr().out == f"{connect.SAYS_ALREADY_CONNECTED}\n"
    assert systemd.calls == [_ASKED]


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


# Every way a run's settings are ones it can't go by: what the config file
# holds, what the terminal has set, what follows the program's name, and a
# start-at-login entry that is already there.
_CANNOT_GO_BY: dict[str, tuple[str, dict[str, str], list[str], str | None]] = {
    "an address it can't connect to": (
        "",
        {},
        ["connect", "--platform-url", "http://platform.example.com"],
        None,
    ),
    "an address it can't sign in at": (
        "",
        {},
        ["connect", "--platform-oauth-url", "ftp://platform.example.com"],
        None,
    ),
    "the config file's address": (
        'platform_url = "http://platform.example.com"\n',
        {},
        ["connect"],
        None,
    ),
    "a session of one chat": ("", {}, ["--session-id", "chat-1", "connect"], None),
    "a root that is not absolute": ('allowed_root = "work"\n', {}, ["connect"], None),
    "another AutoGPT's sign-in, in the terminal": (
        "",
        {"AUTOGPT_SHIM_OAUTH_CLIENT_ID": "another-client"},
        ["connect"],
        None,
    ),
    "a state folder only the terminal names": (
        "",
        {"AUTOGPT_SHIM_FALLBACK_DIR": "another-folder"},
        ["connect"],
        None,
    ),
    "settings the service can't load": (
        "max_concurrent = 0\n",
        {"AUTOGPT_SHIM_MAX_CONCURRENT": "3"},
        ["connect"],
        None,
    ),
    "an entry that can't be read": (
        "",
        {},
        ["connect"],
        "[Service]\nExecStart=/bin/sh -c 'exec autogpt-shim start --disable-shell'\n",
    ),
}


@pytest.mark.parametrize("why", list(_CANNOT_GO_BY))
def test_a_run_that_ends_78_has_reached_nothing_of_the_computer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], why: str
) -> None:
    """78 is `connect`'s status for a setting it can't go by. The install
    script goes by that: after 78 it says that an AutoGPT that was running
    runs on as the version it had (tests/test_install_script_connect.py),
    which is true only if nothing was signed in, written or started.

    So here, for each such setting, everything a run can reach of the
    computer writes down that it was reached: the keychain, the sign-in,
    the browser and the service manager."""
    config_file, terminal, arguments, entry_in_place = _CANNOT_GO_BY[why]
    reached: list[str] = []
    systemd = _through_the_command_line(
        tmp_path, monkeypatch, sign_in=lambda flow, ask=None: reached.append("the sign-in")
    )
    monkeypatch.setattr(
        auth.KeychainTokenStore,
        "signed_in",
        lambda self: bool(reached.append("the keychain")),
    )
    (tmp_path / "config.toml").write_text(config_file, encoding="utf-8")
    for name, value in terminal.items():
        folder = name == "AUTOGPT_SHIM_FALLBACK_DIR"
        monkeypatch.setenv(name, str(tmp_path / value) if folder else value)
    unit = install.linux_systemd_unit_path(tmp_path / "home")
    if entry_in_place is not None:
        unit.parent.mkdir(parents=True)
        unit.write_text(entry_in_place, encoding="utf-8")
    home_before = sorted(path.as_posix() for path in (tmp_path / "home").rglob("*"))

    assert _main(tmp_path, *arguments) == connect.SETTING == 78

    said = capsys.readouterr()
    # Why, on the stream for what went wrong, and nothing else.
    assert said.out == "" and said.err.strip()
    assert "Traceback" not in said.err
    assert reached == []
    assert _OPENED == [] and systemd.calls == []
    # Nothing was written: no entry, and no folder a daemon would say
    # anything of itself in.
    assert sorted(path.as_posix() for path in (tmp_path / "home").rglob("*")) == home_before
    if entry_in_place is not None:
        assert unit.read_text(encoding="utf-8") == entry_in_place
    assert not (tmp_path / "another-folder").exists()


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


def _revoked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *arguments: str,
    config: str | None = None,
    platform: str = "linux",
) -> tuple[str, str]:
    """`autogpt-shim <arguments> revoke`, where AutoGPT answers that the
    sign-in is ended: the last line it prints, and what it says on its
    other stream. `config` is what a config file it is given holds."""
    _through_the_command_line(tmp_path, monkeypatch, platform=platform)
    named = []
    if config is not None:
        (tmp_path / "config.toml").write_text(config, encoding="utf-8")
        named = ["--config", str(tmp_path / "config.toml")]

    async def ended(self: auth.OAuthFlow) -> bool:
        return True

    monkeypatch.setattr(auth.OAuthFlow, "revoke_tokens", ended)
    monkeypatch.setattr(sys, "argv", ["autogpt-shim", *named, *arguments, "revoke"])
    capsys.readouterr()
    cli.main()  # ends 0, by returning
    said = capsys.readouterr()
    return said.out.rstrip("\n").splitlines()[-1], said.err


def test_revoke_names_connect_for_the_autogpt_it_was_run_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A bare `autogpt-shim connect` is for the hosted AutoGPT. Printed
    after a `revoke` for another, and run as printed where the hosted one
    can sign in, it would write this computer's start-at-login entry for
    the hosted one and start the service again for it."""
    for_another = ("--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES)

    said, _err = _revoked(tmp_path, monkeypatch, capsys, *for_another)

    assert said == (
        f"Tokens revoked. Run `autogpt-shim --platform-url {BACKEND} --platform-oauth-url "
        f"{SIGN_IN_PAGES} connect` to sign in and connect again."
    )
    # By the helper `connect` types its own commands with: the two can't drift.
    args = cli._build_parser().parse_args([*for_another, "revoke"])
    assert f"`{connect.typed_with(args)('connect')}`" in said


def test_revoke_names_connect_with_the_config_file_it_was_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    said, _err = _revoked(tmp_path, monkeypatch, capsys, config="")

    # Typed as a shell takes it: a path with a backslash in it (a Windows
    # runner's temporary folder) is in quotes.
    typed = shlex.join(["autogpt-shim", "--config", str(tmp_path / "config.toml"), "connect"])
    assert said == f"Tokens revoked. Run `{typed}` to sign in and connect again."


def test_revoke_for_the_hosted_autogpt_names_the_short_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    said, _err = _revoked(tmp_path, monkeypatch, capsys)

    assert said == "Tokens revoked. Run `autogpt-shim connect` to sign in and connect again."


@pytest.mark.parametrize(
    "why", ["a session of one chat", "a setting only this terminal has", "windows"]
)
def test_revoke_names_auth_where_connect_would_not_take_it_from_there(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    why: str,
) -> None:
    """`connect` ends 78 for a session_id, and for a setting the service
    would not get, and on Windows it only says that AutoGPT is an app
    there. `auth` is what signs in again in each, as it did before. It
    is typed with the options the `revoke` was given, as `connect` is: a
    bare `auth` signs in to the hosted AutoGPT, and not to the one whose
    sign-in was just ended."""
    if why == "a setting only this terminal has":
        monkeypatch.setenv("AUTOGPT_SHIM_OAUTH_CLIENT_ID", "another-client")

    said, err = _revoked(
        tmp_path,
        monkeypatch,
        capsys,
        config='session_id = "chat-1"\n' if why == "a session of one chat" else None,
        platform="windows" if why == "windows" else "linux",
    )

    typed = "autogpt-shim auth"
    if why == "a session of one chat":
        typed = shlex.join(["autogpt-shim", "--config", str(tmp_path / "config.toml"), "auth"])
    assert said == f"Tokens revoked. Run `{typed}` to re-authenticate."
    # And nothing of why `connect` would not: that is asked, not said.
    assert "Configuration error" not in err and "session_id" not in err


def test_revoke_names_auth_for_the_autogpt_it_was_run_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for_another = ("--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES)
    monkeypatch.setenv("AUTOGPT_SHIM_OAUTH_CLIENT_ID", "another-client")

    said, _err = _revoked(tmp_path, monkeypatch, capsys, *for_another)

    assert said == (
        f"Tokens revoked. Run `autogpt-shim --platform-url {BACKEND} --platform-oauth-url "
        f"{SIGN_IN_PAGES} auth` to re-authenticate."
    )


@pytest.mark.parametrize(
    ("folder", "quoted"),
    [
        ("my folder", "my folder"),
        ("a&b", "a&b"),
        ("it's", "it''s"),
    ],
    ids=["a space", "an ampersand", "a single quote"],
)
def test_on_windows_revoke_types_the_command_as_powershell_takes_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    folder: str,
    quoted: str,
) -> None:
    """The line is for PowerShell there, which is what a person on Windows
    is told to use. A word it would read as more than a word is in single
    quotes, with a single quote of its own written twice: in double
    quotes, which `cmd` takes, PowerShell fills in a `$`, and with no
    quotes an `&` ends the command."""
    settings = tmp_path / folder / "settings.toml"
    settings.parent.mkdir()
    settings.write_text("", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["autogpt-shim", "--config", str(settings), "revoke"])
    _through_the_command_line(tmp_path, monkeypatch, platform="windows")

    async def ended(self: auth.OAuthFlow) -> bool:
        return True

    monkeypatch.setattr(auth.OAuthFlow, "revoke_tokens", ended)
    capsys.readouterr()
    cli.main()

    said = capsys.readouterr().out.rstrip("\n").splitlines()[-1]
    path = str(tmp_path / quoted / "settings.toml")
    assert said == f"Tokens revoked. Run `autogpt-shim --config '{path}' auth` to re-authenticate."
    assert '"' not in said


_AT = r"C:\Users\alex\AppData\Local\autogpt-local-executor\autogpt-shim\autogpt-shim.exe"


@pytest.mark.parametrize(
    ("words", "typed"),
    [
        # Nothing PowerShell reads as its own: as it is, an address included.
        (
            ["autogpt-shim", "--platform-url", "https://backend.example.com", "connect"],
            "autogpt-shim --platform-url https://backend.example.com connect",
        ),
        (
            [_AT, "--config", r"C:\Users\alex\shim.toml", "auth"],
            rf"{_AT} --config C:\Users\alex\shim.toml auth",
        ),
        # A space, and each character that would end the word or the command.
        (
            ["autogpt-shim", "--config", r"C:\A B\shim.toml"],
            r"autogpt-shim --config 'C:\A B\shim.toml'",
        ),
        (["autogpt-shim", "--config", r"C:\a&b.toml"], r"autogpt-shim --config 'C:\a&b.toml'"),
        (["autogpt-shim", "--config", r"C:\a;b|c.toml"], r"autogpt-shim --config 'C:\a;b|c.toml'"),
        (["autogpt-shim", "--config", r"C:\a,b.toml"], r"autogpt-shim --config 'C:\a,b.toml'"),
        (
            ["autogpt-shim", "--config", r"C:\(a)\{b}.toml"],
            r"autogpt-shim --config 'C:\(a)\{b}.toml'",
        ),
        (
            ["autogpt-shim", "--config", r"C:\$HOME\`a.toml"],
            r"autogpt-shim --config 'C:\$HOME\`a.toml'",
        ),
        (["autogpt-shim", "--config", "@a.toml"], "autogpt-shim --config '@a.toml'"),
        (["autogpt-shim", "--config", "#a.toml"], "autogpt-shim --config '#a.toml'"),
        (["autogpt-shim", "--config", 'a"b.toml'], "autogpt-shim --config 'a\"b.toml'"),
        (["autogpt-shim", "--config", ""], "autogpt-shim --config ''"),
        # A single quote of the word's own is written twice, and so is each
        # of the curled ones, which PowerShell reads as single quotes too.
        (["autogpt-shim", "--config", r"C:\it's.toml"], r"autogpt-shim --config 'C:\it''s.toml'"),
        (
            ["autogpt-shim", "--config", "C:\\it\u2019s \u2018a\u201a\u201b.toml"],
            "autogpt-shim --config 'C:\\it\u2019\u2019s \u2018\u2018a\u201a\u201a\u201b\u201b.toml'",
        ),
        # A program whose path is in quotes is a string to PowerShell: it is
        # run with the call operator.
        (
            [r"C:\Program Files\AutoGPT\autogpt-shim.exe", "--config", r"C:\a&b.toml", "connect"],
            r"& 'C:\Program Files\AutoGPT\autogpt-shim.exe' --config 'C:\a&b.toml' connect",
        ),
    ],
)
def test_a_command_for_windows_is_typed_word_by_word_as_powershell_takes_it(
    words: list[str], typed: str
) -> None:
    assert connect.powershell_line(words) == typed


_A_POWERSHELL = shutil.which("pwsh") or shutil.which("powershell")


@pytest.mark.skipif(_A_POWERSHELL is None, reason="there is no PowerShell here to read the line")
@pytest.mark.parametrize(
    "folder",
    ["plain", "my folder", "a&b", "it's", "50% of $HOME `x` (y) {z}; a,b @c #d"],
    ids=["plain", "a space", "an ampersand", "a single quote", "the rest"],
)
def test_powershell_itself_reads_each_word_of_the_line_as_one(tmp_path: Path, folder: str) -> None:
    """The line as a person pastes it, read by a real PowerShell: what is
    run is given each word as it was, and the program, whose path has a
    space in it, is run."""
    assert _A_POWERSHELL is not None
    program = tmp_path / "my programs" / "what it was given.ps1"
    program.parent.mkdir()
    program.write_text("ConvertTo-Json -Compress -InputObject @($args)\n", encoding="utf-8")
    given = [
        "--config",
        str(tmp_path / folder / "settings.toml"),
        "--platform-url",
        "https://backend.example.com",
        "auth",
    ]

    line = connect.powershell_line([str(program), *given])

    assert line.startswith("& '")
    read = subprocess.run(
        [
            _A_POWERSHELL,
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            line,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
        check=False,
    )
    assert read.returncode == 0, read.stdout + read.stderr
    assert json.loads(read.stdout) == given


def test_on_a_mac_or_linux_revoke_types_the_command_as_sh_takes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A path with a space in it is in single quotes there, which is how
    `sh` takes it as one word and as it is: inside the double quotes that
    Windows takes, `sh` would put its own value in the place of a `$HOME`."""
    folder = tmp_path / "my $HOME folder"
    folder.mkdir()
    (folder / "settings.toml").write_text("", encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv", ["autogpt-shim", "--config", str(folder / "settings.toml"), "revoke"]
    )
    _through_the_command_line(tmp_path, monkeypatch)

    async def ended(self: auth.OAuthFlow) -> bool:
        return True

    monkeypatch.setattr(auth.OAuthFlow, "revoke_tokens", ended)
    capsys.readouterr()
    cli.main()

    said = capsys.readouterr().out.rstrip("\n").splitlines()[-1]
    typed = shlex.join(["autogpt-shim", "--config", str(folder / "settings.toml"), "connect"])
    assert f"'{folder / 'settings.toml'}'" in typed and '"' not in typed
    assert said == f"Tokens revoked. Run `{typed}` to sign in and connect again."


@pytest.mark.parametrize("why", ["connect", "auth"])
def test_revoke_says_how_to_sign_in_again_on_an_output_that_cannot_carry_the_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, why: str
) -> None:
    """The sign-in is ended by then. A config file named in another
    alphabet, on an output that takes ASCII and nothing else, ended the
    command with a traceback and status 1 in place of the line that says
    how to sign in again."""
    _through_the_command_line(tmp_path, monkeypatch)
    settings = tmp_path / "café.toml"
    settings.write_text('session_id = "chat-1"\n' if why == "auth" else "", encoding="utf-8")

    async def ended(self: auth.OAuthFlow) -> bool:
        return True

    monkeypatch.setattr(auth.OAuthFlow, "revoke_tokens", ended)
    monkeypatch.setattr(sys, "argv", ["autogpt-shim", "--config", str(settings), "revoke"])
    written = io.BytesIO()
    strict = io.TextIOWrapper(written, encoding="ascii", errors="strict", write_through=True)
    monkeypatch.setattr(sys, "stdout", strict)

    cli.main()  # ends 0, by returning

    said, after = written.getvalue().decode("ascii").rstrip("\n").splitlines()[-2:]
    assert said.startswith("Tokens revoked. Run `")
    # The name as an escape, which is what that output can show of it.
    assert "caf\\xe9.toml" in said and f" {why}` to " in said
    # And so the command is not one to run as it stands, which is said.
    assert after == (
        "The file's name has a character this terminal can't show, so the command above is "
        "not exact: type the real name in its place."
    )


@pytest.mark.parametrize("named", ["café.toml", "settings.toml"])
def test_revoke_says_no_more_than_the_command_where_the_output_can_carry_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, named: str
) -> None:
    """The command is the one to run wherever the output shows it as it
    is, and nothing is added to it: the line about a name that can't be
    shown is for a name that could not be."""
    _through_the_command_line(tmp_path, monkeypatch)
    settings = tmp_path / named
    settings.write_text("", encoding="utf-8")

    async def ended(self: auth.OAuthFlow) -> bool:
        return True

    monkeypatch.setattr(auth.OAuthFlow, "revoke_tokens", ended)
    monkeypatch.setattr(sys, "argv", ["autogpt-shim", "--config", str(settings), "revoke"])
    written = io.BytesIO()
    carries_it = io.TextIOWrapper(written, encoding="utf-8", errors="strict", write_through=True)
    monkeypatch.setattr(sys, "stdout", carries_it)

    cli.main()  # ends 0, by returning

    typed = shlex.join(["autogpt-shim", "--config", str(settings), "connect"])
    assert written.getvalue().decode("utf-8").splitlines()[-1] == (
        f"Tokens revoked. Run `{typed}` to sign in and connect again."
    )
    assert "can't show" not in written.getvalue().decode("utf-8")


@pytest.mark.parametrize("command", ["status", "revoke", "pause"])
def test_every_other_command_still_prints_the_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    """Left out of `connect`, and of `connect` alone."""
    _through_the_command_line(tmp_path, monkeypatch)

    async def ended(self: auth.OAuthFlow) -> bool:
        return True

    monkeypatch.setattr(auth.OAuthFlow, "revoke_tokens", ended)
    monkeypatch.setattr(sys, "argv", ["autogpt-shim", command])
    capsys.readouterr()
    try:
        cli.main()
    except SystemExit:
        pass

    assert capsys.readouterr().out.startswith("WARNING: This is experimental, untested software.\n")


def test_the_warning_is_left_out_of_connect_and_of_no_other_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every command the parser has is started through the program's own
    `main`, and stopped at the first thing it does that a person could
    see: the first line it prints, or `connect` being run. For every
    command but `connect` that first line is the warning's."""
    parser = cli._build_parser()
    (commands,) = (action.choices for action in parser._actions if isinstance(action.choices, dict))
    assert "connect" in commands and len(commands) > 8
    # The one command that takes nothing without a word after it.
    needs = {"audit": ["verify"]}

    class Reached(Exception):
        pass

    def printed(*words: object, **_how: object) -> None:
        raise Reached(str(words[0]) if words else "")

    def connects(args: object) -> int:
        raise Reached("connect is run")

    monkeypatch.setattr("builtins.print", printed)
    monkeypatch.setattr(connect, "run", connects)
    first = {}
    for name in commands:
        monkeypatch.setattr(sys, "argv", ["autogpt-shim", name, *needs.get(name, [])])
        with pytest.raises(Reached) as reached:
            cli.main()
        first[name] = str(reached.value)

    assert first.pop("connect") == "connect is run"
    assert set(first.values()) == {"WARNING: This is experimental, untested software."}, first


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

    # All it says, there too: a run of `connect` prints no warning.
    assert capsys.readouterr().out == (
        "On Windows, AutoGPT is an app, which signs this computer in and starts at login by "
        "itself. Download it from the Local PC setup in AutoGPT. This command is for a Mac or a "
        "Linux computer.\n"
    )
    assert signed_in == [] and systemd.calls == []


def test_on_a_computer_it_has_no_start_at_login_for_it_gives_the_two_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    systemd = _through_the_command_line(tmp_path, monkeypatch, platform="freebsd")

    assert _main(tmp_path, "connect", config=False) == connect.NOT_CONNECTED

    assert capsys.readouterr().out == (
        "AutoGPT can't set itself to start at login on this kind of computer (freebsd). Sign "
        "this computer in, then start it:\n  autogpt-shim auth\n  autogpt-shim start\n"
    )
    assert systemd.calls == []


# ── Run as root ──────────────────────────────────────────────────────────────

# What a run as root says first, on the stream a refusal goes to, with a
# line of its own after it: to somebody logged in as root, and to somebody
# who put `sudo` in front.
_WARNED = f"{connect.SAYS_AS_ROOT}\n\n"
_WARNED_WITH_SUDO = f"{connect.SAYS_AS_ROOT} {connect.SAYS_WITHOUT_SUDO}\n\n"


def _as_root(monkeypatch: pytest.MonkeyPatch, *, sudo_from: str | None = None) -> None:
    """Stand in for a run as root: no test is root's, and none needs to
    be. `sudo_from` is the account sudo says it was run from."""
    monkeypatch.setattr(as_root, "effective_user", lambda: 0)
    monkeypatch.delenv(connect.WARNED_OF_ROOT_BY, raising=False)
    monkeypatch.delenv("SUDO_UID", raising=False)
    if sudo_from is not None:
        monkeypatch.setenv("SUDO_UID", sudo_from)


def test_the_warning_says_autogpt_and_this_computer_and_names_no_part_of_it() -> None:
    """The two sentences, word for word: they are read by somebody who was
    shown one command, and are the product owner's to change."""
    assert connect.SAYS_AS_ROOT == (
        "Warning: you are running this as root, so AutoGPT will run as root on this computer, "
        "and so will anything a chat does on it."
    )
    assert connect.SAYS_WITHOUT_SUDO == (
        "To set it up for your own account instead, run this again without sudo."
    )
    _names_no_part([connect.SAYS_AS_ROOT, connect.SAYS_WITHOUT_SUDO])
    assert "AutoGPT" in connect.SAYS_AS_ROOT and "this computer" in connect.SAYS_AS_ROOT


def test_run_as_root_the_command_warns_before_the_sign_in_and_then_connects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`autogpt-shim connect` by itself, by somebody who put `sudo` in
    front. The warning is all it has said when the sign-in begins, it is
    said once, and the run then does every step and ends connected: it is
    a warning, and nobody is turned away."""
    said_before_the_sign_in = []

    def signs_in(flow: auth.OAuthFlow, *, ask: Callable[[str, int], None] | None = None) -> None:
        said_before_the_sign_in.append(capsys.readouterr())
        assert ask is not None
        ask(flow._build_auth_url("challenge", state="state", redirect_port=PORT), PORT)

    systemd = _through_the_command_line(tmp_path, monkeypatch, sign_in=signs_in)
    _as_root(monkeypatch, sudo_from="1000")

    status = _main(
        tmp_path, "connect", "--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES
    )

    assert status == connect.CONNECTED
    (before,) = said_before_the_sign_in
    assert before.err == _WARNED_WITH_SUDO
    assert before.out == ""
    after = capsys.readouterr()
    # Once: nothing more of it follows.
    assert after.err == ""
    lines = after.out.splitlines()
    assert lines[0].startswith("Opening your browser to sign this computer in to AutoGPT.")
    assert lines[-3:] == [
        connect.SAYS_SIGNED_IN,
        connect.SAYS_WAITING_TO_CONNECT,
        connect.SAYS_CONNECTED,
    ]
    assert systemd.did() == _THE_WHOLE_OF_IT


def _run_by(
    who: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *arguments: str,
    no_manager: bool,
) -> tuple[int, str, str, list[str]]:
    """`autogpt-shim <arguments>` on a computer of its own, run by `who`:
    how it ended, what it said on each stream, with the computer's folder
    as a word, and what it asked of systemd."""
    folder = tmp_path / who
    folder.mkdir()
    systemd = _through_the_command_line(folder, monkeypatch)
    if no_manager:
        systemd.no_manager = "Failed to connect to bus: No medium found"
    if who == "root":
        _as_root(monkeypatch)
    capsys.readouterr()
    status = _main(folder, *arguments)
    said = capsys.readouterr()
    return (
        status,
        said.out.replace(str(folder), "<folder>"),
        said.err.replace(str(folder), "<folder>"),
        list(systemd.calls),
    )


@pytest.mark.parametrize(
    ("arguments", "no_manager", "ends"),
    [
        (
            ("connect", "--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES),
            False,
            connect.CONNECTED,
        ),
        (("connect", "--platform-url", BACKEND), True, connect.NOT_CONNECTED),
        (("connect", "--platform-url", "http://platform.example.com"), False, connect.SETTING),
    ],
    ids=["connected", "no service manager", "an address it refuses"],
)
def test_for_root_nothing_changes_but_the_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    arguments: tuple[str, ...],
    no_manager: bool,
    ends: int,
) -> None:
    """The same steps, the same status and the same other lines as for
    anybody, however the run ends: the warning is the one thing added, and
    it comes first."""
    anybody = _run_by("anybody", tmp_path, monkeypatch, capsys, *arguments, no_manager=no_manager)
    root = _run_by("root", tmp_path, monkeypatch, capsys, *arguments, no_manager=no_manager)

    status, out, err, asked = anybody
    assert status == ends
    assert connect.SAYS_AS_ROOT not in out + err
    assert root == (status, out, _WARNED + err, asked)


@pytest.mark.parametrize(
    ("sudo_says", "has_an_account_of_their_own"),
    [
        ("1000", True),
        ("501", True),
        # Logged in as root, with no sudo anywhere.
        (None, False),
        # Root ran sudo: there is no other account to run it from.
        ("0", False),
        ("00", False),
        # Nothing sudo writes.
        ("", False),
        ("-1", False),
        ("1000 ", False),
        ("tester", False),
        ("\uff11\uff10\uff10\uff10", False),
    ],
)
def test_only_a_run_through_sudo_is_told_to_run_it_again_without(
    monkeypatch: pytest.MonkeyPatch, sudo_says: str | None, has_an_account_of_their_own: bool
) -> None:
    """Somebody who put `sudo` in front has an account of their own, and
    sudo says which. Somebody logged in as root may have no other, and is
    told nothing they can't do."""
    _as_root(monkeypatch, sudo_from=sudo_says)

    warning = connect.root_warning(os.environ)

    if has_an_account_of_their_own:
        assert warning == f"{connect.SAYS_AS_ROOT} {connect.SAYS_WITHOUT_SUDO}"
    else:
        assert warning == connect.SAYS_AS_ROOT


def test_a_run_the_installer_started_is_not_warned_a_second_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The installer says the warning before it downloads anything, and
    leaves its own process ID for the build it then starts. The build
    takes that from the process that started it and from no other: a
    value left in a shell's profile, or by an installer that ran before,
    keeps no later run quiet."""
    _as_root(monkeypatch, sudo_from="1000")
    monkeypatch.setattr(os, "getppid", lambda: 4242)

    monkeypatch.setenv(connect.WARNED_OF_ROOT_BY, "4242")
    assert connect.root_warning(os.environ) is None

    for another in ("4243", "424", "1", "0", "", "yes", " 4242", "4242\n"):
        monkeypatch.setenv(connect.WARNED_OF_ROOT_BY, another)
        assert connect.root_warning(os.environ) == (
            f"{connect.SAYS_AS_ROOT} {connect.SAYS_WITHOUT_SUDO}"
        ), another


def test_nothing_is_said_of_the_installers_word_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The variable the installer leaves is in the terminal of the run it
    starts, as a setting would be, and is none: AutoGPT started at login
    has no use for it, so the run notes nothing and refuses nothing for
    it, whoever left it there."""
    systemd = _through_the_command_line(tmp_path, monkeypatch)
    _as_root(monkeypatch, sudo_from="1000")
    monkeypatch.setattr(os, "getppid", lambda: 4242)

    for left_by, warned in (("4242", ""), ("4243", _WARNED_WITH_SUDO)):
        monkeypatch.setenv(connect.WARNED_OF_ROOT_BY, left_by)
        systemd.calls.clear()
        capsys.readouterr()

        assert _main(tmp_path, "connect", "--platform-url", BACKEND) == connect.CONNECTED

        said = capsys.readouterr()
        assert said.err == warned
        assert "Note:" not in said.out and connect.WARNED_OF_ROOT_BY not in said.out
        assert said.out.splitlines()[-1] in (connect.SAYS_CONNECTED, connect.SAYS_ALREADY_CONNECTED)


def test_an_ordinary_account_is_told_nothing_whatever_sudo_left_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`sudo -u somebody` runs it as an ordinary account, with sudo's
    variables set all the same. And Windows, where the app is what
    connects a computer, has no such account to ask about."""
    systemd = _through_the_command_line(tmp_path, monkeypatch)
    systemd.no_manager = "Failed to connect to bus: No medium found"
    monkeypatch.setenv("SUDO_UID", "1000")
    for nobody_to_warn in (1000, 1, None):
        monkeypatch.setattr(as_root, "effective_user", lambda who=nobody_to_warn: who)
        assert connect.root_warning(os.environ) is None

    assert _main(tmp_path, "connect") == connect.NOT_CONNECTED

    said = capsys.readouterr()
    assert said.err == ""
    assert connect.SAYS_AS_ROOT not in said.out


def _handed_anothers_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Stand in for root, handed the home folder of whoever ran sudo, as
    a Mac's sudo hands it. That folder is returned. Root's own home is the
    one the stand-ins for this computer know (`home`)."""
    theirs = tmp_path / "theirs"
    theirs.mkdir()

    def owner_of(folder: str) -> int:
        asked = Path(os.path.abspath(folder))
        return 1000 if asked == theirs or theirs in asked.parents else 0

    monkeypatch.setattr(as_root, "effective_user", lambda: 0)
    monkeypatch.setattr(as_root, "_owner_of", owner_of)
    monkeypatch.setattr(as_root, "_roots_own_home", lambda: str(tmp_path / "home"))
    monkeypatch.delenv(connect.WARNED_OF_ROOT_BY, raising=False)
    monkeypatch.setenv("SUDO_UID", "1000")
    monkeypatch.setenv("HOME", str(theirs))
    return theirs


def test_root_handed_anothers_home_connects_the_computer_in_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run as root writes into no home folder that belongs to another
    account. Handed one, and the folders that account's environment
    names, `connect` writes its entry under root's own home, the service
    it starts keeps what it says of itself there, and nothing of the
    other account's is made or touched: its own run, without sudo, finds
    its home as it left it."""
    systemd = _through_the_command_line(tmp_path, monkeypatch)
    theirs = _handed_anothers_home(tmp_path, monkeypatch)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(theirs / ".config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(theirs / ".local" / "state"))

    status = _main(
        tmp_path,
        "connect",
        "--platform-url",
        BACKEND,
        "--platform-oauth-url",
        SIGN_IN_PAGES,
        config=False,
    )

    assert status == connect.CONNECTED
    own = tmp_path / "home"
    assert (own / ".config" / "systemd" / "user" / UNIT).is_file()
    assert systemd.did() == _THE_WHOLE_OF_IT
    (daemon,) = _STARTED
    assert own in daemon.where.parents
    assert list(theirs.rglob("*")) == []
    said = capsys.readouterr()
    # Warned as any root is, and told nothing more: no new sentence.
    assert said.err == _WARNED_WITH_SUDO
    assert said.out.splitlines()[-1] == connect.SAYS_CONNECTED
    assert str(theirs) not in said.out


def test_every_command_goes_by_roots_own_home_before_it_does_anything_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not `connect` alone: each command reads what another wrote, and
    `connect` prints commands for the person to run next (`status`,
    `start`), which have to look where it wrote. Every command the parser
    has is started through the program's own `main` and stopped at the
    first thing it does that a person could see. By then its home folder
    is root's own."""
    theirs = _handed_anothers_home(tmp_path, monkeypatch)
    parser = cli._build_parser()
    (commands,) = (action.choices for action in parser._actions if isinstance(action.choices, dict))
    assert {"connect", "start", "status", "install", "revoke"} <= set(commands)
    needs = {"audit": ["verify"]}

    class Reached(Exception):
        pass

    def reached(*_said: object, **_how: object) -> None:
        raise Reached(os.environ["HOME"])

    monkeypatch.setattr("builtins.print", reached)
    monkeypatch.setattr(connect, "run", reached)
    goes_by = {}
    for name in commands:
        monkeypatch.setenv("HOME", str(theirs))
        monkeypatch.setattr(sys, "argv", ["autogpt-shim", name, *needs.get(name, [])])
        with pytest.raises(Reached) as stopped:
            cli.main()
        goes_by[name] = str(stopped.value)

    assert set(goes_by.values()) == {str(tmp_path / "home")}, goes_by


def test_root_on_a_mac_with_no_keychain_is_told_so_before_the_sign_in(
    mac: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Root's own home on a Mac has no keychain unless somebody made one.
    macOS would ask for one on the screen once there was a sign-in to
    keep ("Keychain Not Found"), after the person had signed in, and the
    run would wait on that with nothing said and no end. `connect` says
    what it says of any keychain it can't reach, before the sign-in, and
    ends as a run through Linux's sudo does."""
    asked: list[object] = []
    monkeypatch.setattr(as_root, "effective_user", lambda: 0)
    monkeypatch.setattr(as_root, "_default_keychain_status", lambda: -25307)
    monkeypatch.setattr(
        auth.KeychainTokenStore, "signed_in", lambda self: asked.append(self) or False
    )
    # The keychain's answer as the command itself asks for it.
    mac._kept = connect._kept_sign_in_of(ShimConfig(), "darwin")  # type: ignore[method-assign]

    assert mac.connect() == connect.NOT_CONNECTED

    assert mac.said == [
        "No keychain can be reached from this terminal, and one is where AutoGPT keeps its "
        "sign-in.",
        "AutoGPT is installed on this Mac, and not set to start at login. Whether it is signed "
        "in can't be read until the keychain can be.",
        "Set one up, then run this again:",
        "  autogpt-shim connect",
    ]
    assert asked == [] and mac.sign_in.times == 0 and mac.browser == []
    assert mac.launchd.did() == []
    assert not _plist(mac).exists()


@pytest.mark.parametrize(
    ("platform", "account", "macos_says"),
    [
        # Root with a keychain somebody made for it.
        ("darwin", 0, 0),
        # An ordinary account: macOS's own dialog is on that account's
        # screen, and is theirs to answer.
        ("darwin", 501, -25307),
        ("linux", 0, -25307),
    ],
    ids=["root with a keychain", "an ordinary account", "Linux"],
)
def test_every_other_account_is_asked_of_its_keychain_as_before(
    monkeypatch: pytest.MonkeyPatch, platform: str, account: int, macos_says: int
) -> None:
    asked: list[object] = []
    monkeypatch.setattr(as_root, "effective_user", lambda: account)
    monkeypatch.setattr(as_root, "_default_keychain_status", lambda: macos_says)
    monkeypatch.setattr(
        auth.KeychainTokenStore, "signed_in", lambda self: asked.append(self) or True
    )

    assert connect._kept_sign_in_of(ShimConfig(), platform)() is True

    assert len(asked) == 1


# ── Commands and computer use: what is off stays off ────────────────────────

_OFF = {"shell": "enable_shell", "computer-use": "enable_computer_use"}


def _the_entrys_switches(tmp_path: Path, platform: str = "linux") -> list[str]:
    """What the entry in place gives `start` after the word itself."""
    arguments = install.autostart_arguments(home=tmp_path / "home", platform_name=platform)
    assert arguments is not None
    return arguments[arguments.index("start") + 1 :]


def _held_by_the_entry(platform: str, home: Path) -> dict[str, bool]:
    """What the entry in place says of commands and computer use, by
    setting, as `connect` reads it: {} where there is no entry."""
    in_place = connect.entry_in_place(platform, home)
    return {} if in_place is None else cli._switches_given(in_place.options)


def _the_services_daemon() -> local_state.State:
    """What the daemon the stand-in for systemd started last says of itself."""
    written = local_state.read(_STARTED[-1].where)
    assert written is not None
    return written


def _ready_for(
    tmp_path: Path, *arguments: str, platform: str = "linux", config: bool = True
) -> tuple[tuple[ShimConfig, connect.Entry, list[str]] | None, list[str]]:
    """What a run of `connect <arguments>` would go by, with nothing done,
    and what it was refused with. As `_main`, it names the test's config
    file unless told not to."""
    refused: list[str] = []
    named = ["--config", str(tmp_path / "config.toml")] if config else []
    args = cli._build_parser().parse_args([*named, "connect", *arguments])
    ready = connect._ready(args, platform, refuse=refused.append)
    return (None if ready is None else (ready.config, ready.entry, ready.notes)), refused


def test_connect_takes_the_two_switches_that_install_takes_in_the_same_words() -> None:
    parser = cli._build_parser()
    (commands,) = (action.choices for action in parser._actions if isinstance(action.choices, dict))

    def switches(command: str) -> dict[str, str | None]:
        return {
            option: action.help
            for action in commands[command]._actions
            for option in action.option_strings
            if option.startswith(("--disable-", "--enable-"))
        }

    assert set(switches("connect")) == {
        "--disable-shell",
        "--enable-shell",
        "--disable-computer-use",
        "--enable-computer-use",
    }
    assert switches("connect") == switches("install")
    assert switches("connect").items() <= switches("start").items()
    # And the table of what a terminal's settings come to says so.
    assert {
        name for name, made in connect.TERMINAL_SETTINGS.items() if made is connect.Terminal.SWITCH
    } == {environment_variable(setting) for setting, _name, _what in cli._SWITCHES}


@pytest.mark.parametrize("name", ["shell", "computer-use"])
def test_a_switch_given_to_connect_is_in_the_entry_and_the_service_runs_without_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
) -> None:
    """`connect --disable-shell` is the switch on a Mac or a Linux
    computer: the entry's `start` gets the option, the service is started
    with it, and `status` says what that service runs without."""
    systemd = _through_the_command_line(tmp_path, monkeypatch)

    assert _main(tmp_path, "connect", f"--disable-{name}") == connect.CONNECTED

    assert _the_entrys_switches(tmp_path) == [f"--disable-{name}"]
    assert systemd.did() == _THE_WHOLE_OF_IT
    daemon = _the_services_daemon()
    assert daemon.connected
    assert (daemon.commands, daemon.computer_use) == (name != "shell", name != "computer-use")
    # The last line is the approved one, as with no switch.
    assert capsys.readouterr().out.splitlines()[-1] == connect.SAYS_CONNECTED

    monkeypatch.setattr(
        sys, "argv", ["autogpt-shim", "--config", str(tmp_path / "config.toml"), "status"]
    )
    cli.main()
    said = capsys.readouterr().out
    assert f"  Commands: {'off' if name == 'shell' else 'on'}\n" in said
    assert f"  Computer use: {'off' if name == 'computer-use' else 'on'}\n" in said


@pytest.mark.parametrize("name", ["shell", "computer-use"])
def test_a_switch_that_is_off_stays_off_when_connect_is_run_again_without_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
) -> None:
    """The card's command pasted again runs `connect` with no switch. It
    must not turn back on what a person turned off: not where nothing is
    left to do, and not where the service is written and started again."""
    systemd = _through_the_command_line(tmp_path, monkeypatch)
    assert _main(tmp_path, "connect", f"--disable-{name}") == connect.CONNECTED
    capsys.readouterr()

    systemd.calls.clear()
    assert _main(tmp_path, "connect") == connect.CONNECTED

    assert capsys.readouterr().out == f"{connect.SAYS_ALREADY_CONNECTED}\n"
    assert systemd.calls == [_ASKED]
    assert _the_entrys_switches(tmp_path) == [f"--disable-{name}"]

    # After an update, or a setting that changed: all of it again, and
    # still without it.
    (tmp_path / "config.toml").write_text('display_name = "The study"\n', encoding="utf-8")
    systemd.calls.clear()
    assert _main(tmp_path, "connect") == connect.CONNECTED

    assert systemd.did() == _THE_WHOLE_OF_IT
    assert _the_entrys_switches(tmp_path) == [f"--disable-{name}"]
    assert (
        getattr(_the_services_daemon(), "commands" if name == "shell" else "computer_use") is False
    )


def test_connect_reads_the_entry_it_wrote_for_a_folder_with_a_line_separator_in_its_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A folder's name may hold U+2028, which Python's splitlines() takes
    for a line's end and nothing that writes or runs the entry does. The
    first run wrote the config file's path into the unit, and the next
    could not read its own entry: it ended 78, and said that whether
    commands were turned off in it was not known."""
    systemd = _through_the_command_line(tmp_path, monkeypatch)
    folder = tmp_path / "my\u2028folder"
    try:
        folder.mkdir()
    except OSError as refused:
        pytest.skip(f"this computer's files take no such name ({refused})")
    settings = folder / "config.toml"
    settings.write_text("", encoding="utf-8")
    command = ["--config", str(settings), "connect"]
    assert _main(tmp_path, *command, "--disable-shell", config=False) == connect.CONNECTED
    # The character is in the unit as it was given, on the command's line.
    unit = install.linux_systemd_unit_path(tmp_path / "home").read_text(encoding="utf-8")
    (command_line,) = (line for line in unit.split("\n") if line.startswith("ExecStart="))
    assert "my\u2028folder" in command_line
    capsys.readouterr()

    # Pasted again with no switch: the entry in place is read for what it
    # turns off, and says so.
    systemd.calls.clear()
    assert _main(tmp_path, *command, config=False) == connect.CONNECTED

    said = capsys.readouterr()
    assert said.err == ""
    assert said.out == f"{connect.SAYS_ALREADY_CONNECTED}\n"
    assert systemd.calls == [_ASKED]
    assert _the_entrys_switches(tmp_path) == ["--disable-shell"]


def test_only_the_option_that_asks_for_one_turns_it_on_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    systemd = _through_the_command_line(tmp_path, monkeypatch)
    assert (
        _main(tmp_path, "connect", "--disable-shell", "--disable-computer-use") == connect.CONNECTED
    )
    assert _the_entrys_switches(tmp_path) == ["--disable-shell", "--disable-computer-use"]

    systemd.calls.clear()
    assert _main(tmp_path, "connect", "--enable-shell") == connect.CONNECTED

    # The one that was asked for, and the other as it was.
    assert _the_entrys_switches(tmp_path) == ["--enable-shell", "--disable-computer-use"]
    assert systemd.did() == _THE_WHOLE_OF_IT
    daemon = _the_services_daemon()
    assert (daemon.commands, daemon.computer_use) == (True, False)
    # And what was asked for stays asked for: the entry is left as it is.
    systemd.calls.clear()
    capsys.readouterr()
    assert _main(tmp_path, "connect") == connect.CONNECTED
    assert capsys.readouterr().out == f"{connect.SAYS_ALREADY_CONNECTED}\n"
    assert _the_entrys_switches(tmp_path) == ["--enable-shell", "--disable-computer-use"]
    # Off wins where both are given, as it does for `start` and `install`.
    assert _main(tmp_path, "connect", "--enable-shell", "--disable-shell") == connect.CONNECTED
    assert _the_entrys_switches(tmp_path) == ["--disable-shell", "--disable-computer-use"]


@pytest.mark.parametrize("name", ["shell", "computer-use"])
def test_a_terminal_that_turns_one_off_has_it_written_into_the_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    name: str,
) -> None:
    """AutoGPT started at login gets nothing of the terminal. A terminal
    that turns commands off was told so in a note, and the service ran
    them: both are on unless something turns them off."""
    _through_the_command_line(tmp_path, monkeypatch)
    monkeypatch.setenv(environment_variable(_OFF[name]), "false")

    assert _main(tmp_path, "connect") == connect.CONNECTED

    assert _the_entrys_switches(tmp_path) == [f"--disable-{name}"]
    assert (
        getattr(_the_services_daemon(), "commands" if name == "shell" else "computer_use") is False
    )
    said = capsys.readouterr().out
    assert "Note:" not in said and environment_variable(_OFF[name]) not in said


@pytest.mark.parametrize(
    ("given", "turned_off_here", "in_place", "written"),
    [
        # Nothing said anywhere: the entry says nothing, and the file decides.
        ({}, set(), {}, ()),
        # This run's options, whatever else says otherwise.
        ({"enable_shell": False}, set(), {"enable_shell": True}, ("--disable-shell",)),
        ({"enable_shell": True}, {"enable_shell"}, {"enable_shell": False}, ("--enable-shell",)),
        # The terminal turns one off.
        ({}, {"enable_computer_use"}, {}, ("--disable-computer-use",)),
        ({}, {"enable_shell"}, {"enable_shell": True}, ("--disable-shell",)),
        # The entry in place: off stays off, and asked for stays asked for.
        ({}, set(), {"enable_shell": False}, ("--disable-shell",)),
        ({}, set(), {"enable_computer_use": True}, ("--enable-computer-use",)),
        (
            {"enable_computer_use": True},
            set(),
            {"enable_shell": False, "enable_computer_use": False},
            ("--disable-shell", "--enable-computer-use"),
        ),
    ],
)
def test_what_the_entry_gets_for_each_switch(
    given: dict[str, bool],
    turned_off_here: set[str],
    in_place: dict[str, bool],
    written: tuple[str, ...],
) -> None:
    assert connect.switches_for_the_entry(given, turned_off_here, lambda: in_place) == written


def test_the_entry_in_place_is_read_only_where_something_is_left_unsaid() -> None:
    """An entry that can't be read keeps no run from going on that says,
    for both, what it wants: there is nothing to ask it."""

    def unread() -> dict[str, bool]:
        raise connect.EntryNotRead("the unit is not one this version wrote")

    said_for_both = connect.switches_for_the_entry(
        {"enable_shell": True}, {"enable_computer_use"}, unread
    )
    assert said_for_both == ("--enable-shell", "--disable-computer-use")

    with pytest.raises(connect.EntryNotRead) as not_read:
        connect.switches_for_the_entry({"enable_shell": True}, set(), unread)
    assert not_read.value.unsaid == ("enable_computer_use",)
    with pytest.raises(connect.EntryNotRead) as not_read:
        connect.switches_for_the_entry({}, set(), unread)
    assert not_read.value.unsaid == ("enable_shell", "enable_computer_use")


def test_a_terminal_that_asks_for_one_does_not_turn_on_what_is_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the option turns one on again. A variable that asks for
    commands is as often left over in a shell's profile as meant: it turns
    on neither what the entry holds off nor what the config file does, and
    the run says so, with the command that does."""
    _through_the_command_line(tmp_path, monkeypatch)
    settings = tmp_path / "config.toml"
    assert _main(tmp_path, "connect", "--disable-shell") == connect.CONNECTED
    settings.write_text("enable_computer_use = false\n", encoding="utf-8")
    monkeypatch.setenv("AUTOGPT_SHIM_ENABLE_SHELL", "true")
    monkeypatch.setenv("AUTOGPT_SHIM_ENABLE_COMPUTER_USE", "true")

    ready, refused = _ready_for(tmp_path)

    assert ready is not None and refused == []
    _config, entry, notes = ready
    # Off in the entry stays there, and the file's off is left to the file:
    # nothing is written that would outrank it.
    assert entry.start_args == ("--disable-shell",)
    assert entry.without == ("enable_shell", "enable_computer_use")
    typed = shlex.join(["autogpt-shim", "--config", str(settings), "connect"])
    assert notes == [
        "Note: AUTOGPT_SHIM_ENABLE_SHELL is set in this terminal, but commands are off for "
        "AutoGPT on this computer, and a setting of this terminal does not turn them on. To "
        "turn them on, run:",
        f"  {typed} --enable-shell",
        "Note: AUTOGPT_SHIM_ENABLE_COMPUTER_USE is set in this terminal, but computer use is "
        "off for AutoGPT on this computer, and a setting of this terminal does not turn it on. "
        "To turn it on, run:",
        f"  {typed} --enable-computer-use",
    ]
    _names_no_part([note.replace(str(tmp_path), "<folder>") for note in notes])

    # With the option, it is on, and nothing is left to say of it.
    ready, refused = _ready_for(tmp_path, "--enable-shell")
    assert ready is not None and refused == []
    _config, entry, notes = ready
    assert entry.start_args == ("--enable-shell",)
    assert entry.without == ("enable_computer_use",)
    assert [note for note in notes if "ENABLE_SHELL" in note] == []

    # Nor where this run itself turns it off: the note is for a terminal's
    # word that was passed over, and here the run's own option decided.
    ready, refused = _ready_for(tmp_path, "--disable-shell")
    assert ready is not None and refused == []
    _config, entry, notes = ready
    assert entry.start_args == ("--disable-shell",)
    assert [note for note in notes if "ENABLE_SHELL" in note] == []


def test_a_terminal_that_asks_for_what_is_on_changes_nothing_and_is_told_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing is written for it: an option in the entry that asks for
    commands would outrank an `enable_shell = false` a person puts into
    the config file later."""
    _through_the_command_line(tmp_path, monkeypatch)
    monkeypatch.setenv("AUTOGPT_SHIM_ENABLE_SHELL", "true")
    monkeypatch.setenv("AUTOGPT_SHIM_ENABLE_COMPUTER_USE", "1")

    ready, refused = _ready_for(tmp_path)

    assert ready is not None and refused == []
    _config, entry, notes = ready
    assert (entry.start_args, entry.without, notes) == ((), (), [])


def test_an_off_in_the_config_file_is_left_to_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The settings file keeps the weight it has for `start`: the service
    reads it at every start, so nothing is written into the entry for what
    it turns off. Written there, the option would go on turning commands
    off after the person had taken the line out of the file."""
    systemd = _through_the_command_line(tmp_path, monkeypatch)
    (tmp_path / "config.toml").write_text("enable_shell = false\n", encoding="utf-8")

    ready, refused = _ready_for(tmp_path)

    assert ready is not None and refused == []
    _config, entry, notes = ready
    assert (entry.start_args, entry.without, notes) == ((), ("enable_shell",), [])

    # And the service runs without commands all the same, by the file.
    assert _main(tmp_path, "connect") == connect.CONNECTED
    assert _the_entrys_switches(tmp_path) == []
    assert systemd.did() == _THE_WHOLE_OF_IT
    daemon = _the_services_daemon()
    assert (daemon.commands, daemon.computer_use) == (False, True)


_BY_HAND = "[Service]\nExecStart=/bin/sh -c 'exec autogpt-shim start --disable-shell'\n"


def test_an_entry_that_cannot_be_read_is_not_taken_for_one_that_turns_nothing_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A unit somebody changed by hand may turn commands off in a way this
    program does not read. Taken for an entry with no switch, the run
    would write one without it and start the service with commands on."""
    systemd = _through_the_command_line(tmp_path, monkeypatch)
    unit = install.linux_systemd_unit_path(tmp_path / "home")
    unit.parent.mkdir(parents=True)
    unit.write_text(_BY_HAND, encoding="utf-8")

    assert _main(tmp_path, "connect") == connect.SETTING

    said = capsys.readouterr()
    assert said.out == ""
    assert said.err == (
        f"AutoGPT's start-at-login entry on this computer can't be read: {unit} is not as "
        "`autogpt-shim install` writes it: its ExecStart has a word that `install` would not "
        "write: 'exec. So whether commands or computer use were turned off in it is not "
        "known, and nothing was changed. To set it up again, run this with --disable-shell or "
        "--enable-shell, and with --disable-computer-use or --enable-computer-use.\n"
    )
    # Before anything: nobody was signed in, and nothing was asked or written.
    assert _OPENED == [] and systemd.calls == []
    assert unit.read_text(encoding="utf-8") == _BY_HAND

    # Said for one, the other is still not known, and is the one named.
    assert _main(tmp_path, "connect", "--enable-shell") == connect.SETTING
    assert capsys.readouterr().err.endswith(
        "So whether computer use was turned off in it is not known, and nothing was changed. "
        "To set it up again, run this with --disable-computer-use or --enable-computer-use.\n"
    )
    assert unit.read_text(encoding="utf-8") == _BY_HAND

    # Said for both, there is nothing to ask the entry, and it is written anew.
    assert (
        _main(tmp_path, "connect", "--disable-shell", "--enable-computer-use") == connect.CONNECTED
    )
    assert _the_entrys_switches(tmp_path) == ["--disable-shell", "--enable-computer-use"]


@pytest.mark.parametrize(
    ("arguments", "why"),
    [
        (["status"], "does not start AutoGPT as this version would"),
        (["start", "--no-such-option"], "starts AutoGPT with options this version does not know"),
    ],
)
def test_an_entry_whose_command_this_version_does_not_read_is_not_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], arguments: list[str], why: str
) -> None:
    home = tmp_path / "home"
    context = install.AutostartContext(
        shim_command=(PROGRAM,),
        config_path=None,
        stdout_log=str(tmp_path / "out.log"),
        stderr_log=str(tmp_path / "err.log"),
    )
    unit = install.linux_systemd_unit_path(home)
    unit.parent.mkdir(parents=True)
    words = " ".join(install._systemd_word(word) for word in (PROGRAM, *arguments))
    unit.write_text(
        install.render_template("systemd.service.template", context).replace(
            f"ExecStart={install._systemd_word(PROGRAM)} start", f"ExecStart={words}"
        ),
        encoding="utf-8",
    )

    with pytest.raises(connect.EntryNotRead) as not_read:
        _held_by_the_entry("linux", home)

    assert not_read.value.why == f"{unit} {why}"
    # What the parser says of options it can't read is kept out of the terminal.
    assert capsys.readouterr().err == ""


def test_on_a_mac_the_entry_in_place_is_read_for_what_it_turns_off(tmp_path: Path) -> None:
    home = tmp_path / "home"
    assert _held_by_the_entry("darwin", home) == {}

    def an_entry(*start_args: str) -> connect.Entry:
        return connect.wanted_entry(
            "darwin",
            None,
            ("--platform-url", BACKEND),
            start_args=start_args,
            run=lambda argv, timeout: install.CommandResult(1, ""),
            home=home,
            comes_to=lambda arguments: connect.what_a_start_comes_to(
                ["--config", str(_empty(tmp_path)), *arguments]
            ),
        )

    entry = an_entry("--disable-computer-use")
    assert "        <string>start</string>\n        <string>--disable-computer-use</string>\n" in (
        entry.text
    )
    assert (entry.start_args, entry.without) == (
        ("--disable-computer-use",),
        ("enable_computer_use",),
    )
    # A daemon started with the switch is another start than one without it.
    assert entry.started_as != an_entry().started_as
    entry.path.parent.mkdir(parents=True)
    entry.path.write_text(entry.text, encoding="utf-8")

    assert _held_by_the_entry("darwin", home) == {"enable_computer_use": False}
    assert connect.switches_for_the_entry(
        {}, set(), lambda: _held_by_the_entry("darwin", home)
    ) == ("--disable-computer-use",)

    entry.path.write_bytes(b"not a property list")
    with pytest.raises(connect.EntryNotRead) as not_read:
        _held_by_the_entry("darwin", home)
    assert not_read.value.why == (
        f"{entry.path} is not as `autogpt-shim install` writes it: it is not a property list"
    )


def _empty(tmp_path: Path) -> Path:
    settings = tmp_path / "empty.toml"
    settings.write_text("", encoding="utf-8")
    return settings


def test_a_command_connect_prints_that_starts_autogpt_carries_the_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Where `connect` can't start AutoGPT it gives the command that does.
    Started by hand it reads no entry: without the option, the command it
    was told to run would start AutoGPT with what the person turned off."""
    systemd = _through_the_command_line(tmp_path, monkeypatch)
    assert _main(tmp_path, "connect", "--disable-computer-use") == connect.CONNECTED
    _STARTED.pop().close("stopped")
    systemd.no_manager = "Failed to connect to bus: No medium found"
    capsys.readouterr()

    # This run names no switch: the entry in place has it.
    assert _main(tmp_path, "connect") == connect.NOT_CONNECTED

    start = shlex.join(
        [
            "autogpt-shim",
            "--config",
            str(tmp_path / "config.toml"),
            "start",
            "--disable-computer-use",
        ]
    )
    assert capsys.readouterr().out.endswith(f"\n  {start}\n")
    typed = connect.typed_with(cli._build_parser().parse_args(["connect"]), ("--disable-shell",))
    # The two that take it, and no other.
    assert [typed(command).split()[1:] for command in ("connect", "start", "auth", "status")] == [
        ["connect", "--disable-shell"],
        ["start", "--disable-shell"],
        ["auth"],
        ["status"],
    ]


# ── What the entry in place holds is taken over ─────────────────────────────

_BOTH_OFF = "enable_shell = false\nenable_computer_use = false\n"
# The setup card's command, as what its deployment serves runs it: the two
# addresses, and no config file.
_THE_CARDS = ("connect", "--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES)


def _the_command(*arguments: str) -> int:
    """`autogpt-shim <arguments>` as its command line runs it, for a
    command that may end without exiting (`install`)."""
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(sys, "argv", ["autogpt-shim", *arguments])
        try:
            cli.main()
        except SystemExit as ended:
            return ended.code if isinstance(ended.code, int) else 1
    return 0


def _the_entrys_command(tmp_path: Path, platform: str = "linux") -> list[str]:
    """What the entry in place gives the program: on a Mac this version's,
    or an earlier version's where this one's is not there."""
    found = install.autostart_command(home=tmp_path / "home", platform_name=platform)
    assert found is not None
    return found[1]


def _an_entry_in_place(
    tmp_path: Path,
    *,
    config: Path | None = None,
    before: Sequence[str] = (),
    after: Sequence[str] = (),
    platform: str = "linux",
    label: str = LABEL,
) -> Path:
    """Put a start-at-login entry in place, written as `install` writes
    one, whose command has `before` ahead of `start` and `after` behind
    it. Returns its file. On a Mac `label` is the name it goes by."""
    context = install.build_context(config, global_args=tuple(before), start_args=tuple(after))
    home = tmp_path / "home"
    if platform == "darwin":
        entry = install.render_template("launchd.plist.template", context).replace(LABEL, label)
        where = home / "Library" / "LaunchAgents" / f"{label}.plist"
    else:
        entry = install.render_template("systemd.service.template", context)
        where = install.linux_systemd_unit_path(home)
    where.parent.mkdir(parents=True, exist_ok=True)
    where.write_text(entry, encoding="utf-8")
    return where


def test_the_cards_command_keeps_the_config_file_the_entry_in_place_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A computer set up with `install --config <file>`, where the file
    turns commands and computer use off, and then the setup card's
    command, which names no config file. Written from the run's own
    options alone, the entry would name no file, and both would be on at
    the restart with nothing said."""
    systemd = _through_the_command_line(tmp_path, monkeypatch)
    mine = tmp_path / "mine.toml"
    mine.write_text(_BOTH_OFF, encoding="utf-8")
    assert _the_command("--config", str(mine), "install") == 0
    unit = install.linux_systemd_unit_path(tmp_path / "home")
    assert _the_entrys_command(tmp_path) == ["--config", str(mine), "start"]
    capsys.readouterr()

    assert _main(tmp_path, *_THE_CARDS, config=False) == connect.CONNECTED

    # The entry still names the file, and the service was started with it.
    assert _the_entrys_command(tmp_path) == ["--config", str(mine), *_THE_CARDS[1:], "start"]
    assert systemd.did() == _THE_WHOLE_OF_IT
    daemon = _the_services_daemon()
    assert (daemon.commands, daemon.computer_use) == (False, False)
    said = capsys.readouterr()
    assert said.err == "" and said.out.splitlines()[-1] == connect.SAYS_CONNECTED

    # Pasted again it says nothing new, and changes nothing.
    held = unit.read_bytes()
    systemd.calls.clear()
    assert _main(tmp_path, *_THE_CARDS, config=False) == connect.CONNECTED
    assert capsys.readouterr().out == f"{connect.SAYS_ALREADY_CONNECTED}\n"
    assert systemd.calls == [_ASKED] and unit.read_bytes() == held

    # Nor does a run with no option at all: the addresses are the entry's.
    assert _main(tmp_path, "connect", config=False) == connect.CONNECTED
    assert capsys.readouterr().out == f"{connect.SAYS_ALREADY_CONNECTED}\n"
    assert unit.read_bytes() == held


def test_a_command_connect_prints_names_the_config_file_it_took_from_the_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Typed without it, the command `connect` hands a person would start
    AutoGPT on the settings of another file, or of none."""
    systemd = _through_the_command_line(tmp_path, monkeypatch)
    mine = tmp_path / "mine.toml"
    mine.write_text(_BOTH_OFF, encoding="utf-8")
    _an_entry_in_place(tmp_path, config=mine)
    systemd.no_manager = "Failed to connect to bus: No medium found"

    assert _main(tmp_path, *_THE_CARDS, config=False) == connect.NOT_CONNECTED

    start = shlex.join(["autogpt-shim", "--config", str(mine), *_THE_CARDS[1:], "start"])
    assert capsys.readouterr().out.endswith(f"\n  {start}\n")


def _options_an_entry_can_hold() -> dict[str, tuple[bool, argparse.Action]]:
    """Every option the program takes before its command and every one
    `start` takes after it, by the name the command line reads it under,
    with whether it goes before `start`."""
    parser = cli._build_parser()
    (commands,) = (action.choices for action in parser._actions if isinstance(action.choices, dict))
    held: dict[str, tuple[bool, argparse.Action]] = {}
    for takes in (commands["start"], parser):
        for action in takes._actions:
            ends_the_program = isinstance(action, argparse._HelpAction | argparse._VersionAction)
            if action.option_strings and not ends_the_program:
                held[action.dest] = (takes is parser, action)
    return held


def test_every_option_an_entry_can_hold_has_a_decision() -> None:
    """An option the command line gains later is one an entry can hold. It
    is decided in connect.ENTRY_OPTIONS before this passes, so that no run
    of `connect` can drop it without a word."""
    held = _options_an_entry_can_hold()

    assert set(connect.ENTRY_OPTIONS) == set(held)
    kept = {
        setting
        for setting, decision in connect.ENTRY_OPTIONS.items()
        if decision is connect.Held.KEPT
    }
    assert set(connect._KEPT_BEFORE_START) | set(connect._KEPT_AFTER_START) == kept
    # Each kept word is the command line's own, on the side of `start` it
    # is taken on. One after `start` is a word by itself.
    for setting in kept:
        before_start, action = held[setting]
        words = connect._KEPT_BEFORE_START if before_start else connect._KEPT_AFTER_START
        assert words[setting] == action.option_strings[0]
        assert before_start or action.nargs == 0
    # The switches are the two the program has, and the addresses the two
    # `connect` is given.
    assert {
        setting
        for setting, decision in connect.ENTRY_OPTIONS.items()
        if decision is connect.Held.SWITCH
    } == {f"{word}_{name.replace('-', '_')}" for word in ("disable", "enable") for name in _OFF}
    assert {
        setting
        for setting, decision in connect.ENTRY_OPTIONS.items()
        if decision is connect.Held.ADDRESS
    } == set(connect.ADDRESS_OPTIONS)
    # The one that is left out is the word `install` writes for the
    # Windows task alone.
    (left_out,) = (
        setting
        for setting, decision in connect.ENTRY_OPTIONS.items()
        if decision is connect.Held.LEFT_OUT
    )
    assert held[left_out][1].option_strings == [supervise.SUPERVISE_OPTION]
    # What `install` itself writes into an entry is among them.
    assert {setting for _option, setting in cli._SERVICE_OPTIONS} < set(connect.ENTRY_OPTIONS)


def _held_as(tmp_path: Path, setting: str) -> tuple[Path | None, list[str], list[str]]:
    """An entry's command that holds the option: its config file, and its
    words before `start` and after it."""
    mine = tmp_path / "mine.toml"
    before = {
        "allowed_root": ["--allowed-root", str(tmp_path / "only-here")],
        "platform_url": ["--platform-url", BACKEND],
        "platform_oauth_url": ["--platform-oauth-url", SIGN_IN_PAGES],
        "session_id": ["--session-id", "one-chat"],
        "log_level": ["--log-level", "DEBUG"],
    }
    after = {
        "disable_shell": ["--disable-shell"],
        "enable_shell": ["--enable-shell"],
        "disable_computer_use": ["--disable-computer-use"],
        "enable_computer_use": ["--enable-computer-use"],
        # The second is of use only with the first.
        "enable_clipboard": ["--enable-clipboard"],
        "enable_clipboard_read_foreign": ["--enable-clipboard", "--enable-clipboard-read-foreign"],
        "enable_recording": ["--enable-recording"],
        "supervise": ["--supervise"],
    }
    assert {"config", *before, *after} == set(connect.ENTRY_OPTIONS)
    if setting == "config":
        mine.write_text("", encoding="utf-8")
        return mine, [], []
    return None, before.get(setting, []), after.get(setting, [])


@pytest.mark.parametrize("setting", sorted(connect.ENTRY_OPTIONS))
def test_a_run_that_says_nothing_wants_the_entry_it_finds_whatever_it_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    """One entry for each option an entry's command can hold, and then
    `connect` with no option at all. The entry it wants is the one in
    place, word for word, so nothing the entry held is lost. The one it
    can't take over, an entry for one chat, it refuses. And the one word
    that is the Windows task's own it leaves out: under `--supervise` the
    process systemd runs is not the daemon, and every run took the
    service's own daemon for one started by hand."""
    _through_the_command_line(tmp_path, monkeypatch)
    config, before, after = _held_as(tmp_path, setting)
    unit = _an_entry_in_place(tmp_path, config=config, before=before, after=after)
    held = unit.read_text(encoding="utf-8")
    words = [*(["--config", str(config)] if config else []), *before, "start", *after]
    assert _the_entrys_command(tmp_path) == words

    ready, refused = _ready_for(tmp_path, config=False)

    if connect.ENTRY_OPTIONS[setting] is connect.Held.ONE_CHAT:
        assert ready is None and refused == connect.says_entry_is_for_one_chat()
    elif connect.ENTRY_OPTIONS[setting] is connect.Held.LEFT_OUT:
        assert ready is not None and refused == []
        entry = ready[1]
        assert not entry.as_wanted
        wanted = install._after_the_program(install._systemd_command(entry.text.encode()))
        assert after and wanted == [word for word in words if word not in after]
    else:
        assert ready is not None and refused == []
        entry = ready[1]
        assert entry.text == held and entry.as_wanted
    assert unit.read_text(encoding="utf-8") == held


def test_what_the_run_gives_wins_over_what_the_entry_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An option of the run, and a setting of its terminal that the entry
    is given as an option, are the run's own. Given one address, a run
    takes neither of the entry's: that is how a computer is moved to
    another AutoGPT on purpose, and an address of the entry's beside the
    run's own would be another AutoGPT's."""
    _through_the_command_line(tmp_path, monkeypatch)
    there = "https://autogpt.other.example"
    _an_entry_in_place(
        tmp_path,
        before=[
            "--platform-url",
            BACKEND,
            "--platform-oauth-url",
            SIGN_IN_PAGES,
            "--allowed-root",
            str(tmp_path / "only-here"),
        ],
    )

    def wanted(*options: str) -> list[str]:
        """What the entry this run wants gives the program."""
        args = cli._build_parser().parse_args([*options, "connect"])
        ready = connect._ready(args, "linux", refuse=pytest.fail)
        assert ready is not None
        return install._after_the_program(install._systemd_command(ready.entry.text.encode()))

    assert wanted() == [
        "--platform-url",
        BACKEND,
        "--platform-oauth-url",
        SIGN_IN_PAGES,
        "--allowed-root",
        str(tmp_path / "only-here"),
        "start",
    ]
    assert wanted("--allowed-root", str(tmp_path / "wider")) == [
        "--platform-url",
        BACKEND,
        "--platform-oauth-url",
        SIGN_IN_PAGES,
        "--allowed-root",
        str(tmp_path / "wider"),
        "start",
    ]
    assert wanted("--platform-url", there) == [
        "--platform-url",
        there,
        "--allowed-root",
        str(tmp_path / "only-here"),
        "start",
    ]
    monkeypatch.setenv("AUTOGPT_SHIM_PLATFORM_OAUTH_URL", f"{there}/auth")
    monkeypatch.setenv("AUTOGPT_SHIM_ALLOWED_ROOT", str(tmp_path / "the-terminals"))
    assert wanted() == [
        "--platform-oauth-url",
        f"{there}/auth",
        "--allowed-root",
        str(tmp_path / "the-terminals"),
        "start",
    ]


def test_the_config_file_at_the_default_place_is_taken_over_unsaid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An entry names the file at the default place where one is there,
    and so does the entry a run with no `--config` writes. The run reads
    that file anyway, so the commands it prints stay without it."""
    _through_the_command_line(tmp_path, monkeypatch)
    default = install.default_config_path()
    default.write_text("", encoding="utf-8")
    monkeypatch.setattr("autogpt_local_executor.config._default_config_path", lambda: default)
    unit = _an_entry_in_place(tmp_path)
    assert _the_entrys_command(tmp_path) == ["--config", str(default), "start"]
    args = cli._build_parser().parse_args(["connect"])

    ready = connect._ready(args, "linux", refuse=pytest.fail)

    assert ready is not None and ready.entry.text == unit.read_text(encoding="utf-8")
    assert ready.args.config is None
    assert connect.typed_with(ready.args)("connect") == "autogpt-shim connect"

    # Gone, it is as any file an entry names that is gone: not left out.
    default.unlink()
    refused: list[str] = []
    assert connect._ready(args, "linux", refuse=refused.append) is None
    assert refused == connect.says_entrys_file_not_used(f"is not there ({default})")


def test_an_entry_for_one_chat_is_not_made_into_this_computers_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`install --session-id` set the service up for one chat. Written
    from the run's own options, the entry would lose the session and the
    service become the computer's own connection with nothing said; taken
    over, the session would end the run as if the person had typed it."""
    systemd = _through_the_command_line(tmp_path, monkeypatch)
    assert _the_command("--session-id", "one-chat", "install") == 0
    unit = install.linux_systemd_unit_path(tmp_path / "home")
    held = unit.read_bytes()
    capsys.readouterr()

    assert _main(tmp_path, *_THE_CARDS, config=False) == connect.SETTING

    said = capsys.readouterr()
    assert said.out == ""
    assert said.err == (
        "AutoGPT's start-at-login entry on this computer is for one chat (it has a "
        '--session-id), and "connect" is for this computer\'s own connection to AutoGPT. '
        'Nothing was changed. Take the entry away with this, then run "connect" again:\n'
        "  autogpt-shim uninstall\n"
    )
    _names_no_part(said.err.splitlines())
    # Before anything: nobody was signed in, and nothing was asked or written.
    assert _OPENED == [] and systemd.calls == [] and unit.read_bytes() == held

    # As `start` itself takes it, after the word.
    _an_entry_in_place(tmp_path, after=["--session-id", "one-chat"])
    assert _main(tmp_path, "connect", config=False) == connect.SETTING
    assert capsys.readouterr().err.startswith(
        "AutoGPT's start-at-login entry on this computer is for one chat"
    )


def _cant_be_opened(file: Path) -> str:
    """What this OS says of opening `file`."""
    try:
        with open(file, "rb"):
            raise AssertionError(f"{file} was opened")
    except OSError as exc:
        return str(exc.strerror)


@pytest.mark.parametrize("gone", [True, False])
def test_an_entry_whose_config_file_cannot_be_used_is_not_written_without_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], gone: bool
) -> None:
    """The file the entry names is where commands may have been turned
    off. With it gone, or not to be opened, that is not known: an entry
    written without it would start AutoGPT with both on."""
    systemd = _through_the_command_line(tmp_path, monkeypatch)
    mine = tmp_path / "mine.toml"
    mine.write_text(_BOTH_OFF, encoding="utf-8")
    assert _the_command("--config", str(mine), "install") == 0
    unit = install.linux_systemd_unit_path(tmp_path / "home")
    held = unit.read_bytes()
    mine.unlink()
    if gone:
        problem = f"is not there ({mine})"
    else:
        # A folder is there in its place: a file that opens for nobody,
        # on every OS and for every account.
        mine.mkdir()
        problem = f"can't be opened ({mine}: {_cant_be_opened(mine)})"
    capsys.readouterr()

    assert _main(tmp_path, *_THE_CARDS, config=False) == connect.SETTING

    said = capsys.readouterr()
    assert said.out == ""
    assert said.err == (
        f"AutoGPT's start-at-login entry on this computer names a config file that {problem}. "
        "So what that file turned off is not known, and nothing was changed. Put that right, "
        'or take the entry away with this, then run "connect" again:\n'
        "  autogpt-shim uninstall\n"
    )
    _names_no_part(said.err.replace(str(tmp_path), "<folder>").splitlines())
    assert _OPENED == [] and systemd.calls == [] and unit.read_bytes() == held

    # A run that names a file of its own does not take the entry's. What
    # the entry's file turned off is still not known, and the run says for
    # which of the two it has to be told.
    assert _main(tmp_path, *_THE_CARDS) == connect.SETTING
    said = capsys.readouterr()
    assert said.err.startswith(
        f"AutoGPT's start-at-login entry on this computer can't be read: {unit} starts "
        f"AutoGPT with settings that can't be used ({mine}: "
    )
    assert said.err.endswith(
        "So whether commands or computer use were turned off in it is not known, and nothing "
        "was changed. To set it up again, run this with --disable-shell or --enable-shell, "
        "and with --disable-computer-use or --enable-computer-use.\n"
    )
    assert systemd.calls == [] and unit.read_bytes() == held

    # Told for both, it sets the computer up again with its own file.
    assert (
        _main(tmp_path, *_THE_CARDS, "--disable-shell", "--enable-computer-use")
        == connect.CONNECTED
    )
    assert _the_entrys_command(tmp_path) == [
        "--config",
        str(tmp_path / "config.toml"),
        *_THE_CARDS[1:],
        "start",
        "--disable-shell",
        "--enable-computer-use",
    ]


@pytest.mark.parametrize("option", ["--config", "--allowed-root"])
def test_an_entry_that_names_a_path_from_the_folder_it_starts_in_is_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, option: str
) -> None:
    """`install` writes whole paths. One written by hand that is not whole
    is taken by the service from the folder it starts in, and this run
    would take it from the terminal's: another file, or another folder
    for a chat to work in."""
    _through_the_command_line(tmp_path, monkeypatch)
    unit = _an_entry_in_place(tmp_path, before=[option, "mine"])
    held = unit.read_bytes()

    ready, refused = _ready_for(tmp_path, config=False)

    assert ready is None
    assert refused == [
        f"AutoGPT's start-at-login entry on this computer can't be read: {unit} is not as "
        f"`autogpt-shim install` writes it: its {option} is not a whole path. So whether "
        "commands or computer use were turned off in it is not known, and nothing was changed. "
        "To set it up again, run this with --disable-shell or --enable-shell, and with "
        "--disable-computer-use or --enable-computer-use."
    ]
    assert unit.read_bytes() == held
    # Told for both, the run sets the computer up again, from its own options.
    ready, refused = _ready_for(tmp_path, "--enable-shell", "--enable-computer-use", config=False)
    assert ready is not None and refused == []
    assert "mine" not in ready[1].text


def test_what_a_config_file_turned_off_stays_off_under_another_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Off stays off whether the off is a word in the entry or a line in
    the file the entry names. A run that names another file leaves the
    first one's lines behind, so each "off" among them becomes a word of
    the new entry, as far as the run does not say otherwise and the new
    file does not turn it off itself."""
    systemd = _through_the_command_line(tmp_path, monkeypatch)
    mine = tmp_path / "mine.toml"
    mine.write_text(_BOTH_OFF, encoding="utf-8")
    _an_entry_in_place(tmp_path, config=mine)
    another = tmp_path / "config.toml"

    ready, refused = _ready_for(tmp_path)
    assert ready is not None and refused == []
    assert ready[1].start_args == ("--disable-shell", "--disable-computer-use")
    assert ready[1].without == ("enable_shell", "enable_computer_use")

    # Only the option turns one on again.
    ready, refused = _ready_for(tmp_path, "--enable-shell")
    assert ready is not None and refused == []
    assert ready[1].start_args == ("--enable-shell", "--disable-computer-use")

    # What the new file turns off itself is left to that file, as ever.
    another.write_text("enable_shell = false\n", encoding="utf-8")
    ready, refused = _ready_for(tmp_path)
    assert ready is not None and refused == []
    assert ready[1].start_args == ("--disable-computer-use",)
    assert ready[1].without == ("enable_shell", "enable_computer_use")

    # And the service is started so.
    assert _main(tmp_path, "connect") == connect.CONNECTED
    assert _the_entrys_command(tmp_path) == [
        "--config",
        str(another),
        "start",
        "--disable-computer-use",
    ]
    assert systemd.did() == _THE_WHOLE_OF_IT
    daemon = _the_services_daemon()
    assert (daemon.commands, daemon.computer_use) == (False, False)


# ── What a run says by the config file it names ─────────────────────────────

# Another AutoGPT than the one the entry in place is for.
_ANOTHER = "https://autogpt.other.example"


def _wanted_command(tmp_path: Path, *options: str) -> list[str]:
    """What the entry a run of `autogpt-shim <options> connect` wants gives
    the program."""
    args = cli._build_parser().parse_args([*options, "connect"])
    ready = connect._ready(args, "linux", refuse=pytest.fail)
    assert ready is not None
    return install._after_the_program(install._systemd_command(ready.entry.text.encode()))


def test_the_command_revoke_prints_connects_to_the_autogpt_its_config_file_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A computer set up for one AutoGPT, and `revoke` with a config file
    that names another. `revoke` says to run `connect` with that file. Run
    as printed, it gives no address by an option: taking the entry's two
    for its own, it would sign this computer in to the AutoGPT the entry
    was for, where the person asked for the file's."""
    systemd = _through_the_command_line(tmp_path, monkeypatch)
    assert _main(tmp_path, *_THE_CARDS, config=False) == connect.CONNECTED
    assert _the_entrys_command(tmp_path) == [*_THE_CARDS[1:], "start"]
    theirs = tmp_path / "another.toml"
    theirs.write_text(
        f'platform_url = "{_ANOTHER}"\nplatform_oauth_url = "{_ANOTHER}/auth"\n', encoding="utf-8"
    )

    async def ended(self: auth.OAuthFlow) -> bool:
        return True

    monkeypatch.setattr(auth.OAuthFlow, "revoke_tokens", ended)
    capsys.readouterr()
    assert _the_command("--config", str(theirs), "revoke") == 0
    said = capsys.readouterr().out.rstrip("\n").splitlines()[-1]
    printed = re.fullmatch(r"Tokens revoked\. Run `(.+)` to sign in and connect again\.", said)
    assert printed is not None, said
    words = shlex.split(printed.group(1))
    assert words == ["autogpt-shim", "--config", str(theirs), "connect"]

    # Run as it was printed.
    _OPENED.clear()
    systemd.calls.clear()
    assert _the_command(*words[1:]) == connect.CONNECTED

    # The sign-in was at the AutoGPT the file names,
    (opened,) = _OPENED
    assert opened.startswith(f"{_ANOTHER}/auth/authorize?"), opened
    # the entry is written for it: the file, and no address of the other's,
    assert _the_entrys_command(tmp_path) == ["--config", str(theirs), "start"]
    # and the service was started for it, and says it is connected.
    assert systemd.did() == _THE_WHOLE_OF_IT
    for_the_files = cli._build_config(
        cli._build_parser().parse_args(["--config", str(theirs), "start"])
    )
    assert for_the_files.platform_url == _ANOTHER
    assert _STARTED[-1].where == local_state.folder(for_the_files)
    assert _the_services_daemon().connected
    assert capsys.readouterr().out.splitlines()[-1] == connect.SAYS_CONNECTED


def test_an_address_in_the_config_file_a_run_names_is_the_runs_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run says which AutoGPT by an option, by its terminal, or by the
    config file it names. The entry in place fills in only where none of
    the three does: an address of the entry's, taken as an option, would
    outrank the file the run named."""
    _through_the_command_line(tmp_path, monkeypatch)
    _an_entry_in_place(
        tmp_path, before=["--platform-url", BACKEND, "--platform-oauth-url", SIGN_IN_PAGES]
    )
    mine = tmp_path / "config.toml"
    named = ["--config", str(mine)]

    # The file says nothing of it, so nothing of the run does: the entry's stand.
    assert _wanted_command(tmp_path, *named) == [
        *named,
        "--platform-url",
        BACKEND,
        "--platform-oauth-url",
        SIGN_IN_PAGES,
        "start",
    ]
    # Both in the file: the run goes by the file, and the entry is written for it.
    mine.write_text(
        f'platform_url = "{_ANOTHER}"\nplatform_oauth_url = "{_ANOTHER}/auth"\n', encoding="utf-8"
    )
    assert _wanted_command(tmp_path, *named) == [*named, "start"]
    # One of the two in the file is as one by an option: neither of the entry's is taken.
    for one in (f'platform_url = "{_ANOTHER}"\n', f'platform_oauth_url = "{_ANOTHER}/auth"\n'):
        mine.write_text(one, encoding="utf-8")
        assert _wanted_command(tmp_path, *named) == [*named, "start"]


def test_the_entrys_own_file_is_outranked_by_the_entrys_options_as_for_the_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that names no config file takes the entry's. That file is not
    something the run said: the entry's options outrank it for the service,
    and so they do for the run, which wants the entry it finds."""
    _through_the_command_line(tmp_path, monkeypatch)
    mine = tmp_path / "mine.toml"
    mine.write_text(
        f'platform_url = "{_ANOTHER}"\nplatform_oauth_url = "{_ANOTHER}/auth"\n'
        f"allowed_root = '{tmp_path / 'the-files'}'\n"
        "enable_shell = false\nenable_clipboard = false\n",
        encoding="utf-8",
    )
    held = [
        "--config",
        str(mine),
        "--platform-url",
        BACKEND,
        "--platform-oauth-url",
        SIGN_IN_PAGES,
        "--allowed-root",
        str(tmp_path / "only-here"),
        "start",
        "--enable-shell",
        "--enable-clipboard",
    ]
    unit = _an_entry_in_place(tmp_path, config=mine, before=held[2:8], after=held[9:])
    assert _the_entrys_command(tmp_path) == held

    args = cli._build_parser().parse_args(["connect"])
    ready = connect._ready(args, "linux", refuse=pytest.fail)

    assert ready is not None and ready.entry.text == unit.read_text(encoding="utf-8")
    assert ready.entry.without == ()


def test_a_folder_in_the_config_file_a_run_names_is_the_runs_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _through_the_command_line(tmp_path, monkeypatch)
    _an_entry_in_place(tmp_path, before=["--allowed-root", str(tmp_path / "only-here")])
    mine = tmp_path / "config.toml"
    named = ["--config", str(mine)]

    # The file says nothing of it: the entry's folder stands.
    assert _wanted_command(tmp_path, *named) == [
        *named,
        "--allowed-root",
        str(tmp_path / "only-here"),
        "start",
    ]
    # The file names a folder: the entry's, taken as an option, would outrank it.
    mine.write_text(f"allowed_root = '{tmp_path / 'the-files'}'\n", encoding="utf-8")
    args = cli._build_parser().parse_args([*named, "connect"])
    ready = connect._ready(args, "linux", refuse=pytest.fail)
    assert ready is not None
    assert _wanted_command(tmp_path, *named) == [*named, "start"]
    assert ready.config.allowed_root == tmp_path / "the-files"


@pytest.mark.parametrize("switch", sorted(_OFF))
def test_an_off_in_the_config_file_a_run_names_is_not_outranked_by_the_entrys_ask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch: str
) -> None:
    """The entry in place asks for commands (`--enable-shell`, from an
    earlier run), and this run names a config file that turns them off.
    Carried into the new entry, the entry's word would outrank the file,
    and commands would be on where the run's own file says off. As with
    the terminal, a file that turns one off is the run's word; one that
    asks for it is not, and only the option turns it on."""
    systemd = _through_the_command_line(tmp_path, monkeypatch)
    setting = _OFF[switch]
    other = next(name for name in sorted(_OFF) if name != switch)
    _an_entry_in_place(tmp_path, after=[f"--enable-{switch}", f"--enable-{other}"])
    mine = tmp_path / "config.toml"
    mine.write_text(f"{setting} = false\n", encoding="utf-8")

    ready, refused = _ready_for(tmp_path)

    assert ready is not None and refused == []
    # Nothing is written for it: the file the entry names holds the off.
    # What the file says nothing of stays as the entry had it.
    assert ready[1].start_args == (f"--enable-{other}",)
    assert ready[1].without == (setting,)

    # The option turns it on over the file, as it does for `start`.
    ready, refused = _ready_for(tmp_path, f"--enable-{switch}")
    assert ready is not None and refused == []
    assert ready[1].without == ()

    # A file that asks for one the entry holds off does not turn it on.
    _an_entry_in_place(tmp_path, after=[f"--disable-{switch}"])
    mine.write_text(f"{setting} = true\n", encoding="utf-8")
    ready, refused = _ready_for(tmp_path)
    assert ready is not None and refused == []
    assert ready[1].start_args == (f"--disable-{switch}",)
    assert ready[1].without == (setting,)
    # And where both ask for it, the entry is left as it was: only an off
    # in the file takes the entry's word away.
    _an_entry_in_place(tmp_path, after=[f"--enable-{switch}"])
    ready, refused = _ready_for(tmp_path)
    assert ready is not None and refused == []
    assert (ready[1].start_args, ready[1].without) == ((f"--enable-{switch}",), ())

    # And the service is started so.
    _an_entry_in_place(tmp_path, after=[f"--enable-{switch}"])
    mine.write_text(f"{setting} = false\n", encoding="utf-8")
    assert _main(tmp_path, "connect") == connect.CONNECTED
    assert _the_entrys_command(tmp_path) == ["--config", str(mine), "start"]
    assert systemd.did() == _THE_WHOLE_OF_IT
    daemon = _the_services_daemon()
    assert {"enable_shell": daemon.commands, "enable_computer_use": daemon.computer_use}[
        setting
    ] is False


@pytest.mark.parametrize(
    "setting", ["enable_clipboard", "enable_clipboard_read_foreign", "enable_recording"]
)
def test_a_word_kept_from_the_entry_does_not_outrank_the_config_file_a_run_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    """What `connect` has no option for is written into the new entry as
    the one in place had it. Where the config file the run names sets the
    same thing, the file is the run's word, and the entry's is left out."""
    _through_the_command_line(tmp_path, monkeypatch)
    _config, _before, after = _held_as(tmp_path, setting)
    _an_entry_in_place(tmp_path, after=after)
    mine = tmp_path / "config.toml"
    named = ["--config", str(mine)]
    word = connect._KEPT_AFTER_START[setting]

    # The file says nothing of it: kept, as the entry had it.
    assert _wanted_command(tmp_path, *named) == [*named, "start", *after]
    # The file says it is off: the entry's word is not written over it.
    mine.write_text(f"{setting} = false\n", encoding="utf-8")
    assert word not in _wanted_command(tmp_path, *named)


def test_a_name_in_the_config_file_that_is_no_setting_says_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The program passes over a name in a config file that it has no
    setting for. One of the words an entry keeps has a name no setting
    has (`--log-level`): a line by such a name in the file a run names is
    nothing the run said, and the entry's word stands. What the run said
    by its file is the settings the file sets, and no other name in it."""
    _through_the_command_line(tmp_path, monkeypatch)
    _an_entry_in_place(tmp_path, before=["--log-level", "DEBUG"])
    mine = tmp_path / "config.toml"
    mine.write_text('log_level = "WARNING"\nenable_clipboard = true\n', encoding="utf-8")
    named = ["--config", str(mine)]

    args = cli._build_parser().parse_args([*named, "connect"])
    assert connect._said_in_its_file(args) == {"enable_clipboard"}
    assert _wanted_command(tmp_path, *named) == [*named, "--log-level", "DEBUG", "start"]


def test_on_a_mac_what_an_earlier_versions_entry_holds_is_taken_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The LaunchAgent had another name before. This version writes its
    own and takes the earlier one away, and it must not put an entry that
    has less in its place: the config file the earlier one names, and
    what it turns off, are this one's."""
    systemd = _through_the_command_line(tmp_path, monkeypatch, platform="darwin")
    launchd = systemd.world.launchd
    monkeypatch.setattr(install, "run_command", launchd)
    mine = tmp_path / "mine.toml"
    mine.write_text("enable_shell = false\n", encoding="utf-8")
    former = _an_entry_in_place(
        tmp_path,
        config=mine,
        before=["--allowed-root", str(tmp_path / "only-here")],
        after=["--disable-computer-use"],
        platform="darwin",
        label=FORMER_LABEL,
    )
    assert former == launchd.former_file and not launchd.file.exists()
    held = ["--config", str(mine), "--allowed-root", str(tmp_path / "only-here")]
    assert _the_entrys_command(tmp_path, "darwin") == [*held, "start", "--disable-computer-use"]

    ready, refused = _ready_for(tmp_path, *_THE_CARDS[1:], platform="darwin", config=False)

    assert ready is not None and refused == []
    entry = ready[1]
    assert entry.path == launchd.file
    assert plistlib.loads(entry.text.encode())["ProgramArguments"] == [
        PROGRAM,
        "--config",
        str(mine),
        *_THE_CARDS[1:],
        "--allowed-root",
        str(tmp_path / "only-here"),
        "start",
        "--disable-computer-use",
    ]
    assert entry.without == ("enable_shell", "enable_computer_use")

    # Written, it is in the earlier one's place, with all that one held.
    entry.write()
    assert not former.exists()
    assert _the_entrys_command(tmp_path, "darwin") == [
        "--config",
        str(mine),
        *_THE_CARDS[1:],
        "--allowed-root",
        str(tmp_path / "only-here"),
        "start",
        "--disable-computer-use",
    ]


def test_on_a_mac_an_earlier_versions_entry_that_cannot_be_read_is_not_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _through_the_command_line(tmp_path, monkeypatch, platform="darwin")
    former = tmp_path / "home" / "Library" / "LaunchAgents" / f"{FORMER_LABEL}.plist"
    former.parent.mkdir(parents=True)
    former.write_text("<plist/>", encoding="utf-8")

    ready, refused = _ready_for(tmp_path, *_THE_CARDS[1:], platform="darwin", config=False)

    assert ready is None
    assert refused == [
        f"AutoGPT's start-at-login entry on this computer can't be read: {former} is not as "
        "`autogpt-shim install` writes it: it has no ProgramArguments that are a list of "
        "words. So whether commands or computer use were turned off in it is not known, and "
        "nothing was changed. To set it up again, run this with --disable-shell or "
        "--enable-shell, and with --disable-computer-use or --enable-computer-use."
    ]
    assert former.read_text(encoding="utf-8") == "<plist/>"

    # Where this version's own entry is in place, that one is the entry:
    # the earlier one is what is left of a run that could not remove it.
    _an_entry_in_place(tmp_path, after=["--disable-shell"], platform="darwin")
    ready, refused = _ready_for(tmp_path, *_THE_CARDS[1:], platform="darwin", config=False)
    assert ready is not None and refused == []
    assert ready[1].start_args == ("--disable-shell",)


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


@pytest.mark.parametrize("platform", ["linux", "windows"])
def test_the_command_is_typed_by_its_path_where_its_name_does_not_run_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    """Straight after a first install the terminal that ran the install
    script has no `autogpt-shim` on its PATH yet. The line is typed as the
    shell of that kind of computer takes it, whichever computer the test
    runs on: on Windows the path, which is in quotes, is called."""
    monkeypatch.setattr(install, "_current_platform_for_install", lambda: platform)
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
    not_on_path = connect.typed_with(arguments)("connect")
    monkeypatch.setattr("shutil.which", lambda name, path=None: "/usr/bin/autogpt-shim")
    another_first = connect.typed_with(arguments)("connect")
    monkeypatch.setattr("shutil.which", lambda name, path=None: home)
    on_path = connect.typed_with(arguments)("connect")

    options = ["--config", str(tmp_path / "my config.toml"), "--platform-url", BACKEND]
    assert another_first == not_on_path
    if platform == "windows":
        after = connect.powershell_line(["autogpt-shim", *options, "connect"])
        assert on_path == after
        assert not_on_path == f"& '{home}'" + after.removeprefix("autogpt-shim")
    else:
        assert shlex.split(not_on_path) == [home, *options, "connect"]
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


def _an_entry(path: Path) -> connect.Entry:
    """An entry whose file is the test's own to write, for a real service
    manager to be asked about."""

    def write() -> install.AutostartStatus:
        raise AssertionError("the test writes this entry's file itself")

    return connect.Entry(path=path, text="", write=write, started_as="")


@_real_manager
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="systemd is Linux's")
def test_real_systemd_says_what_it_has_of_a_unit_and_takes_it_whole_each_time(
    tmp_path: Path, real_systemd_unit: Path
) -> None:
    """What `connect` asks of `systemctl --user`, of the real one. What it
    reads: whether the unit starts at login as its file is now, and the
    process systemd runs it as. And what it tells it: to read the entry,
    turn it on and start it, all three each time, whatever was there."""
    unit_file = real_systemd_unit
    unit = unit_file.name
    script, started = _a_program(tmp_path, stays=True)
    service = connect.Systemd(_a_computer("linux", os.getuid()), _an_entry(unit_file))
    service.unit = unit
    off = "systemd does not have it turned on."

    def write(described: str) -> None:
        unit_file.write_text(
            f"[Unit]\nDescription={described}\n"
            "[Service]\n"
            f'ExecStart="{sys.executable}" "{script}"\n'
            "[Install]\nWantedBy=default.target\n",
            encoding="utf-8",
        )

    def running(nth: int) -> connect.Service:
        """As it is once systemd has it whole, as its `nth` start."""
        _until(lambda: len(started()) == nth, f"start {nth} of the unit")
        return connect.Service(
            reachable=True, at_login=True, pid=int(started()[nth - 1]), loaded=True
        )

    # A unit systemd has never heard of: it can be asked, and has nothing.
    nothing = connect.Service(reachable=True, not_at_login=off, loaded=True)
    assert service.look() == nothing
    # Its file written, and nothing told to systemd: that is no start at
    # login yet, and nothing runs.
    write("as it was written first")
    assert service.look() == nothing

    assert service.start(nothing) is None
    first = running(1)
    # The process is systemd's own word, and it is the program's.
    assert service.look() == first

    # Told again with nothing changed: a new process in place of the one
    # it ran, and still at login.
    assert service.start(first) is None
    second = running(2)
    assert service.look() == second

    # Its file changed since systemd read it: systemd still runs what it
    # read before, and what it would start at a login is not this file.
    write("as it was written again")
    stale = service.look()
    assert stale == connect.Service(
        reachable=True,
        not_at_login="systemd has not read its entry as it is now.",
        pid=second.pid,
        loaded=True,
    )
    assert service.start(stale) is None
    third = running(3)
    assert service.look() == third

    # Turned off while it runs: it goes on running, and no login starts it.
    assert _really(["systemctl", "--user", "disable", unit]).returncode == 0
    turned_off = service.look()
    assert turned_off == connect.Service(
        reachable=True, not_at_login=off, pid=third.pid, loaded=True
    )
    assert service.start(turned_off) is None
    fourth = running(4)
    assert service.look() == fourth

    # On and stopped, as after an end systemd doesn't start it again from.
    assert _really(["systemctl", "--user", "stop", unit]).returncode == 0
    stopped = service.look()
    assert stopped == connect.Service(reachable=True, at_login=True, loaded=True)
    assert service.start(stopped) is None
    assert service.look() == running(5)
    assert len(set(started())) == 5


# launchd keeps what it was last told of a label, on or off, for good: in a
# list of the account's that is no file in its home folder, and that has no
# command to take a label out of. `connect` turns its job on each time it
# loads it, so a test of that leaves a line there. These tests use the same
# two labels at every run, so that it is two lines however often they run,
# and leave both turned on, as a label launchd was never told of is. Their
# files are in the test's own folder, never in ~/Library/LaunchAgents.
_A_LABEL = f"{LABEL}.test-connect"
_A_FORMER_LABEL = f"{FORMER_LABEL}.test-connect"


def _real_launchd(home: Path, uid: int) -> tuple[connect.Launchd, Path, Path]:
    """`connect`'s launchd for an agent of the test's own, the agent's
    file, and the file an earlier version's would have."""
    agents = home / "Library" / "LaunchAgents"
    agents.mkdir(parents=True)
    plist = agents / f"{_A_LABEL}.plist"
    service = connect.Launchd(_a_computer("darwin", uid), _an_entry(plist), home=home)
    service.label = _A_LABEL
    service.former_label = _A_FORMER_LABEL
    return service, plist, agents / f"{_A_FORMER_LABEL}.plist"


def _an_agent(label: str, script: Path) -> bytes:
    return plistlib.dumps(
        {"Label": label, "ProgramArguments": [sys.executable, str(script)], "RunAtLoad": True}
    )


def _launchd_has(target: str) -> bool:
    return _really(["launchctl", "print", target]).returncode == 0


def _launchd_lets_go_of_the_tests_agents(uid: int) -> None:
    for label in (_A_LABEL, _A_FORMER_LABEL):
        for session in (f"gui/{uid}", f"user/{uid}"):
            _really(["launchctl", "bootout", f"{session}/{label}"])
            _until(lambda: not _launchd_has(f"{session}/{label}"), f"launchd to let go of {label}")
        _really(["launchctl", "enable", f"gui/{uid}/{label}"])


@_real_manager
@pytest.mark.skipif(sys.platform != "darwin", reason="launchd is macOS's")
def test_real_launchd_says_what_it_has_of_an_agent_and_loads_it_anew_each_time(
    tmp_path: Path,
) -> None:
    """What `connect` asks of `launchctl`, of the real one, in the session
    at the Mac's screen. What it reads: the process launchd runs the job
    as, whether the job was turned off, and whether an earlier version's
    entry is in place. And what it tells it: to let go of what it has
    loaded, in either session, turn the job on, and load it from its file,
    each time."""
    uid = os.getuid()
    here, background = f"gui/{uid}", f"user/{uid}"
    if not _launchd_has(here):
        pytest.skip("nobody is logged in at this Mac's screen as this account")
    service, plist, former_plist = _real_launchd(tmp_path / "home", uid)
    script, started = _a_program(tmp_path, stays=True)

    def running(nth: int) -> connect.Service:
        """As it is once launchd has loaded it at the screen, as its
        `nth` start."""
        _until(lambda: len(started()) == nth, f"start {nth} of the agent")
        return connect.Service(
            reachable=True, at_login=True, pid=int(started()[nth - 1]), loaded=True
        )

    # What a run of this test that was ended half way left.
    _launchd_lets_go_of_the_tests_agents(uid)
    try:
        # A job launchd doesn't have: it can be asked, and runs nothing.
        nothing = connect.Service(reachable=True, at_login=True)
        assert service.look() == nothing

        plist.write_bytes(_an_agent(_A_LABEL, script))
        assert service.start(nothing) is None
        first = running(1)
        # The process is launchd's own word, and it is the program's.
        assert service.look() == first

        # Told again with nothing changed: launchd lets go of the one it
        # had and loads the file anew, which is a new process.
        assert service.start(first) is None
        second = running(2)
        assert service.look() == second

        # Turned off while it is loaded: launchd goes on running it, and
        # loads it at no login. That is no start at login.
        assert _really(["launchctl", "disable", f"{here}/{_A_LABEL}"]).returncode == 0
        turned_off = service.look()
        assert turned_off == connect.Service(
            reachable=True,
            not_at_login="launchd was told to keep it off.",
            pid=second.pid,
            loaded=True,
        )
        assert service.start(turned_off) is None
        third = running(3)
        assert service.look() == third
        starts = 3

        # Loaded in the background session, where one loaded over SSH
        # lands: it is moved to the session at the screen.
        assert _really(["launchctl", "bootout", f"{here}/{_A_LABEL}"]).returncode in (0, 36)
        _until(lambda: not _launchd_has(f"{here}/{_A_LABEL}"), "launchd to let go of the agent")
        if _really(["launchctl", "bootstrap", background, str(plist)]).returncode == 0:
            starts += 1
            _until(lambda: len(started()) == starts, "the agent to start in the background")
            elsewhere = service.look()
            assert elsewhere == connect.Service(
                reachable=True, at_login=True, pid=int(started()[starts - 1]), elsewhere=True
            )
            assert service.start(elsewhere) is None
            starts += 1
            assert service.look() == running(starts)
            assert not _launchd_has(f"{background}/{_A_LABEL}")
        seen = service.look()

        # An earlier version's agent, loaded and with its entry in place:
        # it would start beside this one at each login. It is let go of,
        # and its entry removed, before this one is loaded.
        (tmp_path / "former").mkdir()
        former_script, former_started = _a_program(tmp_path / "former", stays=True)
        former_plist.write_bytes(_an_agent(_A_FORMER_LABEL, former_script))
        assert _really(["launchctl", "bootstrap", here, str(former_plist)]).returncode == 0
        _until(lambda: len(former_started()) == 1, "the earlier version's agent to start")
        beside = service.look()
        assert beside == connect.Service(
            reachable=True,
            not_at_login="an entry of an earlier version of AutoGPT is still in place.",
            pid=seen.pid,
            loaded=seen.loaded,
        )
        assert service.start(beside) is None
        assert not former_plist.exists()
        assert not _launchd_has(f"{here}/{_A_FORMER_LABEL}")
        starts += 1
        assert service.look() == running(starts)
        assert len(set(started())) == starts
    finally:
        _launchd_lets_go_of_the_tests_agents(uid)


@_real_manager
@pytest.mark.skipif(sys.platform != "darwin", reason="launchd is macOS's")
def test_real_launchd_has_no_login_session_for_an_account_nobody_is_logged_in_as(
    tmp_path: Path,
) -> None:
    """What `connect` reads as nobody being logged in at the Mac's screen:
    launchd has no such session to print. It is asked that before anything
    is let go of, and then nothing is: the answer is all there is."""
    nobody = 399_999_999
    if _launchd_has(f"gui/{nobody}"):
        pytest.skip("launchd has a login session for the account this test made up")
    service, plist, _former_plist = _real_launchd(tmp_path / "home", nobody)
    script, started = _a_program(tmp_path, stays=False)
    plist.write_bytes(_an_agent(_A_LABEL, script))
    asked: list[list[str]] = []

    def run(argv: Sequence[str], timeout: float) -> Any:
        asked.append(list(argv))
        return _REAL_RUN_COMMAND(argv, timeout)

    service._run = run

    seen = service.look()
    assert seen.reachable and not seen.loaded and not seen.elsewhere and seen.pid is None
    # Whether launchd keeps the job off is its list for that session to
    # say. With no such session it may not answer, and that is then
    # "could not be asked": never a yes that nothing was heard for.
    assert seen.at_login in (True, None), seen
    if seen.at_login is None:
        assert seen.not_at_login.startswith(
            "launchd did not say whether it was told to keep it off ("
        ), seen
    del asked[:]
    # As if launchd had it loaded in both sessions: neither is let go of.
    why = service.start(connect.Service(reachable=True, loaded=True, elsewhere=True))

    assert why == connect.NO_LOGIN_AT_THE_SCREEN
    assert asked == [["launchctl", "print", f"gui/{nobody}"]]
    assert started() == []
