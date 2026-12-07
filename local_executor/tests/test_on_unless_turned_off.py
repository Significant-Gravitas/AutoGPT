"""A connected computer has computer use (the screen, the mouse and the
keyboard) and commands (the shell) on, and offers both to the platform, unless a person turned one
off: in the settings file, in the environment, or with an option of
`start`. Each way turns off the one it names and leaves the other.

They were off unless asked for. A person who installed the app, connected
their computer and asked what was on the screen was told no: nothing they
had seen said that seeing the screen was a setting, off, behind a question.

A computer where computer use can't work (no driver here) connects all
the same, for files and commands, and says why computer use is not
working. It used to stop at start, which only a computer that had asked
for computer use ever met.

The Windows app's menu is the fourth way to turn one off
(tests/test_tray_app.py, tests/test_tray_model.py).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from autogpt_local_executor import cli, handlers, local_state, platform_info, what_is_on
from autogpt_local_executor.audit import AuditWriter
from autogpt_local_executor.computer_use import driver as driver_module
from autogpt_local_executor.config import ShimConfig, load_config
from autogpt_local_executor.daemon import ShimDaemon, _Until
from autogpt_local_executor.local_state import DaemonState
from autogpt_local_executor.protocol import (
    HelloAckMessage,
    HelloAckPayload,
    dump_message,
    now_ts,
)
from tests.cua_fakes import fake_bridge, fake_log, records

__all__ = ["fake_log"]  # a fixture, used by name

# The two, by setting: the capability each is offered as, and the option
# that turns it off.
SHELL = ("enable_shell", "shell", "--disable-shell")
COMPUTER_USE = ("enable_computer_use", "computer_use", "--disable-computer-use")
BOTH = [SHELL, COMPUTER_USE]
SETTINGS = [setting for setting, _capability, _option in BOTH]


def _settings(tmp_path: Path, text: str = "") -> Path:
    """A settings file of the test's own, so the person's stays out."""
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _started(tmp_path: Path, *options: str, file: str = "") -> ShimConfig:
    """The settings `autogpt-shim start <options>` comes to, with `file` as
    its settings file."""
    arguments = ["--config", str(_settings(tmp_path, file)), "start", *options]
    return cli._build_config(cli._build_parser().parse_args(arguments))


def _on(config: ShimConfig) -> dict[str, bool]:
    return {setting: getattr(config, setting) for setting in SETTINGS}


@pytest.fixture
def a_desktop(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Linux desktop session, on whatever OS runs the tests."""
    monkeypatch.setattr(platform_info, "detect_platform", lambda: "linux")
    monkeypatch.setenv("DISPLAY", ":0")


def _daemon(config: ShimConfig, *, state: DaemonState | None = None) -> ShimDaemon:
    audit = AuditWriter(path=config.audit_log_path, audit_key=b"a" * 32)
    return ShimDaemon(config, token_store=object(), audit=audit, local_state=state)


async def _offered(config: ShimConfig, *, with_a_driver: bool = True) -> set[str]:
    """What a daemon with `config` offers the platform in HELLO, on a
    computer that has a driver for computer use (the fake) or has none."""
    daemon = _daemon(config)
    if with_a_driver:
        daemon._computer_handler._driver = fake_bridge()
    try:
        await daemon._preflight_or_raise()
        hello = await asyncio.wait_for(daemon._build_hello(), 60)
    finally:
        await daemon._computer_handler.close()
    return set(hello.payload.capabilities)


def _config(tmp_path: Path, **more: Any) -> ShimConfig:
    settings: dict[str, Any] = {
        "allowed_root": tmp_path,
        "audit_log_path": tmp_path / "audit.log",
        "machine_id": "machine-1",
        "session_id": "chat-1",
    }
    return ShimConfig(**{**settings, **more})


# ── On, with nothing set ─────────────────────────────────────────────────────


def test_with_nothing_set_both_are_on(tmp_path: Path) -> None:
    assert _on(ShimConfig()) == {"enable_shell": True, "enable_computer_use": True}
    assert _on(load_config(config_path=_settings(tmp_path))) == _on(ShimConfig())
    assert _on(_started(tmp_path)) == _on(ShimConfig())
    # And nothing says that either was set: the Windows app's menu greys a
    # switch only where the settings name it (tray.app._fixed).
    assert not ShimConfig().model_fields_set & set(SETTINGS)


async def test_with_nothing_set_both_are_offered_to_the_platform(
    tmp_path: Path, fake_log: Path, a_desktop: None
) -> None:
    offered = await _offered(_config(tmp_path))

    assert {"shell", "computer_use", "files"} <= offered


# ── Each way of turning one off ──────────────────────────────────────────────


@pytest.mark.parametrize(("setting", "capability", "option"), BOTH)
@pytest.mark.parametrize("way", ["the settings file", "the environment", "an option of start"])
async def test_each_way_of_turning_one_off_turns_off_that_one_alone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_log: Path,
    a_desktop: None,
    setting: str,
    capability: str,
    option: str,
    way: str,
) -> None:
    if way == "the settings file":
        config = _started(tmp_path, file=f"{setting} = false\n")
    elif way == "the environment":
        monkeypatch.setenv(f"AUTOGPT_SHIM_{setting.upper()}", "false")
        config = _started(tmp_path)
    else:
        config = _started(tmp_path, option)

    assert _on(config) == {name: name != setting for name in SETTINGS}

    # And what the computer offers the platform follows.
    config.allowed_root, config.audit_log_path = tmp_path, tmp_path / "audit.log"
    config.session_id = "chat-1"
    offered = await _offered(config)
    [other] = [other for _setting, other, _option in BOTH if other != capability]
    assert capability not in offered
    assert {other, "files"} <= offered


async def test_with_both_turned_off_a_computer_offers_files_alone(
    tmp_path: Path, fake_log: Path, a_desktop: None
) -> None:
    offered = await _offered(_config(tmp_path, enable_shell=False, enable_computer_use=False))

    assert offered == {"files"}


@pytest.mark.parametrize(("setting", "_capability", "option"), BOTH)
def test_the_option_turns_one_off_over_settings_that_turn_it_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: str, _capability: str, option: str
) -> None:
    """The command line outranks the environment, which outranks the file."""
    monkeypatch.setenv(f"AUTOGPT_SHIM_{setting.upper()}", "true")

    config = _started(tmp_path, option, file=f"{setting} = true\n")

    assert _on(config) == {name: name != setting for name in SETTINGS}


# ── The options that ask for them ────────────────────────────────────────────


@pytest.mark.parametrize(("setting", "_capability", "off"), BOTH)
def test_the_option_that_asks_for_one_is_still_taken(
    tmp_path: Path, setting: str, _capability: str, off: str
) -> None:
    """A command or a service written when they were off unless asked for
    still starts, and gets what it asked for: which is now what it would
    have had without asking."""
    asks = off.replace("--disable-", "--enable-")

    assert _on(_started(tmp_path, asks)) == _on(_started(tmp_path))
    # Over a settings file that turns it off, it still turns it on.
    over = _started(tmp_path, asks, file=f"{setting} = false\n")
    assert _on(over) == {"enable_shell": True, "enable_computer_use": True}


@pytest.mark.parametrize(("setting", "_capability", "off"), BOTH)
def test_off_wins_where_both_options_are_given(
    tmp_path: Path, setting: str, _capability: str, off: str
) -> None:
    """In either order: a command that somebody added the option to turns
    it off, whatever else the command already said."""
    asks = off.replace("--disable-", "--enable-")

    for options in ((asks, off), (off, asks)):
        assert _on(_started(tmp_path, *options)) == {name: name != setting for name in SETTINGS}


def test_help_says_that_both_are_on_and_names_what_turns_each_off(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        cli._build_parser().parse_args(["start", "--help"])
    said = " ".join(capsys.readouterr().out.split())

    for _setting, _capability, option in BOTH:
        assert f"{option} " in said
    assert said.count("On by default.") == 2
    assert "opt" not in said.lower().replace("option", "")


# ── What `start` says ────────────────────────────────────────────────────────

BOTH_ON = [
    "While Otto is working for you, AutoGPT can see the screen and control the mouse and "
    "keyboard, work with files in the folders you choose, and run commands on this computer.",
    "Commands and computer use are not kept to those folders: they act with your own "
    "permissions. To turn computer use or commands off, start with --disable-computer-use "
    "or --disable-shell.",
]


@pytest.mark.parametrize(
    ("off", "says"),
    [
        ({}, BOTH_ON),
        (
            {"enable_shell": False},
            [
                "While Otto is working for you, AutoGPT can see the screen and control the "
                "mouse and keyboard, and work with files in the folders you choose on this "
                "computer. Commands are off.",
                "Computer use is not kept to those folders: it acts with your own "
                "permissions. To turn computer use off, start with --disable-computer-use.",
            ],
        ),
        (
            {"enable_computer_use": False},
            [
                "While Otto is working for you, AutoGPT can work with files in the folders "
                "you choose and run commands on this computer. Computer use is off.",
                "Commands are not kept to those folders: they act with your own permissions. "
                "To turn commands off, start with --disable-shell.",
            ],
        ),
        (
            {"enable_shell": False, "enable_computer_use": False},
            [
                "While Otto is working for you, AutoGPT can work with files in the folders "
                "you choose on this computer. Computer use and commands are off."
            ],
        ),
    ],
    ids=["both on", "commands off", "computer use off", "both off"],
)
def test_start_says_what_autogpt_can_do_on_this_computer(
    tmp_path: Path, off: dict[str, bool], says: list[str]
) -> None:
    config = _config(tmp_path, session_id=None, **off)

    assert cli._what_is_on(config) == says


def test_start_names_the_one_folder_of_a_connection_for_one_chat(tmp_path: Path) -> None:
    """Such a connection has no folders chosen in a chat: its files are
    kept to the folder it was started with."""
    said = cli._what_is_on(_config(tmp_path))

    assert f"work with files in {tmp_path}, and run commands" in said[0]
    assert "the folders you choose" not in " ".join(said)
    assert said[1].startswith("Commands and computer use are not kept to that folder: ")


async def test_start_prints_it_and_nothing_that_calls_them_off_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from autogpt_local_executor import daemon as daemon_module

    class Ran:
        ended_why = "ended"

        def __init__(self, **_given: Any) -> None:
            pass

        async def run(self) -> None:
            return None

        # What `start` asks of the real one when it is stopped: said to be
        # ending as the service manager's signal comes, and then stopped.
        def ending(self) -> None:
            return None

        async def stop(self) -> None:
            return None

    monkeypatch.setattr(daemon_module, "ShimDaemon", Ran)
    monkeypatch.setattr(cli, "_configure_logging", lambda _level: None)
    config = _config(tmp_path, session_id=None)

    assert await cli._cmd_start(config) == 0

    said = capsys.readouterr().out
    for line in BOTH_ON:
        assert f"{line}\n" in said
    assert "WARNING" not in said and "opt-in" not in said and "enabled" not in said


def test_the_notice_every_command_prints_says_what_a_connected_computer_allows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        "sys.argv", ["autogpt-shim", "--config", str(_settings(tmp_path)), "status"]
    )

    cli.main()

    said = " ".join(capsys.readouterr().out.split())
    assert (
        "A connected computer lets AutoGPT chats work with files in the folders you choose, "
        "run commands with your own permissions, and see and control the screen. Commands "
        "and computer use can each be turned off. Read docs/SECURITY.md first."
    ) in said
    assert "when explicitly enabled" not in said and "optional capabilities" not in said


def test_no_sentence_about_what_is_on_names_a_part_of_the_program() -> None:
    said = [
        what_is_on.can_do(computer_use=computer_use, commands=commands)
        for computer_use in (True, False)
        for commands in (True, False)
    ]
    said += [
        text
        for computer_use in (True, False)
        for commands in (True, False)
        if (text := what_is_on.beyond_the_folders(computer_use=computer_use, commands=commands))
    ]

    assert what_is_on.beyond_the_folders(computer_use=False, commands=False) is None
    for text in said:
        assert not [
            part
            for part in ("shim", "daemon", "executor", "token", "driver", "shell")
            if part in text.lower()
        ], text


# The name the sentences had for computer use until the product owner chose
# one name for it. Nothing a person reads has it any more.
THE_OTHER_NAME = "screen" + " control"


def _has_the_other_name(text: str) -> bool:
    return THE_OTHER_NAME in " ".join(text.lower().replace("-", " ").split())


def test_computer_use_is_the_one_name_in_every_sentence_a_person_is_shown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A person met one name in the sentences and another, "Computer use",
    on the menu's entry, in `status` and in the options, which read as two
    things that could be on or off apart. The product owner chose the one:
    where a sentence names it, or says that it is on or off, it is computer
    use. What it does (see the screen, control the mouse and keyboard) is
    still said in those words."""
    from autogpt_local_executor.tray import model

    switches = [
        (a, b, c, d)
        for a in (True, False)
        for b in (True, False)
        for c in (True, False)
        for d in (True, False)
    ]
    said: list[str] = []
    for computer_use, commands, in_menu, commands_in_menu in switches:
        allowed = model.Allowed(
            computer_use=computer_use,
            commands=commands,
            computer_use_in_menu=in_menu,
            commands_in_menu=commands_in_menu,
        )
        said.append(model._what_it_can_do(allowed))
        said.append(model.settings_not_read(allowed) or "")
        said.append(model.service_not_read(allowed) or "")
        config = _config(
            tmp_path, session_id=None, enable_computer_use=computer_use, enable_shell=commands
        )
        said += cli._what_is_on(config)
    for command in ("start", "install"):
        with pytest.raises(SystemExit):
            cli._build_parser().parse_args([command, "--help"])
        said.append(capsys.readouterr().out)
    said += local_state.NO_COMPUTER_USE.values()

    assert not [text for text in said if _has_the_other_name(text)]
    # And it is named, where it is said to be off or where it is turned off.
    both_on = model._what_it_can_do(model.Allowed())
    assert both_on.endswith(
        "To turn computer use or commands off, choose its icon, then Computer use or Commands."
    )
    off = model._what_it_can_do(model.Allowed(computer_use=False))
    assert " Computer use is off. To turn computer use or commands on or off, " in off
    assert (
        model.settings_not_read(model.Allowed(commands_in_menu=False))
        == "AutoGPT couldn't read its saved settings, so computer use is off. To turn "
        "computer use on, choose its icon, then Computer use."
    )


def test_the_pages_a_person_reads_have_the_one_name_too() -> None:
    """The README, the security page and the other pages named it both
    ways, sometimes in one table. One name there too, and in the notes for
    whoever changes this program, who would otherwise write the other one
    back in."""
    package = Path(__file__).resolve().parents[1]
    pages = [package / "README.md", package / "AGENTS.md", *sorted((package / "docs").glob("*.md"))]
    sources = sorted((package / "autogpt_local_executor").rglob("*.py"))
    assert len(pages) > 5 and len(sources) > 20

    assert not [
        str(page.relative_to(package))
        for page in pages + sources
        if _has_the_other_name(page.read_text(encoding="utf-8"))
    ]


# ── A computer where computer use can't work ───────────────────────────────


async def test_a_computer_with_no_driver_offers_files_and_commands_and_says_why(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    a_desktop: None,
) -> None:
    """Computer use is on, and nothing here can do it. The start goes
    on: nothing is raised, files and commands are offered, and the daemon
    says, to the log and to this computer's other programs, that computer
    use is not working and how to add what is missing."""
    monkeypatch.setenv("AUTOGPT_SHIM_FALLBACK_DIR", str(tmp_path / "own"))
    config = _config(tmp_path, session_id=None)
    state = DaemonState.open(config)
    daemon = _daemon(config, state=state)
    try:
        with caplog.at_level(logging.INFO, logger="autogpt_local_executor.daemon"):
            await daemon._preflight_or_raise()
            hello = await asyncio.wait_for(daemon._build_hello(), 60)
        offered = set(hello.payload.capabilities)
        state._put(state._payload())
        said = local_state.read(state.where)
    finally:
        await daemon._computer_handler.close()
        state.close("stopped")

    assert {"files", "shell"} <= offered and "computer_use" not in offered
    assert hello.payload.computer_use_driver is None and hello.payload.computer_use_tools == []
    # Turned on, and not working: said as that, with the reason.
    assert said is not None and said.computer_use is True
    assert said.computer_use_problem == "missing"
    assert local_state.on_or_off(said) == [
        "Computer use is not working: a part it needs is missing from this computer. "
        "The logs say how to add it.",
        "Commands: on",
    ]
    # Once, though the start and HELLO both found it.
    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert [record.getMessage() for record in warnings] == [
        "Going on without computer use, for files and commands: cua-driver is not installed. "
        "Add computer use's packages to this install with "
        f"`{daemon_install_hint()}`, then run `autogpt-shim doctor`."
    ]


def daemon_install_hint() -> str:
    from autogpt_local_executor.computer_use.driver import COMPUTER_USE_INSTALL

    return COMPUTER_USE_INSTALL


async def test_a_computer_with_no_driver_offers_what_one_with_a_driver_does_but_for_computer_use(
    tmp_path: Path, fake_log: Path, a_desktop: None
) -> None:
    with_one = await _offered(_config(tmp_path))
    without = await _offered(
        _config(tmp_path, audit_log_path=tmp_path / "second.log"), with_a_driver=False
    )

    # With both HELLOs at files and commands alone, taking computer use
    # from one would change nothing, and the two would still be equal.
    assert "computer_use" in with_one
    assert without == with_one - {"computer_use"}


async def test_a_computer_with_no_desktop_says_so_and_offers_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path
) -> None:
    """A server, or a session over SSH: the driver is there, and has
    nothing to drive."""
    monkeypatch.setattr(platform_info, "detect_platform", lambda: "linux")
    for name in ("DISPLAY", "WAYLAND_DISPLAY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AUTOGPT_SHIM_FALLBACK_DIR", str(tmp_path / "own"))
    config = _config(tmp_path, session_id=None)
    state = DaemonState.open(config)
    daemon = _daemon(config, state=state)
    daemon._computer_handler._driver = fake_bridge()
    try:
        await daemon._preflight_or_raise()
        hello = await asyncio.wait_for(daemon._build_hello(), 60)
        problem = state._fields["computer_use_problem"]
    finally:
        await daemon._computer_handler.close()
        state.close("stopped")

    assert {"files", "shell"} <= set(hello.payload.capabilities)
    assert "computer_use" not in hello.payload.capabilities
    assert problem == "no_desktop"


async def test_computer_use_that_works_again_is_no_longer_said_to_be_not_working(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path, a_desktop: None
) -> None:
    """The next HELLO that offers it takes the reason back: the driver was
    added while the daemon ran, say."""
    monkeypatch.setenv("AUTOGPT_SHIM_FALLBACK_DIR", str(tmp_path / "own"))
    config = _config(tmp_path, session_id=None)
    state = DaemonState.open(config)
    daemon = _daemon(config, state=state)
    try:
        await daemon._preflight_or_raise()
        await asyncio.wait_for(daemon._build_hello(), 60)
        assert state._fields["computer_use_problem"] == "missing"

        daemon._computer_handler._driver = fake_bridge()
        hello = await asyncio.wait_for(daemon._build_hello(), 60)

        assert "computer_use" in hello.payload.capabilities
        assert state._fields["computer_use_problem"] is None
    finally:
        await daemon._computer_handler.close()
        state.close("stopped")


async def test_computer_use_that_is_turned_off_is_not_said_to_be_not_working(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Off is not broken: nothing is looked for, and nothing is said."""
    monkeypatch.setenv("AUTOGPT_SHIM_FALLBACK_DIR", str(tmp_path / "own"))
    config = _config(tmp_path, session_id=None, enable_computer_use=False)
    state = DaemonState.open(config)
    daemon = _daemon(config, state=state)
    try:
        await daemon._preflight_or_raise()
        await asyncio.wait_for(daemon._build_hello(), 60)
        problem = state._fields["computer_use_problem"]
    finally:
        state.close("stopped")

    assert problem is None and daemon._computer_handler._driver is None


# ── The connection doesn't wait for computer use ───────────────────────────
#
# The platform closes a connection whose HELLO hasn't come in ten seconds
# (HELLO_TIMEOUT_SECONDS in its websocket.py). Computer use is on unless
# turned off, so every computer's first HELLO starts the driver: what that
# takes must not be what the computer's files and commands wait for.


class _Socket:
    """The platform's end of a connection: it answers HELLO, then carries
    nothing until the shim closes it."""

    def __init__(self) -> None:
        self.sent: list[str] = []
        self.closed_with: tuple[int, str] | None = None
        self._closed = asyncio.Event()

    async def send(self, raw: str) -> None:
        self.sent.append(raw)

    async def recv(self) -> str:
        payload = HelloAckPayload(
            session_id=None,
            connection_id="connection-1",
            granted_capabilities=["files", "directory_browse"],
        )
        hello_id = json.loads(self.sent[0])["id"]
        return dump_message(HelloAckMessage(id=hello_id, ts=now_ts(), payload=payload))

    def __aiter__(self) -> _Socket:
        return self

    async def __anext__(self) -> str:
        await self._closed.wait()
        raise StopAsyncIteration

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed_with = (code, reason)
        self._closed.set()

    async def wait_closed(self) -> None:
        await asyncio.wait_for(self._closed.wait(), timeout=30)

    def said_hello_with(self) -> list[str]:
        return list(json.loads(self.sent[0])["payload"]["capabilities"])


def _a_machine(tmp_path: Path, *, platform: str = "linux") -> ShimDaemon:
    """The machine's own daemon, which owns the driver (the fake), as it
    is once `start` runs it."""
    daemon = _daemon(_config(tmp_path, session_id=None))
    daemon._computer_handler._driver = fake_bridge(platform=platform)
    daemon._running = True
    return daemon


def _waits_for(daemon: ShimDaemon) -> _Until | None:
    """What the session's watch waits for after the daemon's last HELLO:
    what that HELLO left computer use out for, where the reason can change
    by itself. None where HELLO offered it, or left it out for good."""
    left_out = daemon._hello_left_out
    return None if left_out is None else left_out.until


def _watch(daemon: ShimDaemon, ws: Any) -> asyncio.Task[None]:
    """The watch a session starts after its HELLO, as _run_session starts
    it: from what that HELLO left computer use out for, and nothing else."""
    left_out = daemon._hello_left_out
    assert left_out is not None and left_out.until is not None
    return asyncio.create_task(daemon._hello_again_once_computer_use_can_be_offered(ws, left_out))


def _the_start_has(seconds: float, daemon: ShimDaemon, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the driver's start `seconds` of HELLO's time, counted from when
    HELLO asks for the tool list.

    HELLO's time is one stretch from its beginning: the look for the driver
    (a thread, which stats the fake's file) and the hop to the thread that
    reads the capabilities come out of it before the start does. A test
    that made the whole stretch short, to see a slow start left behind,
    timed those two as well, and on a loaded runner they alone can take
    longer than a short time: the test then saw a look that stalled, which
    is another test's subject. So the stretch stays as long as it is, and
    only the start's share of it is made short."""
    handler = daemon._computer_handler
    real = handler.hello_snapshot

    async def snapshot(by: float | None = None) -> Any:
        return await real(by=asyncio.get_running_loop().time() + seconds)

    monkeypatch.setattr(handler, "hello_snapshot", snapshot)


async def test_the_first_hello_does_not_wait_for_a_driver_that_is_slow_to_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path, a_desktop: None
) -> None:
    """The owner's first HELLO waited for the driver's start with no limit:
    for as long as it took to start and list its tools, a minute for one
    that hangs. Past the platform's ten seconds the connection was closed
    under it, so a computer with a slow driver had no connection, for files
    or commands either, until the driver had started or been given up.

    HELLO has a few seconds for the driver. A driver that hasn't started
    by then is left out of this HELLO, which goes with files and commands;
    its start goes on by itself, and the next HELLO offers what it listed
    without waiting."""
    # Ten times what HELLO gives the start, so that a runner that stalls
    # for a moment doesn't let the start catch up with it.
    monkeypatch.setenv("FAKE_CUA_START_SECONDS", "3")
    daemon = _a_machine(tmp_path)
    _the_start_has(0.3, daemon, monkeypatch)
    try:
        await daemon._preflight_or_raise()
        hello = await daemon._build_hello()

        # No stopwatch: a HELLO that had waited for the start would offer
        # computer use, and would find no start still under way.
        assert daemon._computer_handler.driver.starting
        offered = set(hello.payload.capabilities)
        assert {"files", "shell"} <= offered and "computer_use" not in offered
        assert hello.payload.computer_use_driver is None
        assert _waits_for(daemon) is _Until.THE_START
        assert daemon._computer_use_problem == "not_starting"

        await asyncio.wait_for(daemon._computer_handler.driver.start_under_way(), 60)
        again = await daemon._build_hello()

        assert "computer_use" in again.payload.capabilities
        assert daemon._hello_left_out is None and daemon._computer_use_problem is None
    finally:
        await daemon._computer_handler.close()


async def test_hello_is_said_again_once_the_driver_has_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path, a_desktop: None
) -> None:
    """HELLO is the only place computer use is offered, so a connection
    whose HELLO went without it, for a driver that was still starting,
    would go without it for as long as it lasted. Once the driver has
    started and nothing is under way, the session closes its connection,
    and the reconnect's HELLO offers it."""
    monkeypatch.setenv("FAKE_CUA_START_SECONDS", "3")
    daemon = _a_machine(tmp_path)
    _the_start_has(0.3, daemon, monkeypatch)
    ws = _Socket()
    session = asyncio.create_task(daemon._run_session(ws))
    try:
        await ws.wait_closed()
        await asyncio.wait_for(session, timeout=30)

        assert "computer_use" not in ws.said_hello_with()
        assert {"files", "shell"} <= set(ws.said_hello_with())
        assert ws.closed_with == (1000, "Computer use is available now")
        # The next connection's HELLO, which the driver is ready for.
        again = _Socket()
        session = asyncio.create_task(daemon._run_session(again))
        await _until(lambda: bool(again.sent))
        assert "computer_use" in again.said_hello_with()
        assert again.closed_with is None
        await again.close()
        await asyncio.wait_for(session, timeout=30)
    finally:
        session.cancel()
        await daemon._computer_handler.close()


async def _until(holds: Any) -> None:
    deadline = asyncio.get_running_loop().time() + 30
    while not holds():
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.01)


async def test_a_driver_that_was_slow_and_then_did_not_start_brings_no_new_hello(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_log: Path,
    a_desktop: None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Nothing to offer: the connection stays as it is, with files and
    commands, and the log says what the driver said."""
    monkeypatch.setenv("FAKE_CUA_START_SECONDS", "3")
    monkeypatch.setenv("FAKE_CUA_VERSION", "0.12.0")
    daemon = _a_machine(tmp_path)
    _the_start_has(0.3, daemon, monkeypatch)
    ws = _Socket()
    daemon._ws = ws
    try:
        hello = await daemon._build_hello()
        assert "computer_use" not in hello.payload.capabilities
        assert _waits_for(daemon) is _Until.THE_START

        with caplog.at_level(logging.WARNING, logger="autogpt_local_executor.daemon"):
            await asyncio.wait_for(_watch(daemon, ws), 30)
    finally:
        await daemon._computer_handler.close()

    assert ws.closed_with is None
    assert "cua-driver did not start" in caplog.text


async def test_a_driver_that_fails_at_once_is_not_waited_for_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path, a_desktop: None
) -> None:
    monkeypatch.setenv("FAKE_CUA_VERSION", "0.12.0")
    daemon = _a_machine(tmp_path)
    try:
        hello = await daemon._build_hello()
    finally:
        await daemon._computer_handler.close()

    assert "computer_use" not in hello.payload.capabilities
    # Left out, with nothing more to come: no watch is started for it.
    assert daemon._hello_left_out is not None and _waits_for(daemon) is None


async def test_a_mac_connects_without_waiting_for_a_slow_check_of_its_grants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path
) -> None:
    """On macOS the machine's start asks the driver for the grants before
    it connects, and waited for the driver's start and its answer in full:
    a minute and a half, for a driver that hangs, before the computer's
    files and commands had a connection. It waits a few seconds. Past that
    the machine connects without computer use, the check goes on, and HELLO
    is said again once it has passed."""
    from autogpt_local_executor import daemon as daemon_module

    monkeypatch.setattr(platform_info, "detect_platform", lambda: "darwin")
    # The check takes ten times what the start waits for it.
    monkeypatch.setenv("FAKE_CUA_PERMISSIONS_SLOW_SECONDS", "4")
    monkeypatch.setattr(daemon_module, "DRIVER_PREFLIGHT_SECONDS", 0.4)
    daemon = _a_machine(tmp_path, platform="darwin")
    ws = _Socket()
    daemon._ws = ws
    try:
        await daemon._preflight_or_raise()
        # No stopwatch: the start came back with its check still under
        # way, and said so. One that had waited for it would have the
        # grants by now, and nothing to say.
        check = daemon._grants_check
        assert check is not None and not check.done()
        assert daemon._computer_use_problem == "not_starting"

        hello = await daemon._build_hello()
        assert "computer_use" not in hello.payload.capabilities
        assert {"files", "shell"} <= set(hello.payload.capabilities)
        assert _waits_for(daemon) is _Until.THE_GRANTS

        await asyncio.wait_for(_watch(daemon, ws), 60)
        assert ws.closed_with == (1000, "Computer use is available now")
        assert daemon._computer_handler.driver.permissions_granted is True
        again = await daemon._build_hello()
        assert "computer_use" in again.payload.capabilities
        assert daemon._hello_left_out is None
    finally:
        daemon._end_the_grants_check()
        await daemon._computer_handler.close()


async def test_a_grant_a_check_found_missing_brings_a_new_hello_only_once_it_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path
) -> None:
    """A check that finds a permission missing is no reason for a new
    HELLO: it would leave computer use out again. But a person can give the
    permission at any time, and every chat's session checks as it starts.
    Once a check finds it given, the connection that went without says
    HELLO again. It used to stop watching when the check came back, and
    went without computer use for as long as it lasted."""
    from autogpt_local_executor import daemon as daemon_module

    monkeypatch.setattr(platform_info, "detect_platform", lambda: "darwin")
    monkeypatch.setenv("FAKE_CUA_PERMISSIONS_SLOW_SECONDS", "1")
    monkeypatch.setenv("FAKE_CUA_PERMISSIONS", json.dumps({"screen_recording": True}))
    monkeypatch.setattr(daemon_module, "DRIVER_PREFLIGHT_SECONDS", 0.3)
    monkeypatch.setattr(daemon_module, "GRANTS_WATCH_SECONDS", 0.02)
    daemon = _a_machine(tmp_path, platform="darwin")
    driver = daemon._computer_handler.driver
    ws = _Socket()
    daemon._ws = ws
    watch: asyncio.Task[None] | None = None
    try:
        await daemon._preflight_or_raise()
        await daemon._build_hello()
        assert _waits_for(daemon) is _Until.THE_GRANTS
        watch = _watch(daemon, ws)
        check = daemon._grants_check
        assert check is not None
        await asyncio.wait_for(asyncio.shield(check), 30)
        # The check is in, and found Accessibility missing. Nothing is
        # said again, however long the watch goes on.
        await asyncio.sleep(0.3)
        assert ws.closed_with is None and not watch.done()
        assert daemon._computer_use_problem == "accessibility"

        # As a chat's session's check does, once the person has given it.
        driver.permissions_granted = True
        await ws.wait_closed()
        await asyncio.wait_for(watch, 30)
    finally:
        if watch is not None:
            watch.cancel()
        daemon._end_the_grants_check()
        await daemon._computer_handler.close()

    assert ws.closed_with == (1000, "Computer use is available now")


def _macos_says(
    monkeypatch: pytest.MonkeyPatch, *answers: tuple[bool | None, bool | None] | None
) -> list[float]:
    """Have each fresh look at what macOS allows find the next of
    `answers` (Accessibility, Screen Recording; None for a look that could
    not be made, or for one of the two that it could not tell), and the
    last of them from then on. When each was made."""
    from autogpt_local_executor import macos_grants

    made: list[float] = []

    async def look(seconds: float, driver: str | None = None) -> macos_grants.Looked | None:
        found = answers[min(len(made), len(answers) - 1)]
        made.append(asyncio.get_running_loop().time())
        if found is None:
            return None
        return macos_grants.Looked(accessibility=found[0], screen_recording=found[1])

    monkeypatch.setattr(macos_grants, "look_within", look)
    return made


async def test_a_permission_given_while_the_mac_is_connected_is_found_with_nothing_restarted_by_hand(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path
) -> None:
    """macOS keeps a "no" in the process that was told it. The driver the
    daemon started before a person switched Accessibility on went on
    saying it was missing for as long as it ran, at every chat's check,
    until the app was quit and opened again (SECRT-3999).

    The machine's own connection asks macOS afresh, by a process started
    for the asking. Once macOS says yes, the driver that was told no is
    replaced, the new one is asked, and HELLO is said again with computer
    use. The fake driver answers as macOS does: by what was so when its
    process began."""
    from autogpt_local_executor import daemon as daemon_module

    monkeypatch.setattr(platform_info, "detect_platform", lambda: "darwin")
    monkeypatch.setenv("FAKE_CUA_PERMISSIONS", json.dumps({"screen_recording": True}))
    monkeypatch.setattr(daemon_module, "GRANTS_WATCH_SECONDS", 0.05)
    made = _macos_says(monkeypatch, (False, True), (False, True), (True, True))
    daemon = _a_machine(tmp_path, platform="darwin")
    driver = daemon._computer_handler.driver
    ws = _Socket()
    daemon._ws = ws
    watch: asyncio.Task[None] | None = None
    try:
        await daemon._preflight_or_raise()
        await daemon._build_hello()
        assert _waits_for(daemon) is _Until.THE_GRANTS
        assert daemon._computer_use_problem == "accessibility"
        told_no = driver.info
        assert told_no is not None
        # The person switches it on: a driver started from here on is told
        # yes. The one that runs was told no, and says so again however
        # often it is asked.
        monkeypatch.delenv("FAKE_CUA_PERMISSIONS")
        again = await driver.call_tool("check_permissions", {"prompt": False}, timeout=30)
        assert again["structuredContent"].get("accessibility") is not True

        watch = _watch(daemon, ws)
        await ws.wait_closed()
        await asyncio.wait_for(watch, 30)

        assert ws.closed_with == (1000, "Computer use is available now")
        assert driver.permissions_granted is True
        # Two looks found it missing, and the third did not.
        assert len(made) == 3
        # The connection that follows is given computer use, and this
        # computer's other programs are told that it works.
        hello = await daemon._build_hello()
        assert "computer_use" in hello.payload.capabilities
        assert daemon._computer_use_problem is None
    finally:
        if watch is not None:
            watch.cancel()
        daemon._end_the_grants_check()
        await daemon._computer_handler.close()

    started = [
        line
        for line in fake_log.read_text(encoding="utf-8").splitlines()
        if '"event": "initialize"' in line
    ]
    assert len(started) == 2, "the driver that was told no was replaced by one started after"


async def test_one_permission_of_two_that_was_given_is_no_longer_said_to_be_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path
) -> None:
    """A person gives one and is still at the other: what this computer's
    other programs are told is what is left, and the driver, which could
    not be offered yet, is left as it is."""
    from autogpt_local_executor import daemon as daemon_module

    monkeypatch.setattr(platform_info, "detect_platform", lambda: "darwin")
    monkeypatch.setattr(daemon_module, "GRANTS_WATCH_SECONDS", 0.05)
    monkeypatch.setenv(
        "FAKE_CUA_PERMISSIONS", json.dumps({"accessibility": False, "screen_recording": False})
    )
    made = _macos_says(monkeypatch, None, (False, False), (True, False))
    daemon = _a_machine(tmp_path, platform="darwin")
    ws = _Socket()
    daemon._ws = ws
    watch: asyncio.Task[None] | None = None
    try:
        await daemon._preflight_or_raise()
        await daemon._build_hello()
        assert daemon._computer_use_problem == "accessibility+screen_recording"
        watch = _watch(daemon, ws)
        for _moment in range(200):
            if daemon._computer_use_problem == "screen_recording":
                break
            await asyncio.sleep(0.05)

        assert daemon._computer_use_problem == "screen_recording"
        assert len(made) >= 3 and ws.closed_with is None and not watch.done()
        assert daemon._computer_handler.driver.permissions_granted is False
    finally:
        if watch is not None:
            watch.cancel()
        daemon._end_the_grants_check()
        await daemon._computer_handler.close()

    started = [
        line
        for line in fake_log.read_text(encoding="utf-8").splitlines()
        if '"event": "initialize"' in line
    ]
    assert len(started) == 1


async def test_a_look_that_could_not_tell_one_of_the_two_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path
) -> None:
    """What a look could not tell is not a no, any more than a yes: this
    computer's other programs go on being told what the last check found,
    and not that one of the two is all that is missing."""
    from autogpt_local_executor import daemon as daemon_module

    monkeypatch.setattr(platform_info, "detect_platform", lambda: "darwin")
    monkeypatch.setattr(daemon_module, "GRANTS_WATCH_SECONDS", 0.05)
    monkeypatch.setenv(
        "FAKE_CUA_PERMISSIONS", json.dumps({"accessibility": False, "screen_recording": False})
    )
    made = _macos_says(monkeypatch, (None, True), (True, None))
    daemon = _a_machine(tmp_path, platform="darwin")
    ws = _Socket()
    daemon._ws = ws
    watch: asyncio.Task[None] | None = None
    try:
        await daemon._preflight_or_raise()
        await daemon._build_hello()
        watch = _watch(daemon, ws)
        for _moment in range(200):
            if len(made) >= 4:
                break
            await asyncio.sleep(0.05)

        assert len(made) >= 4 and ws.closed_with is None and not watch.done()
        assert daemon._computer_use_problem == "accessibility+screen_recording"
    finally:
        if watch is not None:
            watch.cancel()
        daemon._end_the_grants_check()
        await daemon._computer_handler.close()


async def test_the_wait_before_each_look_goes_by_how_many_looks_were_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path
) -> None:
    """A connection lasts for days, and a Mac may be left without the
    permissions for all of them: a look is a process started each time.
    So the wait before a look goes by the look's number
    (_grants_wait_seconds), which the wait for the permissions hands on,
    look after look."""
    from autogpt_local_executor import daemon as daemon_module

    monkeypatch.setattr(platform_info, "detect_platform", lambda: "darwin")
    monkeypatch.setenv("FAKE_CUA_PERMISSIONS", json.dumps({"accessibility": False}))
    asked_for: list[int] = []

    def wait_before(looks: int) -> float:
        asked_for.append(looks)
        return 0.02

    monkeypatch.setattr(daemon_module, "_grants_wait_seconds", wait_before)
    made = _macos_says(monkeypatch, (False, True))
    daemon = _a_machine(tmp_path, platform="darwin")
    ws = _Socket()
    daemon._ws = ws
    watch: asyncio.Task[None] | None = None
    try:
        await daemon._preflight_or_raise()
        await daemon._build_hello()
        watch = _watch(daemon, ws)
        for _moment in range(400):
            if len(made) >= 5:
                break
            await asyncio.sleep(0.05)
    finally:
        if watch is not None:
            watch.cancel()
        daemon._end_the_grants_check()
        await daemon._computer_handler.close()

    assert len(made) >= 5
    # One wait before each look, asked for by the look's number, from 0.
    assert asked_for[:5] == [0, 1, 2, 3, 4]


def test_the_pace_of_the_looks_at_what_macos_allows() -> None:
    """Every ten seconds for the first sixty looks, which is ten minutes,
    then once a minute."""
    from autogpt_local_executor import daemon as daemon_module

    waits = [daemon_module._grants_wait_seconds(look) for look in range(63)]

    assert waits == [10.0] * 60 + [60.0] * 3
    assert (
        daemon_module.GRANTS_WATCH_SECONDS,
        daemon_module.GRANTS_QUICK_LOOKS,
        daemon_module.GRANTS_SLOW_SECONDS,
    ) == (10.0, 60, 60.0)


async def test_a_driver_that_goes_on_saying_no_is_not_started_again_at_every_look(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_log: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """macOS says yes, and the driver, started again, still says that a
    permission is missing. It should not, and a person can do nothing
    about it. The driver is asked again at each look and started again
    once a minute at most: not a driver for every look, for as long as
    the connection lasts. The log says so, once for each such start."""
    from autogpt_local_executor import daemon as daemon_module

    monkeypatch.setattr(platform_info, "detect_platform", lambda: "darwin")
    # Every driver, the first and any started after, says the same.
    monkeypatch.setenv("FAKE_CUA_PERMISSIONS", json.dumps({"screen_recording": True}))
    monkeypatch.setattr(daemon_module, "GRANTS_WATCH_SECONDS", 0.02)
    made = _macos_says(monkeypatch, (True, True))
    daemon = _a_machine(tmp_path, platform="darwin")
    ws = _Socket()
    daemon._ws = ws
    watch: asyncio.Task[None] | None = None
    caplog.set_level(logging.WARNING, logger="autogpt_local_executor.daemon")
    try:
        await daemon._preflight_or_raise()
        await daemon._build_hello()
        watch = _watch(daemon, ws)
        for _moment in range(600):
            if len(made) >= 6:
                break
            await asyncio.sleep(0.05)
        assert ws.closed_with is None and not watch.done()
    finally:
        if watch is not None:
            watch.cancel()
        daemon._end_the_grants_check()
        await daemon._computer_handler.close()

    assert len(made) >= 6
    started = [
        line
        for line in fake_log.read_text(encoding="utf-8").splitlines()
        if '"event": "initialize"' in line
    ]
    assert len(started) == 2, "the first driver, and one started again for macOS's yes"
    disagreed = [
        record
        for record in caplog.records
        if "still reports a permission missing" in record.message
    ]
    assert len(disagreed) == 1


async def test_the_app_can_have_the_connection_look_now_and_not_at_its_next_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path
) -> None:
    """A person at the app's window switches the last thing on, and opens
    a chat. The connection's own look could be a minute away by then. The
    app, which saw macOS say yes, asks for a look (ask_to_look_again), and
    the connection that follows has computer use within the moment."""
    from autogpt_local_executor import daemon as daemon_module

    monkeypatch.setattr(platform_info, "detect_platform", lambda: "darwin")
    monkeypatch.setenv("FAKE_CUA_PERMISSIONS", json.dumps({"screen_recording": True}))
    monkeypatch.setattr(daemon_module, "GRANTS_WATCH_SECONDS", 600.0)
    made = _macos_says(monkeypatch, (True, True))
    daemon = _a_machine(tmp_path, platform="darwin")
    ws = _Socket()
    daemon._ws = ws
    watch: asyncio.Task[None] | None = None
    try:
        await daemon._preflight_or_raise()
        await daemon._build_hello()
        monkeypatch.delenv("FAKE_CUA_PERMISSIONS")
        watch = _watch(daemon, ws)
        await asyncio.sleep(0.5)
        assert made == [] and not ws.closed_with, "the next look is ten minutes away"

        state = DaemonState(tmp_path)
        local_state.ask_to_look_again(tmp_path)
        await daemon._do_as_asked(state, await state.tick())

        await asyncio.wait_for(ws.wait_closed(), 30)
        await asyncio.wait_for(watch, 30)
        assert ws.closed_with == (1000, "Computer use is available now")
        assert len(made) == 1
        # Asked once: the look after that one is at its own time again.
        assert (await state.tick()).look_again is False
        assert not daemon._look_again.is_set()
    finally:
        if watch is not None:
            watch.cancel()
        daemon._end_the_grants_check()
        await daemon._computer_handler.close()


async def test_a_chats_session_leaves_the_asking_to_the_machines_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path
) -> None:
    """One driver for the machine and its chats, and one look for all of
    them: a chat's watch waits for the machine's to find the permission,
    and starts no process of its own."""
    from autogpt_local_executor import daemon as daemon_module

    monkeypatch.setattr(platform_info, "detect_platform", lambda: "darwin")
    monkeypatch.setattr(daemon_module, "GRANTS_WATCH_SECONDS", 0.02)
    made = _macos_says(monkeypatch, (True, True))
    daemon = _a_machine(tmp_path, platform="darwin")
    handler = daemon._computer_handler
    monkeypatch.setattr(type(handler), "shares_a_driver", property(lambda _self: True))
    try:
        waiting = asyncio.create_task(daemon._wait_until(_Until.THE_GRANTS))
        await asyncio.sleep(0.4)
        assert made == [] and not waiting.done()
        # As the machine's own connection does once it has found it.
        handler.driver.permissions_granted = True
        assert await asyncio.wait_for(waiting, 30) is True
    finally:
        await handler.close()


async def test_a_grant_found_missing_while_hello_waits_for_the_driver_is_not_offered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path
) -> None:
    """HELLO looked at the grants once, before its waits for the driver. A
    chat's check that came in during them and found one gone changed
    nothing for that HELLO: it offered computer use, and said it works,
    after a check had just said it doesn't."""
    monkeypatch.setattr(platform_info, "detect_platform", lambda: "darwin")
    monkeypatch.setenv("AUTOGPT_SHIM_FALLBACK_DIR", str(tmp_path / "own"))
    config = _config(tmp_path, session_id=None)
    state = DaemonState.open(config)
    daemon = _daemon(config, state=state)
    daemon._computer_handler._driver = fake_bridge(platform="darwin")
    driver = daemon._computer_handler.driver
    driver.permissions_granted = True
    size = daemon._computer_handler.screen_size

    async def meanwhile(by: float | None = None) -> tuple[int, int] | None:
        # As a chat's check does that finds Screen Recording gone.
        driver.permissions_granted = False
        state.computer_use_works("screen_recording")
        return await size(by=by)

    monkeypatch.setattr(daemon._computer_handler, "screen_size", meanwhile)
    try:
        hello = await daemon._build_hello()
        problem = state.computer_use_problem
    finally:
        await daemon._computer_handler.close()
        state.close("stopped")

    assert "computer_use" not in hello.payload.capabilities
    assert hello.payload.computer_use_driver is None and hello.payload.computer_use_tools == []
    assert hello.payload.screen_resolution is None
    assert problem == "screen_recording"


# ── Everything HELLO waits for is inside one deadline ────────────────────────
#
# The look for the driver, the read of the desktop's display and the
# driver's start have handlers.HELLO_DRIVER_SECONDS together, and the
# screen's size handlers.HELLO_SCREEN_SECONDS after that: seven seconds of
# the platform's ten. The read and the size each used to have a time of its
# own on top of the driver's.


def _a_look_that_takes(
    seconds: float, monkeypatch: pytest.MonkeyPatch, *, and_finds: bool = True
) -> None:
    """The first look for the driver, held for `seconds`: a folder on PATH,
    or one Python imports from, on a mount that is slow to answer. The
    looks after it answer at once, so a test is as long as its one slow
    look, which can then be many times the wait it has to outlast."""
    real = driver_module._runnable_driver
    held: list[bool] = []

    def slow(explicit: Any) -> Path | None:
        if not held:
            held.append(True)
            time.sleep(seconds)
        return real(explicit) if and_finds else None

    monkeypatch.setattr(driver_module, "_runnable_driver", slow)


async def test_hello_waits_for_the_desktops_display_to_its_own_deadline_and_no_longer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path
) -> None:
    """A service that systemd started before the desktop reads the
    desktop's display from the user manager. HELLO waited for that read for
    three seconds whatever it had already spent on the driver: eight of the
    platform's ten with a look that took its five. And it waited in one of
    the worker threads every session's file work shares, counting from when
    the thread took the read up, so a queue for those threads came on top.

    It waits on the event loop now, to HELLO's own deadline. A read that
    isn't in by then goes on, HELLO goes without computer use, and what it
    left out says what to watch for: the display.

    Held to the deadline the read's wait was given, and to no stopwatch
    for how long that took: a runner that stalls makes any wait longer."""
    from autogpt_local_executor import daemon as daemon_module

    monkeypatch.setattr(platform_info, "detect_platform", lambda: "linux")
    for name in ("DISPLAY", "WAYLAND_DISPLAY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AUTOGPT_SHIM_SUPERVISOR", "systemd")
    began_to_read, answered = threading.Event(), threading.Event()

    def a_manager_that_does_not_answer() -> None:
        began_to_read.set()
        answered.wait(300)

    monkeypatch.setattr(
        platform_info,
        "session_display",
        platform_info.SessionDisplay(read=a_manager_that_does_not_answer),
    )
    monkeypatch.setattr(handlers, "HELLO_DRIVER_SECONDS", 0.5)
    daemon = _a_machine(tmp_path)
    handler = daemon._computer_handler
    loop = asyncio.get_running_loop()

    async def the_driver_is_found_at_once(by: float | None = None) -> bool:
        # The look is another test's: this one's time is the display's.
        return True

    # HELLO's deadline, as it takes it, and the one its wait for the read
    # is given.
    deadline, followed = handler.hello_deadline, daemon_module.display_followed
    taken: list[float] = []
    waited_until: list[float] = []

    def hello_deadline() -> float:
        taken.append(deadline())
        return taken[-1]

    async def display_followed(until: float) -> None:
        waited_until.append(until)
        await followed(until)

    monkeypatch.setattr(handler, "driver_found_for_hello", the_driver_is_found_at_once)
    monkeypatch.setattr(handler, "hello_deadline", hello_deadline)
    monkeypatch.setattr(daemon_module, "display_followed", display_followed)
    # The loop goes on while HELLO waits for the read: another task has
    # its turns after the read has begun and before HELLO is back.
    turns_meanwhile = 0

    async def other_work() -> None:
        nonlocal turns_meanwhile
        while True:
            if began_to_read.is_set():
                turns_meanwhile += 1
            await asyncio.sleep(0.01)

    other = asyncio.create_task(other_work())
    try:
        began = loop.time()
        hello = await daemon._build_hello()
        took = loop.time() - began
    finally:
        other.cancel()
        answered.set()
        await handler.close()

    # The read was made, and waited for until HELLO's one deadline: not
    # skipped, and not for a time of its own.
    assert began_to_read.is_set()
    assert len(taken) == 1 and waited_until == [taken[0]]
    # For all of that time (the wait ends at the deadline at the soonest),
    # with the loop free meanwhile.
    assert took >= 0.4, took
    assert turns_meanwhile >= 1
    offered = set(hello.payload.capabilities)
    assert {"files", "shell"} <= offered and "computer_use" not in offered
    assert _waits_for(daemon) is _Until.A_DISPLAY


async def test_the_screens_size_is_asked_within_what_is_left_of_hellos_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path, a_desktop: None
) -> None:
    """The size had a time of its own, whatever had gone before: after a
    look that took the driver's five seconds and a read of the display that
    took three, ten in all, which is as long as the platform waits. It is
    asked with what is left of HELLO's one deadline, and no more.

    Held to what the driver was asked with (the end HELLO gave the size,
    and the time the call was given), and to no stopwatch."""
    # The size's own time, ten seconds here, is more than HELLO has in all
    # (seven), so a size that kept its own would be asked with more than
    # HELLO has left.
    monkeypatch.setattr(handlers, "CHILD_DRIVER_WAIT_SECONDS", 60.0)
    assert handlers.HELLO_DRIVER_SECONDS + handlers.HELLO_SCREEN_SECONDS < min(
        handlers.SCREEN_SIZE_SECONDS, handlers.CHILD_DRIVER_WAIT_SECONDS
    )
    daemon = _a_machine(tmp_path)
    handler = daemon._computer_handler
    # HELLO's deadline, as it takes it, the end it gives the size, and the
    # time the driver's call is given.
    deadline, size, call = handler.hello_deadline, handler.screen_size, handler.call_driver
    taken: list[float] = []
    given: list[float | None] = []
    asked_with: list[float] = []

    def hello_deadline() -> float:
        taken.append(deadline())
        return taken[-1]

    async def screen_size(by: float | None = None) -> tuple[int, int] | None:
        given.append(by)
        return await size(by=by)

    async def call_driver(tool: str, arguments: dict[str, Any], **how: Any) -> dict[str, Any]:
        if tool == "get_screen_size":
            asked_with.append(how["timeout"])
        return await call(tool, arguments, **how)

    monkeypatch.setattr(handler, "hello_deadline", hello_deadline)
    monkeypatch.setattr(handler, "screen_size", screen_size)
    monkeypatch.setattr(handler, "call_driver", call_driver)
    try:
        # A driver that has started: HELLO goes straight on to the size.
        await handler.driver.snapshot()
        hello = await daemon._build_hello()
    finally:
        await handler.close()

    assert "computer_use" in hello.payload.capabilities
    # The size was asked of the driver, once, with the end of HELLO's one
    # deadline: not skipped, and not given a time of its own.
    assert [call["tool"] for call in records(fake_log, "call")] == ["get_screen_size"]
    assert len(taken) == 1
    assert given == [pytest.approx(taken[0] + handlers.HELLO_SCREEN_SECONDS)]
    # And the driver's call had what was left until then, at the most all
    # of HELLO's time: less than the size's own.
    [timeout] = asked_with
    assert 0 < timeout <= handlers.HELLO_DRIVER_SECONDS + handlers.HELLO_SCREEN_SECONDS
    # It was waited for: HELLO has it.
    assert hello.payload.screen_resolution is not None


async def test_the_screens_size_is_not_asked_once_hellos_time_is_over(
    tmp_path: Path, fake_log: Path, a_desktop: None
) -> None:
    daemon = _a_machine(tmp_path)
    handler = daemon._computer_handler
    loop = asyncio.get_running_loop()
    try:
        await handler.driver.snapshot()

        assert await handler.screen_size(by=loop.time() - 0.1) is None
        assert [call["tool"] for call in records(fake_log, "call")] == []
        assert await handler.screen_size(by=loop.time() + 30) is not None
        assert [call["tool"] for call in records(fake_log, "call")] == ["get_screen_size"]
    finally:
        await handler.close()


# ── A look for the driver that is slow brings a new HELLO too ────────────────


async def test_a_look_that_outlasts_hello_brings_a_new_hello_once_the_driver_is_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path, a_desktop: None
) -> None:
    """HELLO went without computer use, said the look took too long, and
    that was all for as long as the connection lasted: the look went on,
    and only the next connection's HELLO took its answer. With computer
    use on for every computer, one whose look is slow (a folder on PATH on
    a slow mount) had none until something else made it reconnect. Once
    the look has found the driver, it is started, and HELLO is said again."""
    _a_look_that_takes(2.0, monkeypatch)
    monkeypatch.setattr(handlers, "HELLO_DRIVER_SECONDS", 0.2)
    daemon = _a_machine(tmp_path)
    ws = _Socket()
    session = asyncio.create_task(daemon._run_session(ws))
    try:
        await ws.wait_closed()
        await asyncio.wait_for(session, timeout=30)

        assert "computer_use" not in ws.said_hello_with()
        assert {"files", "shell"} <= set(ws.said_hello_with())
        assert ws.closed_with == (1000, "Computer use is available now")
        # The next connection's HELLO, with its usual time for the look.
        monkeypatch.setattr(handlers, "HELLO_DRIVER_SECONDS", 5.0)
        again = _Socket()
        session = asyncio.create_task(daemon._run_session(again))
        await _until(lambda: bool(again.sent))
        assert "computer_use" in again.said_hello_with()
        assert again.closed_with is None
        await again.close()
        await asyncio.wait_for(session, timeout=30)
    finally:
        session.cancel()
        await daemon._computer_handler.close()


async def test_a_slow_look_that_finds_no_driver_says_so_and_brings_no_new_hello(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path, a_desktop: None
) -> None:
    """Nothing to offer, and what `status` and the menu say is why: the
    driver isn't there, which is not what HELLO could say while the look
    was still under way."""
    _a_look_that_takes(2.0, monkeypatch, and_finds=False)
    monkeypatch.setattr(handlers, "HELLO_DRIVER_SECONDS", 0.2)
    daemon = _a_machine(tmp_path)
    ws = _Socket()
    daemon._ws = ws
    try:
        hello = await daemon._build_hello()
        assert "computer_use" not in hello.payload.capabilities
        assert daemon._computer_use_problem == "not_starting"
        assert _waits_for(daemon) is _Until.THE_LOOK

        await asyncio.wait_for(_watch(daemon, ws), 30)
    finally:
        await daemon._computer_handler.close()

    assert ws.closed_with is None
    assert daemon._computer_use_problem == "missing"


async def test_a_hello_whose_time_the_look_used_up_still_starts_the_driver_and_says_hello_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path, a_desktop: None
) -> None:
    """A look that found the driver with none of HELLO's time left: the
    wait for the tool list gave up before it began a start. HELLO said the
    driver was still starting when nothing was, nothing was under way to
    say HELLO again after, and computer use stayed off until the next
    connection. A start is begun all the same now, and waited for."""
    monkeypatch.setattr(handlers, "HELLO_DRIVER_SECONDS", 1.0)
    daemon = _a_machine(tmp_path)
    handler = daemon._computer_handler
    loop = asyncio.get_running_loop()
    look = handler.driver_found_for_hello

    async def a_look_that_takes_all_of_hellos_time(by: float | None = None) -> bool:
        found = await look(by=by)
        assert by is not None
        await asyncio.sleep(max(by - loop.time(), 0) + 0.05)
        return found

    monkeypatch.setattr(handler, "driver_found_for_hello", a_look_that_takes_all_of_hellos_time)
    ws = _Socket()
    session = asyncio.create_task(daemon._run_session(ws))
    try:
        await ws.wait_closed()
        await asyncio.wait_for(session, timeout=30)

        assert "computer_use" not in ws.said_hello_with()
        assert ws.closed_with == (1000, "Computer use is available now")
        monkeypatch.setattr(handler, "driver_found_for_hello", look)
        monkeypatch.setattr(handlers, "HELLO_DRIVER_SECONDS", 5.0)
        again = _Socket()
        session = asyncio.create_task(daemon._run_session(again))
        await _until(lambda: bool(again.sent))
        assert "computer_use" in again.said_hello_with()
        await again.close()
        await asyncio.wait_for(session, timeout=30)
    finally:
        session.cancel()
        await handler.close()


async def test_a_mac_whose_start_gave_up_on_the_look_checks_its_grants_once_the_driver_is_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path
) -> None:
    """The machine's start waits so long for the look and then goes on
    without checking the grants, and a HELLO that found the driver a moment
    later left computer use out for want of a check that nobody was
    making. The check is made then, and HELLO said again once it passes."""
    from autogpt_local_executor import daemon as daemon_module

    monkeypatch.setattr(platform_info, "detect_platform", lambda: "darwin")
    _a_look_that_takes(2.0, monkeypatch)
    monkeypatch.setattr(daemon_module, "DRIVER_PREFLIGHT_SECONDS", 0.2)
    daemon = _a_machine(tmp_path, platform="darwin")
    ws = _Socket()
    daemon._ws = ws
    try:
        await daemon._preflight_or_raise()
        assert daemon._grants_check is None

        hello = await daemon._build_hello()
        assert "computer_use" not in hello.payload.capabilities
        assert {"files", "shell"} <= set(hello.payload.capabilities)
        assert _waits_for(daemon) is _Until.THE_GRANTS

        await asyncio.wait_for(_watch(daemon, ws), 30)
        assert ws.closed_with == (1000, "Computer use is available now")
        assert daemon._computer_handler.driver.permissions_granted is True
        again = await daemon._build_hello()
        assert "computer_use" in again.payload.capabilities
    finally:
        daemon._end_the_grants_check()
        await daemon._computer_handler.close()


# ── The reason a Mac's HELLO gives is the newest ─────────────────────────────


def _while_hello_looks_for_the_driver(
    happens: Any, daemon: ShimDaemon, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run `happens` while HELLO waits for its look for the driver, the
    first thing it waits for: where a check that was under way comes in."""
    handler = daemon._computer_handler
    look = handler.driver_found_for_hello

    async def found(by: float | None = None) -> bool:
        there = await look(by=by)
        happens()
        return there

    monkeypatch.setattr(handler, "driver_found_for_hello", found)


def _a_mac(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[ShimDaemon, DaemonState]:
    monkeypatch.setattr(platform_info, "detect_platform", lambda: "darwin")
    monkeypatch.setenv("AUTOGPT_SHIM_FALLBACK_DIR", str(tmp_path / "own"))
    config = _config(tmp_path, session_id=None)
    state = DaemonState.open(config)
    daemon = _daemon(config, state=state)
    daemon._computer_handler._driver = fake_bridge(platform="darwin")
    return daemon, state


async def test_a_grant_named_while_hello_is_made_is_not_written_over_by_an_older_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path
) -> None:
    """HELLO took its reason ("a part it needs did not start", with the
    machine's check still under way) before its waits, and wrote it after
    them. A check that came in between and found Accessibility missing had
    said so by name, and HELLO wrote the older reason over it: `status`
    and the menu sent a person to the logs where a permission was missing,
    until the next check. The reason is read where it is written, after
    the waits."""
    daemon, state = _a_mac(tmp_path, monkeypatch)
    loop = asyncio.get_running_loop()
    # As the machine's start leaves it where its check outlasts its wait.
    check = daemon._grants_check = loop.create_future()
    daemon._computer_use_works("not_starting", "cua-driver has not answered yet")

    def the_check_finds_accessibility_missing() -> None:
        daemon._computer_use_works("accessibility", "Accessibility permission not granted")
        check.set_result(None)

    _while_hello_looks_for_the_driver(the_check_finds_accessibility_missing, daemon, monkeypatch)
    try:
        hello = await daemon._build_hello()
        problem = state.computer_use_problem
    finally:
        await daemon._computer_handler.close()
        state.close("stopped")

    assert "computer_use" not in hello.payload.capabilities
    assert problem == "accessibility"
    assert daemon._computer_use_problem == "accessibility"
    # And still something to wait for: the next check that passes.
    assert _waits_for(daemon) is _Until.THE_GRANTS


async def test_grants_that_come_while_hello_is_made_are_gone_by_in_that_hello(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path
) -> None:
    """A chat's session, starting, finds the grants the machine's own check
    did not, while the machine's HELLO is being made. That HELLO had read
    the grants before its waits: it left computer use out, wrote the old
    finding over the new, so that Accessibility was said to be missing when
    it no longer was, and nothing said HELLO again. Read after the waits,
    they are there, and this HELLO offers computer use."""
    daemon, state = _a_mac(tmp_path, monkeypatch)
    driver = daemon._computer_handler.driver
    loop = asyncio.get_running_loop()
    # The machine's own check, done some time ago, found one missing.
    done = daemon._grants_check = loop.create_future()
    done.set_result(None)
    daemon._computer_use_works("accessibility", "Accessibility permission not granted")

    def a_chats_check_passes() -> None:
        driver.permissions_granted = True
        state.computer_use_works(None)

    _while_hello_looks_for_the_driver(a_chats_check_passes, daemon, monkeypatch)
    try:
        await driver.snapshot()
        hello = await daemon._build_hello()
        problem = state.computer_use_problem
    finally:
        await daemon._computer_handler.close()
        state.close("stopped")

    assert "computer_use" in hello.payload.capabilities
    assert problem is None and daemon._hello_left_out is None


# ── A driver that can't be looked at is no driver, and no more than that ─────


def _a_folder_this_account_cant_search(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A path the OS refuses to look at, on whatever OS runs the tests: a
    driver in a folder this account has no permission to search."""
    hidden = tmp_path / "another-account" / "cua-driver"
    stat = os.stat

    def refused(path: Any, *args: Any, **more: Any) -> os.stat_result:
        if isinstance(path, str | os.PathLike) and os.fspath(path) == str(hidden):
            raise PermissionError(13, "Permission denied", str(hidden))
        return stat(path, *args, **more)

    monkeypatch.setattr(os, "stat", refused)
    return hidden


async def test_a_driver_path_that_cant_be_read_is_no_driver_and_the_computer_still_connects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    a_desktop: None,
) -> None:
    """`cua_driver_path` under a folder this account can't search: the look
    for the driver raised PermissionError (Path.is_file does, up to Python
    3.13), out of the shim's start and out of HELLO, which catch only a
    look that takes too long. The shim ended before it connected, and the
    computer's files and commands went with computer use. Before computer
    use was on unless turned off, only a computer that had asked for it
    ever looked.

    It is a driver that isn't there, with the reason said: the computer
    connects for files and commands, `status` says computer use is not
    working, and the log says what the OS said of the path."""
    hidden = _a_folder_this_account_cant_search(tmp_path, monkeypatch)
    monkeypatch.setenv("AUTOGPT_SHIM_FALLBACK_DIR", str(tmp_path / "own"))
    config = _config(tmp_path, session_id=None, cua_driver_path=str(hidden))
    state = DaemonState.open(config)
    daemon = _daemon(config, state=state)
    try:
        with caplog.at_level(logging.INFO, logger="autogpt_local_executor.daemon"):
            await daemon._preflight_or_raise()
            hello = await asyncio.wait_for(daemon._build_hello(), 60)
        offered = set(hello.payload.capabilities)
        problem = state.computer_use_problem
    finally:
        await daemon._computer_handler.close()
        state.close("stopped")

    assert {"files", "shell"} <= offered and "computer_use" not in offered
    assert problem == "missing"
    # Nothing more will come by itself: no watch is started for it.
    assert daemon._hello_left_out is not None and _waits_for(daemon) is None
    [said] = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert said.startswith(
        "Going on without computer use, for files and commands: cua-driver was not found: "
        f"`cua_driver_path` names {hidden}, which can't be read: "
    )
    assert "Permission denied" in said and said.endswith("Run `autogpt-shim doctor`.")


async def test_whatever_the_look_for_the_driver_raises_is_no_driver_with_the_reason(
    monkeypatch: pytest.MonkeyPatch, fake_log: Path
) -> None:
    """Not only a folder that can't be searched: any error from the disk on
    the way to the driver (a mount that answers with an I/O error, a name
    the OS won't take) is a driver that isn't there, for every caller of
    the bridge's one look: the shim's start, HELLO, the watch after it and
    the driver's own start."""

    def a_disk_that_fails(_explicit: Any = None) -> Path | None:
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(driver_module, "find_driver_binary", a_disk_that_fails)
    bridge = fake_bridge()
    try:
        assert await bridge.find_binary() is None
        assert bridge.why_not_found is not None and "Input/output error" in bridge.why_not_found
        with pytest.raises(driver_module.DriverUnavailable):
            await bridge.snapshot()
    finally:
        await bridge.close()


def test_a_driver_path_that_cant_be_read_is_not_found_by_any_caller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autogpt_local_executor import doctor

    hidden = _a_folder_this_account_cant_search(tmp_path, monkeypatch)
    monkeypatch.setattr(platform_info, "detect_platform", lambda: "linux")
    monkeypatch.setenv("DISPLAY", ":0")

    assert driver_module.find_driver_binary(str(hidden)) is None
    assert platform_info.can_do_computer_use(str(hidden)) is False
    # `doctor` says what is wrong with the path, and not how to add a driver.
    [check] = doctor._check_computer_use(_config(tmp_path, cua_driver_path=str(hidden)), "linux")
    assert (check.marker, check.label, check.blocking) == ("FAIL", "cua-driver", True)
    assert check.detail.startswith(f"not found: `cua_driver_path` names {hidden}, which can't")
    # A path with no file at it is a driver that is not installed, as before.
    nothing = str(tmp_path / "nothing-here")
    assert driver_module.driver_path_problem(nothing) is None
    [check] = doctor._check_computer_use(_config(tmp_path, cua_driver_path=nothing), "linux")
    assert check.detail.startswith("not installed")


# ── While the reason can change, something is watching ───────────────────────


class _ADesktopToCome:
    """A Linux service that follows the user manager's display, which is
    not up yet: `up` once the desktop has exported it. Counts the looks."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import concurrent.futures
        from types import SimpleNamespace

        from autogpt_local_executor import daemon as daemon_module

        self.up = False
        self.looks = 0
        read: concurrent.futures.Future[bool] = concurrent.futures.Future()
        read.set_result(False)
        manager = SimpleNamespace(following=lambda: True, refresh=lambda: read)
        monkeypatch.setattr(daemon_module, "DISPLAY_WATCH_SECONDS", 0.01)
        monkeypatch.setattr(daemon_module, "HELLO_AGAIN_SECONDS", 0.01)
        monkeypatch.setattr(platform_info, "detect_platform", lambda: "linux")
        monkeypatch.setattr(platform_info, "session_display", manager)
        monkeypatch.setattr(platform_info, "linux_display_problem", self._problem)

    def _problem(self, _environ: Any = None) -> str | None:
        self.looks += 1
        return None if self.up else "no display yet"


async def test_a_look_that_outlasts_hello_with_the_display_still_to_come_keeps_a_watch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path
) -> None:
    """A service that started before the desktop, on a computer whose look
    for the driver is slow. HELLO went without the look's answer, and the
    watch for the look, once it had found the driver and no display,
    ended: it was the watch for the driver, and the one for the display
    had not been started, since HELLO had not got as far as the display.
    Nothing was left watching, and computer use stayed off after the
    desktop came up. One watch waits for whatever is in the way, one
    thing after another, until nothing is."""
    desktop = _ADesktopToCome(monkeypatch)
    _a_look_that_takes(2.0, monkeypatch)
    monkeypatch.setattr(handlers, "HELLO_DRIVER_SECONDS", 0.2)
    daemon = _a_machine(tmp_path)
    ws = _Socket()
    session = asyncio.create_task(daemon._run_session(ws))
    try:
        await _until(lambda: bool(ws.sent))
        assert "computer_use" not in ws.said_hello_with()
        assert _waits_for(daemon) is _Until.THE_LOOK
        # The look is in, the driver is found, and the display isn't up:
        # the watch goes on looking for it.
        monkeypatch.setattr(handlers, "HELLO_DRIVER_SECONDS", 5.0)
        await _until(lambda: desktop.looks >= 3)
        assert ws.closed_with is None
        assert daemon._computer_use_problem == "no_desktop"

        desktop.up = True
        await ws.wait_closed()
        await asyncio.wait_for(session, timeout=30)
    finally:
        session.cancel()
        await daemon._computer_handler.close()

    assert ws.closed_with == (1000, "Computer use is available now")


async def test_a_display_that_comes_up_just_after_hello_looked_still_brings_a_new_hello(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path
) -> None:
    """HELLO left computer use out for want of the display, and then asked
    again, after a wait, whether the session was one that waits for a
    display: a second look, which found the display there by then and so
    said no. No watch was started, and the connection went without
    computer use with the desktop up. What HELLO left out, and what that
    waits for, come from the one look now."""
    desktop = _ADesktopToCome(monkeypatch)
    problem = desktop._problem

    def up_after_the_first_look(_environ: Any = None) -> str | None:
        answer = problem()
        desktop.up = True
        return answer

    monkeypatch.setattr(platform_info, "linux_display_problem", up_after_the_first_look)
    daemon = _a_machine(tmp_path)
    ws = _Socket()
    session = asyncio.create_task(daemon._run_session(ws))
    try:
        await ws.wait_closed()
        await asyncio.wait_for(session, timeout=30)
    finally:
        session.cancel()
        await daemon._computer_handler.close()

    assert "computer_use" not in ws.said_hello_with()
    assert ws.closed_with == (1000, "Computer use is available now")


async def test_nothing_that_asking_about_computer_use_raises_keeps_the_computer_from_connecting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_log: Path, a_desktop: None
) -> None:
    """The last guard, for what no one foresaw: an error from any part
    computer use needs, at the start or in HELLO, used to end the start or
    fail the handshake (at every connection, so the computer never
    connected). It is computer use that is not working, said as that, and
    the computer connects for files and commands."""
    daemon = _a_machine(tmp_path)
    handler = daemon._computer_handler

    async def a_part_that_breaks(**_given: Any) -> Any:
        raise RuntimeError("a part of computer use broke")

    try:
        # Its own patch, taken back by itself: the test's others stay.
        with monkeypatch.context() as broken:
            broken.setattr(handler.driver, "find_binary", a_part_that_breaks)
            await daemon._preflight_or_raise()
        assert daemon._computer_use_problem == "not_starting"

        monkeypatch.setattr(handler, "hello_snapshot", a_part_that_breaks)
        hello = await daemon._build_hello()
    finally:
        await handler.close()

    offered = set(hello.payload.capabilities)
    assert {"files", "shell"} <= offered and "computer_use" not in offered
    assert daemon._computer_use_problem == "not_starting"
    # Nothing to wait for: the next connection's HELLO asks again.
    assert daemon._hello_left_out is not None and _waits_for(daemon) is None
