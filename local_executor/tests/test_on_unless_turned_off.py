"""A connected computer has screen control (computer use) and commands
(the shell) on, and offers both to the platform, unless a person turned one
off: in the settings file, in the environment, or with an option of
`start`. Each way turns off the one it names and leaves the other.

They were off unless asked for. A person who installed the app, connected
their computer and asked what was on the screen was told no: nothing they
had seen said that seeing the screen was a setting, off, behind a question.

A computer where screen control can't work (no driver here) connects all
the same, for files and commands, and says why screen control is not
working. It used to stop at start, which only a computer that had asked
for screen control ever met.

The Windows app's menu is the fourth way to turn one off
(tests/test_tray_app.py, tests/test_tray_model.py).
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

import pytest

from autogpt_local_executor import cli, local_state, platform_info, what_is_on
from autogpt_local_executor.audit import AuditWriter
from autogpt_local_executor.config import ShimConfig, load_config
from autogpt_local_executor.daemon import ShimDaemon
from autogpt_local_executor.local_state import DaemonState
from tests.cua_fakes import fake_bridge, fake_log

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
    computer that has a driver for screen control (the fake) or has none."""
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
    "Commands and screen control are not kept to those folders: they act with your own "
    "permissions. To turn screen control or commands off, start with --disable-computer-use "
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
                "Screen control is not kept to those folders: it acts with your own "
                "permissions. To turn screen control off, start with --disable-computer-use.",
            ],
        ),
        (
            {"enable_computer_use": False},
            [
                "While Otto is working for you, AutoGPT can work with files in the folders "
                "you choose and run commands on this computer. Screen control is off.",
                "Commands are not kept to those folders: they act with your own permissions. "
                "To turn commands off, start with --disable-shell.",
            ],
        ),
        (
            {"enable_shell": False, "enable_computer_use": False},
            [
                "While Otto is working for you, AutoGPT can work with files in the folders "
                "you choose on this computer. Screen control and commands are off."
            ],
        ),
    ],
    ids=["both on", "commands off", "screen control off", "both off"],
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
    assert said[1].startswith("Commands and screen control are not kept to that folder: ")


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
        "and screen control can each be turned off. Read docs/SECURITY.md first."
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


# ── A computer where screen control can't work ───────────────────────────────


async def test_a_computer_with_no_driver_offers_files_and_commands_and_says_why(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    a_desktop: None,
) -> None:
    """Screen control is on, and nothing here can do it. The start goes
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


async def test_a_computer_with_no_driver_offers_what_one_with_a_driver_does_but_for_screen_control(
    tmp_path: Path, fake_log: Path, a_desktop: None
) -> None:
    with_one = await _offered(_config(tmp_path))
    without = await _offered(
        _config(tmp_path, audit_log_path=tmp_path / "second.log"), with_a_driver=False
    )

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


async def test_screen_control_that_works_again_is_no_longer_said_to_be_not_working(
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


async def test_screen_control_that_is_turned_off_is_not_said_to_be_not_working(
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
