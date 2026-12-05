"""What `status` and `revoke` say on a computer `connect` has set up.

Seen on a real computer: `status` went on printing the command that turns
the service on, which read as a step still to do, and `revoke` sent the
person to `auth`, which is one part of what `connect` does.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from autogpt_local_executor import cli, connect, install
from tests.connect_world import LABEL, UID, World


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "home"
    monkeypatch.setattr(Path, "home", staticmethod(lambda: folder))
    monkeypatch.setattr(install, "resolve_shim_command", lambda: ("/opt/autogpt/bin/autogpt-shim",))
    monkeypatch.setattr(install, "default_config_path", lambda: tmp_path / "no-config.toml")
    monkeypatch.setattr(install, "default_stdout_log", lambda: tmp_path / "logs" / "out.log")
    monkeypatch.setattr(install, "default_stderr_log", lambda: tmp_path / "logs" / "err.log")
    monkeypatch.setattr(install, "_user_id", lambda: UID)
    return folder


def _status(world: World, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> str:
    monkeypatch.setattr(install, "_current_platform_for_install", lambda: world.platform)
    monkeypatch.setattr(install, "run_command", world.manager)
    monkeypatch.setattr(cli.os, "getuid", lambda: UID, raising=False)
    capsys.readouterr()
    cli._print_autostart_status()
    return str(capsys.readouterr().out)


@pytest.mark.parametrize(
    ("platform", "says"),
    [
        ("linux", "  starts at login: yes (systemd has it turned on, and runs it now)\n"),
        ("darwin", "  starts at login: yes (launchd has it loaded, and runs it now)\n"),
    ],
)
def test_status_does_not_offer_the_step_that_turns_it_on_where_it_is_done(
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    platform: str,
    says: str,
) -> None:
    world = World(home, platform)
    monkeypatch.setattr(install, "_monotonic", world.clock)
    monkeypatch.setattr(install, "_sleep", world.clock.sleep)
    world.connected_before()

    out = _status(world, monkeypatch, capsys)

    assert says in out
    # The command that turns it on is nowhere in it: not as the step, and
    # not in a note that gives it. Whatever `install` words them as
    # (install.status_for).
    status = install.status_for(platform, home)
    assert status.enable_command
    assert "  enable: " not in out and status.enable_command not in out
    # Asked, and told nothing.
    assert world.manager.did() == []
    # What is still a choice stays: how to take it away, every other
    # note, and with them on Linux how to keep it running after a logout.
    assert "  disable: autogpt-shim uninstall\n" in out
    for note in status.notes:
        if status.enable_command not in note:
            assert f"  note: {note}\n" in out
    if platform == "linux":
        assert "loginctl enable-linger" in out


@pytest.mark.parametrize("left", ["not turned on", "stopped", "cannot be asked"])
def test_status_offers_the_step_where_it_is_not_done_or_not_known_to_be(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], left: str
) -> None:
    world = World(home, "linux")
    world.connected_before()
    if left == "not turned on":
        world.systemd.enabled = False
    elif left == "stopped":
        world.daemon.stop("stopped")
    else:
        world.systemd.no_manager = "Failed to connect to bus: No medium found"

    out = _status(world, monkeypatch, capsys)

    assert "starts at login: yes" not in out
    # The step, and every note, as `install` gives them.
    status = install.status_for("linux", home)
    assert f"  enable: {status.enable_command}\n" in out
    for note in status.notes:
        assert f"  note: {note}\n" in out


def test_on_a_mac_status_offers_the_step_for_a_job_launchd_keeps_off(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    world = World(home, "darwin")
    monkeypatch.setattr(install, "_monotonic", world.clock)
    monkeypatch.setattr(install, "_sleep", world.clock.sleep)
    world.connected_before()
    world.launchd.off = True

    out = _status(world, monkeypatch, capsys)

    assert "starts at login: yes" not in out
    assert "  enable: launchctl load " in out
    assert f"{LABEL}.plist" in out


def test_on_a_mac_status_offers_the_step_where_launchd_does_not_answer_for_the_background(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Whether a second one is loaded in the background session was not
    answered: that is not "on, and nothing left to do"."""
    world = World(home, "darwin")
    monkeypatch.setattr(install, "_monotonic", world.clock)
    monkeypatch.setattr(install, "_sleep", world.clock.sleep)
    world.connected_before()
    world.launchd.background_cannot_be_asked = True

    out = _status(world, monkeypatch, capsys)

    assert "starts at login: yes" not in out
    assert "  enable: launchctl load " in out


def test_the_removal_steps_name_an_audit_log_that_was_put_elsewhere() -> None:
    """With `audit_log_path` set, the record is in neither folder the
    steps name. It is to be copied or removed before its key goes: the
    key is what it can be checked with."""
    readme = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
    removing = readme[readme.index("### Removing it") : readme.index("### Running it")]
    removing = " ".join(removing.split())

    assert (
        "If you set `audit_log_path` (in the config file, or as `AUTOGPT_SHIM_AUDIT_LOG_PATH`)"
        in removing
    )
    assert "an audit log at an `audit_log_path` of your own with them" in removing
    assert "do either before its key goes" in removing
    from autogpt_local_executor.config import ShimConfig, environment_variable

    assert "audit_log_path" in ShimConfig.model_fields
    assert environment_variable("audit_log_path") == "AUTOGPT_SHIM_AUDIT_LOG_PATH"


def test_the_note_about_logging_out_does_not_promise_a_start_without_a_login() -> None:
    """With a desktop's keychain, AutoGPT started after a restart can't
    read its sign-in until somebody has logged in at the desktop."""
    notes = install.status_for("linux", Path("/home/alex")).notes
    (note,) = (note for note in notes if "linger" in note)

    assert note == (
        "To keep it running after you log out: `loginctl enable-linger $USER`. After a restart "
        "it connects once the keychain is unlocked, which a desktop's own keychain is when you "
        "log in at the desktop."
    )
    assert "start-without-login" not in note
    assert connect.SAYS_AFTER_A_RESTART == (
        "After this computer restarts, AutoGPT connects once its keychain is unlocked. A "
        "desktop's own keychain is unlocked by logging in at the desktop."
    )
