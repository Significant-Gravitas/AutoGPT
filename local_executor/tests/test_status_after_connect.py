"""What `status` and `revoke` say on a computer `connect` has set up.

Seen on a real computer: `status` went on printing the command that turns
the service on, which read as a step still to do, and `revoke` sent the
person to `auth`, which is one part of what `connect` does.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest

from autogpt_local_executor import audit, cli, connect, daemon, install
from autogpt_local_executor.config import HOSTED_PLATFORM_URL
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


def test_a_note_that_gives_the_step_goes_with_the_step_however_it_is_worded(
    home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The rule goes by what a note gives, and not by its words. `install`
    has no note that gives the command now, and may have one again: such a
    note is left out where the step is done, and shown where it is not."""
    world = World(home, "linux")
    world.connected_before()
    as_it_is = install.status_for

    def with_a_note_that_gives_it(platform: str, home: Path | None = None) -> Any:
        status = as_it_is(platform, home)
        gives_it = f"To have it start at each login, run `{status.enable_command}`."
        return dataclasses.replace(status, notes=(*status.notes, gives_it, "Another note."))

    monkeypatch.setattr(install, "status_for", with_a_note_that_gives_it)

    done = _status(world, monkeypatch, capsys)

    assert "  note: Another note.\n" in done
    assert "To have it start at each login" not in done and "  enable: " not in done

    world.systemd.enabled = False
    not_done = _status(world, monkeypatch, capsys)

    assert (
        f"  note: To have it start at each login, run `{install.SYSTEMD_ACTIVATE}`.\n" in not_done
    )
    assert f"  enable: {install.SYSTEMD_ACTIVATE}\n" in not_done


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


def _the_whole_of_status(
    world: World,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
    given: tuple[str, ...] = (),
) -> str:
    """`autogpt-shim status`, all of it, with the stand-in as its service
    manager and whatever state is on the disk."""
    monkeypatch.setattr(install, "_current_platform_for_install", lambda: world.platform)
    monkeypatch.setattr(install, "run_command", world.manager)
    monkeypatch.setattr(cli.os, "getuid", lambda: UID, raising=False)
    monkeypatch.setenv("AUTOGPT_SHIM_FALLBACK_DIR", str(tmp_path / "own"))
    args = cli._build_parser().parse_args([*given, "status"])
    capsys.readouterr()
    # As main() goes about it.
    args, taken_from = cli._status_options(args)
    cli._cmd_status(cli._build_config(args), args, taken_from=taken_from)
    return str(capsys.readouterr().out)


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_status_does_not_say_not_running_of_a_service_that_runs_and_has_said_nothing(
    home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    platform: str,
) -> None:
    """On a Mac the service was stopped in its first read of the keychain,
    and `status` said "This computer: Not running." two lines above
    "starts at login: yes (launchd has it loaded, and runs it now)"."""
    world = World(home, platform)
    monkeypatch.setattr(install, "_monotonic", world.clock)
    monkeypatch.setattr(install, "_sleep", world.clock.sleep)
    world.connected_before()

    out = _the_whole_of_status(world, tmp_path, monkeypatch, capsys)

    assert out.startswith(
        "This computer: AutoGPT is running, but it has not said yet how it is doing.\n"
    )
    assert "Not running" not in out
    assert "runs it now)\n" in out
    # One look at the service manager serves both lines.
    asks = [call for call in world.manager.calls if " show " in call or " print gui/" in call]
    assert len(asks) == 1, world.manager.calls

    # Where it does not run it, that is still what is said.
    world.daemon.stop()
    assert _the_whole_of_status(world, tmp_path, monkeypatch, capsys).startswith(
        "This computer: Not running.\n"
    )


SELF_HOSTED = "http://localhost:8006"


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_a_bare_status_reports_the_self_hosted_daemon_the_entry_starts(
    home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    platform: str,
) -> None:
    """The entry starts the daemon with --platform-url, and a bare `status`
    asked about the hosted AutoGPT instead: "Not running for
    https://backend.agpt.co" of a daemon that was connected."""
    world = World(home, platform)
    monkeypatch.setattr(install, "_monotonic", world.clock)
    monkeypatch.setattr(install, "_sleep", world.clock.sleep)
    world.options = ("--platform-url", SELF_HOSTED)
    world.connected_before()

    out = _the_whole_of_status(world, tmp_path, monkeypatch, capsys)

    assert "Not running" not in out
    assert f"Configured platform: {SELF_HOSTED}\n" in out
    assert "No --platform-url given: the address is the one " in out
    assert "starts it with" in out
    assert "hosted default" not in out


def test_status_with_an_address_of_its_own_does_not_take_the_entrys(
    home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Asked about another AutoGPT, `status` answers for that one."""
    world = World(home, "linux")
    monkeypatch.setattr(install, "_monotonic", world.clock)
    monkeypatch.setattr(install, "_sleep", world.clock.sleep)
    world.options = ("--platform-url", SELF_HOSTED)
    world.connected_before()

    out = _the_whole_of_status(
        world, tmp_path, monkeypatch, capsys, given=("--platform-url", "https://other.example")
    )

    assert "Configured platform: https://other.example\n" in out
    assert "starts it with" not in out


def test_status_says_when_the_address_is_the_hosted_default(
    home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """With no entry and no address, the hosted AutoGPT is asked about, and
    the output says that it was not named."""
    world = World(home, "linux")

    out = _the_whole_of_status(world, tmp_path, monkeypatch, capsys)

    assert f"Configured platform: {HOSTED_PLATFORM_URL}\n" in out
    assert "No --platform-url given: this is the hosted default." in out


def test_a_status_whose_address_is_given_does_not_call_it_the_default(
    home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    world = World(home, "linux")

    out = _the_whole_of_status(
        world, tmp_path, monkeypatch, capsys, given=("--platform-url", SELF_HOSTED)
    )

    assert "hosted default" not in out


def _the_removal_steps() -> str:
    readme = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
    removing = readme[readme.index("### Removing it") : readme.index("### Running it")]
    return " ".join(removing.split())


def test_the_removal_steps_name_an_audit_log_that_was_put_elsewhere() -> None:
    """With `audit_log_path` set, the record is the file that names. It is
    to be kept or removed before its key goes: the key is what it can be
    checked with."""
    removing = _the_removal_steps()

    assert (
        "with `audit_log_path` (in the config file, or as `AUTOGPT_SHIM_AUDIT_LOG_PATH`)"
        in removing
    )
    assert "For an audit log at an `audit_log_path` of your own, delete the file" in removing
    assert "before the key goes" in removing
    from autogpt_local_executor.config import ShimConfig, environment_variable

    assert "audit_log_path" in ShimConfig.model_fields
    assert environment_variable("audit_log_path") == "AUTOGPT_SHIM_AUDIT_LOG_PATH"


def test_the_removal_steps_say_how_to_keep_the_audit_log_before_anything_is_removed() -> None:
    """On Windows the lines that remove the install remove the logs with
    it, and anywhere they remove a log that `audit_log_path` put inside a
    folder they take. So how to keep the record is said before the first
    of them, and nothing says that a log at a path of one's own is safe
    from them whatever the path."""
    removing = _the_removal_steps()

    keep = removing.index("autogpt-shim audit export")
    for removes in (
        "rm -f ~/.local/bin/autogpt-shim",
        "rm -rf ~/.local/share/autogpt-local-executor",
        "Remove-Item -Recurse -Force $folder",
        "pipx uninstall autogpt-local-executor",
    ):
        assert keep < removing.index(removes), removes
    # A custom log stays only where its path is outside what is removed.
    assert (
        "a log at a path of your own stays only where that path is outside those folders"
        in removing[:keep]
    )
    assert "nor removed by anything above" not in removing
    assert "It stayed only if that path is outside the folders removed above" in removing
    # The command is the program's, with the settings before it as it takes them.
    parsed = cli._build_parser().parse_args(["--config", "shim.toml", "audit", "export"])
    assert (parsed.command, parsed.audit_command) == ("audit", "export")
    assert "`autogpt-shim --config <file> audit export`" in removing


def test_the_removal_steps_stop_autogpt_before_the_record_is_exported() -> None:
    """A shim that still runs goes on writing its audit log, and writes a
    last record as it stops (SHIM_STOP). Exported before that, the archive
    lacked whatever was written after it, and the steps that follow delete
    the only other copy. So everything that stops a shim comes first, and
    the program and the key are kept until the export has succeeded."""
    removing = _the_removal_steps()
    export = removing.index("autogpt-shim audit export")

    for stops in (
        "`autogpt-shim uninstall` stops the autostart service",
        "Stop a shim you started yourself as well",
        "choose **Quit**",
    ):
        assert removing.index(stops) < export, stops
    # Why: said where the stop is, by the record's own name.
    assert "`SHIM_STOP`" in removing[:export]
    assert "SHIM_STOP" in Path(daemon.__file__).read_text(encoding="utf-8")
    # The export has succeeded when it says what it wrote, and nothing is
    # removed before that: not the program, which makes the export, and not
    # the key, which signs it.
    first_removed = removing.index("rm -f ~/.local/bin/autogpt-shim")
    kept_until = removing[export:first_removed]
    assert "Go on only once it has printed `Wrote" in kept_until
    assert "Wrote {output}" in Path(cli.__file__).read_text(encoding="utf-8")
    assert removing.index("Then remove the install") > export
    assert first_removed < removing.index("Then delete what the keychain holds under that name")


def test_the_removal_steps_name_the_rotated_files_and_the_lock_as_the_program_names_them(
    tmp_path: Path,
) -> None:
    """A log at a path of one's own has its rotated files and its lock
    beside it. Removing the one file would leave records on the disk that
    nothing can check once the key is gone."""
    removing = _the_removal_steps()
    log = tmp_path / "activity.log"
    rotated = tmp_path / "activity.log.20261205-120000"
    second = tmp_path / "activity.log.20261205-120000-1"
    for file in (log, rotated, second):
        file.write_text("", encoding="utf-8")

    # The names the README gives are names the program gives.
    assert audit.list_rotated_files(log) == [rotated, second]
    assert audit._lock_path(log).name == ".activity.log.lock"
    for name in (f"`{rotated.name}`", "`.activity.log.lock`", "`-1`"):
        assert name in removing, name
    # After the service is stopped, and before the key is deleted.
    rotations = removing.index(f"`{rotated.name}`")
    assert removing.index("`autogpt-shim uninstall` stops the autostart service") < rotations
    assert "once nothing of the shim runs" in removing[:rotations]
    assert rotations < removing.index("Then delete what the keychain holds under that name")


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
