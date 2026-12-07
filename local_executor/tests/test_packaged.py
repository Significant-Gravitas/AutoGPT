"""The shim runs as a standalone download, with no Python to start.

The release workflow builds the package into a folder that brings its own
Python (scripts/build_standalone.py). There `sys.executable` is the shim,
which would read `-m autogpt_local_executor` or `-I -c <script>` as
arguments of its own. So the supervisor's daemon, the autostart entry, the
recording-consent dialog and the look for a keychain each get the command
that starts the shim again, or a short script in a process of its own,
from packaged.py.

scripts/check_standalone.py runs a real build on each OS. These tests hold
the commands, on a Python and packaged, and the helper that stands in for
`python -c` there.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import autogpt_local_executor.cli as cli
from autogpt_local_executor import audit, doctor, packaged, supervise
from autogpt_local_executor import install as install_mod
from autogpt_local_executor.computer_use import driver
from autogpt_local_executor.computer_use.driver import CuaDriverBridge, DriverUnavailable
from autogpt_local_executor.config import ShimConfig
from autogpt_local_executor.recording import consent as consent_module
from autogpt_local_executor.recording.consent import ConsentBroker
from tests.cua_fakes import fake_bridge, fake_log, records

__all__ = ["fake_log"]  # a fixture, used by name

SHIM = str(Path(os.sep, "opt", "autogpt-shim", "autogpt-shim").absolute())


@pytest.fixture
def as_packaged(monkeypatch: pytest.MonkeyPatch) -> str:
    """This process, as the packaged build reports itself: `sys.frozen`,
    and the program's own path for `sys.executable`."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", SHIM)
    return SHIM


# ── The commands ─────────────────────────────────────────────────────────────


def test_on_a_python_the_shim_and_its_scripts_are_run_by_the_interpreter() -> None:
    assert not packaged.is_packaged()
    assert packaged.shim_command() == [sys.executable, "-m", "autogpt_local_executor"]
    assert packaged.script_command("consent-dialog") == [
        sys.executable,
        "-I",
        "-c",
        consent_module._DIALOG_SCRIPT,
    ]
    assert packaged.script_command("keychain-look") == [
        sys.executable,
        "-I",
        "-c",
        audit._FRESH_KEYCHAIN_LOOK,
    ]


def test_a_packaged_shim_is_its_own_command(as_packaged: str) -> None:
    assert packaged.is_packaged()
    assert packaged.shim_command() == [as_packaged]
    for name in packaged.SCRIPTS:
        assert packaged.script_command(name) == [as_packaged, packaged.HELPER_OPTION, name]


def test_every_script_a_packaged_shim_can_be_asked_for_is_text() -> None:
    for name in packaged.SCRIPTS:
        compile(packaged.script(name), f"<{name}>", "exec")
    assert packaged.SELF_CHECK not in packaged.SCRIPTS
    assert packaged.DRIVER_START not in packaged.SCRIPTS


def test_the_helper_option_is_no_option_of_the_command_line() -> None:
    """A shim on a Python has no helper to run, and its parser must not
    take the option for the beginning of another."""
    with pytest.raises(SystemExit):
        cli._build_parser().parse_args([packaged.HELPER_OPTION, "consent-dialog"])


# ── Each place that starts a process ─────────────────────────────────────────


def test_a_packaged_supervisor_starts_the_daemon_with_its_own_file(as_packaged: str) -> None:
    command = supervise.daemon_command(
        ["--config", "c.toml", "start", "--supervise", "--enable-shell"]
    )

    assert command == [as_packaged, "--config", "c.toml", "start", "--enable-shell"]
    assert "-m" not in command
    assert not cli._build_parser().parse_args(command[1:]).supervise


def test_a_packaged_shim_asks_for_consent_through_its_helper(
    as_packaged: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, b"approved\n", b"")

    monkeypatch.setattr(consent_module.subprocess, "run", run)
    broker = ConsentBroker()

    token = consent_module.request_user_consent(
        broker, mode="demonstration", interpretation_route="extract_then_cloud"
    )

    assert token is not None
    [argv] = calls
    assert argv[:3] == [as_packaged, packaged.HELPER_OPTION, "consent-dialog"]
    assert argv[3] == "Allow AutoGPT workflow recording?"
    assert "start a demonstration recording" in argv[4]
    assert len(argv) == 5


def test_a_packaged_shim_looks_for_a_keychain_through_its_helper(
    as_packaged: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, b"none\n", b"")

    monkeypatch.setattr(subprocess, "run", run)

    audit._look_for_a_keychain_afresh()

    [argv] = calls
    # And no import path after them, which a Python started with -I is
    # given: a packaged shim imports from itself.
    assert argv == [
        as_packaged,
        packaged.HELPER_OPTION,
        "keychain-look",
        audit.KEYCHAIN_SERVICE,
        audit.KEYCHAIN_AUDIT_KEY_USERNAME,
    ]


def test_on_a_python_the_look_for_a_keychain_is_given_the_import_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def run(argv: list[str], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, b"none\n", b"")

    monkeypatch.setattr(subprocess, "run", run)

    audit._look_for_a_keychain_afresh()

    [argv] = calls
    assert argv[:6] == [
        sys.executable,
        "-I",
        "-c",
        audit._FRESH_KEYCHAIN_LOOK,
        audit.KEYCHAIN_SERVICE,
        audit.KEYCHAIN_AUDIT_KEY_USERNAME,
    ]
    assert argv[6:] == [entry for entry in sys.path if isinstance(entry, str) and entry]
    assert argv[6:]


def _a_program(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")
    path.chmod(0o755)
    return path


def _name() -> str:
    return "autogpt-shim.exe" if sys.platform == "win32" else "autogpt-shim"


def test_a_packaged_shims_autostart_command_is_the_file_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shim = _a_program(tmp_path / "build" / _name())
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(shim))
    monkeypatch.setenv("PATH", str(tmp_path / "nothing-here"))

    assert install_mod.resolve_shim_command() == (str(shim),)


def test_another_program_of_the_name_on_path_is_not_the_packaged_shim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An earlier install on a Python, say, which the person didn't run
    `install` with."""
    shim = _a_program(tmp_path / "build" / _name())
    other = _a_program(tmp_path / "bin" / _name())
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(shim))
    monkeypatch.setenv("PATH", str(other.parent))

    assert install_mod.resolve_shim_command() == (str(shim),)


@pytest.mark.skipif(sys.platform == "win32", reason="making a link needs a privilege there")
def test_a_link_on_path_to_the_packaged_shim_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An installer's link to the build's folder, which an update moves to
    the next build's: the service started by it starts the build that is
    current, where the file's own path names the one it was made with."""
    shim = _a_program(tmp_path / "builds" / "1.0" / "autogpt-shim")
    link = tmp_path / "bin" / "autogpt-shim"
    link.parent.mkdir()
    link.symlink_to(shim)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(shim))
    monkeypatch.setenv("PATH", str(link.parent))

    assert install_mod.resolve_shim_command() == (str(link),)


@pytest.mark.skipif(sys.platform == "win32", reason="making a link needs a privilege there")
def test_the_installers_link_is_kept_when_path_doesnt_have_it_yet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Straight after a first install, the terminal that ran the install
    script doesn't have the link's folder on PATH. A person who runs the
    shim there by its full path gets a service that starts the link, which
    the next update moves, and not this one build's folder, which a later
    update removes."""
    shim = _a_program(tmp_path / "standalone" / "1.0-0123abcd" / "autogpt-shim" / "autogpt-shim")
    home = tmp_path / "home"
    link = home.joinpath(*install_mod.INSTALLER_LINK)
    link.parent.mkdir(parents=True)
    link.symlink_to(shim)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(shim))
    monkeypatch.setenv("PATH", str(tmp_path / "nothing-here"))

    assert install_mod.resolve_shim_command() == (str(link),)


@pytest.mark.skipif(sys.platform == "win32", reason="making a link needs a privilege there")
def test_an_installers_link_to_another_build_is_not_the_autostart_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The link names the build an update put in place. A shim run from
    another folder is not that one, and its service starts the file that
    was run."""
    shim = _a_program(tmp_path / "tried-by-hand" / "autogpt-shim")
    installed = _a_program(tmp_path / "standalone" / "1.0-0123abcd" / "autogpt-shim")
    home = tmp_path / "home"
    link = home.joinpath(*install_mod.INSTALLER_LINK)
    link.parent.mkdir(parents=True)
    link.symlink_to(installed)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(shim))
    monkeypatch.setenv("PATH", str(tmp_path / "nothing-here"))

    assert install_mod.resolve_shim_command() == (str(shim),)


def test_an_account_with_no_home_folder_still_gets_an_autostart_command(
    as_packaged: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_home(cls: type[Path]) -> Path:
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "home", classmethod(no_home))
    monkeypatch.setenv("PATH", "")

    assert install_mod.resolve_shim_command() == (SHIM,)


def test_a_name_on_path_that_cant_be_looked_at_is_not_the_autostart_command(
    as_packaged: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A link on PATH whose file went away between the look and the
    comparison: the running file's own path is what a service starts."""
    monkeypatch.setattr(
        install_mod.shutil, "which", lambda _name: str(tmp_path / "gone" / "autogpt-shim")
    )

    assert install_mod.resolve_shim_command() == (SHIM,)


@pytest.mark.skipif(sys.platform == "win32", reason="making a link needs a privilege there")
def test_a_link_found_through_a_relative_path_entry_is_made_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A service starts in another folder, where `bin/autogpt-shim` names
    nothing."""
    shim = _a_program(tmp_path / "builds" / "1.0" / "autogpt-shim")
    link = tmp_path / "bin" / "autogpt-shim"
    link.parent.mkdir()
    link.symlink_to(shim)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(shim))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", "bin")

    [found] = install_mod.resolve_shim_command()

    assert os.path.isabs(found)
    assert Path(found).is_symlink()
    assert os.path.samefile(found, link)


# ── The helper, in place of `python -c` ──────────────────────────────────────

_MAIN = "from autogpt_local_executor import packaged; packaged.main()"
# The same, with one more script to ask for: `a_script.TEXT`, which takes
# two arguments, from a folder the test puts on the import path.
_MAIN_WITH_A_SCRIPT = (
    "from autogpt_local_executor import packaged; "
    "packaged.SCRIPTS['a-script'] = ('a_script', 'TEXT', 2); "
    "packaged.main()"
)


def _packaged_main(
    *arguments: str, code: str = _MAIN, path: Path | None = None
) -> subprocess.CompletedProcess[str]:
    """`packaged.main()` in a process of its own, with `arguments` for its
    command line."""
    env = dict(os.environ)
    if path is not None:
        env["PYTHONPATH"] = str(path)
    return subprocess.run(
        [sys.executable, "-c", code, *arguments],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env=env,
    )


def _a_script(folder: Path, text: str) -> Path:
    folder.mkdir(parents=True)
    (folder / "a_script.py").write_text(f"TEXT = {text!r}\n", encoding="utf-8")
    return folder


def test_the_helper_runs_a_script_as_python_c_does(tmp_path: Path) -> None:
    """The same text, as the main module, with the arguments where
    `python -c` puts them: the scripts read their title, their message and
    their import path from them."""
    text = "import sys\nprint(__name__, sys.argv)\n"
    path = _a_script(tmp_path / "path", text)

    through_the_helper = _packaged_main(
        packaged.HELPER_OPTION, "a-script", "one", "two words", code=_MAIN_WITH_A_SCRIPT, path=path
    )
    as_python_runs_it = subprocess.run(
        [sys.executable, "-I", "-c", text, "one", "two words"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert through_the_helper.returncode == 0, through_the_helper.stderr
    assert through_the_helper.stdout == "__main__ ['-c', 'one', 'two words']\n"
    assert as_python_runs_it.stdout == through_the_helper.stdout


def test_a_script_that_raises_ends_the_helper_as_it_ends_python(tmp_path: Path) -> None:
    """The caller reads a failed look, or a dialog that couldn't show, from
    the exit code."""
    path = _a_script(tmp_path / "path", "raise RuntimeError('no display here')\n")

    ended = _packaged_main(
        packaged.HELPER_OPTION, "a-script", "one", "two", code=_MAIN_WITH_A_SCRIPT, path=path
    )

    assert ended.returncode == 1
    assert "no display here" in ended.stderr
    assert ended.stdout == ""


def test_the_helper_runs_only_the_scripts_it_is_built_with() -> None:
    """No code from its arguments: a packaged shim is not a Python to hand
    a script to."""
    unnamed = _packaged_main(packaged.HELPER_OPTION, "print('ran')")
    without_a_name = _packaged_main(packaged.HELPER_OPTION)

    assert unnamed.returncode == 2
    assert "no helper is named" in unnamed.stderr
    assert "ran" not in unnamed.stdout
    assert without_a_name.returncode == 2


def test_the_helper_takes_no_folder_to_import_from(tmp_path: Path) -> None:
    """The look's script takes an import path from its arguments, for a
    Python started with -I. Given to the helper, it would have made a
    packaged shim import a `keyring` from any folder named on its command
    line. The helper takes each script's own arguments and no more."""
    package = tmp_path / "keyring"
    package.mkdir()
    marker = tmp_path / "imported"
    (package / "__init__.py").write_text(f"open({str(marker)!r}, 'w').close()\n", encoding="utf-8")

    refused = _packaged_main(
        packaged.HELPER_OPTION, "keychain-look", "service", "user", str(tmp_path)
    )

    assert refused.returncode == 2
    assert "takes 2 arguments, not 3" in refused.stderr
    assert not marker.exists()

    # The same for the look at what macOS allows, whose script takes the
    # import path after its three words.
    theirs = tmp_path / "autogpt_local_executor"
    theirs.mkdir()
    (theirs / "__init__.py").write_text(f"open({str(marker)!r}, 'w').close()\n", encoding="utf-8")
    refused = _packaged_main(
        packaged.HELPER_OPTION, "macos-look", "grants", "-", "-", str(tmp_path)
    )
    assert refused.returncode == 2
    assert "takes 3 arguments, not 4" in refused.stderr
    assert not marker.exists()

    # Each script's own arguments, and none that is a folder.
    assert {name: takes for name, (_module, _constant, takes) in packaged.SCRIPTS.items()} == {
        "consent-dialog": 2,
        "keychain-look": 2,
        "macos-look": 3,
    }


def test_without_the_helper_option_the_entry_point_is_the_command_line() -> None:
    from autogpt_local_executor._version import __version__

    shown = _packaged_main("--version")

    assert shown.returncode == 0
    assert shown.stdout.strip() == f"autogpt-shim {__version__}"


# ── The release a build was made for ─────────────────────────────────────────

_A_RELEASE = "autogpt-platform-beta-v0.12.2"


def _a_build_made_for(
    recorded: bytes | None, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This process as a packaged build whose folder of packages is
    `folder`, with `recorded` in the file a build keeps its release in."""
    monkeypatch.setattr(sys, "_MEIPASS", str(folder), raising=False)
    if recorded is not None:
        (folder / packaged.RELEASE_FILE).write_bytes(recorded)


def test_a_build_made_for_a_release_names_it_after_the_version(
    as_packaged: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """The package's version is the same from one weekly release to the
    next, so the tag is what tells a person which download they have."""
    from autogpt_local_executor._version import __version__

    _a_build_made_for(f"{_A_RELEASE}\n".encode("ascii"), tmp_path, monkeypatch)

    assert packaged.release() == _A_RELEASE
    assert packaged.version_line(__version__) == f"{__version__} ({_A_RELEASE})"
    monkeypatch.setattr(sys, "argv", ["autogpt-shim", "--version"])
    with pytest.raises(SystemExit) as ended:
        cli.main()
    assert ended.value.code == 0
    # On one line.
    assert capsys.readouterr().out == f"autogpt-shim {__version__} ({_A_RELEASE})\n"


def test_a_build_with_no_release_recorded_prints_the_version_alone(
    as_packaged: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """CI's builds, and a developer's own."""
    from autogpt_local_executor._version import __version__

    _a_build_made_for(None, tmp_path, monkeypatch)

    assert packaged.release() is None
    monkeypatch.setattr(sys, "argv", ["autogpt-shim", "--version"])
    with pytest.raises(SystemExit):
        cli.main()
    assert capsys.readouterr().out == f"autogpt-shim {__version__}\n"


def test_an_install_on_a_python_has_no_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a packaged build reads the file, from its own folder."""
    from autogpt_local_executor._version import __version__

    _a_build_made_for(f"{_A_RELEASE}\n".encode("ascii"), tmp_path, monkeypatch)

    assert not packaged.is_packaged()
    assert packaged.release() is None
    assert packaged.version_line(__version__) == __version__


@pytest.mark.parametrize(
    "recorded",
    [
        b"",
        b"\n",
        b"two words\n",
        b"a/b\n",
        b"../elsewhere\n",
        b"$(id)\n",
        b"-v1\n",
        b".hidden\n",
        b"v1.0'; echo\n",
        "v1.0-é\n".encode(),
        b"\xff\xfe\n",
        b"v" * 300 + b"\n",
        b"\n" + _A_RELEASE.encode("ascii") + b"\n",
    ],
)
def test_a_file_that_holds_no_tag_is_not_printed(
    as_packaged: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded: bytes
) -> None:
    """What `--version` prints is quoted by the install scripts and read by
    people. Only a plain tag is taken from the file, from its first line."""
    _a_build_made_for(recorded, tmp_path, monkeypatch)

    assert packaged.release() is None
    assert packaged.version_line("1.2.3") == "1.2.3"


def test_doctor_says_which_shim_is_reporting(
    as_packaged: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from autogpt_local_executor._version import __version__

    _a_build_made_for(f"{_A_RELEASE}\n".encode("ascii"), tmp_path, monkeypatch)
    config = ShimConfig(
        allowed_root=tmp_path,
        audit_log_path=tmp_path / "_audit.log",
        platform_url="http://localhost:9999",
        machine_id="test-machine",
    )

    doctor.run_doctor(config)

    first = capsys.readouterr().out.splitlines()[0]
    assert re.fullmatch(
        rf"\[INFO\] autogpt-shim\s+{re.escape(__version__)} \({re.escape(_A_RELEASE)}\)", first
    ), first


# ── What the programs the shim starts inherit ────────────────────────────────


def test_a_child_gets_the_library_path_the_shim_was_started_with(tmp_path: Path) -> None:
    """PyInstaller's loader puts the build's folder first in
    LD_LIBRARY_PATH, which a command the person runs through the shim, and
    cua-driver, would otherwise load the build's libraries from."""
    bundle = str(tmp_path / "_internal")
    environ = {
        "LD_LIBRARY_PATH": f"{bundle}:/opt/mine",
        "LD_LIBRARY_PATH_ORIG": "/opt/mine",
        "PATH": "/usr/bin",
    }

    packaged._restore(environ, bundle, "linux")

    assert environ == {"LD_LIBRARY_PATH": "/opt/mine", "PATH": "/usr/bin"}


def test_a_library_path_the_loader_made_is_taken_out(tmp_path: Path) -> None:
    bundle = str(tmp_path / "_internal")
    environ = {"LD_LIBRARY_PATH": bundle, "HOME": "/home/someone"}

    packaged._restore(environ, bundle, "linux")

    assert environ == {"HOME": "/home/someone"}


def test_the_builds_tcl_files_and_the_loaders_own_variables_are_taken_out(
    tmp_path: Path,
) -> None:
    bundle = str(tmp_path / "_internal")
    elsewhere = str(tmp_path / "their-own-tk")
    environ = {
        "TCL_LIBRARY": os.path.join(bundle, "_tcl_data"),
        "TK_LIBRARY": elsewhere,
        "_PYI_ARCHIVE_FILE": "/opt/autogpt-shim/autogpt-shim",
        "_PYI_PARENT_PROCESS_LEVEL": "1",
        "PYTHONUTF8": "1",
    }

    packaged._restore(environ, bundle, "darwin")

    # A Tk folder that isn't the build's is the person's own setting.
    assert environ == {"TK_LIBRARY": elsewhere, "PYTHONUTF8": "1"}


def test_macos_and_windows_keep_a_library_path_that_was_never_the_loaders(
    tmp_path: Path,
) -> None:
    for platform in ("darwin", "win32"):
        environ = {"LD_LIBRARY_PATH": "/opt/mine", "LD_LIBRARY_PATH_ORIG": "/opt/theirs"}

        packaged._restore(environ, str(tmp_path), platform)

        assert environ == {"LD_LIBRARY_PATH": "/opt/mine", "LD_LIBRARY_PATH_ORIG": "/opt/theirs"}


def test_a_shim_on_a_python_leaves_its_environment_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/mine")
    monkeypatch.setenv("_PYI_ARCHIVE_FILE", "/opt/another-program")

    packaged.restore_environment_for_children()

    assert os.environ["LD_LIBRARY_PATH"] == "/opt/mine"
    assert os.environ["_PYI_ARCHIVE_FILE"] == "/opt/another-program"


def test_the_packaged_shim_restores_its_environment_before_its_commands_run(
    as_packaged: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What `start`, the supervised daemon, `auth` and cua-driver inherit is
    what the entry point leaves in the environment. The build's self-check
    restores it for itself, so only this test fails if the entry point
    stops doing it, or does it after the command line has run."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sys, "_MEIPASS", "/opt/autogpt-shim/_internal", raising=False)
    monkeypatch.setattr(sys, "argv", [SHIM, "start"])
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/autogpt-shim/_internal")
    monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", "/opt/mine")
    monkeypatch.setenv("TCL_LIBRARY", "/opt/autogpt-shim/_internal/_tcl_data")
    monkeypatch.setenv("_PYI_ARCHIVE_FILE", SHIM)
    seen: dict[str, str | None] = {}

    def the_command_line() -> None:
        for name in ("LD_LIBRARY_PATH", "LD_LIBRARY_PATH_ORIG", "TCL_LIBRARY", "_PYI_ARCHIVE_FILE"):
            seen[name] = os.environ.get(name)

    monkeypatch.setattr(cli, "main", the_command_line)

    packaged.main()

    assert seen == {
        "LD_LIBRARY_PATH": "/opt/mine",
        "LD_LIBRARY_PATH_ORIG": None,
        "TCL_LIBRARY": None,
        "_PYI_ARCHIVE_FILE": None,
    }


# ── A packaged shim without cua-driver ───────────────────────────────────────


async def test_a_packaged_shim_without_the_driver_names_no_package_manager(
    as_packaged: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`pipx inject` adds packages to an install on a Python. A packaged
    shim has none to add them to, and comes with its driver: one that is
    missing is put back by installing again."""
    monkeypatch.setattr(driver, "find_driver_binary", lambda _explicit=None: None)
    bridge = CuaDriverBridge(tools=frozenset({"click"}), platform="linux")
    try:
        with pytest.raises(DriverUnavailable) as missing:
            await bridge.snapshot()
    finally:
        await bridge.close()

    assert driver.COMPUTER_USE_PACKAGED in missing.value.message
    assert "pipx" not in missing.value.message
    assert "install this download again" in missing.value.message
    assert "cua_driver_path" in missing.value.message
    assert "COMPUTER_USE.md#turning-it-on" in missing.value.message


def test_a_packaged_shims_doctor_names_no_package_manager(
    as_packaged: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.setattr(doctor.platform_info, "detect_platform", lambda: "linux")
    monkeypatch.setattr(doctor, "find_driver_binary", lambda _path=None: None)
    config = ShimConfig(
        allowed_root=tmp_path,
        audit_log_path=tmp_path / "_audit.log",
        platform_url="http://localhost:9999",
        machine_id="test-machine",
        enable_computer_use=True,
    )

    doctor.run_doctor(config)

    out = capsys.readouterr().out
    assert driver.COMPUTER_USE_PACKAGED in out
    assert "pipx" not in out


def test_on_a_python_the_missing_driver_is_still_answered_with_the_packages() -> None:
    assert driver.without_the_driver("add the packages") == "add the packages"


def test_macos_permissions_are_asked_for_the_program_the_service_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under launchd the grants belong to the program the service starts. A
    packaged shim was told to enable "the Python that runs it", which a
    computer with the standalone download doesn't have."""
    assert "the Python that runs it" in doctor.macos_grant_holder()

    monkeypatch.setattr(sys, "frozen", True, raising=False)

    assert "`autogpt-shim` itself" in doctor.macos_grant_holder()
    assert "Python" not in doctor.macos_grant_holder()


def test_what_the_builds_self_check_reaches_for_is_there() -> None:
    """The self-check runs only in a packaged build, on CI's build
    machines. It asks two modules for names that are theirs alone: renamed,
    they would fail there and not here."""
    assert install_mod._TEMPLATES_DIR.is_dir()
    assert callable(audit._fresh_keychain_look)
    assert callable(driver.find_driver_binary)
    assert driver.driver_environment(None)["DO_NOT_TRACK"] == "1"


# ── The build's driver beside a cua-driver of the person's own ───────────────


def _check_script():
    """scripts/check_standalone.py, as a module."""
    import importlib.util

    scripts = Path(__file__).parents[1] / "scripts"
    spec = importlib.util.spec_from_file_location(
        "check_standalone", scripts / "check_standalone.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # It imports the build script by name, as it does when it is run.
    sys.path.insert(0, str(scripts))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(scripts))
    return module


def test_the_build_starts_its_driver_as_the_daemon_does_and_says_with_what(
    fake_log: Path, monkeypatch, capsys
) -> None:
    """What scripts/check_standalone.py asks a build in a home folder that
    holds a cua-driver of the person's own. It runs only in a packaged
    build, on CI's build machines; here the driver is the tests' own."""
    import autogpt_local_executor.computer_use as computer_use

    monkeypatch.setattr(computer_use, "CuaDriverBridge", lambda *, tools: fake_bridge())

    assert packaged.run_helper(packaged.DRIVER_START, []) == 0

    report = json.loads(capsys.readouterr().out)
    assert report["started"] == {"runtime": "direct", "tools": 38, "version": "0.38.0"}
    assert report["folders"] == driver.driver_state_settings()
    [started] = records(fake_log, "initialize")
    assert started["argv"] == ["mcp", "--direct"]
    assert (
        started["env"]["CUA_DRIVER_TELEMETRY_HOME"]
        == report["folders"]["CUA_DRIVER_TELEMETRY_HOME"]
    )


def test_a_build_without_its_driver_says_why_it_didnt_start(monkeypatch, capsys) -> None:
    monkeypatch.setattr(driver, "find_driver_binary", lambda explicit=None: None)

    # Its exit code says so too, for a person who runs it by hand.
    assert packaged.run_helper(packaged.DRIVER_START, []) == 1

    started = json.loads(capsys.readouterr().out)["started"]
    assert set(started) == {"failed"} and "not installed" in started["failed"]


def test_the_check_reads_the_report_of_a_driver_that_did_not_start(monkeypatch, capsys) -> None:
    """The helper exits 1 for a driver that didn't start, and says why in
    its report. The check reads the report whatever the exit code, so that
    what it prints is the reason and not that there was no report."""
    check = _check_script()
    monkeypatch.setattr(driver, "find_driver_binary", lambda explicit=None: None)

    assert packaged.run_helper(packaged.DRIVER_START, []) == 1

    report = check.driver_start_report(capsys.readouterr().out)
    assert "not installed" in report["started"]["failed"]
    assert report["folders"] == driver.driver_state_settings()
    # And it holds the helper's exit code to what the report says.
    assert check.driver_start_exit_code(report) == 1
    assert check.driver_start_exit_code({"started": {"version": "0.38.0", "tools": 38}}) == 0
    assert check.driver_start_report("Traceback (most recent call last):") == {}
    assert check.driver_start_report("[1, 2]") == {}


def test_the_check_expects_the_folders_the_shim_gives_its_driver(tmp_path, monkeypatch) -> None:
    """The check runs a build and can't import the package: it spells the
    settings and the folder out, for a shim whose home folder it chose."""
    check = _check_script()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("AUTOGPT_SHIM_FALLBACK_DIR")

    assert check.shim_driver_folders(tmp_path) == driver.driver_state_settings()
    assert tuple(check.shim_driver_folders(tmp_path)) == driver.DRIVER_STATE_SETTINGS
    assert check.SHIM_DRIVER_FOLDER == driver.DRIVER_STATE_FOLDER


def test_the_check_sees_what_the_driver_did_to_a_persons_own(tmp_path) -> None:
    """What cua-driver 0.38 did in the person's folders when the shim ran
    its `doctor` with an older install's folder beside the newer one: a
    lock file made in the newer, the older one's marker moved into it. And
    what it may still do there: read."""
    check = _check_script()
    theirs, older = check.a_persons_own_driver(tmp_path, older=True)
    before = check.kept([theirs, older])

    (theirs / "config.json").read_bytes()
    list(theirs.iterdir())

    assert check.what_changed(before, check.kept([theirs, older])) == []

    (theirs / ".telemetry_identity.lock").touch()
    (older / ".installation_recorded").rename(theirs / ".installation_recorded")

    changed = check.what_changed(before, check.kept([theirs, older]))
    assert [line.removeprefix(tmp_path.as_posix() + "/") for line in changed] == [
        ".cua-driver changed in its time",
        ".cua-driver-rs changed in its time",
        ".cua-driver-rs/.installation_recorded is gone",
        ".cua-driver/.installation_recorded was made",
        ".cua-driver/.telemetry_identity.lock was made",
    ]


def test_the_check_sees_a_file_written_again_and_a_folder_removed(tmp_path) -> None:
    check = _check_script()
    [theirs] = check.a_persons_own_driver(tmp_path, older=False)
    before = check.kept([theirs])
    same = (theirs / "config.json").read_bytes()

    (theirs / "config.json").write_bytes(same)

    assert check.what_changed(before, check.kept([theirs])) == [
        f"{theirs.as_posix()}/config.json changed in its time"
    ]

    shutil.rmtree(theirs)

    assert f"{theirs.as_posix()} is gone" in check.what_changed(before, check.kept([theirs]))


def test_the_check_sees_an_older_drivers_updater_removed(tmp_path) -> None:
    """On macOS cua-driver's own `doctor` deletes the updater an older
    cua-driver left among the person's LaunchAgents. The check lays one out
    there, and would see it go."""
    check = _check_script()
    agents = check.an_older_drivers_updater(tmp_path)
    updater = tmp_path / check.THEIR_OLDER_UPDATER
    before = check.kept([agents])

    updater.read_bytes()

    assert agents == updater.parent
    assert check.what_changed(before, check.kept([agents])) == []
    # Named for cua, and spared as theirs: not something the driver made.
    assert check.of_cua_outside(tmp_path, [agents]) == []

    updater.unlink()

    assert f"{updater.as_posix()} is gone" in check.what_changed(before, check.kept([agents]))


def test_the_check_finds_a_folder_the_driver_made_for_itself(tmp_path) -> None:
    """Given no folders, cua-driver makes its own under the home folder,
    by other names on each OS."""
    check = _check_script()
    theirs = check.a_persons_own_driver(tmp_path, older=True)
    (tmp_path / check.SHIM_FOLDER / check.SHIM_DRIVER_FOLDER / "browser-profiles").mkdir(
        parents=True
    )

    assert check.of_cua_outside(tmp_path, theirs) == []

    (tmp_path / "AppData" / "Local" / "CuaDriver" / "BrowserProfiles").mkdir(parents=True)
    (tmp_path / ".local" / "state" / "cua-driver").mkdir(parents=True)

    assert check.of_cua_outside(tmp_path, theirs) == [
        ".local/state/cua-driver",
        "AppData/Local/CuaDriver",
    ]


# ── Nothing else starts a Python ─────────────────────────────────────────────


def test_only_packaged_starts_a_process_with_the_interpreter() -> None:
    """A new `sys.executable -m ...` or `sys.executable -c ...` runs on a
    Python and fails only in the standalone download, where a person finds
    it. The modules that name `sys.executable` are these, each for a reason
    that holds when it is the shim itself; a new one asks
    `packaged.shim_command` or `packaged.script_command`."""
    package = Path(packaged.__file__).parent
    naming_it = {
        path.relative_to(package).as_posix()
        for path in package.rglob("*.py")
        if "sys.executable" in path.read_text(encoding="utf-8")
    }

    assert naming_it == {
        # The commands themselves.
        "packaged.py",
        # The console script beside the interpreter, and the packaged shim's
        # own path, for the autostart entry.
        "install.py",
        # Whether there is a program to start at all.
        "audit.py",
    }
    for name in ("install.py", "audit.py"):
        text = (package / name).read_text(encoding="utf-8")
        passed = re.findall(r"""["']-[mcI]["']""", text)
        assert not passed, f"{name} passes {passed} to a program it starts"


def test_another_build_is_another_program_and_the_same_build_is_the_same(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a Mac's app keeps of macOS's answers is for one program as
    macOS tells programs apart while the app is not signed with an
    identity that stays: by what its signature seals, which is the program
    itself, the app's Info.plist and the seal over its other files."""
    contents = tmp_path / "AutoGPT.app" / "Contents"
    (contents / "MacOS").mkdir(parents=True)
    (contents / "_CodeSignature").mkdir()
    main = contents / "MacOS" / "AutoGPT"
    parts = (main, contents / "Info.plist", contents / "_CodeSignature" / "CodeResources")
    for part in parts:
        part.write_bytes(b"as built: " + part.name.encode())
    monkeypatch.setattr(sys, "executable", str(main))

    first = packaged.sealed_program()

    assert packaged.sealed_program() == first and re.fullmatch(r"[0-9a-f]{64}", first)
    names = {first}
    for part in parts:
        part.write_bytes(b"as built next: " + part.name.encode())
        names.add(packaged.sealed_program())
    assert len(names) == 4, "a change to any of the three is another program"
    # A program that is no app (a run from source) has a name all the same.
    monkeypatch.setattr(sys, "executable", str(tmp_path / "bin" / "python"))
    assert re.fullmatch(r"[0-9a-f]{64}", packaged.sealed_program())
