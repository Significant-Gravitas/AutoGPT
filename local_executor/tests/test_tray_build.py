"""The tray program in the standalone download: a second, windowed
program in the Windows build's folder, and none in the others' folders. The
build's description, the script that makes it and the script that proves
it are held to one name and to what the tray program really shows. (The
Mac's app, which is made beside the folder, is in test_tray_macos.py.)"""

from __future__ import annotations

import importlib
import re
import struct
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType

import pytest

from autogpt_local_executor import install, local_state, packaged
from autogpt_local_executor.config import ShimConfig
from autogpt_local_executor.local_state import STOPPED, State
from autogpt_local_executor.tray import windows
from autogpt_local_executor.tray.model import Facts, Icon, view

ROOT = Path(__file__).resolve().parent.parent
STANDALONE = ROOT / "packaging" / "standalone"
SPEC = (STANDALONE / "autogpt-shim.spec").read_text(encoding="utf-8")


@pytest.fixture
def scripts(monkeypatch: pytest.MonkeyPatch) -> dict[str, ModuleType]:
    """The build script and the check script, imported as they import each
    other: from their own folder."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return {
        name: importlib.import_module(name) for name in ("build_standalone", "check_standalone")
    }


def test_the_tray_program_has_one_name_everywhere(scripts: dict[str, ModuleType]) -> None:
    assert scripts["build_standalone"].TRAY == packaged.TRAY_NAME
    assert f'name="{packaged.TRAY_NAME}"' in SPEC
    entry = (STANDALONE / "tray_entry.py").read_text(encoding="utf-8")
    assert "from autogpt_local_executor.tray.app import main" in entry


def test_only_the_windows_build_holds_the_tray_program(scripts: dict[str, ModuleType]) -> None:
    build = scripts["build_standalone"]

    assert {target for target in build.TARGETS if build.has_tray(target)} == {"windows-x86_64"}
    # In the build's description it is made for Windows alone, after the
    # shim, from the same description of what a program is made of.
    made = SPEC[SPEC.index("if ON_WINDOWS:\n    tray = analysed(") :]
    assert 'analysed("tray_entry.py")' in made and 'analysis = analysed("entry.py")' in SPEC
    assert f'name="{packaged.TRAY_NAME}"' in made
    assert f'name="{packaged.TRAY_NAME}"' not in SPEC[: len(SPEC) - len(made)]


def test_the_tray_program_is_windowed_and_the_shim_a_console_program() -> None:
    """A windowed program gets no console from Windows, however it is
    started: the reason there are two files."""
    programs = re.findall(r'name="([\w-]+)",.*?console=(True|False)', SPEC, re.DOTALL)

    assert programs == [
        ("autogpt-shim", "True"),
        (packaged.TRAY_NAME, "False"),
        # The Mac app's own program, which is no part of the folder.
        (packaged.MAC_APP_PROGRAM, "False"),
    ]
    assert "COLLECT(  # noqa: F821\n    *programs,\n    *files," in SPEC, "one folder for both"


def test_the_check_reads_which_kind_of_program_a_file_is(
    scripts: dict[str, ModuleType], tmp_path: Path
) -> None:
    check = scripts["check_standalone"]
    for kind in (check.WINDOWED, check.CONSOLE):
        # An MZ header that says where the PE header is, then that header.
        optional = bytearray(240)
        struct.pack_into("<H", optional, 68, kind)
        program = bytearray(0x80)
        program[:2] = b"MZ"
        struct.pack_into("<I", program, 0x3C, 0x80)
        file = tmp_path / f"{kind}.exe"
        file.write_bytes(bytes(program) + b"PE\0\0" + bytes(20) + bytes(optional))

        assert check.subsystem(file) == kind
    assert (check.WINDOWED, check.CONSOLE) == (2, 3)


def test_the_check_expects_what_the_tray_program_shows_when_signed_out(
    scripts: dict[str, ModuleType],
) -> None:
    check = scripts["check_standalone"]
    last_word = State(
        phase=STOPPED,
        since=0.0,
        why="signed_out",
        signed_in=None,
        computer_use=False,
        busy=False,
        last_work_at=None,
        pid=1,
        written_at=0.0,
        live=False,
    )
    shown = view(
        Facts(
            state=last_word,
            now=1.0,
            keeping=False,
            paused=False,
            signed_in=False,
            computer_use=False,
            start_at_login=False,
        )
    )

    assert check.SIGNED_OUT_MENU == [entry.label for entry in shown.menu if entry.label]
    assert shown.icon is Icon.DISCONNECTED
    assert shown.tooltip == "AutoGPT\nNot signed in."
    assert f"This computer: {local_state.describe(last_word)}" == "This computer: Not signed in."


def test_the_check_starts_the_tray_program_where_it_reaches_nothing_of_the_persons(
    scripts: dict[str, ModuleType],
) -> None:
    check = scripts["check_standalone"]
    source = (ROOT / "scripts" / "check_standalone.py").read_text(encoding="utf-8")

    # A platform's address the shim takes, and one nothing answers at.
    assert ShimConfig(platform_url=check.NO_PLATFORM).platform_url == check.NO_PLATFORM
    # Keyring's backend that keeps nothing, which the build has to hold.
    assert 'PYTHON_KEYRING_BACKEND="keyring.backends.null.Keyring"' in source
    assert '"keyring.backends.null"' in SPEC
    # A folder of the shim's own in the scratch folder, and a home there.
    assert 'AUTOGPT_SHIM_FALLBACK_DIR=str(scratch / "own")' in source


def test_the_check_leaves_the_accounts_own_autostart_alone(
    scripts: dict[str, ModuleType],
) -> None:
    """No home folder of the check's keeps the tray program from Task
    Scheduler or the registry. Run where the shim's task is registered, it
    ended and deleted a developer's real one. The check looks for the task
    by the name the shim gives it, starts no tray program where it finds
    one, and holds the start-at-login entry to what it was."""
    check = scripts["check_standalone"]
    source = (ROOT / "scripts" / "check_standalone.py").read_text(encoding="utf-8")

    assert check.AUTOSTART_TASK == install.TASKSCHED_TASK_NAME
    assert (check.RUN_KEY, check.RUN_ENTRY) == (windows.RUN_KEY, windows.RUN_NAME)
    looked = source.index('run(["schtasks", "/Query", "/TN", AUTOSTART_TASK]')
    started = source.index("with ConsoleWatch(before) as watch:")
    assert looked < source.index("if task.returncode == 0:\n        return") < started
    assert "starts_at_login() == at_login" in source[started:]


def test_the_check_sees_a_console_that_showed_only_for_a_moment(
    scripts: dict[str, ModuleType],
) -> None:
    """The check looked for console windows while it waited for the tray
    program to start, and once more at the end. One that `status`, a second
    start or `--quit` showed in between was gone again by then, and the
    check passed. It is watched for the whole time, from a thread."""
    check = scripts["check_standalone"]
    looks = 0

    def look() -> dict[int, str]:
        nonlocal looks
        looks += 1
        # One that was there before, and one there for two looks only.
        showing = {7: "ConsoleWindowClass"} if looks in (3, 4) else {}
        return {1: "CASCADIA_HOSTING_WINDOW_CLASS", **showing}

    with check.ConsoleWatch({1}, look=look, every=0.001) as watch:
        # The check itself is waiting for a program to end meanwhile.
        give_up = time.monotonic() + 30
        while looks < 8:
            assert time.monotonic() < give_up, "the watch never looked"
            time.sleep(0.001)

    assert watch.appeared == {7: "ConsoleWindowClass"} and watch.failed is None


def test_a_watch_that_couldnt_look_for_consoles_says_so(scripts: dict[str, ModuleType]) -> None:
    """Seeing none proves nothing then, and the check must not pass on it."""
    check = scripts["check_standalone"]

    def look() -> dict[int, str]:
        raise OSError("no desktop to look at")

    with check.ConsoleWatch(set(), look=look, every=0.001) as watch:
        pass

    assert isinstance(watch.failed, OSError) and watch.appeared == {}


@pytest.mark.skipif(sys.platform != "win32", reason="calls into Windows")
def test_windows_that_couldnt_be_listed_are_an_error_and_not_none(
    scripts: dict[str, ModuleType],
) -> None:
    """`EnumWindows` says it failed by what it returns, and raises nothing:
    the list came back empty, and the watch took that for no console."""
    check = scripts["check_standalone"]

    class NoList:
        def EnumWindows(self, *_arguments: object) -> int:
            return 0

    with pytest.raises(OSError):
        check.console_windows(NoList())
    # And the real call lists them, with or without a console among them.
    assert isinstance(check.console_windows(), dict)


def test_the_check_takes_no_answer_about_what_still_runs_for_none(
    scripts: dict[str, ModuleType], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A query Windows refused printed nothing, and nothing printed read as
    "no program of the build is left running"."""
    check = scripts["check_standalone"]
    source = (ROOT / "scripts" / "check_standalone.py").read_text(encoding="utf-8")
    answers = iter(
        [
            subprocess.CompletedProcess([], 1, "", "Access denied"),
            subprocess.CompletedProcess([], 0, "", ""),
            subprocess.CompletedProcess([], 0, "autogpt-tray.exe 8\n\nautogpt-shim.exe 4\n", ""),
        ]
    )
    monkeypatch.setattr(check, "run", lambda *_command, **_options: next(answers))

    assert check.running_from(tmp_path, env={}) is None
    assert check.running_from(tmp_path, env={}) == []
    assert check.running_from(tmp_path, env={}) == ["autogpt-shim.exe 4", "autogpt-tray.exe 8"]
    # And the check holds to an answer that says none.
    assert "return left == []" in source and "expect(\n        left == []," in source
