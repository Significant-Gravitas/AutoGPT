"""Tests for `autogpt-shim install / uninstall / status`.

Covers:
- Per-OS template rendering shape (no env-leak, all placeholders bound).
- install_autostart writes to the right per-OS target (under tmp_path).
- uninstall_autostart removes the rendered file (idempotent).
- status_for returns the right shape when present vs. absent.
- Each per-OS branch is exercised by mocking platform.system().
"""

from __future__ import annotations

import os
import plistlib
import shlex
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import pytest

from autogpt_local_executor import install as install_mod

# Before tests/conftest.py puts a stand-in in its place for every test.
_REAL_RUN_COMMAND = install_mod.run_command

# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture
def ctx() -> install_mod.AutostartContext:
    return install_mod.AutostartContext(
        shim_command=("/opt/bin/autogpt-shim",),
        config_path="/opt/etc/autogpt-local-executor/config.toml",
        stdout_log="/opt/var/log/autogpt-local-executor/shim.out.log",
        stderr_log="/opt/var/log/autogpt-local-executor/shim.err.log",
        # Only the Windows task names an account.
        user_id="S-1-5-21-1004336348-1177238915-682003330-1001",
    )


# ── Template rendering ───────────────────────────────────────────────────────


def test_render_macos_plist_has_all_placeholders_filled(
    ctx: install_mod.AutostartContext,
) -> None:
    out = install_mod.render_template("launchd.plist.template", ctx)
    # Every placeholder is gone.
    assert "{" not in out
    assert "{config_path}" not in out
    assert "{stdout_log}" not in out
    assert "{stderr_log}" not in out
    # Spec keys per CROSS_PLATFORM.md "Autostart" row.
    assert "<key>RunAtLoad</key>" in out
    assert "<key>KeepAlive</key>" in out
    assert "co.agpt.shim" in out
    assert "/opt/bin/autogpt-shim" in out
    assert "/opt/etc/autogpt-local-executor/config.toml" in out
    # KeepAlive restarts any non-zero exit; the marker lets `start` exit 0
    # after an authentication failure so launchd stops retrying it.
    environment = plistlib.loads(out.encode("utf-8"))["EnvironmentVariables"]
    assert environment["AUTOGPT_SHIM_SUPERVISOR"] == "launchd"


def test_render_systemd_unit_has_all_placeholders_filled(
    ctx: install_mod.AutostartContext,
) -> None:
    out = install_mod.render_template("systemd.service.template", ctx)
    assert "{" not in out
    assert "{config_path}" not in out
    assert (
        "ExecStart=/opt/bin/autogpt-shim --config /opt/etc/autogpt-local-executor/config.toml start"
        in out
    )
    assert "Restart=on-failure" in out
    # Neither an authentication failure (77) nor a configuration or preflight
    # failure (78) fixes itself on a restart; Linux has no TCC relaunch chain.
    assert "RestartPreventExitStatus=77 78" in out
    assert "WantedBy=default.target" in out


def test_render_task_xml_has_all_placeholders_filled(
    ctx: install_mod.AutostartContext,
) -> None:
    out = install_mod.render_template("taskscheduler.xml.template", ctx)
    assert "{" not in out
    assert "{config_path}" not in out
    assert "<LogonTrigger>" in out
    assert "<Command>/opt/bin/autogpt-shim</Command>" in out
    assert (
        "<Arguments>--config /opt/etc/autogpt-local-executor/config.toml start --supervise"
        "</Arguments>" in out
    )


def test_render_no_user_specific_paths_leak(
    ctx: install_mod.AutostartContext,
) -> None:
    """Rendered output should only contain values from the context — never the
    test runner's $HOME or similar."""
    for tpl in (
        "launchd.plist.template",
        "systemd.service.template",
        "taskscheduler.xml.template",
    ):
        out = install_mod.render_template(tpl, ctx)
        home_str = str(Path.home())
        assert home_str not in out, f"{tpl} leaked the runtime $HOME"


# Valid paths that each format must quote: XML markup, spaces, and systemd's
# specifier (%) and variable ($) characters.
_AWKWARD = install_mod.AutostartContext(
    shim_command=("/opt/My Tools/autogpt-shim",),
    config_path="/home/alice/R&D <work>/50% $HOME/config.toml",
    stdout_log="/home/alice/logs & more/100%/out.log",
    stderr_log="/home/alice/logs & more/100%/err.log",
)


def _systemd_argv(exec_start: str) -> list[str]:
    """Undo systemd's specifier, quoting and variable escapes, in its order."""
    return [word.replace("$$", "$") for word in shlex.split(exec_start.replace("%%", "%"))]


def test_plist_keeps_each_argument_and_path_whole() -> None:
    plist = plistlib.loads(install_mod.render_template("launchd.plist.template", _AWKWARD).encode())

    assert plist["ProgramArguments"] == [
        "/opt/My Tools/autogpt-shim",
        "--config",
        _AWKWARD.config_path,
        "start",
    ]
    assert plist["StandardOutPath"] == _AWKWARD.stdout_log
    assert plist["StandardErrorPath"] == _AWKWARD.stderr_log


def test_systemd_unit_marks_the_shim_as_its_service() -> None:
    """The shim takes the desktop's display from the user manager only as
    this service (platform_info.SessionDisplay)."""
    lines = install_mod.render_template("systemd.service.template", _AWKWARD).splitlines()

    assert "Environment=AUTOGPT_SHIM_SUPERVISOR=systemd" in lines


def test_systemd_unit_keeps_each_argument_whole() -> None:
    lines = install_mod.render_template("systemd.service.template", _AWKWARD).splitlines()
    values = dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))

    assert _systemd_argv(values["ExecStart"]) == [
        "/opt/My Tools/autogpt-shim",
        "--config",
        _AWKWARD.config_path,
        "start",
    ]
    assert values["StandardOutput"].replace("%%", "%") == f"append:{_AWKWARD.stdout_log}"
    assert values["StandardError"].replace("%%", "%") == f"append:{_AWKWARD.stderr_log}"


def test_task_xml_is_utf16_as_declared_and_quotes_the_command_line(tmp_path: Path) -> None:
    ctx = install_mod.AutostartContext(
        shim_command=(r"C:\Program Files\Python\python.exe", "-m", "autogpt_local_executor"),
        config_path=r"C:\Users\alice\R&D Files\config.toml",
        stdout_log=r"C:\logs\out.log",
        stderr_log=r"C:\logs\err.log",
        user_id="S-1-5-21-1004336348-1177238915-682003330-1001",
    )
    target = install_mod.write_windows_task_xml(ctx, tmp_path / "task.xml")

    raw = target.read_bytes()
    assert raw.startswith(b"\xff\xfe")
    ns = {"t": "http://schemas.microsoft.com/windows/2004/02/mit/task"}
    exec_action = ET.fromstring(raw).find("t:Actions/t:Exec", ns)
    assert exec_action is not None
    assert exec_action.findtext("t:Command", namespaces=ns) == (
        r'"C:\Program Files\Python\python.exe"'
    )
    assert exec_action.findtext("t:Arguments", namespaces=ns) == (
        r'-m autogpt_local_executor --config "C:\Users\alice\R&D Files\config.toml" start '
        "--supervise"
    )


@pytest.mark.parametrize(
    "arguments",
    [
        ["--config", r"C:\Users\alice\R&D Files\config.toml", "start", "--supervise"],
        ["--platform-url", "https://my-own.example.test", "start"],
        ["a folder\\", 'say "hello"', "", r"ends\\\"with", "plain", "tab\there"],
        [r"C:\path with spaces\ending in a backslash" + "\\"],
        [],
    ],
)
def test_a_windows_command_line_is_split_as_list2cmdline_wrote_it(arguments: list[str]) -> None:
    assert install_mod.split_command_line(subprocess.list2cmdline(arguments)) == arguments


def _task_scheduler(answer: install_mod.CommandResult) -> tuple[list[list[str]], object]:
    """Stands in for schtasks: what it was asked, and one answer to give."""
    asked: list[list[str]] = []

    def run(argv, _timeout):
        asked.append(list(argv))
        return answer

    return asked, run


def test_what_the_registered_task_starts_the_shim_with_is_read_from_the_task(
    tmp_path: Path,
) -> None:
    """Which AutoGPT a service connects this computer to is in the options
    it starts the shim with: the tray program reads them before it takes a
    service's place. From the task that is registered, which the next login
    starts. Read from the copy of its XML beside the shim, a task whose copy
    was gone was no service at all, and the tray program removed one that
    was registered for another address."""
    ctx = install_mod.AutostartContext(
        shim_command=(r"C:\Program Files\AutoGPT\autogpt-shim.exe",),
        config_path=r"C:\Users\alice\R&D Files\config.toml",
        stdout_log=r"C:\logs\out.log",
        stderr_log=r"C:\logs\err.log",
        global_args=("--platform-url", "https://my-own.example.test/?a=1&b=<2>"),
        user_id="S-1-5-21-1004336348-1177238915-682003330-1001",
    )
    registered = install_mod.render_template("taskscheduler.xml.template", ctx)
    asked, run = _task_scheduler(install_mod.CommandResult(0, registered))
    # No copy of the XML is under the shim's folder: `home` holds nothing.
    assert not install_mod.windows_task_xml_path(tmp_path).exists()

    assert install_mod.autostart_arguments(home=tmp_path, platform_name="windows", run=run) == [
        "--config",
        r"C:\Users\alice\R&D Files\config.toml",
        "--platform-url",
        "https://my-own.example.test/?a=1&b=<2>",
        "start",
        "--supervise",
    ]
    assert asked == [["schtasks", "/Query", "/TN", install_mod.TASKSCHED_TASK_NAME, "/XML"]]


@pytest.mark.parametrize(
    "quote", ['"', "&quot;", "&#34;", "&#x22;"], ids=["as itself", "by name", "by number", "in hex"]
)
def test_a_quote_in_the_registered_tasks_command_is_read_however_it_is_written(
    tmp_path: Path, quote: str
) -> None:
    """Windows writes the task out its own way. With a quote written as
    `&quot;`, a config path with a space in it came back as pieces, and its
    address could not be worked out."""
    exported = (
        "<Task><Actions><Exec><Command>shim.exe</Command>"
        f"<Arguments>--config {quote}C:\\Users\\A Person\\R&amp;D\\config.toml{quote} "
        "start --supervise</Arguments></Exec></Actions></Task>"
    )
    _asked, run = _task_scheduler(install_mod.CommandResult(0, exported))

    assert install_mod.autostart_arguments(home=tmp_path, platform_name="windows", run=run) == [
        "--config",
        r"C:\Users\A Person\R&D\config.toml",
        "start",
        "--supervise",
    ]


def test_no_registered_task_is_no_service_and_one_that_cant_be_read_is_said(
    tmp_path: Path,
) -> None:
    read = install_mod.autostart_arguments
    # schtasks exits 1 for a task that isn't there (in the system's language).
    _asked, none = _task_scheduler(install_mod.CommandResult(1, "ERROR: cannot find the file."))
    assert read(home=tmp_path, platform_name="windows", run=none) is None
    # A copy of the XML left under the shim's folder is not a service.
    left = install_mod.windows_task_xml_path(tmp_path)
    left.parent.mkdir(parents=True)
    left.write_bytes("<Task><Arguments>start</Arguments></Task>".encode("utf-16"))
    assert read(home=tmp_path, platform_name="windows", run=none) is None

    _asked, another_shape = _task_scheduler(install_mod.CommandResult(0, "<Task/>"))
    with pytest.raises(ValueError):
        read(home=tmp_path, platform_name="windows", run=another_shape)
    _asked, not_asked = _task_scheduler(
        install_mod.CommandResult(None, failure="`schtasks` was not found on PATH")
    )
    with pytest.raises(ValueError):
        read(home=tmp_path, platform_name="windows", run=not_asked)


# Words that each entry has to quote its own way: a space, a percent sign
# and a dollar (systemd fills both in), both kinds of quote, a backslash, an
# ampersand and angle brackets (a property list is XML), and another alphabet.
_AWKWARD_OPTIONS = (
    "--config",
    '/home/a b/50% of $HOME/it\'s "here"/back\\slash/<&>/é.toml',
    "--platform-url",
    "https://autogpt.example",
)


def _an_entry_with(
    tmp_path: Path,
    platform: str,
    *start_args: str,
    program: tuple[str, ...] = ("/opt/autogpt-shim",),
) -> Path:
    context = install_mod.AutostartContext(
        shim_command=program,
        config_path=None,
        stdout_log=str(tmp_path / "out.log"),
        stderr_log=str(tmp_path / "err.log"),
        global_args=_AWKWARD_OPTIONS,
        start_args=start_args,
    )
    target = install_mod.target_path_for(platform, tmp_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    write = (
        install_mod.write_macos_launchagent
        if platform == "darwin"
        else install_mod.write_linux_systemd_unit
    )
    return write(context, target)


@pytest.mark.parametrize("platform", ["linux", "wsl2", "darwin"])
@pytest.mark.parametrize(
    "program", [("/opt/autogpt-shim",), ("/usr/bin/python3", "-m", "autogpt_local_executor")]
)
def test_the_command_of_a_unit_and_of_a_launchagent_is_read_back_as_it_was_written(
    tmp_path: Path, platform: str, program: tuple[str, ...]
) -> None:
    """What the next login starts, after the program itself, each word as
    `install` was given it: the options that say which AutoGPT, and after
    `start` the ones that turn commands or computer use off."""
    assert install_mod.autostart_arguments(home=tmp_path, platform_name=platform) is None
    _an_entry_with(tmp_path, platform, "--disable-shell", "--enable-computer-use", program=program)

    assert install_mod.autostart_arguments(home=tmp_path, platform_name=platform) == [
        *_AWKWARD_OPTIONS,
        "start",
        "--disable-shell",
        "--enable-computer-use",
    ]


# Characters Python's str.splitlines() ends a line at that are no line end
# to systemd, to launchd, or to `install`, which refuses only what is below
# a space, and DEL (render_template): a next-line, a line separator and a
# paragraph separator. A folder may have one in its name.
_NO_LINE_END_TO_THE_WRITER = {"U+0085": "\x85", "U+2028": "\u2028", "U+2029": "\u2029"}


@pytest.mark.parametrize("platform", ["linux", "wsl2", "darwin"])
@pytest.mark.parametrize(
    "character", list(_NO_LINE_END_TO_THE_WRITER.values()), ids=list(_NO_LINE_END_TO_THE_WRITER)
)
def test_a_path_that_holds_what_only_python_takes_for_a_line_end_is_read_back_whole(
    tmp_path: Path, platform: str, character: str
) -> None:
    """Written and read. `install` writes such a path into the entry, in
    quotes, on the one line the command has. Read back with a line ended
    wherever Python ends one, the command was cut in two inside the path,
    and `connect` could not read the entry it had written itself."""
    config = f"/home/alex/my{character}folder/config.toml"
    root = f"/home/alex/my{character}folder"
    context = install_mod.AutostartContext(
        shim_command=("/opt/autogpt-shim",),
        config_path=config,
        stdout_log=str(tmp_path / "out.log"),
        stderr_log=str(tmp_path / "err.log"),
        global_args=("--allowed-root", root),
        start_args=("--disable-shell",),
    )
    target = install_mod.target_path_for(platform, tmp_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    write = (
        install_mod.write_macos_launchagent
        if platform == "darwin"
        else install_mod.write_linux_systemd_unit
    )
    write(context, target)
    # The character is in the file as it was given, on the command's line.
    assert character.encode("utf-8") in target.read_bytes()

    assert install_mod.autostart_arguments(home=tmp_path, platform_name=platform) == [
        "--config",
        config,
        "--allowed-root",
        root,
        "start",
        "--disable-shell",
    ]


def test_a_unit_saved_with_an_editors_line_ends_is_read_as_systemd_reads_it(
    tmp_path: Path,
) -> None:
    """A carriage return before a line's end is no part of the command to
    systemd, which drops it with the rest of a line's trailing space."""
    unit = _an_entry_with(tmp_path, "linux", "--disable-shell")
    unit.write_bytes(_with_line_ends(unit, b"\r\n"))

    assert unit.read_bytes().count(b"\r\n") == unit.read_bytes().count(b"\n") > 3
    assert b"\r\r" not in unit.read_bytes()
    assert install_mod.autostart_arguments(home=tmp_path, platform_name="linux") == [
        *_AWKWARD_OPTIONS,
        "start",
        "--disable-shell",
    ]


def _with_line_ends(entry: Path, line_end: bytes) -> bytes:
    """What an entry's file holds, with each of its lines ended by
    `line_end`. The same bytes on every system: `install` writes the file
    as text, so on Windows its lines end with a carriage return and a line
    feed already, and a line feed put in the place of each line feed there
    would leave two carriage returns before it."""
    as_written = entry.read_bytes()
    assert b"\r" not in as_written.replace(b"\r\n", b"\n")
    return as_written.replace(b"\r\n", b"\n").replace(b"\n", line_end)


@pytest.mark.parametrize(
    "line_end",
    [b"\r\r\n", b"\x0c\n", b"\x1b[2J\n"],
    ids=["two carriage returns", "a form feed", "an escape sequence"],
)
def test_a_control_character_in_a_units_command_is_said_as_that(
    tmp_path: Path, line_end: bytes
) -> None:
    """A unit whose line ends were put on twice has two carriage returns
    before each line feed. The reader drops one, as systemd's own line end,
    and does not guess at the other: but said as "a word that `install`
    would not write: --disable-shell", with the character nobody sees at
    its end, the reason reads as a word `install` does write."""
    unit = _an_entry_with(tmp_path, "linux", "--disable-shell")
    unit.write_bytes(_with_line_ends(unit, line_end))

    with pytest.raises(ValueError) as not_read:
        install_mod.autostart_arguments(home=tmp_path, platform_name="linux")

    assert str(not_read.value) == (
        f"{unit} is not as `autogpt-shim install` writes it: its ExecStart has a control "
        "character that `install` would not write (one that can't be seen, such as a carriage "
        "return)"
    )
    # Nothing of the line is in the reason: no word that reads as one
    # `install` writes, and no character a terminal would act on.
    assert not install_mod._CONTROL_CHARACTER.search(str(not_read.value))


def test_a_control_character_inside_a_units_quotes_is_no_part_of_a_path(tmp_path: Path) -> None:
    """In quotes it was read as part of the word: a config file's name
    with an escape sequence in it, which `connect` then prints."""
    unit = install_mod.linux_systemd_unit_path(tmp_path)
    unit.parent.mkdir(parents=True)
    unit.write_bytes(
        b'[Service]\nExecStart=/opt/autogpt-shim "--config" "/home/a\x1b[2Jb/c.toml" start\n'
    )

    with pytest.raises(ValueError, match="a control character that `install` would not write"):
        install_mod.autostart_arguments(home=tmp_path, platform_name="linux")

    # A tab between two words is one systemd takes there, and is read as before.
    unit.write_bytes(b"[Service]\nExecStart=/opt/autogpt-shim\tstart\t--disable-shell\n")
    assert install_mod.autostart_arguments(home=tmp_path, platform_name="linux") == [
        "start",
        "--disable-shell",
    ]


@pytest.mark.parametrize(
    ("exec_start", "why"),
    [
        ("ExecStart=/bin/sh -c 'exec autogpt-shim start'", "a word that `install` would not write"),
        ('ExecStart=/opt/autogpt-shim "--config" "/home/%h/c.toml" start', "a % that systemd"),
        ('ExecStart=/opt/autogpt-shim "$OPTIONS" start', "a $ that systemd"),
        ('ExecStart=/opt/autogpt-shim "--allowed-root" "/a\\tb" start', "an escape"),
        ('ExecStart=/opt/autogpt-shim "start', "a quote that is not closed"),
        ('ExecStart=/opt/autogpt-shim "st"art', "goes on after its quote"),
        ("ExecStart=/opt/autogpt-shim \\\n  start", "goes on in the next line"),
        ("ExecStart=/opt/autogpt-shim start\nExecStart=/opt/autogpt-shim status", "2 ExecStart"),
        ("Description=no command at all", "0 ExecStart"),
    ],
)
def test_a_unit_this_program_did_not_write_is_not_guessed_at(
    tmp_path: Path, exec_start: str, why: str
) -> None:
    """systemd takes more than `install` writes: single quotes, escapes,
    specifiers and variables it fills in, a line that goes on. A command
    read without them would be another command than the one systemd runs,
    so such a unit can't be read, which is neither "no service" nor "a
    service with no options"."""
    unit = install_mod.linux_systemd_unit_path(tmp_path)
    unit.parent.mkdir(parents=True)
    unit.write_text(f"[Service]\n{exec_start}\n", encoding="utf-8")

    with pytest.raises(ValueError) as not_read:
        install_mod.autostart_arguments(home=tmp_path, platform_name="linux")

    assert str(not_read.value).startswith(f"{unit} is not as `autogpt-shim install` writes it: ")
    assert why in str(not_read.value)


@pytest.mark.parametrize(
    ("held", "why"),
    [
        (b"not a property list", "it is not a property list"),
        (b"<plist><array><string>start</string></array></plist>", "no ProgramArguments"),
        (
            b"<plist><dict><key>ProgramArguments</key><string>start</string></dict></plist>",
            "no ProgramArguments",
        ),
        (b"<plist><dict><key>ProgramArguments</key><array/></dict></plist>", "names no command"),
    ],
)
def test_a_launchagent_this_program_did_not_write_is_not_guessed_at(
    tmp_path: Path, held: bytes, why: str
) -> None:
    entry = install_mod.macos_launchagent_path(tmp_path)
    entry.parent.mkdir(parents=True)
    entry.write_bytes(held)

    with pytest.raises(ValueError) as not_read:
        install_mod.autostart_arguments(home=tmp_path, platform_name="darwin")

    assert why in str(not_read.value)


def test_an_entry_that_is_there_and_cannot_be_opened_is_not_no_service(tmp_path: Path) -> None:
    unit = install_mod.linux_systemd_unit_path(tmp_path)
    unit.mkdir(parents=True)

    with pytest.raises(ValueError) as not_read:
        install_mod.autostart_arguments(home=tmp_path, platform_name="linux")

    assert str(not_read.value).startswith(f"{unit} can't be opened (")


@pytest.mark.skipif(sys.platform != "win32", reason="asks the real Task Scheduler")
def test_the_real_task_scheduler_is_asked_and_answers() -> None:
    """Read-only: with no task registered (a test job's account) there is
    no service; where a developer has one, its options are a list."""
    answer = install_mod.autostart_arguments(run=_REAL_RUN_COMMAND)

    assert answer is None or isinstance(answer, list)


def test_an_allowed_root_given_to_install_stays_one_argument_in_each_template(
    tmp_path: Path,
) -> None:
    """`install` passes the service the global options `start` needs too
    (_service_global_args), `--allowed-root` among them, and each template
    quotes them its own way: a folder with a space or a `%` in its name must
    come back whole from each."""
    root = "/home/alice/My Docs/100% done"
    ctx = install_mod.AutostartContext(
        shim_command=("/opt/bin/autogpt-shim",),
        config_path=None,
        stdout_log="/tmp/out.log",
        stderr_log="/tmp/err.log",
        global_args=("--allowed-root", root),
        user_id="S-1-5-21-1004336348-1177238915-682003330-1001",
    )
    argv = ["/opt/bin/autogpt-shim", "--allowed-root", root, "start"]

    plist = plistlib.loads(install_mod.render_template("launchd.plist.template", ctx).encode())
    assert plist["ProgramArguments"] == argv

    lines = install_mod.render_template("systemd.service.template", ctx).splitlines()
    [exec_start] = [
        line.removeprefix("ExecStart=") for line in lines if line.startswith("ExecStart=")
    ]
    assert _systemd_argv(exec_start) == argv

    raw = install_mod.write_windows_task_xml(ctx, tmp_path / "task.xml").read_bytes()
    ns = {"t": "http://schemas.microsoft.com/windows/2004/02/mit/task"}
    exec_action = ET.fromstring(raw).find("t:Actions/t:Exec", ns)
    assert exec_action is not None
    # As Windows splits a command line: the quoted folder is one argument.
    assert exec_action.findtext("t:Arguments", namespaces=ns) == (
        '--allowed-root "/home/alice/My Docs/100% done" start --supervise'
    )


def test_a_path_with_a_control_character_is_refused() -> None:
    ctx = install_mod.AutostartContext(
        shim_command=("/opt/bin/autogpt-shim",),
        config_path="/home/alice/evil\nExecStartPre=/bin/true",
        stdout_log="/tmp/out.log",
        stderr_log="/tmp/err.log",
    )

    with pytest.raises(ValueError, match="control character"):
        install_mod.render_template("systemd.service.template", ctx)


# ── Locating the shim ────────────────────────────────────────────────────────


def _which_without_path(found_on_path: str | None):
    real_which = shutil.which

    def which(name, mode=None, path=None):
        if path is None:
            return found_on_path
        return real_which(name, path=path)

    return which


def test_the_console_script_on_path_is_preferred(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Absolute on every OS: "/usr/bin/..." gains a drive letter on Windows.
    script = str(tmp_path / "bin" / "autogpt-shim")
    monkeypatch.setattr(install_mod.shutil, "which", _which_without_path(script))

    assert install_mod.resolve_shim_command() == (script,)


def test_the_console_script_beside_the_interpreter_is_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pipx or venv install run by absolute path has its script beside python."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / ("autogpt-shim.exe" if sys.platform == "win32" else "autogpt-shim")
    script.write_text("", encoding="utf-8")
    script.chmod(0o755)
    monkeypatch.setattr(install_mod.sys, "executable", str(bin_dir / "python"))
    monkeypatch.setattr(install_mod.shutil, "which", _which_without_path(None))

    # Windows' which() spells the extension from PATHEXT (".EXE").
    [found] = install_mod.resolve_shim_command()
    assert os.path.normcase(found) == os.path.normcase(str(script))


def test_the_python_fallback_starts_the_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(install_mod.shutil, "which", lambda *a, **k: None)

    command = install_mod.resolve_shim_command()
    result = subprocess.run(
        [*command, "--help"], capture_output=True, text=True, timeout=120, check=False
    )

    assert command == (sys.executable, "-m", "autogpt_local_executor")
    assert result.returncode == 0
    assert "usage:" in result.stdout


# ── Per-OS target path resolution ────────────────────────────────────────────


def test_target_path_macos(tmp_path: Path) -> None:
    p = install_mod.target_path_for("darwin", home=tmp_path)
    assert p == tmp_path / "Library" / "LaunchAgents" / "co.agpt.shim.plist"


def test_target_path_linux(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    p = install_mod.target_path_for("linux", home=tmp_path)
    assert p == tmp_path / ".config" / "systemd" / "user" / "autogpt-shim.service"


def test_target_path_linux_respects_xdg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    xdg = tmp_path / "xdg-config"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    p = install_mod.target_path_for("linux", home=tmp_path)
    assert p == xdg / "systemd" / "user" / "autogpt-shim.service"


def test_target_path_wsl2_matches_linux(tmp_path: Path) -> None:
    assert install_mod.target_path_for("wsl2", home=tmp_path) == (
        install_mod.target_path_for("linux", home=tmp_path)
    )


def test_target_path_windows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    localappdata = tmp_path / "LocalAppData"
    monkeypatch.setenv("LOCALAPPDATA", str(localappdata))
    p = install_mod.target_path_for("windows", home=tmp_path)
    assert p == localappdata / "autogpt-local-executor" / "autogpt-shim.xml"


def test_target_path_unsupported() -> None:
    with pytest.raises(ValueError):
        install_mod.target_path_for("freebsd")


# ── install_autostart writes the right file per OS ───────────────────────────


def _patch_platform(name: str):
    """Drive `_current_platform_for_install()` via platform.system()."""
    mapping = {"darwin": "Darwin", "linux": "Linux", "windows": "Windows", "wsl2": "Linux"}
    return patch("platform.system", return_value=mapping[name])


def test_install_macos_writes_plist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(install_mod, "default_stdout_log", lambda: tmp_path / "out.log")
    monkeypatch.setattr(install_mod, "default_stderr_log", lambda: tmp_path / "err.log")
    monkeypatch.setattr(
        install_mod, "resolve_shim_command", lambda: ("/usr/local/bin/autogpt-shim",)
    )
    monkeypatch.setattr(install_mod, "_user_id", lambda: 501)
    with _patch_platform("darwin"):
        status = install_mod.install_autostart(
            config_path=tmp_path / "cfg.toml",
            home=tmp_path,
            run=_nothing_loaded,
        )
    expected = tmp_path / "Library" / "LaunchAgents" / "co.agpt.shim.plist"
    assert status.target_path == expected
    assert expected.is_file()
    content = expected.read_text(encoding="utf-8")
    assert "co.agpt.shim" in content
    assert "<key>RunAtLoad</key>" in content
    assert "<key>KeepAlive</key>" in content
    assert str(tmp_path / "cfg.toml") in content


def test_install_linux_writes_systemd_unit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setattr(install_mod, "default_stdout_log", lambda: tmp_path / "out.log")
    monkeypatch.setattr(install_mod, "default_stderr_log", lambda: tmp_path / "err.log")
    monkeypatch.setattr(install_mod, "resolve_shim_command", lambda: ("/usr/bin/autogpt-shim",))
    # Force the linux branch (not wsl2) by ensuring /proc/version doesn't say
    # microsoft. We do this by mocking open in the install module.
    with patch(
        "builtins.open",
        side_effect=_fake_open({"/proc/version": "Linux 6.1 generic"}),
    ):
        with _patch_platform("linux"):
            status = install_mod.install_autostart(
                config_path=tmp_path / "cfg.toml",
                home=tmp_path,
            )
    expected = tmp_path / ".config" / "systemd" / "user" / "autogpt-shim.service"
    assert status.target_path == expected
    assert expected.is_file()
    content = expected.read_text(encoding="utf-8")
    assert "ExecStart=/usr/bin/autogpt-shim --config" in content
    assert "Restart=on-failure" in content


def test_install_windows_writes_task_xml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    localappdata = tmp_path / "LocalAppData"
    monkeypatch.setenv("LOCALAPPDATA", str(localappdata))
    monkeypatch.setattr(install_mod, "default_stdout_log", lambda: tmp_path / "out.log")
    monkeypatch.setattr(install_mod, "default_stderr_log", lambda: tmp_path / "err.log")
    monkeypatch.setattr(
        install_mod, "resolve_shim_command", lambda: (r"C:\Program Files\autogpt-shim.exe",)
    )
    with _patch_platform("windows"):
        status = install_mod.install_autostart(
            config_path=tmp_path / "cfg.toml",
            home=tmp_path,
            # `whoami /user`, which says whose task it is.
            run=lambda argv, timeout: install_mod.CommandResult(
                0, '"desktop\\alice","S-1-5-21-1004336348-1177238915-682003330-1001"\r\n'
            ),
        )
    expected = localappdata / "autogpt-local-executor" / "autogpt-shim.xml"
    assert status.target_path == expected
    assert expected.is_file()
    content = expected.read_text(encoding="utf-16")
    assert "<LogonTrigger>" in content
    assert content.count("<UserId>S-1-5-21-1004336348-1177238915-682003330-1001</UserId>") == 2
    assert '<Command>"C:\\Program Files\\autogpt-shim.exe"</Command>' in content


def test_install_wsl2_uses_linux_path_and_surfaces_linger_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setattr(install_mod, "default_stdout_log", lambda: tmp_path / "out.log")
    monkeypatch.setattr(install_mod, "default_stderr_log", lambda: tmp_path / "err.log")
    monkeypatch.setattr(install_mod, "resolve_shim_command", lambda: ("/usr/bin/autogpt-shim",))
    with patch(
        "builtins.open",
        side_effect=_fake_open({"/proc/version": "Linux 5.15 Microsoft@WSL2"}),
    ):
        with _patch_platform("wsl2"):
            status = install_mod.install_autostart(
                config_path=tmp_path / "cfg.toml",
                home=tmp_path,
            )
    assert status.platform == "wsl2"
    expected = tmp_path / ".config" / "systemd" / "user" / "autogpt-shim.service"
    assert status.target_path == expected
    assert expected.is_file()
    joined_notes = " ".join(status.notes)
    assert "enable-linger" in joined_notes


def test_install_rejects_non_at_login() -> None:
    with pytest.raises(NotImplementedError):
        install_mod.install_autostart(at_login=False)


# ── uninstall_autostart ──────────────────────────────────────────────────────


def _nothing_loaded(argv, timeout) -> install_mod.CommandResult:
    """launchctl, for a label launchd doesn't have loaded: this one's, and
    the earlier one `install` and `uninstall` look for too."""
    assert list(argv[:2]) == ["launchctl", "print"]
    return install_mod.CommandResult(113, "Could not find service")


def test_uninstall_removes_rendered_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(install_mod, "default_stdout_log", lambda: tmp_path / "out.log")
    monkeypatch.setattr(install_mod, "default_stderr_log", lambda: tmp_path / "err.log")
    monkeypatch.setattr(
        install_mod, "resolve_shim_command", lambda: ("/usr/local/bin/autogpt-shim",)
    )
    monkeypatch.setattr(install_mod, "_user_id", lambda: 501)
    with _patch_platform("darwin"):
        install_mod.install_autostart(home=tmp_path, run=_nothing_loaded)
        target = tmp_path / "Library" / "LaunchAgents" / "co.agpt.shim.plist"
        assert target.is_file()
        done = install_mod.uninstall_autostart(home=tmp_path, run=_nothing_loaded)
    assert not target.exists()
    assert done.status.installed is False
    assert done.entry_installed is True


def test_uninstall_is_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(install_mod, "_user_id", lambda: 501)
    with _patch_platform("darwin"):
        done1 = install_mod.uninstall_autostart(home=tmp_path, run=_nothing_loaded)
        done2 = install_mod.uninstall_autostart(home=tmp_path, run=_nothing_loaded)
    assert done1.status.installed is False
    assert done2.status.installed is False
    assert (done1.entry_installed, done2.entry_installed) == (False, False)


# ── status_for ───────────────────────────────────────────────────────────────


def test_status_when_absent(tmp_path: Path) -> None:
    status = install_mod.status_for("darwin", home=tmp_path)
    assert status.installed is False
    assert status.target_path == (tmp_path / "Library" / "LaunchAgents" / "co.agpt.shim.plist")
    assert status.enable_command and "launchctl load" in status.enable_command


def test_status_when_present_macos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(install_mod, "default_stdout_log", lambda: tmp_path / "out.log")
    monkeypatch.setattr(install_mod, "default_stderr_log", lambda: tmp_path / "err.log")
    monkeypatch.setattr(
        install_mod, "resolve_shim_command", lambda: ("/usr/local/bin/autogpt-shim",)
    )
    monkeypatch.setattr(install_mod, "_user_id", lambda: 501)
    with _patch_platform("darwin"):
        install_mod.install_autostart(home=tmp_path, run=_nothing_loaded)
    status = install_mod.status_for("darwin", home=tmp_path)
    assert status.installed is True


def test_status_linux_includes_systemctl_commands(tmp_path: Path) -> None:
    status = install_mod.status_for("linux", home=tmp_path)
    assert status.enable_command is not None
    assert "systemctl --user enable" in status.enable_command
    assert status.disable_command == "autogpt-shim uninstall"


def test_the_steps_install_prints_start_a_running_service_again(tmp_path: Path) -> None:
    """A service that is running keeps the options it was started with:
    written into its entry, `--disable-shell` is nothing to the process
    until it starts again. The Linux steps were `daemon-reload` and
    `enable --now`, which start a service that isn't running and leave one
    that is as it was, so a person who set the service up again to turn
    commands off went on running them, having been told how to turn them
    off. The steps restart it now, which also starts one that wasn't
    running, and each OS's notes say how a running one gets the options."""
    linux = install_mod.status_for("linux", home=tmp_path)
    assert linux.enable_command == (
        "systemctl --user daemon-reload && "
        "systemctl --user enable autogpt-shim.service && "
        "systemctl --user restart autogpt-shim.service"
    )
    said = " ".join(linux.notes)
    assert "enable --now" not in linux.enable_command and "enable --now" not in said
    assert "A service that is running keeps the options it was started with." in said

    mac = " ".join(install_mod.status_for("darwin", home=tmp_path).notes)
    assert "keeps the options it was loaded with" in mac
    assert "`launchctl bootout gui/$(id -u)/co.agpt.shim`" in mac

    with patch.dict("os.environ", {"LOCALAPPDATA": str(tmp_path / "LocalAppData")}):
        windows = " ".join(install_mod.status_for("windows", home=tmp_path).notes)
    assert "keeps the options it was started with" in windows
    assert '`schtasks /End /TN "\\AutoGPT\\Shim"`' in windows
    assert '`schtasks /Run /TN "\\AutoGPT\\Shim"`' in windows


def test_install_with_an_option_prints_the_step_that_makes_the_service_take_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The whole of it, as a person runs it: `install --disable-shell` on a
    computer whose service is running writes the option into the unit, and
    what it then says to run restarts the service."""
    from autogpt_local_executor import cli

    config = tmp_path / "config.toml"
    config.write_text("", encoding="utf-8")
    monkeypatch.setattr(install_mod, "_current_platform_for_install", lambda: "linux")
    monkeypatch.setattr(install_mod, "default_stdout_log", lambda: tmp_path / "out.log")
    monkeypatch.setattr(install_mod, "default_stderr_log", lambda: tmp_path / "err.log")
    monkeypatch.setattr(install_mod, "resolve_shim_command", lambda: ("/usr/bin/autogpt-shim",))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    for field in ("platform_url", "platform_ws_url", "platform_oauth_url", "oauth_client_id"):
        monkeypatch.delenv(f"AUTOGPT_SHIM_{field.upper()}", raising=False)
    monkeypatch.setattr(
        sys, "argv", ["autogpt-shim", "--config", str(config), "install", "--disable-shell"]
    )

    cli.main()

    out = capsys.readouterr().out
    unit = install_mod.target_path_for("linux", None).read_text(encoding="utf-8")
    [exec_start] = [line for line in unit.splitlines() if line.startswith("ExecStart=")]
    assert exec_start.endswith(" start --disable-shell")
    assert (
        "To activate, run:\n"
        "  systemctl --user daemon-reload && systemctl --user enable autogpt-shim.service && "
        "systemctl --user restart autogpt-shim.service\n"
    ) in out


def test_status_windows_includes_schtasks_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "LocalAppData"))
    status = install_mod.status_for("windows", home=tmp_path)
    assert status.enable_command is not None
    assert "schtasks /Create" in status.enable_command
    assert status.disable_command == "autogpt-shim uninstall"


def test_status_wsl2_mentions_enable_linger(tmp_path: Path) -> None:
    status = install_mod.status_for("wsl2", home=tmp_path)
    joined = " ".join(status.notes)
    assert "enable-linger" in joined


# ── Helpers ──────────────────────────────────────────────────────────────────


def _fake_open(file_contents: dict[str, str]):
    """Return a side_effect for `patch('builtins.open')` that returns the
    matching string when the requested path is in file_contents, else
    delegates to the real builtins.open.
    """
    import builtins
    import io

    real_open = builtins.open

    def _opener(path, *args, **kwargs):
        path_str = str(path)
        if path_str in file_contents:
            return io.StringIO(file_contents[path_str])
        return real_open(path, *args, **kwargs)

    return _opener


def test_a_relative_config_path_is_made_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The service manager runs the shim from its own working directory."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(install_mod, "resolve_shim_command", lambda: ("/usr/bin/autogpt-shim",))

    ctx = install_mod.build_context(Path("conf") / "shim.toml")

    assert ctx.config_path == str(tmp_path.resolve() / "conf" / "shim.toml")


def test_a_relative_path_entry_still_gives_an_absolute_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A relative PATH entry made `which` return a relative path, which a
    service started from another directory can't run."""
    monkeypatch.setattr(install_mod.shutil, "which", _which_without_path("bin/autogpt-shim"))

    [command] = install_mod.resolve_shim_command()

    assert Path(command).is_absolute()
    assert command.endswith(str(Path("bin") / "autogpt-shim"))


def _link_or_skip(link: Path, folder: Path) -> None:
    """Make `link` a symlink to `folder`, or skip where symlinks can't be
    made (Windows without the privilege)."""
    try:
        link.symlink_to(folder, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks can't be made here: {exc}")


def test_a_config_path_through_a_link_and_dotdot_names_the_same_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """abspath() drops `link/..` without looking at the disk, so where
    `link` is a symlink, `link/../config.toml` was stored as another file
    than the one it names, and the service ran on that one, or failed to
    start. The OS reads the path given: POSIX follows `link` before `..`,
    and Windows drops `link\\..` itself, as abspath does."""
    (tmp_path / "project" / "sub").mkdir(parents=True)
    (tmp_path / "project" / "config.toml").write_text("# the one named\n", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    (work / "config.toml").write_text("# another\n", encoding="utf-8")
    _link_or_skip(work / "link", tmp_path / "project" / "sub")
    monkeypatch.chdir(work)
    monkeypatch.setattr(install_mod, "resolve_shim_command", lambda: ("/usr/bin/autogpt-shim",))
    given = Path("link") / ".." / "config.toml"

    ctx = install_mod.build_context(given)

    assert ctx.config_path is not None and Path(ctx.config_path).is_absolute()
    assert os.path.samefile(ctx.config_path, given)


def test_a_path_entry_through_a_link_and_dotdot_gives_the_script_it_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """abspath() dropped `link/..` from the script `which` found without
    looking at the disk, so a PATH entry through a symlinked folder gave the
    service another program, or none."""
    name = "autogpt-shim.exe" if sys.platform == "win32" else "autogpt-shim"
    (tmp_path / "project" / "sub").mkdir(parents=True)
    for folder in (tmp_path / "project" / "bin", tmp_path / "bin"):  # the named one, another
        folder.mkdir()
        (folder / name).write_text("", encoding="utf-8")
        (folder / name).chmod(0o755)
    _link_or_skip(tmp_path / "link", tmp_path / "project" / "sub")
    entry = tmp_path / "link" / ".." / "bin"
    monkeypatch.setenv("PATH", str(entry))

    [command] = install_mod.resolve_shim_command()

    assert Path(command).is_absolute()
    assert os.path.samefile(command, entry / name)


def test_a_failed_autostart_write_leaves_the_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_write_atomic truncated the file in place, so a failed write left it
    half written."""
    target = tmp_path / "autogpt-shim.service"
    target.write_text("the working unit", encoding="utf-8")

    def refuse(*_args) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(install_mod.os, "replace", refuse)
    with pytest.raises(OSError, match="disk full"):
        install_mod._write_atomic(target, "a new unit")
    monkeypatch.undo()

    assert target.read_text(encoding="utf-8") == "the working unit"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["autogpt-shim.service"]


def test_two_writes_to_one_target_that_overlap_both_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The test below only finds the old fixed temporary name in place; this
    one runs a second write while the first waits to rename, so a shared
    name of any spelling would make one overwrite or remove the other's
    file."""
    import os

    target = tmp_path / "autogpt-shim.service"
    real_replace = os.replace
    renamed: list[str] = []

    def replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        renamed.append(Path(src).name)
        if len(renamed) == 1:
            install_mod._write_atomic(target, "second")  # while the first waits
        real_replace(src, dst)

    monkeypatch.setattr(install_mod.os, "replace", replace)
    install_mod._write_atomic(target, "first")
    monkeypatch.undo()

    assert len(set(renamed)) == 2
    assert target.read_text(encoding="utf-8") == "first"
    assert sorted(p.name for p in tmp_path.iterdir()) == [target.name]


def test_a_write_leaves_another_installs_temporary_file_alone(tmp_path: Path) -> None:
    """Two installs at once shared one temporary name, so one could write into
    the other's file, or rename it away before the other had finished."""
    target = tmp_path / "autogpt-shim.service"
    theirs = tmp_path / f".{target.name}.tmp"
    theirs.write_text("another install, part way through", encoding="utf-8")

    install_mod._write_atomic(target, "mine")

    assert target.read_text(encoding="utf-8") == "mine"
    assert theirs.read_text(encoding="utf-8") == "another install, part way through"
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([theirs.name, target.name])


@pytest.mark.parametrize("exists", [True, False])
def test_the_default_config_is_pinned_only_when_it_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exists: bool
) -> None:
    """A missing --config file is an error now, so a service pinned to a
    default config that doesn't exist would never start; without the flag
    the shim finds the default itself."""
    default = tmp_path / "config.toml"
    if exists:
        default.write_text("", encoding="utf-8")
    monkeypatch.setattr(install_mod, "default_config_path", lambda: default)
    monkeypatch.setattr(install_mod, "resolve_shim_command", lambda: ("/usr/bin/autogpt-shim",))

    ctx = install_mod.build_context(None)

    if exists:
        assert ctx.start_argv == ("/usr/bin/autogpt-shim", "--config", str(default), "start")
    else:
        assert ctx.start_argv == ("/usr/bin/autogpt-shim", "start")


def test_the_service_starts_with_the_options_install_was_given(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(install_mod, "resolve_shim_command", lambda: ("/usr/bin/autogpt-shim",))
    monkeypatch.setattr(install_mod, "default_config_path", lambda: tmp_path / "none.toml")

    ctx = install_mod.build_context(
        None, global_args=("--platform-url", "https://platform.example.com")
    )

    assert ctx.start_argv == (
        "/usr/bin/autogpt-shim",
        "--platform-url",
        "https://platform.example.com",
        "start",
    )


def test_the_service_starts_without_what_install_was_told_to_turn_off(
    tmp_path: Path, monkeypatch
) -> None:
    """Commands and computer use are on unless something turns them off,
    and the options that do are `start`'s own: they go after it, where the
    ones that pick the platform go before."""
    monkeypatch.setattr(install_mod, "resolve_shim_command", lambda: ("/usr/bin/autogpt-shim",))
    monkeypatch.setattr(install_mod, "default_config_path", lambda: tmp_path / "none.toml")
    off = ("--disable-shell", "--disable-computer-use")

    ctx = install_mod.build_context(
        None, global_args=("--platform-url", "https://platform.example.com"), start_args=off
    )

    assert ctx.start_argv == (
        "/usr/bin/autogpt-shim",
        "--platform-url",
        "https://platform.example.com",
        "start",
        *off,
    )
    # With none given, the command is as it always was.
    assert install_mod.build_context(None).start_argv == ("/usr/bin/autogpt-shim", "start")


def test_each_services_entry_carries_the_options_after_start(
    ctx: install_mod.AutostartContext,
) -> None:
    from dataclasses import replace

    from autogpt_local_executor import cli

    off = ("--disable-shell", "--disable-computer-use")
    ctx = replace(ctx, start_args=off)

    plist = install_mod.render_template("launchd.plist.template", ctx)
    assert plistlib.loads(plist.encode("utf-8"))["ProgramArguments"][-3:] == ["start", *off]

    unit = install_mod.render_template("systemd.service.template", ctx)
    [exec_start] = [line for line in unit.splitlines() if line.startswith("ExecStart=")]
    assert exec_start.endswith(" start --disable-shell --disable-computer-use")

    task = install_mod.render_template("taskscheduler.xml.template", ctx)
    [line] = [line for line in task.splitlines() if "<Arguments>" in line]
    # The supervisor's own option stays last, after `start`'s.
    assert line.strip().endswith(
        "start --disable-shell --disable-computer-use --supervise</Arguments>"
    )

    # And `start` reads them as what turns the two off.
    args = cli._build_parser().parse_args(list(ctx.start_argv[1:]))
    assert cli._switches_given(args) == {"enable_shell": False, "enable_computer_use": False}
