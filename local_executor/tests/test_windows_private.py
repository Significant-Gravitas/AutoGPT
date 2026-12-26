"""A folder for the account alone on Windows (windows_private.py), and
that the shim's own folders are made so there (local_state._make_private).

What they hold: Windows calls the administrators' group the owner of
what a program makes that was started as an administrator (Setup opened
with "Run as administrator" starts the app so), and the same account's
programs, started as any program is, have no way into a folder that is
its owner's alone. The shim's own folders must stay open to them."""

from __future__ import annotations

import ctypes
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from autogpt_local_executor import local_state, windows_private

on_windows = pytest.mark.skipif(sys.platform != "win32", reason="calls into Windows")
# Windows' IDs for its own account for the system, for the administrators'
# group, and for "the owner, whoever that is".
SYSTEM, ADMINISTRATORS, OWNER = "S-1-5-18", "S-1-5-32-544", "S-1-3-4"
# What `_run_as_a_person` asks of Windows, by Windows' own names (winnt.h
# and winbase.h). To make a lesser one of what a process runs with and
# start a program with it:
TOKEN_ASSIGN_PRIMARY, TOKEN_DUPLICATE, TOKEN_QUERY, TOKEN_ADJUST_DEFAULT = 0x1, 0x2, 0x8, 0x80
# The lesser one Windows gives an administrator's ordinary programs, with
# the administrators' group switched off.
LUA_TOKEN = 0x4
# Where a token's level is kept, what marks an ID as a level, and the
# level of a program a person starts (medium), as an ID.
TOKEN_INTEGRITY_LEVEL, SE_GROUP_INTEGRITY, MEDIUM_INTEGRITY = 25, 0x20, "S-1-16-8192"
# A program started with no console window of its own.
CREATE_NO_WINDOW = 0x08000000


def test_a_folder_is_given_to_the_account_by_name_and_not_to_its_owner() -> None:
    """The system, the administrators' group and the account, each with
    everything and handed on to what is made inside; nothing taken from
    the folder above; and no word of an owner, which Windows may say is
    the administrators' group."""
    given = windows_private.protection("S-1-5-21-1-2-3-1001")

    assert given == ("D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;S-1-5-21-1-2-3-1001)")
    assert "OW" not in given


@pytest.mark.skipif(sys.platform == "win32", reason="Windows makes one")
def test_off_windows_there_is_no_such_folder_to_make(tmp_path: Path) -> None:
    with pytest.raises(OSError, match="Windows only"):
        windows_private.make(tmp_path / "own")
    assert not (tmp_path / "own").exists()


def _as_windows(monkeypatch: pytest.MonkeyPatch, make: object) -> None:
    """Have the one function under test take this for Windows: a stand-in
    for `sys` in its own module, and for what makes the folder there."""
    monkeypatch.setattr(local_state, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(windows_private, "make", make)


def test_each_folder_that_is_not_there_yet_is_made_the_windows_way_outermost_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Where the shim's folders are made (`_make_private`): every folder
    on the way that is missing, the one above before the one inside it,
    and none of them by `mkdir`'s mode. One that is there is left alone."""
    made: list[Path] = []
    _as_windows(monkeypatch, made.append)

    local_state._make_private(tmp_path / "a" / "b" / "c")

    assert made == [tmp_path / "a", tmp_path / "a" / "b", tmp_path / "a" / "b" / "c"]
    assert not (tmp_path / "a").exists()


def test_on_windows_the_shims_folders_are_made_for_the_account_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[Path] = []
    _as_windows(monkeypatch, made.append)

    local_state._make_for_the_account(tmp_path / "own")

    assert made == [tmp_path / "own"]
    # And not a second time by its mode, which is its owner's alone.
    assert not (tmp_path / "own").exists()


def test_where_windows_wont_make_it_so_the_folder_is_still_its_owners_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Never a folder that is open to more, and never no folder: the
    state, the lock and the pause all go into it. The log says what that
    can come to after a start as an administrator."""

    def refused(_folder: Path) -> None:
        raise OSError("refused")

    _as_windows(monkeypatch, refused)

    with caplog.at_level(logging.WARNING, logger="autogpt_local_executor.local_state"):
        local_state._make_for_the_account(tmp_path / "own")

    assert (tmp_path / "own").is_dir()
    assert "would not make" in caplog.text and "(refused)" in caplog.text
    assert "may not be able to open the folder" in caplog.text


def test_a_folder_that_could_be_made_neither_way_is_not_said_to_be_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """With no folder above it, Windows refuses it by name and `mkdir`
    refuses it too. The log does not say it was made for its owner alone:
    the error is the one thing said."""

    def refused(_folder: Path) -> None:
        raise OSError("refused")

    _as_windows(monkeypatch, refused)

    with caplog.at_level(logging.WARNING, logger="autogpt_local_executor.local_state"):
        with pytest.raises(FileNotFoundError):
            local_state._make_for_the_account(tmp_path / "none" / "own")

    assert not (tmp_path / "none").exists()
    assert "would not make" not in caplog.text


def test_a_file_where_the_folder_would_be_is_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def in_the_way(folder: Path) -> None:
        raise FileExistsError(183, "A file is where the folder would be", str(folder))

    _as_windows(monkeypatch, in_the_way)

    with pytest.raises(FileExistsError):
        local_state._make_for_the_account(tmp_path / "own")
    assert not (tmp_path / "own").exists()


# ── On Windows ───────────────────────────────────────────────────────────────


def _powershell(script: str, looked_at: Path | None = None) -> str:
    """Run a line of PowerShell. A path it is to look at is handed to it
    as `$env:LOOKED_AT`, never written into the line: a name with a quote
    in it would end the line's own."""
    env = dict(os.environ)
    if looked_at is not None:
        env["LOOKED_AT"] = str(looked_at)
    done = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
        env=env,
    )
    return done.stdout.strip()


def _who_may(path: Path) -> tuple[bool, set[tuple[str, str, bool]]]:
    """Whether `path` takes nothing from the folder above it, and who may
    do what with it: each one's ID, the rights, and whether they come
    from the folder above."""
    said = json.loads(
        _powershell(
            "$a = Get-Acl -LiteralPath $env:LOOKED_AT; "
            "$who = @($a.Access | ForEach-Object { @{ "
            "id = $_.IdentityReference.Translate("
            "[System.Security.Principal.SecurityIdentifier]).Value; "
            "rights = $_.FileSystemRights.ToString(); inherited = $_.IsInherited } }); "
            "@{ alone = $a.AreAccessRulesProtected; who = $who } | ConvertTo-Json -Depth 4",
            path,
        )
    )
    return bool(said["alone"]), {
        (one["id"], one["rights"], bool(one["inherited"])) for one in said["who"]
    }


def _this_account() -> str:
    return _powershell("[System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value")


@on_windows
def test_on_windows_the_folder_is_the_systems_the_administrators_and_the_accounts(
    tmp_path: Path,
) -> None:
    """Read back from Windows: those three and nobody else, nothing taken
    from the folder above, and no "owner". A file made inside has the
    same, from the folder."""
    account = _this_account()
    assert windows_private._account() == account

    windows_private.make(tmp_path / "own")
    (tmp_path / "own" / "status.json").write_bytes(b"{}")

    alone, who = _who_may(tmp_path / "own")
    assert alone
    assert who == {
        (SYSTEM, "FullControl", False),
        (ADMINISTRATORS, "FullControl", False),
        (account, "FullControl", False),
    }
    _alone, inside = _who_may(tmp_path / "own" / "status.json")
    assert inside == {
        (SYSTEM, "FullControl", True),
        (ADMINISTRATORS, "FullControl", True),
        (account, "FullControl", True),
    }
    assert OWNER not in {one for one, _rights, _inherited in who | inside}


@on_windows
def test_on_windows_a_folder_that_is_there_is_left_as_it_is_and_a_file_is_refused(
    tmp_path: Path,
) -> None:
    there = tmp_path / "there"
    there.mkdir()
    (there / "kept").write_bytes(b"x")
    before = _who_may(there)

    windows_private.make(there)

    assert (there / "kept").read_bytes() == b"x" and _who_may(there) == before
    with pytest.raises(FileExistsError):
        windows_private.make(there / "kept")
    # Any other failure is its own, and never "a file is in the way": a
    # folder that could not be made for want of the one above it.
    with pytest.raises(FileNotFoundError):
        windows_private.make(tmp_path / "no-such-folder" / "own")


@on_windows
def test_on_windows_the_shims_own_folders_are_made_so(tmp_path: Path) -> None:
    """Each folder on the way to a file of the shim's own that was not
    there, as each is the owner's alone on a Mac and on Linux."""
    account = _this_account()

    local_state.write_file(tmp_path / "a" / "b" / "status.json", b"{}")
    lock, free = local_state.take_lock(tmp_path / "c" / "lock")

    assert free and lock is not None
    lock.close()
    for made in ("a", "a/b", "c"):
        alone, who = _who_may(tmp_path / made)
        assert alone, made
        assert {one for one, _rights, _inherited in who} == {SYSTEM, ADMINISTRATORS, account}, made


def _run_as_a_person(command_line: str, cwd: Path, seconds: float = 60) -> int | None:
    """Run a program to its end as the account's own are started when it
    is no administrator at that moment, from a process that runs as one:
    with what Windows gives an administrator's ordinary programs, which
    has the administrators' group switched off (LUA_TOKEN), at the level
    of a program a person starts (medium). Its exit code, or None for one
    that had not ended after `seconds`, which is then ended."""
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    handle = ctypes.c_void_p
    kernel32.GetCurrentProcess.restype = handle
    kernel32.CloseHandle.argtypes = [handle]
    kernel32.LocalFree.argtypes = [handle]
    kernel32.WaitForSingleObject.argtypes = [handle, ctypes.c_uint]
    kernel32.GetExitCodeProcess.argtypes = [handle, ctypes.c_void_p]
    kernel32.TerminateProcess.argtypes = [handle, ctypes.c_uint]
    advapi32.OpenProcessToken.argtypes = [handle, ctypes.c_uint, ctypes.c_void_p]
    advapi32.CreateRestrictedToken.argtypes = [
        handle,
        ctypes.c_uint,
        ctypes.c_uint,
        handle,
        ctypes.c_uint,
        handle,
        ctypes.c_uint,
        handle,
        ctypes.c_void_p,
    ]
    advapi32.ConvertStringSidToSidW.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p]
    advapi32.GetLengthSid.argtypes = [handle]
    advapi32.SetTokenInformation.argtypes = [handle, ctypes.c_int, handle, ctypes.c_uint]
    advapi32.CreateProcessAsUserW.argtypes = [
        handle,
        ctypes.c_wchar_p,
        ctypes.c_void_p,
        handle,
        handle,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.c_wchar_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]

    class Level(ctypes.Structure):
        # TOKEN_MANDATORY_LABEL (winnt.h).
        _fields_ = [("Sid", handle), ("Attributes", ctypes.c_uint)]

    class StartupInfo(ctypes.Structure):
        # STARTUPINFOW (processthreadsapi.h).
        _fields_ = [
            ("cb", ctypes.c_uint),
            *[(name, ctypes.c_wchar_p) for name in ("lpReserved", "lpDesktop", "lpTitle")],
            *[(f"dw{place}", ctypes.c_uint) for place in range(8)],
            ("wShowWindow", ctypes.c_ushort),
            ("cbReserved2", ctypes.c_ushort),
            *[(name, handle) for name in ("lpReserved2", "hStdInput", "hStdOutput", "hStdError")],
        ]

    class ProcessInformation(ctypes.Structure):
        _fields_ = [
            ("hProcess", handle),
            ("hThread", handle),
            ("dwProcessId", ctypes.c_uint),
            ("dwThreadId", ctypes.c_uint),
        ]

    def held(done: int) -> None:
        if not done:
            raise ctypes.WinError(ctypes.get_last_error())  # type: ignore[attr-defined]

    own, lesser, level = handle(), handle(), handle()
    wanted = TOKEN_ASSIGN_PRIMARY | TOKEN_DUPLICATE | TOKEN_QUERY | TOKEN_ADJUST_DEFAULT
    held(advapi32.OpenProcessToken(kernel32.GetCurrentProcess(), wanted, ctypes.byref(own)))
    try:
        held(
            advapi32.CreateRestrictedToken(
                own, LUA_TOKEN, 0, None, 0, None, 0, None, ctypes.byref(lesser)
            )
        )
        try:
            held(advapi32.ConvertStringSidToSidW(MEDIUM_INTEGRITY, ctypes.byref(level)))
            label = Level(level, SE_GROUP_INTEGRITY)
            size = ctypes.sizeof(label) + advapi32.GetLengthSid(level)
            held(
                advapi32.SetTokenInformation(
                    lesser, TOKEN_INTEGRITY_LEVEL, ctypes.byref(label), size
                )
            )
            startup, made = StartupInfo(), ProcessInformation()
            startup.cb = ctypes.sizeof(startup)
            line = ctypes.create_unicode_buffer(command_line)
            # With this process's environment.
            held(
                advapi32.CreateProcessAsUserW(
                    lesser,
                    None,
                    line,
                    None,
                    None,
                    False,
                    CREATE_NO_WINDOW,
                    None,
                    str(cwd),
                    ctypes.byref(startup),
                    ctypes.byref(made),
                )
            )
        finally:
            # The level's ID is Windows' to make and this function's to
            # give back.
            if level:
                kernel32.LocalFree(level)
            kernel32.CloseHandle(lesser)
    finally:
        kernel32.CloseHandle(own)
    kernel32.CloseHandle(made.hThread)
    try:
        if kernel32.WaitForSingleObject(made.hProcess, int(seconds * 1000)) != 0:
            kernel32.TerminateProcess(made.hProcess, 1)
            return None
        code = ctypes.c_uint()
        kernel32.GetExitCodeProcess(made.hProcess, ctypes.byref(code))
        return int(code.value)
    finally:
        kernel32.CloseHandle(made.hProcess)


LOOK = """\
import json, os, sys
said = {}
for folder in sys.argv[2:]:
    try:
        with open(os.path.join(folder, "status.json"), "rb") as kept:
            kept.read()
        with open(os.path.join(folder, "written-as-a-person"), "wb") as new:
            new.write(b"x")
        said[os.path.basename(folder)] = "open"
    except OSError as exc:
        said[os.path.basename(folder)] = type(exc).__name__
json.dump(said, open(sys.argv[1], "w"))
"""


def _only_as_an_administrator() -> None:
    if not ctypes.WinDLL("shell32").IsUserAnAdmin():  # type: ignore[attr-defined]
        pytest.skip("only an administrator may hand a folder to the administrators' group")


def _as_the_administrators_groups(folder: Path) -> None:
    """Hand a folder, and a file in it, to the administrators' group:
    what Windows has of what a program makes that was started as an
    administrator."""
    (folder / "status.json").write_bytes(b"{}")
    subprocess.run(
        ["icacls", str(folder), "/setowner", f"*{ADMINISTRATORS}", "/T", "/Q"],
        check=True,
        capture_output=True,
        timeout=60,
    )


def _to_a_person(tmp_path: Path, folder: Path) -> str:
    """What `folder` is to a program started as the account's are when it
    is no administrator at that moment: "open" where it reads the file
    there and writes one, or the name of the error it met."""
    says, script = tmp_path / "says.json", tmp_path / "look.py"
    script.write_text(LOOK, encoding="utf-8")
    says.unlink(missing_ok=True)
    command = subprocess.list2cmdline([sys.executable, str(script), str(says), str(folder)])
    assert _run_as_a_person(command, tmp_path) == 0
    return str(json.loads(says.read_text(encoding="utf-8"))[folder.name])


@on_windows
def test_on_windows_the_account_keeps_its_folder_where_the_administrators_group_owns_it(
    tmp_path: Path,
) -> None:
    """A folder made here, whose owner is the administrators' group as
    Windows has it after a start as an administrator: a program started
    as the account's are when it is no administrator at that moment reads
    and writes in it."""
    _only_as_an_administrator()
    ours = tmp_path / "ours"
    windows_private.make(ours)
    _as_the_administrators_groups(ours)

    assert _to_a_person(tmp_path, ours) == "open"


SECURITY = Path(__file__).parents[1] / "docs" / "SECURITY.md"


def _documented_line() -> str:
    """What docs/SECURITY.md has the account write about a closed folder,
    as Command Prompt takes it."""
    [line] = re.findall(r"`(ren [^`]+)`", SECURITY.read_text(encoding="utf-8"))
    return str(line)


def _run_the_documented_line(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """As the test's own process is run, which on a runner is as an
    administrator, for an account whose own folder is `home`."""
    monkeypatch.setenv("USERPROFILE", str(home))
    subprocess.run(
        f'cmd.exe /d /s /c "{_documented_line()}"', check=True, capture_output=True, timeout=60
    )


def test_the_documented_line_renames_the_shims_own_folder_and_no_line_gives_it_away() -> None:
    """The folder by its own name, to another beside it. And none that
    gives an account a folder and what is in it: `icacls` goes through a
    link inside one, to whatever the link leads to."""
    assert _documented_line() == (
        'ren "%USERPROFILE%\\.autogpt-local-executor" .autogpt-local-executor-closed'
    )
    assert "/grant" not in SECURITY.read_text(encoding="utf-8")


@on_windows
def test_on_windows_a_folder_made_by_its_mode_is_closed_to_the_account_until_it_is_put_away(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Why the shim's folders are not made by `mkdir`'s mode: where
    Python gives that to the folder's owner alone, a folder the
    administrators' group owns is closed to the account's own programs.
    And what docs/SECURITY.md has the account do about a folder made so:
    it is out of the way, with nobody given a way in, and the one made in
    its place is open."""
    _only_as_an_administrator()
    closed = tmp_path / ".autogpt-local-executor"
    os.mkdir(closed, mode=0o700)
    if OWNER not in {one for one, _rights, _inherited in _who_may(closed)[1]}:
        pytest.skip("this Python gives mkdir's mode no effect on Windows (3.12.4 and later do)")
    _as_the_administrators_groups(closed)
    was = _who_may(closed)

    assert _to_a_person(tmp_path, closed) == "PermissionError"

    _run_the_documented_line(tmp_path, monkeypatch)
    assert not closed.exists()
    assert _who_may(tmp_path / ".autogpt-local-executor-closed") == was

    windows_private.make(closed)
    _as_the_administrators_groups(closed)
    assert _to_a_person(tmp_path, closed) == "open", _who_may(closed)


@on_windows
def test_on_windows_the_documented_line_leaves_alone_what_a_link_leads_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A link in the place of the shim's folder: the link is renamed, and
    the folder it leads to stays where and as it was."""
    other = tmp_path / "other"
    windows_private.make(other)
    (other / "kept").write_bytes(b"x")
    was = _who_may(other)
    link = tmp_path / ".autogpt-local-executor"
    subprocess.run(
        ["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(other)],
        check=True,
        capture_output=True,
        timeout=60,
    )

    _run_the_documented_line(tmp_path, monkeypatch)

    assert not link.exists()
    assert (tmp_path / ".autogpt-local-executor-closed" / "kept").read_bytes() == b"x"
    assert (other / "kept").read_bytes() == b"x" and _who_may(other) == was
