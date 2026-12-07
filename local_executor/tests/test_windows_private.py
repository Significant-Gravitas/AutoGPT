"""A folder for the account alone on Windows (windows_private.py), and
that the shim's own folders are made so there (local_state._make_private).

The failure this is for: Setup opened with "Run as administrator" starts
the app as an administrator, and Windows calls the administrators' group
the owner of what the app then makes. A folder that is its owner's alone
was closed to the same account's next start, as any program is started,
which stopped with "Access is denied" for its own folder."""

from __future__ import annotations

import importlib
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from autogpt_local_executor import local_state, windows_private

ROOT = Path(__file__).resolve().parents[1]
on_windows = pytest.mark.skipif(sys.platform != "win32", reason="calls into Windows")
# Windows' IDs for its own account for the system, for the administrators'
# group, and for "the owner, whoever that is".
SYSTEM, ADMINISTRATORS, OWNER = "S-1-5-18", "S-1-5-32-544", "S-1-3-4"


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
    state, the lock and the pause all go into it."""

    def refused(_folder: Path) -> None:
        raise OSError("refused")

    _as_windows(monkeypatch, refused)

    with caplog.at_level(logging.WARNING, logger="autogpt_local_executor.local_state"):
        local_state._make_for_the_account(tmp_path / "own")

    assert (tmp_path / "own").is_dir()
    assert "for its owner alone (refused)" in caplog.text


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


def _powershell(script: str) -> str:
    done = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    return done.stdout.strip()


def _who_may(path: Path) -> tuple[bool, set[tuple[str, str, bool]]]:
    """Whether `path` takes nothing from the folder above it, and who may
    do what with it: each one's ID, the rights, and whether they come
    from the folder above."""
    said = json.loads(
        _powershell(
            f"$a = Get-Acl -LiteralPath '{path}'; "
            "$who = @($a.Access | ForEach-Object { @{ "
            "id = $_.IdentityReference.Translate("
            "[System.Security.Principal.SecurityIdentifier]).Value; "
            "rights = $_.FileSystemRights.ToString(); inherited = $_.IsInherited } }); "
            "@{ alone = $a.AreAccessRulesProtected; who = $who } | ConvertTo-Json -Depth 4"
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
    with pytest.raises(OSError):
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


@pytest.fixture
def desktop(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The check's own way to start a program as a person starts one who
    is no administrator at that moment (scripts/windows_desktop.py)."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("windows_desktop")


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


@on_windows
def test_on_windows_the_account_keeps_its_folder_where_the_administrators_group_owns_it(
    tmp_path: Path, desktop: ModuleType
) -> None:
    """The failure itself, made on this machine: a folder whose owner is
    the administrators' group, as Windows has it for what a program makes
    that was started as an administrator, and a program started as the
    account's are when it is no administrator at that moment. It reads
    and writes in a folder made here.

    Beside it, the same of a folder made by `mkdir`'s mode: where Python
    gives that to its owner alone (3.12.4 and later), the program is
    refused, which is what stopped the app. Such a folder, which an
    earlier version of the app made, is the account's again once the
    account is given it by name, as a folder made here is (what
    docs/SECURITY.md has a person do)."""
    import ctypes

    if not ctypes.WinDLL("shell32").IsUserAnAdmin():  # type: ignore[attr-defined]
        pytest.skip("only an administrator may hand a folder to the administrators' group")
    ours, by_mode = tmp_path / "ours", tmp_path / "by-mode"
    windows_private.make(ours)
    os.mkdir(by_mode, mode=0o700)
    for folder in (ours, by_mode):
        (folder / "status.json").write_bytes(b"{}")
        subprocess.run(
            ["icacls", str(folder), "/setowner", f"*{ADMINISTRATORS}", "/T", "/Q"],
            check=True,
            capture_output=True,
            timeout=60,
        )
    owners_alone = OWNER in {one for one, _rights, _inherited in _who_may(by_mode)[1]}
    says, script = tmp_path / "says.json", tmp_path / "look.py"
    script.write_text(LOOK, encoding="utf-8")
    command = subprocess.list2cmdline(
        [sys.executable, str(script), str(says), str(ours), str(by_mode)]
    )

    started = desktop.start_as_a_person(command, env=dict(os.environ), cwd=tmp_path)

    assert started.wait(60) == 0
    said = json.loads(says.read_text(encoding="utf-8"))
    assert said["ours"] == "open"
    if owners_alone:
        assert said["by-mode"] == "PermissionError"
    subprocess.run(
        ["icacls", str(by_mode), "/grant", f"{os.environ['USERNAME']}:(OI)(CI)F", "/T", "/Q"],
        check=True,
        capture_output=True,
        timeout=60,
    )
    says.unlink()
    again = desktop.start_as_a_person(command, env=dict(os.environ), cwd=tmp_path)
    assert again.wait(60) == 0
    mended = json.loads(says.read_text(encoding="utf-8"))
    assert mended == {"ours": "open", "by-mode": "open"}, _who_may(by_mode)
