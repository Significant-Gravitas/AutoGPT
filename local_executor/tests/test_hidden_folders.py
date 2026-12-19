"""What a listing says of hidden folders, and of the home folder among the
roots: a folder chooser leaves out what the computer's own file manager
hides, and starts in the person's home folder."""

from __future__ import annotations

import json
import os
import stat
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from autogpt_local_executor import directory_browser
from autogpt_local_executor.audit import AuditWriter
from autogpt_local_executor.config import ShimConfig
from autogpt_local_executor.daemon import ShimDaemon
from autogpt_local_executor.directory_browser import DirectoryBrowser
from autogpt_local_executor.protocol import (
    DirectoryListRequestMessage,
    DirectoryListRequestPayload,
    DirectoryListResponseMessage,
    DirectoryListResponsePayload,
    dump_message,
    now_ts,
)

WINDOWS_HIDDEN = 0x2  # FILE_ATTRIBUTE_HIDDEN
WINDOWS_DIRECTORY = 0x10  # FILE_ATTRIBUTE_DIRECTORY


def _hidden_by_name(browser: DirectoryBrowser) -> dict[str, bool]:
    """Each folder in the browser's home folder, and whether it is hidden."""
    roots = browser.list_directories(None, None)
    assert roots.home_ref is not None
    listing = browser.list_directories(roots.browse_id, roots.home_ref)
    return {entry.name: entry.hidden for entry in listing.entries}


class _Scanned:
    """A folder as a scan of the folder it is in hands it over, with a
    status that is the test's to give."""

    def __init__(self, real: os.DirEntry[str], status: Callable[[os.DirEntry[str]], object]):
        self._real = real
        self._status = status
        self.name = real.name
        self.path = real.path

    def is_dir(self, *, follow_symlinks: bool = True) -> bool:
        return self._real.is_dir(follow_symlinks=follow_symlinks)

    def is_symlink(self) -> bool:
        return self._real.is_symlink()

    def stat(self, *, follow_symlinks: bool = True) -> object:
        assert follow_symlinks is False, "the folder's own status, never a link's target"
        return self._status(self._real)


def _scans_report(
    monkeypatch: pytest.MonkeyPatch, status: Callable[[os.DirEntry[str]], object]
) -> None:
    """Have every scan of a folder hand the browser entries whose status is
    `status(entry)`, as the scan of a system that reports it would.

    A look at a folder by its path, apart from the scan, fails the test:
    the hidden mark is the scan's to give. (The look that tells a junction
    from a folder is such a look on Windows, so it is stood in for.)"""

    @contextmanager
    def scandir(folder: str | os.PathLike[str]) -> Iterator[list[_Scanned]]:
        with os.scandir(folder) as entries:
            yield [_Scanned(entry, status) for entry in entries]

    def lstat(path: str | os.PathLike[str]) -> object:
        raise AssertionError(f"a look at {path} apart from the scan")

    class Os:
        def __getattr__(self, attribute: str) -> object:
            return getattr(os, attribute)

    stand_in = Os()
    stand_in.scandir = scandir  # type: ignore[attr-defined]
    stand_in.lstat = lstat  # type: ignore[attr-defined]
    monkeypatch.setattr(directory_browser, "os", stand_in)
    monkeypatch.setattr(directory_browser, "_is_reparse_point", lambda _path: False)


def _a_system_whose_folders_have(
    monkeypatch: pytest.MonkeyPatch, field: str, bits: dict[str, int]
) -> None:
    """Folders as a system that has `field` in a folder's status reports
    them: those named in `bits` with that value, every other with 0."""
    _scans_report(monkeypatch, lambda entry: SimpleNamespace(**{field: bits.get(entry.name, 0)}))


@pytest.mark.parametrize("platform_name", ["darwin", "linux", "wsl2"])
def test_a_name_that_begins_with_a_dot_is_hidden_on_a_mac_and_on_linux(
    tmp_path: Path, platform_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in (".config", ".agents", "Documents", "not.hidden"):
        (tmp_path / name).mkdir()
    browser = DirectoryBrowser(platform_name=platform_name, home=tmp_path)
    monkeypatch.setattr(browser, "_children_of", lambda _parent: [])

    assert _hidden_by_name(browser) == {
        ".agents": True,
        ".config": True,
        "Documents": False,
        "not.hidden": False,
    }


def test_on_windows_a_name_that_begins_with_a_dot_is_an_ordinary_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explorer shows `.vscode` like any folder: Windows hides by an
    attribute, not by a name."""
    for name in (".vscode", "AppData", "Documents"):
        (tmp_path / name).mkdir()
    monkeypatch.setattr(directory_browser, "_windows_drive_roots", lambda: [])
    _a_system_whose_folders_have(
        monkeypatch, "st_file_attributes", {"AppData": WINDOWS_HIDDEN | WINDOWS_DIRECTORY}
    )
    browser = DirectoryBrowser(platform_name="windows", home=tmp_path)

    assert _hidden_by_name(browser) == {".vscode": False, "AppData": True, "Documents": False}


def test_on_a_mac_the_hidden_flag_hides_a_folder_as_in_finder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`~/Library` has no dot in its name: macOS hides it with a flag."""
    for name in ("Library", "Documents"):
        (tmp_path / name).mkdir()
    _a_system_whose_folders_have(monkeypatch, "st_flags", {"Library": stat.UF_HIDDEN})
    browser = DirectoryBrowser(platform_name="darwin", home=tmp_path)
    monkeypatch.setattr(browser, "_children_of", lambda _parent: [])

    assert _hidden_by_name(browser) == {"Documents": False, "Library": True}


@pytest.mark.parametrize(
    ("platform_name", "field", "bit"),
    [
        ("linux", "st_flags", stat.UF_HIDDEN),
        ("wsl2", "st_flags", stat.UF_HIDDEN),
        ("windows", "st_flags", stat.UF_HIDDEN),
        ("darwin", "st_file_attributes", WINDOWS_HIDDEN),
        ("linux", "st_file_attributes", WINDOWS_HIDDEN),
    ],
)
def test_each_system_goes_by_its_own_mark_and_no_other(
    tmp_path: Path, platform_name: str, field: str, bit: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "Marked").mkdir()
    monkeypatch.setattr(directory_browser, "_windows_drive_roots", lambda: [])
    _a_system_whose_folders_have(monkeypatch, field, {"Marked": bit})
    browser = DirectoryBrowser(platform_name=platform_name, home=tmp_path)
    monkeypatch.setattr(browser, "_children_of", lambda _parent: [])

    assert _hidden_by_name(browser) == {"Marked": False}


@pytest.mark.parametrize("platform_name", ["darwin", "windows"])
def test_a_hidden_mark_that_cannot_be_read_hides_nothing(
    tmp_path: Path, platform_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The folder's status can't be read when the mark is asked for, as on
    a share that stopped answering after the scan: the folder is shown like
    any other."""
    (tmp_path / "Documents").mkdir()

    def unreadable(_entry: os.DirEntry[str]) -> object:
        raise PermissionError(13, "Permission denied")

    _scans_report(monkeypatch, unreadable)
    monkeypatch.setattr(directory_browser, "_windows_drive_roots", lambda: [])
    browser = DirectoryBrowser(platform_name=platform_name, home=tmp_path)
    monkeypatch.setattr(browser, "_children_of", lambda _parent: [])

    assert _hidden_by_name(browser) == {"Documents": False}


def test_on_windows_a_folder_whose_status_cannot_be_read_is_not_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The look that tells a junction from a folder takes a status it can't
    read for a link, and a link is never listed. So such a folder is not
    asked about a hidden mark at all, and where every look fails, the home
    folder's included, a Windows computer lists no roots."""
    for name in ("Documents", "Locked"):
        (tmp_path / name).mkdir()

    class WindowsOs:
        name = "nt"

        def __getattr__(self, attribute: str) -> object:
            return getattr(os, attribute)

        def lstat(self, path: str | os.PathLike[str]) -> object:
            if Path(path).name == "Locked":
                raise PermissionError(13, "Permission denied")
            return os.lstat(path)

    monkeypatch.setattr(directory_browser, "os", WindowsOs())
    monkeypatch.setattr(directory_browser, "_windows_drive_roots", lambda: [])
    browser = DirectoryBrowser(platform_name="windows", home=tmp_path)

    assert _hidden_by_name(browser) == {"Documents": False}


def test_a_folder_gone_since_the_scan_has_no_mark(tmp_path: Path) -> None:
    (tmp_path / "gone").mkdir()
    with os.scandir(tmp_path) as scan:
        [entry] = list(scan)
    (tmp_path / "gone").rmdir()

    assert directory_browser._entry_has(entry, "st_flags", stat.UF_HIDDEN) is False
    assert directory_browser._entry_has(entry, "st_file_attributes", WINDOWS_HIDDEN) is False


def test_the_mark_is_the_scans_own_and_costs_no_look_at_each_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Windows the scan of a folder already holds each entry's
    attributes. A listing of many folders reads the mark from there, once
    for each, and asks nothing more of a slow share."""
    for number in range(50):
        (tmp_path / f"folder {number:02}").mkdir()
    read: list[str] = []

    def status(entry: os.DirEntry[str]) -> object:
        read.append(entry.name)
        hidden = WINDOWS_HIDDEN if entry.name.endswith("7") else 0
        return SimpleNamespace(st_file_attributes=hidden | WINDOWS_DIRECTORY)

    _scans_report(monkeypatch, status)
    monkeypatch.setattr(directory_browser, "_windows_drive_roots", lambda: [])
    browser = DirectoryBrowser(platform_name="windows", home=tmp_path)

    marks = _hidden_by_name(browser)

    assert sorted(name for name, hidden in marks.items() if hidden) == [
        "folder 07",
        "folder 17",
        "folder 27",
        "folder 37",
        "folder 47",
    ]
    assert sorted(read) == sorted(marks) and len(marks) == 50


@pytest.mark.skipif(sys.platform != "darwin", reason="the hidden flag is macOS's")
def test_a_real_mac_reports_the_flag_chflags_hidden_sets(tmp_path: Path) -> None:
    for name in ("Library", "Documents"):
        (tmp_path / name).mkdir()
    os.chflags(tmp_path / "Library", stat.UF_HIDDEN)
    browser = DirectoryBrowser(platform_name="darwin", home=tmp_path)

    assert _hidden_by_name(browser) == {"Documents": False, "Library": True}


@pytest.mark.skipif(sys.platform != "win32", reason="the hidden attribute is Windows'")
def test_a_real_windows_reports_the_attribute_explorer_goes_by(tmp_path: Path) -> None:
    import ctypes

    for name in ("AppData", ".vscode", "Documents"):
        (tmp_path / name).mkdir()
    assert ctypes.windll.kernel32.SetFileAttributesW(str(tmp_path / "AppData"), WINDOWS_HIDDEN)
    browser = DirectoryBrowser(platform_name="windows", home=tmp_path)

    assert _hidden_by_name(browser) == {".vscode": False, "AppData": True, "Documents": False}


def test_a_folder_inside_a_hidden_folder_is_not_hidden_for_that(tmp_path: Path) -> None:
    (tmp_path / ".config" / "app").mkdir(parents=True)
    browser = DirectoryBrowser(platform_name="linux", home=tmp_path)
    roots = browser.list_directories(None, None)
    home = browser.list_directories(roots.browse_id, roots.home_ref)
    [config] = home.entries
    assert config.hidden is True

    inside = browser.list_directories(roots.browse_id, config.directory_ref)

    assert [(entry.name, entry.hidden) for entry in inside.entries] == [("app", False)]
    # The folder being listed is where the person is, hidden or not.
    assert inside.current is not None and inside.current.hidden is False


def test_hidden_folders_keep_their_place_in_the_order_and_the_pages(tmp_path: Path) -> None:
    """The listing says what is hidden and leaves nothing out, so a folder
    chooser can show hidden folders again without asking again."""
    for name in ("b", ".a", "C", ".d"):
        (tmp_path / name).mkdir()
    browser = DirectoryBrowser(platform_name="linux", home=tmp_path)
    roots = browser.list_directories(None, None)

    listing = browser.list_directories(roots.browse_id, roots.home_ref)

    assert [(entry.name, entry.hidden) for entry in listing.entries] == [
        (".a", True),
        (".d", True),
        ("b", False),
        ("C", False),
    ]


def test_a_real_computer_names_its_own_home_folder_first_among_its_roots() -> None:
    """Nothing stands in here: the system the tests run on (CI runs them on
    Linux, macOS and Windows), the account's own home folder, its own disks
    and every look at them. It is what the folder chooser opens in, and an
    app from before `home_ref` is taken to list it first. Only the roots are
    looked at: nothing inside the home folder is read."""
    try:
        account_home = Path.home()
    except RuntimeError:
        pytest.skip("this account has no home folder")
    if not os.path.isdir(account_home) or not os.access(account_home, os.R_OK | os.X_OK):
        pytest.skip("this account's home folder is not one it can open")
    home = os.path.realpath(account_home)
    browser = DirectoryBrowser()

    roots = browser.list_directories(None, None)

    assert roots.entries, "this computer lists no roots at all"
    first = roots.entries[0]
    assert first.path == home
    assert roots.home_ref == first.directory_ref
    assert first.hidden is False


@pytest.mark.parametrize("platform_name", ["darwin", "linux", "wsl2", "windows"])
def test_the_roots_name_the_home_folder_among_them(
    tmp_path: Path, platform_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home" / "ada"
    home.mkdir(parents=True)
    disk = tmp_path / "disk"
    disk.mkdir()
    monkeypatch.setattr(directory_browser, "_windows_drive_roots", lambda: [disk])
    browser = DirectoryBrowser(platform_name=platform_name, home=home)
    monkeypatch.setattr(browser, "_children_of", lambda _parent: [disk])
    monkeypatch.setattr(browser, "_linux_user_mounts", lambda: [disk])

    roots = browser.list_directories(None, None)

    assert sorted(entry.name for entry in roots.entries) == ["ada", "disk"]
    [home_entry] = [entry for entry in roots.entries if entry.name == "ada"]
    assert roots.home_ref == home_entry.directory_ref
    assert home_entry.path == str(home.resolve())


def test_a_home_folder_that_is_a_link_is_named_by_its_real_place(tmp_path: Path) -> None:
    real = tmp_path / "data" / "u"
    real.mkdir(parents=True)
    link = tmp_path / "home-u"
    try:
        link.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("this account can't make links")
    browser = DirectoryBrowser(platform_name="linux", home=link)

    roots = browser.list_directories(None, None)

    [home_entry] = [entry for entry in roots.entries if entry.path == str(real.resolve())]
    assert roots.home_ref == home_entry.directory_ref


def test_roots_without_the_home_folder_name_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    disk = tmp_path / "disk"
    disk.mkdir()
    browser = DirectoryBrowser(platform_name="linux", home=tmp_path / "gone")
    monkeypatch.setattr(browser, "_linux_user_mounts", lambda: [disk])

    roots = browser.list_directories(None, None)

    assert [entry.name for entry in roots.entries] == ["disk"]
    assert roots.home_ref is None


def test_only_the_roots_name_a_home_folder(tmp_path: Path) -> None:
    (tmp_path / "Documents").mkdir()
    browser = DirectoryBrowser(platform_name="linux", home=tmp_path)
    roots = browser.list_directories(None, None)

    listing = browser.list_directories(roots.browse_id, roots.home_ref)

    assert listing.home_ref is None


def test_a_root_is_never_hidden_whatever_its_name(tmp_path: Path) -> None:
    """A home folder like `/var/lib/.service-home` is where the chooser
    starts, not a folder to leave out."""
    home = tmp_path / ".home"
    home.mkdir()
    browser = DirectoryBrowser(platform_name="linux", home=home)

    roots = browser.list_directories(None, None)

    [home_entry] = [entry for entry in roots.entries if entry.directory_ref == roots.home_ref]
    assert home_entry.name == ".home"
    assert home_entry.hidden is False


@pytest.mark.asyncio
async def test_the_computer_sends_both_with_a_listing(tmp_path: Path) -> None:
    (tmp_path / ".config").mkdir()
    (tmp_path / "Documents").mkdir()
    config = ShimConfig(
        session_id=None,
        machine_id="machine-1",
        allowed_root=tmp_path / "unused-global-root",
        audit_log_path=tmp_path / "audit.log",
    )
    audit = AuditWriter(config.audit_log_path, b"a" * 32, machine_id=config.machine_id)
    daemon = ShimDaemon(config, token_store=object(), audit=audit)
    daemon._directory_browser = DirectoryBrowser(platform_name="linux", home=tmp_path)
    daemon._granted_capabilities = frozenset({"directory_browse"})

    roots = await daemon._handle(
        DirectoryListRequestMessage(id="roots", ts=now_ts(), payload=DirectoryListRequestPayload())
    )
    assert isinstance(roots, DirectoryListResponseMessage)
    home_ref = roots.payload.home_ref
    assert home_ref is not None
    listing = await daemon._handle(
        DirectoryListRequestMessage(
            id="home",
            ts=now_ts(),
            payload=DirectoryListRequestPayload(
                browse_id=roots.payload.browse_id, directory_ref=home_ref
            ),
        )
    )
    assert isinstance(listing, DirectoryListResponseMessage)

    sent = json.loads(dump_message(listing))["payload"]
    assert [(entry["name"], entry["hidden"]) for entry in sent["entries"]] == [
        (".config", True),
        ("Documents", False),
    ]
    assert sent["home_ref"] is None
    sent_roots = json.loads(dump_message(roots))["payload"]
    assert sent_roots["home_ref"] == home_ref
    # The home folder, and any disk this machine has mounted.
    assert {entry["hidden"] for entry in sent_roots["entries"]} == {False}


def test_a_listing_without_either_still_reads_as_one() -> None:
    """A listing from an app that sends neither: nothing hidden, no home
    folder named."""
    payload = DirectoryListResponsePayload.model_validate(
        {
            "browse_id": "browse-1",
            "current": None,
            "parent_ref": None,
            "entries": [{"directory_ref": "ref-1", "name": "ada", "path": "/home/ada"}],
            "next_cursor": None,
            "truncated": False,
            "expires_at": 1.0,
        }
    )

    assert payload.home_ref is None
    assert [entry.hidden for entry in payload.entries] == [False]
