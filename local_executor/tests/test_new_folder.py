"""Making a folder from the folder chooser (DIRECTORY_CREATE_REQUEST): the
one thing the control connection can change on a disk.

What it may make is one new folder, of one name, inside a folder the chooser
has open. Most of these tests try to get it to make something else."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from autogpt_local_executor import daemon as daemon_module
from autogpt_local_executor import directory_browser, folder_names, fsops
from autogpt_local_executor.audit import AuditWriter, SessionAuditWriter
from autogpt_local_executor.config import ShimConfig
from autogpt_local_executor.daemon import ShimDaemon
from autogpt_local_executor.directory_browser import (
    CANNOT_MAKE_FOLDERS_HERE,
    COULD_NOT_MAKE_FOLDER,
    FOLDER_CANNOT_BE_OPENED,
    MAX_FOLDERS_MADE_PER_BROWSE,
    TOO_MANY_FOLDERS_MADE,
    DirectoryBrowseError,
    DirectoryBrowser,
)
from autogpt_local_executor.protocol import (
    DirectoryCreateRequestMessage,
    DirectoryCreateRequestPayload,
    DirectoryCreateResponseMessage,
    DirectoryListRequestMessage,
    DirectoryListRequestPayload,
    DirectoryListResponseMessage,
    ErrorCode,
    ErrorMessage,
    dump_message,
    now_ts,
    parse_message,
)

PLATFORMS = ["darwin", "linux", "wsl2", "windows"]
# Names every system these tests run on can hold, so that a test of what one
# system refuses and another takes can make the folder wherever it runs.
ON_A_WINDOWS_DISK = sys.platform == "win32"


def _everything_under(folder: Path) -> set[str]:
    """Every folder, file and link under `folder`, to see that a refused
    try left the disk as it was."""
    return {str(path.relative_to(folder)) for path in folder.rglob("*")}


def _a_chooser(
    home: Path, monkeypatch: pytest.MonkeyPatch, platform_name: str = "linux"
) -> tuple[DirectoryBrowser, str, str]:
    """A browser with a folder chooser open in `home`: the browse, and the
    reference of the open folder."""
    monkeypatch.setattr(directory_browser, "_windows_drive_roots", lambda: [])
    browser = DirectoryBrowser(platform_name=platform_name, home=home)
    monkeypatch.setattr(browser, "_children_of", lambda _parent: [])
    roots = browser.list_directories(None, None)
    assert roots.home_ref is not None
    return browser, roots.browse_id, roots.home_ref


def _refused(
    browser: DirectoryBrowser, browse_id: str, ref: Any, name: str
) -> DirectoryBrowseError:
    with pytest.raises(DirectoryBrowseError) as refusal:
        browser.create_directory(browse_id, ref, name)
    return refusal.value


# ── What it makes ────────────────────────────────────────────────────────────


def test_it_makes_one_folder_in_the_open_folder_and_answers_with_its_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    (home / "Documents").mkdir(parents=True)
    browser, browse_id, home_ref = _a_chooser(home, monkeypatch)
    before = _everything_under(tmp_path)

    made = browser.create_directory(browse_id, home_ref, "Reports")

    assert _everything_under(tmp_path) - before == {os.path.join("home", "Reports")}
    assert (home / "Reports").is_dir() and not any((home / "Reports").iterdir())
    assert (made.name, made.path, made.hidden) == (
        "Reports",
        str((home / "Reports").resolve()),
        False,
    )
    # The entry is one the same chooser can open and use at once.
    opened = browser.list_directories(browse_id, made.directory_ref)
    assert opened.current is not None and opened.current.path == made.path
    assert opened.parent_ref == home_ref
    assert browser.resolve(browse_id, made.directory_ref) == (home / "Reports").resolve()
    # And the one a listing of the open folder gives it.
    listed = browser.list_directories(browse_id, home_ref)
    assert {entry.name: entry.directory_ref for entry in listed.entries} == {
        "Documents": listed.entries[0].directory_ref,
        "Reports": made.directory_ref,
    }


def test_a_folder_is_made_in_a_folder_further_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "Projects" / "Site").mkdir(parents=True)
    browser, browse_id, home_ref = _a_chooser(tmp_path, monkeypatch)
    [projects] = browser.list_directories(browse_id, home_ref).entries
    [site] = browser.list_directories(browse_id, projects.directory_ref).entries

    made = browser.create_directory(browse_id, site.directory_ref, "drafts")

    assert made.path == str((tmp_path / "Projects" / "Site" / "drafts").resolve())
    assert (tmp_path / "Projects" / "Site" / "drafts").is_dir()


def test_the_spaces_around_a_name_are_not_part_of_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    browser, browse_id, home_ref = _a_chooser(tmp_path, monkeypatch)

    made = browser.create_directory(browse_id, home_ref, "  Tax 2026 \t")

    assert made.name == "Tax 2026"
    assert [path.name for path in tmp_path.iterdir()] == ["Tax 2026"]


def test_a_folder_made_hidden_by_its_name_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Linux takes a name that begins with a dot, and hides the folder: the
    chooser opens it all the same, and its entry says what it is."""
    browser, browse_id, home_ref = _a_chooser(tmp_path, monkeypatch, "linux")

    made = browser.create_directory(browse_id, home_ref, ".drafts")

    assert (made.name, made.hidden) == (".drafts", True)


# ── Names: one name, never a path ────────────────────────────────────────────


@pytest.mark.parametrize("platform_name", PLATFORMS)
@pytest.mark.parametrize(
    "name",
    [
        "a/b",
        "a\\b",
        "../escape",
        "..\\escape",
        "../../escape",
        "/escape",
        "\\escape",
        "C:\\escape",
        "sub/",
        "/",
        "\\",
        "./here",
        "~/escape",
    ],
)
def test_a_name_with_a_separator_makes_nothing_anywhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform_name: str, name: str
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    browser, browse_id, home_ref = _a_chooser(home, monkeypatch, platform_name)
    before = _everything_under(tmp_path)

    refusal = _refused(browser, browse_id, home_ref, name)

    assert (refusal.code, refusal.message) == ("DIRECTORY_NAME_INVALID", folder_names.SEPARATOR)
    assert _everything_under(tmp_path) == before
    assert not (tmp_path / "escape").exists() and not Path("/escape").exists()


@pytest.mark.parametrize("platform_name", PLATFORMS)
@pytest.mark.parametrize(
    ("name", "sentence"),
    [
        (".", folder_names.DOTS),
        ("..", folder_names.DOTS),
        (" .. ", folder_names.DOTS),
        ("", folder_names.EMPTY),
        ("   ", folder_names.EMPTY),
        ("\t", folder_names.EMPTY),
        ("Docu\u200bments", folder_names.HIDDEN_CHARACTER),
        ("gpj.\u202etxt", folder_names.HIDDEN_CHARACTER),
        ("a\x00b", folder_names.HIDDEN_CHARACTER),
        ("a\nb", folder_names.HIDDEN_CHARACTER),
        ("a\tb", folder_names.HIDDEN_CHARACTER),
        ("x" * 256, folder_names.TOO_LONG),
    ],
)
def test_a_name_no_system_takes_is_refused_in_words_and_touches_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform_name: str, name: str, sentence: str
) -> None:
    browser, browse_id, home_ref = _a_chooser(tmp_path, monkeypatch, platform_name)

    refusal = _refused(browser, browse_id, home_ref, name)

    assert (refusal.code, refusal.message) == ("DIRECTORY_NAME_INVALID", sentence)
    assert _everything_under(tmp_path) == set()


@pytest.mark.parametrize(
    ("platform_name", "name", "sentence"),
    [
        # A leading dot: refused on a Mac, as Finder refuses it.
        ("darwin", ".drafts", folder_names.LEADING_DOT),
        ("linux", ".drafts", None),
        ("wsl2", ".drafts", None),
        ("windows", ".drafts", None),
        # A colon, which Finder shows as a slash and Windows keeps for itself.
        ("darwin", "9:30 call", folder_names.COLON),
        ("windows", "9:30 call", folder_names.WINDOWS),
        ("linux", "9:30 call", None),
        # Windows' device names, whatever follows the first dot.
        ("windows", "CON", folder_names.WINDOWS),
        ("windows", "nul.txt", folder_names.WINDOWS),
        ("windows", "Com1", folder_names.WINDOWS),
        ("windows", "LPT9.old", folder_names.WINDOWS),
        ("windows", "aux .txt", folder_names.WINDOWS),
        ("linux", "CON", None),
        ("darwin", "nul.txt", None),
        # The characters Windows keeps for itself.
        ("windows", "a<b", folder_names.WINDOWS),
        ("windows", "a>b", folder_names.WINDOWS),
        ("windows", 'a"b', folder_names.WINDOWS),
        ("windows", "a|b", folder_names.WINDOWS),
        ("windows", "a?b", folder_names.WINDOWS),
        ("windows", "a*b", folder_names.WINDOWS),
        ("linux", "a?b", None),
        ("darwin", "a*b", None),
        # A dot at the end, which Windows would drop without a word.
        ("windows", "Reports.", folder_names.WINDOWS),
        ("linux", "Reports.", None),
        # As long as a name may be, counted the system's way: Windows counts
        # letters, the others bytes.
        ("windows", "é" * 255, None),
        ("windows", "é" * 256, folder_names.TOO_LONG),
        ("linux", "é" * 127, None),
        ("linux", "é" * 128, folder_names.TOO_LONG),
        ("darwin", "é" * 128, folder_names.TOO_LONG),
        ("linux", "x" * 255, None),
        # Ordinary names with a dot or a space in them.
        ("windows", "Q3 reports v1.2", None),
        ("darwin", "Q3 reports v1.2", None),
        ("windows", "console", None),
    ],
)
def test_each_system_refuses_the_names_it_does_not_take_and_no_others(
    platform_name: str, name: str, sentence: str | None
) -> None:
    assert folder_names.refusal(name, platform_name) == sentence


@pytest.mark.parametrize(
    ("platform_name", "name", "sentence"),
    [
        ("darwin", ".drafts", folder_names.LEADING_DOT),
        ("darwin", "9:30 call", folder_names.COLON),
        ("windows", "9:30 call", folder_names.WINDOWS),
        ("windows", "nul.txt", folder_names.WINDOWS),
        ("windows", "a*b", folder_names.WINDOWS),
        ("windows", "Reports.", folder_names.WINDOWS),
    ],
)
def test_a_name_its_system_refuses_touches_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform_name: str, name: str, sentence: str
) -> None:
    browser, browse_id, home_ref = _a_chooser(tmp_path, monkeypatch, platform_name)

    refusal = _refused(browser, browse_id, home_ref, name)

    assert (refusal.code, refusal.message) == ("DIRECTORY_NAME_INVALID", sentence)
    assert _everything_under(tmp_path) == set()


@pytest.mark.parametrize("platform_name", ["linux", "wsl2", "windows"])
def test_a_name_that_begins_with_a_dot_is_made_where_the_system_takes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform_name: str
) -> None:
    browser, browse_id, home_ref = _a_chooser(tmp_path, monkeypatch, platform_name)

    made = browser.create_directory(browse_id, home_ref, ".drafts")

    assert made.name == ".drafts" and (tmp_path / ".drafts").is_dir()


@pytest.mark.parametrize(
    ("failure", "code", "sentence"),
    [
        (
            OSError(errno.ENAMETOOLONG, "File name too long"),
            "DIRECTORY_NAME_INVALID",
            folder_names.TOO_LONG,
        ),
        (
            PermissionError(errno.EACCES, "Permission denied"),
            "DIRECTORY_UNAVAILABLE",
            COULD_NOT_MAKE_FOLDER,
        ),
        (
            OSError(errno.ENOSPC, "No space left on device"),
            "DIRECTORY_UNAVAILABLE",
            COULD_NOT_MAKE_FOLDER,
        ),
        (
            OSError(errno.EROFS, "Read-only file system"),
            "DIRECTORY_UNAVAILABLE",
            COULD_NOT_MAKE_FOLDER,
        ),
    ],
)
def test_what_the_system_itself_refuses_is_said_in_words_too(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: OSError,
    code: str,
    sentence: str,
) -> None:
    """A full disk, a share mounted read-only, a path too long for it: the
    answer names no path and repeats nothing of the system's own message."""
    browser, browse_id, home_ref = _a_chooser(tmp_path, monkeypatch)

    def mkdir(*_args: Any, **_kwargs: Any) -> None:
        raise failure

    monkeypatch.setattr(os, "mkdir", mkdir)

    refusal = _refused(browser, browse_id, home_ref, "Reports")

    assert (refusal.code, refusal.message) == (code, sentence)
    assert str(tmp_path) not in refusal.message


# ── Nothing overwritten or taken over ────────────────────────────────────────


def test_a_folder_of_that_name_is_left_as_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "Reports").mkdir()
    (tmp_path / "Reports" / "q3.txt").write_text("kept", encoding="utf-8")
    browser, browse_id, home_ref = _a_chooser(tmp_path, monkeypatch)
    before = _everything_under(tmp_path)

    refusal = _refused(browser, browse_id, home_ref, "Reports")

    assert refusal.code == "DIRECTORY_EXISTS"
    assert refusal.message == "A folder named “Reports” is already here."
    assert _everything_under(tmp_path) == before
    assert (tmp_path / "Reports" / "q3.txt").read_text(encoding="utf-8") == "kept"


def test_a_file_of_that_name_is_left_as_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "notes").write_text("kept", encoding="utf-8")
    browser, browse_id, home_ref = _a_chooser(tmp_path, monkeypatch)

    refusal = _refused(browser, browse_id, home_ref, "notes")

    assert (refusal.code, refusal.message) == (
        "DIRECTORY_EXISTS",
        "A file named “notes” is already here.",
    )
    assert (tmp_path / "notes").read_text(encoding="utf-8") == "kept"


def _link_or_skip(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("this account can't make links")


# ── A link out of the folder ─────────────────────────────────────────────────


def test_a_name_that_is_a_link_out_of_the_folder_makes_nothing_where_it_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    outside = tmp_path / "outside"
    home.mkdir()
    outside.mkdir()
    _link_or_skip(home / "shortcut", outside)
    _link_or_skip(home / "nowhere", tmp_path / "not-there-yet")
    browser, browse_id, home_ref = _a_chooser(home, monkeypatch)
    before = _everything_under(tmp_path)

    to_a_folder = _refused(browser, browse_id, home_ref, "shortcut")
    to_nothing = _refused(browser, browse_id, home_ref, "nowhere")

    assert {to_a_folder.code, to_nothing.code} == {"DIRECTORY_EXISTS"}
    # A link is called neither a folder nor a file, whatever it points at.
    assert to_a_folder.message == "Something named “shortcut” is already here."
    assert to_nothing.message == "Something named “nowhere” is already here."
    assert _everything_under(tmp_path) == before
    assert not any(outside.iterdir())
    # The folder a dangling link names was not made for it.
    assert not (tmp_path / "not-there-yet").exists()


def test_a_link_put_in_the_open_folders_place_is_not_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The folder was real when it was listed. Since then something on the
    computer moved it away and left a link to somewhere else under its
    name."""
    home = tmp_path / "home"
    outside = tmp_path / "outside"
    (home / "Projects").mkdir(parents=True)
    outside.mkdir()
    browser, browse_id, home_ref = _a_chooser(home, monkeypatch)
    [projects] = browser.list_directories(browse_id, home_ref).entries
    (home / "Projects").rmdir()
    _link_or_skip(home / "Projects", outside)

    refusal = _refused(browser, browse_id, projects.directory_ref, "Reports")

    assert (refusal.code, refusal.message) == ("DIRECTORY_UNAVAILABLE", FOLDER_CANNOT_BE_OPENED)
    assert not any(outside.iterdir())


def test_a_folder_that_is_gone_makes_nothing_and_is_not_made_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No folder on the way is made for the new one: not even the one it was
    asked for in, removed since it was listed."""
    (tmp_path / "Projects").mkdir()
    browser, browse_id, home_ref = _a_chooser(tmp_path, monkeypatch)
    [projects] = browser.list_directories(browse_id, home_ref).entries
    (tmp_path / "Projects").rmdir()

    refusal = _refused(browser, browse_id, projects.directory_ref, "Reports")

    assert (refusal.code, refusal.message) == ("DIRECTORY_UNAVAILABLE", FOLDER_CANNOT_BE_OPENED)
    assert _everything_under(tmp_path) == set()


@pytest.mark.skipif(
    os.mkdir not in os.supports_dir_fd, reason="this system makes a folder by its path alone"
)
def test_a_link_put_there_after_the_last_look_is_not_followed_either(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The narrowest window: the folder passes every look, and is swapped
    for a link before the folder is made. It is made in the folder as it is
    opened, refusing a link, so nothing lands where the link points."""
    home = tmp_path / "home"
    outside = tmp_path / "outside"
    (home / "Projects").mkdir(parents=True)
    outside.mkdir()
    browser, browse_id, home_ref = _a_chooser(home, monkeypatch)
    [projects] = browser.list_directories(browse_id, home_ref).entries
    can_write = fsops.can_write_folder

    def can_write_then_swapped(path: Any) -> bool:
        answer = can_write(path)
        (home / "Projects").rmdir()
        (home / "Projects").symlink_to(outside, target_is_directory=True)
        return answer

    monkeypatch.setattr(fsops, "can_write_folder", can_write_then_swapped)

    refusal = _refused(browser, browse_id, projects.directory_ref, "Reports")

    assert (refusal.code, refusal.message) == ("DIRECTORY_UNAVAILABLE", COULD_NOT_MAKE_FOLDER)
    assert not any(outside.iterdir())


def _a_site_folder_with_a_twin_outside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[DirectoryBrowser, str, str, Path, Path]:
    """A chooser open in home/Projects/Site, and another Site folder in a
    place outside the home folder: where a link put in Projects' place
    would lead."""
    home = tmp_path / "home"
    outside = tmp_path / "outside"
    (home / "Projects" / "Site").mkdir(parents=True)
    (outside / "Site").mkdir(parents=True)
    browser, browse_id, home_ref = _a_chooser(home, monkeypatch)
    [projects] = browser.list_directories(browse_id, home_ref).entries
    [site] = browser.list_directories(browse_id, projects.directory_ref).entries
    return browser, browse_id, site.directory_ref, home, outside


def test_a_link_put_in_place_of_a_folder_above_is_not_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not the open folder but one above it: Projects was moved away and a
    link to another place, which has a Site folder of its own, left under
    its name. The open folder's path still names a folder, somewhere else."""
    browser, browse_id, site_ref, home, outside = _a_site_folder_with_a_twin_outside(
        tmp_path, monkeypatch
    )
    (home / "Projects").rename(tmp_path / "moved")
    _link_or_skip(home / "Projects", outside)

    refusal = _refused(browser, browse_id, site_ref, "Reports")

    assert (refusal.code, refusal.message) == ("DIRECTORY_UNAVAILABLE", FOLDER_CANNOT_BE_OPENED)
    assert not any((outside / "Site").iterdir())
    assert not any((tmp_path / "moved" / "Site").iterdir())


@pytest.mark.skipif(
    os.mkdir not in os.supports_dir_fd, reason="this system makes a folder by its path alone"
)
@pytest.mark.parametrize("pass_through", ["as the system has it", "by reading each folder"])
def test_a_link_put_above_after_the_last_look_is_not_followed_either(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pass_through: str
) -> None:
    """The narrowest window, one folder up: every look passes, and Projects
    is swapped for a link before the folder is made. Each part of the path
    is opened in turn and none through a link, so nothing lands in the
    other Site folder. Both ways a part is opened are held to it: the
    system's way of passing through a folder, and plain reading where it
    has none."""
    if pass_through == "by reading each folder":
        monkeypatch.setattr(directory_browser, "_TO_PASS_THROUGH", os.O_RDONLY)
    browser, browse_id, site_ref, home, outside = _a_site_folder_with_a_twin_outside(
        tmp_path, monkeypatch
    )
    can_write = fsops.can_write_folder

    def can_write_then_swapped(path: Any) -> bool:
        answer = can_write(path)
        (home / "Projects").rename(tmp_path / "moved")
        (home / "Projects").symlink_to(outside, target_is_directory=True)
        return answer

    monkeypatch.setattr(fsops, "can_write_folder", can_write_then_swapped)

    refusal = _refused(browser, browse_id, site_ref, "Reports")

    assert (refusal.code, refusal.message) == ("DIRECTORY_UNAVAILABLE", COULD_NOT_MAKE_FOLDER)
    assert not any((outside / "Site").iterdir())
    assert not any((tmp_path / "moved" / "Site").iterdir())


@pytest.mark.skipif(
    os.mkdir not in os.supports_dir_fd, reason="this system makes a folder by its path alone"
)
@pytest.mark.parametrize("pass_through", ["as the system has it", "by reading each folder"])
def test_a_folder_is_made_through_real_folders_either_way(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pass_through: str
) -> None:
    if pass_through == "by reading each folder":
        monkeypatch.setattr(directory_browser, "_TO_PASS_THROUGH", os.O_RDONLY)
    browser, browse_id, site_ref, home, _outside = _a_site_folder_with_a_twin_outside(
        tmp_path, monkeypatch
    )

    made = browser.create_directory(browse_id, site_ref, "Reports")

    assert made.path == str((home / "Projects" / "Site" / "Reports").resolve())
    assert (home / "Projects" / "Site" / "Reports").is_dir()


@pytest.mark.skipif(
    os.mkdir not in os.supports_dir_fd, reason="this system makes a folder by its path alone"
)
def test_no_opened_folder_is_left_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each part of the path is opened on the way: all of them are closed
    again, whether the folder is made or a link is met half way."""
    browser, browse_id, site_ref, home, outside = _a_site_folder_with_a_twin_outside(
        tmp_path, monkeypatch
    )
    opened: list[int] = []
    closed: list[int] = []
    real_open, real_close = os.open, os.close

    def counting_open(*args: Any, **kwargs: Any) -> int:
        opened.append(real_open(*args, **kwargs))
        return opened[-1]

    def counting_close(descriptor: int) -> None:
        closed.append(descriptor)
        real_close(descriptor)

    monkeypatch.setattr(os, "open", counting_open)
    monkeypatch.setattr(os, "close", counting_close)

    browser.create_directory(browse_id, site_ref, "Reports")
    (home / "Projects" / "Site").rename(tmp_path / "moved")
    (home / "Projects" / "Site").symlink_to(outside / "Site", target_is_directory=True)
    monkeypatch.setattr(directory_browser, "_same_place", lambda _found, _listed: True)
    monkeypatch.setattr(
        DirectoryBrowser, "_canonical_accessible_directory", lambda _self, path, **_more: path
    )
    _refused(browser, browse_id, site_ref, "More")

    assert opened and sorted(opened) == sorted(closed)
    assert not any((outside / "Site").iterdir())


# ── A folder that was made is answered as made ───────────────────────────────


def _the_look_fails_for(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Have the look at a folder of this name fail, as for a new folder on a
    share that stops answering the moment after the folder was made."""
    look = DirectoryBrowser._canonical_accessible_directory

    def look_or_fail(self: DirectoryBrowser, path: Path, **more: Any) -> Path:
        if Path(path).name == name:
            raise DirectoryBrowseError(
                "DIRECTORY_UNAVAILABLE", "The selected directory is not accessible"
            )
        return look(self, path, **more)

    monkeypatch.setattr(DirectoryBrowser, "_canonical_accessible_directory", look_or_fail)


def test_a_folder_that_was_made_is_answered_as_made_though_the_look_at_it_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    browser, browse_id, home_ref = _a_chooser(tmp_path, monkeypatch)
    look = DirectoryBrowser._canonical_accessible_directory
    _the_look_fails_for(monkeypatch, "Reports")

    made = browser.create_directory(browse_id, home_ref, "Reports")

    assert (made.name, made.path, made.hidden) == (
        "Reports",
        str(tmp_path.resolve() / "Reports"),
        False,
    )
    assert (tmp_path / "Reports").is_dir()
    # A second try is told the truth too: the folder is there.
    again = _refused(browser, browse_id, home_ref, "Reports")
    assert again.message == "A folder named “Reports” is already here."
    # Its reference is the one a listing gives the folder once it answers.
    monkeypatch.setattr(DirectoryBrowser, "_canonical_accessible_directory", look)
    listed = browser.list_directories(browse_id, home_ref)
    assert [(entry.name, entry.directory_ref) for entry in listed.entries] == [
        ("Reports", made.directory_ref)
    ]


def test_a_folder_made_though_the_look_failed_counts_as_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    browser, browse_id, home_ref = _a_chooser(tmp_path, monkeypatch)
    for number in range(MAX_FOLDERS_MADE_PER_BROWSE):
        _the_look_fails_for(monkeypatch, f"folder {number}")
        browser.create_directory(browse_id, home_ref, f"folder {number}")

    refusal = _refused(browser, browse_id, home_ref, "one more")

    assert refusal.code == "DIRECTORY_CREATE_LIMIT"
    assert len(list(tmp_path.iterdir())) == MAX_FOLDERS_MADE_PER_BROWSE


# ── A folder the account cannot write to ─────────────────────────────────────


@pytest.mark.skipif(
    sys.platform == "win32" or getattr(os, "geteuid", lambda: 1)() == 0,
    reason="needs an account that a folder's mode can keep out",
)
def test_nothing_is_made_in_a_folder_the_account_cannot_write_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "read-only").mkdir()
    browser, browse_id, home_ref = _a_chooser(tmp_path, monkeypatch)
    [read_only] = browser.list_directories(browse_id, home_ref).entries
    (tmp_path / "read-only").chmod(0o555)
    try:
        refusal = _refused(browser, browse_id, read_only.directory_ref, "Reports")

        assert (refusal.code, refusal.message) == (
            "DIRECTORY_UNAVAILABLE",
            CANNOT_MAKE_FOLDERS_HERE,
        )
        assert not any((tmp_path / "read-only").iterdir())
    finally:
        (tmp_path / "read-only").chmod(0o755)


@pytest.mark.parametrize("platform_name", PLATFORMS)
def test_the_system_is_not_asked_to_make_a_folder_where_the_account_cannot_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform_name: str
) -> None:
    browser, browse_id, home_ref = _a_chooser(tmp_path, monkeypatch, platform_name)
    monkeypatch.setattr(fsops, "can_write_folder", lambda _path: False)
    asked: list[Any] = []
    monkeypatch.setattr(os, "mkdir", lambda *args, **kwargs: asked.append(args))

    refusal = _refused(browser, browse_id, home_ref, "Reports")

    assert (refusal.code, refusal.message) == ("DIRECTORY_UNAVAILABLE", CANNOT_MAKE_FOLDERS_HERE)
    assert asked == []


# ── The computer's top level, and references that are not the chooser's ──────


def test_nothing_is_made_at_the_computers_top_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The top level is a list of the home folder and the disks, and has no
    reference: there is nothing to ask for a folder in."""
    browser, browse_id, _home_ref = _a_chooser(tmp_path, monkeypatch)

    for no_folder in (None, "", "/", str(tmp_path), "roots"):
        refusal = _refused(browser, browse_id, no_folder, "Reports")
        assert refusal.code == "DIRECTORY_REFERENCE_INVALID"

    assert _everything_under(tmp_path) == set()
    for field in ("directory_ref", "browse_id"):
        for empty in (None, ""):
            with pytest.raises(ValidationError):
                DirectoryCreateRequestPayload.model_validate(
                    {"browse_id": "b", "directory_ref": "r", "name": "Reports", field: empty}
                )


def test_a_path_is_not_taken_for_a_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    browser, browse_id, home_ref = _a_chooser(tmp_path, monkeypatch)
    home_path = browser.path_for(browse_id, home_ref)
    assert home_path is not None

    refusal = _refused(browser, browse_id, str(home_path), "Reports")

    assert refusal.code == "DIRECTORY_REFERENCE_INVALID"
    assert _everything_under(tmp_path) == set()


def test_a_reference_of_another_chooser_or_one_that_is_over_makes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [1_000.0]
    monkeypatch.setattr(directory_browser, "_windows_drive_roots", lambda: [])
    browser = DirectoryBrowser(platform_name="linux", home=tmp_path, now=lambda: clock[0])
    monkeypatch.setattr(browser, "_children_of", lambda _parent: [])
    one = browser.list_directories(None, None)
    other = browser.list_directories(None, None)
    assert one.home_ref is not None and other.home_ref is not None

    # Another chooser's reference, and a browse nobody opened.
    assert (
        _refused(browser, one.browse_id, other.home_ref, "a").code == "DIRECTORY_REFERENCE_INVALID"
    )
    assert (
        _refused(browser, "no-such-browse", one.home_ref, "b").code == "DIRECTORY_REFERENCE_INVALID"
    )
    # A chooser whose folder was used for a chat is over.
    browser.resolve_and_consume(other.browse_id, other.home_ref)
    assert (
        _refused(browser, other.browse_id, other.home_ref, "c").code
        == "DIRECTORY_REFERENCE_INVALID"
    )
    # So is one left open past its time, and one from before a reconnect.
    clock[0] += directory_browser.BROWSE_TTL_SECONDS + 1
    assert _refused(browser, one.browse_id, one.home_ref, "d").code == "DIRECTORY_REFERENCE_INVALID"
    again = browser.list_directories(None, None)
    browser.reset()
    assert (
        _refused(browser, again.browse_id, again.home_ref, "e").code
        == "DIRECTORY_REFERENCE_INVALID"
    )

    assert _everything_under(tmp_path) == set()


# ── How many ─────────────────────────────────────────────────────────────────


def test_one_chooser_makes_only_so_many_folders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    browser, browse_id, home_ref = _a_chooser(tmp_path, monkeypatch)
    for number in range(MAX_FOLDERS_MADE_PER_BROWSE):
        browser.create_directory(browse_id, home_ref, f"folder {number}")
    # A try that is refused is not counted: only what was made.
    _refused(browser, browse_id, home_ref, "folder 0")

    refusal = _refused(browser, browse_id, home_ref, "one more")

    assert (refusal.code, refusal.message) == ("DIRECTORY_CREATE_LIMIT", TOO_MANY_FOLDERS_MADE)
    assert len(list(tmp_path.iterdir())) == MAX_FOLDERS_MADE_PER_BROWSE
    # The chooser, opened again, makes folders again.
    again = browser.list_directories(None, None)
    assert again.home_ref is not None
    assert browser.create_directory(again.browse_id, again.home_ref, "one more").name == "one more"


def test_refused_tries_do_not_use_the_count_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    browser, browse_id, home_ref = _a_chooser(tmp_path, monkeypatch)
    for _ in range(MAX_FOLDERS_MADE_PER_BROWSE + 5):
        _refused(browser, browse_id, home_ref, "a/b")

    assert browser.create_directory(browse_id, home_ref, "Reports").name == "Reports"


# ── The request, on the control connection ───────────────────────────────────


def _control_daemon(tmp_path: Path, *granted: str) -> ShimDaemon:
    config = ShimConfig(
        session_id=None,
        machine_id="machine-1",
        allowed_root=tmp_path / "unused-global-root",
        audit_log_path=tmp_path / "audit.log",
    )
    audit = AuditWriter(config.audit_log_path, b"a" * 32, machine_id=config.machine_id)
    daemon = ShimDaemon(config, token_store=object(), audit=audit)
    home = tmp_path / "home"
    home.mkdir()
    daemon._directory_browser = DirectoryBrowser(platform_name="linux", home=home)
    daemon._granted_capabilities = frozenset(granted or ("directory_browse", "directory_create"))
    return daemon


async def _open_chooser(daemon: ShimDaemon) -> tuple[str, str]:
    roots = await daemon._handle(
        DirectoryListRequestMessage(id="roots", ts=now_ts(), payload=DirectoryListRequestPayload())
    )
    assert isinstance(roots, DirectoryListResponseMessage)
    assert roots.payload.home_ref is not None
    return roots.payload.browse_id, roots.payload.home_ref


def _make(browse_id: str, directory_ref: str, name: str, request_id: str = "make") -> Any:
    return DirectoryCreateRequestMessage(
        id=request_id,
        ts=now_ts(),
        payload=DirectoryCreateRequestPayload(
            browse_id=browse_id, directory_ref=directory_ref, name=name
        ),
    )


def _audited(daemon: ShimDaemon, op: str = "DIRECTORY_CREATE") -> list[dict[str, Any]]:
    lines = daemon.audit.path.read_text(encoding="utf-8").splitlines()
    return [record for record in map(json.loads, lines) if record["op"] == op]


@pytest.mark.asyncio
async def test_the_computer_makes_the_folder_and_writes_it_down(tmp_path: Path) -> None:
    daemon = _control_daemon(tmp_path)
    browse_id, home_ref = await _open_chooser(daemon)

    answer = await daemon._handle(_make(browse_id, home_ref, " Reports "))

    assert isinstance(answer, DirectoryCreateResponseMessage)
    sent = json.loads(dump_message(answer))
    home = (tmp_path / "home").resolve()
    assert sent["type"] == "DIRECTORY_CREATE_RESPONSE" and sent["id"] == "make"
    assert sent["payload"]["browse_id"] == browse_id
    assert {key: sent["payload"]["created"][key] for key in ("name", "path", "hidden")} == {
        "name": "Reports",
        "path": str(home / "Reports"),
        "hidden": False,
    }
    assert (home / "Reports").is_dir()
    [record] = _audited(daemon)
    assert record["request_id"] == "make"
    assert record["details"] == {
        "browse_id": browse_id,
        "parent": str(home),
        "name": " Reports ",
        "path": str(home / "Reports"),
    }
    # Its reference opens in the same chooser.
    opened = await daemon._handle(
        DirectoryListRequestMessage(
            id="open",
            ts=now_ts(),
            payload=DirectoryListRequestPayload(
                browse_id=browse_id, directory_ref=sent["payload"]["created"]["directory_ref"]
            ),
        )
    )
    assert isinstance(opened, DirectoryListResponseMessage)
    assert opened.payload.current is not None
    assert opened.payload.current.path == str(home / "Reports")


@pytest.mark.asyncio
async def test_a_made_folder_is_answered_and_written_down_as_made_though_the_look_at_it_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    daemon = _control_daemon(tmp_path)
    browse_id, home_ref = await _open_chooser(daemon)
    _the_look_fails_for(monkeypatch, "Reports")

    answer = await daemon._handle(_make(browse_id, home_ref, "Reports"))

    home = (tmp_path / "home").resolve()
    assert isinstance(answer, DirectoryCreateResponseMessage)
    assert answer.payload.created.path == str(home / "Reports")
    assert (home / "Reports").is_dir()
    [record] = _audited(daemon)
    assert record["details"]["path"] == str(home / "Reports")
    assert record["result"]["ok"] is True and record["result"]["error_code"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "code", "sentence"),
    [
        ("../escape", "DIRECTORY_NAME_INVALID", folder_names.SEPARATOR),
        ("", "DIRECTORY_NAME_INVALID", folder_names.EMPTY),
        ("Taken", "DIRECTORY_EXISTS", "A folder named “Taken” is already here."),
    ],
)
async def test_a_refused_try_is_answered_in_words_and_written_down_too(
    tmp_path: Path, name: str, code: str, sentence: str
) -> None:
    daemon = _control_daemon(tmp_path)
    (tmp_path / "home" / "Taken").mkdir()
    browse_id, home_ref = await _open_chooser(daemon)
    before = _everything_under(tmp_path) - {"audit.log"}

    answer = await daemon._handle(_make(browse_id, home_ref, name))

    assert isinstance(answer, ErrorMessage)
    assert (answer.payload.code, answer.payload.message) == (code, sentence)
    assert _everything_under(tmp_path) - {"audit.log"} == before
    [record] = _audited(daemon)
    assert record["details"] == {
        "browse_id": browse_id,
        "parent": str((tmp_path / "home").resolve()),
        "name": name,
    }
    assert record["result"]["ok"] is False and record["result"]["error_code"] == code


@pytest.mark.asyncio
async def test_a_reference_that_is_not_the_choosers_is_refused_and_written_down(
    tmp_path: Path,
) -> None:
    daemon = _control_daemon(tmp_path)
    browse_id, _home_ref = await _open_chooser(daemon)

    answer = await daemon._handle(_make(browse_id, str(tmp_path / "home"), "Reports"))

    assert isinstance(answer, ErrorMessage)
    assert answer.payload.code == ErrorCode.DIRECTORY_REFERENCE_INVALID
    assert not any((tmp_path / "home").iterdir())
    [record] = _audited(daemon)
    assert record["details"]["parent"] is None
    assert record["result"]["error_code"] == "DIRECTORY_REFERENCE_INVALID"


@pytest.mark.asyncio
async def test_only_so_much_of_a_long_name_is_written_down(tmp_path: Path) -> None:
    daemon = _control_daemon(tmp_path)
    browse_id, home_ref = await _open_chooser(daemon)

    answer = await daemon._handle(_make(browse_id, home_ref, "x" * 1024))

    assert isinstance(answer, ErrorMessage)
    assert answer.payload.message == folder_names.TOO_LONG
    [record] = _audited(daemon)
    assert record["details"]["name"] == "x" * daemon_module.MAX_AUDITED_FOLDER_NAME


@pytest.mark.asyncio
async def test_a_platform_that_was_not_granted_it_makes_nothing(tmp_path: Path) -> None:
    """A platform from before folders could be made is granted only what it
    knows. Asked all the same, the computer makes nothing and writes the try
    down."""
    daemon = _control_daemon(tmp_path, "directory_browse")
    browse_id, home_ref = await _open_chooser(daemon)

    answer = await daemon._handle(_make(browse_id, home_ref, "Reports"))

    assert isinstance(answer, ErrorMessage)
    assert answer.payload.code == ErrorCode.CAPABILITY_NOT_GRANTED
    assert answer.payload.details is not None
    assert answer.payload.details["required_capability"] == "directory_create"
    assert not any((tmp_path / "home").iterdir())
    [record] = _audited(daemon)
    assert record["result"]["error_code"] == "CAPABILITY_NOT_GRANTED"
    assert record["details"]["name"] == "Reports"


@pytest.mark.asyncio
async def test_a_chats_own_connection_makes_no_folder_this_way(tmp_path: Path) -> None:
    """Only the computer's own control connection takes the request, never a
    chat's: whatever a chat's connection was granted."""
    control = _control_daemon(tmp_path)
    browse_id, home_ref = await _open_chooser(control)
    config = control.config.model_copy(deep=True)
    config.session_id = "session-1"
    chat = ShimDaemon(
        config,
        token_store=object(),
        audit=SessionAuditWriter(control.audit, "session-1"),  # type: ignore[arg-type]
    )
    chat._directory_browser = control._directory_browser
    for granted in (("files", "shell"), ("files", "directory_browse", "directory_create")):
        chat._granted_capabilities = frozenset(granted)

        answer = await chat._handle(_make(browse_id, home_ref, "Reports"))

        assert isinstance(answer, ErrorMessage)
        assert answer.payload.code in {
            ErrorCode.CAPABILITY_NOT_GRANTED,
            ErrorCode.FEATURE_NOT_SUPPORTED,
        }
    assert not any((tmp_path / "home").iterdir())


@pytest.mark.asyncio
async def test_only_the_control_connection_says_it_can_make_folders(tmp_path: Path) -> None:
    control = _control_daemon(tmp_path)
    config = control.config.model_copy(deep=True)
    config.session_id = "session-1"
    chat = ShimDaemon(
        config,
        token_store=object(),
        audit=SessionAuditWriter(control.audit, "session-1"),  # type: ignore[arg-type]
    )

    assert "directory_create" in (await control._build_hello()).payload.capabilities
    assert "directory_create" not in (await chat._build_hello()).payload.capabilities


@pytest.mark.asyncio
async def test_a_folder_that_does_not_answer_is_said_so_and_written_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    daemon = _control_daemon(tmp_path)
    browse_id, home_ref = await _open_chooser(daemon)
    monkeypatch.setattr(daemon_module, "FOLDER_CHECK_SECONDS", 0.05)
    back = threading.Event()

    def away(self: DirectoryBrowser, *_args: Any) -> Any:
        back.wait(5)
        raise DirectoryBrowseError("DIRECTORY_UNAVAILABLE", "too late to matter")

    monkeypatch.setattr(DirectoryBrowser, "create_directory", away)
    try:
        answer = await asyncio.wait_for(
            daemon._handle(_make(browse_id, home_ref, "Reports")), timeout=5
        )
    finally:
        back.set()

    assert isinstance(answer, ErrorMessage)
    assert answer.payload.code == ErrorCode.DIRECTORY_UNAVAILABLE
    assert answer.payload.details == {"reason": "not_answering"}
    [record] = _audited(daemon)
    assert record["result"]["error_code"] == "DIRECTORY_UNAVAILABLE"
    assert record["details"]["name"] == "Reports"
    # The folder may still be made by the look that was given up on, and no
    # later line would say so.
    assert record["details"]["reason"] == "not_answering"
    assert record["details"]["may_still_be_made"] is True


# ── On the wire ──────────────────────────────────────────────────────────────


def _frame(payload: dict[str, Any]) -> str:
    return json.dumps(
        {"type": "DIRECTORY_CREATE_REQUEST", "id": "make", "ts": 1.0, "payload": payload}
    )


def test_the_request_carries_two_references_and_a_name_and_nothing_else() -> None:
    message = parse_message(
        _frame({"browse_id": "browse-1", "directory_ref": "ref-1", "name": "Reports"})
    )

    assert isinstance(message, DirectoryCreateRequestMessage)
    assert message.payload.model_dump() == {
        "browse_id": "browse-1",
        "directory_ref": "ref-1",
        "name": "Reports",
    }


@pytest.mark.parametrize(
    "more",
    [
        {"path": "/home/ada/Reports"},
        {"parent_path": "/home/ada"},
        {"parents": True},
        {"exist_ok": True},
        {"mode": 0o777},
    ],
)
def test_a_request_that_names_a_path_or_asks_for_more_is_not_one(more: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        parse_message(
            _frame({"browse_id": "browse-1", "directory_ref": "ref-1", "name": "Reports", **more})
        )


def test_a_name_longer_than_a_frame_may_carry_is_not_one() -> None:
    with pytest.raises(ValidationError):
        parse_message(
            _frame({"browse_id": "browse-1", "directory_ref": "ref-1", "name": "x" * 1025})
        )
