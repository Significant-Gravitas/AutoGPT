from __future__ import annotations

import os
import re
import shutil
import subprocess
import uuid
from collections.abc import Generator
from pathlib import Path

import pytest

from autogpt_local_executor import doctor, handlers, install, keychain
from autogpt_local_executor.auth import KeychainTokenStore
from autogpt_local_executor.computer_use import concealed
from autogpt_local_executor.config import ShimConfig, environment_variable


@pytest.fixture(autouse=True)
def _clipboard_tools_looked_up_afresh(monkeypatch: pytest.MonkeyPatch) -> None:
    """Have every test look wl-paste and xclip up for itself: the shim keeps
    their paths once found (concealed._clipboard_tool), and the path one
    test's stand-in for shutil.which gave would stand in for the next's."""
    monkeypatch.setattr(concealed, "_clipboard_tool_paths", {})


@pytest.fixture(autouse=True)
def _away_from_the_real_file_keys(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep every test from the file fallback of whoever runs the tests: its
    audit and recording keys, and their lock, in AUTOGPT_SHIM_FALLBACK_DIR,
    by default ~/.autogpt-local-executor, and the passphrase that reads
    them, which their shell may export. A test that reached them used a real
    key in place of the one it set up, and failed, or wrote to their home.
    The folder is a new one of the test's own, outside its tmp_path, which
    tests list. A test that needs either variable sets it."""
    monkeypatch.setenv("AUTOGPT_SHIM_FALLBACK_DIR", str(tmp_path_factory.mktemp("fallback")))
    monkeypatch.delenv("AUTOGPT_SHIM_KEYCHAIN_PASSPHRASE", raising=False)


# The store's own look, which every test is kept from but the ones that ask
# for it (the_real_look_for_a_start), and the run of macOS's keychain tool
# (the_real_keychain_tool).
_LOOK_FOR_A_START = KeychainTokenStore.look_for_a_start
_RUN_SECURITY = keychain._run_security


@pytest.fixture(autouse=True)
def _away_from_the_real_keychain_at_a_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every test's `start` from asking the keychain of whoever runs
    the tests whether a sign-in is kept, and from macOS's own keychain
    tool.

    A start looks for its sign-in before it builds its daemon
    (cli._end_where_no_sign_in_is_kept), and most tests of a start put a
    daemon of their own in the real one's place and leave the token store
    as it is. With the real look, such a test read the keychain of the
    person or the runner (their own sign-in for the hosted AutoGPT, where
    the test's settings name no other), moved one an earlier version kept
    there, and then ended as "no sign-in" wherever the keychain answered,
    without its daemon ever running. Here a start is told that a sign-in
    is kept and reads nothing, so it goes on to its daemon as it did. A
    test of the look itself asks for the_real_look_for_a_start, and gives
    it a keychain of its own.

    The tool (keychain._run_security) deletes an item by its two names
    from the login keychain of whoever runs it: a test that got as far as
    the real one on a Mac would delete that person's own item. Every test
    is refused it, and one that means it to be run puts its own in."""

    def refused(arguments: list[str]) -> object:
        raise AssertionError(f"a test reached macOS's real keychain tool: {arguments}")

    monkeypatch.setattr(KeychainTokenStore, "look_for_a_start", lambda _store: True)
    monkeypatch.setattr(keychain, "_run_security", refused)


@pytest.fixture
def the_real_look_for_a_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """The store's own look for a sign-in at a start, for a test of it: the
    test stands in for the keychain itself."""
    monkeypatch.setattr(KeychainTokenStore, "look_for_a_start", _LOOK_FOR_A_START)


@pytest.fixture
def the_real_keychain_tool() -> object:
    """The package's own run of macOS's keychain tool, handed to a test
    that puts its own `subprocess.run` under it: it is put back in no
    test's way, so nothing else in that test can reach the tool."""
    return _RUN_SECURITY


@pytest.fixture(autouse=True)
def _away_from_the_shells_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every test from the settings whoever runs the tests has exported
    for their own shim: each AUTOGPT_SHIM_* variable that sets a config
    field (AUTOGPT_SHIM_ENABLE_HARDWARE, AUTOGPT_SHIM_MAX_CONCURRENT and the
    rest). A config a test builds reads them, so a test that expects a
    default, or a setting to be off, failed in that person's shell and
    passed everywhere else. A test that means one to be read sets it.

    In whatever letter case it was exported: pydantic-settings reads a
    variable's name in any, and Linux and macOS keep
    `autogpt_shim_enable_shell` as a variable of its own, which clearing
    AUTOGPT_SHIM_ENABLE_SHELL left in place. tests/test_shell_settings.py
    holds this to every field."""
    settings = {environment_variable(field).upper() for field in ShimConfig.model_fields}
    for name in [name for name in os.environ if name.upper() in settings]:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _away_from_an_installed_cua_driver(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep every test's daemon and doctor from the cua-driver installed
    beside the tests: CI installs the computer-use extra, and a computer
    may have one on PATH. Computer use is on unless something turns it off,
    so a daemon a test builds with nothing set looks for the driver, and
    one that finds it starts it: the real one, on the machine that runs
    the tests, for each of hundreds of tests that mean nothing of it (on
    macOS to ask it for the permissions as well).

    A config that names no driver (`cua_driver_path`) finds none here, as
    on a computer without one. A test that names one gets it, as does one
    that makes its own bridge or patches the look itself
    (driver.find_driver_binary), which this leaves alone."""
    nowhere = str(tmp_path_factory.mktemp("no-driver") / "cua-driver")
    bridge = handlers.CuaDriverBridge

    def a_bridge(*, binary: object = None, **more: object) -> object:
        return bridge(binary=binary or nowhere, **more)  # type: ignore[arg-type]

    monkeypatch.setattr(handlers, "CuaDriverBridge", a_bridge)
    look = doctor.find_driver_binary
    monkeypatch.setattr(doctor, "find_driver_binary", lambda named=None: look(named or nowhere))


@pytest.fixture(autouse=True)
def _away_from_the_real_service_manager(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every test from launchd, systemd and Task Scheduler. `autogpt-shim
    uninstall` stops the autostart service through them, and here that would
    be the service of whoever runs the tests. A test that means to reach one,
    for a service of its own, passes the real runner itself."""

    def reached(argv: object, timeout: float) -> None:
        raise AssertionError(f"a test reached the real service manager: {argv}")

    monkeypatch.setattr(install, "run_command", reached)


@pytest.fixture(autouse=True)
def _away_from_the_real_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every test from opening a browser. A sign-in opens one on its
    page (`auth`, and `connect` where there is a screen), and here that is
    the browser of whoever runs the tests, on their own desktop, with a
    tab for each test that got that far. A test of the sign-in stands in
    for the browser itself, which replaces this.

    It fails the test with pytest's own failure, which is no Exception: a
    sign-in that fails for any other reason is caught and said in words
    (cli._cmd_auth, connect), and an AssertionError would be said so too,
    by a test that then passed."""

    def opened(address: object, *more: object, **named: object) -> bool:
        pytest.fail(f"a test opened a real browser: {address}")

    monkeypatch.setattr("webbrowser.open", opened)


# ── The account's own home, of whoever runs the tests ────────────────────────

# The variables that say where an account's own folders are. A test that
# leaves one changed sends every test after it there.
_WHERE_THE_ACCOUNT_IS = (
    "HOME",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "XDG_CONFIG_HOME",
    "XDG_STATE_HOME",
    "XDG_DATA_HOME",
    "XDG_CACHE_HOME",
    "XDG_RUNTIME_DIR",
)
# The two of them the program reads to find its config and the entry it
# writes for systemd (XDG_CONFIG_HOME), and its logs (XDG_STATE_HOME).
_NAMES_ANOTHER_FOLDER = ("XDG_CONFIG_HOME", "XDG_STATE_HOME")
# The names the program gives an entry that starts it at login.
_AN_ENTRY_OF_OURS = re.compile(r"autogpt-shim|co\.agpt\.shim|net\.autogpt\.shim")
_BEFORE = pytest.StashKey[tuple[dict[str, "str | None"], frozenset[tuple[str, int, int]]]]()


def _unit_folders() -> list[Path]:
    """The folders the service managers read this account's entries from,
    as the account has them when the tests start: systemd's, under
    XDG_CONFIG_HOME where that is set and under the home folder, and
    launchd's."""
    try:
        home = Path.home()
    except RuntimeError:
        return []
    config = os.environ.get("XDG_CONFIG_HOME")
    folders = [home / ".config" / "systemd" / "user", home / "Library" / "LaunchAgents"]
    if config:
        folders.insert(0, Path(config) / "systemd" / "user")
    return list(dict.fromkeys(folders))


_UNIT_FOLDERS = _unit_folders()


def _entries_of_ours() -> frozenset[tuple[str, int, int]]:
    """Each entry of the program's in the account's real unit folders, and
    in the folders that enable one (`default.target.wants`): its path,
    when it was last written, and its size. And each of those unit folders
    that is there at all, by its path alone: a folder a test made is in
    the way of the next thing that makes it."""
    found: set[tuple[str, int, int]] = set()
    for folder in _UNIT_FOLDERS:
        try:
            inside = [folder, *(each for each in folder.iterdir() if each.name.endswith(".wants"))]
        except OSError:
            continue
        found.add((str(folder), 0, 0))
        for where in inside:
            try:
                listed = list(os.scandir(where))
            except OSError:
                continue
            for entry in listed:
                if _AN_ENTRY_OF_OURS.search(entry.name):
                    told = entry.stat(follow_symlinks=False)
                    found.add((entry.path, told.st_mtime_ns, told.st_size))
    return frozenset(found)


@pytest.fixture(autouse=True)
def _away_from_the_folders_the_shell_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every test from the config and state folders the shell of
    whoever runs the tests names. A test asks for a path under a home
    folder of its own (`linux_systemd_unit_path(tmp_path)`), and where
    XDG_CONFIG_HOME is set the answer is under that variable's folder
    instead: the real one. GitHub's Linux runners set it, so a test that
    wrote "its" unit file wrote `autogpt-shim.service` into the runner's
    own `~/.config/systemd/user`, on every run, and would do the same on a
    developer's computer that has it set. A test that means one of the
    two to be read sets it."""
    for name in _NAMES_ANOTHER_FOLDER:
        monkeypatch.delenv(name, raising=False)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item: pytest.Item) -> Generator[None, None, None]:
    # Before any fixture of the test's own is set up, and compared with
    # what is there once every one of them is torn down.
    item.stash[_BEFORE] = (
        {name: os.environ.get(name) for name in _WHERE_THE_ACCOUNT_IS},
        _entries_of_ours(),
    )
    return (yield)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item: pytest.Item) -> Generator[None, None, None]:
    """Fail, by its name, a test that leaves the account's own home other
    than it found it: one of the variables that say where it is, or an
    entry of the program's in the real unit folders.

    A variable is put back, so that the tests after it are not sent where
    it pointed. An entry is not removed: it is in the real home of whoever
    runs the tests, and is named for them to look at.

    A unit folder a test made, and left, is named as well: that folder,
    left by a test that enabled a unit of real systemd's, is what failed a
    later test in CI.

    What this can't see: a file written and removed again within one
    test; anything written elsewhere under the real home (a config file,
    a log, the program's own folder, which the fixture above this file's
    other guards keeps tests from); an entry under another name; what a
    service manager keeps that is no file (a job that is loaded, a job
    turned off); and a variable a test changed and its own fixture put
    back."""
    failed = False
    try:
        result = yield
    except BaseException:
        failed = True
        raise
    finally:
        left = _left_other_than_found(item)
        if left and not failed:
            raise AssertionError(
                f"{item.nodeid} left the home of whoever runs the tests other than it found "
                f"it: {'; '.join(left)}"
            )
    return result


def _left_other_than_found(item: pytest.Item) -> list[str]:
    before = item.stash.get(_BEFORE, None)
    if before is None:
        return []
    variables, entries = before
    left: list[str] = []
    for name, value in variables.items():
        now = os.environ.get(name)
        if now == value:
            continue
        left.append(f"{name} was {value!r} and is {now!r} (put back)")
        if value is None:
            del os.environ[name]
        else:
            os.environ[name] = value
    after = _entries_of_ours()
    for path in sorted({path for path, _written, _size in entries ^ after}):
        there = any(path == found for found, _written, _size in after)
        was = any(path == found for found, _written, _size in entries)
        how = "changed" if there and was else ("written" if there else "removed")
        left.append(f"{path} was {how}")
    return left


@pytest.fixture
def real_systemd_unit() -> Generator[Path, None, None]:
    """The file of a throwaway unit for the account's real systemd, for a
    test that asks the real one (it passes the real runner itself, and
    runs only where that is expected). Nothing is written to it yet.

    Whatever the test did with the unit, also where it failed half way,
    this takes back: the unit is stopped and disabled, its file removed,
    systemd told to read its units again, and the folders that enabling it
    made in the account's real config home removed. `systemctl --user
    enable` puts its link in `~/.config/systemd/user/default.target.wants`
    and makes each folder on the way; `disable` takes the link away and
    leaves `~/.config/systemd/user`."""
    systemctl = shutil.which("systemctl")
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if systemctl is None or not runtime:
        pytest.skip("no systemd user manager, or no XDG_RUNTIME_DIR to keep a throwaway unit in")

    def told(*words: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [systemctl, "--user", *words],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=120,
            check=False,
        )

    if told("show-environment").returncode != 0:
        pytest.skip("no systemd user manager to ask")
    # The user manager reads units from here too, and it is gone at logout.
    units = Path(runtime) / "systemd" / "user"
    made = _folders_not_there_yet(
        [units, *(folder for folder in _UNIT_FOLDERS if folder.parent.name == "systemd")]
    )
    units.mkdir(parents=True, exist_ok=True)
    unit_file = units / f"autogpt-shim-test-{uuid.uuid4().hex[:12]}.service"
    try:
        yield unit_file
    finally:
        told("disable", "--now", unit_file.name)
        unit_file.unlink(missing_ok=True)
        told("daemon-reload")
        told("reset-failed", unit_file.name)
        for folder in made:
            try:
                folder.rmdir()
            except OSError:
                pass  # not made after all, or something else is in it now


def _folders_not_there_yet(folders: list[Path]) -> list[Path]:
    """Each of these folders that isn't there, with `default.target.wants`
    in it and its parents up to the first that is: deepest first, as they
    are removed."""
    missing: list[Path] = []
    for folder in folders:
        each = folder / "default.target.wants"
        while not each.exists() and each != each.parent:
            if each not in missing:
                missing.append(each)
            each = each.parent
    return sorted(missing, key=lambda folder: len(folder.parts), reverse=True)
