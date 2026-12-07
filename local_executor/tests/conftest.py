from __future__ import annotations

import os

import pytest

from autogpt_local_executor import doctor, handlers, install, macos_grants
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
def _away_from_what_macos_allows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every test from asking the real macOS what it allows: a daemon
    that goes without a permission asks afresh, by a process of its own,
    for as long as it runs (macos_grants.look_within). Here such a look
    could not be made, which changes nothing, unless a test says what it
    finds."""

    async def no_look(seconds: float, driver: str | None = None) -> None:
        return None

    monkeypatch.setattr(macos_grants, "look_within", no_look)


@pytest.fixture(autouse=True)
def _away_from_the_real_service_manager(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every test from launchd, systemd and Task Scheduler. `autogpt-shim
    uninstall` stops the autostart service through them, and here that would
    be the service of whoever runs the tests. A test that means to reach one,
    for a service of its own, passes the real runner itself."""

    def reached(argv: object, timeout: float) -> None:
        raise AssertionError(f"a test reached the real service manager: {argv}")

    monkeypatch.setattr(install, "run_command", reached)
