from __future__ import annotations

import os

import pytest

from autogpt_local_executor import install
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
