"""A test doesn't see the settings exported in the shell that runs it.

ShimConfig reads every AUTOGPT_SHIM_* variable that names one of its
settings. A person who exports one to run their own shim
(AUTOGPT_SHIM_ENABLE_HARDWARE=true, AUTOGPT_SHIM_MAX_CONCURRENT=2) then had
tests fail that pass everywhere else: one that expects a default, or that a
setting is off, built its config and got theirs. Each test starts without
those variables now (tests/conftest.py), and one that means a config to
read a variable sets it.

In whatever letter case they were exported: pydantic-settings reads a
variable's name in any, and Linux and macOS keep `autogpt_shim_enable_shell`
as a variable of its own beside AUTOGPT_SHIM_ENABLE_SHELL. Only the
upper-case names were cleared.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from autogpt_local_executor.config import HOSTED_PLATFORM_URL, ShimConfig, environment_variable


def _letter_cases(name: str) -> tuple[str, str, str]:
    """`name` as a shell could export it: as documented, in lower case, and
    with capitals. Windows takes them for one variable."""
    return name, name.lower(), name.title()


# Every setting's variable, in each letter case, with a value none of them
# takes for a default and most can't read at all.
_EXPORTED = {
    name: "left-by-a-shell"
    for field in ShimConfig.model_fields
    for name in _letter_cases(environment_variable(field))
}


@pytest.fixture(scope="module", autouse=True)
def _a_shell_that_exports_every_setting() -> Iterator[None]:
    """In the environment before any test here starts, as a shell's are
    before pytest does: a module's fixture is set up ahead of each test's."""
    before = {name: os.environ.get(name) for name in _EXPORTED}
    os.environ.update(_EXPORTED)
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _config(tmp_path: Path) -> ShimConfig:
    return ShimConfig(
        allowed_root=tmp_path, audit_log_path=tmp_path / "audit.log", machine_id="test-machine"
    )


def test_no_settings_variable_reaches_a_test() -> None:
    assert len(_EXPORTED) == 3 * len(ShimConfig.model_fields) > 30
    assert [name for name in _EXPORTED if name in os.environ] == []


def test_a_variable_in_another_letter_case_does_not_reach_a_test_either(tmp_path: Path) -> None:
    """`autogpt_shim_enable_shell=true` in a person's shell on Linux turned
    the shell on in every config a test built, when it was off unless asked
    for. It is on unless turned off now, and the same variable set to
    false would turn it off in every one."""
    lowered = environment_variable("enable_shell").lower()
    assert lowered == "autogpt_shim_enable_shell" and lowered in _EXPORTED
    left = [name for name in os.environ if name.upper() == lowered.upper()]

    assert left == []
    assert _config(tmp_path).enable_shell is True


def test_the_config_reads_a_variable_in_any_letter_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Which is why each of them has to be cleared."""
    monkeypatch.setenv(environment_variable("max_concurrent").lower(), "3")
    # Off, which is not what a config with nothing set has.
    monkeypatch.setenv(environment_variable("enable_shell").title(), "false")

    config = _config(tmp_path)

    assert config.max_concurrent == 3
    assert config.enable_shell is False


def test_a_config_a_test_builds_has_the_defaults(tmp_path: Path) -> None:
    config = _config(tmp_path)

    assert config.enable_hardware is False
    assert config.enable_shell is True
    assert config.enable_computer_use is True
    assert config.max_concurrent == ShimConfig.model_fields["max_concurrent"].default
    assert config.platform_url == HOSTED_PLATFORM_URL


def test_a_test_that_sets_a_variable_has_it_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(environment_variable("max_concurrent"), "3")

    assert _config(tmp_path).max_concurrent == 3
