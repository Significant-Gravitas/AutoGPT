"""The one switch for tasks: the rollout flag, or the user's stored test arm."""

import os
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.copilot.tasks import gating
from backend.data.experiments import Experiment

USER = "7c1e2b3a-4d5f-4a6b-8c9d-0e1f2a3b4c5d"


@pytest.fixture(autouse=True)
def no_flag_overrides(monkeypatch: pytest.MonkeyPatch):
    """A developer's FORCE_FLAG_EXPERT_TASKS must not leak into these answers."""
    for name in list(os.environ):
        if name.startswith(("FORCE_FLAG_", "NEXT_PUBLIC_FORCE_FLAG_", "FORCE_ALL")):
            monkeypatch.delenv(name)
    gating.clear_tasks_enabled_cache()
    yield
    gating.clear_tasks_enabled_cache()


def _flag(mocker, enabled: bool | Exception) -> AsyncMock:
    read = (
        AsyncMock(side_effect=enabled)
        if isinstance(enabled, Exception)
        else AsyncMock(return_value=enabled)
    )
    mocker.patch.object(gating, "is_feature_enabled", read)
    return read


def _stored_arm(mocker, arm: str | None | Exception) -> AsyncMock:
    if isinstance(arm, Exception):
        read = AsyncMock(side_effect=arm)
    else:
        assignment = None if arm is None else MagicMock(variant=arm)
        read = AsyncMock(return_value=assignment)
    store = MagicMock(get_experiment_assignment=read)
    mocker.patch.object(gating, "experiments_db", return_value=store)
    return read


async def test_off_when_the_flag_is_off_and_no_arm_is_stored(mocker):
    _flag(mocker, False)
    _stored_arm(mocker, None)

    assert await gating.tasks_enabled(USER) is False


async def test_on_when_the_flag_is_on_without_reading_the_arm(mocker):
    _flag(mocker, True)
    arm = _stored_arm(mocker, "control")

    assert await gating.tasks_enabled(USER) is True
    arm.assert_not_awaited()


@pytest.mark.parametrize("arm, expected", [("on", True), ("control", False)])
async def test_a_stored_arm_turns_it_on_only_for_the_on_arm(mocker, arm, expected):
    _flag(mocker, False)
    read = _stored_arm(mocker, arm)

    assert await gating.tasks_enabled(USER) is expected
    read.assert_awaited_once_with(USER, Experiment.EXPERT_TASKS)


@pytest.mark.parametrize(
    "flag, arm",
    [(RuntimeError("flag read"), None), (False, ConnectionError("no manager"))],
)
async def test_any_error_reads_as_off_and_never_raises(mocker, flag, arm):
    _flag(mocker, flag)
    _stored_arm(mocker, arm)

    assert await gating.tasks_enabled(USER) is False


@pytest.mark.parametrize("user_id", [None, ""])
async def test_no_user_is_off_without_any_read(mocker, user_id):
    flag = _flag(mocker, True)
    arm = _stored_arm(mocker, "on")

    assert await gating.tasks_enabled(user_id) is False
    flag.assert_not_awaited()
    arm.assert_not_awaited()


async def test_an_answer_is_kept_for_a_minute_per_user(mocker):
    flag = _flag(mocker, False)
    _stored_arm(mocker, "on")

    assert await gating.tasks_enabled(USER) is True
    assert await gating.tasks_enabled(USER) is True
    assert flag.await_count == 1

    await gating.tasks_enabled("another-user")
    assert flag.await_count == 2


async def test_a_failed_arm_read_is_not_kept(mocker):
    _flag(mocker, False)
    _stored_arm(mocker, ConnectionError("no manager"))
    assert await gating.tasks_enabled(USER) is False

    _stored_arm(mocker, "on")
    assert await gating.tasks_enabled(USER) is True


async def test_the_dev_override_turns_it_on(monkeypatch, mocker):
    monkeypatch.setenv("FORCE_FLAG_EXPERT_TASKS", "true")
    arm = _stored_arm(mocker, None)

    assert await gating.tasks_enabled(USER) is True
    arm.assert_not_awaited()


@pytest.mark.parametrize(
    "arm, expected",
    [("on", True), ("control", False), (None, False), (ConnectionError(), False)],
)
async def test_the_arm_alone_is_read_without_the_flag(mocker, arm, expected):
    """What `/api/feature-flags` adds to its own reading of the flag."""
    flag = _flag(mocker, True)
    _stored_arm(mocker, arm)

    assert await gating.on_tasks_test_arm(USER) is expected
    flag.assert_not_awaited()


async def test_no_user_has_no_arm(mocker):
    arm = _stored_arm(mocker, "on")

    assert await gating.on_tasks_test_arm(None) is False
    arm.assert_not_awaited()


async def test_with_the_flag_off_a_task_hook_never_runs(mocker):
    """Flag off: every hook returns before its first task query."""
    _flag(mocker, False)
    _stored_arm(mocker, None)
    hook = AsyncMock(return_value="ran")

    assert await gating.run_task_hook(USER, hook, default="skipped") == "skipped"
    hook.assert_not_awaited()


async def test_with_the_flag_on_a_task_hook_runs(mocker):
    _flag(mocker, True)
    hook = AsyncMock(return_value="ran")

    assert await gating.run_task_hook(USER, hook, default="skipped") == "ran"
    hook.assert_awaited_once()


async def test_a_failing_task_hook_never_raises(mocker):
    _flag(mocker, True)
    hook = AsyncMock(side_effect=RuntimeError("database down"))

    assert await gating.run_task_hook(USER, hook, default=None) is None
