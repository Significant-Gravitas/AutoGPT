"""The one switch for tasks: the rollout flag, or the user's stored test arm."""

import asyncio
import os
from unittest.mock import AsyncMock, MagicMock

import pytest

import backend.util.feature_flag.posthog as ph
from backend.copilot.tasks import gating
from backend.data.experiments import Experiment
from backend.util.feature_flag import Flag, account_arms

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


@pytest.fixture(autouse=True)
def test_flag_defined(mocker):
    """PostHog defines both flags unless a test says otherwise."""
    return mocker.patch.object(
        gating,
        "defined_flag_keys",
        return_value=frozenset(
            {Experiment.EXPERT_TASKS.value, Flag.EXPERT_TASKS.value}
        ),
    )


@pytest.fixture(autouse=True)
def posthog_configured(mocker):
    """PostHog has a key unless a test says otherwise."""
    return mocker.patch.object(gating, "flags_configured", return_value=True)


def _flag(mocker, enabled: bool | Exception) -> AsyncMock:
    read = (
        AsyncMock(side_effect=enabled)
        if isinstance(enabled, Exception)
        else AsyncMock(return_value=enabled)
    )
    mocker.patch.object(gating, "is_feature_enabled", read)
    return read


def _answer(arm: str | None | Exception) -> AsyncMock:
    if isinstance(arm, Exception):
        return AsyncMock(side_effect=arm)
    return AsyncMock(return_value=None if arm is None else MagicMock(variant=arm))


def _stored_arm(mocker, arm: str | None | Exception) -> AsyncMock:
    """The arm the first switch check enrols the user in (``assign``)."""
    return _arms(mocker, assigned=arm)


def _arms(
    mocker,
    *,
    assigned: str | None | Exception = None,
    stored: str | None | Exception = None,
) -> AsyncMock:
    """``assign`` answers *assigned*; the read-only lookup answers *stored*.
    Returns ``assign``; ``.stored`` on it is the lookup."""
    assign = _answer(assigned)
    assign.stored = _answer(stored)
    store = MagicMock(assign=assign, get_experiment_assignment=assign.stored)
    mocker.patch.object(gating, "experiments_db", return_value=store)
    return assign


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


async def test_an_arm_read_that_never_answers_reads_as_off_in_time(mocker):
    """A stuck database manager must not hold a turn: the read gives up."""
    mocker.patch.object(gating, "_ARM_READ_TIMEOUT_S", 0.05)
    _flag(mocker, False)
    read = _stored_arm(mocker, None)
    read.side_effect = _never_answers

    # hang-cap: generous; without the read's own limit this never returns.
    async with asyncio.timeout(10):
        assert await gating.tasks_enabled(USER) is False
        assert await gating.on_tasks_test_arm(USER) is False
    # Not kept: the next call reads again.
    assert read.await_count == 2


async def _never_answers(*_args: object) -> None:
    await asyncio.Event().wait()


@pytest.mark.parametrize("defined", [frozenset(), frozenset({"another-flag"})])
async def test_no_arm_is_read_while_posthog_has_no_test_flag(
    mocker, test_flag_defined, defined
):
    """Nobody can hold an arm of a flag that does not exist: no query is spent."""
    test_flag_defined.return_value = defined
    _flag(mocker, False)
    read = _stored_arm(mocker, "on")

    assert await gating.tasks_enabled(USER) is False
    assert await gating.on_tasks_test_arm(USER) is False
    read.assert_not_awaited()


async def test_the_arm_is_read_while_posthog_cannot_tell_yet(mocker, test_flag_defined):
    test_flag_defined.return_value = None
    _flag(mocker, False)
    _stored_arm(mocker, "on")

    assert await gating.tasks_enabled(USER) is True


async def test_before_the_flag_is_created_it_is_off_without_asking_posthog(
    mocker, test_flag_defined
):
    """A flag the definitions lack would be asked of PostHog's server on a turn."""
    test_flag_defined.return_value = frozenset({Experiment.EXPERT_TASKS.value})
    flag = _flag(mocker, True)
    _stored_arm(mocker, None)

    assert await gating.tasks_enabled(USER) is False
    assert await gating.tasks_group(USER) is None
    flag.assert_not_awaited()


@pytest.mark.parametrize("configured, defined", [(True, None), (False, None)])
async def test_the_flag_is_read_while_absence_cannot_be_known(
    mocker, test_flag_defined, posthog_configured, configured, defined
):
    """Before the definitions load, or on a stack with no PostHog key (where a
    test account's own arm may turn it on), the flag is read as before."""
    posthog_configured.return_value = configured
    test_flag_defined.return_value = defined
    flag = _flag(mocker, True)

    assert await gating.tasks_enabled(USER) is True
    flag.assert_awaited_once()


async def test_the_flag_is_read_when_the_definitions_cannot_be_listed(
    mocker, test_flag_defined
):
    test_flag_defined.side_effect = RuntimeError("PostHog is down")
    flag = _flag(mocker, True)

    assert await gating.tasks_enabled(USER) is True
    flag.assert_awaited_once()


async def test_the_dev_override_turns_it_on_before_the_flag_is_created(
    monkeypatch, mocker, test_flag_defined
):
    test_flag_defined.return_value = frozenset()
    monkeypatch.setenv("FORCE_FLAG_EXPERT_TASKS", "true")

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


@pytest.mark.parametrize(
    "defined, may_be_on",
    [
        (frozenset(), False),
        (frozenset({"another-flag"}), False),
        (frozenset({"expert-tasks"}), True),
        (frozenset({Experiment.EXPERT_TASKS.value}), True),
        (None, True),
    ],
)
def test_tasks_may_be_on_for_someone_only_while_either_flag_may_exist(
    test_flag_defined, defined, may_be_on
):
    """A job over every account asks this first, so with neither flag in
    PostHog it spends no query."""
    test_flag_defined.return_value = defined

    assert gating.tasks_may_be_on() is may_be_on


def test_the_dev_override_means_tasks_may_be_on(monkeypatch, test_flag_defined):
    test_flag_defined.return_value = frozenset()
    monkeypatch.setenv("FORCE_FLAG_EXPERT_TASKS", "true")

    assert gating.tasks_may_be_on() is True


def test_tasks_may_be_on_when_the_flags_cannot_be_listed(test_flag_defined):
    test_flag_defined.side_effect = RuntimeError("PostHog is down")

    assert gating.tasks_may_be_on() is True


def test_with_no_posthog_key_tasks_are_on_for_nobody(
    test_flag_defined, posthog_configured
):
    """Self-hosted and local stacks have no PostHog key: no flag can be on and
    nobody can be enrolled, so the pass over every account spends no query."""
    posthog_configured.return_value = False
    test_flag_defined.return_value = None

    assert gating.tasks_may_be_on() is False


async def test_with_no_posthog_key_no_arm_is_read(
    mocker, test_flag_defined, posthog_configured
):
    posthog_configured.return_value = False
    test_flag_defined.return_value = None
    _flag(mocker, False)
    read = _stored_arm(mocker, "on")

    assert await gating.tasks_enabled(USER) is False
    read.assert_not_awaited()


def test_with_no_posthog_key_the_dev_override_still_turns_tasks_on(
    monkeypatch, posthog_configured
):
    posthog_configured.return_value = False
    monkeypatch.setenv("FORCE_FLAG_EXPERT_TASKS", "true")

    assert gating.tasks_may_be_on() is True


async def test_the_first_switch_check_enrols_the_account_in_the_test_group(mocker):
    """An account is bucketed the first time anything asks whether tasks are
    on for it, the way backend-decided experiments assign at their decision
    point; PostHog's release conditions say who may be bucketed."""
    _flag(mocker, False)
    assign = _arms(mocker, assigned="control")

    assert await gating.tasks_enabled(USER) is False
    assign.assert_awaited_once_with(USER, Experiment.EXPERT_TASKS)
    assign.stored.assert_not_awaited()


async def test_an_account_with_the_flag_on_is_never_enrolled(mocker):
    _flag(mocker, True)
    assign = _arms(mocker, assigned="control")

    assert await gating.tasks_enabled(USER) is True
    assert await gating.tasks_group(USER) == "flag"
    assign.assert_not_awaited()


@pytest.mark.parametrize(
    "flag, assigned, stored, group",
    [
        (False, "on", None, "on"),
        (False, "control", None, None),
        (False, None, None, None),
        (True, None, None, "flag"),
        (True, None, "control", "flag"),
        # Enrolled before the flag reached the account: still in the test.
        (True, None, "on", "on"),
    ],
)
async def test_the_group_tasks_are_on_through(mocker, flag, assigned, stored, group):
    _flag(mocker, flag)
    _arms(mocker, assigned=assigned, stored=stored)

    assert await gating.tasks_group(USER) == group


@pytest.mark.parametrize(
    "flag, assigned, stored",
    [
        (RuntimeError("flag read"), "on", None),
        (False, ConnectionError("no manager"), None),
    ],
)
async def test_the_group_is_none_on_any_error_and_never_raises(
    mocker, flag, assigned, stored
):
    _flag(mocker, flag)
    _arms(mocker, assigned=assigned, stored=stored)

    assert await gating.tasks_group(USER) is None


async def test_a_failed_lookup_of_a_flag_accounts_arm_reads_as_the_flag(mocker):
    _flag(mocker, True)
    _arms(mocker, stored=ConnectionError("no manager"))

    assert await gating.tasks_group(USER) == "flag"


@pytest.mark.parametrize("user_id", [None, ""])
async def test_no_user_has_no_group(mocker, user_id):
    flag = _flag(mocker, True)

    assert await gating.tasks_group(user_id) is None
    flag.assert_not_awaited()


async def test_the_group_is_kept_for_a_minute_and_a_failed_read_is_not(mocker):
    flag = _flag(mocker, False)
    _arms(mocker, assigned=ConnectionError("no manager"))
    assert await gating.tasks_group(USER) is None

    _arms(mocker, assigned="on")
    assert await gating.tasks_group(USER) == "on"
    assert await gating.tasks_group(USER) == "on"
    assert flag.await_count == 2


async def test_with_no_posthog_key_nobody_is_in_a_group(mocker, posthog_configured):
    posthog_configured.return_value = False
    _flag(mocker, False)
    assign = _arms(mocker, assigned="on")

    assert await gating.tasks_group(USER) is None
    assign.assert_not_awaited()


@pytest.fixture
def test_stack(mocker, posthog_configured, test_flag_defined):
    """A stack with no PostHog key whose test accounts may turn tasks on for
    themselves (``TEST_ACCOUNT_FLAGS``), as the journeys stack does."""
    posthog_configured.return_value = False
    test_flag_defined.return_value = None
    mocker.patch.object(ph, "is_configured", return_value=False)
    mocker.patch.object(
        account_arms.settings.config, "test_account_flags", ["expert-tasks"]
    )


@pytest.mark.parametrize("arm, on", [("on", True), ("control", False), (None, False)])
async def test_on_a_test_stack_the_stored_arm_is_read_without_posthog(
    mocker, test_stack, arm, on
):
    _flag(mocker, False)
    assign = _arms(mocker, assigned="on", stored=arm)

    assert await gating.tasks_enabled(USER) is on
    assert await gating.on_tasks_test_arm(USER) is on
    # Nobody can be enrolled without PostHog: the arm is read, never assigned.
    assign.stored.assert_awaited_once_with(USER, Experiment.EXPERT_TASKS)
    assign.assert_not_awaited()


def test_on_a_test_stack_tasks_may_be_on_so_the_email_pass_runs(test_stack):
    assert gating.tasks_may_be_on() is True


@pytest.mark.parametrize("arm, group", [("on", "on"), ("control", None)])
async def test_on_a_test_stack_an_on_arm_is_the_test_group(
    mocker, test_stack, arm, group
):
    _flag(mocker, False)
    _arms(mocker, stored=arm)

    assert await gating.tasks_group(USER) == group


async def test_with_posthog_configured_test_account_flags_change_nothing(
    mocker, test_flag_defined
):
    """Production reads PostHog: listing the flag there turns no arm read on."""
    test_flag_defined.return_value = frozenset()
    mocker.patch.object(ph, "is_configured", return_value=True)
    mocker.patch.object(
        account_arms.settings.config, "test_account_flags", ["expert-tasks"]
    )
    _flag(mocker, False)
    assign = _arms(mocker, assigned="on", stored="on")

    assert gating.tasks_may_be_on() is False
    assert await gating.tasks_enabled(USER) is False
    assign.assert_not_awaited()
    assign.stored.assert_not_awaited()
