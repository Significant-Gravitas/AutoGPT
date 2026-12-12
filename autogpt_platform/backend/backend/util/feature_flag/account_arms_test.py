"""A flag a test account turns on for itself, on a stack with no PostHog.

The journeys stack has no PostHog, so no flag can be on for one account
there; ``TEST_ACCOUNT_FLAGS`` lists the flags an account may turn on with a
stored ``<flag>-test`` arm of "on".
"""

import asyncio
import os
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

import backend.util.feature_flag.posthog as ph
from backend.copilot.gate import active_mode, gate_mode
from backend.copilot.model import ChatSession, ChatSessionMetadata
from backend.data.experiments import Experiment
from backend.util.feature_flag import (
    Flag,
    account_arms,
    frontend,
    get_flag_variant,
    is_feature_enabled,
)
from backend.util.feature_flag.frontend import FrontendFlag, evaluate_frontend_flags
from backend.util.settings import Config

USER = "5b0c2a9e-3f4d-4e6a-9b7c-1d2e3f4a5b6c"
AUTO_MODE = Flag.COPILOT_AUTO_MODE


@pytest.fixture(autouse=True)
def no_flag_overrides(monkeypatch: pytest.MonkeyPatch):
    """A developer's FORCE_FLAG_* must not leak into these answers."""
    for name in list(os.environ):
        if name.startswith(("FORCE_FLAG_", "NEXT_PUBLIC_FORCE_FLAG_", "FORCE_ALL")):
            monkeypatch.delenv(name)
    account_arms.clear_cache()
    yield
    account_arms.clear_cache()


@pytest.fixture(autouse=True)
def posthog_configured(mocker):
    """No PostHog key, as on the journeys stack, unless a test says otherwise."""
    mocker.patch.object(ph, "get_flag_client", return_value=None)
    return mocker.patch.object(ph, "is_configured", return_value=False)


@pytest.fixture
def listed(mocker):
    """Set ``TEST_ACCOUNT_FLAGS``; empty, as by default, until a test calls it."""

    def set_flags(*flags: Flag) -> None:
        mocker.patch.object(
            account_arms.settings.config,
            "test_account_flags",
            [flag.value for flag in flags],
        )

    set_flags()
    return set_flags


def _stored_arm(mocker, arm: str | None | Exception) -> AsyncMock:
    """The account's stored arm of the flag's ``-test`` experiment."""
    read = (
        AsyncMock(side_effect=arm)
        if isinstance(arm, Exception)
        else AsyncMock(return_value=arm)
    )
    mocker.patch(
        "backend.data.db_accessors.experiments_db",
        return_value=MagicMock(get_stored_arm=read),
    )
    return read


def test_the_setting_is_empty_by_default():
    assert Config.model_fields["test_account_flags"].default == []


async def test_with_the_setting_empty_nothing_is_read_and_nothing_changes(
    mocker, listed
):
    read = _stored_arm(mocker, "on")

    assert await is_feature_enabled(AUTO_MODE, USER) is False
    assert await is_feature_enabled(Flag.EXPERT_TASKS, USER) is False
    assert account_arms.arm_may_turn_on(AUTO_MODE.value) is False
    read.assert_not_awaited()


@pytest.mark.parametrize("arm, on", [("on", True), ("control", False), (None, False)])
async def test_a_listed_flag_is_on_for_an_account_whose_arm_is_on(
    mocker, listed, arm, on
):
    listed(AUTO_MODE)
    read = _stored_arm(mocker, arm)

    assert await is_feature_enabled(AUTO_MODE, USER) is on
    read.assert_awaited_once_with(USER, "copilot-auto-mode-test")


async def test_a_flag_not_listed_is_never_read(mocker, listed):
    listed(Flag.EXPERT_TASKS)
    read = _stored_arm(mocker, "on")

    assert await is_feature_enabled(AUTO_MODE, USER) is False
    read.assert_not_awaited()


async def test_with_posthog_configured_the_setting_never_acts(
    mocker, listed, posthog_configured
):
    """Production reads flags from PostHog: the setting can never turn one on."""
    posthog_configured.return_value = True
    listed(AUTO_MODE)
    read = _stored_arm(mocker, "on")

    assert account_arms.arm_may_turn_on(AUTO_MODE.value) is False
    assert await is_feature_enabled(AUTO_MODE, USER) is False
    read.assert_not_awaited()


async def test_the_environment_override_still_wins(mocker, monkeypatch, listed):
    monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "false")
    listed(AUTO_MODE)
    read = _stored_arm(mocker, "on")

    assert await is_feature_enabled(AUTO_MODE, USER) is False
    read.assert_not_awaited()


async def test_an_answer_is_kept_for_a_minute_per_account_and_flag(mocker, listed):
    listed(AUTO_MODE, Flag.EXPERT_TASKS)
    read = _stored_arm(mocker, "on")

    assert await is_feature_enabled(AUTO_MODE, USER) is True
    assert await is_feature_enabled(AUTO_MODE, USER) is True
    assert read.await_count == 1

    await is_feature_enabled(Flag.EXPERT_TASKS, USER)
    await is_feature_enabled(AUTO_MODE, "another-user")
    assert read.await_count == 3


async def test_a_failed_read_reads_as_off_and_is_not_kept(mocker, listed):
    listed(AUTO_MODE)
    _stored_arm(mocker, ConnectionError("no database manager"))
    assert await is_feature_enabled(AUTO_MODE, USER) is False

    _stored_arm(mocker, "on")
    assert await is_feature_enabled(AUTO_MODE, USER) is True


async def test_a_read_that_never_answers_reads_as_off_in_time(mocker, listed):
    """A stuck database manager must not hold the turn that reads the flag."""
    mocker.patch.object(account_arms, "ARM_READ_TIMEOUT_S", 0.05)
    listed(AUTO_MODE)
    read = _stored_arm(mocker, None)
    read.side_effect = _never_answers

    # hang-cap: generous; without the read's own limit this never returns.
    async with asyncio.timeout(10):
        assert await is_feature_enabled(AUTO_MODE, USER) is False
        assert await is_feature_enabled(AUTO_MODE, USER) is False
    # Not kept: the second call read again.
    assert read.await_count == 2


async def _never_answers(*_args: object) -> None:
    await asyncio.Event().wait()


async def test_the_browser_is_served_the_flag_for_that_account(mocker, listed):
    listed(AUTO_MODE)
    _stored_arm(mocker, "on")
    # Another test may have kept a list of PostHog's flags: there is none here.
    frontend._defined_flags.cache_clear()

    served = await evaluate_frontend_flags(USER)

    assert served.flags[FrontendFlag.COPILOT_AUTO_MODE] is True


@pytest.mark.parametrize("arm, gate", [("on", "enforce"), ("control", "off")])
async def test_the_action_gate_reads_the_arm_as_every_boolean_reader_does(
    mocker, listed, arm, gate
):
    """The gate reads the flag as a variant (true or "enforce" holds calls for
    approval), so an account's arm reaches that read too: its chats get
    approval cards, as its mode selector and metering are on."""
    listed(AUTO_MODE)
    _stored_arm(mocker, arm)
    session = _web_chat()

    assert await get_flag_variant(AUTO_MODE, USER) is (arm == "on")
    assert await gate_mode(USER, session) == gate
    assert (await active_mode(USER, session) is not None) is (gate == "enforce")
    assert await is_feature_enabled(AUTO_MODE, USER) is (gate == "enforce")


async def test_with_posthog_configured_the_gate_never_reads_the_arm(
    mocker, listed, posthog_configured
):
    posthog_configured.return_value = True
    listed(AUTO_MODE)
    read = _stored_arm(mocker, "on")

    assert await gate_mode(USER, _web_chat()) == "off"
    read.assert_not_awaited()


def _web_chat() -> ChatSession:
    return ChatSession(
        session_id="session-1",
        user_id=USER,
        usage=[],
        started_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
        metadata=ChatSessionMetadata(origin="interactive"),
        messages=[],
    )


def test_the_tasks_flags_arm_is_the_tasks_test_group():
    """Gating reads the same row for ``expert-tasks``."""
    assert (
        account_arms.arm_key(Flag.EXPERT_TASKS.value) == Experiment.EXPERT_TASKS.value
    )
