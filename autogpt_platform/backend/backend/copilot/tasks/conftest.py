"""Shared fixtures for the tasks tests.

Jev and the small model are never reached: ``no_jev_key`` and
``no_small_model`` hold them off for every test, and a test that wants one
takes ``jev`` or ``small_model``, which stub the call.
"""

from unittest.mock import AsyncMock

import pytest
from prisma.enums import SubscriptionTier
from pytest_mock import MockerFixture

from backend.copilot.tasks import level2, level3
from backend.copilot.tasks.keeper_fixtures import AUX_ROUTE
from backend.data.pro_activation import UsageActivationState


@pytest.fixture(autouse=True)
def no_jev_key(mocker: MockerFixture) -> None:
    """No Jev call unless a test asks for one.

    ``level2._api_key`` comes from Settings, which reads ``.env``; a developer
    who set ``TYPESAFE_API_KEY`` for the copilot gate would otherwise send
    every keeper test's made-up chat to the live service.
    """
    mocker.patch.object(level2, "_api_key", "")


@pytest.fixture(autouse=True)
def no_small_model(mocker: MockerFixture) -> None:
    """The keeper's small model is off unless a test turns it on and stubs
    the call, so no test chat reaches a provider or the cost log."""
    mocker.patch.object(level3.config, "task_keeper_llm_enabled", False)


@pytest.fixture
def jev(mocker: MockerFixture) -> AsyncMock:
    """Level 2 on, with a key; returns the stubbed ``call_jev``."""
    mocker.patch.object(level2, "_api_key", "test-key")
    mocker.patch.object(level2.config, "task_keeper_jev_enabled", True)
    return mocker.patch.object(level2, "call_jev", AsyncMock())


@pytest.fixture
def small_model(mocker: MockerFixture) -> AsyncMock:
    """Level 3 on, with a platform key, on a fixed aux route with the
    allowance open and the cost log stubbed; returns the stubbed
    ``structured_complete``."""
    mocker.patch.object(level3.config, "task_keeper_llm_enabled", True)
    mocker.patch.object(level3, "has_platform_key", return_value=True)
    mocker.patch.object(level3, "resolve_route", return_value=AUX_ROUTE)
    mocker.patch.object(level3, "platform_spend_refusal", AsyncMock(return_value=None))
    mocker.patch(
        "backend.copilot.inference.record.persist_and_record_usage", AsyncMock()
    )
    mocker.patch(
        "backend.copilot.trial_cost_context.get_ready_usage_state",
        AsyncMock(
            side_effect=lambda user_id: UsageActivationState(
                user_id=user_id, tier=SubscriptionTier.NO_TIER, ready=True
            )
        ),
    )
    return mocker.patch.object(level3, "structured_complete", AsyncMock())
