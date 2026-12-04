"""Shared fixtures for the tasks tests."""

import pytest
from pytest_mock import MockerFixture

from backend.copilot.tasks import level2, level3


@pytest.fixture(autouse=True)
def no_jev_key(mocker: MockerFixture) -> None:
    """No Jev call unless a test asks for one.

    ``level2._api_key`` comes from Settings, which reads ``.env``; a developer
    who set ``TYPESAFE_API_KEY`` for the copilot gate would otherwise send
    every keeper test's made-up chat to the live service. Tests that want Jev
    set the key themselves and stub ``call_jev``.
    """
    mocker.patch.object(level2, "_api_key", "")


@pytest.fixture(autouse=True)
def no_small_model(mocker: MockerFixture) -> None:
    """The keeper's small model is off unless a test turns it on and stubs
    the call, so no test chat reaches a provider or the cost log."""
    mocker.patch.object(level3.config, "task_keeper_llm_enabled", False)
