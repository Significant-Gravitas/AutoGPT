"""Shared fixtures for the tasks tests."""

import pytest
from pytest_mock import MockerFixture

from backend.copilot.tasks import level2


@pytest.fixture(autouse=True)
def no_jev_key(mocker: MockerFixture) -> None:
    """No Jev call unless a test asks for one.

    ``level2._api_key`` comes from Settings, which reads ``.env``; a developer
    who set ``TYPESAFE_API_KEY`` for the copilot gate would otherwise send
    every keeper test's made-up chat to the live service. Tests that want Jev
    set the key themselves and stub ``call_jev``.
    """
    mocker.patch.object(level2, "_api_key", "")
