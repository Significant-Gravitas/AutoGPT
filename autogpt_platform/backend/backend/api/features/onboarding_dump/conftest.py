"""Shared fixtures for the onboarding brain dump tests."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pytest_mock import MockerFixture

from backend.api.features.onboarding_dump import idea_asks, otto_reply, plan
from backend.copilot.tasks import gating


@pytest.fixture(autouse=True)
def has_session(mocker: MockerFixture) -> AsyncMock:
    """A brand-new user by default; the greeting is only for those.

    Stubbed for every test in the package, not just the ones that assert
    on it: the intro path asks whether the user has any chat session,
    which is a real query. Left unstubbed, the route tests reach the
    database on the TestClient's own event loop, and the connection they
    leave behind outlives that loop and breaks the next test that
    queries for real.
    """
    mock = AsyncMock(return_value=False)
    mocker.patch(
        "backend.api.features.onboarding_dump.service.user_has_any_session", new=mock
    )
    return mock


@pytest.fixture(autouse=True)
def no_jev_key(mocker: MockerFixture) -> None:
    """No Jev call unless a test asks for one.

    ``plan._api_key`` and ``otto_reply._api_key`` come from Settings, which
    reads ``.env``; a developer who set ``TYPESAFE_API_KEY`` for the copilot
    gate would otherwise send every finalize-based test's plan job, and each
    rejected take's text, to the live service, and the plan's order and
    owners would then depend on the model. Tests that want Jev set the key
    themselves.
    """
    mocker.patch.object(plan, "_api_key", "")
    mocker.patch.object(otto_reply, "_api_key", "")


@pytest.fixture(autouse=True)
def tasks_off(mocker: MockerFixture) -> AsyncMock:
    """Tasks are off unless a test says so, as they are for most users.

    Starting a suggested task asks the tasks switch first, and the switch
    reads the user's stored test arm through a DatabaseManager these tests
    don't run. The switch itself is tested in ``copilot/tasks/gating_test.py``.
    """
    return mocker.patch.object(
        gating, "tasks_enabled", new=AsyncMock(return_value=False)
    )


@pytest.fixture(autouse=True)
def memory(mocker: MockerFixture) -> AsyncMock:
    """An interview take's memory job, stubbed for every test in the package.

    Its real write resolves the user's name and queues the words for the
    memory graph, both outside the process; a test that asserts on it takes
    this fixture by name.
    """
    return mocker.patch(
        "backend.api.features.onboarding_dump.service.enqueue_conversation_turn",
        new=AsyncMock(),
    )


@pytest.fixture(autouse=True)
def interview_context(mocker: MockerFixture) -> AsyncMock:
    """No interview read back for the plan's jobs unless a test gives one.

    Its real read reaches the chat session store or the call's record in
    Redis; a test that plans from an interview sets the return value.
    """
    return mocker.patch(
        "backend.api.features.onboarding_dump.plan_context.read_plan_context",
        new=AsyncMock(return_value=None),
    )


@pytest.fixture(autouse=True)
def idea_asks_not_run(mocker: MockerFixture) -> MagicMock:
    """The plan job's background asks write, dropped unstarted.

    Run, it would outlive the test that started the plan job, and read the
    tasks switch after that test's stubs are gone; a test that awaits it
    patches ``idea_asks.spawn_background_task`` itself
    (``idea_asks_db_test.py``).
    """

    def drop(coro: Any, *, name: str) -> MagicMock:
        coro.close()
        return MagicMock()

    return mocker.patch.object(idea_asks, "spawn_background_task", side_effect=drop)


@pytest.fixture(autouse=True)
def inbox_detected_tools(mocker: MockerFixture) -> AsyncMock:
    """No inbox-detected tools unless a test provides them.

    The real lookup reads the user's cached inbox scan from Redis; stubbing
    it here keeps the suite offline and deterministic.
    """
    return mocker.patch(
        "backend.api.features.onboarding_dump.service.get_detected_tools",
        new=AsyncMock(return_value=(None, [])),
    )
