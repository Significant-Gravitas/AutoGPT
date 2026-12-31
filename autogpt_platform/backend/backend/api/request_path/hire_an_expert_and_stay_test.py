"""Hiring an expert from its page and staying there, end to end through the real app and
Postgres: nobody opens the expert's chat, so the server says hello for it when asked to.
Only the queue to the executor is replaced."""

import asyncio
import uuid
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio

from backend.api.request_path.conftest import Account, Accounts
from backend.copilot.executor import utils as turn_utils
from backend.data.db import prisma
from backend.data.onboarding_steps import OnboardingStep
from backend.util.background import _background_tasks

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture(autouse=True)
def started(monkeypatch: pytest.MonkeyPatch, no_schedules: None) -> AsyncMock:
    """The turns handed to the executor."""
    turns = AsyncMock()
    monkeypatch.setattr(turn_utils, "enqueue_copilot_turn", turns)
    return turns


@pytest_asyncio.fixture(loop_scope="session")
async def template_id() -> AsyncIterator[str]:
    template = await prisma.expert.create(
        data={
            "name": f"Maria {uuid.uuid4().hex[:6]}",
            "role": "Marketing",
            "identity": "You are Maria.",
            "isTemplate": True,
        }
    )
    try:
        yield template.id
    finally:
        await prisma.expert.delete_many(
            where={"OR": [{"sourceTemplateId": template.id}, {"id": template.id}]}
        )


async def test_without_kickoff_the_page_is_left_to_start_it(
    api: httpx.AsyncClient, accounts: Accounts, template_id: str, started: AsyncMock
) -> None:
    person = await accounts.personal()

    await _hire(api, person, template_id, surface="expert_page")

    assert await _steps(person) == [OnboardingStep.MARKETPLACE_ADD_AGENT]
    started.assert_not_awaited()


async def test_with_kickoff_the_step_is_ticked_and_it_starts_once(
    api: httpx.AsyncClient, accounts: Accounts, template_id: str, started: AsyncMock
) -> None:
    person = await accounts.personal()
    asked = {"surface": "expert_page", "kickoff": True}

    expert_id = await _hire(api, person, template_id, **asked)

    assert await _steps(person) == [OnboardingStep.MARKETPLACE_ADD_AGENT]
    [turn] = started.await_args_list
    chat = await prisma.chatsession.find_unique_or_raise(
        where={"id": turn.kwargs["session_id"]}
    )
    assert (chat.userId, chat.expertId) == (person.user_id, expert_id)

    assert await _hire(api, person, template_id, **asked) == expert_id
    assert started.await_count == 1


async def test_a_surface_the_server_starts_anyway_starts_it_once(
    api: httpx.AsyncClient, accounts: Accounts, template_id: str, started: AsyncMock
) -> None:
    person = await accounts.personal()

    await _hire(api, person, template_id, kickoff=True)

    assert started.await_count == 1


async def _hire(
    api: httpx.AsyncClient, person: Account, template_id: str, **asked: Any
) -> str:
    """Its id, once what a hire starts behind it is done."""
    hired = await api.post(
        "/api/experts",
        json={"template_id": template_id, **asked},
        headers=person.headers(),
    )
    assert hired.status_code == 200, hired.text
    expert_id: str = hired.json()["expert"]["id"]
    await asyncio.gather(
        *(task for task in _background_tasks if expert_id in task.get_name())
    )
    return expert_id


async def _steps(person: Account) -> list[str]:
    onboarding = await prisma.useronboarding.find_unique(
        where={"userId": person.user_id}
    )
    return list(onboarding.completedSteps) if onboarding else []
