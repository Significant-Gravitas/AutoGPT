"""Starting a suggested task, against Postgres: with tasks on it becomes a task
owned by the Expert its chat is with; with tasks off it is what it was."""

from collections.abc import AsyncIterator
from typing import Any

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskOrigin
from prisma.models import ChatMessage as PrismaChatMessage
from pytest_mock import MockerFixture

from backend.api.features.onboarding_dump import db, starter_tasks, suggested_tasks
from backend.api.features.onboarding_dump.models import SuggestedTasksUpdate
from backend.copilot.tasks import gating, starter
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, new_expert, task_user

pytestmark = pytest.mark.asyncio(loop_scope="session")

INVOICES = {"title": "Chase unpaid invoices", "prompt": "Chase my invoices."}
NEWSLETTER = {"title": "Draft the newsletter", "prompt": "Draft it."}


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture
def tasks_on(mocker: MockerFixture) -> None:
    for module in (gating, starter):
        mocker.patch.object(module, "tasks_enabled", return_value=True)


@pytest.fixture
def tasks_off(mocker: MockerFixture) -> None:
    for module in (gating, starter):
        mocker.patch.object(module, "tasks_enabled", return_value=False)


async def _store(user_id: str, rows: list[dict[str, Any]]) -> None:
    dump = await db.ensure_dump(user_id)
    assert await db.replace_suggested_prompts(user_id, dump.updatedAt, rows)


async def _chat_with_expert(user_id: str, first_message: str) -> tuple[str, str]:
    expert_id = await new_expert(user_id)
    chat_id = await new_chat(user_id, expert_id)
    await PrismaChatMessage.prisma().create(
        data={
            "sessionId": chat_id,
            "role": "user",
            "content": first_message,
            "sequence": 0,
        }
    )
    return chat_id, expert_id


async def _change(user_id: str, task_ids: list[str], state: str, **extra: Any):
    update = SuggestedTasksUpdate(task_ids=task_ids, state=state, **extra)
    return await suggested_tasks.update_suggested_tasks(user_id, update)


async def test_starting_a_suggested_task_makes_one_task_its_expert_owns(
    user_id: str, tasks_on: None
):
    await _store(user_id, [INVOICES, NEWSLETTER])
    chat_id, expert_id = await _chat_with_expert(user_id, INVOICES["prompt"])

    answer = await _change(user_id, ["0"], "sent", session_id=chat_id)
    retried = await _change(user_id, ["0"], "sent", session_id=chat_id)

    tasks = await expert_tasks.list_expert_tasks(user_id)
    assert [
        (task.session_id, task.expert_id, task.origin, task.title, task.start_sequence)
        for task in tasks
    ] == [(chat_id, expert_id, ExpertTaskOrigin.STARTER, INVOICES["title"], 0)]
    assert [(t.state, t.session_id, t.expert_id) for t in answer.tasks] == [
        ("sent", chat_id, expert_id),
        ("open", None, None),
    ]
    assert retried == answer


async def test_a_task_otto_is_doing_is_a_task_with_no_expert(
    user_id: str, tasks_on: None
):
    await _store(user_id, [INVOICES])
    chat_id = await new_chat(user_id)

    await _change(user_id, ["0"], "sent", session_id=chat_id)

    tasks = await expert_tasks.list_expert_tasks(user_id)
    assert [(task.session_id, task.expert_id) for task in tasks] == [(chat_id, None)]


async def test_a_row_already_sent_starts_no_second_task(user_id: str, tasks_on: None):
    old_chat = await new_chat(user_id)
    await _store(
        user_id, [{**INVOICES, "state": "sent", "session_id": old_chat}, NEWSLETTER]
    )
    new_chat_id, expert_id = await _chat_with_expert(user_id, NEWSLETTER["prompt"])

    await _change(user_id, ["0", "1"], "sent", session_id=new_chat_id)

    tasks = await expert_tasks.list_expert_tasks(user_id)
    assert [(task.session_id, task.expert_id) for task in tasks] == [
        (new_chat_id, expert_id)
    ]


async def test_hiding_a_row_and_undoing_it_starts_nothing(user_id: str, tasks_on: None):
    started_chat = await new_chat(user_id)
    await _store(
        user_id,
        [INVOICES, {**NEWSLETTER, "state": "dismissed", "session_id": started_chat}],
    )

    await _change(user_id, ["0"], "dismissed")
    answer = await _change(user_id, ["0", "1"], "open")

    assert [task.state for task in answer.tasks] == ["open", "sent"]
    assert await expert_tasks.list_expert_tasks(user_id) == []


async def test_with_tasks_off_starting_a_task_is_what_it_was(
    user_id: str, tasks_off: None, mocker: MockerFixture
):
    record = mocker.spy(starter_tasks, "start_starter_task")
    await _store(user_id, [INVOICES, NEWSLETTER])
    chat_id, expert_id = await _chat_with_expert(user_id, INVOICES["prompt"])

    answer = await _change(user_id, ["0"], "sent", session_id=chat_id)

    assert [(t.state, t.session_id, t.expert_id) for t in answer.tasks] == [
        ("sent", chat_id, expert_id),
        ("open", None, None),
    ]
    assert await expert_tasks.list_expert_tasks(user_id) == []
    record.assert_not_called()
