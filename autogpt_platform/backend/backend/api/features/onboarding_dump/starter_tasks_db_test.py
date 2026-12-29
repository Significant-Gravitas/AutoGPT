"""Starting a suggested task, against Postgres: with tasks on it becomes a task
owned by the Expert its chat is with; with tasks off it is what it was.

The page marks a row sent as soon as its chat exists and sends the first
message a moment later, so these tests store the change first and the message
after, as the product does.
"""

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskOrigin
from prisma.models import ChatMessage as PrismaChatMessage
from prisma.models import Expert as PrismaExpert
from pytest_mock import MockerFixture

from backend.api.features.experts import experts_db
from backend.api.features.onboarding_dump import db, starter_tasks, suggested_tasks
from backend.api.features.onboarding_dump.models import SuggestedTasksUpdate
from backend.copilot.tasks import gating, keeper, starter
from backend.copilot.tasks.keeper import TurnEnd, keep_tasks_after_turn
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, new_expert, task_user
from backend.data.tenancy import tenancy_for_new_row

pytestmark = pytest.mark.asyncio(loop_scope="session")

INVOICES = {"title": "Chase unpaid invoices", "prompt": "Chase my invoices."}
NEWSLETTER = {"title": "Draft the newsletter", "prompt": "Draft it."}


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest_asyncio.fixture(loop_scope="session")
async def hired(user_id: str) -> AsyncIterator[tuple[str, str]]:
    """``(template, hire)``: a roster template and the user's hire of it, in
    their personal organization, where a hire from Home lands."""
    organization_id, team_id = await tenancy_for_new_row(user_id, None)
    template = await PrismaExpert.prisma().create(
        data={
            "name": "Ledger",
            "role": "Finance",
            "identity": "Keeps the books.",
            "isTemplate": True,
            "templateKey": f"test-{uuid4()}",
        }
    )
    hire = await PrismaExpert.prisma().create(
        data={
            "ownerUserId": user_id,
            "organizationId": organization_id,
            "teamId": team_id,
            "name": "Ledger",
            "role": "Finance",
            "identity": "Keeps the books.",
            "sourceTemplateId": template.id,
        }
    )
    try:
        yield template.id, hire.id
    finally:
        await PrismaExpert.prisma().delete_many(
            where={"id": {"in": [hire.id, template.id]}}
        )


@pytest.fixture
def tasks_on(mocker: MockerFixture) -> None:
    for module in (gating, starter, keeper):
        mocker.patch.object(module, "tasks_enabled", return_value=True)


async def _store(user_id: str, rows: list[dict[str, Any]]) -> None:
    dump = await db.ensure_dump(user_id)
    assert await db.replace_suggested_prompts(user_id, dump.updatedAt, rows)


async def _say(chat_id: str, sequence: int, role: str, text: str) -> str:
    """Save a chat row the way ``/stream`` does; its id."""
    row = await PrismaChatMessage.prisma().create(
        data={
            "sessionId": chat_id,
            "role": role,
            "content": text,
            "sequence": sequence,
        }
    )
    return row.id


async def _first_turn(user_id: str, chat_id: str, prompt: str) -> str:
    """The starter's message and the reply, then the keeper's run; the
    message's id."""
    started_at = datetime.now(UTC)
    message_id = await _say(chat_id, 0, "user", prompt)
    await _say(chat_id, 1, "assistant", "On it.")
    await keep_tasks_after_turn(
        TurnEnd(
            user_id=user_id,
            session_id=chat_id,
            turn_id="turn-1",
            started_at=started_at,
            ended_at=datetime.now(UTC),
            outcome="completed",
        )
    )
    return message_id


async def _change(user_id: str, task_ids: list[str], state: str, **extra: Any):
    """The change, asked from the user's personal organization, where Home
    shows the ideas."""
    update = SuggestedTasksUpdate(task_ids=task_ids, state=state, **extra)
    organization_id, _ = await tenancy_for_new_row(user_id, None)
    return await suggested_tasks.update_suggested_tasks(
        user_id, update, organization_id=organization_id
    )


async def test_starting_a_suggested_task_makes_one_task_its_expert_owns(
    user_id: str, tasks_on: None
):
    await _store(user_id, [INVOICES, NEWSLETTER])
    expert_id = await new_expert(user_id)
    chat_id = await new_chat(user_id, expert_id)

    answer = await _change(user_id, ["0"], "sent", session_id=chat_id)
    retried = await _change(user_id, ["0"], "sent", session_id=chat_id)

    [task] = await expert_tasks.list_expert_tasks(user_id)
    assert (
        task.session_id,
        task.expert_id,
        task.origin,
        task.title,
        task.start_message_id,
        task.start_sequence,
    ) == (chat_id, expert_id, ExpertTaskOrigin.STARTER, INVOICES["title"], None, None)
    assert [(t.state, t.session_id, t.expert_id) for t in answer.tasks] == [
        ("sent", chat_id, expert_id),
        ("open", None, None),
    ]
    assert retried == answer

    message_id = await _first_turn(user_id, chat_id, INVOICES["prompt"])

    [after_turn] = await expert_tasks.list_expert_tasks(user_id)
    assert (after_turn.id, after_turn.start_message_id, after_turn.start_sequence) == (
        task.id,
        message_id,
        0,
    )


async def test_a_task_otto_is_doing_is_a_task_with_no_expert(
    user_id: str, tasks_on: None
):
    await _store(user_id, [INVOICES])
    chat_id = await new_chat(user_id)

    await _change(user_id, ["0"], "sent", session_id=chat_id)

    tasks = await expert_tasks.list_expert_tasks(user_id)
    assert [(task.session_id, task.expert_id) for task in tasks] == [(chat_id, None)]


async def test_the_owner_is_the_chats_even_when_the_list_cannot_read_it(
    user_id: str, tasks_on: None, hired: tuple[str, str], mocker: MockerFixture
):
    """The list guesses the row's hire when its chat read fails; the task
    reads the chat itself, which the page sent to Otto."""
    template_id, hire_id = hired
    await _store(user_id, [{**INVOICES, "expert_template_id": template_id}])
    otto_chat = await new_chat(user_id)
    mocker.patch.object(
        suggested_tasks,
        "get_chat_session_expert_ids",
        side_effect=RuntimeError("connection reset"),
    )

    answer = await _change(user_id, ["0"], "sent", session_id=otto_chat)

    assert [(t.state, t.expert_id) for t in answer.tasks] == [("sent", hire_id)]
    tasks = await expert_tasks.list_expert_tasks(user_id)
    assert [(task.session_id, task.expert_id) for task in tasks] == [(otto_chat, None)]


async def test_a_roster_that_fails_after_the_write_still_leaves_one_task(
    user_id: str, tasks_on: None, mocker: MockerFixture
):
    await _store(user_id, [INVOICES, {**NEWSLETTER, "expert_template_id": "tmpl-gone"}])
    chat_id = await new_chat(user_id)
    failing = mocker.patch.object(
        experts_db, "list_experts", side_effect=RuntimeError("roster read timed out")
    )

    with pytest.raises(RuntimeError):
        await _change(user_id, ["0"], "sent", session_id=chat_id)
    mocker.stop(failing)
    retried = await _change(user_id, ["0"], "sent", session_id=chat_id)

    assert [(t.state, t.session_id) for t in retried.tasks] == [
        ("sent", chat_id),
        ("open", None),
    ]
    tasks = await expert_tasks.list_expert_tasks(user_id)
    assert [task.session_id for task in tasks] == [chat_id]


async def test_a_row_already_sent_starts_no_second_task(user_id: str, tasks_on: None):
    old_chat = await new_chat(user_id)
    await _store(
        user_id, [{**INVOICES, "state": "sent", "session_id": old_chat}, NEWSLETTER]
    )
    expert_id = await new_expert(user_id)
    new_chat_id = await new_chat(user_id, expert_id)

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
    user_id: str, tasks_off: AsyncMock, mocker: MockerFixture
):
    record = mocker.spy(starter_tasks, "start_starter_task")
    list_chat_read = mocker.spy(suggested_tasks, "get_chat_session_expert_ids")
    task_chat_read = mocker.spy(starter_tasks, "get_chat_session_expert_ids")
    await _store(user_id, [INVOICES, NEWSLETTER])
    expert_id = await new_expert(user_id)
    chat_id = await new_chat(user_id, expert_id)

    answer = await _change(user_id, ["0"], "sent", session_id=chat_id)
    await _say(chat_id, 0, "user", INVOICES["prompt"])

    assert [(t.state, t.session_id, t.expert_id) for t in answer.tasks] == [
        ("sent", chat_id, expert_id),
        ("open", None, None),
    ]
    assert await expert_tasks.list_expert_tasks(user_id) == []
    tasks_off.assert_awaited_once_with(user_id)
    record.assert_not_called()
    assert (list_chat_read.call_count, task_chat_read.call_count) == (1, 0)
