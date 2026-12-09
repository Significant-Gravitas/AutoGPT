"""A new hire's opening question, kept against the real Postgres: the
kickoff turn opens the onboarding card ("Which outcome should I start
with?"), which waits on the person as a task titled "Getting started", so
Home shows the Expert as needing them, never Ready. The answer's reply
either starts work (its to-do list names the task) or nothing, and a task
closed with nothing to show is seen as it closes: no result card on Home
and nothing in Otto's email."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus
from prisma.models import ExpertTask, ExpertTaskEvent

from backend.api.features.tasks.sources import load_home_feed
from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import (
    ONBOARDING_ANSWER,
    assistant_row,
    kickoff_row,
    onboarding_card,
    todo_call,
    user_row,
)
from backend.copilot.tasks.keeper_asks_fixtures import emailed, turn_ends
from backend.data.expert_task_fixtures import new_chat, new_expert, task_user

pytestmark = pytest.mark.asyncio(loop_scope="session")

S = ExpertTaskStatus


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    return mocker.patch.object(keeper, "tasks_enabled", return_value=True)


async def _kicked_off(user_id: str, *, title: str | None = None) -> tuple[str, str]:
    """A new hire's chat after its kickoff turn opened the card; *title* is
    the chat's own, which a real kickoff's title request saves as the turn
    starts, before the keeper reads the card."""
    expert_id = await new_expert(user_id)
    chat_id = await new_chat(user_id, expert_id, title=title)
    rows = [kickoff_row(0, expert_id), *onboarding_card(1, "card")]
    await turn_ends(user_id, chat_id, 1, rows)
    return expert_id, chat_id


async def _task(chat_id: str) -> ExpertTask:
    return await ExpertTask.prisma().find_first_or_raise(where={"sessionId": chat_id})


async def test_the_opening_question_waits_on_the_person_as_a_task(user_id):
    expert_id, chat_id = await _kicked_off(user_id)

    task = await _task(chat_id)
    assert (task.status, task.origin) == (S.NEEDS_YOU, ExpertTaskOrigin.WAITING)
    assert (task.title, task.waitingOn) == ("Getting started", "Your answer")
    assert task.startMessageId is None

    feed = await load_home_feed(user_id, datetime.now(UTC))
    [row] = [row for row in feed.team if row.expert and row.expert.id == expert_id]
    assert (row.state, row.needs_you) == ("needs_you", 1)
    [card] = [card for card in feed.cards if card.task.id == task.id]
    assert card.kind == "question"
    assert card.expert is not None and card.expert.id == expert_id


async def test_the_opening_question_keeps_getting_started_in_a_titled_chat(user_id):
    """The chat's title is the hidden kickoff's, not anything the person
    asked, so the task keeps "Getting started" until its first to-do list
    names it."""
    _, chat_id = await _kicked_off(user_id, title="Scout's First Steps")

    task = await _task(chat_id)
    assert (task.status, task.title) == (S.NEEDS_YOU, "Getting started")

    plan = todo_call(4, "plan", ("Set up the weekly digest", "in_progress"))
    await turn_ends(user_id, chat_id, 2, [user_row(3, ONBOARDING_ANSWER), *plan])

    task = await _task(chat_id)
    assert (task.status, task.title) == (S.WORKING, "Set up the weekly digest")


async def test_an_answer_whose_reply_starts_nothing_closes_the_task_seen(user_id):
    _, chat_id = await _kicked_off(user_id)

    reply = assistant_row(4, "Great, the weekly digest it is.")
    await turn_ends(user_id, chat_id, 2, [user_row(3, ONBOARDING_ANSWER), reply])

    task = await _task(chat_id)
    assert task.status == S.DONE
    assert task.seenAt is not None and task.seenAt == task.finishedAt
    answered = await ExpertTaskEvent.prisma().find_many(
        where={"taskId": task.id, "kind": "answered"}
    )
    assert [event.data for event in answered] == [{"kind": "question"}]
    feed = await load_home_feed(user_id, datetime.now(UTC))
    assert [card for card in feed.cards if card.task.id == task.id] == []
    assert await emailed(user_id) == []


async def test_the_first_to_do_list_after_the_answer_names_the_task(user_id):
    _, chat_id = await _kicked_off(user_id)

    plan = todo_call(4, "plan", ("Set up the weekly digest", "in_progress"))
    await turn_ends(user_id, chat_id, 2, [user_row(3, ONBOARDING_ANSWER), *plan])

    task = await _task(chat_id)
    assert (task.status, task.title) == (S.WORKING, "Set up the weekly digest")
    assert task.seenAt is None
