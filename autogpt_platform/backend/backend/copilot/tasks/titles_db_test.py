"""A new task's short title, against the real Postgres: the chat's first
task takes the chat's own title (the sidebar's), at creation or the moment
it lands; any other task gets one from the title model in the background,
which never holds up its creation."""

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskStatus
from pytest_mock import MockerFixture

from backend.copilot import service
from backend.copilot.tasks import early, titles
from backend.copilot.tasks.chat_rows_fixtures import assistant_row, save_rows, user_row
from backend.copilot.tasks.early_db_test import _ASK, _todo_streamed, _watch
from backend.copilot.tasks.given import start_given_work
from backend.copilot.tasks.given_db_test import _sent, _teammate_thread
from backend.copilot.tasks.title_fixtures import title_answer
from backend.copilot.tasks.words import fallback_title
from backend.data import expert_tasks
from backend.data.db_accessors import chat_db
from backend.data.expert_task_fixtures import (
    new_chat,
    new_expert,
    new_task,
    task_draft,
    task_user,
)

pytestmark = pytest.mark.asyncio(loop_scope="session")

# Only stops a hung test: every wait here is expected to finish at once.
_HANG_S = 30
# A chat that began with a plain question, answered in the reply, then work.
_QUESTION = "What do two and two make?"
_WORK = "Compare three invoicing apps for a small studio on price and support"


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker: MockerFixture) -> None:
    mocker.patch.object(early, "tasks_enabled", AsyncMock(return_value=True))
    mocker.patch.object(early, "tasks_may_be_on", return_value=True)
    mocker.patch.object(titles, "tasks_enabled", AsyncMock(return_value=True))
    mocker.patch.object(titles, "tasks_may_be_on", return_value=True)
    mocker.patch.object(service, "tasks_may_be_on", return_value=True)


@pytest.fixture
def spawned(mocker: MockerFixture) -> list[asyncio.Task]:
    tasks: list[asyncio.Task] = []

    def spawn(coro: Any, *, name: str) -> asyncio.Task:
        task = asyncio.ensure_future(coro)
        tasks.append(task)
        return task

    mocker.patch.object(early, "spawn_background_task", side_effect=spawn)
    return tasks


async def _second_chat_turn(user_id: str) -> str:
    """A chat whose first task is done, and the person asking for more."""
    chat_id = await new_chat(user_id)
    await new_task(
        task_draft(user_id, chat_id, origin_ref="call-earlier", title="Weekly digest"),
        ExpertTaskStatus.DONE,
    )
    await save_rows(chat_id, [user_row(0, _ASK)])
    return chat_id


async def _title_of(chat_id: str) -> str | None:
    info = await chat_db().get_chat_session_metadata(chat_id)
    assert info is not None
    return info.title


async def test_a_second_task_started_in_the_reply_gets_a_short_title(
    user_id, spawned, title_model, title_writes
):
    chat_id = await _second_chat_turn(user_id)
    title_model.return_value = title_answer("Lisbon trip plan")

    _todo_streamed(await _watch(chat_id, user_id))
    await asyncio.gather(*spawned)
    await asyncio.wait_for(asyncio.gather(*title_writes), _HANG_S)

    _, task = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert task.title == "Lisbon trip plan"
    title_model.assert_awaited_once_with(_ASK, user_id, chat_id)
    assert not titles.short_title_pending(task.id)
    # A chat with no title takes its task's.
    assert await _title_of(chat_id) == "Lisbon trip plan"


async def test_the_title_call_never_holds_up_the_tasks_creation(
    user_id, spawned, title_model, title_writes
):
    chat_id = await _second_chat_turn(user_id)
    answer = asyncio.Event()

    async def slow(*args: Any) -> tuple[str, None]:
        await answer.wait()
        return "", None

    title_model.side_effect = slow

    _todo_streamed(await _watch(chat_id, user_id))
    await asyncio.gather(*spawned)

    _, task = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert task.title == _ASK, "created at once with the plain title"
    [writing] = title_writes
    assert not writing.done(), "the title call is still waiting"
    assert titles.short_title_pending(task.id)

    answer.set()
    await asyncio.wait_for(writing, _HANG_S)
    assert not titles.short_title_pending(task.id)


async def test_a_title_call_slower_than_its_limit_leaves_the_plain_title(
    user_id, spawned, title_model, title_writes, mocker: MockerFixture, caplog
):
    chat_id = await _second_chat_turn(user_id)
    mocker.patch.object(titles.config, "task_title_timeout_s", 0.05)
    never = asyncio.Event()

    async def hangs(*args: Any) -> tuple[str, None]:
        await never.wait()
        return "", None

    title_model.side_effect = hangs

    _todo_streamed(await _watch(chat_id, user_id))
    await asyncio.gather(*spawned)
    with caplog.at_level(logging.INFO, logger=titles.logger.name):
        await asyncio.wait_for(asyncio.gather(*title_writes), _HANG_S)

    _, task = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert task.title == _ASK
    assert "gave up" in caplog.text
    assert not titles.short_title_pending(task.id)


async def test_a_first_task_started_after_the_chat_title_landed_takes_it(
    user_id, spawned, title_model, title_writes
):
    chat_id = await new_chat(user_id, title="Lisbon Trip")
    await save_rows(chat_id, [user_row(0, _ASK)])

    _todo_streamed(await _watch(chat_id, user_id))
    await asyncio.gather(*spawned)

    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert task.title == "Lisbon Trip"
    title_model.assert_not_awaited()
    assert title_writes == []


async def test_a_first_task_started_before_the_chat_title_takes_it_when_it_lands(
    user_id, spawned, mocker: MockerFixture
):
    chat_id = await new_chat(user_id)
    await save_rows(chat_id, [user_row(0, _ASK)])
    _todo_streamed(await _watch(chat_id, user_id))
    await asyncio.gather(*spawned)
    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert task.title == _ASK
    mocker.patch.object(
        service,
        "_generate_session_title",
        AsyncMock(return_value=("Lisbon Trip", None)),
    )

    await service._update_title_async(chat_id, _ASK, user_id)

    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert task.title == "Lisbon Trip" == await _title_of(chat_id)


async def test_a_delegated_threads_task_and_its_sidebar_title_are_the_same(
    user_id, title_writes, mocker: MockerFixture
):
    """The work is the thread's task as it is sent, before the thread has a
    row or a title; the thread's first message names the thread, and the
    task takes that name."""
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat, sent=False)
    task = await start_given_work(
        user_id,
        from_session_id=otto_chat,
        child_session_id=thread,
        prompt="Check the numbers in last week's sales sheet against the bank",
        turn_id="otto-turn",
    )
    assert task is not None
    # The task's own title call fails (``no_title_model``) before the thread
    # runs, so only the thread's title can name both.
    [writing] = title_writes
    await asyncio.wait_for(writing, _HANG_S)
    first = _sent(
        0, otto_chat, "Check the numbers in last week's sales sheet against the bank"
    )
    await save_rows(thread, [first])
    mocker.patch.object(
        service,
        "_generate_session_title",
        AsyncMock(return_value=("Sales Check", None)),
    )

    await service._update_title_async(thread, first.content or "", user_id)

    [kept] = await expert_tasks.list_chat_tasks(thread, user_id)
    assert kept.id == task.id
    assert kept.title == "Sales Check" == await _title_of(thread)


async def _question_then_work(user_id: str, *, title: str | None = None) -> str:
    """A chat whose first message was a plain question, answered in the
    reply with no task, and the person now asking for real work."""
    chat_id = await new_chat(user_id, title=title)
    await save_rows(
        chat_id,
        [
            user_row(0, _QUESTION),
            assistant_row(1, "Two and two make four."),
            user_row(2, _WORK),
        ],
    )
    return chat_id


async def test_a_first_task_after_a_plain_question_gets_a_short_title_of_its_own(
    user_id, spawned, title_model, title_writes
):
    """The chat's title names its first message, the question; the task
    names its own request."""
    chat_id = await _question_then_work(user_id, title="Two And Two")
    title_model.return_value = title_answer("Invoicing Apps Compared")

    _todo_streamed(await _watch(chat_id, user_id, message=_WORK))
    await asyncio.gather(*spawned)
    await asyncio.wait_for(asyncio.gather(*title_writes), _HANG_S)

    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert task.start_sequence == 2
    assert task.title == "Invoicing Apps Compared"
    title_model.assert_awaited_once_with(_WORK, user_id, chat_id)
    assert await _title_of(chat_id) == "Two And Two"


async def test_a_chat_title_that_lands_late_leaves_a_task_that_started_later(
    user_id, spawned, title_writes, mocker: MockerFixture
):
    """The chat's title, made from the question, lands after a task that
    started at a later message: the task keeps its own."""
    chat_id = await _question_then_work(user_id)
    _todo_streamed(await _watch(chat_id, user_id, message=_WORK))
    await asyncio.gather(*spawned)
    # The task's own title call fails (``no_title_model``).
    await asyncio.wait_for(asyncio.gather(*title_writes), _HANG_S)
    mocker.patch.object(
        service,
        "_generate_session_title",
        AsyncMock(return_value=("Two And Two", None)),
    )

    await service._update_title_async(chat_id, _QUESTION, user_id)

    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert task.title == fallback_title([], _WORK)
    assert await _title_of(chat_id) == "Two And Two"
