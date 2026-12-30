"""The title of work Otto hands to an Expert, against the real Postgres: a
short title of its own, never Otto's instruction cut off, and the same
title the Expert's chat shows in the sidebar."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from openai.types.chat import ChatCompletion
from pytest_mock import MockerFixture

from backend.copilot import service
from backend.copilot.tasks import titles
from backend.copilot.tasks.chat_rows_fixtures import save_rows, user_row
from backend.copilot.tasks.given import start_given_work
from backend.copilot.tasks.given_db_test import _sent, _teammate_thread
from backend.copilot.tasks.title_fixtures import title_answer
from backend.copilot.tools.delegate_to_expert import _handoff_message
from backend.data import expert_tasks
from backend.data.db_accessors import chat_db
from backend.data.expert_task_fixtures import new_chat, new_expert, task_user
from backend.data.expert_task_models import ExpertTask

pytestmark = pytest.mark.asyncio(loop_scope="session")

# Only stops a hung test: every wait here is expected to finish at once.
_HANG_S = 30
# Otto's instruction: longer than a title, so its plain title is cut off.
_WORK = (
    "Please gather the week's sales numbers and write them up as a one-page "
    "weekly report"
)
# Otto's background, as Otto writes it: two paragraphs.
_BACKGROUND = "The person reads it on Monday mornings.\n\nKeep it to one page."


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker: MockerFixture) -> None:
    mocker.patch.object(titles, "tasks_enabled", AsyncMock(return_value=True))
    mocker.patch.object(titles, "tasks_may_be_on", return_value=True)
    mocker.patch.object(service, "tasks_may_be_on", return_value=True)


async def _title_of(chat_id: str) -> str | None:
    info = await chat_db().get_chat_session_metadata(chat_id)
    assert info is not None
    return info.title


async def _hand_over(user_id: str) -> tuple[str, str, ExpertTask]:
    """Otto's chat, the Expert's thread it delegated to (no row and no title
    yet), and the task of the work, started as the work is sent."""
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat, sent=False)
    task = await start_given_work(
        user_id,
        from_session_id=otto_chat,
        child_session_id=thread,
        prompt=_WORK,
        turn_id="otto-turn",
    )
    assert task is not None
    return otto_chat, thread, task


def _thread_titled(mocker: MockerFixture, title: str) -> None:
    """The thread's own title call, made when its first turn starts."""
    mocker.patch.object(
        service, "_generate_session_title", AsyncMock(return_value=(title, None))
    )


async def test_work_handed_over_with_a_long_note_takes_the_threads_title(
    user_id, title_writes, mocker: MockerFixture
):
    """Otto's background runs to two paragraphs. The thread's title still
    reaches the task when the task's own call fails."""
    otto_chat, thread, task = await _hand_over(user_id)
    framed = _handoff_message("Otto", _BACKGROUND, _WORK)
    await save_rows(
        thread,
        [
            user_row(
                0,
                framed,
                from_session_id=otto_chat,
                from_expert_id=None,
                from_expert_name="Otto",
            )
        ],
    )
    # The task's own title call fails (``no_title_model``).
    await asyncio.wait_for(asyncio.gather(*title_writes), _HANG_S)
    _thread_titled(mocker, "Weekly Sales Report")

    await service._update_title_async(thread, framed, user_id)

    [kept] = await expert_tasks.list_chat_tasks(thread, user_id)
    assert kept.id == task.id
    assert kept.title == "Weekly Sales Report" == await _title_of(thread)


async def test_handed_over_work_names_its_thread_before_the_thread_runs(
    user_id, title_model, title_writes, mocker: MockerFixture
):
    """The task makes its own short title as it is created, and the thread,
    which has no title yet, takes the same one."""
    title_model.return_value = title_answer("Weekly Sales Report")

    otto_chat, thread, task = await _hand_over(user_id)
    await asyncio.wait_for(asyncio.gather(*title_writes), _HANG_S)

    [named] = await expert_tasks.list_chat_tasks(thread, user_id)
    assert named.id == task.id
    assert named.title == "Weekly Sales Report" == await _title_of(thread)
    title_model.assert_awaited_once_with(_WORK, user_id, thread)

    # The thread's first turn then finds its title set: nothing changes.
    first = _sent(0, otto_chat, _WORK)
    await save_rows(thread, [first])
    _thread_titled(mocker, "Sales Numbers Digest")
    await service._update_title_async(thread, first.content or "", user_id)

    [kept] = await expert_tasks.list_chat_tasks(thread, user_id)
    assert kept.title == "Weekly Sales Report" == await _title_of(thread)


async def test_when_the_threads_own_title_comes_first_the_task_takes_it(
    user_id, title_model, title_writes, mocker: MockerFixture
):
    """The thread's title lands while the task's own call is still out: both
    end on the thread's, and the late answer changes neither."""
    answer = asyncio.Event()

    async def late(*args: Any) -> tuple[str, ChatCompletion]:
        await answer.wait()
        return title_answer("Weekly Sales Report")

    title_model.side_effect = late
    otto_chat, thread, task = await _hand_over(user_id)
    first = _sent(0, otto_chat, _WORK)
    await save_rows(thread, [first])
    _thread_titled(mocker, "Sales Numbers Digest")

    await service._update_title_async(thread, first.content or "", user_id)
    answer.set()
    await asyncio.wait_for(asyncio.gather(*title_writes), _HANG_S)

    [kept] = await expert_tasks.list_chat_tasks(thread, user_id)
    assert kept.id == task.id
    assert kept.title == "Sales Numbers Digest" == await _title_of(thread)
