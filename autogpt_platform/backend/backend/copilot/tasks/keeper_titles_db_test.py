"""A new task's short title through the keeper, against the real Postgres
(the title model and the small model stubbed): a task the keeper starts
that is not its chat's first gets a short title in the background; a
starter task keeps the title the person picked; and level 3 names a task
on its first keeping only when its title is still the plain one."""

import asyncio
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus
from prisma.models import ExpertTask

from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import (
    assistant_row,
    file_written,
    todo_call,
    user_row,
)
from backend.copilot.tasks.keeper_asks_fixtures import turn_ends
from backend.copilot.tasks.keeper_fixtures import words_reply
from backend.copilot.tasks.title_fixtures import title_answer
from backend.copilot.tasks.titles import create_titled
from backend.copilot.tasks.words import fallback_title
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import (
    new_chat,
    new_expert,
    new_task,
    task_draft,
    task_user,
)

pytestmark = pytest.mark.asyncio(loop_scope="session")

ASK = "Write up this week's numbers as a report"
AGAIN = (
    "Now the monthly one, with every client, what each of them paid and what "
    "changed since the last report"
)
PLAIN = fallback_title([], AGAIN)
# Only stops a hung test: every wait here is expected to finish at once.
_HANG_S = 30


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    return mocker.patch.object(keeper, "tasks_enabled", return_value=True)


def _reply_saving(at: int, name: str) -> list:
    return [*file_written(at, f"call-{at}", name), assistant_row(at + 2, "Done.")]


async def _tasks(chat_id: str) -> list[ExpertTask]:
    return await ExpertTask.prisma().find_many(
        where={"sessionId": chat_id}, order={"createdAt": "asc"}
    )


async def _two_file_replies(user_id: str) -> str:
    chat_id = await new_chat(user_id, await new_expert(user_id))
    await turn_ends(user_id, chat_id, 1, [user_row(0, ASK), *_reply_saving(1, "a.md")])
    again = [user_row(4, AGAIN), *_reply_saving(5, "month.md")]
    await turn_ends(user_id, chat_id, 2, again)
    return chat_id


async def test_a_file_task_in_a_chat_that_had_one_gets_a_short_title(
    user_id, title_model, title_writes
):
    title_model.return_value = title_answer("Monthly client report")

    chat_id = await _two_file_replies(user_id)
    await asyncio.wait_for(asyncio.gather(*title_writes), _HANG_S)

    first, second = await _tasks(chat_id)
    # The chat's first task waits for the chat's own title instead.
    assert (first.title, second.title) == (ASK, "Monthly client report")
    assert second.status == ExpertTaskStatus.DONE
    title_model.assert_awaited_once()
    assert title_model.await_args.args[0] == AGAIN


async def test_with_the_call_failing_and_level_3_off_the_plain_title_stays(
    user_id, title_model, title_writes
):
    chat_id = await _two_file_replies(user_id)
    await asyncio.wait_for(asyncio.gather(*title_writes), _HANG_S)

    _, second = await _tasks(chat_id)
    assert second.title == PLAIN
    title_model.assert_awaited_once()


async def _open_second_task(user_id: str, title_writes: list) -> str:
    """A chat whose first task is done, and a second one started during the
    reply whose short title failed."""
    chat_id = await new_chat(user_id)
    await new_task(
        task_draft(user_id, chat_id, origin_ref="call-0", title="Weekly report"),
        ExpertTaskStatus.DONE,
    )
    await create_titled(
        task_draft(
            user_id,
            chat_id,
            origin_ref="turn:turn-1",
            title=PLAIN,
            start_message_id=f"{chat_id}:msg-0",
            start_sequence=0,
            steps=(),
        ),
        ask=AGAIN,
        create=expert_tasks.create_expert_task,
    )
    await asyncio.wait_for(asyncio.gather(*title_writes), _HANG_S)
    return chat_id


async def test_with_the_call_failing_and_level_3_on_level_3_names_it_first_time(
    user_id, small_model, title_writes
):
    chat_id = await _open_second_task(user_id, title_writes)
    small_model.return_value = words_reply(title="Monthly client report")
    plan = todo_call(1, "plan", ("Gather the numbers", "in_progress"))

    await turn_ends(user_id, chat_id, 1, [user_row(0, AGAIN), *plan])

    _, task = await _tasks(chat_id)
    assert (task.status, task.title) == (
        ExpertTaskStatus.WORKING,
        "Monthly client report",
    )
    assert "- title:" in small_model.await_args.args[1][1]["content"]


async def test_level_3_names_an_open_task_only_on_its_first_keeping(
    user_id, small_model, title_writes
):
    chat_id = await _open_second_task(user_id, title_writes)
    small_model.side_effect = TimeoutError()
    plan = todo_call(1, "plan", ("Gather the numbers", "in_progress"))
    await turn_ends(user_id, chat_id, 1, [user_row(0, AGAIN), *plan])
    small_model.reset_mock(side_effect=True)
    small_model.return_value = words_reply(title="Monthly client report")

    moved = todo_call(
        4, "plan-2", ("Gather the numbers", "completed"), ("Write", "in_progress")
    )
    await turn_ends(user_id, chat_id, 2, [user_row(3, "Go on"), *moved])

    _, task = await _tasks(chat_id)
    assert task.title == PLAIN
    small_model.assert_not_called()


async def test_a_starter_task_keeps_the_title_the_person_picked(
    user_id, small_model, title_model, title_writes
):
    chat_id = await new_chat(user_id)
    await new_task(
        task_draft(
            user_id,
            chat_id,
            origin=ExpertTaskOrigin.STARTER,
            origin_ref="starter",
            title="Plan the offsite",
        )
    )
    small_model.return_value = words_reply(title="Something else", result="Done")
    plan = todo_call(1, "plan", ("Book the venue", "in_progress"))

    await turn_ends(user_id, chat_id, 1, [user_row(0, "Plan the offsite"), *plan])

    [task] = await _tasks(chat_id)
    assert task.title == "Plan the offsite"
    title_model.assert_not_awaited()
    assert title_writes == []
