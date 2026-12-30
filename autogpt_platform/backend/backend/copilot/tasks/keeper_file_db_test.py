"""A reply that saves a file, kept against the real Postgres. In a chat
with no task, the turn the person asked for that ends with a saved file is a
finished task with that file: its result shows on Home like any other. A
chat with an open task puts the file on it. A subtask thread, a turn nobody
typed for, and a turn that did not complete start nothing."""

from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus
from prisma.models import ChatSession as PrismaChatSession
from prisma.models import ExpertTask

from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import (
    BASE_TIME,
    TURN_ENDED,
    assistant_row,
    file_written,
    save_rows,
    todo_call,
    user_row,
)
from backend.copilot.tasks.facts import TurnOutcome
from backend.copilot.tasks.keeper import TurnEnd, keep_tasks_after_turn
from backend.copilot.tasks.keeper_asks_fixtures import turn_ends
from backend.data.expert_task_fixtures import new_chat, new_expert, task_user
from backend.data.tenancy import tenancy_for_new_row
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")

S = ExpertTaskStatus
ASK = "Write up this week's numbers as a report"
DONE_TEXT = "The report is in report.md."


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    return mocker.patch.object(keeper, "tasks_enabled", return_value=True)


def _reply_saving(at: int, name: str = "report.md") -> list:
    return [*file_written(at, f"call-{at}", name), assistant_row(at + 2, DONE_TEXT)]


async def _tasks(chat_id: str) -> list[ExpertTask]:
    return await ExpertTask.prisma().find_many(
        where={"sessionId": chat_id}, order={"createdAt": "asc"}
    )


async def test_a_reply_that_only_saves_a_file_is_a_finished_task_with_it(user_id):
    chat_id = await new_chat(user_id, await new_expert(user_id))

    await turn_ends(user_id, chat_id, 1, [user_row(0, ASK), *_reply_saving(1)])

    [task] = await _tasks(chat_id)
    assert (task.status, task.origin) == (S.DONE, ExpertTaskOrigin.FILE)
    assert (task.originRef, task.title) == ("turn:turn-1", ASK)
    assert task.startMessageId == f"{chat_id}:msg-0"
    assert task.result is not None
    assert [file["name"] for file in task.result["files"]] == ["report.md"]
    assert task.result["summary"] == "Finished: report.md"
    assert task.seenAt is None, "a file is something to show"


async def test_a_file_saved_while_a_task_is_open_goes_on_that_task(user_id):
    chat_id = await new_chat(user_id)
    plan = todo_call(
        1, "plan", ("Gather the numbers", "in_progress"), ("Write", "todo")
    )
    await turn_ends(user_id, chat_id, 1, [user_row(0, ASK), *plan])

    await turn_ends(user_id, chat_id, 2, [user_row(3, "Go on"), *_reply_saving(4)])

    [task] = await _tasks(chat_id)
    assert task.origin == ExpertTaskOrigin.TODO_LIST
    assert task.result is not None
    assert [file["name"] for file in task.result["files"]] == ["report.md"]


async def test_a_second_reply_with_a_file_after_a_finished_one_is_a_task_too(
    user_id,
):
    chat_id = await new_chat(user_id)
    await turn_ends(user_id, chat_id, 1, [user_row(0, ASK), *_reply_saving(1)])

    again = [user_row(4, "Now the monthly one"), *_reply_saving(5, "month.md")]
    await turn_ends(user_id, chat_id, 2, again)

    first, second = await _tasks(chat_id)
    assert (first.status, second.status) == (S.DONE, S.DONE)
    assert second.title == "Now the monthly one"
    assert second.result is not None
    assert [file["name"] for file in second.result["files"]] == ["month.md"]


async def test_a_subtask_thread_saving_a_file_starts_nothing(user_id):
    """The chat that started the subtask keeps its task."""
    parent_id = await new_chat(user_id)
    organization_id, team_id = await tenancy_for_new_row(user_id, None)
    thread = await PrismaChatSession.prisma().create(
        data={
            "userId": user_id,
            "organizationId": organization_id,
            "teamId": team_id,
            "metadata": SafeJson(
                {"delegated_by_session_id": parent_id, "delegated_by_expert_id": None}
            ),
        }
    )
    # Typed in the thread itself, so only its being a subtask thread stops it.
    await turn_ends(user_id, thread.id, 1, [user_row(0, ASK), *_reply_saving(1)])

    assert await _tasks(thread.id) == []


@pytest.mark.parametrize(
    "woken_by",
    [
        user_row(0, "The subtask finished.", background_task_stage="followup"),
        user_row(0, "Your answers came in.", held_calls_answered=["x"]),
        user_row(0, "The venue list is ready.", from_session_id="other"),
    ],
    ids=["a subtask's follow-up", "an answered approval's wake", "another chat"],
)
async def test_a_file_saved_in_a_turn_nobody_typed_for_starts_nothing(
    user_id, woken_by
):
    chat_id = await new_chat(user_id)
    earlier = [user_row(0, ASK), assistant_row(1, "Sure.")]
    woken = woken_by.model_copy(update={"id": "msg-2", "sequence": 2})

    await turn_ends(user_id, chat_id, 1, [*earlier, woken, *_reply_saving(3)])

    assert await _tasks(chat_id) == []


@pytest.mark.parametrize("outcome", ["failed", "cancelled"])
async def test_a_turn_that_did_not_complete_starts_no_task_for_its_file(
    user_id, outcome: TurnOutcome
):
    chat_id = await new_chat(user_id)
    await save_rows(chat_id, [user_row(0, ASK), *_reply_saving(1)])

    await keep_tasks_after_turn(
        TurnEnd(
            user_id=user_id,
            session_id=chat_id,
            turn_id="turn-1",
            started_at=BASE_TIME,
            ended_at=TURN_ENDED,
            outcome=outcome,
        )
    )

    assert await _tasks(chat_id) == []
