"""A finished task leads with what the Expert found, kept against the real
Postgres with the small model off: when the Expert gave no conclusion with
its next step, the sentence in the reply that finished the task that states
the result is the lead Home and the chat card show; with none, the card
says the task is finished."""

from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskStatus
from prisma.models import ExpertTask as PrismaExpertTask

from backend.api.features.tasks.views import ViewInputs, task_view
from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import (
    assistant_row,
    file_written,
    todo_call,
    user_row,
)
from backend.copilot.tasks.keeper_asks_fixtures import turn_ends
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, new_expert, task_user
from backend.data.expert_task_models import ExpertTask

pytestmark = pytest.mark.asyncio(loop_scope="session")

S = ExpertTaskStatus
ASK = (
    "Research three tools for scheduling social posts, then write a one-page "
    "comparison as a file. Plan it as a to-do list first."
)
STEPS = (
    "Shortlist three scheduling tools",
    "Compare prices and networks",
    "Write the one-page comparison",
)
PICK_REPLY = (
    "I compared Buffer, Hootsuite and Later and saved the comparison in "
    "scheduling-tools.md.\n\n"
    "**My pick is Buffer.** It is the cheapest plan that covers every network "
    "you use."
)


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    return mocker.patch.object(keeper, "tasks_enabled", return_value=True)


async def _finished_with(user_id: str, reply: str) -> ExpertTask:
    """A to-do list of three steps in one turn; in the next, every step
    ticked, the comparison saved and *reply* as the last words."""
    chat_id = await new_chat(user_id, await new_expert(user_id))
    plan = todo_call(
        1,
        "plan",
        (STEPS[0], "in_progress"),
        (STEPS[1], "pending"),
        (STEPS[2], "pending"),
    )
    await turn_ends(user_id, chat_id, 1, [user_row(0, ASK), *plan])
    done = todo_call(4, "done", *((step, "completed") for step in STEPS))
    await turn_ends(
        user_id,
        chat_id,
        2,
        [
            user_row(3, "Go on and finish it."),
            *done,
            *file_written(6, "save", "scheduling-tools.md"),
            assistant_row(8, reply),
        ],
    )
    row = await PrismaExpertTask.prisma().find_first_or_raise(
        where={"sessionId": chat_id}
    )
    task = await expert_tasks.get_expert_task(row.id, user_id)
    assert task is not None and task.status == S.DONE
    return task


async def test_a_finished_comparison_leads_with_the_pick_in_its_last_reply(user_id):
    task = await _finished_with(user_id, PICK_REPLY)

    assert task.result is not None
    assert task.result.found == "My pick is Buffer."
    assert task_view(task, ViewInputs()).result_lead == "My pick is Buffer."


async def test_a_reply_with_no_conclusion_still_says_the_task_is_finished(user_id):
    task = await _finished_with(
        user_id, "The comparison is in scheduling-tools.md, with every price checked."
    )

    assert task.result is not None
    assert task.result.found == ""
    lead = task_view(task, ViewInputs()).result_lead
    assert lead is not None and lead.startswith("I finished “")
