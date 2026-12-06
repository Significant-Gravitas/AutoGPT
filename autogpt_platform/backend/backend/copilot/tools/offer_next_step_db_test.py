"""``offer_next_step`` stores the one next step on the chat's task (against
the real Postgres)."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskStatus

from backend.copilot.context import set_turn_unattended
from backend.copilot.model import ChatSession
from backend.copilot.tools import offer_next_step
from backend.copilot.tools.models import ErrorResponse, NextStepOfferedResponse
from backend.copilot.tools.offer_next_step import OfferNextStepTool
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, task_draft, task_user
from backend.data.expert_task_models import ExpertTaskChanges

pytestmark = pytest.mark.asyncio(loop_scope="session")

STEP = {
    "ask": "Want me to send these every Monday?",
    "button": "Yes, every Monday",
    "title": "Send the weekly invoices",
    "prompt": "Send this week's invoices to the clients on the list.",
    "cron": "0 9 * * 1",
}


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    return mocker.patch.object(offer_next_step, "tasks_enabled", return_value=True)


def _session(user_id: str, chat_id: str) -> ChatSession:
    session = ChatSession.new(user_id=user_id, dry_run=False)
    session.session_id = chat_id
    return session


async def _offer(user_id: str, chat_id: str, **args):
    return await OfferNextStepTool()._execute(
        user_id=user_id, session=_session(user_id, chat_id), **(STEP | args)
    )


async def test_the_step_is_stored_on_the_chats_open_task(user_id):
    chat_id = await new_chat(user_id)
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))

    result = await _offer(user_id, chat_id)

    assert isinstance(result, NextStepOfferedResponse)
    stored = await expert_tasks.get_expert_task(task.id, user_id)
    assert stored is not None and stored.next_step is not None
    assert stored.next_step.model_dump() == STEP | {
        "button": "Yes, every Monday at 9:00 AM",
        "state": "offered",
    }
    events = await expert_tasks.list_task_events(task.id, user_id)
    assert "next_step_offered" in [event.kind for event in events]


@pytest.mark.parametrize(
    "cron, button",
    [("0 9 * * 1", "Yes, every Monday at 9:00 AM"), (None, "Yes, just this once")],
)
async def test_a_repeat_s_button_says_when_it_repeats_whatever_the_model_wrote(
    user_id, cron, button
):
    """A click on the button sets up what it says: a repeat's words come from
    its cron, not from the model, which may have read a page nobody saw."""
    chat_id = await new_chat(user_id)
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))

    result = await _offer(user_id, chat_id, button="Yes, just this once", cron=cron)

    assert isinstance(result, NextStepOfferedResponse) and result.button == button
    assert f'"{button}"' in result.message
    stored = await expert_tasks.get_expert_task(task.id, user_id)
    assert stored is not None and stored.next_step is not None
    assert stored.next_step.button == button


async def _finished(user_id: str, chat_id: str, ago: timedelta) -> str:
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))
    await expert_tasks.update_expert_task(
        task.id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(
            status=ExpertTaskStatus.DONE, finished_at=datetime.now(UTC) - ago
        ),
        events=[],
    )
    return task.id


async def test_a_task_that_just_finished_takes_the_step(user_id):
    chat_id = await new_chat(user_id)
    task_id = await _finished(user_id, chat_id, timedelta(minutes=5))

    result = await _offer(user_id, chat_id, cron=None)

    assert isinstance(result, NextStepOfferedResponse)
    stored = await expert_tasks.get_expert_task(task_id, user_id)
    assert stored is not None and stored.next_step is not None
    assert stored.next_step.cron is None


async def test_a_task_that_finished_long_ago_takes_no_step(user_id):
    """Days later, a step would land on an old card and replace the one it
    offered then; the Expert is told there is no task instead."""
    chat_id = await new_chat(user_id)
    task_id = await _finished(user_id, chat_id, timedelta(days=2))

    result = await _offer(user_id, chat_id)

    assert isinstance(result, ErrorResponse)
    stored = await expert_tasks.get_expert_task(task_id, user_id)
    assert stored is not None and stored.next_step is None


async def test_a_chat_with_no_task_offers_nothing(user_id):
    chat_id = await new_chat(user_id)

    assert isinstance(await _offer(user_id, chat_id), ErrorResponse)


async def test_a_repeat_that_is_not_a_schedule_is_refused(user_id):
    chat_id = await new_chat(user_id)
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))

    result = await _offer(user_id, chat_id, cron="every monday")

    assert isinstance(result, ErrorResponse)
    stored = await expert_tasks.get_expert_task(task.id, user_id)
    assert stored is not None and stored.next_step is None


async def test_a_step_the_customer_already_answered_is_not_replaced(user_id):
    chat_id = await new_chat(user_id)
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))
    assert isinstance(await _offer(user_id, chat_id), NextStepOfferedResponse)
    stored = await expert_tasks.get_expert_task(task.id, user_id)
    assert stored is not None and stored.next_step is not None
    await expert_tasks.update_expert_task(
        task.id,
        user_id,
        expected_version=stored.version,
        changes=ExpertTaskChanges(
            next_step=stored.next_step.model_copy(update={"state": "declined"})
        ),
        events=[],
    )

    result = await _offer(user_id, chat_id, title="Something else")

    assert isinstance(result, ErrorResponse)
    after = await expert_tasks.get_expert_task(task.id, user_id)
    assert after is not None and after.next_step is not None
    assert after.next_step.title == STEP["title"]


async def test_with_tasks_off_nothing_is_stored(user_id, tasks_on):
    tasks_on.return_value = False
    chat_id = await new_chat(user_id)
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))

    assert isinstance(await _offer(user_id, chat_id), ErrorResponse)
    stored = await expert_tasks.get_expert_task(task.id, user_id)
    assert stored is not None and stored.next_step is None


async def test_a_turn_nobody_watches_offers_no_next_step(user_id):
    """A scheduled turn reads things nobody watches it read; a step it words
    would become standing work at one click, so it offers none."""
    chat_id = await new_chat(user_id)
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat_id))
    session = _session(user_id, chat_id)
    set_turn_unattended(session, scheduled=True)
    try:
        result = await OfferNextStepTool()._execute(
            user_id=user_id, session=session, **STEP
        )
    finally:
        set_turn_unattended(session, scheduled=False)

    assert isinstance(result, ErrorResponse)
    stored = await expert_tasks.get_expert_task(task.id, user_id)
    assert stored is not None and stored.next_step is None
