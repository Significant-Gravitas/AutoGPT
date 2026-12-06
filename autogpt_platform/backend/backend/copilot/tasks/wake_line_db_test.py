"""The wake row an answer writes names the task the answer belongs to, only
while tasks are on (Postgres and Redis, the gate's own helpers)."""

from unittest.mock import AsyncMock, patch

import pytest
from prisma.enums import ReviewStatus

from backend.copilot.gate import held
from backend.copilot.gate.held_db_test import _answer, _hold, _new_session
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import task_draft
from backend.data.expert_task_models import ExpertTaskLinkDraft

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture
def gate_on(mocker):
    mocker.patch("backend.copilot.gate.is_feature_enabled", return_value=True)


@pytest.fixture
def tasks_on(mocker):
    mocker.patch("backend.copilot.tasks.wake_line.tasks_enabled", return_value=True)


async def _woken_with(user_id: str, session_id: str) -> str:
    dispatch = AsyncMock()
    with patch("backend.copilot.executor.utils.dispatch_turn", dispatch):
        await held.wake(user_id, session_id)
    dispatch.assert_awaited_once()
    return dispatch.await_args.kwargs["message"]


async def _task(user_id: str, session_id: str, title: str, ref: str):
    return await expert_tasks.create_expert_task(
        task_draft(user_id, session_id, origin_ref=ref, title=title)
    )


async def test_the_wake_names_the_task_its_approval_belongs_to(
    setup_test_user, test_user_id, gate_on, tasks_on
):
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "invoices")
    task = await _task(test_user_id, session.session_id, "Send the invoices", "a")
    await _task(test_user_id, session.session_id, "Another task", "b")
    await expert_tasks.link_task(
        task.id,
        test_user_id,
        ExpertTaskLinkDraft(kind="approval", ref_id=review_id, tool_call_id="call-1"),
    )
    await _answer(review_id, ReviewStatus.APPROVED)

    message = await _woken_with(test_user_id, session.session_id)

    assert message == (
        f'Answers came in for the task "Send the invoices". {held.WAKE_MESSAGE}'
    )


async def test_an_answer_not_yet_linked_names_the_chats_newest_open_task(
    setup_test_user, test_user_id, gate_on, tasks_on
):
    """The keeper links a card after its turn; an answer can come first."""
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "early")
    await _hold(session, test_user_id, "still waiting")
    await _task(test_user_id, session.session_id, "Older task", "a")
    await _task(test_user_id, session.session_id, "Newer task", "b")
    await _answer(review_id, ReviewStatus.APPROVED)

    message = await _woken_with(test_user_id, session.session_id)

    assert message == (
        'Answers came in for the task "Newer task". '
        f"{held.WAKE_MESSAGE} 1 more still waits for my answer."
    )


async def test_a_chat_with_no_task_wakes_as_it_always_has(
    setup_test_user, test_user_id, gate_on, tasks_on
):
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "no task")
    await _answer(review_id, ReviewStatus.APPROVED)

    assert await _woken_with(test_user_id, session.session_id) == held.WAKE_MESSAGE


async def test_with_tasks_off_the_wake_never_names_a_task(
    setup_test_user, test_user_id, gate_on
):
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "off")
    await _task(test_user_id, session.session_id, "Send the invoices", "a")
    await _answer(review_id, ReviewStatus.APPROVED)

    assert await _woken_with(test_user_id, session.session_id) == held.WAKE_MESSAGE
