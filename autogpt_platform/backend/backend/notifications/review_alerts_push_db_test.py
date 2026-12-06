"""A chat approval rings the person's phone once, when it is parked, unless a
task that needs the person already asks for it: Otto's task email tells those.
With tasks on, the push follows the chat alert's count, which leaves them out.
Against the real Postgres, with only the phone itself stubbed."""

from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskStatus

from backend.data.expert_task_fixtures import new_chat, task_user
from backend.notifications import review_alerts
from backend.notifications.review_alerts_task_db_test import (
    _alert,
    _task_holding,
    _waiting_review,
)
from backend.notifications.review_push_fixtures import pushes_settled, stub_phone

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture
def phone(mocker) -> AsyncMock:
    return stub_phone(mocker)


async def _sync(user_id: str, chat: str, *, tasks_on: bool = True) -> None:
    """The sync a parked or answered card runs, and the push it starts."""
    switch = AsyncMock(return_value=tasks_on)
    with patch.object(review_alerts, "tasks_enabled", switch):
        await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat)
    await pushes_settled()


async def test_with_tasks_on_a_card_no_task_holds_rings_the_phone_once(user_id, phone):
    chat = await new_chat(user_id)
    await _waiting_review(user_id, chat, "call-1")

    await _sync(user_id, chat)
    await _sync(user_id, chat)

    phone.assert_awaited_once()
    assert phone.await_args.args[1].badge == 1


async def test_a_card_a_task_asks_the_person_for_rings_nothing(user_id, phone):
    chat = await new_chat(user_id)
    review = await _waiting_review(user_id, chat, "call-1")
    await _task_holding(user_id, chat, review, "call-1", ExpertTaskStatus.NEEDS_YOU)

    await _sync(user_id, chat)

    phone.assert_not_awaited()
    assert await _alert(user_id, chat) is None


async def test_with_tasks_off_a_card_a_task_holds_rings_as_before(user_id, phone):
    chat = await new_chat(user_id)
    review = await _waiting_review(user_id, chat, "call-1")
    await _task_holding(user_id, chat, review, "call-1", ExpertTaskStatus.NEEDS_YOU)

    await _sync(user_id, chat, tasks_on=False)

    phone.assert_awaited_once()


async def test_a_new_card_rings_beside_one_a_task_asks_for(user_id, phone):
    """The badge counts only the cards no task asks the person for."""
    chat = await new_chat(user_id)
    held = await _waiting_review(user_id, chat, "call-1")
    await _task_holding(user_id, chat, held, "call-1", ExpertTaskStatus.NEEDS_YOU)
    await _sync(user_id, chat)
    await _waiting_review(user_id, chat, "call-2")

    await _sync(user_id, chat)

    phone.assert_awaited_once()
    assert phone.await_args.args[1].badge == 1


async def test_an_alert_pass_during_a_new_cards_sync_leaves_it_its_ring(user_id, phone):
    """The alert engine re-derives a chat's alert on each pass and writes its
    count, so a pass that lands while a new card's sync reads the chat's tasks
    already counts the card. The sync compares with the count from before
    that pass, so the card still rings."""
    chat = await new_chat(user_id)
    await _waiting_review(user_id, chat, "call-1")
    await _sync(user_id, chat)
    await _waiting_review(user_id, chat, "call-2")
    passes: list[str] = []

    async def switch(_user_id: str) -> bool:
        if not passes:
            passes.append(chat)
            await review_alerts.sync_chat_review_alert(user_id, chat)
        return True

    with patch.object(review_alerts, "tasks_enabled", AsyncMock(side_effect=switch)):
        await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat)
    await pushes_settled()

    assert passes == [chat]
    assert [call.args[1].badge for call in phone.await_args_list] == [1, 2]
