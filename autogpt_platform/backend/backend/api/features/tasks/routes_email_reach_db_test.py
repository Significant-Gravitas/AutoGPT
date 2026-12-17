"""A chat's tasks say whether Otto's task email can reach the person, so its
task card promises an email only when one can come; against the real
database. Each gate on its own is pinned in ``data/task_email_reach_db_test``."""

from unittest.mock import AsyncMock

import pytest
from prisma.enums import SubscriptionTier
from prisma.models import User

from backend.data import task_email_reach
from backend.data.expert_task_fixtures import new_chat
from backend.data.task_email_reach_fixtures import mail_account, turn_mail_on
from backend.util.exceptions import DatabaseError

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture(autouse=True)
def mail_on(monkeypatch: pytest.MonkeyPatch) -> None:
    turn_mail_on(monkeypatch)


async def _email_reachable(client_for, user_id: str) -> bool:
    chat = await new_chat(user_id)
    async with client_for(user_id) as client:
        response = await client.get(f"/api/tasks/chat/{chat}")
    assert response.status_code == 200
    return response.json()["email_reachable"]


async def test_the_chat_says_the_email_reaches_a_subscriber_with_alerts_on(
    client_for, tasks_on
):
    async with mail_account() as user_id:
        assert await _email_reachable(client_for, user_id) is True
        await User.prisma().update(where={"id": user_id}, data={"alertsEnabled": False})
        assert await _email_reachable(client_for, user_id) is False


async def test_the_chat_says_no_email_outside_the_product_mail_audience(
    client_for, tasks_on
):
    async with mail_account(tier=SubscriptionTier.NO_TIER) as user_id:
        assert await _email_reachable(client_for, user_id) is False


async def test_a_failed_read_still_answers_the_chats_tasks(
    client_for, tasks_on, mocker
):
    mocker.patch.object(
        task_email_reach,
        "email_verification_of",
        AsyncMock(side_effect=DatabaseError("auth identity unreadable")),
    )
    async with mail_account() as user_id:
        assert await _email_reachable(client_for, user_id) is False
