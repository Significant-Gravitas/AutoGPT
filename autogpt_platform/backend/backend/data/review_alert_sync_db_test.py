"""The review-alert sync against Postgres: a review that commits while a sync
reads the queue still rings the phone, because the sync reads one snapshot."""

import asyncio
from uuid import uuid4

import pytest
from prisma._base_client import AsyncBasePrisma
from prisma.models import PendingHumanReview, User

from backend.notifications import review_alerts
from backend.notifications.push import delivery, triggers
from backend.util.json import SafeJson
from backend.util.test import SpinTestServer

pytestmark = pytest.mark.asyncio(loop_scope="session")

_QUEUE_READS = {"count", "find_first", "find_many"}
_TIMEOUT_SECONDS = 30


@pytest.fixture
async def user_id(server: SpinTestServer):
    user_id = f"review-alerts-{uuid4()}"
    await User.prisma().create(
        data={"id": user_id, "email": f"{user_id}@example.com", "name": "Alerts"}
    )
    yield user_id
    await User.prisma().delete_many(where={"id": user_id})


@pytest.fixture
def sent(mocker):
    messages: list = []
    claimed: set[str] = set()

    async def _claim_once(key: str, _ttl_seconds: int) -> bool:
        if key in claimed:
            return False
        claimed.add(key)
        return True

    async def _send(_user_id, message):
        messages.append(message)
        return 1

    mocker.patch.object(triggers, "claim_once", side_effect=_claim_once)
    mocker.patch.object(delivery, "send_to_user", side_effect=_send)
    mocker.patch.object(delivery, "is_active_on_web", return_value=False)
    return messages


@pytest.mark.parametrize("unsynced", [0, 1], ids=["none-unsynced", "one-unsynced"])
async def test_each_review_committed_during_a_sync_rings_with_the_queue_size(
    mocker, user_id, sent, unsynced: int
):
    session_id = f"chat-{uuid4()}"
    await _add_review(user_id, session_id, "r0")
    await _sync(user_id, session_id)
    for number in range(1, unsynced + 1):
        await _add_review(user_id, session_id, f"r{number}")

    # The next sync reads the queue; one more review commits before its next read.
    first_read_done = asyncio.Barrier(2)
    committed = asyncio.Barrier(2)
    _pause_after_first_queue_read(mocker, first_read_done, committed)

    async def add_arrival():
        await asyncio.wait_for(first_read_done.wait(), _TIMEOUT_SECONDS)
        await _add_review(user_id, session_id, f"r{unsynced + 1}")
        await asyncio.wait_for(committed.wait(), _TIMEOUT_SECONDS)

    # A TaskGroup cancels and awaits the other task if one fails, so neither is
    # left holding the barrier or the sync's transaction into teardown.
    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(_sync(user_id, session_id))
        tasks.create_task(add_arrival())
    await _sync(user_id, session_id)

    assert [message.badge for message in sent] == list(range(1, unsynced + 3))


async def _add_review(user_id: str, session_id: str, name: str) -> None:
    await PendingHumanReview.prisma().create(
        data={
            "organizationId": "org-test",
            "nodeExecId": f"{session_id}-{name}",
            "userId": user_id,
            "chatSessionId": session_id,
            "payload": SafeJson({}),
        }
    )


async def _sync(user_id: str, session_id: str) -> None:
    await review_alerts.sync_awaiting_review(user_id, chat_session_id=session_id)
    await asyncio.gather(*list(review_alerts._push_tasks))


def _pause_after_first_queue_read(mocker, *barriers: asyncio.Barrier) -> None:
    """Holds the next read of the review queue, after it returns, on each barrier."""
    execute = AsyncBasePrisma._execute
    armed = True

    async def paused_execute(self, *, method, arguments, model=None, **kwargs):
        nonlocal armed
        result = await execute(
            self, method=method, arguments=arguments, model=model, **kwargs
        )
        if (
            armed
            and method in _QUEUE_READS
            and model is not None
            and model.__prisma_model__ == "PendingHumanReview"
        ):
            armed = False
            for barrier in barriers:
                await asyncio.wait_for(barrier.wait(), _TIMEOUT_SECONDS)
        return result

    mocker.patch.object(AsyncBasePrisma, "_execute", paused_execute)
