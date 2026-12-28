"""The review-alert sync against Postgres: it works with the connection
pooler's setting, as dev and production run, and a review that commits while a
sync reads the queue still rings the phone, because the sync reads one
snapshot."""

import asyncio
from uuid import uuid4

import pytest
from prisma import Prisma, _registry
from prisma._base_client import AsyncBasePrisma
from prisma.enums import AlertConditionStatus, ReviewStatus
from prisma.models import AlertCondition, PendingHumanReview, User

from backend.data import db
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


@pytest.fixture(params=["direct", "pooler"])
async def connection(request, user_id):
    """The client the sync reads with: as the tests connect, or with the
    setting dev and production need behind their connection pooler, which makes
    Prisma run a statement of its own first in every transaction."""
    if request.param == "direct":
        yield
        return
    client = Prisma(
        auto_register=False,
        datasource={"url": db.add_param(db.DATABASE_URL, "pgbouncer", "true")},
    )
    await client.connect()
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(db, "prisma", client)
            patch.setattr(_registry, "_registered_client", client)
            yield
    finally:
        await client.disconnect(db.DISCONNECT_TIMEOUT)


async def test_the_alert_is_raised_counted_and_cleared(user_id, sent, connection):
    session_id = f"chat-{uuid4()}"
    for name in ("r0", "r1"):
        await _add_review(user_id, session_id, name)
        await _sync(user_id, session_id)

    alert = await AlertCondition.prisma().find_first_or_raise(where={"userId": user_id})
    assert alert.causeKey == f"awaiting_review:chat:{session_id}"
    assert alert.status == AlertConditionStatus.PENDING
    assert alert.data["count"] == 2
    assert [message.badge for message in sent] == [1, 2]

    await PendingHumanReview.prisma().update_many(
        where={"userId": user_id}, data={"status": ReviewStatus.APPROVED}
    )
    await _sync(user_id, session_id)

    alert = await AlertCondition.prisma().find_first_or_raise(where={"userId": user_id})
    assert alert.status == AlertConditionStatus.RESOLVED


@pytest.mark.parametrize("unsynced", [0, 1], ids=["none-unsynced", "one-unsynced"])
async def test_each_review_committed_during_a_sync_rings_with_the_queue_size(
    mocker, user_id, sent, connection, unsynced: int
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
    # left holding the barrier into teardown.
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
