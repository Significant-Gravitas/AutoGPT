"""A chat a dead worker left ``running`` against the real slot, stream and
lock: a scheduled turn takes it over, and never a chat whose turn may be alive."""

import uuid
from collections.abc import AsyncIterator, Awaitable
from datetime import UTC, datetime, timedelta
from typing import cast
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from prisma.models import User
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import RedisClusterException

from backend.copilot import orphaned_turns, stream_registry
from backend.copilot.active_turns import ORPHAN_RUNNING_RESET_SECONDS, SessionNotIdle
from backend.copilot.executor import utils
from backend.copilot.model import (
    CHAT_STATUS_IDLE,
    CHAT_STATUS_RUNNING,
    create_chat_session,
    get_chat_session,
    invalidate_session_cache,
)
from backend.data.db import execute_raw_with_schema, query_raw_with_schema
from backend.data.db_accessors import chat_db
from backend.data.redis_client import get_redis_async
from backend.util.test import SpinTestServer

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.mark.parametrize("inflight_cap", [15, 1])
async def test_a_scheduled_turn_takes_over_a_chat_whose_worker_died_mid_turn(
    chat: "Chat", monkeypatch: pytest.MonkeyPatch, inflight_cap: int
):
    """At a cap of one, the dead turn itself is what fills the cap."""
    monkeypatch.setattr(utils, "get_inflight_turn_limit", lambda: inflight_cap)
    await chat.schedule("dead-turn")
    await chat.lose_the_stream()
    await chat.age(ORPHAN_RUNNING_RESET_SECONDS + 1)

    await chat.schedule("next-turn")

    assert await chat.current_turn() == (CHAT_STATUS_RUNNING, "next-turn")
    assert chat.sent == ["dead-turn", "next-turn"]


@pytest.mark.parametrize(
    "sign_of_life", ["lock", "lock and a stale stream", "stream", "recent write"]
)
async def test_a_scheduled_turn_is_refused_while_the_chats_turn_may_be_alive(
    chat: "Chat", sign_of_life: str
):
    """Each sign alone is enough: a worker's lock with its stream gone or past
    the age that closes it, a turn still queued with its stream and no lock,
    one admitted a moment ago."""
    await chat.schedule("live-turn")
    if sign_of_life in ("lock", "recent write"):
        await chat.lose_the_stream()
    if sign_of_life == "lock and a stale stream":
        await chat.age_the_stream(utils.COPILOT_CONSUMER_TIMEOUT_SECONDS + 600)
    if sign_of_life.startswith("lock"):
        await chat.hold_the_lock()
    if sign_of_life != "recent write":
        await chat.age(3600)

    with pytest.raises(SessionNotIdle):
        await chat.schedule("next-turn")

    assert await chat.current_turn() == (CHAT_STATUS_RUNNING, "live-turn")
    assert chat.sent == ["live-turn"]


@pytest.mark.parametrize("error", [RedisConnectionError, RedisClusterException])
async def test_a_schedule_is_refused_as_busy_while_redis_cannot_say(
    chat: "Chat", monkeypatch: pytest.MonkeyPatch, error: type[Exception]
):
    """``SessionNotIdle`` is what makes the scheduler retry a one-time message;
    any other error loses it."""
    await chat.schedule("quiet-turn")
    await chat.age(3600)
    monkeypatch.setattr(
        orphaned_turns, "get_redis_async", AsyncMock(side_effect=error("down"))
    )

    with pytest.raises(SessionNotIdle):
        await chat.schedule("next-turn")

    assert await chat.current_turn() == (CHAT_STATUS_RUNNING, "quiet-turn")


async def test_a_turn_that_ends_late_leaves_the_slot_to_its_successor(
    chat: "Chat", monkeypatch: pytest.MonkeyPatch
):
    """The bad order, forced: the next turn is scheduled after the ending one
    has dropped its stream and lock and before it gives its slot back."""
    await chat.schedule("ending-turn")
    await chat.hold_the_lock()
    await chat.age(3600)
    release_turn_slot = stream_registry.release_turn_slot

    async def overtaken(*args: str) -> None:
        await chat.schedule("next-turn")
        await release_turn_slot(*args)

    monkeypatch.setattr(stream_registry, "release_turn_slot", overtaken)
    await stream_registry.mark_session_completed(chat.session_id, turn_id="ending-turn")

    assert await chat.current_turn() == (CHAT_STATUS_RUNNING, "next-turn")
    with pytest.raises(SessionNotIdle):
        await chat.schedule("third-turn")


@pytest.mark.parametrize("turn_id", ["ending-turn", ""])
async def test_a_turn_that_ends_gives_its_own_slot_back(chat: "Chat", turn_id: str):
    """Also when its caller doesn't name the turn, as an older one may not."""
    await chat.schedule("ending-turn")

    await stream_registry.mark_session_completed(chat.session_id, turn_id=turn_id)

    assert await chat_db().get_chat_session_status(chat.session_id) == CHAT_STATUS_IDLE


async def test_a_released_chat_is_not_read_as_running_from_the_cache(chat: "Chat"):
    await chat.schedule("dead-turn")
    await chat.lose_the_stream()
    await chat.age(3600)
    await invalidate_session_cache(chat.session_id)
    cached = await get_chat_session(chat.session_id)
    assert cached and cached.chat_status == CHAT_STATUS_RUNNING

    assert await orphaned_turns.release_orphaned_turn(chat.user_id, chat.session_id)

    fresh = await get_chat_session(chat.session_id)
    assert fresh and fresh.chat_status == CHAT_STATUS_IDLE


async def test_of_two_schedules_that_both_find_the_chat_orphaned_one_gets_it(
    chat: "Chat", monkeypatch: pytest.MonkeyPatch
):
    """The bad order, forced: the first schedule takes the chat after the
    second has found it orphaned and before the second releases it."""
    await chat.schedule("dead-turn")
    await chat.lose_the_stream()
    await chat.age(3600)
    has_live_turn = orphaned_turns.has_live_turn

    async def overtaken(session_id: str) -> bool:
        live = await has_live_turn(session_id)
        monkeypatch.setattr(orphaned_turns, "has_live_turn", has_live_turn)
        await chat.schedule("first")
        return live

    monkeypatch.setattr(orphaned_turns, "has_live_turn", overtaken)
    with pytest.raises(SessionNotIdle):
        await chat.schedule("second")

    assert await chat.current_turn() == (CHAT_STATUS_RUNNING, "first")
    assert chat.sent == ["dead-turn", "first"]


class Chat:
    def __init__(self, user_id: str, session_id: str, publish: AsyncMock):
        self.user_id = user_id
        self.session_id = session_id
        self._publish = publish

    @property
    def sent(self) -> list[str]:
        """The turns handed to the executor's queue."""
        return [call.kwargs["turn_id"] for call in self._publish.await_args_list]

    async def schedule(self, turn_id: str) -> None:
        await utils.schedule_turn(
            session_id=self.session_id,
            user_id=self.user_id,
            turn_id=turn_id,
            message="The daily message",
        )

    async def lose_the_stream(self) -> None:
        redis = await get_redis_async()
        await redis.delete(stream_registry.get_session_meta_key(self.session_id))

    async def age_the_stream(self, seconds: int) -> None:
        redis = await get_redis_async()
        created_at = datetime.now(UTC) - timedelta(seconds=seconds)
        await cast(
            Awaitable[int],
            redis.hset(
                stream_registry.get_session_meta_key(self.session_id),
                "created_at",
                created_at.isoformat(),
            ),
        )

    async def hold_the_lock(self) -> None:
        redis = await get_redis_async()
        await redis.set(utils.get_session_lock_key(self.session_id), "pod", ex=60)

    async def age(self, seconds: int) -> None:
        await execute_raw_with_schema(
            'UPDATE {schema_prefix}"ChatSession" SET "updatedAt"=$2::timestamptz '
            "WHERE id=$1",
            self.session_id,
            datetime.now(UTC) - timedelta(seconds=seconds),
        )

    async def current_turn(self) -> tuple[str | None, str | None]:
        rows = await query_raw_with_schema(
            """SELECT metadata->>'_active_turn_id' AS turn
            FROM {schema_prefix}"ChatSession" WHERE id=$1""",
            self.session_id,
        )
        return await chat_db().get_chat_session_status(self.session_id), rows[0]["turn"]


@pytest_asyncio.fixture(loop_scope="session")
async def chat(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Chat]:
    user_id = str(uuid.uuid4())
    await User.prisma().create(
        data={"id": user_id, "email": f"orphaned-turns-{user_id}@example.com"}
    )
    publish = AsyncMock()
    monkeypatch.setattr(utils, "enqueue_copilot_turn", publish)
    session = await create_chat_session(user_id, dry_run=False)
    chat = Chat(user_id, session.session_id, publish)
    try:
        yield chat
    finally:
        await chat.lose_the_stream()
        redis = await get_redis_async()
        await redis.delete(utils.get_session_lock_key(chat.session_id))
        await User.prisma().delete(where={"id": user_id})
