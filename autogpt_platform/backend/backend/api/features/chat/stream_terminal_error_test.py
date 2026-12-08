import asyncio
import contextlib
from unittest.mock import AsyncMock, MagicMock

import orjson
import pytest
from fakeredis.aioredis import FakeRedis
from redis.exceptions import RedisError

from backend.api.features.chat import routes
from backend.api.features.chat.routes import _resume_response
from backend.copilot import stream_registry as registry
from backend.copilot.model import ChatSessionInfo
from backend.copilot.response_model import (
    StreamError,
    StreamFinish,
    StreamHeartbeat,
    StreamRecoveredError,
    StreamTextDelta,
)
from backend.data import db_accessors


@pytest.fixture(autouse=True)
def reader_keeps_access(mocker):
    """The stream checks, before it starts and once a second while it runs,
    that the reader may still see the chat; that reads the database, and the
    reader's access holds throughout here."""
    mocker.patch.object(
        routes,
        "credit_db",
        return_value=MagicMock(has_live_resource_access=AsyncMock(return_value=True)),
    )
    mocker.patch(
        "backend.data.db_accessors.require_exact_chat_session_scope", new=AsyncMock()
    )


async def wire(queue, cursor):
    session = MagicMock(
        spec=ChatSessionInfo, session_id="s", organization_id="org-1", team_id=None
    )
    response = _resume_response("s", queue, session, "user-1", cursor=cursor)
    return "".join([part async for part in response.body_iterator])


def parts(content):
    return [
        orjson.loads(line[6:])
        for line in content.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("cursor", [False, True])
@pytest.mark.parametrize("delivery", ["replay", "live_finish", "live_timeout"])
async def test_lost_error_reaches_response_with_real_turn_and_cursor(
    mocker, cursor, delivery
):
    async with FakeRedis(decode_responses=True) as redis:
        mocker.patch.object(registry, "get_redis_async", return_value=redis)
        real_xadd = redis.xadd

        async def lose_error(key, fields, *args, **kwargs):
            if (
                isinstance(registry._chunk_from_fields(fields), StreamError)
                or delivery == "live_timeout"
            ):
                raise RedisError("lost terminal publication")
            return await real_xadd(key, fields, *args, **kwargs)

        mocker.patch.object(redis, "xadd", side_effect=lose_error)
        await registry.create_session("s", None, "", "", turn_id="t")
        assert await registry.mark_session_completed(
            "s", "provider unavailable", error_code="provider_down", turn_id="t"
        )
        if delivery == "replay":
            queue = await registry.subscribe_to_turn("s", None, "t", "0-0")
        else:
            queue = asyncio.Queue()
            if delivery == "live_timeout":
                mocker.patch.object(redis, "xread", new=AsyncMock(return_value=[]))
            await registry._stream_listener("s", queue, "0-0", turn_id="t")
        content = await wire(queue, cursor)
        decoded = parts(content)
        assert decoded[0] == {
            "type": "data-turn-error",
            "data": {
                "turnId": "t",
                "errorText": "[code:provider_down] provider unavailable",
            },
            "transient": True,
        }
        assert decoded[1] == {
            "type": "error",
            "errorText": "[code:provider_down] provider unavailable",
        }
        assert content.count("data: [DONE]") == 1
        entries = await redis.xrange(registry._get_turn_stream_key("t"))
        ids = [line for line in content.splitlines() if line.startswith("id: ")]
        assert ids == [f"id: t:{entry_id}" for entry_id, _ in entries]
        assert ('"type":"finish"' in content) == (
            delivery != "live_timeout" or not cursor
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("stopped", [False, True])
async def test_success_and_explicit_stop_never_emit_terminal_error(mocker, stopped):
    mocker.patch.object(registry, "chat_db").return_value.set_turn_duration = (
        AsyncMock()
    )
    async with FakeRedis(decode_responses=True) as redis:
        mocker.patch.object(registry, "get_redis_async", return_value=redis)
        await registry.create_session("s", None, "", "", turn_id="t")
        await registry.mark_session_completed(
            "s",
            registry.CANCELLED_MESSAGE if stopped else None,
            skip_error_publish=stopped,
            turn_id="t",
        )
        queue = await registry.subscribe_to_turn("s", None, "t", "0-0")
        content = await wire(queue, True)
        assert '"type":"finish"' in content
        assert "error" not in content


@pytest.mark.asyncio
async def test_consumed_stored_error_is_not_recovered_in_response(mocker):
    async with FakeRedis(decode_responses=True) as redis:
        mocker.patch.object(registry, "get_redis_async", return_value=redis)
        await registry.create_session("s", None, "", "", turn_id="t")
        await registry.mark_session_completed("s", "failed", turn_id="t")
        entries = await redis.xrange(registry._get_turn_stream_key("t"))
        queue = await registry.subscribe_to_turn("s", None, "t", entries[0][0])
        content = await wire(queue, True)
        assert "error" not in content
        assert f"id: t:{entries[-1][0]}" in content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "transport", [StreamFinish(), StreamError(errorText="overflow")]
)
async def test_plain_transport_frames_do_not_end_cursor_turn(mocker, transport):
    mocker.patch.object(registry, "unsubscribe_from_session", new=AsyncMock())
    queue = asyncio.Queue()
    queue.put_nowait((None, StreamHeartbeat()))
    queue.put_nowait((None, transport))
    assert await wire(queue, True) == ": heartbeat\n\ndata: [DONE]\n\n"


@pytest.mark.parametrize("message", ["failed", "[code:provider_down] failed"])
def test_recovered_error_retains_strict_legacy_error_shape(message):
    ordinary = StreamError(errorText=message, code="provider_down")
    recovered = StreamRecoveredError(
        turn_id="t", errorText=message, code="provider_down"
    )
    expected = {"type": "error", "errorText": "[code:provider_down] failed"}
    assert parts(ordinary.to_sse()) == [expected]
    assert parts(recovered.to_sse())[1] == expected
    assert recovered.model_dump() == ordinary.model_dump()
    assert isinstance(recovered, StreamError)
    assert "id:" not in recovered.to_sse()


async def test_a_resumed_stream_stops_once_the_readers_access_goes(mocker):
    """A resumed stream holds no lease: it checks the reader's access once a
    second (here far more often) and ends, with no further frame, once it is
    gone, even while it waits for the next frame."""
    access = {"allowed": True}

    async def has_access(*_args) -> bool:
        return access["allowed"]

    mocker.patch.object(
        routes,
        "credit_db",
        return_value=MagicMock(
            has_live_resource_access=AsyncMock(side_effect=has_access)
        ),
    )
    mocker.patch.object(db_accessors.ChatSessionAccessGuard, "check_interval", 0.01)
    mocker.patch.object(registry, "unsubscribe_from_session", AsyncMock())
    queue: asyncio.Queue = asyncio.Queue()
    queue.put_nowait(("1-0", StreamTextDelta(id="t", delta="first")))
    session = MagicMock(
        spec=ChatSessionInfo, session_id="s", organization_id="org-1", team_id=None
    )
    frames = _resume_response("s", queue, session, "user-1", cursor=True)

    async with asyncio.timeout(30):
        iterator = frames.body_iterator
        assert "first" in await anext(iterator)
        access["allowed"] = False
        rest = [part async for part in iterator]

    assert rest == ["data: [DONE]\n\n"]


@pytest.mark.parametrize("access_goes", [False, True])
async def test_a_reader_who_stops_reading_cannot_hold_the_stream_open(
    mocker, access_goes
):
    """While its reader doesn't read, the stream waits in the send, where no
    guarded step runs. The send is cut off after its timeout, or as soon as
    the reader's access goes, rather than holding the stream open."""
    access = {"allowed": True}

    async def has_access(*_args) -> bool:
        return access["allowed"]

    mocker.patch.object(
        routes,
        "credit_db",
        return_value=MagicMock(
            has_live_resource_access=AsyncMock(side_effect=has_access)
        ),
    )
    mocker.patch.object(db_accessors.ChatSessionAccessGuard, "check_interval", 0.01)
    mocker.patch.object(
        routes, "CHAT_STREAM_SEND_TIMEOUT_SECONDS", 60.0 if access_goes else 0.05
    )
    mocker.patch.object(registry, "unsubscribe_from_session", AsyncMock())
    queue: asyncio.Queue = asyncio.Queue()
    queue.put_nowait(("1-0", StreamTextDelta(id="t", delta="first")))
    queue.put_nowait(("2-0", StreamTextDelta(id="t", delta="second")))
    session = MagicMock(
        spec=ChatSessionInfo, session_id="s", organization_id="org-1", team_id=None
    )
    body = _resume_response("s", queue, session, "user-1", cursor=True).body_iterator
    sent: list[str] = []

    async def relay() -> None:
        # As the response sends each frame before reading the next: this
        # reader takes the first frame, then stops reading.
        async for frame in body:
            sent.append(frame)
            if len(sent) == 2:
                access["allowed"] = not access_goes
                await asyncio.Event().wait()

    relaying = asyncio.create_task(relay())
    async with asyncio.timeout(10):
        await asyncio.gather(relaying, return_exceptions=True)

    assert relaying.cancelled()
    assert "second" in sent[1]
    # The stream's own terminator, sent from its finally, can't go out on a
    # closed stream.
    with contextlib.suppress(RuntimeError):
        await body.aclose()
