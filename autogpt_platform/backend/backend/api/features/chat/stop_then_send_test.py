"""Stop, then a message sent before the stop has settled, on real Redis.

The cancel route and the send route meet in the turn's stream meta and the
follow-up buffer, so both run against Redis here; the executor and the
database are stubbed at their boundaries.
"""

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import fastapi
import pytest
import pytest_mock
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from httpx import ASGITransport, AsyncClient
from redis.exceptions import RedisError

from backend.api.features.chat import routes as chat_routes
from backend.copilot import pending_message_helpers
from backend.copilot import pending_messages as pending_messages_module
from backend.copilot import stream_registry
from backend.copilot.active_turns import SessionNotIdle
from backend.copilot.executor.utils import get_session_released_key
from backend.copilot.pending_message_helpers import queue_user_message, stop_follow_ups
from backend.copilot.pending_messages import (
    PendingMessage,
    clear_pending_messages_unsafe,
    drain_pending_or_close,
    peek_pending_messages,
    push_pending_message,
)
from backend.data import redis_client
from backend.data.redis_helpers import as_str
from backend.util.testing import cancel_left_running, is_tcp_port_reachable

pytestmark = pytest.mark.skipif(
    not is_tcp_port_reachable(redis_client.HOST, redis_client.PORT),
    reason="no local Redis reachable; the stream registry needs one to run",
)

app = fastapi.FastAPI()
app.include_router(chat_routes.router)


@pytest.fixture(autouse=True)
def auth(mock_jwt_user):
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    app.dependency_overrides[get_request_context] = mock_jwt_user["get_request_context"]
    yield
    app.dependency_overrides.clear()


@pytest.fixture
async def session_id():
    session_id = f"stop-send-{uuid.uuid4().hex}"
    yield session_id
    redis = await redis_client.get_redis_async()
    await redis.delete(stream_registry.get_session_meta_key(session_id))
    await redis.delete(get_session_released_key(session_id))
    await clear_pending_messages_unsafe(session_id)


# Each test that takes ``last_look_closed`` also runs after the turn's last look
# found the buffer empty and closed it to follow-ups (#17249).
@pytest.mark.parametrize("last_look_closed", [False, True])
async def test_a_message_sent_while_a_stop_settles_runs_as_the_next_turn(
    mocker: pytest_mock.MockerFixture,
    session_id: str,
    test_user_id: str,
    last_look_closed: bool,
) -> None:
    stopped_turn = f"stopped-{uuid.uuid4().hex}"
    await stream_registry.create_session(
        session_id, test_user_id, "chat_stream", "chat", turn_id=stopped_turn
    )
    if last_look_closed:
        await _last_look(session_id, stopped_turn)
    await push_pending_message(session_id, PendingMessage(content="typed before"))
    await push_pending_message(
        session_id,
        PendingMessage(content="from another chat", metadata={"from_session_id": "x"}),
    )
    world = _stub_boundaries(mocker, test_user_id)

    async def executor_confirms_the_stop() -> None:
        await world.send_reached_gate.wait()
        await stream_registry.mark_session_completed(
            session_id,
            error_message=stream_registry.CANCELLED_MESSAGE,
            skip_error_publish=True,
            turn_id=stopped_turn,
        )
        await _executor_lets_go(session_id, stopped_turn)

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        cancel = asyncio.create_task(client.post(f"/sessions/{session_id}/cancel"))
        await asyncio.wait_for(world.cancel_published.wait(), timeout=10)
        executor = asyncio.create_task(executor_confirms_the_stop())
        send = await asyncio.wait_for(
            client.post(
                f"/sessions/{session_id}/stream",
                json={"message": "do this instead"},
            ),
            timeout=30,
        )
        await asyncio.wait_for(executor, timeout=10)
        cancelled = await asyncio.wait_for(cancel, timeout=10)

    assert cancelled.json()["cancelled"] is True
    assert cancelled.json()["discarded_messages"] == ["typed before"]
    assert send.status_code == 200
    assert "data-follow-up-queued" not in send.text
    world.schedule.assert_awaited_once()
    assert world.schedule.await_args.kwargs["message"] == "do this instead"
    assert await peek_pending_messages(session_id) == []


@pytest.mark.parametrize("last_look_closed", [False, True])
async def test_a_message_that_overtakes_its_stop_runs_as_the_next_turn(
    mocker: pytest_mock.MockerFixture,
    session_id: str,
    test_user_id: str,
    last_look_closed: bool,
) -> None:
    """The browser sends the Stop through the web app's proxy and the message
    straight to the API, so the message can get here first (SECRT-4304)."""
    stopped_turn = f"stopped-{uuid.uuid4().hex}"
    await stream_registry.create_session(
        session_id, test_user_id, "chat_stream", "chat", turn_id=stopped_turn
    )
    if last_look_closed:
        await _last_look(session_id, stopped_turn)
    await push_pending_message(session_id, PendingMessage(content="typed before"))
    world = _stub_boundaries(mocker, test_user_id)
    requests: list[asyncio.Task] = []

    async with _client() as client:
        try:
            send = asyncio.create_task(_send(client, session_id, after_stop=True))
            requests.append(send)
            # Only once the running turn has taken or refused the message.
            await asyncio.wait_for(world.send_reached_gate.wait(), timeout=10)
            cancel = asyncio.create_task(client.post(f"/sessions/{session_id}/cancel"))
            requests.append(cancel)
            await asyncio.wait_for(world.cancel_published.wait(), timeout=10)
            await stream_registry.mark_session_completed(
                session_id,
                error_message=stream_registry.CANCELLED_MESSAGE,
                skip_error_publish=True,
                turn_id=stopped_turn,
            )
            await _executor_lets_go(session_id, stopped_turn)
            sent = await asyncio.wait_for(send, timeout=30)
            cancelled = await asyncio.wait_for(cancel, timeout=10)
        finally:
            await cancel_left_running(*requests)

    assert cancelled.json()["discarded_messages"] == ["typed before"]
    assert "data-follow-up-queued" not in sent.text
    assert world.started == ["do this instead"]
    assert await peek_pending_messages(session_id) == []


async def test_a_message_whose_stop_never_arrives_queues_once_its_hold_lapses(
    mocker: pytest_mock.MockerFixture, session_id: str, test_user_id: str
) -> None:
    await stream_registry.create_session(
        session_id, test_user_id, "chat_stream", "chat", turn_id="running"
    )
    world = _stub_boundaries(mocker, test_user_id)
    # Only the message's own wait moves this test on: the hold it started
    # lapses once that wait has seen it, not on a timer.
    mocker.patch.object(pending_message_helpers, "STOP_HOLD_SECONDS", 60)
    redis = await redis_client.get_redis_async()
    real_read = pending_message_helpers._read_active_meta
    holds_seen: list[float] = []

    async def read_then_lapse(sid: str):
        active = await real_read(sid)
        if active is not None and active.stop_held_until:
            holds_seen.append(active.stop_held_until)
            await redis.hset(  # type: ignore[misc]
                stream_registry.get_session_meta_key(sid),
                stream_registry.STOP_HOLD_FIELD,
                repr(time.time() - 1),
            )
        return active

    mocker.patch.object(
        pending_message_helpers, "_read_active_meta", side_effect=read_then_lapse
    )

    async with _client() as client:
        sent = await asyncio.wait_for(
            _send(client, session_id, after_stop=True), timeout=30
        )

    assert holds_seen, "the message joined the turn without waiting for its Stop"
    assert "data-follow-up-queued" in sent.text
    assert world.started == []
    assert [m.content for m in await peek_pending_messages(session_id)] == [
        "do this instead"
    ]


@pytest.mark.parametrize("fails", ["the turn as it arrives", "the hold it waits on"])
async def test_a_message_ahead_of_its_stop_answers_503_when_redis_cant_be_read(
    mocker: pytest_mock.MockerFixture, session_id: str, test_user_id: str, fails: str
) -> None:
    await stream_registry.create_session(
        session_id, test_user_id, "chat_stream", "chat", turn_id="running"
    )
    world = _stub_boundaries(mocker, test_user_id)
    broken = AsyncMock(side_effect=RedisError("connection reset"))
    if fails == "the turn as it arrives":
        mocker.patch.object(
            chat_routes, "is_turn_in_flight", new=AsyncMock(return_value=True)
        )
        mocker.patch.object(pending_message_helpers, "get_active_session_meta", broken)
    else:
        mocker.patch.object(pending_message_helpers, "redis_time", broken)

    async with _client() as client:
        sent = await _send(client, session_id, after_stop=True)

    broken.assert_awaited()
    assert sent.status_code == 503
    assert sent.headers["Retry-After"] == "30"
    assert world.started == []
    assert await peek_pending_messages(session_id) == []


async def test_a_turn_that_started_while_the_message_was_admitted_is_not_held(
    mocker: pytest_mock.MockerFixture, session_id: str, test_user_id: str
) -> None:
    """The Stop was for the turn running when the message arrived. By the time
    it is queued that turn has ended and another tab's runs, which nobody
    stopped: the message is an ordinary follow-up to it."""
    await stream_registry.create_session(
        session_id, test_user_id, "chat_stream", "chat", turn_id="stopped"
    )
    world = _stub_boundaries(mocker, test_user_id)
    arrived = asyncio.Event()

    async def read_then_signal(sid: str) -> str | None:
        turn_id = await pending_message_helpers.running_turn_id(sid)
        arrived.set()
        return turn_id

    async def another_turn_takes_the_chat(*_: object) -> None:
        await asyncio.wait_for(arrived.wait(), timeout=10)
        await _next_turn(session_id, test_user_id, ended="stopped", turn_id="next")

    mocker.patch.object(chat_routes, "running_turn_id", new=read_then_signal)
    mocker.patch.object(
        chat_routes, "enforce_model_entitlement", new=another_turn_takes_the_chat
    )

    async with _client() as client:
        sent = await asyncio.wait_for(
            _send(client, session_id, after_stop=True), timeout=30
        )

    assert "data-follow-up-queued" in sent.text
    assert world.started == []
    assert [m.content for m in await peek_pending_messages(session_id)] == [
        "do this instead"
    ]
    assert await _held_until(session_id) == ""


@pytest.mark.parametrize("stop_came_first", [True, False])
async def test_a_message_held_by_a_stop_never_joins_someone_elses_turn(
    mocker: pytest_mock.MockerFixture,
    session_id: str,
    test_user_id: str,
    stop_came_first: bool,
) -> None:
    """In a multiplayer chat, another person's turn takes the chat while the
    message waits out the stopped one, which was the sender's own."""
    await stream_registry.create_session(
        session_id, test_user_id, "chat_stream", "chat", turn_id="stopped"
    )
    world = _stub_boundaries(mocker, test_user_id)
    chat_routes._validate_and_get_writable_session.return_value.is_multiplayer = True
    if stop_came_first:
        await stop_follow_ups(session_id)

    async def someone_else_takes_the_chat(sid: str) -> bool:
        await _next_turn(
            sid, test_user_id, ended="stopped", turn_id="theirs", sender="someone-else"
        )
        return True

    mocker.patch.object(
        chat_routes, "wait_for_stopped_turn", new=someone_else_takes_the_chat
    )

    async with _client() as client:
        sent = await asyncio.wait_for(
            _send(client, session_id, after_stop=not stop_came_first), timeout=30
        )

    assert sent.status_code == 409
    assert "someone else" in sent.json()["detail"]
    assert world.started == []
    assert await peek_pending_messages(session_id) == []


@pytest.mark.parametrize("refusal", ["attachment", "call limit"])
async def test_a_refused_message_leaves_the_running_turns_queue_open(
    mocker: pytest_mock.MockerFixture,
    session_id: str,
    test_user_id: str,
    refusal: str,
) -> None:
    await stream_registry.create_session(
        session_id, test_user_id, "chat_stream", "chat", turn_id="running"
    )
    _stub_boundaries(mocker, test_user_id)
    if refusal == "attachment":
        mocker.patch.object(
            pending_message_helpers,
            "resolve_attachments_for_http",
            side_effect=fastapi.HTTPException(400, "not your file"),
        )
    else:
        mocker.patch.object(
            pending_message_helpers,
            "check_pending_call_rate",
            return_value=pending_message_helpers.PENDING_CALL_LIMIT + 1,
        )

    async with _client() as client:
        sent = await client.post(
            f"/sessions/{session_id}/stream",
            json={
                "message": "do this instead",
                "after_stop": True,
                "file_ids": ["a-file"] if refusal == "attachment" else None,
            },
        )

    assert sent.status_code == (400 if refusal == "attachment" else 429)
    assert await _held_until(session_id) == ""
    queued = await queue_user_message(
        session_id=session_id,
        user_id=test_user_id,
        organization_id=None,
        team_id=None,
        message="an ordinary follow-up",
        require_turn_in_flight=True,
    )
    assert queued.turn_in_flight


@pytest.mark.parametrize("sent_before_the_turn_ends", [True, False])
async def test_a_message_sent_while_a_stop_settles_waits_for_the_executor_to_let_go(
    mocker: pytest_mock.MockerFixture,
    session_id: str,
    test_user_id: str,
    sent_before_the_turn_ends: bool,
) -> None:
    stopped_turn = f"stopped-{uuid.uuid4().hex}"
    await stream_registry.create_session(
        session_id, test_user_id, "chat_stream", "chat", turn_id=stopped_turn
    )
    world = _stub_boundaries(mocker, test_user_id)
    # Only the turn's end and the executor letting go may move this test on.
    mocker.patch.object(chat_routes, "_CANCEL_CONFIRM_TIMEOUT_SECONDS", 60)
    mocker.patch.object(pending_message_helpers, "STOP_HOLD_SECONDS", 60)
    released_at_start: list[bool] = []
    started = asyncio.Event()
    admit = world.schedule.side_effect

    async def start_turn(**kwargs) -> str:
        released_at_start.append(await _released_turn(session_id) == stopped_turn)
        started.set()
        return await admit(**kwargs)

    world.schedule.side_effect = start_turn
    # The database reads made by the time of each look at the executor's release.
    status_reads = pending_message_helpers.chat_db().get_chat_session_status
    reads_at_look: list[int] = []
    looked_twice = asyncio.Event()
    executor_released = pending_message_helpers._executor_released

    async def look(look_session: str, turn_id: str) -> bool:
        reads_at_look.append(status_reads.await_count)
        if len(reads_at_look) == 2:
            looked_twice.set()
        return await executor_released(look_session, turn_id)

    mocker.patch.object(pending_message_helpers, "_executor_released", look)

    async with _client() as client:
        cancel = asyncio.create_task(client.post(f"/sessions/{session_id}/cancel"))
        await asyncio.wait_for(world.cancel_published.wait(), timeout=10)
        if sent_before_the_turn_ends:
            send = asyncio.create_task(_send(client, session_id))
            await asyncio.wait_for(world.send_reached_gate.wait(), timeout=10)
        # The turn ends before its executor has let go of the chat.
        await stream_registry.mark_session_completed(
            session_id,
            error_message=stream_registry.CANCELLED_MESSAGE,
            skip_error_publish=True,
            turn_id=stopped_turn,
        )
        cancelled = await asyncio.wait_for(cancel, timeout=10)
        if not sent_before_the_turn_ends:
            send = asyncio.create_task(_send(client, session_id))
        await _first_of(looked_twice, started)
        await _executor_lets_go(session_id, stopped_turn)
        sent = await asyncio.wait_for(send, timeout=30)

    assert cancelled.json()["cancelled"] is True
    assert sent.status_code == 200
    assert "data-follow-up-queued" not in sent.text
    assert released_at_start == [True]
    assert world.started == ["do this instead"]
    assert reads_at_look[0] == reads_at_look[1]


async def test_a_send_waiting_out_a_stop_answers_503_when_redis_fails(
    mocker: pytest_mock.MockerFixture, session_id: str, test_user_id: str
) -> None:
    stopped_turn = f"stopped-{uuid.uuid4().hex}"
    await stream_registry.create_session(
        session_id, test_user_id, "chat_stream", "chat", turn_id=stopped_turn
    )
    world = _stub_boundaries(mocker, test_user_id)
    await stop_follow_ups(session_id)
    await stream_registry.mark_session_completed(
        session_id,
        error_message=stream_registry.CANCELLED_MESSAGE,
        skip_error_publish=True,
        turn_id=stopped_turn,
    )
    mocker.patch.object(
        pending_message_helpers,
        "get_redis_async",
        new=AsyncMock(side_effect=RedisError("connection reset")),
    )

    async with _client() as client:
        sent = await _send(client, session_id)

    assert sent.status_code == 503
    assert sent.headers["Retry-After"] == "30"
    assert world.started == []


async def test_a_send_that_loses_the_slot_with_no_stop_gets_its_409_at_once(
    mocker: pytest_mock.MockerFixture, session_id: str, test_user_id: str
) -> None:
    ended_turn = f"ended-{uuid.uuid4().hex}"
    await stream_registry.create_session(
        session_id, test_user_id, "chat_stream", "chat", turn_id=ended_turn
    )
    world = _stub_boundaries(mocker, test_user_id)
    await stream_registry.mark_session_completed(
        session_id,
        error_message=stream_registry.CANCELLED_MESSAGE,
        skip_error_publish=True,
        turn_id=ended_turn,
    )
    # Another send's turn holds the slot and has not written its stream yet.
    world.chat_status = "running"
    next_turn = mocker.patch.object(
        chat_routes, "wait_for_next_turn", new=AsyncMock(return_value=False)
    )

    async with _client() as client:
        sent = await _send(client, session_id)

    assert sent.status_code == 409
    next_turn.assert_not_awaited()
    assert world.started == []


async def test_a_stop_holds_a_send_no_longer_than_its_own_deadline(
    mocker: pytest_mock.MockerFixture, session_id: str, test_user_id: str
) -> None:
    stopped_turn = f"stopped-{uuid.uuid4().hex}"
    await stream_registry.create_session(
        session_id, test_user_id, "chat_stream", "chat", turn_id=stopped_turn
    )
    _stub_boundaries(mocker, test_user_id)
    await stream_registry.mark_session_completed(
        session_id,
        error_message=stream_registry.CANCELLED_MESSAGE,
        skip_error_publish=True,
        turn_id=stopped_turn,
    )
    # A hold far past any Stop's, on a turn no executor will report letting go.
    redis = await redis_client.get_redis_async()
    await redis.hset(  # type: ignore[misc]
        stream_registry.get_session_meta_key(session_id),
        stream_registry.STOP_HOLD_FIELD,
        repr(time.time() + 3600),
    )
    mocker.patch.object(pending_message_helpers, "STOP_HOLD_SECONDS", 0.3)
    started = time.monotonic()

    await asyncio.wait_for(
        pending_message_helpers.wait_for_stopped_turn(session_id), timeout=10
    )

    # The meta's hold is an hour out, so only the wait's own deadline ends it.
    assert time.monotonic() - started >= 0.3


@pytest.mark.parametrize("rival_sender", [None, "someone-else"])
async def test_a_message_that_loses_the_next_turn_to_another_send_follows_that_turn(
    mocker: pytest_mock.MockerFixture,
    session_id: str,
    test_user_id: str,
    rival_sender: str | None,
) -> None:
    """Only the sender's own: one running as someone else refuses it."""
    stopped_turn = f"stopped-{uuid.uuid4().hex}"
    await stream_registry.create_session(
        session_id, test_user_id, "chat_stream", "chat", turn_id=stopped_turn
    )
    world = _stub_boundaries(mocker, test_user_id)
    world.rival = "from the other tab"
    world.rival_sender = rival_sender

    async def executor_confirms_the_stop() -> None:
        await world.send_reached_gate.wait()
        await stream_registry.mark_session_completed(
            session_id,
            error_message=stream_registry.CANCELLED_MESSAGE,
            skip_error_publish=True,
            turn_id=stopped_turn,
        )
        await _executor_lets_go(session_id, stopped_turn)

    async with _client() as client:
        cancel = asyncio.create_task(client.post(f"/sessions/{session_id}/cancel"))
        await asyncio.wait_for(world.cancel_published.wait(), timeout=10)
        executor = asyncio.create_task(executor_confirms_the_stop())
        send = await asyncio.wait_for(
            client.post(
                f"/sessions/{session_id}/stream", json={"message": "from this tab"}
            ),
            timeout=30,
        )
        await asyncio.wait_for(executor, timeout=10)
        await asyncio.wait_for(cancel, timeout=10)
    assert world.rival_turn is not None
    await asyncio.wait_for(world.rival_turn, timeout=10)

    assert world.started == ["from the other tab"]
    if rival_sender is not None:
        assert send.status_code == 409
        assert "someone else" in send.json()["detail"]
        assert await peek_pending_messages(session_id) == []
        return
    assert send.status_code == 200
    assert "data-follow-up-queued" in send.text
    assert [m.content for m in await peek_pending_messages(session_id)] == [
        "from this tab"
    ]


@pytest.mark.parametrize("last_look_closed", [False, True])
async def test_the_turn_after_a_stopped_one_takes_follow_ups(
    mocker: pytest_mock.MockerFixture,
    session_id: str,
    test_user_id: str,
    last_look_closed: bool,
) -> None:
    _hold_live_access(mocker)
    stopped_turn = f"stopped-{uuid.uuid4().hex}"
    await stream_registry.create_session(
        session_id, test_user_id, "", "", turn_id=stopped_turn
    )
    if last_look_closed:
        await _last_look(session_id, stopped_turn)
    await stop_follow_ups(session_id)
    refused = await queue_user_message(
        session_id=session_id,
        user_id=test_user_id,
        organization_id=None,
        team_id=None,
        message="too late",
        require_turn_in_flight=True,
    )
    await stream_registry.create_session(
        session_id, test_user_id, "", "", turn_id=f"next-{uuid.uuid4().hex}"
    )
    queued = await queue_user_message(
        session_id=session_id,
        user_id=test_user_id,
        organization_id=None,
        team_id=None,
        message="for the next turn",
        require_turn_in_flight=True,
    )

    assert refused.turn_in_flight is False
    assert queued.turn_in_flight is True
    assert [m.content for m in await peek_pending_messages(session_id)] == [
        "for the next turn"
    ]


async def test_a_send_after_a_stop_that_never_reached_the_executor_queues_once_the_hold_lapses(
    mocker: pytest_mock.MockerFixture, session_id: str, test_user_id: str
) -> None:
    await stream_registry.create_session(
        session_id,
        test_user_id,
        "chat_stream",
        "chat",
        turn_id=f"running-{uuid.uuid4().hex}",
    )
    world = _stub_boundaries(mocker, test_user_id)
    mocker.patch.object(pending_message_helpers, "STOP_HOLD_SECONDS", 60)
    mocker.patch.object(
        chat_routes,
        "enqueue_cancel_task",
        new=AsyncMock(side_effect=RuntimeError("broker down")),
    )
    # The hold lapses once the send's wait has looked at it, not on a timer.
    redis = await redis_client.get_redis_async()
    real_read = pending_message_helpers._read_active_meta

    async def read_then_lapse(sid: str):
        active = await real_read(sid)
        await redis.hset(  # type: ignore[misc]
            stream_registry.get_session_meta_key(sid),
            stream_registry.STOP_HOLD_FIELD,
            repr(time.time() - 1),
        )
        return active

    lapse = mocker.patch.object(
        pending_message_helpers, "_read_active_meta", side_effect=read_then_lapse
    )

    async with _client() as client:
        cancelled = await client.post(f"/sessions/{session_id}/cancel")
        send = await asyncio.wait_for(
            client.post(
                f"/sessions/{session_id}/stream",
                json={"message": "still for this turn"},
            ),
            timeout=10,
        )

    assert cancelled.status_code == 500
    assert lapse.await_count >= 1, "the send never waited out the hold"
    assert "data-follow-up-queued" in send.text
    world.schedule.assert_not_awaited()
    assert [m.content for m in await peek_pending_messages(session_id)] == [
        "still for this turn"
    ]


async def test_a_send_after_a_failed_stop_to_a_turn_that_closed_its_queue_is_not_queued(
    mocker: pytest_mock.MockerFixture, session_id: str, test_user_id: str
) -> None:
    running_turn = f"running-{uuid.uuid4().hex}"
    await stream_registry.create_session(
        session_id, test_user_id, "chat_stream", "chat", turn_id=running_turn
    )
    await _last_look(session_id, running_turn)
    world = _stub_boundaries(mocker, test_user_id)
    mocker.patch.object(pending_message_helpers, "STOP_HOLD_SECONDS", 0.5)
    mocker.patch.object(
        chat_routes,
        "enqueue_cancel_task",
        new=AsyncMock(side_effect=RuntimeError("broker down")),
    )

    async with _client() as client:
        cancelled = await client.post(f"/sessions/{session_id}/cancel")
        send = await client.post(
            f"/sessions/{session_id}/stream", json={"message": "after the last look"}
        )

    assert cancelled.status_code == 500
    assert send.status_code == 409
    assert world.started == []
    assert await peek_pending_messages(session_id) == []


async def test_a_cancel_that_fails_after_reaching_the_executor_keeps_the_queue_closed(
    mocker: pytest_mock.MockerFixture, session_id: str, test_user_id: str
) -> None:
    await stream_registry.create_session(
        session_id, test_user_id, "", "", turn_id=f"stopped-{uuid.uuid4().hex}"
    )
    _stub_boundaries(mocker, test_user_id)
    mocker.patch.object(
        stream_registry,
        "get_session",
        new=AsyncMock(side_effect=RuntimeError("redis blip")),
    )

    async with _client() as client:
        assert (await client.post(f"/sessions/{session_id}/cancel")).status_code == 500
    refused = await queue_user_message(
        session_id=session_id,
        user_id=test_user_id,
        organization_id=None,
        team_id=None,
        message="into the dying turn",
        require_turn_in_flight=True,
    )

    assert refused.turn_in_flight is False


async def test_a_stop_step_that_failed_reports_its_discards_as_unknown(
    mocker: pytest_mock.MockerFixture, session_id: str, test_user_id: str
) -> None:
    await stream_registry.create_session(
        session_id, test_user_id, "", "", turn_id=f"stopped-{uuid.uuid4().hex}"
    )
    await _break_the_buffer(session_id)
    _stub_boundaries(mocker, test_user_id)
    mocker.patch.object(chat_routes, "_CANCEL_CONFIRM_TIMEOUT_SECONDS", 0.05)

    async with _client() as client:
        cancelled = await client.post(f"/sessions/{session_id}/cancel")

    assert cancelled.status_code == 200
    assert cancelled.json()["discarded_messages"] is None


async def test_a_stop_step_that_failed_leaves_no_hold_on_a_turn_whose_cancel_failed(
    mocker: pytest_mock.MockerFixture, session_id: str, test_user_id: str
) -> None:
    await stream_registry.create_session(
        session_id, test_user_id, "", "", turn_id=f"running-{uuid.uuid4().hex}"
    )
    await _break_the_buffer(session_id)
    _stub_boundaries(mocker, test_user_id)
    mocker.patch.object(
        chat_routes,
        "enqueue_cancel_task",
        new=AsyncMock(side_effect=RuntimeError("broker down")),
    )

    async with _client() as client:
        assert (await client.post(f"/sessions/{session_id}/cancel")).status_code == 500
    await clear_pending_messages_unsafe(session_id)
    queued = await queue_user_message(
        session_id=session_id,
        user_id=test_user_id,
        organization_id=None,
        team_id=None,
        message="still for this turn",
        require_turn_in_flight=True,
    )

    assert queued.turn_in_flight is True


async def _last_look(session_id: str, turn_id: str) -> None:
    assert (
        await drain_pending_or_close(
            session_id,
            session_meta_key=stream_registry.get_session_meta_key(session_id),
            turn_id=turn_id,
        )
        == []
    )


async def _send(client: AsyncClient, session_id: str, *, after_stop: bool = False):
    return await client.post(
        f"/sessions/{session_id}/stream",
        json={"message": "do this instead", "after_stop": after_stop},
    )


async def _next_turn(
    session_id: str,
    user_id: str,
    *,
    ended: str,
    turn_id: str,
    sender: str | None = None,
) -> None:
    """Turn *ended* ends and *turn_id* takes the chat, run as *sender*."""
    await stream_registry.mark_session_completed(session_id, turn_id=ended)
    await stream_registry.create_session(
        session_id,
        user_id,
        "chat_stream",
        "chat",
        turn_id=turn_id,
        actor_user_id=sender,
    )


async def _held_until(session_id: str) -> str | None:
    redis = await redis_client.get_redis_async()
    return as_str(
        await redis.hget(
            stream_registry.get_session_meta_key(session_id),
            stream_registry.STOP_HOLD_FIELD,
        )
    )


async def _first_of(*events: asyncio.Event) -> None:
    waits = [asyncio.create_task(event.wait()) for event in events]
    try:
        done, _ = await asyncio.wait(
            waits, timeout=30, return_when=asyncio.FIRST_COMPLETED
        )
        assert done, "neither event came"
    finally:
        for wait in waits:
            wait.cancel()


async def _executor_lets_go(session_id: str, turn_id: str) -> None:
    redis = await redis_client.get_redis_async()
    await redis.set(get_session_released_key(session_id), turn_id, ex=60)


async def _released_turn(session_id: str) -> str | None:
    redis = await redis_client.get_redis_async()
    return as_str(await redis.get(get_session_released_key(session_id)))


def _client() -> AsyncClient:
    return AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
    )


# A string where the list belongs: every read of the buffer fails.
async def _break_the_buffer(session_id: str) -> None:
    redis = await redis_client.get_redis_async()
    await redis.set(pending_messages_module._buffer_key(session_id), "not a list")


class _World:
    def __init__(self) -> None:
        self.cancel_published = asyncio.Event()
        self.send_reached_gate = asyncio.Event()
        self.chat_status = "running"
        self.started: list[str] = []
        # Another tab's send, admitted just before this one asks for the slot.
        self.rival: str | None = None
        self.rival_sender: str | None = None
        self.rival_turn: asyncio.Task[None] | None = None
        self.schedule = AsyncMock(side_effect=self._admit)

    async def _admit(self, **kwargs) -> str:
        if self.rival is not None:
            self._take_slot(self.rival)
            self.rival = None
            self.rival_turn = asyncio.create_task(self._rival_meta(kwargs))
        # The real slot CAS admits a turn only into an idle session.
        if self.chat_status != "idle":
            raise SessionNotIdle(kwargs["session_id"])
        self._take_slot(kwargs["message"])
        return f"next-{uuid.uuid4().hex}"

    def _take_slot(self, message: str) -> None:
        self.chat_status = "running"
        self.started.append(message)

    async def _rival_meta(self, kwargs: dict) -> None:
        # dispatch_turn writes the turn's meta after the message's own writes.
        await asyncio.sleep(0.5)
        await stream_registry.create_session(
            kwargs["session_id"],
            kwargs["user_id"],
            "chat_stream",
            "chat",
            turn_id=f"rival-{uuid.uuid4().hex}",
            actor_user_id=self.rival_sender,
        )


def _stub_boundaries(mocker: pytest_mock.MockerFixture, user_id: str) -> _World:
    world = _World()
    _hold_live_access(mocker)
    # The caller's own chat, with nobody else in it: a stop acts on the turn
    # of the chat's creator, who is the caller here.
    session = MagicMock(
        organization_id=None,
        team_id=None,
        expert_id=None,
        user_id=user_id,
        is_multiplayer=False,
    )
    session.metadata.llm_auth_provider = "platform"
    session.metadata.llm_credential_id = None

    for name in ("_validate_and_get_session", "_validate_and_get_writable_session"):
        mocker.patch.object(chat_routes, name, new=AsyncMock(return_value=session))
    for name in (
        "enforce_model_entitlement",
        "enforce_platform_allowance",
        "record_card_decisions",
        "cancel_background_subtasks",
    ):
        mocker.patch.object(chat_routes, name, new=AsyncMock())
    mocker.patch.object(chat_routes, "spawn_background_task")
    mocker.patch(
        "backend.copilot.briefing.scheduling.ensure_morning_briefing_scheduled",
        new=MagicMock(),
    )
    mocker.patch.object(chat_routes, "cancel_resume_at_reset_in_background")
    mocker.patch.object(chat_routes, "resolve_session_permissions")
    mocker.patch.object(
        chat_routes,
        "background_task_db",
        return_value=MagicMock(
            cancel_queued_background_followup=AsyncMock(return_value=False)
        ),
    )
    mocker.patch.object(
        chat_routes.turn_queue, "cancel_queued_turn", new=AsyncMock(return_value=False)
    )
    mocker.patch.object(chat_routes, "_CANCEL_CONFIRM_POLL_INTERVAL_SECONDS", 0.01)
    mocker.patch.object(chat_routes, "schedule_chat_turn", new=world.schedule)
    mocker.patch.object(
        chat_routes,
        "enqueue_cancel_task",
        new=AsyncMock(side_effect=lambda *_: world.cancel_published.set()),
    )
    mocker.patch.object(
        chat_routes.stream_registry,
        "subscribe_to_session",
        new=AsyncMock(return_value=None),
    )

    real_push = pending_message_helpers.push_pending_message_if_session_running

    async def push_then_signal(*args, **kwargs):
        try:
            return await real_push(*args, **kwargs)
        finally:
            world.send_reached_gate.set()

    mocker.patch.object(
        pending_message_helpers,
        "push_pending_message_if_session_running",
        new=push_then_signal,
    )
    mocker.patch.object(
        pending_message_helpers,
        "chat_db",
        return_value=MagicMock(
            get_chat_session_status=AsyncMock(side_effect=lambda _: world.chat_status)
        ),
    )

    async def release_slot(*_) -> None:
        world.chat_status = "idle"

    mocker.patch.object(stream_registry, "release_turn_slot", new=release_slot)
    mocker.patch.object(stream_registry, "dispatch_next_for_user", new=AsyncMock())
    mocker.patch.object(stream_registry, "publish_chunk", new=AsyncMock())
    mocker.patch.object(stream_registry._notification_bus, "publish", new=AsyncMock())
    return world


def _hold_live_access(mocker: pytest_mock.MockerFixture) -> None:
    """The routes and the follow-up buffer re-check live, against the
    membership tables, that the caller may still act in the chat's
    workspace; that access holds throughout here."""
    for module in (chat_routes, pending_message_helpers):
        mocker.patch.object(
            module,
            "credit_db",
            return_value=MagicMock(
                has_live_resource_access=AsyncMock(return_value=True)
            ),
        )
        mocker.patch.object(module, "require_exact_chat_session_scope", new=AsyncMock())
    mocker.patch.object(
        chat_routes, "has_live_resource_access", new=AsyncMock(return_value=True)
    )

    @asynccontextmanager
    async def held(*_args, **_kwargs):
        yield True

    mocker.patch("backend.api.live_auth.live_resource_permission_barrier", held)
