"""``GET /sessions/{id}/stream?turn&after`` over the recorded turns, on real Redis.

Each recorded turn is stored back into Redis as a finished turn of a session
the test user owns; the route must serve exactly its committed frames.
"""

import json
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import fastapi
import pytest
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from httpx import ASGITransport, AsyncClient

from backend.api.features.chat import routes as chat_routes
from backend.copilot import stream_registry
from backend.copilot.model import ChatSessionInfo, ChatSessionMetadata
from backend.copilot.stream_drift.recording import RecordedTurn, load_fixture
from backend.data import redis_client
from backend.util.testing import is_tcp_port_reachable

pytestmark = pytest.mark.skipif(
    not is_tcp_port_reachable(redis_client.HOST, redis_client.PORT),
    reason="no local Redis reachable; the stream registry needs one to run",
)

RECORDED_TURNS = ["dummy-text-turn", "baseline-tool-turn", "sdk-late-tool-result"]
DONE = "data: [DONE]\n\n"

app = fastapi.FastAPI()
app.include_router(chat_routes.router)


@pytest.fixture(autouse=True)
def auth(mock_jwt_user):
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    # The request comes from the chat's workspace, as the chat page sends it.
    app.dependency_overrides[get_request_context] = mock_jwt_user["get_request_context"]
    yield
    app.dependency_overrides.clear()


class _HeldLease:
    async def validate(self) -> None:
        return None


@pytest.fixture(autouse=True)
def reader_keeps_access(mocker):
    """Each read re-checks live, against the membership tables, that the
    reader may still see the chat in its workspace; that access holds here."""

    @asynccontextmanager
    async def held(*_args, **_kwargs):
        yield _HeldLease()

    @asynccontextmanager
    async def granted(*_args, **_kwargs):
        yield True

    mocker.patch("backend.api.live_auth.live_resource_permission_barrier", granted)
    mocker.patch.object(
        chat_routes, "has_live_resource_access", AsyncMock(return_value=True)
    )
    mocker.patch.object(chat_routes, "_live_chat_session_action", held)
    mocker.patch.object(
        chat_routes,
        "credit_db",
        return_value=MagicMock(has_live_resource_access=AsyncMock(return_value=True)),
    )
    mocker.patch(
        "backend.data.db_accessors.require_exact_chat_session_scope", new=AsyncMock()
    )


@pytest.fixture(autouse=True)
def chat(mock_jwt_user, test_user_id, monkeypatch):
    """The stored session's chat row, still open; a test archives it. It lives
    in the workspace the requests come from."""
    now = datetime.now(UTC)
    context = mock_jwt_user["get_request_context"]()
    chat = ChatSessionInfo(
        session_id="resume",
        user_id=test_user_id,
        usage=[],
        started_at=now,
        updated_at=now,
        metadata=ChatSessionMetadata(),
        organization_id=context.org_id,
        team_id=context.team_id,
    )
    monkeypatch.setattr(
        chat_routes, "get_chat_session_metadata", AsyncMock(return_value=chat)
    )
    return chat


@pytest.fixture
async def stored(test_user_id):
    """Store a recorded turn as a finished turn; returns its session and turn."""
    keys: list[str] = []

    async def store(turn: RecordedTurn) -> tuple[str, str]:
        session_id, turn_id = f"resume-{uuid.uuid4().hex}", str(uuid.uuid4())
        await stream_registry.create_session(
            session_id, test_user_id, "", "", turn_id=turn_id
        )
        redis = await redis_client.get_redis_async()
        stream_key = stream_registry._get_turn_stream_key(turn_id)
        for entry in turn.entries:
            await redis.xadd(
                stream_key, {"data": json.dumps(entry["data"])}, id=entry["id"]
            )
        meta_key = stream_registry.get_session_meta_key(session_id)
        await redis.hset(meta_key, "status", "completed")
        keys.extend([meta_key, stream_key, stream_registry._get_turn_meta_key(turn_id)])
        return session_id, turn_id

    yield store
    redis = await redis_client.get_redis_async()
    for key in keys:
        await redis.delete(key)


@pytest.mark.parametrize("name", RECORDED_TURNS)
async def test_a_cursor_read_serves_exactly_the_recorded_frames_after_it(name, stored):
    turn = load_fixture(name)
    session_id, turn_id = await stored(turn)
    ids = [entry["id"] for entry in turn.entries]

    for position, after in enumerate(["0-0", *ids[:-1]]):
        response = await _get_stream(session_id, turn=turn_id, after=after)

        assert response.status_code == 200
        assert response.text == _frames(turn, turn_id, ids[position:]) + DONE


async def test_a_cursor_before_the_trim_is_answered_with_the_checkpoint(stored):
    turn = load_fixture("baseline-tool-turn")
    [checkpoint] = [e for e in turn.entries if e["data"]["type"] == "data-checkpoint"]
    session_id, turn_id = await stored(turn)
    redis = await redis_client.get_redis_async()
    stream_key = stream_registry._get_turn_stream_key(turn_id)
    await redis.xtrim(stream_key, minid=checkpoint["id"], approximate=False)

    trimmed = await _get_stream(session_id, turn=turn_id, after="3-0")
    resumed = await _get_stream(session_id, turn=turn_id, after=checkpoint["id"])

    assert trimmed.status_code == 409
    assert trimmed.json() == {
        "reason": "trimmed",
        "checkpoint": {
            "entry_id": checkpoint["id"],
            "rows": checkpoint["data"]["rows"],
            "sequence": checkpoint["data"]["sequence"],
        },
    }
    ids = [entry["id"] for entry in turn.entries]
    after = ids[ids.index(checkpoint["id"]) + 1 :]
    assert resumed.text == _frames(turn, turn_id, after) + DONE


async def test_a_stream_that_is_gone_is_answered_410(stored):
    session_id, _ = await stored(load_fixture("dummy-text-turn"))

    response = await _get_stream(session_id, turn=str(uuid.uuid4()), after="0-0")

    assert response.status_code == 410
    assert response.json() == {"reason": "expired", "checkpoint": None}


async def test_a_finished_turn_of_a_removed_chat_is_not_replayed(stored, chat):
    session_id, turn_id = await stored(load_fixture("dummy-text-turn"))
    chat.archived_at = datetime.now(UTC)

    response = await _get_stream(session_id, turn=turn_id, after="0-0")

    assert response.status_code == 410
    assert response.json()["detail"] == {
        "type": "chat_removed",
        "expert_id": None,
        "expert_name": None,
        "message": "This chat was removed when its expert was reset.",
    }


async def _get_stream(session_id: str, **params: str):
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        return await client.get(f"/sessions/{session_id}/stream", params=params)


def _frames(turn: RecordedTurn, turn_id: str, ids: list[str]) -> str:
    wanted = set(ids)
    return "".join(
        frame["sse"].replace("id: drift-turn:", f"id: {turn_id}:")
        for frame in turn.frames
        if frame["id"] in wanted
    )
