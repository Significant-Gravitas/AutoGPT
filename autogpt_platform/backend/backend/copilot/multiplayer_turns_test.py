"""A turn sent by someone in another person's multiplayer chat, against a real
database and Redis: it runs as its sender, in its creator's slot."""

import os
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import pytest_asyncio
from fastapi import HTTPException
from pydantic import BaseModel

from backend.api.features.chat.routes import _refuse_someone_elses_turn
from backend.api.features.orgs.db import create_org
from backend.copilot import db as chat_db
from backend.copilot import participants_db, stream_registry
from backend.copilot.active_turns import release_turn_slot
from backend.copilot.executor import utils as executor_utils
from backend.copilot.model import (
    cache_chat_session,
    get_chat_session,
    get_chat_session_metadata,
)
from backend.data.db import prisma
from backend.data.redis_client import get_redis_async
from backend.data.tenancy import (
    connect_live_transaction_lease_database,
    disconnect_live_transaction_lease_database,
)

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        os.environ.get("RUN_ORG_ISOLATION_DB_TESTS") != "1",
        reason="Requires an isolated migrated PostgreSQL database and Redis cluster",
    ),
]


class Chat(BaseModel):
    alice: str
    bob: str
    org_id: str
    session_id: str


@pytest_asyncio.fixture
async def chat():
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    lease_connected_here = await connect_live_transaction_lease_database()
    users = [
        await prisma.user.create(
            data={"id": str(uuid4()), "email": f"{uuid4()}@example.invalid"}
        )
        for _ in range(2)
    ]
    alice, bob = (user.id for user in users)
    org = await create_org("Shared chats", f"shared-chats-{uuid4()}", alice)
    await prisma.orgmember.create(
        data={"orgId": org.id, "userId": bob, "status": "ACTIVE"}
    )
    session_id = str(uuid4())
    await chat_db.create_chat_session(session_id, alice, organization_id=org.id)
    await participants_db.add_chat_participants(session_id, alice, alice, [bob])
    try:
        yield Chat(alice=alice, bob=bob, org_id=org.id, session_id=session_id)
    finally:
        redis = await get_redis_async()
        await redis.delete(stream_registry._get_session_meta_key(session_id))
        await prisma.chatsession.delete_many(where={"userId": alice})
        await prisma.organization.delete_many(where={"id": org.id})
        await prisma.user.delete_many(where={"id": {"in": [alice, bob]}})
        if lease_connected_here:
            await disconnect_live_transaction_lease_database()
        if connected_here:
            await prisma.disconnect()


async def test_a_participants_message_runs_as_them_in_the_creators_slot(
    chat: Chat, mocker
):
    published = mocker.patch.object(
        executor_utils, "enqueue_copilot_turn", new=AsyncMock()
    )

    turn_id = await executor_utils.schedule_chat_turn(
        session_id=chat.session_id,
        user_id=chat.bob,
        slot_user_id=chat.alice,
        message="hello from bob",
        organization_id=chat.org_id,
    )

    assert turn_id is not None
    # The executor runs the turn as Bob ...
    assert published.await_args.kwargs["user_id"] == chat.bob
    # ... in the chat's running slot, which is Alice's.
    session = await get_chat_session_metadata(chat.session_id)
    assert session is not None and session.chat_status == "running"
    active, _ = await stream_registry.get_active_session(chat.session_id, chat.alice)
    assert active is not None
    assert (active.user_id, active.sender_id) == (chat.alice, chat.bob)
    full = await get_chat_session(chat.session_id)
    assert full is not None
    assert [(m.content, m.author_user_id) for m in full.messages] == [
        ("hello from bob", chat.bob)
    ]

    # Only the sender's own follow-ups join the running turn.
    await _refuse_someone_elses_turn(session, chat.bob)
    with pytest.raises(HTTPException) as refused:
        await _refuse_someone_elses_turn(session, chat.alice)
    assert refused.value.status_code == 409

    # Completion gives the slot back to the creator it was taken from.
    await release_turn_slot(active.user_id or "", chat.session_id)
    session = await get_chat_session_metadata(chat.session_id)
    assert session is not None and session.chat_status == "idle"


async def test_a_turn_reads_multiplayer_from_the_database_not_a_stale_copy(
    chat: Chat,
):
    session = await get_chat_session(chat.session_id)
    assert session is not None
    # A turn that loaded the chat before Bob joined saves it back like this.
    session.is_multiplayer = False
    await cache_chat_session(session)

    loaded = await get_chat_session(chat.session_id, chat.alice, participants=True)

    assert loaded is not None and loaded.is_multiplayer
