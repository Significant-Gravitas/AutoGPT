import os
from uuid import uuid4

import pytest
import pytest_asyncio
from pydantic import BaseModel

from backend.api.features.orgs.db import create_org
from backend.copilot import db as chat_db
from backend.copilot import participants_db
from backend.copilot.model import (
    ChatMessage,
    append_and_save_message,
    get_chat_session,
    get_chat_session_metadata,
)
from backend.data.db import prisma
from backend.data.db_accessors import (
    LiveResourceAccessRevoked,
    require_exact_chat_session_scope,
)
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


class People(BaseModel):
    alice: str
    bob: str
    carol: str
    outsider: str
    org_id: str
    session_id: str


@pytest_asyncio.fixture
async def people():
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    lease_connected_here = await connect_live_transaction_lease_database()
    users = [
        await prisma.user.create(
            data={"id": str(uuid4()), "email": f"{uuid4()}@example.invalid"}
        )
        for _ in range(4)
    ]
    alice, bob, carol, outsider = (user.id for user in users)
    org = await create_org("Shared chats", f"shared-chats-{uuid4()}", alice)
    for member in (bob, carol):
        await prisma.orgmember.create(
            data={"orgId": org.id, "userId": member, "status": "ACTIVE"}
        )
    session_id = str(uuid4())
    await chat_db.create_chat_session(session_id, alice, organization_id=org.id)
    try:
        yield People(
            alice=alice,
            bob=bob,
            carol=carol,
            outsider=outsider,
            org_id=org.id,
            session_id=session_id,
        )
    finally:
        await prisma.chatsession.delete_many(where={"userId": {"in": [alice, bob]}})
        await prisma.organization.delete_many(where={"id": org.id})
        await prisma.user.delete_many(where={"id": {"in": [u.id for u in users]}})
        if lease_connected_here:
            await disconnect_live_transaction_lease_database()
        if connected_here:
            await prisma.disconnect()


async def test_adding_people_makes_the_chat_multiplayer(people: People):
    await participants_db.add_chat_participants(
        people.session_id, people.alice, people.alice, [people.bob, people.carol]
    )
    # Adding someone already in it again changes nothing.
    await participants_db.add_chat_participants(
        people.session_id, people.alice, people.bob, [people.carol]
    )

    session = await get_chat_session_metadata(people.session_id)
    assert session is not None and session.is_multiplayer
    listed = await participants_db.list_chat_participants(people.session_id)
    # Its creator first; the two added together joined at the same moment.
    assert (listed[0].user_id, listed[0].role) == (people.alice, "owner")
    assert sorted((p.user_id, p.role) for p in listed[1:]) == sorted(
        [(people.bob, "member"), (people.carol, "member")]
    )


async def test_only_people_in_the_chat_can_read_it(people: People):
    await participants_db.add_chat_participants(
        people.session_id, people.alice, people.alice, [people.bob]
    )

    async def reads(user_id: str, participants: bool) -> bool:
        meta = await get_chat_session_metadata(
            people.session_id, user_id, participants=participants
        )
        full = await get_chat_session(
            people.session_id, user_id, participants=participants
        )
        assert (meta is None) == (full is None)
        return meta is not None

    assert await reads(people.alice, participants=False)
    assert await reads(people.bob, participants=True)
    # What stays its creator's still refuses everyone else.
    assert not await reads(people.bob, participants=False)
    assert not await reads(people.carol, participants=True)
    assert not await reads(people.outsider, participants=True)


async def test_a_copy_cached_before_someone_joined_does_not_shut_them_out(
    people: People,
):
    # Alice's read caches the chat while it is still only hers.
    assert await get_chat_session(people.session_id, people.alice) is not None
    await participants_db.add_chat_participants(
        people.session_id, people.alice, people.alice, [people.bob]
    )

    session = await get_chat_session(people.session_id, people.bob, participants=True)

    assert session is not None and session.is_multiplayer


async def test_exact_scope_accepts_people_in_the_chat_only_when_asked(people: People):
    await participants_db.add_chat_participants(
        people.session_id, people.alice, people.alice, [people.bob]
    )
    scope = (people.session_id, people.bob, people.org_id, None)

    await require_exact_chat_session_scope(*scope, participants=True)
    with pytest.raises(LiveResourceAccessRevoked):
        await require_exact_chat_session_scope(*scope)
    with pytest.raises(LiveResourceAccessRevoked):
        await require_exact_chat_session_scope(
            people.session_id, people.carol, people.org_id, None, participants=True
        )
    # The right person in the wrong org is still refused.
    with pytest.raises(LiveResourceAccessRevoked):
        await require_exact_chat_session_scope(
            people.session_id, people.bob, str(uuid4()), None, participants=True
        )


async def test_people_list_the_chat_without_its_creators_pin(people: People):
    await prisma.chatsession.update(
        where={"id": people.session_id}, data={"isPinned": True}
    )
    await participants_db.add_chat_participants(
        people.session_id, people.alice, people.alice, [people.bob]
    )

    async def listed(user_id: str, **kwargs) -> list[tuple[str, bool]]:
        sessions = await chat_db.get_user_chat_sessions(
            user_id, organization_id=people.org_id, **kwargs
        )
        return [(s.session_id, s.is_pinned) for s in sessions]

    assert await listed(people.alice) == [(people.session_id, True)]
    assert await listed(people.bob) == [(people.session_id, False)]
    assert await listed(people.bob, pinned=True) == []
    assert await listed(people.carol) == []
    assert (
        await chat_db.get_user_session_count(people.bob, organization_id=people.org_id)
        == 1
    )
    groups = await chat_db.get_user_chat_session_groups(
        people.bob, min_per_group=5, fill_to=10, organization_id=people.org_id
    )
    assert [(s.session_id, s.is_pinned) for g in groups for s in g.sessions] == [
        (people.session_id, False)
    ]


async def test_leaving_ends_access_and_coming_back_restores_it(people: People):
    await participants_db.add_chat_participants(
        people.session_id, people.alice, people.alice, [people.bob]
    )

    assert await participants_db.remove_chat_participant(people.session_id, people.bob)
    assert not await participants_db.is_chat_participant(people.session_id, people.bob)
    assert (
        await chat_db.get_user_chat_sessions(people.bob, organization_id=people.org_id)
        == []
    )
    # Leaving twice, or taking out the creator, does nothing.
    assert not await participants_db.remove_chat_participant(
        people.session_id, people.bob
    )
    assert not await participants_db.remove_chat_participant(
        people.session_id, people.alice
    )

    await participants_db.add_chat_participants(
        people.session_id, people.alice, people.carol, [people.bob]
    )
    assert await participants_db.is_chat_participant(people.session_id, people.bob)


async def test_a_full_chat_takes_nobody_from_an_add_that_would_overflow_it(
    people: People, mocker
):
    mocker.patch.object(participants_db, "MAX_CHAT_PARTICIPANTS", 2)

    with pytest.raises(participants_db.ChatFullError):
        await participants_db.add_chat_participants(
            people.session_id, people.alice, people.alice, [people.bob, people.carol]
        )
    assert await participants_db.list_chat_participants(people.session_id) == []

    await participants_db.add_chat_participants(
        people.session_id, people.alice, people.alice, [people.bob]
    )
    with pytest.raises(participants_db.ChatFullError):
        await participants_db.add_chat_participants(
            people.session_id, people.alice, people.bob, [people.carol]
        )


async def test_a_message_keeps_its_author(people: People):
    await participants_db.add_chat_participants(
        people.session_id, people.alice, people.alice, [people.bob]
    )
    await append_and_save_message(
        people.session_id,
        ChatMessage(role="user", content="from bob", author_user_id=people.bob),
    )

    page = await chat_db.get_chat_messages_paginated(people.session_id)
    assert page is not None
    assert [(m.content, m.author_user_id) for m in page.messages] == [
        ("from bob", people.bob)
    ]
