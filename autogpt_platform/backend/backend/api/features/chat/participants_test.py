"""The people-in-a-chat routes, and a chat's own routes as its people use
them, against a real database."""

from uuid import uuid4

import fastapi
import pytest
import pytest_asyncio
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from autogpt_libs.auth.models import RequestContext
from fastapi.responses import JSONResponse
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel

from backend.api.features.chat import participants as participants_routes
from backend.api.features.chat import routes as chat_routes
from backend.api.features.orgs.db import create_org
from backend.copilot import db as chat_db
from backend.copilot.model import (
    ChatMessage,
    ChatSessionMetadata,
    append_and_save_message,
)
from backend.data.db import prisma
from backend.util.exceptions import NotFoundError
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio


class Chat(BaseModel):
    alice: str
    bob: str
    carol: str
    outsider: str
    org_id: str
    session_id: str


class _As:
    """Who the next request is from."""

    user_id = ""
    org_id = ""


app = fastapi.FastAPI()
app.include_router(participants_routes.router, prefix="/api/chat")
app.include_router(chat_routes.router, prefix="/api/chat")


@app.exception_handler(NotFoundError)
async def _not_found(request: fastapi.Request, exc: NotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})


def _payload(request: fastapi.Request) -> dict[str, str]:
    return {"sub": _As.user_id, "role": "user", "email": "x@example.invalid"}


def _context() -> RequestContext:
    return RequestContext(
        user_id=_As.user_id,
        org_id=_As.org_id,
        team_id=None,
        is_org_owner=False,
        is_org_admin=False,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


@pytest_asyncio.fixture
async def chat():
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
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
    app.dependency_overrides[get_jwt_payload] = _payload
    app.dependency_overrides[get_request_context] = _context
    _As.org_id = org.id
    try:
        yield Chat(
            alice=alice,
            bob=bob,
            carol=carol,
            outsider=outsider,
            org_id=org.id,
            session_id=session_id,
        )
    finally:
        app.dependency_overrides.clear()
        await prisma.chatsession.delete_many(where={"userId": alice})
        await prisma.organization.delete_many(where={"id": org.id})
        await prisma.user.delete_many(where={"id": {"in": [u.id for u in users]}})
        if connected_here:
            await prisma.disconnect()


async def _call(
    method: str, path: str, user_id: str, json: dict | None = None
) -> fastapi.Response:
    _As.user_id = user_id
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        return await client.request(method, f"/api/chat{path}", json=json)


def _people(response) -> list[tuple[str, str]]:
    return [(p["user_id"], p["role"]) for p in response.json()["participants"]]


async def test_adding_someone_lets_them_read_the_chat(chat: Chat):
    people = f"/sessions/{chat.session_id}/participants"
    assert (
        await _call("GET", f"/sessions/{chat.session_id}", chat.bob)
    ).status_code == 404

    added = await _call("POST", people, chat.alice, {"user_ids": [chat.bob]})

    assert added.status_code == 200, added.text
    assert added.json()["is_multiplayer"] is True
    assert _people(added) == [(chat.alice, "owner"), (chat.bob, "member")]
    assert _people(await _call("GET", people, chat.bob)) == _people(added)
    assert (await _call("GET", people, chat.carol)).status_code == 404

    await append_and_save_message(
        chat.session_id,
        ChatMessage(role="user", content="hi from alice", author_user_id=chat.alice),
    )
    read = await _call("GET", f"/sessions/{chat.session_id}", chat.bob)
    assert read.status_code == 200, read.text
    body = read.json()
    assert (body["user_id"], body["is_multiplayer"]) == (chat.alice, True)
    assert [(m["content"], m["author_user_id"]) for m in body["messages"]] == [
        ("hi from alice", chat.alice)
    ]
    assert (
        await _call("GET", f"/sessions/{chat.session_id}", chat.carol)
    ).status_code == 404


async def test_only_members_of_the_chats_organization_can_be_added(chat: Chat):
    people = f"/sessions/{chat.session_id}/participants"

    refused = await _call(
        "POST", people, chat.alice, {"user_ids": [chat.bob, chat.outsider]}
    )

    assert refused.status_code == 422
    listed = await _call("GET", people, chat.alice)
    assert listed.json()["is_multiplayer"] is False
    assert _people(listed) == []


async def test_nobody_joins_a_chat_with_a_teams_expert_that_is_gone(chat: Chat):
    """The chat keeps its mark when it names no expert any more."""
    await prisma.chatsession.update(
        where={"id": chat.session_id},
        data={"metadata": SafeJson(ChatSessionMetadata(team_expert=True).model_dump())},
    )

    refused = await _call(
        "POST",
        f"/sessions/{chat.session_id}/participants",
        chat.alice,
        {"user_ids": [chat.bob]},
    )

    assert refused.status_code == 422, refused.text
    assert "Chats with an expert" in refused.json()["detail"]
    assert not await prisma.chatsessionparticipant.count(
        where={"sessionId": chat.session_id}
    )


async def test_anyone_in_the_chat_adds_people_but_only_its_creator_removes_them(
    chat: Chat,
):
    people = f"/sessions/{chat.session_id}/participants"
    await _call("POST", people, chat.alice, {"user_ids": [chat.bob]})

    assert (
        await _call("POST", people, chat.bob, {"user_ids": [chat.carol]})
    ).status_code == 200
    assert (
        await _call("DELETE", f"{people}/{chat.carol}", chat.bob)
    ).status_code == 403
    assert (
        await _call("DELETE", f"{people}/{chat.alice}", chat.alice)
    ).status_code == 422

    removed = await _call("DELETE", f"{people}/{chat.carol}", chat.alice)
    assert removed.status_code == 200
    assert _people(removed) == [(chat.alice, "owner"), (chat.bob, "member")]

    left = await _call("DELETE", f"{people}/{chat.bob}", chat.bob)
    assert left.status_code == 200
    assert (await _call("GET", people, chat.bob)).status_code == 404
    assert (
        await _call("DELETE", f"{people}/{chat.bob}", chat.alice)
    ).status_code == 404


async def test_a_private_chat_with_messages_is_shared_as_a_copy_not_in_place(
    chat: Chat,
):
    await append_and_save_message(
        chat.session_id, ChatMessage(role="user", content="just for me")
    )

    refused = await _call(
        "POST",
        f"/sessions/{chat.session_id}/participants",
        chat.alice,
        {"user_ids": [chat.bob]},
    )

    assert refused.status_code == 409
    assert (
        await _call("GET", f"/sessions/{chat.session_id}", chat.bob)
    ).status_code == 404


async def test_sharing_a_copy_starts_a_new_chat_with_the_chosen_history(chat: Chat):
    for message in (
        ChatMessage(
            role="user",
            content="<user_context>\nAlice's profile\n</user_context>\n\nfirst question",
        ),
        ChatMessage(role="assistant", content="first answer"),
        ChatMessage(role="user", content="second question"),
    ):
        await append_and_save_message(chat.session_id, message)
    copies = f"/sessions/{chat.session_id}/shared-copies"

    preview = await _call(
        "GET", f"{copies}/preview?history=from_message&from_sequence=2", chat.alice
    )
    assert preview.json() == {"message_count": 1, "tools_used": {}}
    assert (
        await _call(
            "POST",
            copies,
            chat.alice,
            {"user_ids": [chat.bob], "history": "from_message", "from_sequence": 1},
        )
    ).status_code == 422

    shared = await _call(
        "POST", copies, chat.alice, {"user_ids": [chat.bob], "history": "all"}
    )

    assert shared.status_code == 200, shared.text
    copy_id = shared.json()["session_id"]
    page = await chat_db.get_chat_messages_paginated(copy_id)
    assert page is not None
    # The creator's server-side context stays behind with the original.
    assert [(m.role, m.content, m.author_user_id) for m in page.messages] == [
        ("user", "first question", chat.alice),
        ("assistant", "first answer", None),
        ("user", "second question", chat.alice),
    ]
    assert (await _call("GET", f"/sessions/{copy_id}", chat.bob)).status_code == 200
    assert (
        await _call("GET", f"/sessions/{chat.session_id}", chat.bob)
    ).status_code == 404
