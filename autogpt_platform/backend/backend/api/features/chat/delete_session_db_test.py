"""Deleting a chat whose turn is running or queued, against a real database.

A turn's slot is its chat row's ``chatStatus``, so the account's running and
queued counts are counts of those rows.
"""

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import prisma.actions
import pytest
import pytest_asyncio
from autogpt_libs.auth.models import RequestContext
from fastapi import HTTPException
from prisma.enums import SharedVia
from prisma.models import (
    AgentGraph,
    AgentGraphExecution,
    ChatLinkedShare,
    ChatSession,
    User,
)
from pytest_mock import MockerFixture

from backend.api.features.chat import routes as chat_routes
from backend.api.features.chat.routes import CancelSessionResponse, delete_session
from backend.copilot import db as copilot_db
from backend.copilot.model import (
    CHAT_STATUS_IDLE,
    CHAT_STATUS_QUEUED,
    CHAT_STATUS_RUNNING,
    create_chat_session,
)
from backend.copilot.turn_queue import count_inflight_turns
from backend.data.db_accessors import chat_db
from backend.util.background import _background_tasks
from backend.util.test import SpinTestServer

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.mark.parametrize(
    ("status", "stop"),
    [
        (CHAT_STATUS_RUNNING, "confirmed"),
        (CHAT_STATUS_QUEUED, "confirmed"),
        (CHAT_STATUS_RUNNING, "unconfirmed"),
        (CHAT_STATUS_RUNNING, "new-turn"),
        (CHAT_STATUS_QUEUED, "new-turn"),
    ],
)
async def test_deleting_a_busy_chat_stops_its_turn_and_keeps_the_count(
    user_id: str, mocker: MockerFixture, status: str, stop: str
) -> None:
    """``unconfirmed``: the stop completed the turn without the executor's
    word, so it may still be writing to the chat. ``new-turn``: a turn was
    admitted meanwhile and holds the slot. Either way the delete is refused."""
    chat = await create_chat_session(user_id, dry_run=False)
    assert await chat_db().update_chat_session_status(
        session_id=chat.session_id,
        expect_status=CHAT_STATUS_IDLE,
        status=status,
        user_id=user_id,
    )

    async def stop_turn(session_id: str, user_id: str) -> CancelSessionResponse:
        if stop != "new-turn":
            await chat_db().update_chat_session_status(
                session_id=session_id,
                expect_status=status,
                status=CHAT_STATUS_IDLE,
                user_id=user_id,
            )
        reason = "cancel_published_not_confirmed" if stop == "unconfirmed" else None
        return CancelSessionResponse(cancelled=True, reason=reason)

    stop_task = mocker.patch.object(
        chat_routes, "cancel_session_task", side_effect=stop_turn
    )
    _no_sandbox(mocker)

    if stop == "confirmed":
        response = await delete_session(
            chat.session_id, user_id, await _ctx_for(chat.session_id, user_id)
        )
        assert response.status_code == 204
        await _cleanups_of(chat.session_id)
    else:
        with pytest.raises(HTTPException) as refused:
            await delete_session(
                chat.session_id, user_id, await _ctx_for(chat.session_id, user_id)
            )
        assert refused.value.status_code == 409

    stop_task.assert_awaited_once_with(chat.session_id, user_id)
    assert await count_inflight_turns(user_id) == (1 if stop == "new-turn" else 0)
    row = await ChatSession.prisma().find_unique(where={"id": chat.session_id})
    assert (row is None) == (stop == "confirmed")


async def test_deleting_an_idle_chat_stops_nothing(
    user_id: str, mocker: MockerFixture
) -> None:
    chat = await create_chat_session(user_id, dry_run=False)
    stop = mocker.patch.object(chat_routes, "cancel_session_task")
    _no_sandbox(mocker)

    response = await delete_session(
        chat.session_id, user_id, await _ctx_for(chat.session_id, user_id)
    )
    await _cleanups_of(chat.session_id)

    assert response.status_code == 204
    stop.assert_not_called()
    assert await ChatSession.prisma().find_unique(where={"id": chat.session_id}) is None


async def test_a_delete_refused_by_a_new_turn_keeps_the_chats_share(
    user_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat = await create_chat_session(user_id, dry_run=False)
    token = await _share(chat.session_id)
    _move_turn_after_the_lookup(
        monkeypatch, chat.session_id, user_id, CHAT_STATUS_IDLE, CHAT_STATUS_RUNNING
    )

    assert not await copilot_db.delete_chat_session(chat.session_id, user_id)

    row = await ChatSession.prisma().find_unique(where={"id": chat.session_id})
    assert row is not None
    assert row.isShared and row.shareToken == token


async def test_a_turn_ending_during_its_chats_delete_still_revokes_its_shares(
    user_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat = await create_chat_session(user_id, dry_run=False)
    assert await chat_db().update_chat_session_status(
        session_id=chat.session_id,
        expect_status=CHAT_STATUS_IDLE,
        status=CHAT_STATUS_RUNNING,
        user_id=user_id,
    )
    await _share(chat.session_id)
    execution_id = await _execution_shared_through(chat.session_id, user_id)
    _move_turn_after_the_lookup(
        monkeypatch, chat.session_id, user_id, CHAT_STATUS_RUNNING, CHAT_STATUS_IDLE
    )

    assert await copilot_db.delete_chat_session(chat.session_id, user_id)

    execution = await AgentGraphExecution.prisma().find_unique(
        where={"id": execution_id}
    )
    assert execution is not None
    assert not execution.isShared and execution.shareToken is None


@pytest_asyncio.fixture(loop_scope="session")
async def user_id(server: SpinTestServer) -> AsyncIterator[str]:
    user_id = str(uuid4())
    await User.prisma().create(data={"id": user_id, "email": f"{user_id}@example.com"})
    try:
        yield user_id
    finally:
        await User.prisma().delete(where={"id": user_id})


def _move_turn_after_the_lookup(
    monkeypatch: pytest.MonkeyPatch,
    session_id: str,
    user_id: str,
    before: str,
    after: str,
) -> None:
    """Moves the chat's turn on just after the delete first reads the chat."""
    read = prisma.actions.ChatSessionActions.find_first
    moved = False

    async def find_first(self, *args, **kwargs):
        nonlocal moved
        found = await read(self, *args, **kwargs)
        if not moved:
            moved = True
            assert await chat_db().update_chat_session_status(
                session_id=session_id,
                expect_status=before,
                status=after,
                user_id=user_id,
            )
        return found

    monkeypatch.setattr(prisma.actions.ChatSessionActions, "find_first", find_first)


async def _share(session_id: str) -> str:
    token = str(uuid4())
    await ChatSession.prisma().update(
        where={"id": session_id},
        data={"isShared": True, "shareToken": token, "sharedAt": datetime.now(UTC)},
    )
    return token


async def _execution_shared_through(session_id: str, user_id: str) -> str:
    chat = await ChatSession.prisma().find_unique_or_raise(where={"id": session_id})
    graph = await AgentGraph.prisma().create(
        data={"userId": user_id, "organizationId": chat.organizationId}
    )
    execution = await AgentGraphExecution.prisma().create(
        data={
            "organizationId": chat.organizationId,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "userId": user_id,
            "isShared": True,
            "shareToken": str(uuid4()),
            "sharedAt": datetime.now(UTC),
            "sharedVia": SharedVia.CHAT_LINK,
        }
    )
    await ChatLinkedShare.prisma().create(
        data={"sessionId": session_id, "executionId": execution.id}
    )
    return execution.id


async def _cleanups_of(session_id: str) -> None:
    """Waits for the cleanups a successful delete leaves running."""
    await asyncio.gather(
        *(task for task in _background_tasks if session_id[:12] in task.get_name())
    )


def _no_sandbox(mocker: MockerFixture) -> None:
    mocker.patch.object(
        chat_routes,
        "ChatConfig",
        return_value=SimpleNamespace(e2b_active=False, e2b_api_key=None),
    )


async def _ctx_for(session_id: str, user_id: str) -> RequestContext:
    """The owner's context in the organization the chat is stored under: a
    chat created without one is stored under the owner's personal org."""
    row = await ChatSession.prisma().find_unique(where={"id": session_id})
    assert row is not None and row.organizationId
    return _ctx(user_id, row.organizationId)


def _ctx(user_id: str, org_id: str | None = None) -> RequestContext:
    return RequestContext(
        user_id=user_id,
        org_id=org_id or str(uuid4()),
        team_id=None,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=True,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )
