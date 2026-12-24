"""Messages waiting for a chat's next turn belong to that chat, not to its id,
through the real app: the chat routes, the database and Redis are real.
"""

import asyncio
import contextlib
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio

from backend.api.features.chat import routes as chat_routes
from backend.api.request_path.conftest import Account, Accounts
from backend.copilot import db as chat_db
from backend.copilot import pending_messages, transports
from backend.copilot.pending_message_helpers import drain_pending_safe
from backend.copilot.pending_messages import (
    PendingMessage,
    PendingReport,
    drain_pending_for_persist,
    empty_for_new_chat,
    peek_pending_messages,
    push_pending_message,
    push_pending_report,
    stash_pending_for_persist,
)
from backend.data.db import prisma
from backend.data.redis_client import get_redis_async
from backend.util.exceptions import NEW_CHAT_UNAVAILABLE_MESSAGE
from backend.util.testing import cancel_left_running

pytestmark = pytest.mark.asyncio(loop_scope="session")

SESSIONS = "/api/chat/sessions"
OLD = PendingMessage(content="for the first chat")
OLD_SHOWN = PendingMessage(content="the first chat's turn had read this one")
OLD_REPORT = PendingMessage(
    content="a report for the first chat",
    report=PendingReport(from_session_id="s", from_name="Bit", title="Bit finished"),
)
NEW = PendingMessage(content="for the second chat")
NEW_SHOWN = PendingMessage(content="the second chat's turn had read this one")


@pytest.fixture(autouse=True)
def a_model_to_chat_with(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(transports, "is_deployment_chat_available", lambda: True)


@pytest_asyncio.fixture(autouse=True, loop_scope="session")
async def queues_go_with_the_test(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[None]:
    """Empties the queues of every chat the test put a message in."""
    chat_ids: set[str] = set()

    async def recorded(chat_id: str) -> None:
        chat_ids.add(chat_id)
        await empty_for_new_chat(chat_id)

    monkeypatch.setattr(chat_db, "empty_for_new_chat", recorded)
    yield
    for chat_id in chat_ids:
        await empty_for_new_chat(chat_id)


async def test_a_deleted_chats_messages_go_with_it(
    api: httpx.AsyncClient, accounts: Accounts
) -> None:
    person = await accounts.personal()
    chat_id = await _chat_with_messages(api, person)

    gone = await api.delete(f"{SESSIONS}/{chat_id}", headers=person.headers())

    assert gone.status_code == 204, gone.text
    assert await peek_pending_messages(chat_id) == []
    # Creating a chat with the id drops this one, or it expires.
    assert await drain_pending_for_persist(chat_id) == [OLD_SHOWN]


async def test_a_chat_that_stays_keeps_its_messages(
    api: httpx.AsyncClient, accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> None:
    person = await accounts.personal()
    chat_id = await _chat_with_messages(api, person)

    async def a_turn_starts() -> None:
        await prisma.chatsession.update(
            where={"id": chat_id}, data={"chatStatus": "running"}
        )

    _around_the_rows_deletion(monkeypatch, before=a_turn_starts)
    refused = await api.delete(f"{SESSIONS}/{chat_id}", headers=person.headers())

    assert refused.status_code == 409, refused.text
    assert await peek_pending_messages(chat_id) == [OLD]


async def test_a_chat_made_in_the_middle_of_the_delete_sees_only_its_own(
    api: httpx.AsyncClient, accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = await accounts.personal(), await accounts.personal()
    chat_id = await _chat_with_messages(api, first)

    async def the_id_is_taken() -> None:
        assert await _start(api, second, chat_id) == 200
        assert await _shown(api, second, chat_id) == []
        await push_pending_message(chat_id, NEW)

    _around_the_rows_deletion(monkeypatch, after=the_id_is_taken)
    gone = await api.delete(f"{SESSIONS}/{chat_id}", headers=first.headers())

    assert gone.status_code == 204, gone.text
    assert await _shown(api, second, chat_id) == [NEW.content]
    assert await _next_turn_reads(chat_id) == [NEW]


async def test_a_delete_that_stops_halfway_leaves_nothing_for_the_next_chat(
    api: httpx.AsyncClient, accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = await accounts.personal(), await accounts.personal()
    chat_id = await _chat_with_messages(api, first)

    async def the_server_stops() -> None:
        raise SystemError("the server stopped")

    _around_the_rows_deletion(monkeypatch, after=the_server_stops)
    with pytest.raises(SystemError):
        await api.delete(f"{SESSIONS}/{chat_id}", headers=first.headers())
    # The row is gone and what waited for it isn't, until its id is used again.
    assert await prisma.chatsession.find_unique(where={"id": chat_id}) is None
    assert await peek_pending_messages(chat_id) == [OLD]

    assert await _start(api, second, chat_id) == 200

    assert await _shown(api, second, chat_id) == []
    assert await _next_turn_reads(chat_id) == []


async def test_a_chat_row_that_goes_any_other_way_leaves_nothing_either(
    api: httpx.AsyncClient, accounts: Accounts
) -> None:
    first, second = await accounts.personal(), await accounts.personal()
    chat_id = await _chat_with_messages(api, first)
    await push_pending_report(chat_id, OLD_REPORT)
    # As when an account is erased and its chats go with it.
    await prisma.chatsession.delete(where={"id": chat_id})

    assert await _start(api, second, chat_id) == 200

    assert await _shown(api, second, chat_id) == []
    assert await _next_turn_reads(chat_id) == []


async def test_asking_for_an_id_in_use_leaves_its_chats_messages_alone(
    api: httpx.AsyncClient, accounts: Accounts
) -> None:
    owner, other = await accounts.personal(), await accounts.personal()
    chat_id = await _chat_with_messages(api, owner)

    assert await _start(api, other, chat_id) == 409
    # The owner's own create, sent again after its answer was lost.
    assert await _start(api, owner, chat_id) == 200

    assert await _shown(api, owner, chat_id) == [OLD.content]


async def test_a_chat_isnt_made_if_old_messages_cant_be_dropped(
    api: httpx.AsyncClient, accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> None:
    person = await accounts.personal()
    chat_id = str(uuid.uuid4())
    with monkeypatch.context() as away:
        failing = AsyncMock(side_effect=ConnectionError("Redis is away"))
        away.setattr(pending_messages, "get_redis_async", failing)
        refused = await api.post(
            SESSIONS, json={"session_id": chat_id}, headers=person.headers()
        )

    assert refused.status_code == 503, refused.text
    assert refused.json()["detail"] == NEW_CHAT_UNAVAILABLE_MESSAGE
    assert await prisma.chatsession.find_unique(where={"id": chat_id}) is None
    # As it says, the same create can be sent again.
    assert await _start(api, person, chat_id) == 200


@pytest.mark.parametrize("silent_when", ["connecting", "deleting"])
async def test_a_chat_isnt_made_while_redis_doesnt_answer(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    silent_when: str,
) -> None:
    """The create gives up and lets go of its database connection, though the
    call to Redis neither answers nor takes a cancel. An answer that comes after
    all costs the chat made since then nothing: no other delete is sent.

    One that was sent before can't be called back. Here it has reached Redis
    by the time the chat is made again; if it came later still, it would take
    what waits by then."""
    person = await accounts.personal()
    chat_id = str(uuid.uuid4())
    redis = await get_redis_async()
    answered, deleted = asyncio.Event(), asyncio.Event()

    async def answer(when: str) -> None:
        while when == silent_when and not answered.is_set():
            with contextlib.suppress(asyncio.CancelledError):
                await answered.wait()

    async def delete(key: str) -> None:
        await redis.delete(key)
        deleted.set()
        await answer("deleting")

    async def connect() -> MagicMock:
        await answer("connecting")
        return MagicMock(delete=delete)

    creating = asyncio.create_task(_start(api, person, chat_id))
    try:
        with monkeypatch.context() as silent:
            silent.setattr(pending_messages, "_EMPTY_QUEUES_SECONDS", 0.1)
            silent.setattr(pending_messages, "get_redis_async", connect)
            finished, _ = await asyncio.wait({creating}, timeout=20)
        assert finished
        assert creating.result() == 503
        given_up = _tasks_emptying(chat_id)
        assert len(given_up) == 1
        if silent_when == "deleting":
            await asyncio.wait_for(deleted.wait(), timeout=20)

        # Not blocked by a transaction that is still open.
        assert await prisma.chatsession.find_unique(where={"id": chat_id}) is None
        assert await _start(api, person, chat_id) == 200
        await push_pending_message(chat_id, NEW)
        await stash_pending_for_persist(chat_id, [NEW_SHOWN])
    finally:
        answered.set()
        await cancel_left_running(creating)

    finished, _ = await asyncio.wait(given_up, timeout=20)
    assert finished
    assert await peek_pending_messages(chat_id) == [NEW]
    assert await drain_pending_for_persist(chat_id) == [NEW_SHOWN]


def _tasks_emptying(chat_id: str) -> list[asyncio.Task[Any]]:
    name = f"empty-queues-{chat_id[:12]}"
    return [task for task in asyncio.all_tasks() if task.get_name() == name]


async def _chat_with_messages(api: httpx.AsyncClient, person: Account) -> str:
    """A chat with a message waiting, and one a turn that broke off had read
    but not yet written to the chat."""
    chat_id = str(uuid.uuid4())
    assert await _start(api, person, chat_id) == 200
    await push_pending_message(chat_id, OLD)
    await stash_pending_for_persist(chat_id, [OLD_SHOWN])
    return chat_id


async def _start(api: httpx.AsyncClient, person: Account, chat_id: str) -> int:
    made = await api.post(
        SESSIONS, json={"session_id": chat_id}, headers=person.headers()
    )
    return made.status_code


async def _shown(api: httpx.AsyncClient, person: Account, chat_id: str) -> list[str]:
    shown = await api.get(
        f"{SESSIONS}/{chat_id}/messages/pending", headers=person.headers()
    )
    assert shown.status_code == 200, shown.text
    assert shown.json()["count"] == len(shown.json()["messages"])
    return shown.json()["messages"]


async def _next_turn_reads(chat_id: str) -> list[PendingMessage]:
    """What the engines take in at a turn's start and after its first tool."""
    return [
        *await drain_pending_safe(chat_id, drain_backlog=True),
        *await drain_pending_for_persist(chat_id),
    ]


def _around_the_rows_deletion(
    monkeypatch: pytest.MonkeyPatch,
    *,
    before: Callable[[], Awaitable[None]] | None = None,
    after: Callable[[], Awaitable[None]] | None = None,
) -> None:
    delete_the_row = chat_routes.delete_chat_session

    async def paused(*args: Any, **scope: Any) -> bool:
        if before:
            await before()
        deleted = await delete_the_row(*args, **scope)
        if after:
            await after()
        return deleted

    monkeypatch.setattr(chat_routes, "delete_chat_session", paused)
