"""A chat's writes sent twice, against Postgres, through the database manager's
own app and the retrying client Otto's executor uses
(`backend.data.keyed_writes`): a queued message, a batch of messages a turn
saves, a new chat, the follow-up that wakes a chat once its subtask ends, and
a chat's generated title.

The client sends a call again when its answer is lost, with the same id. A
message's id is also the key that drops a second submit of the same message,
so a message write tells its own resend from a second submit by the attempt
its call names: on a resend, the row already saved under the id is the first
send's, and the answer. A second submit is still refused. The follow-up has
no row of its own to find: its resend finds the chat already woken by its
first send, and answers as that send did."""

import asyncio
import uuid
from collections.abc import AsyncIterator, Callable, Coroutine
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from prisma.errors import UniqueViolationError
from prisma.models import ChatMessage as ChatMessageRow
from prisma.models import ChatSession as ChatSessionRow

from backend.api.request_path.conftest import Account, Accounts
from backend.copilot import background_task_db as background_tasks
from backend.copilot import db as chat_rows
from backend.copilot import model as chat_model
from backend.copilot import turn_queue
from backend.copilot.background_task import BackgroundContext
from backend.copilot.model import (
    CHAT_STATUS_IDLE,
    CHAT_STATUS_QUEUED,
    ChatMessage,
    ChatSessionMetadata,
    LocalExecutionTargetMetadata,
    SessionIdConflictError,
    create_chat_session,
    get_chat_session,
    get_or_create_client_chat_session,
    upsert_chat_session,
)
from backend.copilot.tree import TurnEnvelope
from backend.copilot.trial_cost_context import TrialCostContext
from backend.data.checked_writes_test_support import (
    LosesTheFirstAnswer,
    as_attempt,
    database_manager,
    row_held,
)
from backend.data.db import prisma
from backend.data.db_manager import DatabaseManager

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def accounts() -> AsyncIterator[Accounts]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    made = Accounts()
    try:
        yield made
    finally:
        try:
            await made.clean_up()
        finally:
            if connected_here:
                await prisma.disconnect()


async def _chat(account: Account) -> str:
    chat = await create_chat_session(
        account.user_id,
        dry_run=False,
        organization_id=account.org_id,
        team_id=account.team_id,
    )
    return chat.session_id


async def _rows(session_id: str) -> list[tuple[str, int, str, str | None]]:
    rows = await ChatMessageRow.prisma().find_many(
        where={"sessionId": session_id}, order={"sequence": "asc"}
    )
    return [(row.id, row.sequence, row.role, row.content) for row in rows]


async def _status(session_id: str) -> str:
    chat = await ChatSessionRow.prisma().find_unique_or_raise(where={"id": session_id})
    return chat.chatStatus


def _app():
    return DatabaseManager().build_fastapi_app()


async def _first_then_resend(
    account: Account, send: Callable[[], Coroutine[Any, Any, Any]]
) -> list[Any]:
    """*send* as a first send, then, once it waits at its insert behind
    *account*'s row held here, as its resend; then the row is let go. What
    each answered, or raised."""
    sends: list[asyncio.Task[Any]] = []
    try:
        async with row_held("User", account.user_id) as held:
            sends.append(as_attempt(1, send()))
            await held.waiting(1)
            sends.append(as_attempt(2, send()))
            await held.let_go(2)
    finally:
        # Let go before either is awaited: a send waits on the row.
        answers = await asyncio.gather(*sends, return_exceptions=True)
    return answers


# ---------- a queued message ----------


async def _enqueue(account: Account, session_id: str, message_id: str):
    return await turn_queue.enqueue_turn(
        user_id=account.user_id,
        session_id=session_id,
        organization_id=account.org_id,
        team_id=account.team_id,
        message="hello",
        message_id=message_id,
    )


async def test_a_queued_message_whose_answer_is_lost_queues_its_chat(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """The message is saved and its answer lost on the way back. The client
    sends it again: the resend finds the row its first send saved, so the
    message is queued as sent, its chat flipped to queued, rather than its
    id read as a second submit's, which would leave the message waiting in
    an idle chat."""
    me = await accounts.personal()
    session_id = await _chat(me)
    key = str(uuid.uuid4())
    transport = LosesTheFirstAnswer(_app(), "add_chat_message")

    async with database_manager(monkeypatch, transport) as (client, _):
        monkeypatch.setattr(turn_queue, "chat_db", lambda: client)
        queued = await _enqueue(me, session_id, key)

    assert {
        "lost": transport.lost,
        "attempts": transport.attempts,
        "answered": queued.id if queued else None,
        "rows": await _rows(session_id),
        "chat": await _status(session_id),
    } == {
        "lost": ["add_chat_message"],
        "attempts": ["1", "2"],
        "answered": key,
        "rows": [(key, 0, "user", "hello")],
        "chat": CHAT_STATUS_QUEUED,
    }


async def test_a_second_submit_of_a_queued_message_is_still_dropped(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """Two submits of one message, each answered: the second, a first send
    of its own, finds the id saved and is dropped, as a double click is."""
    me = await accounts.personal()
    session_id = await _chat(me)
    key = str(uuid.uuid4())

    async with database_manager(monkeypatch) as (client, _):
        monkeypatch.setattr(turn_queue, "chat_db", lambda: client)
        first = await _enqueue(me, session_id, key)
        second = await _enqueue(me, session_id, key)

    assert {
        "first": first.id if first else None,
        "second": second,
        "rows": await _rows(session_id),
    } == {"first": key, "second": None, "rows": [(key, 0, "user", "hello")]}


async def test_a_saved_message_sent_again_is_refused_unless_a_resend(
    accounts: Accounts,
):
    """The same message, at the same place in the chat, sent again: as a
    first send of its own it is a second submit, refused on the id; as a
    resend it is answered with the row its first send saved."""
    me = await accounts.personal()
    session_id = await _chat(me)
    key = str(uuid.uuid4())

    def send() -> Any:
        return chat_rows.add_chat_message(
            session_id=session_id,
            role="user",
            sequence=0,
            content="hello",
            message_id=key,
        )

    first = await as_attempt(1, send())
    with pytest.raises(UniqueViolationError):
        await as_attempt(1, send())
    resent = await as_attempt(2, send())

    assert {
        "answered": (first.id, resent.id),
        "rows": await _rows(session_id),
    } == {"answered": (key, key), "rows": [(key, 0, "user", "hello")]}


async def test_a_message_resent_while_its_first_send_is_saving_is_saved_once(
    accounts: Accounts,
):
    """A resend arrives while the first send is still saving: the first
    waits at its insert, its id in place, behind the author's row held
    here, and the resend waits behind it. The first saves; the resend,
    refused on the id, finds that row and answers with it."""
    me = await accounts.personal()
    session_id = await _chat(me)
    key = str(uuid.uuid4())

    def send() -> Any:
        return chat_rows.add_chat_message(
            session_id=session_id,
            role="user",
            sequence=0,
            content="hello",
            message_id=key,
            author_user_id=me.user_id,
        )

    answers = await _first_then_resend(me, send)

    assert {
        "answered": [
            answer.id if isinstance(answer, ChatMessage) else repr(answer)
            for answer in answers
        ],
        "rows": await _rows(session_id),
    } == {"answered": [key, key], "rows": [(key, 0, "user", "hello")]}


# ---------- a turn's batch of messages ----------


async def test_a_batch_whose_answer_is_lost_is_saved_once(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """A turn saves its two new messages, and the answer is lost on the way
    back. The save gave each an id before it sent them, so the resend finds
    the rows its first send saved and answers with the sequence they start
    at: each message is saved once, and the turn's copy has their
    sequences."""
    me = await accounts.personal()
    session_id = await _chat(me)
    session = await get_chat_session(session_id, me.user_id)
    assert session is not None
    session.messages += [
        ChatMessage(role="user", content="hi"),
        ChatMessage(role="assistant", content="hello"),
    ]
    transport = LosesTheFirstAnswer(_app(), "add_chat_messages_batch")

    async with database_manager(monkeypatch, transport) as (client, _):
        monkeypatch.setattr(chat_model, "chat_db", lambda: client)
        await upsert_chat_session(session)

    rows = await _rows(session_id)
    assert {
        "lost": transport.lost,
        "attempts": transport.attempts,
        "rows": [(sequence, role, content) for _, sequence, role, content in rows],
        "the turn's copy": [m.sequence for m in session.messages],
    } == {
        "lost": ["add_chat_messages_batch"],
        "attempts": ["1", "2"],
        "rows": [(0, "user", "hi"), (1, "assistant", "hello")],
        "the turn's copy": [0, 1],
    }


def _batch(account: Account, ids: list[str]) -> list[dict[str, Any]]:
    return [
        {
            "id": ids[0],
            "role": "user",
            "content": "hi",
            "author_user_id": account.user_id,
        },
        {"id": ids[1], "role": "assistant", "content": "hello"},
    ]


async def test_a_batch_resent_while_its_first_send_is_saving_is_saved_once(
    accounts: Accounts,
):
    """A resend arrives while the first send is still saving: the first
    waits at its insert, behind the author's row held here, and the resend
    waits for the chat's row, which the first holds. The first saves; the
    resend, refused, finds every row it sent saved in order and answers with
    the sequence they start at."""
    me = await accounts.personal()
    session_id = await _chat(me)
    ids = [str(uuid.uuid4()), str(uuid.uuid4())]

    def send() -> Any:
        return chat_rows.add_chat_messages_batch(
            session_id=session_id, messages=_batch(me, ids), start_sequence=0
        )

    answers = await _first_then_resend(me, send)

    assert {"answered": answers, "rows": await _rows(session_id)} == {
        "answered": [0, 0],
        "rows": [(ids[0], 0, "user", "hi"), (ids[1], 1, "assistant", "hello")],
    }


async def test_a_second_submit_of_a_saved_batch_is_still_refused(
    accounts: Accounts,
):
    """A first send whose ids are already saved is a second submit of the
    same messages: refused on the id, and nothing more saved."""
    me = await accounts.personal()
    session_id = await _chat(me)
    ids = [str(uuid.uuid4()), str(uuid.uuid4())]
    await chat_rows.add_chat_messages_batch(
        session_id=session_id, messages=_batch(me, ids), start_sequence=0
    )

    with pytest.raises(UniqueViolationError):
        await as_attempt(
            1,
            chat_rows.add_chat_messages_batch(
                session_id=session_id, messages=_batch(me, ids), start_sequence=0
            ),
        )

    assert len(await _rows(session_id)) == 2


async def test_a_resent_batch_whose_first_send_landed_later_finds_it_there(
    accounts: Accounts,
):
    """The batch's first send found its start taken by a row another save
    put there, and saved it after that row. The resend, under the same ids
    and asking for the start the first send asked for, finds the batch where
    it landed and answers with that start, adding nothing."""
    me = await accounts.personal()
    session_id = await _chat(me)
    await chat_rows.add_chat_messages_batch(
        session_id=session_id,
        messages=[{"id": str(uuid.uuid4()), "role": "user", "content": "first"}],
        start_sequence=0,
    )
    ids = [str(uuid.uuid4()), str(uuid.uuid4())]
    landed = await chat_rows.add_chat_messages_batch(
        session_id=session_id, messages=_batch(me, ids), start_sequence=0
    )
    rows = await _rows(session_id)

    resent = await as_attempt(
        2,
        chat_rows.add_chat_messages_batch(
            session_id=session_id, messages=_batch(me, ids), start_sequence=0
        ),
    )

    assert {
        "landed": landed,
        "resent": resent,
        "rows": await _rows(session_id),
    } == {"landed": 1, "resent": 1, "rows": rows}


@pytest.mark.parametrize("saved", ["part of it", "in another order"])
async def test_a_resent_batch_its_ids_hold_otherwise_is_refused(
    accounts: Accounts, saved: str
):
    """A resend finds its messages' ids saved, but not as a send of its batch
    saves them: only some of them, or in another order. Those rows are not
    its first send's, so it is refused on the id, as a second submit is, and
    nothing more is saved."""
    me = await accounts.personal()
    session_id = await _chat(me)
    ids = [str(uuid.uuid4()), str(uuid.uuid4())]
    earlier = _batch(me, ids)[:1] if saved == "part of it" else _batch(me, ids[::-1])
    await chat_rows.add_chat_messages_batch(
        session_id=session_id, messages=earlier, start_sequence=0
    )
    rows = await _rows(session_id)

    with pytest.raises(UniqueViolationError):
        await as_attempt(
            2,
            chat_rows.add_chat_messages_batch(
                session_id=session_id, messages=_batch(me, ids), start_sequence=0
            ),
        )

    assert await _rows(session_id) == rows


# ---------- a new chat ----------


async def _new_chat(
    client: Any, account: Account, session_id: str, *, team_id: str | None = ""
):
    return await client.create_chat_session(
        session_id=session_id,
        user_id=account.user_id,
        organization_id=account.org_id,
        team_id=account.team_id if team_id == "" else team_id,
    )


async def _chats(account: Account) -> list[str]:
    chats = await ChatSessionRow.prisma().find_many(where={"userId": account.user_id})
    return [chat.id for chat in chats]


async def test_a_new_chat_whose_answer_is_lost_is_made_once(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """The chat is made and its answer lost; the resend, under the same id,
    finds it and answers with it, rather than being refused on the id."""
    me = await accounts.personal()
    key = str(uuid.uuid4())
    transport = LosesTheFirstAnswer(_app(), "create_chat_session")

    async with database_manager(monkeypatch, transport) as (client, _):
        made = await _new_chat(client, me, key)

    assert {
        "lost": transport.lost,
        "answers": transport.statuses,
        "answered": made.session_id,
        "chats": await _chats(me),
    } == {
        "lost": ["create_chat_session"],
        "answers": [200, 200],
        "answered": key,
        "chats": [key],
    }


async def test_a_new_chat_named_without_its_personal_team_is_found_on_resend(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """Created in a personal organization with no team named, the chat is
    stored in its default team. Its resend, its answer lost, names the same
    scope and finds it, as the database stores it."""
    me = await accounts.personal()
    key = str(uuid.uuid4())
    transport = LosesTheFirstAnswer(_app(), "create_chat_session")

    async with database_manager(monkeypatch, transport) as (client, _):
        made = await _new_chat(client, me, key, team_id=None)

    assert {
        "answers": transport.statuses,
        "answered": made.session_id,
        "chats": await _chats(me),
    } == {"answers": [200, 200], "answered": key, "chats": [key]}


async def test_a_first_send_of_a_new_chat_reads_no_scope(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """A create looks its id up before it checks and writes, but reads the
    scope it names only to compare a chat found under the id: a first send,
    which finds none, reads no scope. Its resend, which finds the chat,
    does."""
    me = await accounts.personal()
    key = str(uuid.uuid4())
    read = AsyncMock(side_effect=chat_rows.canonical_personal_scope)
    monkeypatch.setattr(chat_rows, "canonical_personal_scope", read)

    async def create():
        return await chat_rows.create_chat_session(
            key, me.user_id, organization_id=me.org_id, team_id=me.team_id
        )

    first = await create()
    reads_by_the_first_send = read.await_count
    again = await as_attempt(2, create())

    assert {
        "answered": [first.session_id, again.session_id],
        "lookup's scope reads": [reads_by_the_first_send, read.await_count],
    } == {"answered": [key, key], "lookup's scope reads": [0, 1]}


async def test_two_sends_of_one_new_chat_at_once_make_it_once(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    me = await accounts.personal()
    key = str(uuid.uuid4())

    async with database_manager(monkeypatch) as (client, _):
        answers = await _at_once(
            me, _new_chat(client, me, key), _new_chat(client, me, key)
        )

    assert {
        "answered": [chat.session_id for chat in answers],
        "chats": await _chats(me),
    } == {"answered": [key, key], "chats": [key]}


async def test_two_creates_of_one_chat_in_two_teams_at_once_refuse_one(
    accounts: Accounts,
):
    """Two creates of one client-named chat at once, in two teams of the
    organization: one makes it, and the other is refused on the id
    (`SessionIdConflictError`, the route's 409), not answered with the chat,
    nor cached in the team it asked for."""
    me = await accounts.personal()
    other_team = await accounts.team(me.org_id, me)
    key = str(uuid.uuid4())

    def create(team_id: str):
        return get_or_create_client_chat_session(
            me.user_id,
            key,
            dry_run=False,
            organization_id=me.org_id,
            team_id=team_id,
        )

    outcomes = await _at_once(me, create(me.team_id), create(other_team))

    stored = await ChatSessionRow.prisma().find_unique(where={"id": key})
    read = await get_chat_session(key, me.user_id)
    assert stored is not None and read is not None
    assert {
        "refused": sum(isinstance(o, SessionIdConflictError) for o in outcomes),
        "made in": [
            o.team_id for o in outcomes if isinstance(o, chat_model.ChatSession)
        ],
        "read in": read.team_id,
    } == {"refused": 1, "made in": [stored.teamId], "read in": stored.teamId}


_LOCAL_PC = LocalExecutionTargetMetadata(
    machine_id="machine-1",
    directory_ref="directory-1",
    allowed_root="/workspace",
    root_fingerprint="a" * 64,
    root_grant="grant-1",
)


async def _at_once(account: Account, *creates: Coroutine[Any, Any, Any]) -> list[Any]:
    """*creates*, run at once, each held at its insert behind *account*'s
    row, held here until all of them wait there: what each answered, or
    raised."""
    async with row_held("User", account.user_id) as held:
        sends = asyncio.gather(*creates, return_exceptions=True)
        try:
            await held.let_go(len(creates))
        finally:
            outcomes = await sends
    return outcomes


async def _cached_and_stored(session_id: str) -> tuple[Any, dict[str, Any]]:
    """The chat as the cache holds it, and as its row is stored, read the
    same way."""
    cached = await chat_model._get_session_from_cache(session_id)
    row = await ChatSessionRow.prisma().find_unique_or_raise(where={"id": session_id})
    return (
        (
            chat_model.ChatSessionInfo.model_validate(cached.model_dump()).model_dump()
            if cached is not None
            else None
        ),
        chat_model.ChatSessionInfo.from_db(row).model_dump(),
    )


async def test_two_creates_of_one_chat_on_two_computers_at_once_refuse_one(
    accounts: Accounts,
):
    """A Cloud create and a Local PC create of one client-named chat at once:
    one makes it, and the other is refused on the id
    (`SessionIdConflictError`, the route's 409), not answered with a chat
    that runs somewhere else. The cache holds the chat as it is stored."""
    me = await accounts.personal()
    key = str(uuid.uuid4())

    outcomes = await _at_once(
        me,
        get_or_create_client_chat_session(
            me.user_id,
            key,
            dry_run=False,
            organization_id=me.org_id,
            team_id=me.team_id,
        ),
        create_chat_session(
            me.user_id,
            dry_run=False,
            session_id=key,
            organization_id=me.org_id,
            team_id=me.team_id,
            execution_target=_LOCAL_PC,
        ),
    )

    cached, stored = await _cached_and_stored(key)
    assert {
        "outcomes": sorted(type(o).__name__ for o in outcomes),
        "made on": [
            o.metadata.execution_target.kind
            for o in outcomes
            if isinstance(o, chat_model.ChatSession)
        ],
        "cached": cached,
    } == {
        "outcomes": ["ChatSession", "SessionIdConflictError"],
        "made on": [stored["metadata"]["execution_target"]["kind"]],
        "cached": stored,
    }


async def test_two_creates_of_one_chat_with_and_without_dry_run_at_once_refuse_one(
    accounts: Accounts,
):
    """Two creates of one client-named chat at once, one of them a dry run:
    one makes it, and the other is refused on the id, not answered with a
    chat that simulates its runs, or makes them, when it asked for the
    other. The cache holds the chat as it is stored."""
    me = await accounts.personal()
    key = str(uuid.uuid4())

    def create(dry_run: bool):
        return get_or_create_client_chat_session(
            me.user_id,
            key,
            dry_run=dry_run,
            organization_id=me.org_id,
            team_id=me.team_id,
        )

    outcomes = await _at_once(me, create(True), create(False))

    cached, stored = await _cached_and_stored(key)
    assert {
        "outcomes": sorted(type(o).__name__ for o in outcomes),
        "made a dry run": [
            o.dry_run for o in outcomes if isinstance(o, chat_model.ChatSession)
        ],
        "cached": cached,
    } == {
        "outcomes": ["ChatSession", "SessionIdConflictError"],
        "made a dry run": [stored["metadata"]["dry_run"]],
        "cached": stored,
    }


async def test_a_new_chat_whose_answer_is_lost_is_cached_as_stored(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """The create's resend is answered with the chat its first send stored,
    and that chat is the one cached, not the one the call asked for: asked
    for in a personal organization with no team named, the chat is stored,
    and cached, in the organization's default team."""
    me = await accounts.personal()
    key = str(uuid.uuid4())
    transport = LosesTheFirstAnswer(_app(), "create_chat_session")

    async with database_manager(monkeypatch, transport) as (client, _):
        monkeypatch.setattr(chat_model, "chat_db", lambda: client)
        made = await create_chat_session(
            me.user_id,
            dry_run=False,
            session_id=key,
            organization_id=me.org_id,
            team_id=None,
        )

    cached, stored = await _cached_and_stored(key)
    assert {
        "lost": transport.lost,
        "answered in": made.team_id,
        "cached": cached,
    } == {
        "lost": ["create_chat_session"],
        "answered in": me.team_id,
        "cached": stored,
    }


@pytest.mark.parametrize(
    "unlike",
    [
        pytest.param(
            {"metadata": ChatSessionMetadata(origin="interactive", dry_run=True)},
            id="a dry run",
        ),
        pytest.param(
            {
                "metadata": ChatSessionMetadata(
                    origin="interactive", execution_target=_LOCAL_PC
                )
            },
            id="on a Local PC",
        ),
        pytest.param({"title": "Other plans"}, id="another title"),
    ],
)
async def test_a_create_unlike_the_chat_its_id_names_is_refused_on_the_id(
    accounts: Accounts, unlike: dict[str, Any]
):
    """A create of a chat already made answers with it only if it would have
    made that chat: unlike it in anything it writes, it is refused on the
    id, as a create of a taken id is. Like it, it answers with it."""
    me = await accounts.personal()
    key = str(uuid.uuid4())
    asked: dict[str, Any] = {
        "session_id": key,
        "user_id": me.user_id,
        "organization_id": me.org_id,
        "team_id": me.team_id,
        "metadata": ChatSessionMetadata(origin="interactive"),
        "title": "Trip plans",
    }
    made = await chat_rows.create_chat_session(**asked)

    with pytest.raises(UniqueViolationError):
        await chat_rows.create_chat_session(**{**asked, **unlike})
    again = await chat_rows.create_chat_session(**asked)

    assert again == made


# ---------- the follow-up that wakes a chat ----------


async def _waiting_follow_up(account: Account) -> tuple[str, str]:
    """A subtask whose work is back, waiting to wake its idle parent chat:
    the task's id and the parent chat's."""
    parent, child = await _chat(account), await _chat(account)
    envelope = TurnEnvelope(tree_id=str(uuid.uuid4()), depth=0)
    context = BackgroundContext(
        envelope=envelope,
        child_envelope=envelope,
        cost_context=TrialCostContext(user_id=account.user_id, trial_id=None),
        organization_id=account.org_id,
        team_id=account.team_id,
        llm_auth_provider="platform",
    )
    task_id = str(uuid.uuid4())
    await prisma.execute_raw(
        'INSERT INTO "ChatBackgroundTask" (id, "userId", "parentSessionId", '
        '"childSessionId", "launchTurnId", "childTurnId", context, outcome) '
        "VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, 'completed')",
        task_id,
        account.user_id,
        parent,
        child,
        envelope.tree_id,
        str(uuid.uuid4()),
        context.model_dump_json(),
    )
    assert await _status(parent) == CHAT_STATUS_IDLE
    return task_id, parent


async def _follow_up(
    client: Any, account: Account, task_id: str, *, terminal: bool = False
) -> str:
    return await client.enqueue_background_followup(
        task_id=task_id,
        user_id=account.user_id,
        message="carry on",
        metadata={},
        terminal=terminal,
    )


async def test_a_follow_up_whose_answer_is_lost_answers_queued(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """The follow-up is queued into its chat and its answer lost. The resend
    finds the task past waiting, its wake queued in the chat by the first
    send, and answers "queued", as that send did, so its caller dispatches
    it, rather than "closed", which would leave the wake for the next
    sweep."""
    me = await accounts.personal()
    task_id, parent = await _waiting_follow_up(me)
    transport = LosesTheFirstAnswer(_app(), "enqueue_background_followup")

    async with database_manager(monkeypatch, transport) as (client, _):
        answer = await _follow_up(client, me, task_id)

    assert {
        "lost": transport.lost,
        "answers": transport.statuses,
        "answer": answer,
        "wakes": [content for _, _, _, content in await _rows(parent)],
        "chat": await _status(parent),
    } == {
        "lost": ["enqueue_background_followup"],
        "answers": [200, 200],
        "answer": "queued",
        "wakes": ["carry on"],
        "chat": CHAT_STATUS_QUEUED,
    }


async def test_a_last_word_follow_up_whose_answer_is_lost_answers_delivered(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """A terminal follow-up is added to its chat as an assistant row, and its
    answer lost. The resend finds the task past waiting and that row, and
    answers "delivered", as the first send did."""
    me = await accounts.personal()
    task_id, parent = await _waiting_follow_up(me)
    transport = LosesTheFirstAnswer(_app(), "enqueue_background_followup")

    async with database_manager(monkeypatch, transport) as (client, _):
        answer = await _follow_up(client, me, task_id, terminal=True)

    assert {
        "lost": transport.lost,
        "answer": answer,
        "rows": [(role, content) for _, _, role, content in await _rows(parent)],
    } == {
        "lost": ["enqueue_background_followup"],
        "answer": "delivered",
        "rows": [("assistant", "carry on")],
    }


async def test_a_follow_up_whose_task_was_closed_answers_closed(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """A task closed without a wake has nothing to wake: the send and its
    resend, its answer lost, both answer "closed", and the chat gets no
    row."""
    me = await accounts.personal()
    task_id, parent = await _waiting_follow_up(me)
    await background_tasks.suppress_background_followup(task_id, me.user_id)
    transport = LosesTheFirstAnswer(_app(), "enqueue_background_followup")

    async with database_manager(monkeypatch, transport) as (client, _):
        answer = await _follow_up(client, me, task_id)

    assert {
        "lost": transport.lost,
        "answer": answer,
        "rows": await _rows(parent),
    } == {"lost": ["enqueue_background_followup"], "answer": "closed", "rows": []}


@pytest.mark.parametrize("moved_on", ["its turn finished", "its task was closed"])
async def test_a_follow_up_sent_once_its_wake_moved_on_answers_closed(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch, moved_on: str
):
    """The follow-up is queued into its chat, and its wake then moves on: its
    turn runs and finishes, or its task is closed while the wake waits. A
    send of the follow-up after that finds the wake past "queued" and
    answers "closed": nothing is left to wake, and the chat gets no second
    row."""
    me = await accounts.personal()
    task_id, parent = await _waiting_follow_up(me)

    async with database_manager(monkeypatch) as (client, _):
        first = await _follow_up(client, me, task_id)
        if moved_on == "its turn finished":
            task = await background_tasks.get_background_task(task_id, me.user_id)
            assert task is not None
            await background_tasks.finish_background_turn(
                me.user_id, parent, task.wake_id, None
            )
        else:
            await background_tasks.suppress_background_followup(task_id, me.user_id)
        again = await _follow_up(client, me, task_id)

    assert {
        "answers": [first, again],
        "wakes": [content for _, _, _, content in await _rows(parent)],
    } == {"answers": ["queued", "closed"], "wakes": ["carry on"]}


async def test_two_sends_of_one_follow_up_at_once_queue_it_once(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """Both sends wait for the parent chat's row, held here; the first
    queues the wake, and the second, finding it queued, answers as the
    first did."""
    me = await accounts.personal()
    task_id, parent = await _waiting_follow_up(me)

    async with database_manager(monkeypatch) as (client, _):
        async with row_held("ChatSession", parent) as held:
            sends = asyncio.gather(
                _follow_up(client, me, task_id), _follow_up(client, me, task_id)
            )
            try:
                await held.let_go(2)
            finally:
                answers = await sends

    assert {
        "answers": answers,
        "wakes": [content for _, _, _, content in await _rows(parent)],
    } == {"answers": ["queued", "queued"], "wakes": ["carry on"]}


# ---------- a chat's generated title ----------


async def _generated_title(client: Any, account: Account, session_id: str) -> bool:
    return await client.update_chat_session_title(
        session_id=session_id,
        user_id=account.user_id,
        title="Trip plans",
        only_if_empty=True,
    )


async def _title(session_id: str) -> str | None:
    chat = await ChatSessionRow.prisma().find_unique_or_raise(where={"id": session_id})
    return chat.title


async def test_a_generated_title_whose_answer_is_lost_answers_set(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """The title is set only where the chat has none, and its answer lost.
    The resend finds the chat titled, with the title its first send set, and
    answers set, as that send did, so its caller caches the title."""
    me = await accounts.personal()
    session_id = await _chat(me)
    transport = LosesTheFirstAnswer(_app(), "update_chat_session_title")

    async with database_manager(monkeypatch, transport) as (client, _):
        titled = await _generated_title(client, me, session_id)

    assert {
        "lost": transport.lost,
        "answers": transport.statuses,
        "titled": titled,
        "title": await _title(session_id),
    } == {
        "lost": ["update_chat_session_title"],
        "answers": [200, 200],
        "titled": True,
        "title": "Trip plans",
    }


async def test_a_generated_title_never_replaces_another_title(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    me = await accounts.personal()
    session_id = await _chat(me)
    await chat_rows.update_chat_session_title(session_id, me.user_id, "Mine")

    async with database_manager(monkeypatch) as (client, _):
        titled = await _generated_title(client, me, session_id)

    assert (titled, await _title(session_id)) == (False, "Mine")


async def test_two_sends_of_one_generated_title_at_once_both_answer_set(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """Both wait to title the chat, behind its row held here: the first
    sets the title, and the second, finding it set to the same one, answers
    as the first did."""
    me = await accounts.personal()
    session_id = await _chat(me)

    async with database_manager(monkeypatch) as (client, _):
        async with row_held("ChatSession", session_id) as held:
            sends = asyncio.gather(
                _generated_title(client, me, session_id),
                _generated_title(client, me, session_id),
            )
            try:
                await held.let_go(2)
            finally:
                answers = await sends

    assert (answers, await _title(session_id)) == ([True, True], "Trip plans")
