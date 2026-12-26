"""A chat on someone's computer is for the person who started it. Two members
of one organization, against a real database."""

import asyncio
import contextlib
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
import pytest_asyncio

from backend.api.features.chat import participants_test
from backend.api.features.chat.participants_test import Chat, _call
from backend.copilot import db as chat_db
from backend.copilot import participants_db
from backend.copilot.constants import ANOTHER_PERSONS_COMPUTER
from backend.copilot.local_executor import folders_to_name
from backend.copilot.model import (
    ChatMessage,
    ChatSessionMetadata,
    LocalExecutionTargetMetadata,
    LocalFolderGrant,
    append_and_save_message,
    get_chat_session,
    get_chat_session_metadata,
    invalidate_session_cache,
)
from backend.copilot.response_model import StreamError
from backend.copilot.sdk import retry_scenarios_test as scenarios
from backend.copilot.sdk import service
from backend.copilot.sdk.cli_prelaunch_turn_test import _patched_turn
from backend.copilot.tools.local_pc_relay import RedisShimRelay
from backend.copilot.tools.local_pc_relay_test_support import FakeRedis, FakeWebSocket
from backend.copilot.tools.local_pc_shim import ShimConnectionManager, ShimHello
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio

chat = participants_test.chat

FOLDER = "/Users/alice/Projects"
ADDED = "/Users/alice/Notes"
# One the computer couldn't open lately, and one it refuses.
AWAY = "/Users/alice/Backup"
MOVED = "/Users/alice/Old"


class _HasItsComputer(Exception):
    """Ends a turn once it has got that far."""


# Only stops a hung test.
_HANG_SECONDS = 30


@pytest_asyncio.fixture
async def on_her_computer(chat: Chat) -> str:
    """Alice's new chat, on a folder of her computer."""
    session_id = str(uuid4())
    await chat_db.create_chat_session(
        session_id,
        chat.alice,
        organization_id=chat.org_id,
        metadata=ChatSessionMetadata(
            execution_target=LocalExecutionTargetMetadata(
                machine_id="machine-1",
                directory_ref="directory-1",
                allowed_root=FOLDER,
                root_fingerprint="a" * 64,
                root_grant="grant-1",
                revision=1,
            ),
            local_folders=[
                LocalFolderGrant(
                    folder_id=f"f{n}",
                    directory_ref=f"directory-{n}",
                    allowed_root=root,
                    root_fingerprint="b" * 64,
                    root_grant=f"grant-f{n}",
                )
                for n, root in enumerate((ADDED, AWAY, MOVED), 1)
            ],
            last_folder_number=3,
            folder_notice_roots=folders_to_name([ADDED], [AWAY], [MOVED]),
        ),
    )
    return session_id


@pytest_asyncio.fixture
async def with_bob_in_it(chat: Chat, on_her_computer: str) -> str:
    """The same chat, had other people been added to it before."""
    await participants_db.add_chat_participants(
        on_her_computer, chat.alice, chat.alice, [chat.bob]
    )
    return on_her_computer


@pytest.mark.parametrize(
    ("path", "body"),
    [("participants", {}), ("shared-copies", {"history": "none"})],
    ids=["added", "given a copy"],
)
async def test_other_people_cannot_be_added(
    chat: Chat, on_her_computer: str, path: str, body: dict
):
    refused = await _call(
        "POST",
        f"/sessions/{on_her_computer}/{path}",
        chat.alice,
        {"user_ids": [chat.bob], **body},
    )

    assert refused.status_code == 422, refused.text
    assert refused.json()["detail"] == (
        "Chats on someone's computer can't have other people in them yet."
    )
    opened = await _call("GET", f"/sessions/{on_her_computer}", chat.bob)
    assert opened.status_code == 404
    assert await prisma.chatsessionparticipant.count(where={"userId": chat.bob}) == 0
    mine = await _call("GET", f"/sessions/{on_her_computer}", chat.alice)
    assert mine.json()["is_multiplayer"] is False


async def test_only_the_creator_sees_the_folders(chat: Chat, with_bob_in_it: str):
    path = f"/sessions/{with_bob_in_it}"
    hers = await _call("GET", path, chat.alice)
    his = await _call("GET", path, chat.bob)

    assert (hers.status_code, his.status_code) == (200, 200)
    shown_to_her = hers.json()["metadata"]["execution_target"]
    assert shown_to_her["allowed_root"] == FOLDER
    assert [folder["allowed_root"] for folder in shown_to_her["folders"]] == [
        FOLDER,
        ADDED,
        AWAY,
        MOVED,
    ]
    shown_to_him = his.json()["metadata"]["execution_target"]
    assert (shown_to_him["allowed_root"], shown_to_him["folders"]) == ("", [])
    # Nor what was last said of them.
    assert "/Users/alice" not in his.text and "folder_notice" not in his.text


async def test_only_the_creator_adds_and_removes_folders(
    chat: Chat, with_bob_in_it: str, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("FORCE_FLAG_LOCAL_PC_EXECUTOR", "true")
    folders = f"/sessions/{with_bob_in_it}/folders"
    picked = {
        "expected_connection_id": "connection-1",
        "browse_id": "browse-1",
        "directory_ref": "directory-9",
    }

    async def stored() -> list[str]:
        session = await get_chat_session_metadata(with_bob_in_it)
        assert session is not None
        return [folder.allowed_root for folder in session.metadata.local_folders]

    added = await _call("POST", folders, chat.bob, picked)
    removed = await _call("DELETE", f"{folders}/f1", chat.bob)

    assert (added.status_code, removed.status_code) == (404, 404)
    assert "/Users/alice" not in added.text + removed.text
    assert await stored() == [ADDED, AWAY, MOVED]

    hers = await _call("DELETE", f"{folders}/f1", chat.alice)
    assert hers.status_code == 200, hers.text
    assert await stored() == [AWAY, MOVED]
    # Hers gets as far as her computer, which isn't connected here.
    hers = await _call("POST", folders, chat.alice, picked)
    assert (hers.status_code, "isn't connected" in hers.text) == (409, True)


@pytest.mark.parametrize("path", ["stream", "messages/pending"])
async def test_only_the_creator_can_send(chat: Chat, with_bob_in_it: str, path: str):
    sent = await _call(
        "POST", f"/sessions/{with_bob_in_it}/{path}", chat.bob, {"message": "hello"}
    )

    assert (sent.status_code, sent.json()["detail"]) == (409, ANOTHER_PERSONS_COMPUTER)
    shown = await _call("GET", f"/sessions/{with_bob_in_it}", chat.alice)
    assert (shown.json()["messages"], shown.json()["chat_status"]) == ([], "idle")


async def test_only_the_creators_messages_run_on_the_computer(
    chat: Chat, with_bob_in_it: str, monkeypatch: pytest.MonkeyPatch
):
    """Anyone else's message is answered with the reason."""
    monkeypatch.setenv("FORCE_FLAG_LOCAL_PC_EXECUTOR", "true")
    async with _connected(with_bob_in_it, chat.alice) as (manager, computer):
        his, his_went_on = await _turn(with_bob_in_it, chat.bob, manager)
        asked_by_his = computer.outbound.qsize()
        still_open = not computer.closed.is_set()
        _, hers_went_on = await _turn(with_bob_in_it, chat.alice, manager)

    assert [(e.code, e.errorText) for e in his] == [
        ("local_pc_is_the_creators", ANOTHER_PERSONS_COMPUTER)
    ]
    assert (his_went_on, asked_by_his, still_open) == (False, 0, True)
    assert hers_went_on


async def test_someone_elses_message_leaves_the_chat_as_it_was(
    chat: Chat, with_bob_in_it: str
):
    """Its history and its open question are the creator's too."""
    await append_and_save_message(
        with_bob_in_it, ChatMessage(role="user", content="Tidy my notes")
    )
    await append_and_save_message(
        with_bob_in_it, ChatMessage(role="assistant", content="Which ones?")
    )
    await chat_db.set_session_pending_question(
        with_bob_in_it, chat.alice, "Which ones?", datetime.now(UTC)
    )

    async def stored() -> tuple[list[tuple[str, str | None]], str | None]:
        await invalidate_session_cache(with_bob_in_it)
        session = await get_chat_session(with_bob_in_it, chat.alice)
        assert session is not None
        asked = session.metadata.pending_question
        return [(m.role, m.content) for m in session.messages], asked and asked.text

    before = await stored()
    async with asyncio.timeout(_HANG_SECONDS):
        events = [
            event
            async for event in service.stream_chat_completion_sdk(
                session_id=with_bob_in_it, message="All of them", user_id=chat.bob
            )
        ]

    assert before == (
        [("user", "Tidy my notes"), ("assistant", "Which ones?")],
        "Which ones?",
    )
    assert await stored() == before
    assert [e.code for e in events if isinstance(e, StreamError)] == [
        "local_pc_is_the_creators"
    ]


@contextlib.asynccontextmanager
async def _connected(
    session_id: str, user_id: str
) -> AsyncIterator[tuple[ShimConnectionManager, FakeWebSocket]]:
    """*user_id*'s computer, working for this chat."""
    manager = ShimConnectionManager(relay=RedisShimRelay(FakeRedis()))
    computer = FakeWebSocket()
    serving = asyncio.create_task(
        manager.serve_websocket(
            session_id,
            computer,
            ShimHello(
                machine_id="machine-1",
                platform="darwin",
                arch="arm64",
                allowed_root=FOLDER,
                capabilities=["shell", "files"],
                protocol_version="1.0",
            ),
            user_id=user_id,
            client_id="autogpt-local-executor",
        )
    )
    try:
        await manager._relay.wait_for_presence(session_id, timeout=_HANG_SECONDS)
        yield manager, computer
    finally:
        await computer.close()
        await asyncio.wait({serving}, timeout=_HANG_SECONDS)
        serving.cancel()
        await asyncio.gather(serving, return_exceptions=True)


async def _turn(
    session_id: str, sender: str, manager: ShimConnectionManager
) -> tuple[list[StreamError], bool]:
    """The turn that answers *sender*'s message, up to where it has its
    computer: its errors, and whether it got that far."""
    session = await get_chat_session(session_id, sender, participants=True)
    assert session is not None
    turns = scenarios.TestStreamChatCompletionRetryIntegration()
    went_on = MagicMock(side_effect=_HasItsComputer)

    def client(*_args, **_kwargs):
        return turns._make_client_mock(result_message=turns._make_result_message())

    events = []
    with contextlib.ExitStack() as stack:
        stack.enter_context(_patched_turn(client, session))
        stack.enter_context(
            patch.object(service, "get_shim_manager", return_value=manager)
        )
        stack.enter_context(
            patch.object(service, "_detach_turn_local_executor", AsyncMock())
        )
        stack.enter_context(patch.object(service, "approval_mode_supplement", went_on))
        turn = service.stream_chat_completion_sdk(
            session_id=session_id,
            message="hello",
            is_user_message=True,
            user_id=sender,
            session=session,
        )
        with contextlib.suppress(_HasItsComputer):
            async for event in turn:
                events.append(event)
    return [e for e in events if isinstance(e, StreamError)], went_on.called
