import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionUserMessageParam,
)
from openai.types.chat.chat_completion_message_tool_call_param import (
    ChatCompletionMessageToolCallParam,
    Function,
)
from prisma.enums import OwnerType
from prisma.models import ChatMessage as PrismaChatMessage
from prisma.models import Expert
from pytest_mock import MockerFixture

from backend.copilot import db as chat_db
from backend.copilot import model as chat_model
from backend.copilot.constants import COPILOT_ERROR_PREFIX, COPILOT_SYSTEM_PREFIX
from backend.copilot.continuation import KEEP_GOING_NOTE
from backend.copilot.shared_copy import share_as_copy
from backend.copilot.turn_save import TurnSaveTracker
from backend.data.redis_client import get_redis_async
from backend.util.exceptions import DatabaseError, NotFoundError, RedisError

from .db import add_chat_messages_batch
from .model import (
    INTERVIEW_STAGE_CLOSED,
    ONBOARDING_INTERVIEW_KIND,
    ChatDeletedError,
    ChatMessage,
    ChatSession,
    ChatSessionInfo,
    ChatSessionMetadata,
    LocalExecutionTargetMetadata,
    LocalFolderGrant,
    PublicChatSessionMetadata,
    Usage,
    _get_session_from_db,
    _save_session_to_db,
    append_and_save_message,
    create_chat_session,
    delete_chat_session,
    get_chat_session,
    get_or_create_builder_session,
    invalidate_session_cache,
    is_message_duplicate,
    maybe_append_user_message,
    update_session_llm_route,
    upsert_chat_session,
)

messages = [
    ChatMessage(content="Hello, how are you?", role="user"),
    ChatMessage(
        content="I'm fine, thank you!",
        role="assistant",
        tool_calls=[
            {
                "id": "t123",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": '{"city": "New York"}',
                },
            }
        ],
    ),
    ChatMessage(
        content="I'm using the tool to get the weather",
        role="tool",
        tool_call_id="t123",
    ),
]


@asynccontextmanager
async def _acquired_session_lock(*_args, **_kwargs):
    yield True


@asynccontextmanager
async def _allowed_live_access(*_args, **_kwargs):
    yield True


@pytest.mark.asyncio
async def test_final_save_refreshes_after_rows_commit_even_if_cache_fails(
    mocker: MockerFixture,
) -> None:
    session = ChatSession.new(user_id="user-1", dry_run=False)
    events = []

    @asynccontextmanager
    async def acquired_lock(_session_id: str):
        yield True

    session.messages.append(ChatMessage(role="assistant", content="partial"))
    refreshed = asyncio.Event()

    async def write(*args, **kwargs):
        events.append("committed")
        return 1

    async def refresh():
        events.append("refresh")
        refreshed.set()

    async def fail_cache(_session):
        events.append("cache")
        raise RuntimeError("cache failed")

    db = mocker.MagicMock(
        get_next_sequence=mocker.AsyncMock(return_value=1),
        update_chat_session=mocker.AsyncMock(),
        add_chat_messages_batch=mocker.AsyncMock(side_effect=write),
    )
    mocker.patch.object(chat_model, "chat_db", return_value=db)
    mocker.patch.object(chat_model, "_get_session_lock", new=acquired_lock)
    mocker.patch.object(
        chat_model,
        "_get_session_from_cache",
        new=mocker.AsyncMock(return_value=session),
    )
    mocker.patch.object(chat_model, "cache_chat_session", new=fail_cache)
    invalidate = mocker.patch.object(
        chat_model, "invalidate_session_cache", new=mocker.AsyncMock()
    )
    with pytest.raises(RedisError, match="cache failed"):
        await upsert_chat_session(session, on_db_saved=TurnSaveTracker(refresh))
    await asyncio.wait_for(refreshed.wait(), timeout=5)
    assert events[0] == "committed"
    assert sorted(events[1:]) == ["cache", "refresh"]
    # The copy cached before this save must not be read back under the lock.
    invalidate.assert_awaited_once_with(session.session_id)


@pytest.mark.asyncio
async def test_extend_saved_session_reads_the_database_not_the_cache(
    mocker: MockerFixture,
) -> None:
    @asynccontextmanager
    async def acquired_lock(_session_id: str):
        yield True

    stale = ChatSession.new(user_id="user-1", dry_run=False)
    saved = stale.model_copy(deep=True)
    saved.successful_agent_runs = {"graph-1": 1}
    seen: list[ChatSession] = []

    async def extend(session: ChatSession) -> None:
        seen.append(session)
        session.messages.append(ChatMessage(role="assistant", content="stopped"))

    db = mocker.MagicMock(get_next_sequence=mocker.AsyncMock(return_value=0))
    mocker.patch.object(chat_model, "chat_db", return_value=db)
    mocker.patch.object(chat_model, "_get_session_lock", new=acquired_lock)
    from_cache = mocker.patch.object(
        chat_model,
        "_get_session_from_cache",
        new=mocker.AsyncMock(return_value=stale),
    )
    mocker.patch.object(
        chat_model, "_get_session_from_db", new=mocker.AsyncMock(return_value=saved)
    )
    save = mocker.patch.object(
        chat_model, "_save_session_to_db", new=mocker.AsyncMock()
    )
    mocker.patch.object(chat_model, "cache_chat_session", new=mocker.AsyncMock())

    assert await chat_model.extend_saved_session(stale.session_id, extend)

    # A copy cached before the engine's last save must not be written back.
    from_cache.assert_awaited_once_with(stale.session_id)
    assert seen == [saved]
    assert saved.successful_agent_runs == {"graph-1": 1}
    save.assert_awaited_once()
    assert save.await_args is not None
    assert save.await_args.args[0] is saved


@pytest.mark.asyncio
async def test_extend_saved_session_keeps_a_reply_only_the_cache_holds(
    mocker: MockerFixture,
) -> None:
    """A final save whose database write failed still cached its reply, with
    no sequence. The rows added under the lock are saved together with it,
    and the cache is not overwritten without it."""

    @asynccontextmanager
    async def acquired_lock(_session_id: str):
        yield True

    saved = ChatSession.new(user_id="user-1", dry_run=False)
    saved.messages = [ChatMessage(role="user", content="hello", sequence=0)]
    saved.successful_agent_runs = {"graph-1": 1}
    cached = saved.model_copy(deep=True)
    cached.successful_agent_runs = {}
    cached.messages.append(ChatMessage(role="assistant", content="partial"))

    async def extend(session: ChatSession) -> None:
        session.messages.append(ChatMessage(role="assistant", content="stopped"))

    db = mocker.MagicMock(get_next_sequence=mocker.AsyncMock(return_value=1))
    mocker.patch.object(chat_model, "chat_db", return_value=db)
    mocker.patch.object(chat_model, "_get_session_lock", new=acquired_lock)
    mocker.patch.object(
        chat_model, "_get_session_from_cache", new=mocker.AsyncMock(return_value=cached)
    )
    mocker.patch.object(
        chat_model, "_get_session_from_db", new=mocker.AsyncMock(return_value=saved)
    )
    save = mocker.patch.object(
        chat_model, "_save_session_to_db", new=mocker.AsyncMock()
    )
    recache = mocker.patch.object(
        chat_model, "cache_chat_session", new=mocker.AsyncMock()
    )

    assert await chat_model.extend_saved_session(saved.session_id, extend)

    save.assert_awaited_once()
    assert save.await_args is not None
    written = save.await_args.args[0]
    assert [m.content for m in written.messages] == ["hello", "partial", "stopped"]
    # The committed fields stay the database's.
    assert written.successful_agent_runs == {"graph-1": 1}
    recache.assert_awaited_once_with(written)


@pytest.mark.asyncio
async def test_extend_saved_session_takes_no_cached_row_the_database_may_hold(
    mocker: MockerFixture,
) -> None:
    """A save can commit and lose its answer, leaving its cached rows without
    a sequence. Once the database has rows the cached copy does not know,
    taking them would save them twice."""

    @asynccontextmanager
    async def acquired_lock(_session_id: str):
        yield True

    saved = ChatSession.new(user_id="user-1", dry_run=False)
    saved.messages = [
        ChatMessage(role="user", content="hello", sequence=0),
        ChatMessage(role="assistant", content="partial", sequence=1),
    ]
    cached = saved.model_copy(deep=True)
    cached.messages[-1].sequence = None

    async def extend(session: ChatSession) -> None:
        session.messages.append(ChatMessage(role="assistant", content="stopped"))

    db = mocker.MagicMock(get_next_sequence=mocker.AsyncMock(return_value=2))
    mocker.patch.object(chat_model, "chat_db", return_value=db)
    mocker.patch.object(chat_model, "_get_session_lock", new=acquired_lock)
    mocker.patch.object(
        chat_model, "_get_session_from_cache", new=mocker.AsyncMock(return_value=cached)
    )
    mocker.patch.object(
        chat_model, "_get_session_from_db", new=mocker.AsyncMock(return_value=saved)
    )
    save = mocker.patch.object(
        chat_model, "_save_session_to_db", new=mocker.AsyncMock()
    )
    mocker.patch.object(chat_model, "cache_chat_session", new=mocker.AsyncMock())

    assert await chat_model.extend_saved_session(saved.session_id, extend)

    assert save.await_args is not None
    written = save.await_args.args[0]
    assert [m.content for m in written.messages] == ["hello", "partial", "stopped"]


def test_legacy_session_metadata_defaults_to_cloud_execution() -> None:
    metadata = ChatSessionMetadata.model_validate({"dry_run": False})
    assert metadata.execution_target.kind == "cloud"


def test_chat_session_new_preserves_generated_id_and_local_binding() -> None:
    binding = LocalExecutionTargetMetadata(
        machine_id="machine-1",
        directory_ref="directory-1",
        allowed_root="/workspace",
        root_fingerprint="a" * 64,
        root_grant="grant-1",
        revision=1,
    )
    session = ChatSession.new(
        "user-1",
        dry_run=False,
        session_id="generated-session-id",
        execution_target=binding,
    )

    assert session.session_id == "generated-session-id"
    assert session.metadata.execution_target == binding


def test_public_local_session_metadata_redacts_restore_credentials() -> None:
    metadata = ChatSessionMetadata(
        llm_auth_provider="codex",
        llm_credential_id="credential-1",
        origin="interactive",
        delegated_by_expert_id="expert-1",
        delegated_by_session_id="parent-session",
        execution_target=LocalExecutionTargetMetadata(
            machine_id="machine-1",
            directory_ref="directory-1",
            allowed_root="/workspace",
            root_fingerprint="a" * 64,
            root_grant="grant-1",
            revision=2,
        ),
    )

    public = PublicChatSessionMetadata.from_internal(
        metadata, for_creator=True
    ).model_dump()

    assert public["execution_target"] == {
        "kind": "local",
        "machine_id": "machine-1",
        "allowed_root": "/workspace",
        "revision": 2,
        # A chat with one folder lists one.
        "folders": [{"folder_id": "f0", "allowed_root": "/workspace"}],
    }
    assert public["llm_auth_provider"] == "codex"
    assert public["llm_credential_id"] == "credential-1"
    assert public["origin"] == "interactive"
    assert public["delegated_by_expert_id"] == "expert-1"
    assert public["delegated_by_session_id"] == "parent-session"
    serialized = str(public)
    assert "root_grant" not in serialized
    assert "root_fingerprint" not in serialized
    assert "directory_ref" not in serialized


def test_public_metadata_lists_every_folder_and_never_a_grant() -> None:
    metadata = ChatSessionMetadata(
        execution_target=LocalExecutionTargetMetadata(
            machine_id="machine-1",
            directory_ref="directory-1",
            allowed_root="/workspace",
            root_fingerprint="a" * 64,
            root_grant="grant-1",
        ),
        local_folders=[
            LocalFolderGrant(
                folder_id="f1",
                directory_ref="directory-2",
                allowed_root="/other",
                root_fingerprint="b" * 64,
                root_grant="grant-2",
            )
        ],
    )

    public = PublicChatSessionMetadata.from_internal(
        metadata, for_creator=True
    ).model_dump()

    assert public["execution_target"]["folders"] == [
        {"folder_id": "f0", "allowed_root": "/workspace"},
        {"folder_id": "f1", "allowed_root": "/other"},
    ]
    assert "grant" not in str(public)


def test_a_session_saved_before_folders_existed_has_none() -> None:
    assert ChatSessionMetadata().local_folders == []


def test_public_session_metadata_carries_the_interview_stage() -> None:
    metadata = ChatSessionMetadata(
        kind=ONBOARDING_INTERVIEW_KIND,
        onboarding_interview_stage=INTERVIEW_STAGE_CLOSED,
    )

    public = PublicChatSessionMetadata.from_internal(metadata, for_creator=True)

    assert public.kind == ONBOARDING_INTERVIEW_KIND
    assert public.onboarding_interview_stage == INTERVIEW_STAGE_CLOSED


@pytest.mark.asyncio
async def test_update_session_llm_route_propagates_database_failures(
    mocker: MockerFixture,
) -> None:
    @asynccontextmanager
    async def acquired_lock(_session_id: str):
        yield True

    db = mocker.MagicMock()
    db.update_chat_session_llm_route = mocker.AsyncMock(
        side_effect=RuntimeError("database unavailable")
    )
    mocker.patch("backend.copilot.model.chat_db", return_value=db)
    mocker.patch("backend.copilot.model._get_session_lock", new=acquired_lock)

    with pytest.raises(RuntimeError, match="database unavailable"):
        await update_session_llm_route("session-1", "user-1", "platform", None)


@pytest.mark.asyncio
async def test_update_session_llm_route_serializes_database_and_cache(
    mocker: MockerFixture,
) -> None:
    lock_held = False

    @asynccontextmanager
    async def acquired_lock(_session_id: str):
        nonlocal lock_held
        lock_held = True
        try:
            yield True
        finally:
            lock_held = False

    async def update_route(*_args):
        assert lock_held
        return True

    cached = ChatSession.new(user_id="user-1", dry_run=False)
    cached.session_id = "session-1"
    cached.messages.append(ChatMessage(role="assistant", content="keep me"))

    async def cache_session(session: ChatSession):
        assert lock_held
        assert session.messages[-1].content == "keep me"

    db = mocker.MagicMock()
    db.update_chat_session_llm_route = mocker.AsyncMock(side_effect=update_route)
    mocker.patch("backend.copilot.model.chat_db", return_value=db)
    mocker.patch("backend.copilot.model._get_session_lock", new=acquired_lock)
    mocker.patch(
        "backend.copilot.model._get_session_from_cache",
        new=mocker.AsyncMock(return_value=cached),
    )
    write_cache = mocker.patch(
        "backend.copilot.model.cache_chat_session",
        new=mocker.AsyncMock(side_effect=cache_session),
    )

    assert await update_session_llm_route(
        "session-1", "user-1", "codex", "credential-1"
    )
    assert cached.metadata.llm_auth_provider == "codex"
    assert cached.metadata.llm_credential_id == "credential-1"
    write_cache.assert_awaited_once_with(cached)
    assert not lock_held


@pytest.mark.asyncio
async def test_update_session_llm_route_fails_before_writing_without_lock(
    mocker: MockerFixture,
) -> None:
    @asynccontextmanager
    async def unavailable_lock(_session_id: str):
        yield False

    db = mocker.MagicMock()
    db.update_chat_session_llm_route = mocker.AsyncMock(return_value=True)
    mocker.patch("backend.copilot.model.chat_db", return_value=db)
    mocker.patch("backend.copilot.model._get_session_lock", new=unavailable_lock)

    with pytest.raises(RedisError, match="Could not serialize route update"):
        await update_session_llm_route("session-1", "user-1", "codex", "credential-1")
    db.update_chat_session_llm_route.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_chatsession_serialization_deserialization():
    s = ChatSession.new(user_id="abc123", dry_run=False)
    s.messages = [message.model_copy() for message in messages]
    s.usage = [Usage(prompt_tokens=100, completion_tokens=200, total_tokens=300)]
    serialized = s.model_dump_json()
    s2 = ChatSession.model_validate_json(serialized)
    assert s2.model_dump() == s.model_dump()


@pytest.mark.asyncio(loop_scope="session")
async def test_chatsession_redis_storage(setup_test_user, test_user_id):

    s = ChatSession.new(user_id=test_user_id, dry_run=False)
    s.messages = [message.model_copy() for message in messages]

    s = await upsert_chat_session(s)

    s2 = await get_chat_session(
        session_id=s.session_id,
        user_id=s.user_id,
    )

    assert s2 == s


@pytest.mark.asyncio(loop_scope="session")
async def test_upsert_preserves_pinned_set_concurrently(setup_test_user, test_user_id):
    """A pin written out-of-band (update_session_pinned) must survive a later
    upsert that carries a stale in-memory is_pinned=False (e.g. end-of-stream
    save), mirroring how the cached title is preserved."""
    from .model import update_session_pinned

    s = ChatSession.new(user_id=test_user_id, dry_run=False)
    s.messages = [message.model_copy() for message in messages]
    s = await upsert_chat_session(s)

    # Pin out-of-band (writes both DB and cache), as the PATCH route does.
    assert await update_session_pinned(s.session_id, test_user_id, True) is True

    # End-of-stream upsert with a stale in-memory copy that never saw the pin.
    s.is_pinned = False
    await upsert_chat_session(s)

    reloaded = await get_chat_session(s.session_id, test_user_id)
    assert reloaded is not None
    assert reloaded.is_pinned is True


@pytest.mark.asyncio(loop_scope="session")
async def test_upsert_keeps_an_approval_mode_changed_mid_turn(
    setup_test_user, test_user_id
):
    """A turn that started under one mode must not put it back in the cache
    after the user switched mode while it ran."""
    from .model import update_session_autopilot_mode

    s = ChatSession.new(user_id=test_user_id, dry_run=False)
    s.messages = [message.model_copy() for message in messages]
    s = await upsert_chat_session(s)
    s.metadata.autopilot_mode = "unsupervised"

    assert await update_session_autopilot_mode(s.session_id, test_user_id, "ask_first")
    await upsert_chat_session(s)

    reloaded = await get_chat_session(s.session_id, test_user_id)
    assert reloaded is not None
    assert reloaded.metadata.autopilot_mode == "ask_first"
    await invalidate_session_cache(s.session_id)
    from_db = await get_chat_session(s.session_id, test_user_id)
    assert from_db is not None
    assert from_db.metadata.autopilot_mode == "ask_first"


@pytest.mark.asyncio(loop_scope="session")
async def test_a_folder_removed_mid_turn_stays_removed_when_the_turn_ends(
    setup_test_user, test_user_id
):
    s = ChatSession.new(
        test_user_id,
        dry_run=False,
        execution_target=_local_pc_chat().metadata.execution_target,
    )
    s.messages = [message.model_copy() for message in messages]
    s = await upsert_chat_session(s)
    change = chat_model.update_session_local_folders
    assert await change(s.session_id, test_user_id, lambda _: [_folder("f1")])
    turn = await get_chat_session(s.session_id, test_user_id)
    assert turn is not None
    assert [f.folder_id for f in turn.metadata.local_folders] == ["f1"]

    assert await change(s.session_id, test_user_id, lambda _: []) == []
    await upsert_chat_session(turn)

    cached = await get_chat_session(s.session_id, test_user_id)
    await invalidate_session_cache(s.session_id)
    stored = await get_chat_session(s.session_id, test_user_id)
    for chat in (cached, stored):
        assert chat is not None
        assert chat.metadata.local_folders == []


@pytest.mark.asyncio(loop_scope="session")
async def test_a_mode_whose_cache_write_failed_is_not_undone_by_a_stale_turn(
    setup_test_user, test_user_id
):
    from unittest.mock import AsyncMock, patch

    from .model import update_session_autopilot_mode

    s = ChatSession.new(user_id=test_user_id, dry_run=False)
    s.messages = [message.model_copy() for message in messages]
    s = await upsert_chat_session(s)
    s.metadata.autopilot_mode = "unsupervised"

    with patch(
        "backend.copilot.model.cache_chat_session",
        AsyncMock(side_effect=RuntimeError("redis down")),
    ):
        assert await update_session_autopilot_mode(
            s.session_id, test_user_id, "ask_first"
        )
    await upsert_chat_session(s)

    reloaded = await get_chat_session(s.session_id, test_user_id)
    assert reloaded is not None
    assert reloaded.metadata.autopilot_mode == "ask_first"


@pytest.mark.asyncio(loop_scope="session")
async def test_an_unreadable_stored_mode_leaves_the_cache_empty(
    setup_test_user, test_user_id
):
    from unittest.mock import AsyncMock, patch

    from backend.copilot import db as chat_db_module

    from .model import _get_session_from_cache

    s = ChatSession.new(user_id=test_user_id, dry_run=False)
    s.messages = [message.model_copy() for message in messages]
    s = await upsert_chat_session(s)
    await invalidate_session_cache(s.session_id)

    with patch.object(
        chat_db_module,
        "get_chat_session_metadata",
        AsyncMock(side_effect=RuntimeError("db down")),
    ):
        await upsert_chat_session(s)

    assert await _get_session_from_cache(s.session_id) is None


@pytest.mark.asyncio(loop_scope="session")
async def test_chatsession_redis_storage_user_id_mismatch(
    setup_test_user, test_user_id
):

    s = ChatSession.new(user_id=test_user_id, dry_run=False)
    s.messages = [message.model_copy() for message in messages]
    s = await upsert_chat_session(s)

    s2 = await get_chat_session(s.session_id, "different_user_id")

    assert s2 is None


@pytest.mark.asyncio(loop_scope="session")
async def test_chatsession_db_storage(setup_test_user, test_user_id):
    """Test that messages are correctly saved to and loaded from DB (not cache)."""
    from backend.data.redis_client import get_redis_async

    # Create session with messages including assistant message
    s = ChatSession.new(user_id=test_user_id, dry_run=False)
    # Contains user, assistant, and tool messages
    s.messages = [message.model_copy() for message in messages]
    assert s.session_id is not None, "Session id is not set"
    # Upsert to save to both cache and DB
    s = await upsert_chat_session(s)

    # Clear the Redis cache to force DB load
    redis_key = f"chat:session:{s.session_id}"
    async_redis = await get_redis_async()
    await async_redis.delete(redis_key)

    # Load from DB (cache was cleared)
    s2 = await get_chat_session(
        session_id=s.session_id,
        user_id=s.user_id,
    )

    assert s2 is not None, "Session not found after loading from DB"
    assert len(s2.messages) == len(
        s.messages
    ), f"Message count mismatch: expected {len(s.messages)}, got {len(s2.messages)}"

    # Verify all roles are present
    roles = [m.role for m in s2.messages]
    assert "user" in roles, f"User message missing. Roles found: {roles}"
    assert "assistant" in roles, f"Assistant message missing. Roles found: {roles}"
    assert "tool" in roles, f"Tool message missing. Roles found: {roles}"

    # Verify message content
    for orig, loaded in zip(s.messages, s2.messages):
        assert orig.role == loaded.role, f"Role mismatch: {orig.role} != {loaded.role}"
        assert (
            orig.content == loaded.content
        ), f"Content mismatch for {orig.role}: {orig.content} != {loaded.content}"
        if orig.tool_calls:
            assert (
                loaded.tool_calls is not None
            ), f"Tool calls missing for {orig.role} message"
            assert len(orig.tool_calls) == len(loaded.tool_calls)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_chats_messages_sent_one_at_a_time_are_all_saved(
    setup_test_user, test_user_id
):
    """The first message and every follow-up reach the database, in order."""
    session = await create_chat_session(test_user_id, dry_run=False)
    sent = [("user", "first"), ("assistant", "reply"), ("user", "second")]
    for role, content in sent:
        appended = await append_and_save_message(
            session.session_id, ChatMessage(role=role, content=content)
        )
        assert appended is not None

    saved = await _get_session_from_db(session.session_id)

    assert saved is not None
    assert [(m.role, m.content, m.sequence) for m in saved.messages] == [
        (role, content, sequence) for sequence, (role, content) in enumerate(sent)
    ]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_chat_deleted_while_its_reply_stops_stays_deleted(
    setup_test_user, test_user_id
):
    """The delete can go ahead once a slow Stop is reported as done, before the
    reply's final save."""
    session = await create_chat_session(test_user_id, dry_run=False)
    chat_id = session.session_id
    await append_and_save_message(chat_id, ChatMessage(role="user", content="first"))
    reply = await get_chat_session(chat_id)
    assert reply is not None
    assert await delete_chat_session(chat_id, test_user_id)

    reply.messages.append(ChatMessage(role="assistant", content="partial"))
    await upsert_chat_session(reply)
    # A turn that asks for a new scope has no chat to run in.
    with pytest.raises(ChatDeletedError):
        await upsert_chat_session(reply, persist_tenancy=True)

    assert await get_chat_session(chat_id) is None
    assert await _get_session_from_db(chat_id) is None


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("failing", ["create_chat_session", "add_chat_messages_batch"])
async def test_a_new_chat_whose_first_save_failed_is_saved_by_the_next(
    failing, setup_test_user, test_user_id, mocker: MockerFixture
):
    """Before its row was made, or between that and its messages."""
    chat = ChatSession.new(test_user_id, dry_run=False)
    chat.messages = [ChatMessage(role="user", content="first")]
    broken = mocker.patch.object(chat_db, failing, side_effect=RuntimeError("down"))
    with pytest.raises(DatabaseError):
        await upsert_chat_session(chat)
    mocker.stop(broken)

    await upsert_chat_session(chat)

    assert await _saved_contents(chat.session_id) == ["first"]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_copied_chat_takes_replies_after_its_source_is_deleted(
    setup_test_user, test_user_id
):
    source = await create_chat_session(test_user_id, dry_run=False)
    await append_and_save_message(
        source.session_id, ChatMessage(role="user", content="first")
    )
    stored = await chat_db.get_chat_session_metadata(source.session_id)
    assert stored is not None
    copy_id = await share_as_copy(stored, test_user_id, [], "all", None)
    assert await delete_chat_session(source.session_id, test_user_id)

    copy = await get_chat_session(copy_id)
    assert copy is not None
    copy.messages.append(ChatMessage(role="assistant", content="reply"))
    await upsert_chat_session(copy)

    assert await _saved_contents(copy_id) == ["first", "reply"]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_reply_is_not_dropped_when_its_chat_is_only_hard_to_see(
    setup_test_user, test_user_id, mocker: MockerFixture
):
    """A save finds none of the chat's messages. A failed lookup of the chat is
    an error, not a deleted chat."""
    session = await create_chat_session(test_user_id, dry_run=False)
    chat_id = session.session_id
    await append_and_save_message(chat_id, ChatMessage(role="user", content="first"))
    reply = await get_chat_session(chat_id)
    assert reply is not None
    reply.messages.append(ChatMessage(role="assistant", content="reply"))
    await PrismaChatMessage.prisma().delete_many(where={"sessionId": chat_id})

    broken = mocker.patch.object(
        chat_db, "get_chat_session_metadata", side_effect=RuntimeError("down")
    )
    with pytest.raises(DatabaseError):
        await upsert_chat_session(reply)
    mocker.stop(broken)

    await upsert_chat_session(reply)

    assert await _saved_contents(chat_id) == ["first", "reply"]


async def _saved_contents(session_id: str) -> list[str | None]:
    saved = await _get_session_from_db(session_id)
    assert saved is not None
    return [message.content for message in saved.messages]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_follow_up_after_a_save_its_session_missed_lands_after_it(
    setup_test_user, test_user_id
):
    """Another writer saves a reply straight to the database, so the cached
    session the next send reads is one message behind. Its sequence collides
    with the reply, and the insert lands after it instead."""
    session = await create_chat_session(test_user_id, dry_run=False)
    await append_and_save_message(
        session.session_id, ChatMessage(role="user", content="first")
    )
    await add_chat_messages_batch(
        session.session_id,
        [{"role": "assistant", "content": "reply"}],
        start_sequence=1,
    )

    appended = await append_and_save_message(
        session.session_id, ChatMessage(role="user", content="second")
    )

    assert appended is not None
    saved = await _get_session_from_db(session.session_id)
    assert saved is not None
    assert [(m.role, m.content, m.sequence) for m in saved.messages] == [
        ("user", "first", 0),
        ("assistant", "reply", 1),
        ("user", "second", 2),
    ]


@pytest.mark.asyncio(loop_scope="session")
async def test_expert_session_scope_round_trips_through_cache_and_db(
    setup_test_user, test_user_id
):
    """An expert scope must survive both Redis resume and a DB-only reload."""
    expert = await Expert.prisma().create(
        data={
            "ownerUserId": test_user_id,
            "name": "Memory Isolation Expert",
            "role": "assistant",
            "identity": "Keep this expert's memory private.",
        }
    )
    session = ChatSession.new(
        user_id=test_user_id,
        dry_run=False,
        expert_id=expert.id,
    )
    session.messages = [ChatMessage(role="user", content="Remember this privately")]

    saved = await upsert_chat_session(session)

    cached = await get_chat_session(saved.session_id, test_user_id)
    assert cached is not None
    assert cached.expert_id == expert.id

    redis = await get_redis_async()
    await redis.delete(f"chat:session:{saved.session_id}")

    loaded = await get_chat_session(saved.session_id, test_user_id)
    assert loaded is not None
    assert loaded.expert_id == expert.id


# --------------------------------------------------------------------------- #
#  _merge_consecutive_assistant_messages                                       #
# --------------------------------------------------------------------------- #

_tc = ChatCompletionMessageToolCallParam(
    id="tc1", type="function", function=Function(name="do_stuff", arguments="{}")
)
_tc2 = ChatCompletionMessageToolCallParam(
    id="tc2", type="function", function=Function(name="other", arguments="{}")
)


def test_merge_noop_when_no_consecutive_assistants():
    """Messages without consecutive assistants are returned unchanged."""
    msgs = [
        ChatCompletionUserMessageParam(role="user", content="hi"),
        ChatCompletionAssistantMessageParam(role="assistant", content="hello"),
        ChatCompletionUserMessageParam(role="user", content="bye"),
    ]
    merged = ChatSession._merge_consecutive_assistant_messages(msgs)
    assert len(merged) == 3
    assert [m["role"] for m in merged] == ["user", "assistant", "user"]


def test_merge_splits_text_and_tool_calls():
    """The exact bug scenario: text-only assistant followed by tool_calls-only assistant."""
    msgs = [
        ChatCompletionUserMessageParam(role="user", content="build agent"),
        ChatCompletionAssistantMessageParam(
            role="assistant", content="Let me build that"
        ),
        ChatCompletionAssistantMessageParam(
            role="assistant", content="", tool_calls=[_tc]
        ),
        ChatCompletionToolMessageParam(role="tool", content="ok", tool_call_id="tc1"),
    ]
    merged = ChatSession._merge_consecutive_assistant_messages(msgs)

    assert len(merged) == 3
    assert merged[0]["role"] == "user"
    assert merged[2]["role"] == "tool"
    a = cast(ChatCompletionAssistantMessageParam, merged[1])
    assert a["role"] == "assistant"
    assert a.get("content") == "Let me build that"
    assert a.get("tool_calls") == [_tc]


def test_merge_combines_tool_calls_from_both():
    """Both consecutive assistants have tool_calls — they get merged."""
    msgs: list[ChatCompletionAssistantMessageParam] = [
        ChatCompletionAssistantMessageParam(
            role="assistant", content="text", tool_calls=[_tc]
        ),
        ChatCompletionAssistantMessageParam(
            role="assistant", content="", tool_calls=[_tc2]
        ),
    ]
    merged = ChatSession._merge_consecutive_assistant_messages(msgs)  # type: ignore[arg-type]

    assert len(merged) == 1
    a = cast(ChatCompletionAssistantMessageParam, merged[0])
    assert a.get("tool_calls") == [_tc, _tc2]
    assert a.get("content") == "text"


def test_merge_three_consecutive_assistants():
    """Three consecutive assistants collapse into one."""
    msgs: list[ChatCompletionAssistantMessageParam] = [
        ChatCompletionAssistantMessageParam(role="assistant", content="a"),
        ChatCompletionAssistantMessageParam(role="assistant", content="b"),
        ChatCompletionAssistantMessageParam(
            role="assistant", content="", tool_calls=[_tc]
        ),
    ]
    merged = ChatSession._merge_consecutive_assistant_messages(msgs)  # type: ignore[arg-type]

    assert len(merged) == 1
    a = cast(ChatCompletionAssistantMessageParam, merged[0])
    assert a.get("content") == "a\nb"
    assert a.get("tool_calls") == [_tc]


def test_merge_empty_and_single_message():
    """Edge cases: empty list and single message."""
    assert ChatSession._merge_consecutive_assistant_messages([]) == []

    single: list[ChatCompletionMessageParam] = [
        ChatCompletionUserMessageParam(role="user", content="hi")
    ]
    assert ChatSession._merge_consecutive_assistant_messages(single) == single


# --------------------------------------------------------------------------- #
#  add_tool_call_to_current_turn                                               #
# --------------------------------------------------------------------------- #

_raw_tc = {
    "id": "tc1",
    "type": "function",
    "function": {"name": "f", "arguments": "{}"},
}
_raw_tc2 = {
    "id": "tc2",
    "type": "function",
    "function": {"name": "g", "arguments": "{}"},
}


def test_add_tool_call_appends_to_existing_assistant():
    """When the last assistant is from the current turn, tool_call is added to it."""
    session = ChatSession.new(user_id="u", dry_run=False)
    session.messages = [
        ChatMessage(role="user", content="hi"),
        ChatMessage(role="assistant", content="working on it"),
    ]
    session.add_tool_call_to_current_turn(_raw_tc)

    assert len(session.messages) == 2  # no new message created
    assert session.messages[1].tool_calls == [_raw_tc]


def test_add_tool_call_creates_assistant_when_none_exists():
    """When there's no current-turn assistant, a new one is created."""
    session = ChatSession.new(user_id="u", dry_run=False)
    session.messages = [
        ChatMessage(role="user", content="hi"),
    ]
    session.add_tool_call_to_current_turn(_raw_tc)

    assert len(session.messages) == 2
    assert session.messages[1].role == "assistant"
    assert session.messages[1].tool_calls == [_raw_tc]


def test_add_tool_call_does_not_cross_user_boundary():
    """A user message acts as a boundary — previous assistant is not modified."""
    session = ChatSession.new(user_id="u", dry_run=False)
    session.messages = [
        ChatMessage(role="assistant", content="old turn"),
        ChatMessage(role="user", content="new message"),
    ]
    session.add_tool_call_to_current_turn(_raw_tc)

    assert len(session.messages) == 3  # new assistant was created
    assert session.messages[0].tool_calls is None  # old assistant untouched
    assert session.messages[2].role == "assistant"
    assert session.messages[2].tool_calls == [_raw_tc]


def test_add_tool_call_multiple_times():
    """Multiple long-running tool calls accumulate on the same assistant."""
    session = ChatSession.new(user_id="u", dry_run=False)
    session.messages = [
        ChatMessage(role="user", content="hi"),
        ChatMessage(role="assistant", content="doing stuff"),
    ]
    session.add_tool_call_to_current_turn(_raw_tc)
    # Simulate a pending tool result in between (like _yield_tool_call does)
    session.messages.append(
        ChatMessage(role="tool", content="pending", tool_call_id="tc1")
    )
    session.add_tool_call_to_current_turn(_raw_tc2)

    assert len(session.messages) == 3  # user, assistant, tool — no extra assistant
    assert session.messages[1].tool_calls == [_raw_tc, _raw_tc2]


def test_to_openai_messages_merges_split_assistants():
    """End-to-end: session with split assistants produces valid OpenAI messages."""
    session = ChatSession.new(user_id="u", dry_run=False)
    session.messages = [
        ChatMessage(role="user", content="build agent"),
        ChatMessage(role="assistant", content="Let me build that"),
        ChatMessage(
            role="assistant",
            content="",
            tool_calls=[
                {
                    "id": "tc1",
                    "type": "function",
                    "function": {"name": "create_agent", "arguments": "{}"},
                }
            ],
        ),
        ChatMessage(role="tool", content="done", tool_call_id="tc1"),
        ChatMessage(role="assistant", content="Saved!"),
        ChatMessage(role="user", content="show me an example run"),
    ]
    openai_msgs = session.to_openai_messages()

    # The two consecutive assistants at index 1,2 should be merged
    roles = [m["role"] for m in openai_msgs]
    assert roles == ["user", "assistant", "tool", "assistant", "user"]

    # The merged assistant should have both content and tool_calls
    merged = cast(ChatCompletionAssistantMessageParam, openai_msgs[1])
    assert merged.get("content") == "Let me build that"
    tc_list = merged.get("tool_calls")
    assert tc_list is not None and len(list(tc_list)) == 1
    assert list(tc_list)[0]["id"] == "tc1"


# --------------------------------------------------------------------------- #
#  Concurrent save collision detection                                        #
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio(loop_scope="session")
async def test_concurrent_saves_collision_detection(setup_test_user, test_user_id):
    """Test that concurrent saves from streaming loop and callback handle collisions correctly.

    Simulates the race condition where:
    1. Streaming loop starts with saved_msg_count=5
    2. Long-running callback appends message #5 and saves
    3. Streaming loop tries to save with stale count=5

    The collision detection should handle this gracefully.
    """
    import asyncio

    # Create a session with initial messages
    session = ChatSession.new(user_id=test_user_id, dry_run=False)
    for i in range(3):
        session.messages.append(
            ChatMessage(
                role="user" if i % 2 == 0 else "assistant", content=f"Message {i}"
            )
        )

    # Save initial messages
    session = await upsert_chat_session(session)

    # Simulate streaming loop and callback saving concurrently
    async def streaming_loop_save():
        """Simulates streaming loop saving messages."""
        # Add 2 messages
        session.messages.append(ChatMessage(role="user", content="Streaming message 1"))
        session.messages.append(
            ChatMessage(role="assistant", content="Streaming message 2")
        )

        # Wait a bit to let callback potentially save first
        await asyncio.sleep(0.01)

        # Save (will query DB for existing count)
        return await upsert_chat_session(session)

    async def callback_save():
        """Simulates long-running callback saving a message."""
        # Add 1 message
        session.messages.append(
            ChatMessage(role="tool", content="Callback result", tool_call_id="tc1")
        )

        # Save immediately (will query DB for existing count)
        return await upsert_chat_session(session)

    # Run both saves concurrently - one will hit collision detection
    results = await asyncio.gather(streaming_loop_save(), callback_save())

    # Both should succeed
    assert all(r is not None for r in results)

    # Reload session from DB to verify
    from backend.data.redis_client import get_redis_async

    redis_key = f"chat:session:{session.session_id}"
    async_redis = await get_redis_async()
    await async_redis.delete(redis_key)  # Clear cache to force DB load

    loaded_session = await get_chat_session(session.session_id, test_user_id)
    assert loaded_session is not None

    # Should have all 6 messages (3 initial + 2 streaming + 1 callback)
    assert len(loaded_session.messages) == 6

    # Verify no duplicate sequences
    sequences = []
    for i, msg in enumerate(loaded_session.messages):
        # Messages should have sequential sequence numbers starting from 0
        sequences.append(i)

    # All sequences should be unique and sequential
    assert sequences == list(range(6))

    # Verify message content is preserved
    contents = [m.content for m in loaded_session.messages]
    assert "Message 0" in contents
    assert "Message 1" in contents
    assert "Message 2" in contents
    assert "Streaming message 1" in contents
    assert "Streaming message 2" in contents
    assert "Callback result" in contents


# --------------------------------------------------------------------------- #
#  is_message_duplicate                                                        #
# --------------------------------------------------------------------------- #


def test_duplicate_detected_in_trailing_same_role():
    """Duplicate user message at the tail is detected."""
    msgs = [
        ChatMessage(role="user", content="hello"),
        ChatMessage(role="assistant", content="hi there"),
        ChatMessage(role="user", content="yes"),
    ]
    assert is_message_duplicate(msgs, "user", "yes") is True


def test_duplicate_not_detected_across_turns():
    """Same text in a previous turn (separated by assistant) is NOT a duplicate."""
    msgs = [
        ChatMessage(role="user", content="yes"),
        ChatMessage(role="assistant", content="ok"),
    ]
    assert is_message_duplicate(msgs, "user", "yes") is False


def test_no_duplicate_on_empty_messages():
    """Empty message list never reports a duplicate."""
    assert is_message_duplicate([], "user", "hello") is False


def test_no_duplicate_when_content_differs():
    """Different content in the trailing same-role block is not a duplicate."""
    msgs = [
        ChatMessage(role="assistant", content="response"),
        ChatMessage(role="user", content="first message"),
    ]
    assert is_message_duplicate(msgs, "user", "second message") is False


def test_duplicate_with_multiple_trailing_same_role():
    """Detects duplicate among multiple consecutive same-role messages."""
    msgs = [
        ChatMessage(role="assistant", content="response"),
        ChatMessage(role="user", content="msg1"),
        ChatMessage(role="user", content="msg2"),
    ]
    assert is_message_duplicate(msgs, "user", "msg1") is True
    assert is_message_duplicate(msgs, "user", "msg2") is True
    assert is_message_duplicate(msgs, "user", "msg3") is False


def test_duplicate_check_for_assistant_role():
    """Works correctly when checking assistant role too."""
    msgs = [
        ChatMessage(role="user", content="hi"),
        ChatMessage(role="assistant", content="hello"),
        ChatMessage(role="assistant", content="how can I help?"),
    ]
    assert is_message_duplicate(msgs, "assistant", "hello") is True
    assert is_message_duplicate(msgs, "assistant", "new response") is False


def test_no_false_positive_when_content_is_none():
    """Messages with content=None in the trailing block do not match."""
    msgs = [
        ChatMessage(role="user", content=None),
        ChatMessage(role="user", content="hello"),
    ]
    assert is_message_duplicate(msgs, "user", "hello") is True
    # None-content message should not match any string
    msgs2 = [
        ChatMessage(role="user", content=None),
    ]
    assert is_message_duplicate(msgs2, "user", "hello") is False


def test_all_same_role_messages():
    """When all messages share the same role, the entire list is scanned."""
    msgs = [
        ChatMessage(role="user", content="first"),
        ChatMessage(role="user", content="second"),
        ChatMessage(role="user", content="third"),
    ]
    assert is_message_duplicate(msgs, "user", "first") is True
    assert is_message_duplicate(msgs, "user", "new") is False


def test_chatmessage_id_field_round_trips():
    """``ChatMessage.id`` round-trips through ``model_dump``/``model_validate``
    so the route layer can serialise it to the DB INSERT and the cache can
    rebuild the in-memory list with stable PKs."""
    msg = ChatMessage(
        id="00000000-0000-4000-8000-000000000001", role="user", content="hi"
    )
    dumped = msg.model_dump()
    assert dumped["id"] == "00000000-0000-4000-8000-000000000001"
    rebuilt = ChatMessage.model_validate(dumped)
    assert rebuilt.id == msg.id


def test_chatmessage_id_defaults_to_none():
    """Old code paths that don't set id stay null so Prisma's
    ``@default(uuid())`` generator fires server-side as before."""
    msg = ChatMessage(role="assistant", content="hi")
    assert msg.id is None


# --------------------------------------------------------------------------- #
#  maybe_append_user_message                                                   #
# --------------------------------------------------------------------------- #


def test_maybe_append_user_message_appends_new():
    """A new user message is appended and returns True."""
    session = ChatSession.new(user_id="u", dry_run=False)
    session.messages = [
        ChatMessage(role="assistant", content="hello"),
    ]
    result = maybe_append_user_message(session, "new msg", is_user_message=True)
    assert result is True
    assert len(session.messages) == 2
    assert session.messages[-1].role == "user"
    assert session.messages[-1].content == "new msg"


def test_maybe_append_user_message_skips_duplicate():
    """A duplicate user message is skipped and returns False."""
    session = ChatSession.new(user_id="u", dry_run=False)
    session.messages = [
        ChatMessage(role="assistant", content="hello"),
        ChatMessage(role="user", content="dup"),
    ]
    result = maybe_append_user_message(session, "dup", is_user_message=True)
    assert result is False
    assert len(session.messages) == 2


def test_maybe_append_user_message_never_stores_a_hidden_row_twice():
    """A kickoff dispatched again after its turn failed: the error row that
    turn wrote ends the pending turn, but the hidden kickoff is already
    stored, its text since prefixed with the first turn's context, so no
    second copy is added."""
    hidden = {"hidden": True, "kind": "onboarding_interview_kickoff"}
    session = ChatSession.new(user_id="u", dry_run=False)
    session.messages = [
        ChatMessage(
            role="user",
            content="<session_context>\nNew chat.\n</session_context>\n\n"
            "Start the interview.",
            metadata=hidden,
        ),
        ChatMessage(role="assistant", content=f"{COPILOT_ERROR_PREFIX} Key refused."),
    ]

    assert (
        maybe_append_user_message(session, "Start the interview.", True, hidden)
        is False
    )
    assert len(session.messages) == 2


def test_maybe_append_user_message_takes_a_message_sent_again_after_a_failed_turn():
    """The person's own message sent again once a turn failed is a new turn."""
    session = ChatSession.new(user_id="u", dry_run=False)
    session.messages = [
        ChatMessage(role="user", content="hello"),
        ChatMessage(role="assistant", content=f"{COPILOT_ERROR_PREFIX} Key refused."),
    ]

    assert maybe_append_user_message(session, "hello", is_user_message=True) is True
    assert [m.content for m in session.messages][-1] == "hello"


def test_maybe_append_user_message_none_message():
    """None/empty message returns False without appending."""
    session = ChatSession.new(user_id="u", dry_run=False)
    assert maybe_append_user_message(session, None, is_user_message=True) is False
    assert maybe_append_user_message(session, "", is_user_message=True) is False
    assert len(session.messages) == 0


def test_maybe_append_assistant_message():
    """Works for assistant role when is_user_message=False."""
    session = ChatSession.new(user_id="u", dry_run=False)
    session.messages = [
        ChatMessage(role="user", content="hi"),
    ]
    result = maybe_append_user_message(session, "response", is_user_message=False)
    assert result is True
    assert session.messages[-1].role == "assistant"
    assert session.messages[-1].content == "response"


def test_maybe_append_assistant_skips_duplicate():
    """Duplicate assistant message is skipped."""
    session = ChatSession.new(user_id="u", dry_run=False)
    session.messages = [
        ChatMessage(role="user", content="hi"),
        ChatMessage(role="assistant", content="dup"),
    ]
    result = maybe_append_user_message(session, "dup", is_user_message=False)
    assert result is False
    assert len(session.messages) == 2


# --------------------------------------------------------------------------- #
#  append_and_save_message                                                     #
# --------------------------------------------------------------------------- #


def _make_session_with_messages(*msgs: ChatMessage) -> ChatSession:
    s = ChatSession.new(user_id="u1", dry_run=False)
    s.messages = list(msgs)
    return s


@pytest.mark.asyncio(loop_scope="session")
async def test_append_and_save_message_returns_none_for_duplicate(
    mocker: MockerFixture,
) -> None:
    """append_and_save_message returns None when the trailing message is a duplicate."""

    session = _make_session_with_messages(
        ChatMessage(role="user", content="hello"),
    )
    mock_redis_lock = mocker.AsyncMock()
    mock_redis_lock.acquire = mocker.AsyncMock(return_value=True)
    mock_redis_lock.release = mocker.AsyncMock()
    mock_redis_client = mocker.MagicMock()
    mock_redis_client.lock = mocker.MagicMock(return_value=mock_redis_lock)
    mocker.patch(
        "backend.copilot.model.get_redis_async",
        new_callable=mocker.AsyncMock,
        return_value=mock_redis_client,
    )
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=session,
    )

    result = await append_and_save_message(
        session.session_id, ChatMessage(role="user", content="hello")
    )
    assert result is None


_PAUSE = f"{COPILOT_SYSTEM_PREFIX} Paused: checking in after a long run."

# Keep going was pressed once already, and that continuation wrote only
# assistant rows, or nothing at all: the earlier note is still in the chat's
# trailing assistant run.
_KEPT_GOING_ONCE = pytest.mark.parametrize(
    "rows_after_the_note",
    [
        pytest.param(["Two of three sections done.", _PAUSE], id="assistant-rows"),
        pytest.param([], id="nothing"),
    ],
)


def _kept_going_once(rows_after_the_note: list[str]) -> ChatSession:
    return _make_session_with_messages(
        ChatMessage(role="user", content="Build the report"),
        ChatMessage(role="assistant", content=_PAUSE),
        ChatMessage(role="assistant", content=KEEP_GOING_NOTE),
        *(ChatMessage(role="assistant", content=row) for row in rows_after_the_note),
    )


def _mock_session_store(mocker: MockerFixture, session: ChatSession) -> None:
    """The lock is taken, the session comes from cache, and writes succeed."""
    lock = mocker.AsyncMock()
    lock.acquire = mocker.AsyncMock(return_value=True)
    lock.release = mocker.AsyncMock()
    redis = mocker.MagicMock()
    redis.lock = mocker.MagicMock(return_value=lock)
    mocker.patch(
        "backend.copilot.model.get_redis_async",
        new_callable=mocker.AsyncMock,
        return_value=redis,
    )
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=session,
    )
    mocker.patch(
        "backend.copilot.model._save_session_to_db", new_callable=mocker.AsyncMock
    )
    mocker.patch(
        "backend.copilot.model.chat_db",
        return_value=mocker.MagicMock(
            get_next_sequence=mocker.AsyncMock(return_value=len(session.messages))
        ),
    )
    mocker.patch(
        "backend.copilot.model.cache_chat_session", new_callable=mocker.AsyncMock
    )


@pytest.mark.asyncio(loop_scope="session")
@_KEPT_GOING_ONCE
async def test_append_and_save_message_collapses_a_repeated_note_by_default(
    mocker: MockerFixture, rows_after_the_note: list[str]
) -> None:
    session = _kept_going_once(rows_after_the_note)
    _mock_session_store(mocker, session)

    result = await append_and_save_message(
        session.session_id, ChatMessage(role="assistant", content=KEEP_GOING_NOTE)
    )

    assert result is None


@pytest.mark.asyncio(loop_scope="session")
@_KEPT_GOING_ONCE
async def test_append_and_save_message_saves_a_repeated_note_with_content_dedupe_off(
    mocker: MockerFixture, rows_after_the_note: list[str]
) -> None:
    session = _kept_going_once(rows_after_the_note)
    _mock_session_store(mocker, session)

    result = await append_and_save_message(
        session.session_id,
        ChatMessage(role="assistant", content=KEEP_GOING_NOTE),
        dedupe_content=False,
    )

    assert result is not None
    assert result.messages[-1].content == KEEP_GOING_NOTE
    assert [m.content for m in result.messages].count(KEEP_GOING_NOTE) == 2


@pytest.mark.asyncio(loop_scope="session")
async def test_append_and_save_message_keeps_the_id_check_with_content_dedupe_off(
    mocker: MockerFixture,
) -> None:
    session = _kept_going_once([])
    session.messages[-1].id = "click-1"
    _mock_session_store(mocker, session)

    result = await append_and_save_message(
        session.session_id,
        ChatMessage(id="click-1", role="assistant", content=KEEP_GOING_NOTE),
        dedupe_content=False,
    )

    assert result is None


@pytest.mark.asyncio(loop_scope="session")
async def test_append_and_save_message_appends_new_message(
    mocker: MockerFixture,
) -> None:
    """append_and_save_message appends a non-duplicate message and returns the session."""

    session = _make_session_with_messages(
        ChatMessage(role="user", content="hello"),
        ChatMessage(role="assistant", content="hi"),
    )
    mock_redis_lock = mocker.AsyncMock()
    mock_redis_lock.acquire = mocker.AsyncMock(return_value=True)
    mock_redis_lock.release = mocker.AsyncMock()
    mock_redis_client = mocker.MagicMock()
    mock_redis_client.lock = mocker.MagicMock(return_value=mock_redis_lock)
    mocker.patch(
        "backend.copilot.model.get_redis_async",
        new_callable=mocker.AsyncMock,
        return_value=mock_redis_client,
    )
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=session,
    )
    mocker.patch(
        "backend.copilot.model._save_session_to_db",
        new_callable=mocker.AsyncMock,
    )
    mocker.patch(
        "backend.copilot.model.chat_db",
        return_value=mocker.MagicMock(
            get_next_sequence=mocker.AsyncMock(return_value=2)
        ),
    )
    mocker.patch(
        "backend.copilot.model.cache_chat_session",
        new_callable=mocker.AsyncMock,
    )

    new_msg = ChatMessage(role="user", content="second message")
    result = await append_and_save_message(session.session_id, new_msg)
    assert result is not None
    assert result.messages[-1].content == "second message"


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("saved", [1, 2])
async def test_a_follow_up_message_is_saved_without_rereading_the_session(
    mocker: MockerFixture, saved: int
) -> None:
    """An existing chat's new message is saved in one write, the session's
    fields with it."""
    session = _make_session_with_messages(
        *(
            ChatMessage(role=role, content=f"message {n}", sequence=n)
            for n, role in zip(range(saved), ["user", "assistant"])
        )
    )
    db = _stub_save_path(mocker, session, next_sequence=saved)

    result = await append_and_save_message(
        session.session_id, ChatMessage(role="user", content="second message")
    )

    assert result is not None
    db.get_chat_session_metadata.assert_not_awaited()
    db.create_chat_session.assert_not_awaited()
    db.update_chat_session.assert_not_awaited()
    [insert] = db.add_chat_messages_batch.await_args_list
    fields = insert.kwargs["session_fields"]
    assert fields.credentials == session.credentials
    assert fields.successful_agent_runs == session.successful_agent_runs
    assert insert.kwargs["start_sequence"] == saved
    assert [m["content"] for m in insert.kwargs["messages"]] == ["second message"]


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("row_exists", [True, False])
async def test_a_chats_first_message_checks_the_session_row_first(
    mocker: MockerFixture, row_exists: bool
) -> None:
    """With no messages saved yet, the save checks for the session row and
    creates it if it is missing, before inserting the message."""
    session = _make_session_with_messages()
    db = _stub_save_path(mocker, session, next_sequence=0, row_exists=row_exists)

    result = await append_and_save_message(
        session.session_id, ChatMessage(role="user", content="first message")
    )

    assert result is not None
    db.get_chat_session_metadata.assert_awaited_once_with(session.session_id)
    assert db.create_chat_session.await_count == (0 if row_exists else 1)
    [insert] = db.add_chat_messages_batch.await_args_list
    assert insert.kwargs["start_sequence"] == 0
    assert [m["content"] for m in insert.kwargs["messages"]] == ["first message"]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_follow_up_takes_its_sequence_from_the_session_it_read(
    mocker: MockerFixture,
) -> None:
    """Every message the locked session holds is saved, so the follow-up's
    sequence comes from them, not from another database read."""
    session = _make_session_with_messages(
        ChatMessage(role="user", content="first", sequence=0),
        ChatMessage(role="assistant", content="reply", sequence=1),
    )
    db = _stub_save_path(mocker, session, next_sequence=2)

    result = await append_and_save_message(
        session.session_id, ChatMessage(role="user", content="second")
    )

    assert result is not None
    db.get_next_sequence.assert_not_awaited()
    [insert] = db.add_chat_messages_batch.await_args_list
    assert insert.kwargs["start_sequence"] == 2
    assert [m["content"] for m in insert.kwargs["messages"]] == ["second"]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_session_holding_an_unsaved_message_asks_the_database(
    mocker: MockerFixture,
) -> None:
    """A message not saved yet has no sequence, so the session can't say
    which comes next: the database does."""
    session = _make_session_with_messages(
        ChatMessage(role="user", content="first", sequence=0),
        ChatMessage(role="assistant", content="streaming", sequence=None),
    )
    db = _stub_save_path(mocker, session, next_sequence=2)

    result = await append_and_save_message(
        session.session_id, ChatMessage(role="user", content="next")
    )

    assert result is not None
    db.get_next_sequence.assert_awaited_once_with(session.session_id)
    [insert] = db.add_chat_messages_batch.await_args_list
    assert insert.kwargs["start_sequence"] == 2


@pytest.mark.asyncio(loop_scope="session")
async def test_a_new_chats_first_message_starts_at_zero_without_reading_it(
    mocker: MockerFixture,
) -> None:
    """A new chat holds no messages, so its first one is sequence 0. The save
    still checks for the session row first (a chat's first message does)."""
    session = _make_session_with_messages()
    db = _stub_save_path(mocker, session, next_sequence=0)

    result = await append_and_save_message(
        session.session_id, ChatMessage(role="user", content="first")
    )

    assert result is not None
    db.get_next_sequence.assert_not_awaited()
    db.get_chat_session_metadata.assert_awaited_once_with(session.session_id)
    [insert] = db.add_chat_messages_batch.await_args_list
    assert insert.kwargs["start_sequence"] == 0


def _stub_save_path(
    mocker: MockerFixture,
    session: ChatSession,
    *,
    next_sequence: int,
    row_exists: bool = True,
):
    """The session lock, cache and database behind ``append_and_save_message``;
    its ``_save_session_to_db`` runs for real against the returned database."""
    lock = mocker.AsyncMock()
    lock.acquire = mocker.AsyncMock(return_value=True)
    lock.release = mocker.AsyncMock()
    redis = mocker.MagicMock()
    redis.lock = mocker.MagicMock(return_value=lock)
    mocker.patch(
        "backend.copilot.model.get_redis_async",
        new_callable=mocker.AsyncMock,
        return_value=redis,
    )
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=session,
    )
    mocker.patch(
        "backend.copilot.model.cache_chat_session", new_callable=mocker.AsyncMock
    )
    db = mocker.MagicMock(
        get_next_sequence=mocker.AsyncMock(return_value=next_sequence),
        get_chat_session_metadata=mocker.AsyncMock(
            return_value=mocker.MagicMock() if row_exists else None
        ),
        create_chat_session=mocker.AsyncMock(),
        update_chat_session=mocker.AsyncMock(),
        add_chat_messages_batch=mocker.AsyncMock(return_value=next_sequence),
    )
    mocker.patch("backend.copilot.model.chat_db", return_value=db)
    return db


@pytest.mark.asyncio(loop_scope="session")
async def test_append_and_save_message_raises_when_session_not_found(
    mocker: MockerFixture,
) -> None:
    """append_and_save_message raises ValueError when the session does not exist."""

    mock_redis_lock = mocker.AsyncMock()
    mock_redis_lock.acquire = mocker.AsyncMock(return_value=True)
    mock_redis_lock.release = mocker.AsyncMock()
    mock_redis_client = mocker.MagicMock()
    mock_redis_client.lock = mocker.MagicMock(return_value=mock_redis_lock)
    mocker.patch(
        "backend.copilot.model.get_redis_async",
        new_callable=mocker.AsyncMock,
        return_value=mock_redis_client,
    )
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=None,
    )

    with pytest.raises(ValueError, match="not found"):
        await append_and_save_message(
            "missing-session-id", ChatMessage(role="user", content="hi")
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_append_and_save_message_uses_db_when_lock_degraded(
    mocker: MockerFixture,
) -> None:
    """When the Redis lock times out (acquired=False), the fallback reads from DB."""

    session = _make_session_with_messages(
        ChatMessage(role="assistant", content="hi"),
    )
    mock_redis_lock = mocker.AsyncMock()
    mock_redis_lock.acquire = mocker.AsyncMock(return_value=False)
    mock_redis_client = mocker.MagicMock()
    mock_redis_client.lock = mocker.MagicMock(return_value=mock_redis_lock)
    mocker.patch(
        "backend.copilot.model.get_redis_async",
        new_callable=mocker.AsyncMock,
        return_value=mock_redis_client,
    )
    mock_get_from_db = mocker.patch(
        "backend.copilot.model._get_session_from_db",
        new_callable=mocker.AsyncMock,
        return_value=session,
    )
    mocker.patch(
        "backend.copilot.model._save_session_to_db",
        new_callable=mocker.AsyncMock,
    )
    mocker.patch(
        "backend.copilot.model.chat_db",
        return_value=mocker.MagicMock(
            get_next_sequence=mocker.AsyncMock(return_value=1)
        ),
    )
    mocker.patch(
        "backend.copilot.model.cache_chat_session",
        new_callable=mocker.AsyncMock,
    )

    new_msg = ChatMessage(role="user", content="new msg")
    result = await append_and_save_message(session.session_id, new_msg)
    # DB path was used (not cache-first)
    mock_get_from_db.assert_called_once_with(session.session_id)
    assert result is not None


@pytest.mark.asyncio(loop_scope="session")
async def test_append_and_save_message_raises_database_error_on_save_failure(
    mocker: MockerFixture,
) -> None:
    """When _save_session_to_db fails, append_and_save_message raises DatabaseError."""
    from backend.util.exceptions import DatabaseError

    session = _make_session_with_messages(
        ChatMessage(role="assistant", content="hi"),
    )
    mock_redis_lock = mocker.AsyncMock()
    mock_redis_lock.acquire = mocker.AsyncMock(return_value=True)
    mock_redis_lock.release = mocker.AsyncMock()
    mock_redis_client = mocker.MagicMock()
    mock_redis_client.lock = mocker.MagicMock(return_value=mock_redis_lock)
    mocker.patch(
        "backend.copilot.model.get_redis_async",
        new_callable=mocker.AsyncMock,
        return_value=mock_redis_client,
    )
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=session,
    )
    mocker.patch(
        "backend.copilot.model._save_session_to_db",
        new_callable=mocker.AsyncMock,
        side_effect=RuntimeError("db down"),
    )
    mocker.patch(
        "backend.copilot.model.chat_db",
        return_value=mocker.MagicMock(
            get_next_sequence=mocker.AsyncMock(return_value=1)
        ),
    )

    with pytest.raises(DatabaseError):
        await append_and_save_message(
            session.session_id, ChatMessage(role="user", content="new msg")
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_append_and_save_message_invalidates_cache_on_cache_failure(
    mocker: MockerFixture,
) -> None:
    """When cache_chat_session fails, invalidate_session_cache is called to avoid stale reads."""

    session = _make_session_with_messages(
        ChatMessage(role="assistant", content="hi"),
    )
    mock_redis_lock = mocker.AsyncMock()
    mock_redis_lock.acquire = mocker.AsyncMock(return_value=True)
    mock_redis_lock.release = mocker.AsyncMock()
    mock_redis_client = mocker.MagicMock()
    mock_redis_client.lock = mocker.MagicMock(return_value=mock_redis_lock)
    mocker.patch(
        "backend.copilot.model.get_redis_async",
        new_callable=mocker.AsyncMock,
        return_value=mock_redis_client,
    )
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=session,
    )
    mocker.patch(
        "backend.copilot.model._save_session_to_db",
        new_callable=mocker.AsyncMock,
    )
    mocker.patch(
        "backend.copilot.model.chat_db",
        return_value=mocker.MagicMock(
            get_next_sequence=mocker.AsyncMock(return_value=1)
        ),
    )
    mocker.patch(
        "backend.copilot.model.cache_chat_session",
        new_callable=mocker.AsyncMock,
        side_effect=RuntimeError("redis write failed"),
    )
    mock_invalidate = mocker.patch(
        "backend.copilot.model.invalidate_session_cache",
        new_callable=mocker.AsyncMock,
    )

    result = await append_and_save_message(
        session.session_id, ChatMessage(role="user", content="new msg")
    )
    # DB write succeeded, cache invalidation was called
    mock_invalidate.assert_called_once_with(session.session_id)
    assert result is not None


@pytest.mark.asyncio(loop_scope="session")
async def test_append_and_save_message_uses_db_when_redis_unavailable(
    mocker: MockerFixture,
) -> None:
    """When get_redis_async raises, _get_session_lock yields False (degraded) and DB is read."""

    session = _make_session_with_messages(
        ChatMessage(role="assistant", content="hi"),
    )
    mocker.patch(
        "backend.copilot.model.get_redis_async",
        new_callable=mocker.AsyncMock,
        side_effect=ConnectionError("redis down"),
    )
    mock_get_from_db = mocker.patch(
        "backend.copilot.model._get_session_from_db",
        new_callable=mocker.AsyncMock,
        return_value=session,
    )
    mocker.patch(
        "backend.copilot.model._save_session_to_db",
        new_callable=mocker.AsyncMock,
    )
    mocker.patch(
        "backend.copilot.model.chat_db",
        return_value=mocker.MagicMock(
            get_next_sequence=mocker.AsyncMock(return_value=1)
        ),
    )
    mocker.patch(
        "backend.copilot.model.cache_chat_session",
        new_callable=mocker.AsyncMock,
    )

    new_msg = ChatMessage(role="user", content="new msg")
    result = await append_and_save_message(session.session_id, new_msg)
    mock_get_from_db.assert_called_once_with(session.session_id)
    assert result is not None


@pytest.mark.asyncio(loop_scope="session")
async def test_append_and_save_message_lock_release_failure_is_ignored(
    mocker: MockerFixture,
) -> None:
    """If lock.release() raises, the exception is swallowed (TTL will clean up)."""

    session = _make_session_with_messages(
        ChatMessage(role="assistant", content="hi"),
    )
    mock_redis_lock = mocker.AsyncMock()
    mock_redis_lock.acquire = mocker.AsyncMock(return_value=True)
    mock_redis_lock.release = mocker.AsyncMock(
        side_effect=RuntimeError("release failed")
    )
    mock_redis_client = mocker.MagicMock()
    mock_redis_client.lock = mocker.MagicMock(return_value=mock_redis_lock)
    mocker.patch(
        "backend.copilot.model.get_redis_async",
        new_callable=mocker.AsyncMock,
        return_value=mock_redis_client,
    )
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=session,
    )
    mocker.patch(
        "backend.copilot.model._save_session_to_db",
        new_callable=mocker.AsyncMock,
    )
    mocker.patch(
        "backend.copilot.model.chat_db",
        return_value=mocker.MagicMock(
            get_next_sequence=mocker.AsyncMock(return_value=1)
        ),
    )
    mocker.patch(
        "backend.copilot.model.cache_chat_session",
        new_callable=mocker.AsyncMock,
    )

    new_msg = ChatMessage(role="user", content="new msg")
    result = await append_and_save_message(session.session_id, new_msg)
    assert result is not None


@pytest.mark.asyncio(loop_scope="session")
async def test_save_session_to_db_persists_new_messages_when_windowed(
    mocker: MockerFixture,
) -> None:
    """Regression: when session.messages is the windowed tail (cap-limited),
    new messages must still be persisted.  The earlier index-based slice
    ``session.messages[existing_message_count:]`` silently dropped them."""
    from .model import _save_session_to_db

    # Simulate a session loaded with the cap: DB has 1500 messages, only the
    # last 3 are in memory (sequences 1497..1499), plus one freshly appended
    # message that has no sequence yet.
    loaded = [
        ChatMessage(role="user", content=f"old-{seq}", sequence=seq)
        for seq in (1497, 1498, 1499)
    ]
    new_msg = ChatMessage(role="assistant", content="brand-new")
    session = _make_session_with_messages(*loaded, new_msg)

    mock_db = mocker.MagicMock()
    mock_db.update_chat_session = mocker.AsyncMock()
    mock_db.add_chat_messages_batch = mocker.AsyncMock(return_value=1500)
    mocker.patch("backend.copilot.model.chat_db", return_value=mock_db)

    await _save_session_to_db(
        session, existing_message_count=1500, skip_existence_check=True
    )

    mock_db.add_chat_messages_batch.assert_awaited_once()
    kwargs = mock_db.add_chat_messages_batch.call_args.kwargs
    assert kwargs["start_sequence"] == 1500
    assert len(kwargs["messages"]) == 1
    assert kwargs["messages"][0]["content"] == "brand-new"
    # And the in-memory new message receives its sequence back-fill from the
    # actual start returned by the batch helper.
    assert new_msg.sequence == 1500


@pytest.mark.asyncio(loop_scope="session")
async def test_save_session_to_db_creates_new_row_with_expert_scope(
    mocker: MockerFixture,
) -> None:
    session = ChatSession.new(
        user_id="u1",
        dry_run=False,
        expert_id="expert-1",
    )
    mock_db = mocker.MagicMock()
    mock_db.get_chat_session_metadata = mocker.AsyncMock(return_value=None)
    mock_db.create_chat_session = mocker.AsyncMock(
        return_value=mocker.MagicMock(
            organization_id="personal-org", team_id="personal-team"
        )
    )
    mock_db.update_chat_session = mocker.AsyncMock()
    mock_db.add_chat_messages_batch = mocker.AsyncMock(return_value=0)
    mocker.patch("backend.copilot.model.chat_db", return_value=mock_db)

    await _save_session_to_db(session, existing_message_count=0)

    assert mock_db.create_chat_session.await_args.kwargs["expert_id"] == "expert-1"
    # The new row's tenancy is the session's from here on.
    assert (session.organization_id, session.team_id) == (
        "personal-org",
        "personal-team",
    )
    update = mock_db.update_chat_session.await_args.kwargs
    assert "organization_id" not in update
    assert "team_id" not in update
    assert "update_tenancy" not in update


@pytest.mark.asyncio(loop_scope="session")
async def test_save_session_to_db_persists_rehomed_tenancy_and_credentials(
    mocker: MockerFixture,
) -> None:
    session = ChatSession.new(
        user_id="u1",
        dry_run=False,
        organization_id="current-personal-org",
        team_id=None,
        expert_id="expert-1",
    )
    session.credentials = {}
    mock_db = mocker.MagicMock()
    mock_db.update_chat_session = mocker.AsyncMock()
    mock_db.add_chat_messages_batch = mocker.AsyncMock(return_value=1)
    mocker.patch("backend.copilot.model.chat_db", return_value=mock_db)

    await _save_session_to_db(
        session,
        existing_message_count=1,
        skip_existence_check=True,
        persist_tenancy=True,
    )

    update = mock_db.update_chat_session.await_args.kwargs
    assert update["credentials"] == {}
    assert update["organization_id"] == "current-personal-org"
    assert update["team_id"] is None
    assert update["update_tenancy"] is True


def _stored_as_asked(**create: object) -> ChatSessionInfo:
    """What the database's create answers: the chat, stored as it was asked
    for (`backend.copilot.db.create_chat_session`)."""
    now = datetime.now(UTC)
    return ChatSessionInfo.model_validate(
        {
            "session_id": create["session_id"],
            "user_id": create["user_id"],
            "usage": [],
            "started_at": now,
            "updated_at": now,
            "metadata": create.get("metadata") or ChatSessionMetadata(),
            "organization_id": create.get("organization_id"),
            "team_id": create.get("team_id"),
            "expert_id": create.get("expert_id"),
        }
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_create_expert_session_forces_personal_tenancy(
    mocker: MockerFixture,
) -> None:
    mock_experts_db = mocker.MagicMock()
    mock_experts_db.resolve_private_expert_tenancy = mocker.AsyncMock(
        return_value=("personal-org", "personal-team")
    )
    mock_experts_db.get_autopilot_mode = mocker.AsyncMock(return_value=None)
    mock_chat_db = mocker.MagicMock()
    mock_chat_db.create_chat_session = mocker.AsyncMock(side_effect=_stored_as_asked)
    mocker.patch("backend.copilot.model.experts_db", return_value=mock_experts_db)
    mocker.patch("backend.copilot.model.chat_db", return_value=mock_chat_db)
    mocker.patch(
        "backend.copilot.model.cache_chat_session", new_callable=mocker.AsyncMock
    )

    session = await create_chat_session(
        "owner-1",
        dry_run=False,
        organization_id="caller-team-org",
        team_id="caller-team",
        expert_id="expert-1",
    )

    mock_experts_db.resolve_private_expert_tenancy.assert_awaited_once_with(
        "owner-1", "expert-1"
    )
    assert session.organization_id == "personal-org"
    assert session.team_id == "personal-team"
    assert session.expert_id == "expert-1"
    assert mock_chat_db.create_chat_session.await_args.kwargs["organization_id"] == (
        "personal-org"
    )
    assert mock_chat_db.create_chat_session.await_args.kwargs["team_id"] == (
        "personal-team"
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_create_expert_session_fails_before_write_when_scope_is_invalid(
    mocker: MockerFixture,
) -> None:
    mock_experts_db = mocker.MagicMock()
    mock_experts_db.resolve_private_expert_tenancy = mocker.AsyncMock(
        side_effect=ValueError("expert scope unavailable")
    )
    mock_chat_db = mocker.MagicMock()
    mock_chat_db.create_chat_session = mocker.AsyncMock()
    mocker.patch("backend.copilot.model.experts_db", return_value=mock_experts_db)
    mocker.patch("backend.copilot.model.chat_db", return_value=mock_chat_db)
    cache = mocker.patch(
        "backend.copilot.model.cache_chat_session", new_callable=mocker.AsyncMock
    )

    with pytest.raises(ValueError, match="expert scope unavailable"):
        await create_chat_session(
            "attacker-1",
            dry_run=False,
            organization_id="victim-org",
            team_id="victim-team",
            expert_id="victim-expert",
        )

    mock_chat_db.create_chat_session.assert_not_awaited()
    cache.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_create_autopilot_session_keeps_caller_tenancy(
    mocker: MockerFixture,
) -> None:
    mock_experts_db = mocker.MagicMock()
    mock_experts_db.resolve_private_expert_tenancy = mocker.AsyncMock()
    mock_chat_db = mocker.MagicMock()
    mock_chat_db.create_chat_session = mocker.AsyncMock(side_effect=_stored_as_asked)
    mocker.patch("backend.copilot.model.experts_db", return_value=mock_experts_db)
    mocker.patch("backend.copilot.model.chat_db", return_value=mock_chat_db)
    mocker.patch(
        "backend.copilot.model.cache_chat_session", new_callable=mocker.AsyncMock
    )

    session = await create_chat_session(
        "owner-1",
        dry_run=False,
        organization_id="caller-org",
        team_id="caller-team",
    )

    mock_experts_db.resolve_private_expert_tenancy.assert_not_awaited()
    assert session.organization_id == "caller-org"
    assert session.team_id == "caller-team"
    assert mock_chat_db.create_chat_session.await_args.kwargs["organization_id"] == (
        "caller-org"
    )
    assert mock_chat_db.create_chat_session.await_args.kwargs["team_id"] == (
        "caller-team"
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_session_made_without_an_org_takes_its_rows_org_and_team(
    mocker: MockerFixture,
) -> None:
    """The row is written with the personal org when the caller names none,
    and the session takes it from the row. Kept as None, a background
    subtask's scope check refused the chat it was launched from."""

    def stored_in_the_personal_org(**create: object) -> ChatSessionInfo:
        # The row as the writer stores it, in the personal org.
        return _stored_as_asked(
            **{**create, "organization_id": "personal-org", "team_id": "personal-team"}
        )

    mock_chat_db = mocker.MagicMock()
    mock_chat_db.create_chat_session = mocker.AsyncMock(
        side_effect=stored_in_the_personal_org
    )
    mocker.patch("backend.copilot.model.chat_db", return_value=mock_chat_db)
    mocker.patch(
        "backend.copilot.model.cache_chat_session", new_callable=mocker.AsyncMock
    )

    session = await create_chat_session("owner-1", dry_run=False)

    assert mock_chat_db.create_chat_session.await_args.kwargs["organization_id"] is None
    assert (session.organization_id, session.team_id) == (
        "personal-org",
        "personal-team",
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_save_session_to_db_backfills_late_tool_calls(
    mocker: MockerFixture,
) -> None:
    """An assistant row flushed before its tool_use blocks arrived gets its
    toolCalls back-filled on the next save, and the pending-save flag cleared."""
    calls = [
        {
            "id": "c1",
            "type": "function",
            "function": {"name": "find_block", "arguments": "{}"},
        }
    ]
    flushed = ChatMessage(
        role="assistant",
        content="Searching...",
        sequence=7,
        tool_calls=calls,
        tool_calls_pending_save=True,
    )
    session = _make_session_with_messages(flushed)

    mock_db = mocker.MagicMock()
    mock_db.update_chat_session = mocker.AsyncMock()
    mock_db.add_chat_messages_batch = mocker.AsyncMock(return_value=8)
    mock_db.update_chat_message_tool_calls = mocker.AsyncMock(return_value=True)
    mocker.patch("backend.copilot.model.chat_db", return_value=mock_db)

    await _save_session_to_db(
        session, existing_message_count=8, skip_existence_check=True
    )

    mock_db.add_chat_messages_batch.assert_not_awaited()
    mock_db.update_chat_message_tool_calls.assert_awaited_once_with(
        session_id=session.session_id, sequence=7, tool_calls=calls
    )
    assert flushed.tool_calls_pending_save is False


@pytest.mark.asyncio(loop_scope="session")
async def test_save_session_to_db_new_rows_persist_tool_calls_without_backfill(
    mocker: MockerFixture,
) -> None:
    """A not-yet-saved row keeps its tool_calls on the normal insert path —
    no back-fill update is issued and the flag is cleared by the save."""
    calls = [
        {
            "id": "c2",
            "type": "function",
            "function": {"name": "bash_exec", "arguments": "{}"},
        }
    ]
    new_msg = ChatMessage(
        role="assistant",
        content="Running...",
        tool_calls=calls,
        tool_calls_pending_save=True,
    )
    session = _make_session_with_messages(new_msg)

    mock_db = mocker.MagicMock()
    mock_db.update_chat_session = mocker.AsyncMock()
    mock_db.add_chat_messages_batch = mocker.AsyncMock(return_value=0)
    mock_db.update_chat_message_tool_calls = mocker.AsyncMock(return_value=True)
    mocker.patch("backend.copilot.model.chat_db", return_value=mock_db)

    await _save_session_to_db(
        session, existing_message_count=0, skip_existence_check=True
    )

    saved = mock_db.add_chat_messages_batch.call_args.kwargs["messages"]
    assert saved[0]["tool_calls"] == calls
    mock_db.update_chat_message_tool_calls.assert_not_awaited()
    assert new_msg.tool_calls_pending_save is False


@pytest.mark.asyncio(loop_scope="session")
async def test_save_session_to_db_backfill_failure_keeps_flag_set(
    mocker: MockerFixture,
) -> None:
    """When the back-fill UPDATE fails, the pending-save flag must stay set so a
    later save retries — this retention-on-failure is the fix's safety net."""
    calls = [
        {
            "id": "c3",
            "type": "function",
            "function": {"name": "web_search", "arguments": "{}"},
        }
    ]
    flushed = ChatMessage(
        role="assistant",
        content="Searching...",
        sequence=7,
        tool_calls=calls,
        tool_calls_pending_save=True,
    )
    session = _make_session_with_messages(flushed)

    mock_db = mocker.MagicMock()
    mock_db.update_chat_session = mocker.AsyncMock()
    mock_db.add_chat_messages_batch = mocker.AsyncMock(return_value=8)
    mock_db.update_chat_message_tool_calls = mocker.AsyncMock(return_value=False)
    mocker.patch("backend.copilot.model.chat_db", return_value=mock_db)

    await _save_session_to_db(
        session, existing_message_count=8, skip_existence_check=True
    )

    assert flushed.tool_calls_pending_save is True

    # A later save retries the back-fill; on success the flag clears.
    mock_db.update_chat_message_tool_calls = mocker.AsyncMock(return_value=True)
    await _save_session_to_db(
        session, existing_message_count=8, skip_existence_check=True
    )
    assert flushed.tool_calls_pending_save is False


# ─── _get_session_from_db cap-hit warning ──────────────────────────────


def _make_paginated_response(*, has_more: bool, message_count: int):
    """Build a PaginatedMessages stub for _get_session_from_db tests."""
    from datetime import UTC, datetime

    from .db import PaginatedMessages
    from .model import ChatSessionInfo

    info = ChatSessionInfo(
        session_id="sess-cap",
        user_id="u1",
        usage=[],
        started_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )
    messages = [
        ChatMessage(role="user", content=f"m-{i}", sequence=i)
        for i in range(message_count)
    ]
    return PaginatedMessages(
        messages=messages,
        has_more=has_more,
        oldest_sequence=messages[0].sequence if messages else None,
        session=info,
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_get_session_from_db_warns_when_cap_engages(
    mocker: MockerFixture, caplog: pytest.LogCaptureFixture
) -> None:
    """When ``get_chat_messages_paginated`` reports ``has_more=True`` (the
    cap engaged on the LLM-context path), ``_get_session_from_db`` must
    forward the cap-hit warning so observers can see context loss."""
    from .model import _get_session_from_db

    page = _make_paginated_response(has_more=True, message_count=3)
    mock_db = mocker.MagicMock()
    mock_db.get_chat_messages_paginated = mocker.AsyncMock(return_value=page)
    mocker.patch("backend.copilot.model.chat_db", return_value=mock_db)

    with caplog.at_level("WARNING", logger="backend.copilot.model"):
        session = await _get_session_from_db("sess-cap")

    assert session is not None and len(session.messages) == 3
    cap_warnings = [
        r for r in caplog.records if "loaded with capped messages" in r.getMessage()
    ]
    assert len(cap_warnings) == 1


@pytest.mark.asyncio(loop_scope="session")
async def test_get_session_from_db_silent_when_below_cap(
    mocker: MockerFixture, caplog: pytest.LogCaptureFixture
) -> None:
    """``has_more=False`` is the common path — the cap-hit warning must not
    fire there, otherwise every normal session load would log a false
    positive."""
    from .model import _get_session_from_db

    page = _make_paginated_response(has_more=False, message_count=3)
    mock_db = mocker.MagicMock()
    mock_db.get_chat_messages_paginated = mocker.AsyncMock(return_value=page)
    mocker.patch("backend.copilot.model.chat_db", return_value=mock_db)

    with caplog.at_level("WARNING", logger="backend.copilot.model"):
        await _get_session_from_db("sess-cap")

    cap_warnings = [
        r for r in caplog.records if "loaded with capped messages" in r.getMessage()
    ]
    assert cap_warnings == []


@pytest.mark.asyncio(loop_scope="session")
async def test_get_session_from_db_returns_none_when_missing(
    mocker: MockerFixture,
) -> None:
    """Missing session → ``get_chat_messages_paginated`` returns ``None`` →
    forwarder returns ``None`` (no crash on the .has_more access)."""
    from .model import _get_session_from_db

    mock_db = mocker.MagicMock()
    mock_db.get_chat_messages_paginated = mocker.AsyncMock(return_value=None)
    mocker.patch("backend.copilot.model.chat_db", return_value=mock_db)

    assert await _get_session_from_db("missing") is None


# ─── get_or_create_builder_session ─────────────────────────────────────


def test_expert_kickoff_session_id_is_stable_and_owner_scoped() -> None:
    from .model import expert_kickoff_session_id

    first = expert_kickoff_session_id("user-a", "expert-a")

    assert first == expert_kickoff_session_id("user-a", "expert-a")
    assert first != expert_kickoff_session_id("user-b", "expert-a")
    assert first != expert_kickoff_session_id("user-a", "expert-b")
    assert first != expert_kickoff_session_id("user-a", "expert-a", "organization-a")


@pytest.mark.asyncio
async def test_get_or_create_expert_kickoff_session_recovers_create_race(
    mocker: MockerFixture,
) -> None:
    from backend.util.exceptions import DatabaseError

    from .model import expert_kickoff_session_id, get_or_create_expert_kickoff_session

    existing = ChatSession.new("user-a", dry_run=False, expert_id="expert-a")
    existing.session_id = expert_kickoff_session_id("user-a", "expert-a")
    get_session = mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        side_effect=[None, existing],
    )
    mocker.patch(
        "backend.copilot.model.get_user_sessions",
        new_callable=mocker.AsyncMock,
        return_value=([], 0),
    )
    create_session = mocker.patch(
        "backend.copilot.model.create_chat_session",
        new_callable=mocker.AsyncMock,
        side_effect=DatabaseError("duplicate session id"),
    )

    result = await get_or_create_expert_kickoff_session(
        "user-a",
        "expert-a",
        dry_run=False,
    )

    assert result is existing
    assert get_session.await_count == 2
    assert create_session.await_args.kwargs["session_id"] == existing.session_id


@pytest.mark.asyncio
async def test_a_kickoff_that_raced_one_with_other_settings_adopts_it(
    mocker: MockerFixture,
) -> None:
    """Two browsers start one expert's kickoff at once, with different
    settings: the one that lands second is refused on the id, and adopts the
    kickoff the first made, keeping that one's settings."""
    from .model import (
        SessionIdConflictError,
        expert_kickoff_session_id,
        get_or_create_expert_kickoff_session,
    )

    existing = ChatSession.new("user-a", dry_run=True, expert_id="expert-a")
    existing.session_id = expert_kickoff_session_id("user-a", "expert-a")
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        side_effect=[None, existing],
    )
    mocker.patch(
        "backend.copilot.model.get_user_sessions",
        new_callable=mocker.AsyncMock,
        return_value=([], 0),
    )
    mocker.patch(
        "backend.copilot.model.create_chat_session",
        new_callable=mocker.AsyncMock,
        side_effect=SessionIdConflictError(existing.session_id),
    )

    result = await get_or_create_expert_kickoff_session(
        "user-a", "expert-a", dry_run=False
    )

    assert result is existing


@pytest.mark.asyncio
async def test_get_or_create_expert_kickoff_session_reraises_real_db_failure(
    mocker: MockerFixture,
) -> None:
    from backend.util.exceptions import DatabaseError

    from .model import get_or_create_expert_kickoff_session

    mocker.patch(
        "backend.copilot.model.get_user_sessions",
        new_callable=mocker.AsyncMock,
        return_value=([], 0),
    )
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=None,
    )
    mocker.patch(
        "backend.copilot.model.create_chat_session",
        new_callable=mocker.AsyncMock,
        side_effect=DatabaseError("database unavailable"),
    )

    with pytest.raises(DatabaseError, match="database unavailable"):
        await get_or_create_expert_kickoff_session(
            "user-a",
            "expert-a",
            dry_run=False,
        )


@pytest.mark.asyncio
async def test_get_or_create_expert_kickoff_session_adopts_latest_thread(
    mocker: MockerFixture,
) -> None:
    from .model import get_or_create_expert_kickoff_session

    existing = ChatSession.new("user-a", dry_run=False, expert_id="expert-a")
    get_sessions = mocker.patch(
        "backend.copilot.model.get_user_sessions",
        new_callable=mocker.AsyncMock,
        return_value=([existing], 1),
    )
    get_session = mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=existing,
    )
    create_session = mocker.patch(
        "backend.copilot.model.create_chat_session",
        new_callable=mocker.AsyncMock,
    )

    result = await get_or_create_expert_kickoff_session(
        "user-a",
        "expert-a",
        dry_run=False,
    )

    assert result is existing
    assert get_sessions.await_args.kwargs["pinned_first"] is False
    get_session.assert_awaited_once_with(existing.session_id, "user-a")
    create_session.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_or_create_builder_session_raises_when_graph_not_owned(
    mocker: MockerFixture,
) -> None:
    """Regression: the helper must verify the caller owns the graph before
    any session lookup/creation. ``library_db().get_library_agent_by_graph_id``
    returns ``None`` when the user doesn't own *graph_id*, which must surface
    as :class:`NotFoundError` (mapped to HTTP 404 by the REST layer)."""
    library_db_mock = mocker.MagicMock(
        get_library_agent_by_graph_id=mocker.AsyncMock(return_value=None),
        update_library_agent=mocker.AsyncMock(),
    )
    mocker.patch("backend.copilot.model.library_db", return_value=library_db_mock)
    create_mock = mocker.patch(
        "backend.copilot.model.create_chat_session",
        new_callable=mocker.AsyncMock,
    )

    with pytest.raises(NotFoundError):
        await get_or_create_builder_session("u1", "graph-not-mine")

    # Confirms the ownership check short-circuits before we hit
    # create_chat_session, so no orphaned session rows can be created.
    create_mock.assert_not_awaited()
    library_db_mock.update_library_agent.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_or_create_builder_session_returns_existing_when_owned(
    mocker: MockerFixture,
) -> None:
    """When the caller owns the graph AND a session pointer on the library
    agent resolves to a live chat session, return it unchanged without
    creating a new one or re-writing the pointer."""
    existing_session = ChatSession.new(
        "u1", dry_run=False, builder_graph_id="graph-mine"
    )
    existing_session.session_id = "sess-existing"
    library_agent = mocker.MagicMock(
        id="lib-1",
        organization_id=None,
        team_id=None,
        settings=mocker.MagicMock(builder_chat_session_id="sess-existing"),
    )
    library_db_mock = mocker.MagicMock(
        get_library_agent_by_graph_id=mocker.AsyncMock(return_value=library_agent),
        update_library_agent=mocker.AsyncMock(),
    )
    mocker.patch("backend.copilot.model.library_db", return_value=library_db_mock)
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=existing_session,
    )
    create_mock = mocker.patch(
        "backend.copilot.model.create_chat_session",
        new_callable=mocker.AsyncMock,
    )

    result = await get_or_create_builder_session("u1", "graph-mine")

    assert result is existing_session
    create_mock.assert_not_awaited()
    library_db_mock.update_library_agent.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_or_create_builder_session_writes_pointer_on_create(
    mocker: MockerFixture,
) -> None:
    """When no session pointer exists yet, create a new ChatSession and
    write its id back to ``library_agent.settings.builder_chat_session_id``
    so the next call resumes the same chat."""
    library_agent = mocker.MagicMock(
        id="lib-1",
        organization_id=None,
        team_id=None,
        settings=mocker.MagicMock(builder_chat_session_id=None),
    )
    library_db_mock = mocker.MagicMock(
        get_library_agent_by_graph_id=mocker.AsyncMock(return_value=library_agent),
        update_library_agent=mocker.AsyncMock(),
    )
    mocker.patch("backend.copilot.model.library_db", return_value=library_db_mock)
    mocker.patch("backend.copilot.model._get_session_lock", _acquired_session_lock)
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=None,
    )
    new_session = ChatSession.new("u1", dry_run=False, builder_graph_id="graph-mine")
    new_session.session_id = "sess-new"
    create_mock = mocker.patch(
        "backend.copilot.model.create_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=new_session,
    )

    result = await get_or_create_builder_session("u1", "graph-mine")

    assert result is new_session
    create_mock.assert_awaited_once()
    library_db_mock.update_library_agent.assert_awaited_once()
    call_kwargs = library_db_mock.update_library_agent.call_args.kwargs
    assert call_kwargs["library_agent_id"] == "lib-1"
    assert call_kwargs["user_id"] == "u1"
    assert call_kwargs["settings"].builder_chat_session_id == "sess-new"


@pytest.mark.asyncio
async def test_get_or_create_builder_session_creates_on_the_picked_mode(
    mocker: MockerFixture,
) -> None:
    """A builder session opened with an explicit mode is created on it."""
    library_agent = mocker.MagicMock(
        id="lib-1",
        organization_id=None,
        team_id=None,
        settings=mocker.MagicMock(builder_chat_session_id=None),
    )
    library_db_mock = mocker.MagicMock(
        get_library_agent_by_graph_id=mocker.AsyncMock(return_value=library_agent),
        update_library_agent=mocker.AsyncMock(),
    )
    mocker.patch("backend.copilot.model.library_db", return_value=library_db_mock)
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=None,
    )
    create_mock = mocker.patch(
        "backend.copilot.model.create_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=ChatSession.new(
            "u1", dry_run=False, builder_graph_id="graph-mine"
        ),
    )

    await get_or_create_builder_session("u1", "graph-mine", autopilot_mode="ask_first")

    assert create_mock.call_args.kwargs["autopilot_mode"] == "ask_first"


@pytest.mark.asyncio
async def test_get_or_create_builder_session_recreates_when_pointer_stale(
    mocker: MockerFixture,
) -> None:
    """When the stored pointer no longer resolves (session was deleted),
    fall through to creating a fresh session and updating the pointer."""
    library_agent = mocker.MagicMock(
        id="lib-1",
        organization_id=None,
        team_id=None,
        settings=mocker.MagicMock(builder_chat_session_id="sess-gone"),
    )
    library_db_mock = mocker.MagicMock(
        get_library_agent_by_graph_id=mocker.AsyncMock(return_value=library_agent),
        update_library_agent=mocker.AsyncMock(),
    )
    mocker.patch("backend.copilot.model.library_db", return_value=library_db_mock)
    mocker.patch("backend.copilot.model._get_session_lock", _acquired_session_lock)
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=None,
    )
    new_session = ChatSession.new("u1", dry_run=False, builder_graph_id="graph-mine")
    new_session.session_id = "sess-new"
    create_mock = mocker.patch(
        "backend.copilot.model.create_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=new_session,
    )

    result = await get_or_create_builder_session("u1", "graph-mine")

    assert result is new_session
    create_mock.assert_awaited_once()
    library_db_mock.update_library_agent.assert_awaited_once()


@pytest.mark.asyncio
async def test_builder_session_rejects_library_agent_from_another_team(
    mocker: MockerFixture,
) -> None:
    library_agent = mocker.MagicMock(
        id="lib-other",
        organization_id="org-1",
        team_id="team-2",
        settings=mocker.MagicMock(builder_chat_session_id=None),
    )
    library_db_mock = mocker.MagicMock(
        get_library_agent_by_graph_id=mocker.AsyncMock(return_value=library_agent),
        update_library_agent=mocker.AsyncMock(),
    )
    mocker.patch("backend.copilot.model.library_db", return_value=library_db_mock)
    mocker.patch(
        "backend.copilot.model.has_live_resource_access",
        new=mocker.AsyncMock(return_value=True),
    )
    create = mocker.patch(
        "backend.copilot.model.create_chat_session", new_callable=mocker.AsyncMock
    )

    with pytest.raises(NotFoundError):
        await get_or_create_builder_session(
            "u1", "graph-1", organization_id="org-1", team_id="team-1"
        )

    create.assert_not_awaited()
    library_db_mock.update_library_agent.assert_not_awaited()


@pytest.mark.asyncio
async def test_builder_session_replaces_cross_team_pointer(
    mocker: MockerFixture,
) -> None:
    library_agent = mocker.MagicMock(
        id="lib-1",
        organization_id="org-1",
        team_id="team-1",
        settings=mocker.MagicMock(builder_chat_session_id="sess-other"),
    )
    library_db_mock = mocker.MagicMock(
        get_library_agent_by_graph_id=mocker.AsyncMock(return_value=library_agent),
        update_library_agent=mocker.AsyncMock(),
    )
    other = ChatSession.new(
        "u1",
        dry_run=False,
        builder_graph_id="graph-1",
        organization_id="org-1",
        team_id="team-2",
    )
    other.session_id = "sess-other"
    fresh = ChatSession.new(
        "u1",
        dry_run=False,
        builder_graph_id="graph-1",
        organization_id="org-1",
        team_id="team-1",
    )
    fresh.session_id = "sess-fresh"
    mocker.patch("backend.copilot.model.library_db", return_value=library_db_mock)
    mocker.patch("backend.copilot.model._get_session_lock", _acquired_session_lock)
    mocker.patch(
        "backend.copilot.model.live_resource_access_barrier", _allowed_live_access
    )
    mocker.patch(
        "backend.copilot.model.has_live_resource_access",
        new=mocker.AsyncMock(return_value=True),
    )
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new=mocker.AsyncMock(return_value=other),
    )
    create = mocker.patch(
        "backend.copilot.model.create_chat_session",
        new=mocker.AsyncMock(return_value=fresh),
    )

    result = await get_or_create_builder_session(
        "u1", "graph-1", organization_id="org-1", team_id="team-1"
    )

    assert result is fresh
    create.assert_awaited_once()
    settings = library_db_mock.update_library_agent.await_args.kwargs["settings"]
    assert settings.builder_chat_session_id == "sess-fresh"


@pytest.mark.asyncio
async def test_builder_session_on_a_teams_entry_is_each_members_own(
    mocker: MockerFixture,
) -> None:
    """A team's library entry is shared by its members, so it points at no
    one's builder chat: each member's newest one for the workflow is found
    among their own chats, and a new one is never written onto the entry."""
    library_agent = mocker.MagicMock(
        id="lib-team",
        organization_id="org-1",
        team_id="team-1",
        owner_type=OwnerType.TEAM,
        settings=mocker.MagicMock(builder_chat_session_id="sess-teammate"),
    )
    library_db_mock = mocker.MagicMock(
        get_library_agent_by_graph_id=mocker.AsyncMock(return_value=library_agent),
        update_library_agent=mocker.AsyncMock(),
    )
    chat_db_mock = mocker.MagicMock(
        get_builder_session_id=mocker.AsyncMock(return_value=None)
    )
    mine = ChatSession.new(
        "u1",
        dry_run=False,
        builder_graph_id="graph-1",
        organization_id="org-1",
        team_id="team-1",
    )
    mine.session_id = "sess-mine"
    mocker.patch("backend.copilot.model.library_db", return_value=library_db_mock)
    mocker.patch("backend.copilot.model.chat_db", return_value=chat_db_mock)
    mocker.patch("backend.copilot.model._get_session_lock", _acquired_session_lock)
    mocker.patch(
        "backend.copilot.model.live_resource_access_barrier", _allowed_live_access
    )
    mocker.patch(
        "backend.copilot.model.has_live_resource_access",
        new=mocker.AsyncMock(return_value=True),
    )
    get_session = mocker.patch(
        "backend.copilot.model.get_chat_session",
        new=mocker.AsyncMock(return_value=mine),
    )
    create = mocker.patch(
        "backend.copilot.model.create_chat_session",
        new=mocker.AsyncMock(return_value=mine),
    )

    created = await get_or_create_builder_session(
        "u1", "graph-1", organization_id="org-1", team_id="team-1"
    )
    chat_db_mock.get_builder_session_id.return_value = "sess-mine"
    resumed = await get_or_create_builder_session(
        "u1", "graph-1", organization_id="org-1", team_id="team-1"
    )

    assert created is mine and resumed is mine
    create.assert_awaited_once()
    get_session.assert_awaited_once_with("sess-mine", "u1")
    chat_db_mock.get_builder_session_id.assert_awaited_with(
        "u1", "graph-1", "org-1", "team-1"
    )
    library_db_mock.update_library_agent.assert_not_awaited()


@pytest.mark.asyncio
async def test_builder_session_rejects_revoked_scope_before_lookup(
    mocker: MockerFixture,
) -> None:
    library_db_mock = mocker.MagicMock(
        get_library_agent_by_graph_id=mocker.AsyncMock(),
        update_library_agent=mocker.AsyncMock(),
    )
    mocker.patch("backend.copilot.model.library_db", return_value=library_db_mock)
    mocker.patch(
        "backend.copilot.model.has_live_resource_access",
        new=mocker.AsyncMock(return_value=False),
    )

    with pytest.raises(NotFoundError):
        await get_or_create_builder_session(
            "u1", "graph-1", organization_id="org-1", team_id="team-1"
        )

    library_db_mock.get_library_agent_by_graph_id.assert_not_awaited()


def test_chat_message_from_db_round_trips_created_at() -> None:
    """ChatMessage.from_db surfaces the DB row's createdAt on the pydantic
    model so the API response carries it through to the frontend's TurnStats
    map (powering the hover-reveal date on the copilot UI)."""
    from datetime import datetime, timezone

    from prisma.models import ChatMessage as PrismaChatMessage

    created_at = datetime(2026, 4, 23, 10, 15, 30, tzinfo=timezone.utc)
    row = PrismaChatMessage.model_construct(
        id="m1",
        sessionId="sess-1",
        role="assistant",
        content="hi",
        name=None,
        toolCallId=None,
        refusal=None,
        toolCalls=None,
        functionCall=None,
        sequence=3,
        durationMs=4200,
        createdAt=created_at,
    )

    msg = ChatMessage.from_db(row)

    assert msg.role == "assistant"
    assert msg.content == "hi"
    assert msg.sequence == 3
    assert msg.duration_ms == 4200
    assert msg.created_at == created_at


@pytest.mark.asyncio(loop_scope="session")
async def test_save_session_to_db_uses_actual_start_after_collision(
    mocker: MockerFixture,
) -> None:
    """When ``add_chat_messages_batch`` retries from ``get_next_sequence``
    after a unique-constraint collision, it returns the offset actually
    used.  ``_save_session_to_db`` must back-fill in-memory sequences from
    that returned value — using the original ``existing_message_count``
    desyncs in-memory rows from DB and breaks later
    ``update_message_content_by_sequence`` calls."""
    msg_a = ChatMessage(role="assistant", content="msg-a")
    msg_b = ChatMessage(role="user", content="msg-b")
    session = ChatSession.new(user_id="u1", dry_run=False)
    session.messages = [msg_a, msg_b]

    # Caller said start at 0 (brand-new session) but the helper retried
    # after a peer race and the rows actually landed at sequence 5.
    mock_db = mocker.MagicMock()
    mock_db.update_chat_session = mocker.AsyncMock()
    mock_db.add_chat_messages_batch = mocker.AsyncMock(return_value=5)
    mocker.patch("backend.copilot.model.chat_db", return_value=mock_db)

    await _save_session_to_db(
        session, existing_message_count=0, skip_existence_check=True
    )

    assert msg_a.sequence == 5
    assert msg_b.sequence == 6


def test_chat_session_org_team_roundtrip_from_db():
    """``from_db`` must surface the session row's organizationId/teamId —
    the session object is the tenancy anchor for every tool call in a
    turn (run_agent, run_block, sub-sessions), so dropping these here
    makes the whole turn tenant-blind."""
    from datetime import UTC, datetime

    from prisma.enums import ResourceVisibility
    from prisma.models import ChatSession as PrismaChatSession

    from .model import ChatSessionInfo

    now = datetime.now(UTC)
    row = PrismaChatSession(
        id="s-org",
        userId="u1",
        chatStatus="idle",
        createdAt=now,
        updatedAt=now,
        credentials="{}",
        successfulAgentRuns="{}",
        successfulAgentSchedules="{}",
        metadata="{}",
        totalPromptTokens=0,
        totalCompletionTokens=0,
        isShared=False,
        shareToken=None,
        sharedAt=None,
        autoShareExecutions=False,
        isPinned=False,
        isMultiplayer=False,
        visibility=ResourceVisibility.PRIVATE,
        organizationId="org-1",
        teamId="team-1",
    )

    info = ChatSessionInfo.from_db(row)
    assert info.organization_id == "org-1"
    assert info.team_id == "team-1"


def test_chat_session_new_carries_org_team():
    session = ChatSession.new(
        "u1", dry_run=False, organization_id="org-1", team_id="team-1"
    )
    assert session.organization_id == "org-1"
    assert session.team_id == "team-1"

    tenantless = ChatSession.new("u1", dry_run=False)
    assert tenantless.organization_id is None
    assert tenantless.team_id is None


def test_add_tool_call_to_sequenced_row_flags_backfill():
    """Attaching a tool_call to an already-persisted assistant row must set
    the pending-save flag so the next save back-fills toolCalls (baseline path)."""
    session = _make_session_with_messages(
        ChatMessage(role="assistant", content="working...", sequence=42)
    )
    session.add_tool_call_to_current_turn(
        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    )
    assert session.messages[-1].tool_calls_pending_save is True

    fresh = _make_session_with_messages(
        ChatMessage(role="assistant", content="working...")
    )
    fresh.add_tool_call_to_current_turn(
        {"id": "c2", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    )
    assert fresh.messages[-1].tool_calls_pending_save is False


@pytest.mark.asyncio(loop_scope="session")
async def test_backfill_exception_keeps_flag_and_save_survives(
    mocker: MockerFixture,
) -> None:
    """A raising back-fill must not fail the save, and the pending-save flag stays
    set so a later save retries — the retry safety net for the crash case."""
    flushed = ChatMessage(
        role="assistant",
        content="working...",
        sequence=7,
        tool_calls=[
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "f", "arguments": "{}"},
            }
        ],
        tool_calls_pending_save=True,
    )
    session = _make_session_with_messages(flushed)

    mock_db = mocker.MagicMock()
    mock_db.update_chat_session = mocker.AsyncMock()
    mock_db.add_chat_messages_batch = mocker.AsyncMock(return_value=8)
    mock_db.update_chat_message_tool_calls = mocker.AsyncMock(
        side_effect=RuntimeError("db down")
    )
    mocker.patch("backend.copilot.model.chat_db", return_value=mock_db)

    await _save_session_to_db(
        session, existing_message_count=8, skip_existence_check=True
    )

    assert flushed.tool_calls_pending_save is True


@pytest.mark.asyncio(loop_scope="session")
async def test_backfill_partial_failure_clears_only_successes(
    mocker: MockerFixture,
) -> None:
    """Three pending rows fan out concurrently; one raises, one reports
    not-found — only the successful row's flag clears."""

    def _msg(seq: int) -> ChatMessage:
        return ChatMessage(
            role="assistant",
            content=f"m{seq}",
            sequence=seq,
            tool_calls=[
                {
                    "id": f"c{seq}",
                    "type": "function",
                    "function": {"name": "f", "arguments": "{}"},
                }
            ],
            tool_calls_pending_save=True,
        )

    m1, m2, m3 = _msg(1), _msg(2), _msg(3)
    session = _make_session_with_messages(m1, m2, m3)

    async def _by_sequence(session_id: str, sequence: int, tool_calls):
        if sequence == 1:
            return True
        if sequence == 2:
            raise RuntimeError("db down")
        return False

    mock_db = mocker.MagicMock()
    mock_db.update_chat_session = mocker.AsyncMock()
    mock_db.add_chat_messages_batch = mocker.AsyncMock(return_value=4)
    mock_db.update_chat_message_tool_calls = mocker.AsyncMock(side_effect=_by_sequence)
    mocker.patch("backend.copilot.model.chat_db", return_value=mock_db)

    await _save_session_to_db(
        session, existing_message_count=4, skip_existence_check=True
    )

    assert m1.tool_calls_pending_save is False
    assert m2.tool_calls_pending_save is True
    assert m3.tool_calls_pending_save is True
    assert mock_db.update_chat_message_tool_calls.await_count == 3


@pytest.mark.asyncio(loop_scope="session")
async def test_save_session_to_db_backfills_stamps_on_flushed_rows(
    mocker: MockerFixture,
) -> None:
    """An assistant row flushed before end-of-turn stamping gets its
    model/routingSource back-filled on the next save, flag cleared."""
    flushed = ChatMessage(
        role="assistant",
        content="answer",
        sequence=7,
        model="claude-sonnet-4-6",
        routing_source="env",
        stamps_pending_save=True,
    )
    session = _make_session_with_messages(flushed)

    mock_db = mocker.MagicMock()
    mock_db.update_chat_session = mocker.AsyncMock()
    mock_db.add_chat_messages_batch = mocker.AsyncMock(return_value=8)
    mock_db.update_chat_message_stamps = mocker.AsyncMock(return_value=True)
    mocker.patch("backend.copilot.model.chat_db", return_value=mock_db)

    await _save_session_to_db(
        session, existing_message_count=8, skip_existence_check=True
    )

    mock_db.update_chat_message_stamps.assert_awaited_once_with(
        session_id=session.session_id,
        sequence=7,
        model="claude-sonnet-4-6",
        routing_source="env",
        llm_auth_provider=None,
        llm_credential_id=None,
        trace_id=None,
        add_metadata=None,
    )
    assert flushed.stamps_pending_save is False


@pytest.mark.asyncio(loop_scope="session")
async def test_save_session_to_db_persists_the_turn_trace(
    mocker: MockerFixture,
) -> None:
    """The PostHog trace stamped at end of turn reaches the DB
    both on rows flushed mid-turn (back-fill) and on rows inserted by this
    save."""
    flushed = ChatMessage(
        role="assistant",
        content="working on it",
        sequence=7,
        model="claude-sonnet-4-6",
        routing_source="env",
        trace_id="turn-1",
        stamps_pending_save=True,
    )
    unsaved = ChatMessage(
        role="assistant",
        content="done",
        model="claude-sonnet-4-6",
        routing_source="env",
        trace_id="turn-1",
    )
    session = _make_session_with_messages(flushed, unsaved)

    mock_db = mocker.MagicMock()
    mock_db.update_chat_session = mocker.AsyncMock()
    mock_db.add_chat_messages_batch = mocker.AsyncMock(return_value=8)
    mock_db.update_chat_message_stamps = mocker.AsyncMock(return_value=True)
    mocker.patch("backend.copilot.model.chat_db", return_value=mock_db)

    await _save_session_to_db(
        session, existing_message_count=8, skip_existence_check=True
    )

    backfill = mock_db.update_chat_message_stamps.await_args
    assert backfill.kwargs["sequence"] == 7
    assert backfill.kwargs["trace_id"] == "turn-1"
    (inserted,) = mock_db.add_chat_messages_batch.await_args.kwargs["messages"]
    assert inserted["trace_id"] == "turn-1"


@pytest.mark.asyncio(loop_scope="session")
async def test_save_session_to_db_stamp_backfill_failure_keeps_flag(
    mocker: MockerFixture,
) -> None:
    """A failed stamp back-fill keeps the flag set so any later save
    retries — mirror of the tool_calls failure semantics."""
    flushed = ChatMessage(
        role="assistant",
        content="answer",
        sequence=7,
        model="claude-sonnet-4-6",
        routing_source="catalog",
        stamps_pending_save=True,
    )
    session = _make_session_with_messages(flushed)

    mock_db = mocker.MagicMock()
    mock_db.update_chat_session = mocker.AsyncMock()
    mock_db.add_chat_messages_batch = mocker.AsyncMock(return_value=8)
    mock_db.update_chat_message_stamps = mocker.AsyncMock(
        side_effect=RuntimeError("db down")
    )
    mocker.patch("backend.copilot.model.chat_db", return_value=mock_db)

    await _save_session_to_db(
        session, existing_message_count=8, skip_existence_check=True
    )

    assert flushed.stamps_pending_save is True


@pytest.mark.asyncio
async def test_get_or_create_client_chat_session_recovers_create_race(
    mocker: MockerFixture,
) -> None:
    """Two copies of one create race; the loser adopts the winner's row."""
    from backend.util.exceptions import DatabaseError

    from .model import get_or_create_client_chat_session

    existing = ChatSession.new("user-a", dry_run=False, session_id="sid-1")
    get_session = mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        side_effect=[None, existing],
    )
    mocker.patch(
        "backend.copilot.model.create_chat_session",
        new_callable=mocker.AsyncMock,
        side_effect=DatabaseError("duplicate session id"),
    )

    result = await get_or_create_client_chat_session("user-a", "sid-1", dry_run=False)

    assert result is existing
    assert get_session.await_count == 2


@pytest.mark.asyncio
async def test_get_or_create_client_chat_session_reraises_real_db_failure(
    mocker: MockerFixture,
) -> None:
    from backend.util.exceptions import DatabaseError

    from .model import get_or_create_client_chat_session

    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=None,
    )
    mocker.patch(
        "backend.copilot.model.create_chat_session",
        new_callable=mocker.AsyncMock,
        side_effect=DatabaseError("database unavailable"),
    )

    with pytest.raises(DatabaseError, match="database unavailable"):
        await get_or_create_client_chat_session("user-a", "sid-1", dry_run=False)


@pytest.mark.asyncio
async def test_get_or_create_client_chat_session_never_adopts_a_local_pc_session(
    mocker: MockerFixture,
) -> None:
    """Locality is fixed at creation: a Cloud create naming a Local PC chat's
    id is a conflict, not a way back into that machine's folder."""
    from .model import (
        LocalExecutionTargetMetadata,
        SessionIdConflictError,
        get_or_create_client_chat_session,
    )

    existing = ChatSession.new(
        "user-a",
        dry_run=False,
        session_id="sid-1",
        execution_target=LocalExecutionTargetMetadata(
            machine_id="machine-1",
            directory_ref="directory-1",
            allowed_root="/workspace",
            root_fingerprint="a" * 64,
            root_grant="grant-1",
        ),
    )
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=existing,
    )
    create_session = mocker.patch(
        "backend.copilot.model.create_chat_session",
        new_callable=mocker.AsyncMock,
    )

    with pytest.raises(SessionIdConflictError):
        await get_or_create_client_chat_session("user-a", "sid-1", dry_run=False)
    create_session.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_or_create_client_chat_session_refuses_a_different_expert(
    mocker: MockerFixture,
) -> None:
    from .model import SessionIdConflictError, get_or_create_client_chat_session

    existing = ChatSession.new(
        "user-a", dry_run=False, session_id="sid-1", expert_id="expert-a"
    )
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=existing,
    )
    create_session = mocker.patch(
        "backend.copilot.model.create_chat_session",
        new_callable=mocker.AsyncMock,
    )

    with pytest.raises(SessionIdConflictError):
        await get_or_create_client_chat_session(
            "user-a", "sid-1", dry_run=False, expert_id="expert-b"
        )
    create_session.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "persisted",
    [
        {"organization_id": "org-a", "team_id": "team-a"},
        {"organization_id": "org-b", "team_id": "team-a"},
        {"organization_id": "org-b", "team_id": "team-b", "builder_graph_id": "g-1"},
        {"organization_id": "org-b", "team_id": "team-b", "origin": "automation"},
        {"organization_id": "org-b", "team_id": "team-b", "source_platform": "slack"},
        {
            "organization_id": "org-b",
            "team_id": "team-b",
            "delegated_by_session_id": "sid-0",
        },
        {
            "organization_id": "org-b",
            "team_id": "team-b",
            "handed_off_from_expert_id": "expert-0",
        },
        {
            "organization_id": "org-b",
            "team_id": "team-b",
            "delegated_by_expert_id": "expert-0",
        },
    ],
    ids=[
        "other-organization",
        "other-team",
        "builder-bound",
        "automation",
        "external-platform",
        "delegated",
        "handed-off",
        "delegated-by-expert",
    ],
)
async def test_get_or_create_client_chat_session_refuses_a_plain_session_out_of_scope(
    mocker: MockerFixture, persisted: dict[str, str]
) -> None:
    from .model import SessionIdConflictError, get_or_create_client_chat_session

    existing = ChatSession.new("user-a", dry_run=False, session_id="sid-1", **persisted)
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=existing,
    )

    with pytest.raises(SessionIdConflictError):
        await get_or_create_client_chat_session(
            "user-a",
            "sid-1",
            dry_run=False,
            organization_id="org-b",
            team_id="team-b",
        )


@pytest.mark.asyncio
async def test_get_or_create_client_chat_session_refuses_a_race_winner_out_of_scope(
    mocker: MockerFixture,
) -> None:
    from backend.util.exceptions import DatabaseError

    from .model import SessionIdConflictError, get_or_create_client_chat_session

    winner = ChatSession.new(
        "user-a", dry_run=False, session_id="sid-1", organization_id="org-a"
    )
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        side_effect=[None, winner],
    )
    mocker.patch(
        "backend.copilot.model.create_chat_session",
        new_callable=mocker.AsyncMock,
        side_effect=DatabaseError("duplicate session id"),
    )

    with pytest.raises(SessionIdConflictError):
        await get_or_create_client_chat_session(
            "user-a", "sid-1", dry_run=False, organization_id="org-b"
        )


@pytest.mark.asyncio
async def test_get_or_create_client_chat_session_adopts_an_expert_session_in_its_private_tenancy(
    mocker: MockerFixture,
) -> None:
    """Expert sessions are pinned to the expert's private tenancy at create
    time, so a replay from a team context still adopts the same session."""
    from .model import get_or_create_client_chat_session

    existing = ChatSession.new(
        "user-a",
        dry_run=False,
        session_id="sid-1",
        expert_id="expert-a",
        organization_id="personal-org",
    )
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=existing,
    )
    create_session = mocker.patch(
        "backend.copilot.model.create_chat_session",
        new_callable=mocker.AsyncMock,
    )

    result = await get_or_create_client_chat_session(
        "user-a",
        "sid-1",
        dry_run=False,
        organization_id="team-org",
        team_id="team-a",
        expert_id="expert-a",
    )

    assert result is existing
    create_session.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_or_create_client_chat_session_refuses_an_automation_expert_session(
    mocker: MockerFixture,
) -> None:
    from .model import SessionIdConflictError, get_or_create_client_chat_session

    existing = ChatSession.new(
        "user-a",
        dry_run=False,
        session_id="sid-1",
        expert_id="expert-a",
        origin="automation",
    )
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=existing,
    )

    with pytest.raises(SessionIdConflictError):
        await get_or_create_client_chat_session(
            "user-a", "sid-1", dry_run=False, expert_id="expert-a"
        )


@pytest.mark.asyncio
async def test_get_or_create_client_chat_session_creates_with_the_picked_mode(
    mocker: MockerFixture,
) -> None:
    from .model import get_or_create_client_chat_session

    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=None,
    )
    create = mocker.patch(
        "backend.copilot.model.create_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=ChatSession.new("user-a", dry_run=False, session_id="sid-1"),
    )

    await get_or_create_client_chat_session(
        "user-a", "sid-1", dry_run=False, autopilot_mode="ask_first"
    )

    assert create.await_args.kwargs["autopilot_mode"] == "ask_first"


@pytest.mark.asyncio
async def test_get_or_create_client_chat_session_adoption_keeps_the_stored_mode(
    mocker: MockerFixture,
) -> None:
    """A replay never rewrites the mode the session started on, whatever the
    replay asks for."""
    from .model import get_or_create_client_chat_session

    existing = ChatSession.new(
        "user-a",
        dry_run=False,
        session_id="sid-1",
        expert_id="expert-a",
        autopilot_mode="ask_first",
    )
    mocker.patch(
        "backend.copilot.model.get_chat_session",
        new_callable=mocker.AsyncMock,
        return_value=existing,
    )
    create = mocker.patch(
        "backend.copilot.model.create_chat_session", new_callable=mocker.AsyncMock
    )

    result = await get_or_create_client_chat_session(
        "user-a",
        "sid-1",
        dry_run=False,
        expert_id="expert-a",
        autopilot_mode="unsupervised",
    )

    assert result is existing
    assert result.metadata.autopilot_mode == "ask_first"
    create.assert_not_awaited()


def _mock_delete_dependencies(mocker: MockerFixture, *, deleted: bool):
    db = mocker.MagicMock()
    db.delete_chat_session = mocker.AsyncMock(return_value=deleted)
    mocker.patch("backend.copilot.model.chat_db", return_value=db)
    redis = mocker.MagicMock()
    redis.delete = mocker.AsyncMock()
    mocker.patch(
        "backend.copilot.model.get_redis_async",
        new=mocker.AsyncMock(return_value=redis),
    )
    release = asyncio.Event()

    async def wait_for_release(*_args, **_kwargs):
        await release.wait()

    close_browser = mocker.patch(
        "backend.copilot.tools.agent_browser.close_browser_session",
        new=mocker.AsyncMock(side_effect=wait_for_release),
    )
    delete_embedding = mocker.patch(
        "backend.copilot.chat_session_embeddings.delete_chat_session_embedding",
        new=mocker.AsyncMock(side_effect=wait_for_release),
    )
    delete_transcript = mocker.patch(
        "backend.copilot.session_files.delete_transcript",
        new=mocker.AsyncMock(side_effect=wait_for_release),
    )
    return redis, release, close_browser, delete_embedding, delete_transcript


@pytest.mark.asyncio
async def test_delete_chat_session_returns_before_cleanup_finishes(
    mocker: MockerFixture,
) -> None:
    redis, release, close_browser, delete_embedding, delete_transcript = (
        _mock_delete_dependencies(mocker, deleted=True)
    )
    spawn = mocker.spy(chat_model, "spawn_background_task")
    redis_started = asyncio.Event()
    redis_release = asyncio.Event()

    async def wait_for_redis_delete(*_args, **_kwargs):
        redis_started.set()
        await redis_release.wait()

    redis.delete.side_effect = wait_for_redis_delete

    delete_task = asyncio.create_task(delete_chat_session("sess-1", "user-1"))
    await asyncio.wait_for(redis_started.wait(), 1)
    assert not delete_task.done()
    redis_release.set()
    deleted = await asyncio.wait_for(delete_task, 1)

    assert deleted is True
    redis.delete.assert_awaited_once()
    release.set()
    await asyncio.wait_for(asyncio.gather(*spawn.spy_return_list), 1)
    delete_embedding.assert_awaited_once_with("sess-1", "user-1")
    delete_transcript.assert_awaited_once_with("user-1", "sess-1")
    close_browser.assert_awaited_once_with(
        "sess-1", user_id="user-1", deleted_session_scope=(None, None)
    )


@pytest.mark.asyncio
async def test_delete_chat_session_survives_a_session_file_it_cannot_delete(
    mocker: MockerFixture,
) -> None:
    _redis, release, _close, _embedding, delete_transcript = _mock_delete_dependencies(
        mocker, deleted=True
    )
    delete_transcript.side_effect = RuntimeError("bucket unreachable")
    spawn = mocker.spy(chat_model, "spawn_background_task")
    release.set()

    assert await delete_chat_session("sess-1", "user-1") is True
    results = await asyncio.wait_for(
        asyncio.gather(*spawn.spy_return_list, return_exceptions=True), 30
    )

    delete_transcript.assert_awaited_once_with("user-1", "sess-1")
    assert not [r for r in results if isinstance(r, BaseException)]


@pytest.mark.asyncio
async def test_delete_chat_session_not_found_runs_no_cleanup(
    mocker: MockerFixture,
) -> None:
    redis, _release, close_browser, delete_embedding, delete_transcript = (
        _mock_delete_dependencies(mocker, deleted=False)
    )

    deleted = await delete_chat_session("sess-missing", "user-1")

    assert deleted is False
    redis.delete.assert_not_called()
    close_browser.assert_not_called()
    delete_embedding.assert_not_called()
    delete_transcript.assert_not_called()


def _mock_session_creation(
    mocker: MockerFixture, *, flag_on: bool, expert_default: str | None = None
) -> tuple[MagicMock, MagicMock]:
    mock_experts_db = mocker.MagicMock()
    mock_experts_db.resolve_private_expert_tenancy = mocker.AsyncMock(
        return_value=("personal-org", "personal-team")
    )
    mock_experts_db.get_autopilot_mode = mocker.AsyncMock(return_value=expert_default)
    mock_chat_db = mocker.MagicMock()
    mock_chat_db.create_chat_session = mocker.AsyncMock(side_effect=_stored_as_asked)
    mocker.patch("backend.copilot.model.experts_db", return_value=mock_experts_db)
    mocker.patch("backend.copilot.model.chat_db", return_value=mock_chat_db)
    mocker.patch(
        "backend.copilot.model.cache_chat_session", new_callable=mocker.AsyncMock
    )
    mocker.patch(
        "backend.copilot.model.is_feature_enabled",
        new_callable=mocker.AsyncMock,
        return_value=flag_on,
    )
    return mock_experts_db, mock_chat_db


@pytest.mark.asyncio(loop_scope="session")
async def test_a_new_expert_thread_starts_on_the_experts_default_mode(
    mocker: MockerFixture,
) -> None:
    mock_experts_db, mock_chat_db = _mock_session_creation(
        mocker, flag_on=True, expert_default="ask_first"
    )

    session = await create_chat_session("owner-1", dry_run=False, expert_id="e-1")

    assert session.metadata.autopilot_mode == "ask_first"
    mock_experts_db.get_autopilot_mode.assert_awaited_once_with("owner-1", "e-1")
    stored = mock_chat_db.create_chat_session.await_args.kwargs["metadata"]
    assert stored.autopilot_mode == "ask_first"


@pytest.mark.asyncio(loop_scope="session")
async def test_an_explicit_mode_beats_the_experts_default(
    mocker: MockerFixture,
) -> None:
    mock_experts_db, _ = _mock_session_creation(
        mocker, flag_on=True, expert_default="ask_first"
    )

    session = await create_chat_session(
        "owner-1", dry_run=False, expert_id="e-1", autopilot_mode="unsupervised"
    )

    assert session.metadata.autopilot_mode == "unsupervised"
    mock_experts_db.get_autopilot_mode.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_an_expert_without_a_default_leaves_the_platform_default(
    mocker: MockerFixture,
) -> None:
    _mock_session_creation(mocker, flag_on=True, expert_default=None)

    session = await create_chat_session("owner-1", dry_run=False, expert_id="e-1")

    assert session.metadata.autopilot_mode is None


@pytest.mark.asyncio(loop_scope="session")
async def test_a_plain_chat_never_consults_the_flag_or_an_expert(
    mocker: MockerFixture,
) -> None:
    mock_experts_db, _ = _mock_session_creation(mocker, flag_on=True)
    flag = mocker.patch(
        "backend.copilot.model.is_feature_enabled", new_callable=mocker.AsyncMock
    )

    session = await create_chat_session("owner-1", dry_run=False)

    assert session.metadata.autopilot_mode is None
    flag.assert_not_awaited()
    mock_experts_db.get_autopilot_mode.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_the_stored_default_is_ignored_while_the_flag_is_off(
    mocker: MockerFixture,
) -> None:
    mock_experts_db, _ = _mock_session_creation(
        mocker, flag_on=False, expert_default="unsupervised"
    )

    session = await create_chat_session(
        "owner-1", dry_run=False, expert_id="e-1", autopilot_mode="ask_first"
    )

    assert session.metadata.autopilot_mode is None
    mock_experts_db.get_autopilot_mode.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_an_automation_session_never_reads_the_experts_default(
    mocker: MockerFixture,
) -> None:
    """Routines and block-opened sessions are not gated, so the default
    chosen for web chats must not be looked up for them."""
    mock_experts_db, _ = _mock_session_creation(
        mocker, flag_on=True, expert_default="ask_first"
    )

    session = await create_chat_session(
        "owner-1", dry_run=False, expert_id="e-1", origin="automation"
    )

    assert session.metadata.autopilot_mode is None
    mock_experts_db.get_autopilot_mode.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_an_inherited_mode_is_stored_as_is_without_the_flag_or_a_lookup(
    mocker: MockerFixture,
) -> None:
    """Delegation hands over a constraint, not a pick: it survives the flag
    being off and never re-reads the expert, so a default written to the
    expert in between cannot loosen the thread."""
    mock_experts_db, _ = _mock_session_creation(
        mocker, flag_on=False, expert_default="unsupervised"
    )
    flag = mocker.patch(
        "backend.copilot.model.is_feature_enabled", new_callable=mocker.AsyncMock
    )

    session = await create_chat_session(
        "owner-1",
        dry_run=False,
        expert_id="e-1",
        inherited_autopilot_mode="ask_first",
    )

    assert session.metadata.autopilot_mode == "ask_first"
    flag.assert_not_awaited()
    mock_experts_db.get_autopilot_mode.assert_not_awaited()


def _folder(folder_id: str) -> LocalFolderGrant:
    return LocalFolderGrant(
        folder_id=folder_id,
        directory_ref=f"directory-{folder_id}",
        allowed_root=f"/work/{folder_id}",
        root_fingerprint="c" * 64,
        root_grant=f"grant-{folder_id}",
    )


def _local_pc_chat() -> ChatSession:
    return ChatSession.new(
        "user-1",
        dry_run=False,
        execution_target=LocalExecutionTargetMetadata(
            machine_id="machine-1",
            directory_ref="dir-1",
            allowed_root="/work/one",
            root_fingerprint="a" * 64,
            root_grant="grant-1",
        ),
    )


@pytest.mark.asyncio
async def test_a_cache_fill_that_overlapped_a_folder_add_does_not_keep_the_old_list(
    mocker: MockerFixture,
) -> None:
    """The fill read the database before the add committed and wrote the cache
    after the add looked for an entry. The list is read again, and the stale
    entry is dropped."""
    session = _local_pc_chat()
    added = _folder("f1")
    mocker.patch.object(
        chat_model, "chat_db"
    ).return_value.get_chat_session_metadata = mocker.AsyncMock(
        return_value=SimpleNamespace(
            metadata=ChatSessionMetadata(local_folders=[added])
        )
    )
    invalidate = mocker.patch.object(
        chat_model, "invalidate_session_cache", new=mocker.AsyncMock()
    )

    settled = await chat_model._settle_folders_after_cache_fill(session)

    assert settled.metadata.local_folders == [added]
    invalidate.assert_awaited_once_with(session.session_id)


@pytest.mark.asyncio
async def test_a_chat_with_no_computer_is_not_read_twice(
    mocker: MockerFixture,
) -> None:
    read = mocker.patch.object(chat_model, "chat_db")
    session = chat_model.ChatSession.new("user-1", dry_run=False)

    assert await chat_model._settle_folders_after_cache_fill(session) is session
    read.assert_not_called()


@pytest.mark.asyncio
async def test_a_cache_fill_with_the_current_folders_is_left_alone(
    mocker: MockerFixture,
) -> None:
    session = _local_pc_chat()
    mocker.patch.object(
        chat_model, "chat_db"
    ).return_value.get_chat_session_metadata = mocker.AsyncMock(
        return_value=SimpleNamespace(metadata=ChatSessionMetadata())
    )
    invalidate = mocker.patch.object(
        chat_model, "invalidate_session_cache", new=mocker.AsyncMock()
    )

    assert await chat_model._settle_folders_after_cache_fill(session) is session
    invalidate.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_each_save_mints_its_own_ids_for_messages_without_one(
    mocker: MockerFixture,
) -> None:
    """A message with no id of its own is sent under an id minted for that
    save, never kept on it: saved again after a failed save, it goes under
    another. A batch's resend is told by its ids alone
    (`add_chat_messages_batch`), so a later save under the same ids would be
    answered as the failed one's resend, and save nothing."""
    session = ChatSession.new(user_id="user-1", dry_run=False)
    message = ChatMessage(role="user", content="hi")
    session.messages = [message]
    db = mocker.MagicMock(
        get_chat_session_metadata=mocker.AsyncMock(return_value=mocker.MagicMock()),
        update_chat_session=mocker.AsyncMock(),
        add_chat_messages_batch=mocker.AsyncMock(
            side_effect=[RuntimeError("the save failed"), 0]
        ),
    )
    mocker.patch("backend.copilot.model.chat_db", return_value=db)

    with pytest.raises(RuntimeError, match="the save failed"):
        await _save_session_to_db(session, 0)
    await _save_session_to_db(session, 0)

    sent = [
        call.kwargs["messages"][0]["id"]
        for call in db.add_chat_messages_batch.await_args_list
    ]
    assert len(sent) == 2 and None not in sent
    assert sent[0] != sent[1]
    assert message.id is None


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("refused", ["tool calls", "stamps"])
async def test_a_refused_back_fill_leaves_its_message_pending(
    mocker: MockerFixture, refused: str
) -> None:
    """A message saved mid-turn gets its tool calls and stamps back-filled
    by a later save. One the database manager refuses, the workspace's
    access gone, leaves the message's flag set, so a save once access is back
    tries again; the other, answered, clears its own."""
    from backend.data.scoped_writes import ScopedWriteRefused

    session = ChatSession.new(user_id="user-1", dry_run=False)
    message = ChatMessage(role="assistant", content="hi", sequence=0)
    message.tool_calls = [{"id": "call-1", "type": "function"}]
    message.tool_calls_pending_save = True
    message.stamps_pending_save = True
    session.messages = [message]

    def answered(write: str) -> Any:
        if write == refused:
            return mocker.AsyncMock(
                side_effect=ScopedWriteRefused("workspace_access_revoked")
            )
        return mocker.AsyncMock(return_value=True)

    db = mocker.MagicMock(
        get_chat_session_metadata=mocker.AsyncMock(return_value=mocker.MagicMock()),
        update_chat_session=mocker.AsyncMock(),
        update_chat_message_tool_calls=answered("tool calls"),
        update_chat_message_stamps=answered("stamps"),
    )
    mocker.patch("backend.copilot.model.chat_db", return_value=db)

    await _save_session_to_db(session, 1)

    assert {
        "tool calls": message.tool_calls_pending_save,
        "stamps": message.stamps_pending_save,
    } == {"tool calls": refused == "tool calls", "stamps": refused == "stamps"}


@pytest.mark.asyncio
async def test_folder_notice_cache_write_needs_the_session_lock(
    mocker: MockerFixture,
) -> None:
    @asynccontextmanager
    async def unavailable_lock(_session_id: str):
        yield False

    db = mocker.MagicMock()
    db.update_chat_session_folder_notice_roots = mocker.AsyncMock()
    mocker.patch("backend.copilot.model.chat_db", return_value=db)
    mocker.patch("backend.copilot.model._get_session_lock", new=unavailable_lock)
    evict = mocker.patch(
        "backend.copilot.model.invalidate_session_cache", mocker.AsyncMock()
    )

    with pytest.raises(RedisError, match="folder-notice"):
        await chat_model.record_folder_notice_roots("session-1", "user-1", ["/work"])

    db.update_chat_session_folder_notice_roots.assert_not_awaited()
    evict.assert_awaited_once_with("session-1")
