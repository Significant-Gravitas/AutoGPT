"""Unit tests for turn_queue: per-user FIFO queue layered over
ChatSession.chatStatus.

DB access is mocked via the ``backend.copilot.turn_queue.chat_db``
indirection — same accessor pattern the executor subprocess uses to
RPC into ``DatabaseManager``. Patching the accessor avoids reaching
for Prisma directly while still exercising the queue's branching.
"""

import asyncio
import logging
import sys
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from prisma.errors import UniqueViolationError

from backend.copilot import turn_queue
from backend.copilot.gate import held
from backend.copilot.model import ChatMessage as PydanticChatMessage
from backend.copilot.model import ChatSessionInfo
from backend.copilot.offers import EntitlementUnavailable
from backend.copilot.permissions import ALL_TOOL_NAMES, CopilotPermissions
from backend.copilot.service import EmptyUserMessage
from backend.copilot.tree import TREE_KEY, TreeRefusal, TurnEnvelope
from backend.copilot.trial_cost_context import TrialCostContext
from backend.copilot.turn_queue import TurnCheck
from backend.data.acting_for import ACTING_FOR_HEADER, ActingFor, acting_for_headers
from backend.data.db_accessors import LiveResourceAccessRevoked
from backend.util import posthog_client
from backend.util.entitlements import EntitlementVerdict

_COST_CONTEXT = TrialCostContext(user_id="u1", trial_id=None)


class _NoopAsyncCM:
    """Stand-in for the Redis NX session lock context manager."""

    async def __aenter__(self):
        return True

    async def __aexit__(self, *exc):
        return None


@pytest.fixture(autouse=True)
def allow_live_resource_access(monkeypatch: pytest.MonkeyPatch) -> None:
    scope_db = MagicMock(has_live_resource_access=AsyncMock(return_value=True))
    monkeypatch.setattr(turn_queue, "credit_db", lambda: scope_db)
    monkeypatch.setattr(turn_queue, "require_exact_chat_session_scope", AsyncMock())


class _UnheldLock(_NoopAsyncCM):
    """The session lock as Redis down or a timed-out acquire leaves it."""

    async def __aenter__(self):
        return False


def _pyd_message(**overrides) -> PydanticChatMessage:
    """Build a Pydantic ChatMessage with sensible defaults."""
    base = {
        "id": "msg-1",
        "role": "user",
        "content": "hello",
        "session_id": "s1",
        "metadata": None,
        "created_at": datetime.now(timezone.utc),
        "sequence": 1,
    }
    base.update(overrides)
    base["metadata"] = {
        "cost_context": _COST_CONTEXT.model_dump(mode="json"),
        **(base["metadata"] or {}),
    }
    return PydanticChatMessage(**base)


def _queued_row(session_id: str = "s1", title: str | None = "T") -> ChatSessionInfo:
    """A row as ``list_chat_sessions_by_status`` returns it to the dispatcher."""
    now = datetime.now(timezone.utc)
    return ChatSessionInfo(
        session_id=session_id,
        user_id="u1",
        title=title,
        usage=[],
        started_at=now,
        updated_at=now,
    )


# A queued child's stored envelope.
_CHILD = {"tree_id": "t1", "depth": 1}


@pytest.fixture(autouse=True)
def no_tree_reopen(monkeypatch):
    """Promotion of a background row reopens an expired tree through the
    ledger and the user's ceiling, which the real-database handoff suite
    covers; here the ledger is not the subject."""
    monkeypatch.setattr(turn_queue, "reopen_closed_tree", AsyncMock())


@pytest.fixture(autouse=True)
def no_session_lock():
    """The Redis session lock is the DB tests' to exercise."""
    with patch.object(turn_queue, "_get_session_lock", return_value=_NoopAsyncCM()):
        yield


@pytest.fixture(autouse=True)
def tracked_message(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    tracker = MagicMock()
    monkeypatch.setattr(turn_queue, "track_user_message", tracker)
    return tracker


@pytest.fixture(autouse=True)
def cost_context(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        turn_queue, "capture_org_cost_context", AsyncMock(return_value=_COST_CONTEXT)
    )


# ── enqueue_turn payload encoding ──────────────────────────────────────


@pytest.mark.asyncio
async def test_enqueue_turn_packs_metadata_into_metadata_payload() -> None:
    """Non-message dispatch params (file_ids, model, permissions,
    context, request_arrival_at) land in the ChatMessage row's
    ``metadata`` JSONB so the dispatcher can replay the original turn
    shape later."""
    db = MagicMock()
    db.get_next_sequence = AsyncMock(return_value=42)
    db.add_chat_message = AsyncMock(return_value=_pyd_message(sequence=42))
    db.update_chat_session_status = AsyncMock(return_value=True)
    with (
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "_get_session_lock", return_value=_NoopAsyncCM()),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
    ):
        await turn_queue.enqueue_turn(
            user_id="u1",
            session_id="s1",
            organization_id=None,
            team_id=None,
            message="hello",
            message_id="msg-1",
            message_metadata={"hidden": True, "kind": "expert_kickoff"},
            context={"url": "https://example.com", TREE_KEY: "somebody-elses"},
            file_ids=["f1", "f2"],
            model="advanced",
            permissions={"tool_filter": "allow"},
            request_arrival_at=123.45,
        )
    kwargs = db.add_chat_message.call_args.kwargs
    assert kwargs["session_id"] == "s1"
    assert kwargs["sequence"] == 42
    metadata = kwargs["metadata"]
    assert metadata["context"] == {
        "url": "https://example.com",
        TREE_KEY: "somebody-elses",
    }
    # The page's context is the sender's to fill. The turn's tree is not.
    assert TREE_KEY not in metadata
    assert metadata["file_ids"] == ["f1", "f2"]
    assert "mode" not in metadata
    assert metadata["model"] == "advanced"
    assert metadata["llm_auth_provider"] == "platform"
    assert metadata["permissions"] == {"tool_filter": "allow"}
    assert metadata["request_arrival_at"] == 123.45
    assert metadata["hidden"] is True
    assert metadata["kind"] == "expert_kickoff"
    # Session is flipped idle → queued.
    db.update_chat_session_status.assert_awaited_once_with(
        session_id="s1", expect_status="idle", status="queued", user_id="u1"
    )


@pytest.mark.asyncio
async def test_enqueue_turn_records_an_impersonated_turn() -> None:
    db = MagicMock()
    db.get_next_sequence = AsyncMock(return_value=1)
    db.add_chat_message = AsyncMock(return_value=_pyd_message())
    db.update_chat_session_status = AsyncMock(return_value=True)
    with (
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "count_inflight_turns", new=AsyncMock(return_value=0)),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
    ):
        await turn_queue.try_enqueue_turn(
            user_id="u1",
            inflight_cap=15,
            session_id="s1",
            organization_id=None,
            team_id=None,
            message="hello",
            impersonated=True,
        )
    assert db.add_chat_message.call_args.kwargs["metadata"]["impersonated"] is True


@pytest.mark.asyncio
async def test_enqueue_turn_includes_default_transport_and_attribution() -> None:
    """A turn with no extra params persists transport and usage attribution."""
    db = MagicMock()
    db.get_next_sequence = AsyncMock(return_value=1)
    db.add_chat_message = AsyncMock(return_value=_pyd_message())
    db.update_chat_session_status = AsyncMock(return_value=True)
    with (
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "_get_session_lock", return_value=_NoopAsyncCM()),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
    ):
        await turn_queue.enqueue_turn(
            user_id="u1",
            session_id="s1",
            organization_id=None,
            team_id=None,
            message="hello",
        )
    assert db.add_chat_message.call_args.kwargs["metadata"] == {
        "llm_auth_provider": "platform",
        "cost_context": _COST_CONTEXT.model_dump(mode="json"),
    }


_WITH_BLOCK = "<user_context>\nA note.\n</user_context>\n\nhello"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("is_user_message", "stored"),
    [(True, "hello"), (False, _WITH_BLOCK)],
    ids=["user row", "other row"],
)
async def test_a_queued_message_is_stored_as_the_engines_will_read_it(
    is_user_message: bool, stored: str
) -> None:
    """Promotion replays the stored row as the turn's message, and later turns
    replay it as history, so a user row gets the same input normalisation as a
    message that starts its own turn. Any other row is stored as given."""
    db = MagicMock()
    db.get_next_sequence = AsyncMock(return_value=1)
    db.add_chat_message = AsyncMock(return_value=_pyd_message())
    db.update_chat_session_status = AsyncMock(return_value=True)
    with (
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
    ):
        await turn_queue.enqueue_turn(
            user_id="u1",
            session_id="s1",
            organization_id=None,
            team_id=None,
            message=_WITH_BLOCK,
            is_user_message=is_user_message,
        )

    assert db.add_chat_message.call_args.kwargs["content"].strip() == stored


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("is_user_message", "author"),
    [(True, "u1"), (False, None)],
    ids=["user row", "other row"],
)
async def test_a_queued_message_names_who_sent_it(
    is_user_message: bool, author: str | None
) -> None:
    """A queued user row is its sender's, as one the chat route saves is, so
    in a chat others take part in it says whose turn it starts. Any other
    row has no author."""
    db = MagicMock()
    db.get_next_sequence = AsyncMock(return_value=1)
    db.add_chat_message = AsyncMock(return_value=_pyd_message())
    db.update_chat_session_status = AsyncMock(return_value=True)
    with (
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
    ):
        await turn_queue.enqueue_turn(
            user_id="u1",
            session_id="s1",
            organization_id=None,
            team_id=None,
            message="hello",
            is_user_message=is_user_message,
        )

    assert db.add_chat_message.call_args.kwargs.get("author_user_id") == author


@pytest.mark.asyncio
async def test_a_queued_user_message_with_nothing_of_its_own_writes_no_row() -> None:
    db = MagicMock()
    db.get_next_sequence = AsyncMock(return_value=1)
    db.add_chat_message = AsyncMock(return_value=_pyd_message())
    db.update_chat_session_status = AsyncMock(return_value=True)
    with (
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        pytest.raises(EmptyUserMessage),
    ):
        await turn_queue.enqueue_turn(
            user_id="u1",
            session_id="s1",
            organization_id=None,
            team_id=None,
            message="<user_context>\nA note.\n</user_context>",
        )

    db.add_chat_message.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error_data",
    [
        {
            "user_facing_error": {
                "message": "Unique constraint failed on the fields: (`id`)",
                "error_code": "P2002",
                "meta": {"target": ["id"]},
            }
        },
        # Through the database manager's RPC only the message survives.
        {
            "user_facing_error": {
                "message": "Unique constraint failed on the fields: (`id`)"
            }
        },
    ],
    ids=["local", "rpc"],
)
async def test_enqueue_turn_treats_duplicate_message_pk_as_already_queued(
    error_data: dict,
) -> None:
    db = MagicMock()
    db.get_next_sequence = AsyncMock(return_value=1)
    db.add_chat_message = AsyncMock(side_effect=UniqueViolationError(error_data))
    db.update_chat_session_status = AsyncMock()
    invalidate = AsyncMock()
    with (
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "_get_session_lock", return_value=_NoopAsyncCM()),
        patch.object(turn_queue, "invalidate_session_cache", new=invalidate),
    ):
        result = await turn_queue.enqueue_turn(
            user_id="u1",
            session_id="s1",
            organization_id=None,
            team_id=None,
            message="kickoff",
            message_id="same-id",
        )

    assert result is None
    db.update_chat_session_status.assert_not_awaited()
    invalidate.assert_not_awaited()


@pytest.mark.asyncio
async def test_enqueue_turn_rejects_revoked_workspace_before_any_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = MagicMock()
    db.get_next_sequence = AsyncMock()
    db.add_chat_message = AsyncMock()
    db.update_chat_session_status = AsyncMock()
    lock = MagicMock(return_value=_NoopAsyncCM())
    denied = MagicMock(has_live_resource_access=AsyncMock(return_value=False))
    monkeypatch.setattr(turn_queue, "credit_db", lambda: denied)
    monkeypatch.setattr(turn_queue, "chat_db", lambda: db)
    monkeypatch.setattr(turn_queue, "_get_session_lock", lock)

    with pytest.raises(LiveResourceAccessRevoked):
        await turn_queue.enqueue_turn(
            user_id="u1",
            session_id="s1",
            organization_id="org-1",
            team_id="team-1",
            message="blocked",
        )

    lock.assert_not_called()
    db.get_next_sequence.assert_not_awaited()
    db.add_chat_message.assert_not_awaited()
    db.update_chat_session_status.assert_not_awaited()


@pytest.mark.asyncio
async def test_enqueue_turn_checks_access_then_writes_acting_for_the_user(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A check first; then the row and the status flip are
    sent acting for the user there, so the database manager checks the row in
    the call that writes it (`backend.data.acting_for`)."""
    sent: list[tuple[str, dict[str, str]]] = []

    async def add_message(**_kwargs):
        sent.append(("row", acting_for_headers()))
        return _pyd_message()

    async def update_status(**_kwargs):
        sent.append(("flip", acting_for_headers()))
        return True

    check = AsyncMock(return_value=True)
    db = MagicMock()
    db.get_next_sequence = AsyncMock(return_value=1)
    db.add_chat_message = AsyncMock(side_effect=add_message)
    db.update_chat_session_status = AsyncMock(side_effect=update_status)
    monkeypatch.setattr(
        turn_queue, "credit_db", lambda: MagicMock(has_live_resource_access=check)
    )
    monkeypatch.setattr(turn_queue, "chat_db", lambda: db)
    monkeypatch.setattr(
        turn_queue, "_get_session_lock", lambda _session_id: _NoopAsyncCM()
    )
    monkeypatch.setattr(turn_queue, "invalidate_session_cache", AsyncMock())

    await turn_queue.enqueue_turn(
        user_id="u1",
        session_id="s1",
        organization_id="org-1",
        team_id="team-1",
        message="allowed",
    )

    scope = {
        ACTING_FOR_HEADER: ActingFor(
            user_id="u1", organization_id="org-1", team_id="team-1", access="execute"
        ).model_dump_json()
    }
    check.assert_awaited_once_with("u1", "org-1", "team-1", "execute")
    assert (sent, acting_for_headers()) == ([("row", scope), ("flip", scope)], {})


@pytest.mark.asyncio
async def test_enqueue_turn_rejects_scope_mismatch_before_any_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = MagicMock()
    db.get_next_sequence = AsyncMock()
    db.add_chat_message = AsyncMock()
    db.update_chat_session_status = AsyncMock()
    lock = MagicMock(return_value=_NoopAsyncCM())
    monkeypatch.setattr(
        turn_queue,
        "require_exact_chat_session_scope",
        AsyncMock(side_effect=LiveResourceAccessRevoked("workspace_access_revoked")),
    )
    monkeypatch.setattr(turn_queue, "chat_db", lambda: db)
    monkeypatch.setattr(turn_queue, "_get_session_lock", lock)

    with pytest.raises(LiveResourceAccessRevoked):
        await turn_queue.enqueue_turn(
            user_id="u1",
            session_id="s1",
            organization_id=None,
            team_id=None,
            message="wrong scope",
        )

    lock.assert_not_called()
    db.add_chat_message.assert_not_awaited()
    db.update_chat_session_status.assert_not_awaited()


# ── cancel_queued_turn ─────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_cancel_queued_turn_returns_true_and_invalidates_cache() -> None:
    """A successful cancel flips the session ``queued`` → ``idle`` and
    invalidates the session cache so the frontend drops the badge."""
    db = MagicMock()
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.get_queued_chat_message = AsyncMock(return_value=None)
    invalidate = AsyncMock()
    with (
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "invalidate_session_cache", new=invalidate),
    ):
        ok = await turn_queue.cancel_queued_turn(user_id="u1", session_id="s1")
    assert ok is True
    invalidate.assert_awaited_once_with("s1")
    db.update_chat_session_status.assert_awaited_once_with(
        session_id="s1",
        expect_status="queued",
        status="idle",
        user_id="u1",
    )


@pytest.mark.asyncio
async def test_cancel_queued_turn_returns_false_when_not_owned_or_not_queued() -> None:
    db = MagicMock()
    db.update_chat_session_status = AsyncMock(return_value=False)
    db.get_queued_chat_message = AsyncMock(
        return_value=_pyd_message(metadata={"envelope": _CHILD})
    )
    release = AsyncMock()
    with (
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "release_turn", new=release),
    ):
        ok = await turn_queue.cancel_queued_turn(user_id="u1", session_id="s1")
    assert ok is False
    release.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metadata, released",
    [
        ({"envelope": _CHILD, "envelope_tree_id": "t1"}, True),
        ({"envelope": {"depth": "deep"}, "envelope_tree_id": "t1"}, True),
        # A wake carries the node of the turn that held its call, not its own.
        ({"envelope": _CHILD, held._WAKE_KEY: True}, False),
        (None, False),
    ],
    ids=["child", "child-unreadable", "wake", "typed"],
)
async def test_cancelling_a_queued_turn_returns_only_a_childs_node(
    metadata: dict | None, released: bool
) -> None:
    """A cancelled child also gets the note its waiter reads; nothing else does."""
    db = MagicMock()
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.get_queued_chat_message = AsyncMock(return_value=_pyd_message(metadata=metadata))
    db.get_next_sequence = AsyncMock(return_value=2)
    db.add_chat_message = AsyncMock()
    release = AsyncMock()
    with (
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        patch.object(turn_queue, "release_turn", new=release),
    ):
        assert await turn_queue.cancel_queued_turn(user_id="u1", session_id="s1")
    if released:
        release.assert_awaited_once_with(TurnEnvelope.model_validate(_CHILD))
        note = db.add_chat_message.await_args.kwargs
        assert (note["role"], note["content"]) == (
            "assistant",
            turn_queue.TURN_CANCELLED,
        )
        # Named, so whoever delegated the task can tell the note is about it.
        assert note["metadata"] == {
            turn_queue._REFUSED_KEY: True,
            TREE_KEY: _CHILD["tree_id"],
        }
    else:
        release.assert_not_awaited()
        db.add_chat_message.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("flipped", [True, False], ids=["cancelled", "not-queued"])
async def test_a_queued_turn_cancelled_before_it_started_is_logged(
    caplog: pytest.LogCaptureFixture, flipped: bool
) -> None:
    db = MagicMock()
    db.update_chat_session_status = AsyncMock(return_value=flipped)
    db.get_queued_chat_message = AsyncMock(
        return_value=_pyd_message(metadata={"envelope": _CHILD})
    )
    db.get_next_sequence = AsyncMock(return_value=2)
    db.add_chat_message = AsyncMock()
    with (
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        patch.object(turn_queue, "release_turn", new=AsyncMock()),
        caplog.at_level(logging.INFO, logger=turn_queue.logger.name),
    ):
        await turn_queue.cancel_queued_turn(user_id="u1", session_id="s1")

    lines = [
        r for r in caplog.records if "cancelled before it started" in r.getMessage()
    ]
    if flipped:
        assert [(r.levelno, r.getMessage()) for r in lines] == [
            (
                logging.INFO,
                "cancel_queued_turn: session=s1 user=u1 cancelled before it "
                "started, spawned=True",
            )
        ]
    else:
        assert lines == []


@pytest.mark.asyncio
@pytest.mark.parametrize("started", [True, False], ids=["started", "refused"])
async def test_a_queued_sub_session_that_starts_is_logged(
    caplog: pytest.LogCaptureFixture, started: bool
) -> None:
    head = _queued_row("child")
    head.metadata.delegated_by_session_id = "parent"
    head.metadata.llm_auth_provider = "codex"
    db = MagicMock()
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.get_queued_chat_message = AsyncMock(
        return_value=_pyd_message(metadata={"envelope": _CHILD})
    )
    dispatched = AsyncMock(
        side_effect=None if started else TreeRefusal("This tree has closed.")
    )
    with (
        patch.object(
            turn_queue, "list_queued_sessions", new=AsyncMock(side_effect=[[head], []])
        ),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "has_codex_access", new=AsyncMock(return_value=True)),
        patch.object(
            turn_queue, "claim_queued_session", new=AsyncMock(return_value="admitted")
        ),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        patch.object(turn_queue, "append_and_save_message", new=AsyncMock()),
        patch.object(turn_queue, "release_turn", new=AsyncMock()),
        patch("backend.copilot.executor.utils.dispatch_turn", new=dispatched),
        caplog.at_level(logging.INFO, logger=turn_queue.logger.name),
    ):
        assert await turn_queue.dispatch_next_for_user("u1") is started

    lines = [r for r in caplog.records if "started queued" in r.getMessage()]
    if started:
        turn_id = dispatched.await_args.kwargs["turn_id"]
        assert [(r.levelno, r.getMessage()) for r in lines] == [
            (
                logging.INFO,
                f"dispatch_next_for_user: started queued session=child user=u1 "
                f"turn={turn_id} sub_work=True",
            )
        ]
    else:
        assert lines == []


@pytest.mark.asyncio
async def test_a_queued_child_keeps_its_tree_apart_from_its_envelope() -> None:
    """So a deploy that stops parsing the envelope can still give its node back."""
    db = MagicMock()
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.get_next_sequence = AsyncMock(return_value=1)
    db.add_chat_message = AsyncMock()

    with (
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
    ):
        await turn_queue.enqueue_turn(
            user_id="u1",
            session_id="s1",
            organization_id=None,
            team_id=None,
            message="task",
            envelope=TurnEnvelope.model_validate(_CHILD),
            only_if_idle=True,
        )

    assert db.add_chat_message.await_args.kwargs["metadata"]["envelope_tree_id"] == "t1"


@pytest.mark.asyncio
async def test_a_child_that_loses_the_claim_writes_no_row() -> None:
    """Claimed before it is written: when another turn took the session between
    a look and the flip, nothing is left for promotion to replay."""
    db = MagicMock()
    db.get_chat_session_status = AsyncMock(return_value="idle")
    db.update_chat_session_status = AsyncMock(return_value=False)
    db.get_next_sequence = AsyncMock(return_value=1)
    db.add_chat_message = AsyncMock()

    with (
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        pytest.raises(turn_queue.SessionNotIdle),
    ):
        await turn_queue.enqueue_turn(
            user_id="u1",
            session_id="s1",
            organization_id=None,
            team_id=None,
            message="task",
            envelope=TurnEnvelope.model_validate(_CHILD),
            only_if_idle=True,
        )

    db.add_chat_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_failed_unclaim_does_not_hide_why_the_child_was_not_written() -> None:
    db = MagicMock()
    db.update_chat_session_status = AsyncMock(
        side_effect=[True, RuntimeError("rollback failed")]
    )
    db.get_next_sequence = AsyncMock(return_value=1)
    db.add_chat_message = AsyncMock(side_effect=RuntimeError("write failed"))

    with (
        patch.object(turn_queue, "chat_db", return_value=db),
        pytest.raises(RuntimeError, match="write failed"),
    ):
        await turn_queue.enqueue_turn(
            user_id="u1",
            session_id="s1",
            organization_id=None,
            team_id=None,
            message="task",
            envelope=TurnEnvelope.model_validate(_CHILD),
            only_if_idle=True,
        )

    assert db.update_chat_session_status.await_count == 2


@pytest.mark.asyncio
async def test_a_cancelled_child_returns_its_node_when_its_note_cannot_be_written() -> (
    None
):
    db = MagicMock()
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.get_queued_chat_message = AsyncMock(
        return_value=_pyd_message(metadata={"envelope": _CHILD})
    )
    db.get_next_sequence = AsyncMock(return_value=2)
    db.add_chat_message = AsyncMock(side_effect=RuntimeError("note failed"))
    release = AsyncMock()

    with (
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        patch.object(turn_queue, "release_turn", new=release),
    ):
        assert await turn_queue.cancel_queued_turn(user_id="u1", session_id="s1")

    release.assert_awaited_once_with(TurnEnvelope.model_validate(_CHILD))


@pytest.mark.asyncio
async def test_a_child_is_not_queued_without_the_session_lock() -> None:
    """Promotion reads its row under that lock, so unlocked it claims nothing."""
    db = MagicMock()
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.add_chat_message = AsyncMock()

    with (
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "_get_session_lock", return_value=_UnheldLock()),
        pytest.raises(TreeRefusal, match="try again"),
    ):
        await turn_queue.enqueue_turn(
            user_id="u1",
            session_id="s1",
            organization_id=None,
            team_id=None,
            message="task",
            envelope=TurnEnvelope.model_validate(_CHILD),
            only_if_idle=True,
        )

    db.update_chat_session_status.assert_not_awaited()
    db.add_chat_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_promotion_without_the_session_lock_leaves_the_turn_queued() -> None:
    """Unlocked, a child's claim may not have its row yet: the next tick tries."""
    head = _queued_row()
    head.metadata.llm_auth_provider = "microsoft_365_copilot"
    db = MagicMock()
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.get_queued_chat_message = AsyncMock(return_value=_pyd_message())
    dispatched = AsyncMock()

    with (
        _patch_queued_list([head]),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(
            turn_queue, "claim_queued_session", new=AsyncMock(return_value="admitted")
        ),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        patch.object(turn_queue, "_get_session_lock", return_value=_UnheldLock()),
        patch("backend.copilot.executor.utils.dispatch_turn", new=dispatched),
    ):
        assert await turn_queue.dispatch_next_for_user("u1") is False

    dispatched.assert_not_awaited()
    db.update_chat_session_status.assert_awaited_once_with(
        session_id="s1", expect_status="running", status="queued"
    )


# ── try_enqueue_turn ───────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_try_enqueue_turn_raises_when_at_inflight_cap() -> None:
    """Pre-check rejects when running + queued already equals the cap."""
    db = MagicMock()
    db.count_chat_sessions_by_status = AsyncMock(return_value=10)
    db.add_chat_message = AsyncMock()
    with (
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "count_running_turns", new=AsyncMock(return_value=5)),
    ):
        with pytest.raises(turn_queue.InflightCapExceeded):
            await turn_queue.try_enqueue_turn(
                user_id="u1",
                inflight_cap=15,
                session_id="s1",
                organization_id=None,
                team_id=None,
                message="hi",
            )
    db.add_chat_message.assert_not_awaited()


# ── dispatch_next_for_user ─────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("answer_kind", ["typed", "approval", "background"])
@pytest.mark.parametrize(
    (
        "expert_id",
        "origin",
        "source_platform",
        "role",
        "claim",
        "dispatch_fails",
        "tracking_fails",
        "expected_event",
    ),
    [
        ("expert-1", "interactive", None, "user", True, False, False, True),
        (None, "interactive", "discord", "user", True, False, False, True),
        (None, "automation", None, "user", True, False, False, True),
        ("expert-1", "interactive", None, "user", False, False, False, False),
        ("expert-1", "interactive", None, "user", True, True, False, False),
        ("expert-1", "interactive", None, "assistant", True, False, False, False),
        ("expert-1", "interactive", None, "user", True, False, True, True),
    ],
)
async def test_promoted_turn_tracking_preserves_session_attribution(
    tracked_message: MagicMock,
    answer_kind: str,
    expert_id: str | None,
    origin: str,
    source_platform: str | None,
    role: str,
    claim: bool,
    dispatch_fails: bool,
    tracking_fails: bool,
    expected_event: bool,
) -> None:
    if tracking_fails:
        tracked_message.side_effect = RuntimeError("tracking failed")
    head = _queued_row()
    head.expert_id = expert_id
    head.metadata.origin = origin
    head.metadata.source_platform = source_platform
    head.metadata.llm_auth_provider = "codex"
    metadata = {}
    if answer_kind == "approval":
        metadata = {"envelope": _CHILD, "held_calls_answered": True}
    elif answer_kind == "background":
        metadata = {
            "envelope": _CHILD,
            "background_task_id": "task",
            "background_task_stage": "followup",
            "turn_id": "wake",
        }
    pending = _pyd_message(role=role, metadata=metadata)
    db = MagicMock()
    db.get_queued_chat_message = AsyncMock(return_value=pending)
    db.update_chat_session_status = AsyncMock(return_value=True)
    dispatched = AsyncMock(
        side_effect=RuntimeError("dispatch failed") if dispatch_fails else None
    )
    with (
        _patch_queued_list([head]),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "has_codex_access", new=AsyncMock(return_value=True)),
        patch.object(
            turn_queue,
            "claim_queued_session",
            new=AsyncMock(return_value="admitted" if claim else "full"),
        ),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        patch("backend.copilot.executor.utils.dispatch_turn", new=dispatched),
    ):
        if dispatch_fails:
            with pytest.raises(RuntimeError, match="dispatch failed"):
                await turn_queue.dispatch_next_for_user("u1")
        else:
            assert await turn_queue.dispatch_next_for_user("u1") is claim

    if expected_event and answer_kind != "background":
        tracked_message.assert_called_once_with(
            user_id="u1",
            session_id="s1",
            message_length=5,
            expert_id=expert_id,
            origin=origin,
            source_platform=source_platform,
            surface=None,
        )
    else:
        tracked_message.assert_not_called()


def _patch_queued_list(rows):
    """Patch ``list_queued_sessions`` (the dispatcher's queue read) to
    return the given rows.  Patching the helper rather than the
    underlying RPC keeps the test independent of how chat_db()
    resolves in-process vs. via DatabaseManagerAsyncClient."""
    return patch.object(
        turn_queue, "list_queued_sessions", new=AsyncMock(return_value=rows)
    )


@pytest.mark.asyncio
async def test_a_long_run_of_wakes_that_may_not_start_drains_without_recursing() -> (
    None
):
    """Each is closed and the next tried; more of them than the recursion limit
    must still drain rather than overflow inside the completion hook."""
    queue = [_queued_row(f"s{i}") for i in range(sys.getrecursionlimit() + 100)]
    for row in queue:
        row.metadata.llm_auth_provider = "codex"
    db = MagicMock()
    db.get_queued_chat_message = AsyncMock(
        return_value=_pyd_message(metadata={held._WAKE_KEY: True})
    )

    async def closed(head, reason, *, tree_id):
        queue.remove(head)

    with (
        patch.object(
            turn_queue,
            "list_queued_sessions",
            new=AsyncMock(side_effect=lambda _user: list(queue)),
        ),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "has_codex_access", new=AsyncMock(return_value=True)),
        patch.object(
            turn_queue, "claim_queued_session", new=AsyncMock(return_value="admitted")
        ),
        patch.object(turn_queue, "_refuse_queued_turn", new=closed),
    ):
        assert await turn_queue.dispatch_next_for_user("u1") is False

    assert queue == []


@pytest.mark.asyncio
async def test_a_head_taken_since_it_was_listed_does_not_stop_promotion() -> None:
    """Cancelled or claimed elsewhere between the listing and the claim: the
    next queued session is tried rather than the dispatch giving up."""
    gone, waiting = _queued_row("gone"), _queued_row("waiting")
    for row in (gone, waiting):
        row.metadata.llm_auth_provider = "codex"
    db = MagicMock()
    db.get_queued_chat_message = AsyncMock(return_value=_pyd_message())
    dispatched = AsyncMock()

    with (
        patch.object(
            turn_queue,
            "list_queued_sessions",
            new=AsyncMock(side_effect=[[gone, waiting], [waiting]]),
        ),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "has_codex_access", new=AsyncMock(return_value=True)),
        patch.object(
            turn_queue,
            "claim_queued_session",
            new=AsyncMock(side_effect=["busy", "admitted"]),
        ),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        patch("backend.copilot.executor.utils.dispatch_turn", new=dispatched),
    ):
        assert await turn_queue.dispatch_next_for_user("u1") is True

    assert dispatched.await_args.kwargs["session_id"] == "waiting"


@pytest.mark.asyncio
async def test_a_claimed_head_whose_owner_lost_access_is_put_back_unstarted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The head is claimed, but its owner may no longer run things in its
    workspace: it is put back queued, its cached copy dropped, and nothing
    starts; the turn would check again when it started anyway."""
    head = _queued_row("head")
    head.metadata.llm_auth_provider = "codex"
    db = MagicMock()
    db.get_queued_chat_message = AsyncMock(return_value=_pyd_message())
    db.update_chat_session_status = AsyncMock()
    dispatched = AsyncMock()
    evicted = AsyncMock()
    denied = MagicMock(has_live_resource_access=AsyncMock(return_value=False))
    monkeypatch.setattr(turn_queue, "credit_db", lambda: denied)

    with (
        patch.object(
            turn_queue, "list_queued_sessions", new=AsyncMock(return_value=[head])
        ),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "has_codex_access", new=AsyncMock(return_value=True)),
        patch.object(
            turn_queue, "claim_queued_session", new=AsyncMock(return_value="admitted")
        ),
        patch.object(turn_queue, "invalidate_session_cache", new=evicted),
        patch("backend.copilot.executor.utils.dispatch_turn", new=dispatched),
    ):
        promoted = await turn_queue.dispatch_next_for_user("u1")

    dispatched.assert_not_awaited()
    db.update_chat_session_status.assert_awaited_once_with(
        session_id="head",
        expect_status=turn_queue.CHAT_STATUS_RUNNING,
        status=turn_queue.CHAT_STATUS_QUEUED,
    )
    evicted.assert_awaited_once_with("head")
    assert promoted is False


@pytest.mark.asyncio
async def test_a_turn_the_access_gate_refuses_does_not_hold_up_the_next() -> None:
    """A wake that may never start is closed; a turn the shared access gate
    refuses stays queued, unclaimed, and the next one that may start does."""
    closed, refused, admissible = (
        _queued_row("closed"),
        _queued_row("refused"),
        _queued_row("admissible"),
    )
    # An automation's session: not the user's own chat, and not sub-work.
    closed.metadata.origin = "automation"
    for row in (closed, admissible):
        row.metadata.llm_auth_provider = "microsoft_365_copilot"
    refused.metadata.llm_auth_provider = "codex"
    waiting = {
        "closed": _pyd_message(metadata={held._WAKE_KEY: True}),
        "refused": _pyd_message(),
        "admissible": _pyd_message(),
    }
    db = MagicMock()
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.get_queued_chat_message = AsyncMock(side_effect=waiting.get)
    claim = AsyncMock(return_value="admitted")
    dispatched = AsyncMock()

    with (
        patch.object(
            turn_queue,
            "list_queued_sessions",
            new=AsyncMock(
                side_effect=[[closed, refused, admissible], [refused, admissible]]
            ),
        ),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "has_codex_access", new=AsyncMock(return_value=False)),
        patch.object(turn_queue, "claim_queued_session", new=claim),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        patch.object(turn_queue, "append_and_save_message", new=AsyncMock()),
        patch("backend.copilot.executor.utils.dispatch_turn", new=dispatched),
    ):
        assert await turn_queue.dispatch_next_for_user("u1") is True

    assert [c.args[0].session_id for c in claim.await_args_list] == [
        "closed",
        "admissible",
    ]
    assert dispatched.await_args.kwargs["session_id"] == "admissible"
    db.update_chat_session_status.assert_awaited_once_with(
        session_id="closed", expect_status="running", status="idle"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored, refusal, reason, released",
    [
        # Nothing but its envelope bounds a child its spawner admitted.
        ({"envelope": {"depth": "deep"}}, None, turn_queue.UNREADABLE_SPAWN, False),
        # Its tree id is stored apart, so the node goes back.
        (
            {"envelope": {"depth": "deep"}, "envelope_tree_id": "t1"},
            None,
            turn_queue.UNREADABLE_SPAWN,
            True,
        ),
        # Its stored permissions are its spawner's, never re-derivable.
        (
            {"envelope": _CHILD, "permissions": {"tools": 5}},
            None,
            turn_queue.UNREADABLE_SPAWN,
            True,
        ),
        # A tree that closed while it waited: no "your answer is kept" note.
        ({"envelope": _CHILD}, "This tree has closed.", "This tree has closed.", True),
        (
            {
                "background_task_id": "task",
                "background_task_stage": "followup",
                "turn_id": "wake",
                "envelope": _CHILD,
            },
            "This tree has closed.",
            "This tree has closed.",
            False,
        ),
        (
            {held._WAKE_KEY: True, "envelope": _CHILD},
            "This tree has closed.",
            f"This tree has closed. {turn_queue.WAKE_LATER}",
            False,
        ),
        (
            {"background_task_id": "task", "background_task_stage": "followup"},
            None,
            "Otto couldn't start this background work because its saved limits are unavailable.",
            False,
        ),
        (
            {
                "background_task_id": "task",
                "background_task_stage": "child",
                "envelope": {"depth": "deep"},
                "envelope_tree_id": "t1",
            },
            None,
            turn_queue.UNREADABLE_BACKGROUND,
            False,
        ),
        (
            {
                "background_task_id": "task",
                "background_task_stage": "child",
                "envelope": None,
                "envelope_tree_id": "t1",
            },
            None,
            turn_queue.UNREADABLE_BACKGROUND,
            False,
        ),
        (
            {
                "background_task_id": "task",
                "background_task_stage": "followup",
                "envelope": {"depth": "deep"},
                "envelope_tree_id": "t1",
            },
            None,
            turn_queue.UNREADABLE_BACKGROUND,
            False,
        ),
        ({held._WAKE_KEY: True}, None, turn_queue.UNRECORDED_WAKE, False),
    ],
    ids=[
        "envelope-unreadable",
        "envelope-unreadable-tree-known",
        "permissions-unreadable",
        "tree-refused",
        "background-followup-tree-refused",
        "approval-tree-refused",
        "background-limits-unreadable",
        "background-child-envelope-invalid",
        "background-child-envelope-null",
        "background-followup-envelope-invalid",
        "approval-limits-unreadable",
    ],
)
async def test_a_refused_queued_turn_closes_and_returns_any_child_node(
    stored: dict, refusal: str | None, reason: str, released: bool
) -> None:
    head = _queued_row()
    head.metadata.delegated_by_session_id = "parent"
    head.metadata.llm_auth_provider = "microsoft_365_copilot"
    db = MagicMock()
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.get_queued_chat_message = AsyncMock(return_value=_pyd_message(metadata=stored))
    posted = AsyncMock()
    release = AsyncMock()
    dispatched = AsyncMock(side_effect=TreeRefusal(refusal) if refusal else None)

    with (
        patch.object(
            turn_queue, "list_queued_sessions", new=AsyncMock(side_effect=[[head], []])
        ),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(
            turn_queue, "claim_queued_session", new=AsyncMock(return_value="admitted")
        ),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        patch.object(turn_queue, "resolve_session_permissions", return_value=None),
        patch.object(turn_queue, "append_and_save_message", new=posted),
        patch.object(turn_queue, "release_turn", new=release),
        patch("backend.copilot.executor.utils.dispatch_turn", new=dispatched),
    ):
        assert await turn_queue.dispatch_next_for_user("u1") is False

    if released:
        release.assert_awaited_once_with(TurnEnvelope.model_validate(_CHILD))
    else:
        release.assert_not_awaited()
    assert posted.await_args.args[1].content == reason
    if refusal is None:
        dispatched.assert_not_awaited()
    db.update_chat_session_status.assert_awaited_once_with(
        session_id="s1", expect_status="running", status="idle"
    )


@pytest.mark.asyncio
async def test_a_refused_child_returns_its_node_when_its_slot_cannot_be_freed() -> None:
    head = _queued_row()
    head.metadata.delegated_by_session_id = "parent"
    head.metadata.llm_auth_provider = "microsoft_365_copilot"
    db = MagicMock()
    db.update_chat_session_status = AsyncMock(side_effect=RuntimeError("db down"))
    db.get_queued_chat_message = AsyncMock(
        return_value=_pyd_message(metadata={"envelope": _CHILD})
    )
    release = AsyncMock()

    with (
        _patch_queued_list([head]),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(
            turn_queue, "claim_queued_session", new=AsyncMock(return_value="admitted")
        ),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        patch.object(turn_queue, "resolve_session_permissions", return_value=None),
        patch.object(turn_queue, "append_and_save_message", new=AsyncMock()),
        patch.object(turn_queue, "release_turn", new=release),
        patch(
            "backend.copilot.executor.utils.dispatch_turn",
            new=AsyncMock(side_effect=TreeRefusal("This tree has closed.")),
        ),
        pytest.raises(RuntimeError, match="db down"),
    ):
        await turn_queue.dispatch_next_for_user("u1")

    release.assert_awaited_once_with(TurnEnvelope.model_validate(_CHILD))


@pytest.mark.asyncio
async def test_a_queued_child_is_sub_work_started_under_its_own_tool_call(
    tracked_message: MagicMock,
) -> None:
    """Claimed at the reserve, replayed under the tool call that spawned it, and
    not counted as a message the user sent."""
    head = _queued_row()
    head.metadata.delegated_by_session_id = "parent"
    head.metadata.llm_auth_provider = "microsoft_365_copilot"
    db = MagicMock()
    db.get_queued_chat_message = AsyncMock(
        return_value=_pyd_message(
            metadata={
                "envelope": _CHILD,
                "tool_call_id": "sub:parent",
                "tool_name": "run_sub_session",
            }
        )
    )
    claim = AsyncMock(return_value="admitted")
    dispatched = AsyncMock()

    with (
        _patch_queued_list([head]),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "claim_queued_session", new=claim),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        patch.object(turn_queue, "resolve_session_permissions", return_value=None),
        patch("backend.copilot.executor.utils.dispatch_turn", new=dispatched),
    ):
        assert await turn_queue.dispatch_next_for_user("u1") is True

    assert claim.await_args.kwargs["sub_work"] is True
    kwargs = dispatched.await_args.kwargs
    assert (kwargs["tool_call_id"], kwargs["tool_name"]) == (
        "sub:parent",
        "run_sub_session",
    )
    assert kwargs["envelope"] == TurnEnvelope.model_validate(_CHILD)
    tracked_message.assert_not_called()


@pytest.mark.asyncio
async def test_unparseable_stored_permissions_read_the_sessions_current_ones() -> None:
    """Not left stuck at the head of the queue, and never read as none."""
    head = _queued_row()
    head.metadata.llm_auth_provider = "codex"
    db = MagicMock()
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.get_queued_chat_message = AsyncMock(
        return_value=_pyd_message(metadata={"permissions": {"tools": 5}})
    )
    today = CopilotPermissions(tools=["web_fetch"], tools_exclude=True)
    dispatched = AsyncMock()

    with (
        _patch_queued_list([head]),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "has_codex_access", new=AsyncMock(return_value=True)),
        patch.object(
            turn_queue, "claim_queued_session", new=AsyncMock(return_value="admitted")
        ),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        patch.object(turn_queue, "resolve_session_permissions", return_value=today),
        patch("backend.copilot.executor.utils.dispatch_turn", new=dispatched),
    ):
        assert await turn_queue.dispatch_next_for_user("u1") is True

    assert dispatched.await_args.kwargs["permissions"] == today


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "today, tools_left, web_requests_allowed",
    [
        (CopilotPermissions(tools=["web_search"], tools_exclude=False), set(), True),
        (CopilotPermissions(blocks=["SendWebRequestBlock"]), {"web_fetch"}, False),
    ],
    ids=["no-shared-tool", "todays-block-filter"],
)
async def test_a_promoted_turn_runs_under_its_stored_and_current_filters(
    today: CopilotPermissions,
    tools_left: set[str],
    web_requests_allowed: bool,
) -> None:
    """Both hold in the permissions the queue entry carries."""
    head = _queued_row()
    head.metadata.llm_auth_provider = "codex"
    stored = {"tools": ["web_fetch"], "tools_exclude": False}
    db = MagicMock()
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.get_queued_chat_message = AsyncMock(
        return_value=_pyd_message(metadata={"permissions": stored})
    )
    dispatched = AsyncMock()

    with (
        _patch_queued_list([head]),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "has_codex_access", new=AsyncMock(return_value=True)),
        patch.object(
            turn_queue, "claim_queued_session", new=AsyncMock(return_value="admitted")
        ),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        patch.object(turn_queue, "resolve_session_permissions", return_value=today),
        patch("backend.copilot.executor.utils.dispatch_turn", new=dispatched),
    ):
        assert await turn_queue.dispatch_next_for_user("u1") is True

    sent = CopilotPermissions.model_validate_json(
        dispatched.await_args.kwargs["permissions"].model_dump_json()
    )
    assert sent.effective_allowed_tools(ALL_TOOL_NAMES) == tools_left
    assert (
        sent.is_block_allowed(
            "6595ae1f-b924-42cb-9a41-551a0611c4b4", "SendWebRequestBlock"
        )
        is web_requests_allowed
    )


@pytest.mark.asyncio
async def test_a_typed_message_behind_sub_work_that_does_not_fit_still_starts() -> None:
    """Four running: an older approval wake in a delegated session waits for the
    reserve, while a newer message the user typed into another one fits."""
    wake, typed = _queued_row("wake"), _queued_row("typed")
    for row in (wake, typed):
        row.metadata.delegated_by_session_id = "parent"
        row.metadata.llm_auth_provider = "codex"
    waiting = {
        "wake": _pyd_message(metadata={held._WAKE_KEY: True}),
        "typed": _pyd_message(),
    }
    db = MagicMock()
    db.get_queued_chat_message = AsyncMock(side_effect=waiting.get)
    dispatched = AsyncMock()

    with (
        _patch_queued_list([wake, typed]),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "has_codex_access", new=AsyncMock(return_value=True)),
        patch.object(
            turn_queue,
            "claim_queued_session",
            new=AsyncMock(
                side_effect=lambda _row, *, sub_work: "full" if sub_work else "admitted"
            ),
        ),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        patch("backend.copilot.executor.utils.dispatch_turn", new=dispatched),
    ):
        assert await turn_queue.dispatch_next_for_user("u1") is True

    assert dispatched.await_args.kwargs["session_id"] == "typed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metadata",
    [
        {"envelope": _CHILD},
        {"envelope": {"depth": "deep"}},
        {"background_task_id": "b1", "turn_id": "turn-b1"},
        {held._WAKE_KEY: True},
    ],
    ids=["tree-refusal", "child-unreadable", "background-unreadable", "wake"],
)
async def test_the_note_of_a_queued_turn_that_may_not_start_names_its_tree(
    metadata: dict,
) -> None:
    """Whoever gave the task tells by it that the note is about the task."""
    head = _queued_row()
    head.metadata.delegated_by_session_id = "parent"
    head.metadata.llm_auth_provider = "codex"
    pending = _pyd_message(metadata={**metadata, TREE_KEY: "t1"})
    db = MagicMock()
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.get_queued_chat_message = AsyncMock(return_value=pending)
    saved = AsyncMock()
    with (
        patch.object(
            turn_queue, "list_queued_sessions", new=AsyncMock(side_effect=[[head], []])
        ),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "has_codex_access", new=AsyncMock(return_value=True)),
        patch.object(
            turn_queue, "claim_queued_session", new=AsyncMock(return_value="admitted")
        ),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        patch.object(turn_queue, "append_and_save_message", new=saved),
        patch.object(turn_queue, "release_turn", new=AsyncMock()),
        patch(
            "backend.copilot.executor.utils.dispatch_turn",
            new=AsyncMock(side_effect=TreeRefusal("This tree has closed.")),
        ),
    ):
        await turn_queue.dispatch_next_for_user("u1")

    note = saved.await_args.args[1]
    assert turn_queue.is_refusal_note(note)
    assert note.metadata[TREE_KEY] == "t1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stored_envelope",
    [None, {"tree_id": "t1", "depth": 1}],
    ids=["unrecorded-wake", "tree-refusal"],
)
async def test_a_refusal_that_cannot_be_posted_still_frees_the_slot(
    stored_envelope: dict | None,
) -> None:
    """The session leaves ``running`` and the next queued one is tried."""
    head = _queued_row()
    head.metadata.delegated_by_session_id = "parent"
    head.metadata.llm_auth_provider = "codex"
    metadata: dict = {held._WAKE_KEY: True}
    if stored_envelope:
        metadata["envelope"] = stored_envelope
    db = MagicMock()
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.get_queued_chat_message = AsyncMock(return_value=_pyd_message(metadata=metadata))

    with (
        patch.object(
            turn_queue, "list_queued_sessions", new=AsyncMock(side_effect=[[head], []])
        ),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "has_codex_access", new=AsyncMock(return_value=True)),
        patch.object(
            turn_queue, "claim_queued_session", new=AsyncMock(return_value="admitted")
        ),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        patch.object(turn_queue, "resolve_session_permissions", return_value=None),
        patch.object(
            turn_queue,
            "append_and_save_message",
            new=AsyncMock(side_effect=RuntimeError("db blip")),
        ),
        patch(
            "backend.copilot.executor.utils.dispatch_turn",
            new=AsyncMock(side_effect=TreeRefusal("This tree has closed.")),
        ),
    ):
        assert await turn_queue.dispatch_next_for_user("u1") is False

    db.update_chat_session_status.assert_awaited_once_with(
        session_id="s1", expect_status="running", status="idle"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", [RuntimeError("db blip"), asyncio.CancelledError()], ids=type
)
async def test_a_failure_between_the_claim_and_the_dispatch_requeues_the_turn(
    failure: BaseException,
) -> None:
    """Not left ``running`` with no turn to end it: the next tick retries."""
    head = _queued_row()
    head.metadata.llm_auth_provider = "codex"
    db = MagicMock()
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.get_queued_chat_message = AsyncMock(side_effect=failure)

    with (
        _patch_queued_list([head]),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "has_codex_access", new=AsyncMock(return_value=True)),
        patch.object(
            turn_queue, "claim_queued_session", new=AsyncMock(return_value="admitted")
        ),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
    ):
        with pytest.raises(type(failure)):
            await turn_queue.dispatch_next_for_user("u1")

    db.update_chat_session_status.assert_awaited_once_with(
        session_id="s1", expect_status="running", status="queued"
    )


@pytest.mark.asyncio
async def test_dispatch_returns_false_when_queue_empty() -> None:
    with _patch_queued_list([]):
        promoted = await turn_queue.dispatch_next_for_user("u1")
    assert promoted is False


@pytest.mark.asyncio
async def test_dispatch_leaves_queued_when_user_paywalled() -> None:
    """A queued head whose owner has lapsed to NO_TIER stays queued —
    no transition fires."""
    db = MagicMock()
    db.update_chat_session_status = AsyncMock()
    with (
        _patch_queued_list([_queued_row()]),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch(
            "backend.copilot.turn_queue.is_user_paywalled",
            new=AsyncMock(return_value=True),
        ),
    ):
        promoted = await turn_queue.dispatch_next_for_user("u1")
    assert promoted is False
    db.update_chat_session_status.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["platform", "codex", "microsoft_365_copilot"])
async def test_a_banned_owner_is_refused_on_every_route(route) -> None:
    """The scheduler and the queue both ask here, and a ban (or a closed
    account) outranks the route: a ChatGPT or Microsoft 365 turn costs us
    nothing but still runs."""
    with (
        patch.object(turn_queue, "is_user_refused", new=AsyncMock(return_value=True)),
        patch.object(turn_queue, "has_codex_access", new=AsyncMock(return_value=True)),
        patch.object(
            turn_queue, "is_user_paywalled", new=AsyncMock(return_value=False)
        ),
    ):
        check = await turn_queue.turn_refusal("u1", route, None)

    assert check.refusal == turn_queue.TurnRefusal(
        reason="is banned or closed", kind="banned"
    )
    assert check.plan_live is False


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["platform", "codex"])
async def test_an_ended_plan_refuses_before_any_access_limit_or_usage_check(
    route,
) -> None:
    """The plan comes first after a ban: an ended plan refuses even a turn
    whose route, limits and usage would refuse it too, and none of them is
    asked. The scheduler relies on the order: a limits or usage refusal comes
    only after the plan was read."""
    resets_at = datetime(2027, 1, 6, tzinfo=timezone.utc)
    later_checks = {
        "has_codex_access": AsyncMock(return_value=False),
        "is_user_paywalled": AsyncMock(return_value=True),
        "get_global_rate_limits": AsyncMock(
            side_effect=turn_queue.RateLimitUnavailable()
        ),
        "check_rate_limit": AsyncMock(
            side_effect=turn_queue.RateLimitExceeded("daily", resets_at)
        ),
    }
    with (
        patch.object(turn_queue, "is_user_refused", new=AsyncMock(return_value=False)),
        patch.object(
            turn_queue, "org_plan_has_ended", new=AsyncMock(return_value=True)
        ),
        patch.multiple(turn_queue, **later_checks),
    ):
        check = await turn_queue.turn_refusal("u1", route, "team-org")

    assert check.refusal is not None
    assert check.refusal.kind == "plan_ended"
    assert check.plan_live is False
    for name, later in later_checks.items():
        assert not later.await_count, f"{name} was asked before the plan refused"


@pytest.mark.asyncio
async def test_codex_dispatch_skips_platform_billing_gates() -> None:
    head = _queued_row()
    head.metadata.llm_auth_provider = "codex"
    head.metadata.llm_credential_id = "cred-1"
    pending = _pyd_message()
    db = MagicMock()
    db.admit_chat_session_turn = AsyncMock(return_value="admitted")
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.get_queued_chat_message = AsyncMock(return_value=pending)
    dispatch_turn_mock = AsyncMock()
    paywall_check = AsyncMock(side_effect=AssertionError("platform paywall checked"))
    global_limits = AsyncMock(side_effect=AssertionError("USD limits fetched"))
    rate_limit_check = AsyncMock(side_effect=AssertionError("USD limit checked"))

    with (
        _patch_queued_list([head]),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch(
            "backend.copilot.turn_queue.is_user_paywalled",
            new=paywall_check,
        ),
        patch(
            "backend.copilot.turn_queue.get_global_rate_limits",
            new=global_limits,
        ),
        patch(
            "backend.copilot.turn_queue.check_rate_limit",
            new=rate_limit_check,
        ),
        patch.object(
            turn_queue,
            "has_codex_access",
            new=AsyncMock(return_value=True),
        ),
        patch(
            "backend.copilot.executor.utils.dispatch_turn",
            new=dispatch_turn_mock,
        ),
        patch.object(
            turn_queue,
            "invalidate_session_cache",
            new=AsyncMock(),
        ),
    ):
        promoted = await turn_queue.dispatch_next_for_user("u1")

    assert promoted is True
    paywall_check.assert_not_awaited()
    global_limits.assert_not_awaited()
    rate_limit_check.assert_not_awaited()
    dispatch_turn_mock.assert_awaited_once()
    assert dispatch_turn_mock.call_args.kwargs["llm_auth_provider"] == "codex"
    assert dispatch_turn_mock.call_args.kwargs["llm_credential_id"] == "cred-1"


def _promotable() -> tuple[MagicMock, AsyncMock]:
    """A database that admits a queued turn, and the dispatch it starts."""
    db = MagicMock()
    db.admit_chat_session_turn = AsyncMock(return_value="admitted")
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.get_queued_chat_message = AsyncMock(return_value=_pyd_message())
    return db, AsyncMock()


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["codex", "microsoft_365_copilot"])
async def test_a_plan_that_cant_be_read_lets_a_queued_turn_start(route) -> None:
    """As the HTTP gate does: an outage must not lock an organization out,
    and the queue has no retry of its own, so a held turn would wait for
    another of the user's turns to end."""
    head = _queued_row()
    head.organization_id = "team-org"
    head.metadata.llm_auth_provider = route
    db, dispatched = _promotable()

    with (
        _patch_queued_list([head]),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(
            turn_queue,
            "org_plan_has_ended",
            new=AsyncMock(side_effect=ConnectionError("database unavailable")),
        ),
        patch.object(turn_queue, "has_codex_access", new=AsyncMock(return_value=True)),
        patch("backend.copilot.executor.utils.dispatch_turn", new=dispatched),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
    ):
        promoted = await turn_queue.dispatch_next_for_user("u1")

    assert promoted is True
    dispatched.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_turn_held_for_an_ended_plan_starts_once_the_plan_is_renewed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Renewal gives the organization's queued turns another look at once,
    rather than leaving them until another of the user's turns ends; it runs
    in the background of the renewal, so it logs what it started."""
    head = _queued_row()
    head.organization_id = "team-org"
    head.metadata.llm_auth_provider = "codex"
    db, dispatched = _promotable()
    db.list_chat_session_users_by_status = AsyncMock(return_value=["u1"])
    ended = AsyncMock(return_value=True)
    # Queued until it is promoted.
    queued = AsyncMock(side_effect=[[head], [head], []])

    with (
        patch.object(turn_queue, "list_queued_sessions", new=queued),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "org_plan_has_ended", new=ended),
        patch.object(turn_queue, "has_codex_access", new=AsyncMock(return_value=True)),
        patch("backend.copilot.executor.utils.dispatch_turn", new=dispatched),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
    ):
        assert await turn_queue.dispatch_next_for_user("u1") is False
        dispatched.assert_not_awaited()

        ended.return_value = False  # staff renew the plan
        with caplog.at_level(logging.INFO, logger=turn_queue.logger.name):
            started = await turn_queue.resume_queued_turns("team-org")

    assert started == 1
    dispatched.assert_awaited_once()
    db.list_chat_session_users_by_status.assert_awaited_once_with(
        organization_id="team-org", status="queued"
    )
    assert (
        "Org team-org's plan changed: started 1 queued chat turn(s) of 1 user(s)"
        in caplog.text
    )


@pytest.mark.asyncio
async def test_a_renewal_whose_queued_turns_cant_be_listed_still_stands(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Best effort: the plan has changed already, so a failed look at its
    queued turns is logged, never raised into the renewal."""
    db = MagicMock()
    db.list_chat_session_users_by_status = AsyncMock(
        side_effect=ConnectionError("database unavailable")
    )
    dispatch = AsyncMock()

    with (
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "dispatch_next_for_user", new=dispatch),
        caplog.at_level(logging.WARNING, logger=turn_queue.logger.name),
    ):
        assert await turn_queue.resume_queued_turns("team-org") == 0

    dispatch.assert_not_awaited()
    assert "Could not list the queued turns of org team-org" in caplog.text


@pytest.mark.asyncio
async def test_one_users_turns_that_cant_start_dont_hold_up_the_others(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The first user's dispatch fails; the second's turn starts all the
    same, and the failure is logged."""
    db = MagicMock()
    db.list_chat_session_users_by_status = AsyncMock(return_value=["user-a", "user-b"])
    dispatch = AsyncMock(
        side_effect=[ConnectionError("broker unavailable"), True, False]
    )

    with (
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "dispatch_next_for_user", new=dispatch),
        caplog.at_level(logging.WARNING, logger=turn_queue.logger.name),
    ):
        assert await turn_queue.resume_queued_turns("team-org") == 1

    assert [c.args for c in dispatch.await_args_list] == [
        ("user-a",),
        ("user-b",),
        ("user-b",),
    ]
    assert "Could not resume the queued turns of user user-a in" in caplog.text


@pytest.mark.asyncio
async def test_a_plan_change_starts_no_more_of_a_users_turns_than_may_run() -> None:
    """Whatever each try reports, so one user's queue never keeps the look at
    the others' from ending."""
    db = MagicMock()
    db.list_chat_session_users_by_status = AsyncMock(return_value=["user-a", "user-b"])
    dispatch = AsyncMock(return_value=True)

    with (
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "dispatch_next_for_user", new=dispatch),
        patch.object(turn_queue, "get_running_turn_limit", return_value=2),
    ):
        async with asyncio.timeout(30):
            assert await turn_queue.resume_queued_turns("team-org") == 4

    assert [c.args[0] for c in dispatch.await_args_list] == ["user-a"] * 2 + [
        "user-b"
    ] * 2


@pytest.mark.asyncio
async def test_promotion_rechecks_the_advanced_tier_before_spending() -> None:
    """A queued Advanced turn is a decision to spend, taken later.

    Found by a blue-team pass: promotion already re-checked the paywall, the
    rate limit and Codex access, because a turn can wait long enough for any
    of them to change -- but not the tier. A user who queued Advanced turns
    and then downgraded had them dispatched anyway.
    """
    head = _queued_row()
    head.metadata.llm_auth_provider = "platform"
    pending = _pyd_message(metadata={"model": "advanced"})
    db = MagicMock()
    db.admit_chat_session_turn = AsyncMock(return_value="admitted")
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.get_queued_chat_message = AsyncMock(return_value=pending)
    dispatch_turn_mock = AsyncMock()
    entitled = AsyncMock(return_value=EntitlementVerdict(granted=False))
    claim = AsyncMock(return_value="admitted")

    with (
        _patch_queued_list([head]),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch(
            "backend.copilot.turn_queue.is_user_paywalled",
            new=AsyncMock(return_value=False),
        ),
        patch(
            "backend.copilot.turn_queue.get_global_rate_limits",
            new=AsyncMock(return_value=(1, 1, None)),
        ),
        patch("backend.copilot.turn_queue.check_rate_limit", new=AsyncMock()),
        patch.object(turn_queue, "claim_queued_session", new=claim),
        patch.object(turn_queue, "advanced_tier_verdict", new=entitled),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        patch("backend.copilot.executor.utils.dispatch_turn", new=dispatch_turn_mock),
    ):
        promoted = await turn_queue.dispatch_next_for_user("u1")

    assert promoted is False
    entitled.assert_awaited_once_with("u1", head.organization_id, "platform")
    dispatch_turn_mock.assert_not_awaited()
    # Left queued rather than quietly re-run on Standard: nothing here
    # changes what a turn runs on without being asked.
    claim.assert_not_awaited()


@pytest.mark.asyncio
async def test_one_pass_judges_each_organizations_advanced_turn_by_its_own_plan() -> (
    None
):
    """The person's own plan lacks Advanced, so their own chat, first in line,
    waits; the team's chat behind it starts on the team's plan."""
    own, team = _queued_row("own"), _queued_row("team")
    own.organization_id, team.organization_id = "personal-org", "team-org"
    for row in (own, team):
        row.metadata.llm_auth_provider = "platform"
    db = MagicMock()
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.get_queued_chat_message = AsyncMock(
        return_value=_pyd_message(metadata={"model": "advanced"})
    )
    dispatched = AsyncMock()

    async def verdict(_user_id: str, org_id: str | None, _route: str):
        return EntitlementVerdict(
            granted=org_id == "team-org", by_org_plan=org_id == "team-org"
        )

    with (
        _patch_queued_list([own, team]),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "turn_refusal", AsyncMock(return_value=TurnCheck())),
        patch.object(
            turn_queue, "claim_queued_session", new=AsyncMock(return_value="admitted")
        ),
        patch.object(turn_queue, "advanced_tier_verdict", new=verdict),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        patch("backend.copilot.executor.utils.dispatch_turn", new=dispatched),
    ):
        assert await turn_queue.dispatch_next_for_user("u1") is True

    dispatched.assert_awaited_once()
    assert dispatched.await_args.kwargs["session_id"] == "team"
    assert dispatched.await_args.kwargs["model"] == "advanced"


@pytest.mark.asyncio
async def test_promotion_refuses_when_the_entitlement_cannot_be_resolved() -> None:
    """An outage is not permission to spend, and not a reason to lose the turn."""
    head = _queued_row()
    head.metadata.llm_auth_provider = "platform"
    pending = _pyd_message(metadata={"model": "advanced"})
    db = MagicMock()
    db.admit_chat_session_turn = AsyncMock(return_value="admitted")
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.get_queued_chat_message = AsyncMock(return_value=pending)
    dispatch_turn_mock = AsyncMock()
    claim = AsyncMock(return_value="admitted")

    with (
        _patch_queued_list([head]),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch(
            "backend.copilot.turn_queue.is_user_paywalled",
            new=AsyncMock(return_value=False),
        ),
        patch(
            "backend.copilot.turn_queue.get_global_rate_limits",
            new=AsyncMock(return_value=(1, 1, None)),
        ),
        patch("backend.copilot.turn_queue.check_rate_limit", new=AsyncMock()),
        patch.object(turn_queue, "claim_queued_session", new=claim),
        patch.object(
            turn_queue,
            "advanced_tier_verdict",
            new=AsyncMock(side_effect=EntitlementUnavailable("down")),
        ),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        patch("backend.copilot.executor.utils.dispatch_turn", new=dispatch_turn_mock),
    ):
        promoted = await turn_queue.dispatch_next_for_user("u1")

    assert promoted is False
    dispatch_turn_mock.assert_not_awaited()
    claim.assert_not_awaited()


@pytest.mark.parametrize(
    "queue, promoted",
    [
        # The user's own message goes first, though sub-work queued earlier.
        ([("sub", "parent", "platform"), ("chat", None, "platform")], "chat"),
        # One that may not start (no Codex access) does not hold up the rest.
        ([("chat", None, "codex"), ("sub", "parent", "platform")], "sub"),
        # With nothing of the user's queued, sub-work is promoted.
        ([("sub", "parent", "platform")], "sub"),
        # Within each group the oldest goes first.
        ([("older", None, "platform"), ("newer", None, "platform")], "older"),
        ([("older", "parent", "platform"), ("newer", "parent", "platform")], "older"),
    ],
)
@pytest.mark.asyncio
async def test_promotion_order(
    queue: list[tuple[str, str | None, str]], promoted: str
) -> None:
    rows = [_queued_row(session_id) for session_id, _, _ in queue]
    for row, (_, delegated_by, route) in zip(rows, queue):
        row.metadata.delegated_by_session_id = delegated_by
        row.metadata.llm_auth_provider = route
    # A delegated row's turn is sub-work: an approval wake held under its tree.
    sub_work = {
        held._WAKE_KEY: True,
        "envelope": TurnEnvelope(tree_id="tree", depth=1).model_dump(mode="json"),
    }
    waiting = {
        session_id: _pyd_message(
            metadata=sub_work if delegated_by else {"model": "standard"}
        )
        for session_id, delegated_by, _ in queue
    }
    db = MagicMock()
    db.get_queued_chat_message = AsyncMock(side_effect=waiting.get)
    claim = AsyncMock(return_value="admitted")
    dispatched = AsyncMock()

    with (
        _patch_queued_list(rows),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "has_codex_access", new=AsyncMock(return_value=False)),
        patch(
            "backend.copilot.turn_queue.is_user_paywalled",
            new=AsyncMock(return_value=False),
        ),
        patch(
            "backend.copilot.turn_queue.get_global_rate_limits",
            new=AsyncMock(return_value=(1, 1, None)),
        ),
        patch("backend.copilot.turn_queue.check_rate_limit", new=AsyncMock()),
        patch.object(turn_queue, "claim_queued_session", new=claim),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        patch("backend.copilot.executor.utils.dispatch_turn", new=dispatched),
    ):
        assert await turn_queue.dispatch_next_for_user("u1") is True

    assert claim.await_args.args[0].session_id == promoted
    assert dispatched.await_args.kwargs["session_id"] == promoted


@pytest.mark.asyncio
async def test_an_advanced_turn_without_the_tier_does_not_hold_up_the_queue() -> None:
    """Skipped like any session that may not start yet, and the per-user checks
    are made once however many sessions are tried."""
    chat, sub = _queued_row("chat"), _queued_row("sub")
    sub.metadata.delegated_by_session_id = "parent"
    models = {"chat": "advanced", "sub": "standard"}
    db = MagicMock()
    db.get_queued_chat_message = AsyncMock(
        side_effect=lambda sid: _pyd_message(metadata={"model": models[sid]})
    )
    paywalled = AsyncMock(return_value=False)
    claim = AsyncMock(return_value="admitted")

    with (
        _patch_queued_list([chat, sub]),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "is_user_paywalled", new=paywalled),
        patch.object(
            turn_queue,
            "get_global_rate_limits",
            new=AsyncMock(return_value=(1, 1, None)),
        ),
        patch.object(turn_queue, "check_rate_limit", new=AsyncMock()),
        patch.object(
            turn_queue,
            "advanced_tier_verdict",
            new=AsyncMock(return_value=EntitlementVerdict(granted=False)),
        ),
        patch.object(turn_queue, "claim_queued_session", new=claim),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        patch("backend.copilot.executor.utils.dispatch_turn", new=AsyncMock()),
    ):
        assert await turn_queue.dispatch_next_for_user("u1") is True

    assert claim.await_args.args[0].session_id == "sub"
    # Both chats are in the user's personal organization: one check for both.
    paywalled.assert_awaited_once_with("u1", None)


@pytest.mark.asyncio
async def test_a_degraded_rate_limit_service_leaves_the_whole_queue() -> None:
    chat, sub = _queued_row("chat"), _queued_row("sub")
    sub.metadata.delegated_by_session_id = "parent"
    sub.metadata.llm_auth_provider = "codex"
    codex = AsyncMock(return_value=True)
    db = MagicMock()
    db.get_queued_chat_message = AsyncMock(return_value=_pyd_message())
    claim = AsyncMock(return_value="admitted")

    with (
        _patch_queued_list([chat, sub]),
        patch.object(turn_queue, "chat_db", return_value=db),
        # A dispatch that scanned on would start the turn: fail, not hang.
        patch("backend.copilot.executor.utils.dispatch_turn", new=AsyncMock()),
        patch.object(
            turn_queue, "is_user_paywalled", new=AsyncMock(return_value=False)
        ),
        patch.object(
            turn_queue,
            "get_global_rate_limits",
            new=AsyncMock(return_value=(1, 1, None)),
        ),
        patch.object(
            turn_queue,
            "check_rate_limit",
            new=AsyncMock(side_effect=turn_queue.RateLimitUnavailable()),
        ),
        patch.object(turn_queue, "has_codex_access", new=codex),
        patch.object(turn_queue, "claim_queued_session", new=claim),
    ):
        assert await turn_queue.dispatch_next_for_user("u1") is False

    codex.assert_not_awaited()
    claim.assert_not_awaited()


@pytest.mark.asyncio
async def test_promotion_does_not_recheck_the_tier_for_a_standard_turn() -> None:
    """The gate is on the paid tier only; Balanced promotes as before."""
    head = _queued_row()
    head.metadata.llm_auth_provider = "platform"
    pending = _pyd_message(metadata={"model": "standard"})
    db = MagicMock()
    db.admit_chat_session_turn = AsyncMock(return_value="admitted")
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.get_queued_chat_message = AsyncMock(return_value=pending)
    entitled = AsyncMock(side_effect=AssertionError("tier checked for Balanced"))

    with (
        _patch_queued_list([head]),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch(
            "backend.copilot.turn_queue.is_user_paywalled",
            new=AsyncMock(return_value=False),
        ),
        patch(
            "backend.copilot.turn_queue.get_global_rate_limits",
            new=AsyncMock(return_value=(1, 1, None)),
        ),
        patch("backend.copilot.turn_queue.check_rate_limit", new=AsyncMock()),
        patch.object(
            turn_queue, "claim_queued_session", new=AsyncMock(return_value="admitted")
        ),
        patch.object(turn_queue, "advanced_tier_verdict", new=entitled),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        patch("backend.copilot.executor.utils.dispatch_turn", new=AsyncMock()),
    ):
        promoted = await turn_queue.dispatch_next_for_user("u1")

    assert promoted is True
    entitled.assert_not_awaited()


@pytest.mark.asyncio
async def test_promotion_uses_current_codex_route_not_stale_platform_tier() -> None:
    """Switching a queued turn to ChatGPT removes platform billing gates.

    The pending message keeps the tier selected when it was enqueued, but the
    session route is deliberately mutable so a blocked turn can continue on a
    subscription-backed connection.
    """
    head = _queued_row()
    head.metadata.llm_auth_provider = "codex"
    head.metadata.llm_credential_id = "cred-1"
    pending = _pyd_message(metadata={"model": "advanced"})
    db = MagicMock()
    db.admit_chat_session_turn = AsyncMock(return_value="admitted")
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.get_queued_chat_message = AsyncMock(return_value=pending)
    dispatch_turn_mock = AsyncMock()
    entitled = AsyncMock(side_effect=AssertionError("platform tier checked for Codex"))

    with (
        _patch_queued_list([head]),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "has_codex_access", new=AsyncMock(return_value=True)),
        patch.object(
            turn_queue, "claim_queued_session", new=AsyncMock(return_value="admitted")
        ),
        patch.object(turn_queue, "advanced_tier_verdict", new=entitled),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        patch("backend.copilot.executor.utils.dispatch_turn", new=dispatch_turn_mock),
    ):
        promoted = await turn_queue.dispatch_next_for_user("u1")

    assert promoted is True
    entitled.assert_not_awaited()
    assert dispatch_turn_mock.await_args.kwargs["llm_auth_provider"] == "codex"
    assert dispatch_turn_mock.await_args.kwargs["model"] == "advanced"


@pytest.mark.asyncio
async def test_microsoft_promotion_skips_platform_billing_gates() -> None:
    head = _queued_row()
    head.metadata.llm_auth_provider = "microsoft_365_copilot"
    head.metadata.llm_credential_id = "cred-microsoft"
    pending = _pyd_message(metadata={"model": "advanced"})
    db = MagicMock()
    db.admit_chat_session_turn = AsyncMock(return_value="admitted")
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.get_queued_chat_message = AsyncMock(return_value=pending)
    dispatch_turn_mock = AsyncMock()
    platform_gate = AsyncMock(
        side_effect=AssertionError("platform billing gate checked for Microsoft")
    )

    with (
        _patch_queued_list([head]),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "is_user_paywalled", new=platform_gate),
        patch.object(turn_queue, "advanced_tier_verdict", new=platform_gate),
        patch.object(
            turn_queue, "claim_queued_session", new=AsyncMock(return_value="admitted")
        ),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
        patch("backend.copilot.executor.utils.dispatch_turn", new=dispatch_turn_mock),
    ):
        promoted = await turn_queue.dispatch_next_for_user("u1")

    assert promoted is True
    platform_gate.assert_not_awaited()
    assert (
        dispatch_turn_mock.await_args.kwargs["llm_auth_provider"]
        == "microsoft_365_copilot"
    )


@pytest.mark.asyncio
async def test_codex_dispatch_leaves_queued_when_user_lacks_access() -> None:
    head = _queued_row()
    head.metadata.llm_auth_provider = "codex"
    head.metadata.llm_credential_id = "cred-1"
    db = MagicMock()
    db.update_chat_session_status = AsyncMock()
    dispatch_turn_mock = AsyncMock()
    access = AsyncMock(return_value=False)

    with (
        _patch_queued_list([head]),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch.object(turn_queue, "has_codex_access", new=access),
        patch(
            "backend.copilot.executor.utils.dispatch_turn",
            new=dispatch_turn_mock,
        ),
    ):
        promoted = await turn_queue.dispatch_next_for_user("u1")

    assert promoted is False
    access.assert_awaited_once_with("u1")
    db.update_chat_session_status.assert_not_awaited()
    dispatch_turn_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_dispatch_leaves_queued_on_rate_limit_exceeded(
    chat_blocked_events,
) -> None:
    """Mid-queue rate-limit lapse: leave the head queued, the next tick
    re-validates. PostHog hears of it once for the pass, not once per row."""
    from backend.copilot.rate_limit import RateLimitExceeded

    db = MagicMock()
    db.update_chat_session_status = AsyncMock()
    rows = [_queued_row("s1"), _queued_row("s2")]
    for row in rows:
        row.metadata.origin = "interactive"
    with (
        _patch_queued_list(rows),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch(
            "backend.copilot.turn_queue.is_user_paywalled",
            new=AsyncMock(return_value=False),
        ),
        patch(
            "backend.copilot.turn_queue.get_global_rate_limits",
            new=AsyncMock(return_value=(100, 1000, None)),
        ),
        patch(
            "backend.copilot.turn_queue.check_rate_limit",
            new=AsyncMock(
                side_effect=RateLimitExceeded(
                    "daily", resets_at=datetime.now(timezone.utc)
                )
            ),
        ),
    ):
        promoted = await turn_queue.dispatch_next_for_user("u1")
    assert promoted is False
    db.update_chat_session_status.assert_not_awaited()
    assert [
        (e["distinct_id"], e["limit"], e["outcome"], e["surface"])
        for e in chat_blocked_events
    ] == [("u1", "daily", "queued", "chat")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "queued_by_admin, ending_turn_by_admin",
    [(True, False), (False, True), (False, False), (True, True)],
)
async def test_a_held_queued_turn_is_marked_as_it_was_queued(
    monkeypatch, queued_by_admin: bool, ending_turn_by_admin: bool
) -> None:
    """The pass runs in the context of the turn that just ended; the event
    for the turn it holds back says who queued that turn, and the ending
    turn's own mark is back in place afterwards."""
    from backend.copilot.rate_limit import RateLimitExceeded

    marked: list[bool] = []

    def capture(distinct_id, event, properties=None, **_kwargs) -> bool:
        if event == "chat_blocked":
            marked.append(posthog_client.is_impersonated())
        return True

    monkeypatch.setattr(posthog_client, "capture", capture)
    stored: dict = {"impersonated": True} if queued_by_admin else {}
    db = MagicMock()
    db.update_chat_session_status = AsyncMock()
    db.get_queued_chat_message = AsyncMock(return_value=_pyd_message(metadata=stored))
    token = posthog_client.set_impersonated(ending_turn_by_admin)
    try:
        with (
            _patch_queued_list([_queued_row("s1")]),
            patch.object(turn_queue, "chat_db", return_value=db),
            patch(
                "backend.copilot.turn_queue.is_user_paywalled",
                new=AsyncMock(return_value=False),
            ),
            patch(
                "backend.copilot.turn_queue.get_global_rate_limits",
                new=AsyncMock(return_value=(100, 1000, None)),
            ),
            patch(
                "backend.copilot.turn_queue.check_rate_limit",
                new=AsyncMock(
                    side_effect=RateLimitExceeded(
                        "daily", resets_at=datetime.now(timezone.utc)
                    )
                ),
            ),
        ):
            promoted = await turn_queue.dispatch_next_for_user("u1")
        assert posthog_client.is_impersonated() is ending_turn_by_admin
    finally:
        posthog_client.reset_impersonated(token)

    assert promoted is False
    assert marked == [queued_by_admin]
    db.get_queued_chat_message.assert_awaited_once_with("s1")


@pytest.mark.asyncio
async def test_a_held_queued_turn_whose_row_cant_be_read_still_waits(
    chat_blocked_events,
) -> None:
    """Reading who queued the turn is for analytics only: when it fails, the
    turn stays queued exactly as before, and the event goes out as the user's."""
    from backend.copilot.rate_limit import RateLimitExceeded

    db = MagicMock()
    db.update_chat_session_status = AsyncMock()
    db.get_queued_chat_message = AsyncMock(side_effect=RuntimeError("db down"))
    with (
        _patch_queued_list([_queued_row("s1")]),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch(
            "backend.copilot.turn_queue.is_user_paywalled",
            new=AsyncMock(return_value=False),
        ),
        patch(
            "backend.copilot.turn_queue.get_global_rate_limits",
            new=AsyncMock(return_value=(100, 1000, None)),
        ),
        patch(
            "backend.copilot.turn_queue.check_rate_limit",
            new=AsyncMock(
                side_effect=RateLimitExceeded(
                    "daily", resets_at=datetime.now(timezone.utc)
                )
            ),
        ),
    ):
        promoted = await turn_queue.dispatch_next_for_user("u1")

    assert promoted is False
    db.update_chat_session_status.assert_not_awaited()
    assert [(e["limit"], e["outcome"]) for e in chat_blocked_events] == [
        ("daily", "queued")
    ]


@pytest.mark.asyncio
async def test_dispatch_defers_on_rate_limit_unavailable() -> None:
    from backend.copilot.rate_limit import RateLimitUnavailable

    db = MagicMock()
    db.update_chat_session_status = AsyncMock()
    with (
        _patch_queued_list([_queued_row()]),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch(
            "backend.copilot.turn_queue.is_user_paywalled",
            new=AsyncMock(return_value=False),
        ),
        patch(
            "backend.copilot.turn_queue.get_global_rate_limits",
            new=AsyncMock(side_effect=RateLimitUnavailable()),
        ),
    ):
        promoted = await turn_queue.dispatch_next_for_user("u1")
    assert promoted is False
    db.update_chat_session_status.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("impersonated", [False, True])
async def test_dispatch_happy_path_claims_and_dispatches(impersonated: bool) -> None:
    """All gates pass → claim session queued → running, build a TurnSlot,
    dispatch_turn, invalidate cache, return True. A turn queued by an
    impersonating admin is promoted as one."""
    head = _queued_row(session_id="s1")
    stored: dict = {"mode": "extended_thinking"}
    if impersonated:
        stored["impersonated"] = True
    pending = _pyd_message(metadata=stored)
    db = MagicMock()
    db.admit_chat_session_turn = AsyncMock(return_value="admitted")
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.get_queued_chat_message = AsyncMock(return_value=pending)
    dispatch_turn_mock = AsyncMock()
    invalidate = AsyncMock()
    with (
        _patch_queued_list([head]),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch(
            "backend.copilot.turn_queue.is_user_paywalled",
            new=AsyncMock(return_value=False),
        ),
        patch(
            "backend.copilot.turn_queue.get_global_rate_limits",
            new=AsyncMock(return_value=(100, 1000, None)),
        ),
        patch(
            "backend.copilot.turn_queue.check_rate_limit",
            new=AsyncMock(),
        ),
        patch(
            "backend.copilot.executor.utils.dispatch_turn",
            new=dispatch_turn_mock,
        ),
        patch.object(turn_queue, "invalidate_session_cache", new=invalidate),
    ):
        promoted = await turn_queue.dispatch_next_for_user("u1")
    assert promoted is True
    dispatch_turn_mock.assert_awaited_once()
    assert dispatch_turn_mock.await_args.kwargs["impersonated"] is impersonated
    invalidate.assert_awaited_once_with("s1")
    # Claimed queued → running under the user's cap; nothing restored.
    assert db.admit_chat_session_turn.await_args.kwargs == {
        "session_id": "s1",
        "user_id": "u1",
        "expect_status": "queued",
        "capacity": turn_queue.get_running_turn_limit(),
    }
    db.update_chat_session_status.assert_not_awaited()


@pytest.mark.asyncio
async def test_dispatch_rolls_claim_back_on_dispatch_failure() -> None:
    """If ``dispatch_turn`` raises after claim, restore the session
    ``running`` → ``queued`` so the next tick can retry."""
    head = _queued_row(session_id="s1")
    pending = _pyd_message(metadata={"mode": "extended_thinking"})
    db = MagicMock()
    db.admit_chat_session_turn = AsyncMock(return_value="admitted")
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.get_queued_chat_message = AsyncMock(return_value=pending)
    dispatch_turn_mock = AsyncMock(side_effect=RuntimeError("RabbitMQ blip"))
    with (
        _patch_queued_list([head]),
        patch.object(turn_queue, "chat_db", return_value=db),
        patch(
            "backend.copilot.turn_queue.is_user_paywalled",
            new=AsyncMock(return_value=False),
        ),
        patch(
            "backend.copilot.turn_queue.get_global_rate_limits",
            new=AsyncMock(return_value=(100, 1000, None)),
        ),
        patch(
            "backend.copilot.turn_queue.check_rate_limit",
            new=AsyncMock(),
        ),
        patch(
            "backend.copilot.executor.utils.dispatch_turn",
            new=dispatch_turn_mock,
        ),
        patch.object(turn_queue, "invalidate_session_cache", new=AsyncMock()),
    ):
        with pytest.raises(RuntimeError, match="RabbitMQ blip"):
            await turn_queue.dispatch_next_for_user("u1")
    # Two transitions: claim then restore.  Redis-side meta cleanup is
    # ``dispatch_turn``'s responsibility (its own try/finally on the
    # ``committed`` flag), not the dispatcher's — see the
    # ``test_dispatch_turn_cleans_redis_on_enqueue_failure`` test in
    # ``executor/utils_test`` for that contract.
    db.admit_chat_session_turn.assert_awaited_once()
    db.update_chat_session_status.assert_awaited_once_with(
        session_id="s1", expect_status="running", status="queued"
    )
