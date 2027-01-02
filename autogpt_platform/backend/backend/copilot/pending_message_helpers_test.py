"""Unit tests for pending_message_helpers."""

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import ANY, AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from backend.copilot import pending_message_helpers as helpers_module
from backend.copilot import pending_message_reconciliation as reconciliation_module
from backend.copilot.model import ChatSession
from backend.copilot.pending_message_helpers import (
    PENDING_CALL_LIMIT,
    QueuePendingMessageResponse,
    SomeoneElsesTurnError,
    StreamRegistryUnavailable,
    check_pending_call_rate,
    combine_pending_with_current,
    drain_pending_safe,
    drained_rows_entry,
    insert_pending_before_last,
    is_turn_in_flight,
    persist_session_safe,
    queue_pending_for_http,
    queue_user_message,
)
from backend.copilot.pending_messages import MAX_PENDING_MESSAGES, PendingMessage
from backend.copilot.service import EmptyUserMessage
from backend.copilot.tree import HELD_IN_TREES_KEY
from backend.data.db_accessors import LiveResourceAccessRevoked
from backend.data.redis_helpers import (
    RedisHashNotTheSenders,
    RedisListCapacityExceeded,
)
from backend.data.workspace_scope import WorkspaceAccessDeniedError


@pytest.fixture(autouse=True)
def allow_live_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    """The caller may act in its chat's scope. The tests of the access check
    and the scope check replace these with their own."""

    scope_db = MagicMock(has_live_resource_access=AsyncMock(return_value=True))
    monkeypatch.setattr(helpers_module, "credit_db", lambda: scope_db)
    monkeypatch.setattr(helpers_module, "require_exact_chat_session_scope", AsyncMock())


# ── check_pending_call_rate ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_check_pending_call_rate_returns_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        helpers_module, "get_redis_async", AsyncMock(return_value=MagicMock())
    )
    monkeypatch.setattr(helpers_module, "incr_with_ttl", AsyncMock(return_value=3))

    result = await check_pending_call_rate("user-1")
    assert result == 3


@pytest.mark.asyncio
async def test_check_pending_call_rate_fails_open_on_redis_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        helpers_module,
        "get_redis_async",
        AsyncMock(side_effect=ConnectionError("down")),
    )

    result = await check_pending_call_rate("user-1")
    assert result == 0


# ── is_turn_in_flight: fail-closed on Redis errors ────────────────────


def _mock_chat_db(
    monkeypatch: pytest.MonkeyPatch, *, status: str | None = "idle"
) -> None:
    """Stub ``chat_db()`` so the ``is_turn_in_flight`` fallthrough that
    reads ``ChatSession.chatStatus`` doesn't hit a real DB connection."""
    db = MagicMock()
    db.get_chat_session_status = AsyncMock(return_value=status)
    monkeypatch.setattr(helpers_module, "chat_db", lambda: db)


@pytest.mark.asyncio
async def test_is_turn_in_flight_returns_false_when_no_active_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Redis says no active stream AND ChatSession is idle → not in flight."""
    monkeypatch.setattr(
        helpers_module,
        "get_active_session_meta",
        AsyncMock(return_value=None),
    )
    _mock_chat_db(monkeypatch, status="idle")
    assert await is_turn_in_flight("sess-1") is False


@pytest.mark.asyncio
async def test_is_turn_in_flight_returns_true_when_queued(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Queued sessions are also in flight even though the Redis stream
    registry has no entry — the dispatcher hasn't claimed the row yet."""
    monkeypatch.setattr(
        helpers_module,
        "get_active_session_meta",
        AsyncMock(return_value=None),
    )
    _mock_chat_db(monkeypatch, status="queued")
    assert await is_turn_in_flight("sess-1") is True


@pytest.mark.asyncio
async def test_is_turn_in_flight_returns_true_when_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active = MagicMock()
    active.status = "running"
    monkeypatch.setattr(
        helpers_module,
        "get_active_session_meta",
        AsyncMock(return_value=active),
    )
    _mock_chat_db(monkeypatch, status="running")
    assert await is_turn_in_flight("sess-1") is True


@pytest.mark.asyncio
async def test_is_turn_in_flight_raises_on_redis_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Redis brown-out must NOT bubble as an unhandled 500. The helper
    raises a typed ``StreamRegistryUnavailable`` so the chat-route
    pre-flight chain can map it to 503 + Retry-After (matching the
    ``RateLimitUnavailable`` mapping for the next pre-flight step)."""
    monkeypatch.setattr(
        helpers_module,
        "get_active_session_meta",
        AsyncMock(side_effect=ConnectionError("redis down")),
    )
    with pytest.raises(StreamRegistryUnavailable):
        await is_turn_in_flight("sess-1")


@pytest.mark.asyncio
async def test_is_turn_in_flight_raises_on_redis_cluster_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``RedisClusterException`` (e.g. ``SlotNotCoveredError`` during a
    GKE rolling restart) does NOT inherit from ``RedisError`` — verify it
    is caught explicitly by the same fail-closed branch."""
    from redis.exceptions import RedisClusterException

    monkeypatch.setattr(
        helpers_module,
        "get_active_session_meta",
        AsyncMock(side_effect=RedisClusterException("slot not covered")),
    )
    with pytest.raises(StreamRegistryUnavailable):
        await is_turn_in_flight("sess-1")


@pytest.mark.asyncio
async def test_is_turn_in_flight_raises_when_chat_status_lookup_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DB-side ``get_chat_session_status`` failure must surface as the
    same typed ``StreamRegistryUnavailable`` the Redis branch raises so
    the HTTP layer's existing 503 + Retry-After mapping covers it.
    Without this the Prisma error would bubble as a raw 500."""
    monkeypatch.setattr(
        helpers_module,
        "get_active_session_meta",
        AsyncMock(return_value=None),
    )
    db = MagicMock()
    db.get_chat_session_status = AsyncMock(side_effect=RuntimeError("db down"))
    monkeypatch.setattr(helpers_module, "chat_db", lambda: db)

    with pytest.raises(StreamRegistryUnavailable):
        await is_turn_in_flight("sess-1")


# ── queue_pending_for_http: gate-then-bump ordering ───────────────────


@pytest.mark.asyncio
async def test_queue_user_message_rejects_revoked_workspace_before_redis_push(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    push = AsyncMock()
    denied = MagicMock(has_live_resource_access=AsyncMock(return_value=False))
    monkeypatch.setattr(helpers_module, "credit_db", lambda: denied)
    monkeypatch.setattr(helpers_module, "push_pending_message", push)

    with pytest.raises(LiveResourceAccessRevoked):
        await queue_user_message(
            session_id="sess-1",
            user_id="user-1",
            organization_id="org-1",
            team_id="team-1",
            message="blocked",
        )

    push.assert_not_awaited()


@pytest.mark.asyncio
async def test_queue_user_message_checks_access_before_the_redis_push(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checked before the message goes to Redis; the drain writes its row
    acting for the user, checked again where it writes through the database
    manager."""
    order: list[str] = []

    async def check(*scope):
        order.append(f"check {scope}")
        return True

    async def push(_session_id, _pending):
        order.append("push")
        return 1

    monkeypatch.setattr(
        helpers_module,
        "credit_db",
        lambda: MagicMock(has_live_resource_access=AsyncMock(side_effect=check)),
    )
    monkeypatch.setattr(
        helpers_module, "push_pending_message", AsyncMock(side_effect=push)
    )
    monkeypatch.setattr(
        helpers_module, "is_turn_in_flight", AsyncMock(return_value=True)
    )

    response = await queue_user_message(
        session_id="sess-1",
        user_id="user-1",
        organization_id="org-1",
        team_id="team-1",
        message="allowed",
    )

    assert response.buffer_length == 1
    assert order == ["check ('user-1', 'org-1', 'team-1', 'execute')", "push"]


@pytest.mark.asyncio
async def test_queue_user_message_rejects_scope_mismatch_before_redis_push(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    push = AsyncMock()
    monkeypatch.setattr(
        helpers_module,
        "require_exact_chat_session_scope",
        AsyncMock(side_effect=LiveResourceAccessRevoked("workspace_access_revoked")),
    )
    monkeypatch.setattr(helpers_module, "push_pending_message", push)

    with pytest.raises(LiveResourceAccessRevoked):
        await queue_user_message(
            session_id="sess-1",
            user_id="user-1",
            organization_id=None,
            team_id=None,
            message="wrong scope",
        )

    push.assert_not_awaited()


@pytest.mark.asyncio
async def test_queue_pending_does_not_charge_rate_on_toctou_409(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the Lua gate refuses the push because the turn just completed,
    the per-user call-rate counter must NOT have been incremented — bumping
    it before the gate would charge a budget tick for every TOCTOU loss
    against turn completion (race that both this endpoint and the POST
    /stream queue-fall-through can trigger)."""
    monkeypatch.setattr(
        helpers_module,
        "queue_user_message",
        AsyncMock(
            return_value=QueuePendingMessageResponse(
                buffer_length=0,
                max_buffer_length=MAX_PENDING_MESSAGES,
                turn_in_flight=False,
            )
        ),
    )
    rate_mock = AsyncMock(return_value=1)
    monkeypatch.setattr(helpers_module, "check_pending_call_rate", rate_mock)
    monkeypatch.setattr(
        helpers_module,
        "resolve_attachable_workspace_files",
        AsyncMock(return_value=[]),
    )

    with pytest.raises(HTTPException) as exc_info:
        await queue_pending_for_http(
            session_id="sess-1",
            user_id="user-1",
            organization_id="org-1",
            team_id="team-1",
            message="hi",
            context=None,
            file_ids=None,
            folder_ids=None,
            expert_id=None,
        )
    assert exc_info.value.status_code == 409
    rate_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_queue_pending_charges_rate_only_after_successful_push(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = QueuePendingMessageResponse(
        buffer_length=2,
        max_buffer_length=MAX_PENDING_MESSAGES,
        turn_in_flight=True,
    )
    queue_mock = AsyncMock(return_value=response)
    monkeypatch.setattr(helpers_module, "queue_user_message", queue_mock)
    rate_mock = AsyncMock(return_value=PENDING_CALL_LIMIT)
    monkeypatch.setattr(helpers_module, "check_pending_call_rate", rate_mock)
    monkeypatch.setattr(
        helpers_module,
        "resolve_attachable_workspace_files",
        AsyncMock(return_value=[]),
    )

    result = await queue_pending_for_http(
        session_id="sess-1",
        user_id="user-1",
        organization_id="org-1",
        team_id="team-1",
        message="hi",
        context=None,
        file_ids=None,
        folder_ids=None,
        expert_id=None,
    )

    assert result is response
    queue_mock.assert_awaited_once()
    rate_mock.assert_awaited_once_with("user-1")


@pytest.mark.asyncio
async def test_a_follow_up_typed_mid_turn_is_stored_as_the_senders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_a_push(monkeypatch, kept=True)
    queue = AsyncMock(
        return_value=QueuePendingMessageResponse(
            buffer_length=1,
            max_buffer_length=MAX_PENDING_MESSAGES,
            turn_in_flight=True,
        )
    )
    monkeypatch.setattr(helpers_module, "queue_user_message", queue)

    await _queue_and_tell(AsyncMock())

    assert queue.await_args.kwargs["author_user_id"] == "user-1"
    pending = PendingMessage(content="and this", author_user_id="user-1")
    session = ChatSession.new("user-1", dry_run=False)
    monkeypatch.setattr(
        reconciliation_module,
        "chat_db",
        lambda: MagicMock(get_chat_messages_by_ids=AsyncMock(return_value=[])),
    )
    rows = await reconciliation_module.reconcile_pending_rows(
        session, [pending], lambda message: message.content
    )
    assert [row.author_user_id for row in rows] == ["user-1"]


@pytest.mark.asyncio
async def test_queue_pending_429_after_push_when_limit_exceeded(
    monkeypatch: pytest.MonkeyPatch,
    chat_blocked_events: list[dict],
) -> None:
    """When the post-push rate counter crosses the limit, the message stays
    in the buffer (next drain will pick it up) but the response is 429 so
    the client backs off."""
    response = QueuePendingMessageResponse(
        buffer_length=3,
        max_buffer_length=MAX_PENDING_MESSAGES,
        turn_in_flight=True,
    )
    queue_mock = AsyncMock(return_value=response)
    monkeypatch.setattr(helpers_module, "queue_user_message", queue_mock)
    monkeypatch.setattr(
        helpers_module,
        "check_pending_call_rate",
        AsyncMock(return_value=PENDING_CALL_LIMIT + 1),
    )
    monkeypatch.setattr(
        helpers_module,
        "resolve_attachable_workspace_files",
        AsyncMock(return_value=[]),
    )

    with pytest.raises(HTTPException) as exc_info:
        await queue_pending_for_http(
            session_id="sess-1",
            user_id="user-1",
            organization_id="org-1",
            team_id="team-1",
            message="hi",
            context=None,
            file_ids=None,
            folder_ids=None,
            expert_id=None,
        )
    assert exc_info.value.status_code == 429
    queue_mock.assert_awaited_once()
    assert chat_blocked_events == [
        {
            "distinct_id": "user-1",
            "reason": "rate_limit",
            "limit": "rate",
            "outcome": "refused",
            "surface": "chat",
            "tier": None,
            "used": PENDING_CALL_LIMIT + 1,
            "cap": PENDING_CALL_LIMIT,
            "resets_at": None,
        }
    ]


# ── queue_pending_for_http: telling the caller of a queued message ──


def _mock_a_push(
    monkeypatch: pytest.MonkeyPatch, *, kept: bool, call_count: int = 1
) -> None:
    monkeypatch.setattr(
        helpers_module,
        "queue_user_message",
        AsyncMock(
            return_value=QueuePendingMessageResponse(
                buffer_length=1 if kept else 0,
                max_buffer_length=MAX_PENDING_MESSAGES,
                turn_in_flight=kept,
            )
        ),
    )
    monkeypatch.setattr(
        helpers_module, "check_pending_call_rate", AsyncMock(return_value=call_count)
    )


async def _queue_and_tell(on_queued: AsyncMock) -> QueuePendingMessageResponse:
    return await queue_pending_for_http(
        session_id="sess-1",
        user_id="user-1",
        organization_id="org-1",
        team_id="team-1",
        message="hi",
        context=None,
        file_ids=None,
        folder_ids=None,
        expert_id=None,
        on_queued=on_queued,
    )


@pytest.mark.asyncio
async def test_queue_pending_tells_the_caller_once_the_message_is_queued(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_a_push(monkeypatch, kept=True)
    on_queued = AsyncMock()

    await _queue_and_tell(on_queued)

    on_queued.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_queue_pending_tells_the_caller_of_a_message_kept_past_the_rate_cap(
    monkeypatch: pytest.MonkeyPatch,
    chat_blocked_events: list[dict],
) -> None:
    """The 429 backs the client off; the message stays queued."""
    _mock_a_push(monkeypatch, kept=True, call_count=PENDING_CALL_LIMIT + 1)
    on_queued = AsyncMock()

    with pytest.raises(HTTPException) as refusal:
        await _queue_and_tell(on_queued)

    assert refusal.value.status_code == 429
    on_queued.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_queue_pending_tells_nothing_of_a_message_it_did_not_keep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _mock_a_push(monkeypatch, kept=False)
    on_queued = AsyncMock()

    with pytest.raises(HTTPException) as refusal:
        await _queue_and_tell(on_queued)

    assert refusal.value.status_code == 409
    on_queued.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("landed", [True, False])
async def test_queue_pending_tells_of_a_cancelled_push_only_when_it_landed(
    monkeypatch: pytest.MonkeyPatch, landed: bool
) -> None:
    _mock_queue_claims(monkeypatch, claim_result="claimed")
    appended = asyncio.Event()
    published = asyncio.Event()
    on_queued = AsyncMock()

    async def push(**_: Any) -> QueuePendingMessageResponse:
        appended.set()
        await published.wait()
        return QueuePendingMessageResponse(
            buffer_length=1 if landed else 0,
            max_buffer_length=MAX_PENDING_MESSAGES,
            turn_in_flight=landed,
        )

    monkeypatch.setattr(helpers_module, "queue_user_message", push)
    request = asyncio.create_task(
        queue_pending_for_http(
            session_id="sess-1",
            user_id="user-1",
            organization_id="org-1",
            team_id="team-1",
            message="hi",
            context=None,
            file_ids=None,
            folder_ids=None,
            expert_id=None,
            client_message_id="scoped-msg-1",
            on_queued=on_queued,
        )
    )
    await appended.wait()
    request.cancel()
    await asyncio.sleep(0)
    published.set()

    with pytest.raises(asyncio.CancelledError):
        await request

    assert on_queued.await_count == (1 if landed else 0)


# ── queue_pending_for_http: client message id (SECRT-2695) ──────────


def _mock_queue_claims(
    monkeypatch: pytest.MonkeyPatch, *, claim_result: str
) -> tuple[AsyncMock, AsyncMock, AsyncMock]:
    claim = AsyncMock(return_value=claim_result)
    accept = AsyncMock()
    release = AsyncMock()
    monkeypatch.setattr(helpers_module, "claim_client_message", claim)
    monkeypatch.setattr(helpers_module, "accept_client_message", accept)
    monkeypatch.setattr(helpers_module, "release_client_message", release)
    monkeypatch.setattr(helpers_module, "peek_pending_count", AsyncMock(return_value=1))
    return claim, accept, release


async def _queue_with_client_id() -> QueuePendingMessageResponse:
    return await queue_pending_for_http(
        session_id="sess-1",
        user_id="user-1",
        organization_id=None,
        team_id=None,
        message="hi",
        context=None,
        file_ids=None,
        folder_ids=None,
        expert_id=None,
        client_message_id="scoped-msg-1",
    )


@pytest.mark.asyncio
async def test_queue_pending_skips_retransmit_of_an_accepted_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retransmit is answered as accepted without a second push or a
    rate tick, and says the turn is in flight so the client does not fall
    back to POST /stream."""
    _mock_queue_claims(monkeypatch, claim_result="accepted")
    queue_mock = AsyncMock()
    monkeypatch.setattr(helpers_module, "queue_user_message", queue_mock)
    rate_mock = AsyncMock(return_value=1)
    monkeypatch.setattr(helpers_module, "check_pending_call_rate", rate_mock)

    result = await _queue_with_client_id()

    assert result.turn_in_flight is True
    assert result.buffer_length == 1
    queue_mock.assert_not_awaited()
    rate_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_queue_pending_keeps_the_claim_once_the_push_lands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    claim, accept, release = _mock_queue_claims(monkeypatch, claim_result="claimed")
    monkeypatch.setattr(
        helpers_module,
        "queue_user_message",
        AsyncMock(
            return_value=QueuePendingMessageResponse(
                buffer_length=1,
                max_buffer_length=MAX_PENDING_MESSAGES,
                turn_in_flight=True,
            )
        ),
    )
    monkeypatch.setattr(
        helpers_module, "check_pending_call_rate", AsyncMock(return_value=1)
    )

    await _queue_with_client_id()

    claim.assert_awaited_once_with("sess-1", "scoped-msg-1", ANY)
    accept.assert_awaited_once_with("sess-1", "scoped-msg-1", ANY, pending=True)
    release.assert_not_awaited()


@pytest.mark.asyncio
async def test_queue_pending_releases_the_claim_when_the_turn_is_someone_elses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The sender can send the same message again once that turn has ended."""
    _, accept, release = _mock_queue_claims(monkeypatch, claim_result="claimed")
    monkeypatch.setattr(
        helpers_module,
        "queue_user_message",
        AsyncMock(side_effect=RedisHashNotTheSenders()),
    )

    with pytest.raises(SomeoneElsesTurnError):
        await _queue_with_client_id()

    release.assert_awaited_once_with("sess-1", "scoped-msg-1", ANY)
    accept.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_message_for_its_senders_own_turn_needs_a_running_turn() -> None:
    with pytest.raises(ValueError, match="require_turn_in_flight"):
        await queue_user_message(
            session_id="sess-1",
            user_id="user-1",
            organization_id=None,
            team_id=None,
            message="hi",
            own_turn_only=True,
        )


@pytest.mark.asyncio
async def test_queue_pending_releases_the_claim_when_the_push_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The turn ended before the push: the route falls through to start a
    turn with the same id, which needs the claim back."""
    _, accept, release = _mock_queue_claims(monkeypatch, claim_result="claimed")
    monkeypatch.setattr(
        helpers_module,
        "queue_user_message",
        AsyncMock(
            return_value=QueuePendingMessageResponse(
                buffer_length=0,
                max_buffer_length=MAX_PENDING_MESSAGES,
                turn_in_flight=False,
            )
        ),
    )

    with pytest.raises(HTTPException) as exc_info:
        await _queue_with_client_id()

    assert exc_info.value.status_code == 409
    release.assert_awaited_once_with("sess-1", "scoped-msg-1", ANY)
    accept.assert_not_awaited()


@pytest.mark.asyncio
async def test_queue_pending_releases_the_claim_when_the_push_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, accept, release = _mock_queue_claims(monkeypatch, claim_result="claimed")
    monkeypatch.setattr(
        helpers_module,
        "queue_user_message",
        AsyncMock(side_effect=ConnectionError("down")),
    )

    with pytest.raises(ConnectionError):
        await _queue_with_client_id()

    release.assert_awaited_once_with("sess-1", "scoped-msg-1", ANY)
    accept.assert_not_awaited()


@pytest.mark.asyncio
async def test_queue_pending_releases_the_claim_when_the_buffer_is_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, accept, release = _mock_queue_claims(monkeypatch, claim_result="claimed")
    monkeypatch.setattr(
        helpers_module,
        "queue_user_message",
        AsyncMock(side_effect=RedisListCapacityExceeded()),
    )
    rate = AsyncMock(return_value=1)
    monkeypatch.setattr(helpers_module, "check_pending_call_rate", rate)

    with pytest.raises(HTTPException) as exc_info:
        await _queue_with_client_id()

    assert exc_info.value.status_code == 429
    assert exc_info.value.headers == {
        "Retry-After": "5",
        "X-Error-Code": "pending_buffer_full",
    }
    release.assert_awaited_once_with("sess-1", "scoped-msg-1", ANY)
    accept.assert_not_awaited()
    rate.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("landed", [True, False])
async def test_queue_pending_settles_the_claim_by_the_push_when_cancelled(
    monkeypatch: pytest.MonkeyPatch, landed: bool
) -> None:
    """The request is cancelled after the append, while the push still awaits
    its SPUBLISH: the push finishes and the claim follows its real outcome,
    so a retry of a message that is already queued is not pushed again."""
    _, accept, release = _mock_queue_claims(monkeypatch, claim_result="claimed")
    appended = asyncio.Event()
    published = asyncio.Event()

    async def push(**_: Any) -> QueuePendingMessageResponse:
        appended.set()
        await published.wait()
        return QueuePendingMessageResponse(
            buffer_length=1 if landed else 0,
            max_buffer_length=MAX_PENDING_MESSAGES,
            turn_in_flight=landed,
        )

    monkeypatch.setattr(helpers_module, "queue_user_message", push)
    request = asyncio.create_task(_queue_with_client_id())
    await appended.wait()
    request.cancel()
    await asyncio.sleep(0)
    published.set()

    with pytest.raises(asyncio.CancelledError):
        await request

    if landed:
        accept.assert_awaited_once_with("sess-1", "scoped-msg-1", ANY, pending=True)
        release.assert_not_awaited()
    else:
        release.assert_awaited_once_with("sess-1", "scoped-msg-1", ANY)
        accept.assert_not_awaited()


@pytest.mark.asyncio
async def test_queue_pending_settles_the_claim_when_cancelled_again_while_settling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second cancellation while the claim is being settled must not cut the
    push or the settle short, or the reservation is left to lapse."""
    _, accept, release = _mock_queue_claims(monkeypatch, claim_result="claimed")
    appended = asyncio.Event()
    published = asyncio.Event()

    async def push(**_: Any) -> QueuePendingMessageResponse:
        appended.set()
        await published.wait()
        return QueuePendingMessageResponse(
            buffer_length=1,
            max_buffer_length=MAX_PENDING_MESSAGES,
            turn_in_flight=True,
        )

    monkeypatch.setattr(helpers_module, "queue_user_message", push)
    request = asyncio.create_task(_queue_with_client_id())
    await appended.wait()
    request.cancel()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    request.cancel()
    await asyncio.sleep(0)
    published.set()

    with pytest.raises(asyncio.CancelledError):
        await request

    accept.assert_awaited_once_with("sess-1", "scoped-msg-1", ANY, pending=True)
    release.assert_not_awaited()


@pytest.mark.asyncio
async def test_queue_pending_tells_a_copy_to_retry_while_the_first_is_unsettled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first copy is still being pushed, so this one can be told neither
    that the message was taken nor that it was refused."""
    _, accept, release = _mock_queue_claims(monkeypatch, claim_result="reserved")
    queue_mock = AsyncMock()
    monkeypatch.setattr(helpers_module, "queue_user_message", queue_mock)

    with pytest.raises(HTTPException) as exc_info:
        await _queue_with_client_id()

    assert exc_info.value.status_code == 503
    queue_mock.assert_not_awaited()
    accept.assert_not_awaited()
    release.assert_not_awaited()


@pytest.mark.asyncio
async def test_queue_pending_retransmit_is_accepted_when_the_count_lookup_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The buffer length is informational, so a Redis error reading it still
    answers the copy as accepted rather than failing it."""
    _mock_queue_claims(monkeypatch, claim_result="accepted")
    monkeypatch.setattr(
        helpers_module,
        "peek_pending_count",
        AsyncMock(side_effect=ConnectionError("down")),
    )

    result = await _queue_with_client_id()

    assert result.turn_in_flight is True
    assert result.buffer_length == 0


@pytest.mark.asyncio
async def test_check_pending_call_rate_at_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        helpers_module, "get_redis_async", AsyncMock(return_value=MagicMock())
    )
    monkeypatch.setattr(
        helpers_module,
        "incr_with_ttl",
        AsyncMock(return_value=PENDING_CALL_LIMIT + 1),
    )

    result = await check_pending_call_rate("user-1")
    assert result > PENDING_CALL_LIMIT


# ── drain_pending_safe ─────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_drain_pending_safe_returns_pending_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``drain_pending_safe`` now returns the structured ``PendingMessage``
    objects (not pre-formatted strings) so the auto-continue re-queue path
    can preserve ``file_ids`` / ``context`` on rollback."""
    msgs = [
        PendingMessage(content="hello", file_ids=["f1"]),
        PendingMessage(content="world"),
    ]
    monkeypatch.setattr(
        helpers_module, "drain_pending_messages", AsyncMock(return_value=msgs)
    )

    result = await drain_pending_safe("sess-1")
    assert result == msgs
    # Structured metadata survives — the bug r3105523410 guard.
    assert result[0].file_ids == ["f1"]


@pytest.mark.asyncio
async def test_drain_pending_safe_returns_empty_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        helpers_module,
        "drain_pending_messages",
        AsyncMock(side_effect=RuntimeError("redis down")),
    )

    result = await drain_pending_safe("sess-1", "[Test]")
    assert result == []


@pytest.mark.asyncio
async def test_drain_pending_safe_empty_buffer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        helpers_module, "drain_pending_messages", AsyncMock(return_value=[])
    )

    result = await drain_pending_safe("sess-1")
    assert result == []


@pytest.mark.asyncio
async def test_drain_pending_safe_refuses_a_backlog_drain_that_also_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn's first look and its last are different drains; asking for both
    must not quietly run just one of them."""
    drains = {
        name: AsyncMock(return_value=[])
        for name in ("drain_pending_messages", "drain_pending_or_close")
    }
    for name, drain in drains.items():
        monkeypatch.setattr(helpers_module, name, drain)

    with pytest.raises(ValueError):
        await drain_pending_safe("sess-1", drain_backlog=True, close_for_turn="t1")

    assert [d.await_count for d in drains.values()] == [0, 0]


# ── combine_pending_with_current ───────────────────────────────────────


def test_combine_before_current_when_pending_older() -> None:
    """Pending typed before the /stream request → goes ahead of current
    (prior-turn / inter-turn case)."""
    pending = [
        PendingMessage(content="older_a", enqueued_at=100.0),
        PendingMessage(content="older_b", enqueued_at=110.0),
    ]
    result = combine_pending_with_current(
        pending, "current_msg", request_arrival_at=120.0
    )
    assert result == "older_a\n\nolder_b\n\ncurrent_msg"


def test_combine_after_current_when_pending_newer() -> None:
    """Pending queued AFTER the /stream request arrived → goes after
    current.  This is the race path where user hits enter twice in quick
    succession (second press goes through the queue endpoint while the
    first /stream is still processing)."""
    pending = [
        PendingMessage(content="race_followup", enqueued_at=125.0),
    ]
    result = combine_pending_with_current(
        pending, "current_msg", request_arrival_at=120.0
    )
    assert result == "current_msg\n\nrace_followup"


def test_combine_mixed_before_and_after() -> None:
    """Mixed bucket: older items first, current, then newer race items."""
    pending = [
        PendingMessage(content="way_older", enqueued_at=50.0),
        PendingMessage(content="race_fast_follow", enqueued_at=125.0),
        PendingMessage(content="also_older", enqueued_at=80.0),
    ]
    result = combine_pending_with_current(
        pending, "current_msg", request_arrival_at=120.0
    )
    # Enqueue order preserved within each bucket (stable partition).
    assert result == "way_older\n\nalso_older\n\ncurrent_msg\n\nrace_fast_follow"


def test_combine_no_current_joins_pending() -> None:
    """Auto-continue case: no current message, just drained pending."""
    pending = [PendingMessage(content="a"), PendingMessage(content="b")]
    result = combine_pending_with_current(pending, None, request_arrival_at=0.0)
    assert result == "a\n\nb"


def test_combine_legacy_zero_timestamp_sorts_before() -> None:
    """A ``PendingMessage`` from before this field existed (default 0.0)
    should sort as "before everything" — safe pre-fix behaviour."""
    pending = [PendingMessage(content="legacy", enqueued_at=0.0)]
    result = combine_pending_with_current(
        pending, "current_msg", request_arrival_at=120.0
    )
    assert result == "legacy\n\ncurrent_msg"


def test_combine_missing_request_arrival_falls_back_to_before() -> None:
    """If the HTTP handler didn't stamp ``request_arrival_at`` (0.0
    default — older queue entries) the combine degrades gracefully to
    the pre-fix behaviour: all pending goes before current."""
    pending = [
        PendingMessage(content="a", enqueued_at=500.0),
        PendingMessage(content="b", enqueued_at=1000.0),
    ]
    result = combine_pending_with_current(pending, "current", request_arrival_at=0.0)
    assert result == "a\n\nb\n\ncurrent"


# ── insert_pending_before_last ─────────────────────────────────────────


def _make_session(*contents: str) -> Any:
    session = MagicMock()
    session.messages = [MagicMock(role="user", content=c) for c in contents]
    return session


def test_insert_pending_before_last_single_existing_message() -> None:
    session = _make_session("current")
    insert_pending_before_last(session, ["queued"])
    assert session.messages[0].content == "queued"
    assert session.messages[1].content == "current"


def test_insert_pending_before_last_multiple_pending() -> None:
    session = _make_session("current")
    insert_pending_before_last(session, ["p1", "p2"])
    contents = [m.content for m in session.messages]
    assert contents == ["p1", "p2", "current"]


def test_insert_pending_before_last_empty_session() -> None:
    session = _make_session()
    insert_pending_before_last(session, ["queued"])
    assert session.messages[0].content == "queued"


def test_insert_pending_before_last_no_texts_is_noop() -> None:
    session = _make_session("current")
    insert_pending_before_last(session, [])
    assert len(session.messages) == 1


# ── persist_session_safe ───────────────────────────────────────────────


@pytest.mark.asyncio
async def test_persist_session_safe_returns_updated_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = MagicMock()
    updated = MagicMock()
    monkeypatch.setattr(
        helpers_module, "upsert_chat_session", AsyncMock(return_value=updated)
    )

    result = await persist_session_safe(original, "[Test]")
    assert result is updated


@pytest.mark.asyncio
async def test_persist_session_safe_returns_original_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = MagicMock()
    monkeypatch.setattr(
        helpers_module,
        "upsert_chat_session",
        AsyncMock(side_effect=Exception("db error")),
    )

    result = await persist_session_safe(original, "[Test]")
    assert result is original


# ── persist_pending_as_user_rows ───────────────────────────────────────


class _FakeTranscript:
    """Minimal TranscriptBuilder shim — records append_user + snapshot/restore."""

    def __init__(self) -> None:
        self.entries: list[str] = []

    def append_user(self, content: str, uuid: str | None = None) -> None:
        self.entries.append(content)

    def snapshot(self) -> list[str]:
        return list(self.entries)

    def restore(self, snap: list[str]) -> None:
        self.entries = list(snap)


def _make_chat_message_class(
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    """Return a simple ChatMessage stand-in that tracks sequence."""

    class _Msg:
        def __init__(
            self,
            role: str,
            content: str,
            metadata: dict[str, Any] | None = None,
            id: str | None = None,
            author_user_id: str | None = None,
        ) -> None:
            self.id = id
            self.role = role
            self.content = content
            self.metadata = metadata
            self.author_user_id = author_user_id
            self.sequence: int | None = None

    monkeypatch.setattr(helpers_module, "ChatMessage", _Msg)
    monkeypatch.setattr(
        "backend.copilot.pending_message_reconciliation.ChatMessage", _Msg
    )
    monkeypatch.setattr(
        "backend.copilot.pending_message_reconciliation.chat_db",
        lambda: MagicMock(get_chat_messages_by_ids=AsyncMock(return_value=[])),
    )
    return _Msg


@pytest.mark.asyncio
async def test_persist_pending_empty_list_is_noop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.copilot.pending_message_helpers import persist_pending_as_user_rows

    _make_chat_message_class(monkeypatch)
    session = MagicMock()
    session.messages = []
    tb = _FakeTranscript()
    monkeypatch.setattr(helpers_module, "upsert_chat_session", AsyncMock())
    monkeypatch.setattr(helpers_module, "push_pending_message", AsyncMock())

    ok = await persist_pending_as_user_rows(session, tb, [], log_prefix="[T]")
    assert ok is True
    assert session.messages == []
    assert tb.entries == []


@pytest.mark.asyncio
async def test_persist_pending_happy_path_appends_and_returns_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.copilot.pending_message_helpers import persist_pending_as_user_rows
    from backend.copilot.pending_messages import PendingMessage as PM

    _make_chat_message_class(monkeypatch)
    session = MagicMock()
    session.session_id = "sess"
    session.messages = []
    tb = _FakeTranscript()

    async def _fake_upsert(sess: Any) -> Any:
        # Simulate the DB back-filling sequence numbers on success.
        for i, m in enumerate(sess.messages):
            m.sequence = i
        return sess

    monkeypatch.setattr(helpers_module, "upsert_chat_session", _fake_upsert)
    push_mock = AsyncMock()
    monkeypatch.setattr(helpers_module, "push_pending_message", push_mock)

    pending = [PM(content="a"), PM(content="b")]
    ok = await persist_pending_as_user_rows(session, tb, pending, log_prefix="[T]")
    assert ok is True
    assert [m.content for m in session.messages] == ["a", "b"]
    assert [m.id for m in session.messages] == [message.id for message in pending]
    assert tb.entries == ["a", "b"]
    push_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_persist_pending_copies_metadata_onto_the_user_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A session-to-session message keeps its sender on the persisted row;
    a human follow-up gets no metadata at all."""
    from backend.copilot.pending_message_helpers import persist_pending_as_user_rows
    from backend.copilot.pending_messages import PendingMessage as PM

    _make_chat_message_class(monkeypatch)
    session = MagicMock()
    session.session_id = "sess"
    session.messages = []

    async def _fake_upsert(sess: Any) -> Any:
        for i, m in enumerate(sess.messages):
            m.sequence = i
        return sess

    monkeypatch.setattr(helpers_module, "upsert_chat_session", _fake_upsert)
    monkeypatch.setattr(helpers_module, "push_pending_message", AsyncMock())

    provenance = {"from_session_id": "sess-parent", "from_expert_id": "expert-a"}
    pending = [PM(content="from a teammate", metadata=provenance), PM(content="me")]
    ok = await persist_pending_as_user_rows(session, None, pending, log_prefix="[T]")
    assert ok is True
    assert [m.metadata for m in session.messages] == [provenance, None]


@pytest.mark.asyncio
async def test_queue_user_message_stamps_metadata_on_the_pending_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.copilot.pending_message_helpers import queue_user_message

    push_mock = AsyncMock(return_value=1)
    monkeypatch.setattr(helpers_module, "push_pending_message", push_mock)
    monkeypatch.setattr(
        helpers_module, "is_turn_in_flight", AsyncMock(return_value=False)
    )

    provenance = {"from_session_id": "sess-parent", "from_expert_id": None}
    await queue_user_message(
        user_id="user-1",
        organization_id=None,
        team_id=None,
        session_id="sess",
        message="hi",
        metadata=provenance,
    )
    assert push_mock.await_args.args[1].metadata == provenance

    await queue_user_message(
        user_id="user-1",
        organization_id=None,
        team_id=None,
        session_id="sess",
        message="typed",
    )
    assert push_mock.await_args.args[1].metadata is None


@pytest.mark.asyncio
async def test_queue_user_message_in_flight_gate_keeps_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.copilot.pending_message_helpers import queue_user_message

    gated_push = AsyncMock(return_value=2)
    monkeypatch.setattr(
        helpers_module, "push_pending_message_if_session_running", gated_push
    )

    provenance = {"from_session_id": "sess-parent", "from_expert_id": None}
    state = await queue_user_message(
        session_id="sess",
        user_id="user-1",
        organization_id=None,
        team_id=None,
        message="hi",
        require_turn_in_flight=True,
        metadata=provenance,
    )
    assert state.turn_in_flight is True
    assert gated_push.await_args.args[1].metadata == provenance


@pytest.mark.asyncio
async def test_persist_pending_no_transcript_path_skips_transcript(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Turn-start drain: passing ``transcript_builder=None`` MUST NOT touch
    the transcript — it would triple-count pending entries in the next
    turn's ``--resume`` context (the combined ``current_message`` is what
    gets written to transcript at turn-end)."""
    from backend.copilot.pending_message_helpers import persist_pending_as_user_rows
    from backend.copilot.pending_messages import PendingMessage as PM

    _make_chat_message_class(monkeypatch)
    session = MagicMock()
    session.session_id = "sess"
    session.messages = []

    async def _fake_upsert(sess: Any) -> Any:
        for i, m in enumerate(sess.messages):
            m.sequence = i
        return sess

    monkeypatch.setattr(helpers_module, "upsert_chat_session", _fake_upsert)

    pending = [PM(content="chip-1"), PM(content="chip-2")]
    ok = await persist_pending_as_user_rows(session, None, pending, log_prefix="[T]")
    assert ok is True
    assert [m.content for m in session.messages] == ["chip-1", "chip-2"]
    assert [m.sequence for m in session.messages] == [0, 1]


@pytest.mark.asyncio
async def test_turn_start_drain_invariants_one_bubble_per_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Locks the chip-queue invariant that's broken five different ways
    in this PR's history.

    After a turn-start drain in the SDK / baseline service, the on-disk
    ``session.messages`` MUST satisfy all of:

      1. **N+1 user rows total** (1 routes.py-saved row + N pending).
      2. **Original row carries the wrapped envelopes** but NOT any
         pending text — the bubble in the UI shows just the original
         send (markdown strips the trusted ``<env_context>`` /
         ``<user_context>`` blocks for display).
      3. **Each pending row carries its raw chip text alone** — no
         envelopes, no neighbours' texts joined with ``\\n\\n``.
      4. The COMBINED ``current_message`` is what the model sees this
         turn (and lands in the transcript at turn-end via
         ``append_user``) — separate from the per-row DB state.

    Past regressions this test would have caught:

      a. Persisting pending BEFORE ``inject_user_context`` (pending row
         received the full wrapped+combined string from inject's
         reverse-walk → bubble showed everything twice).
      b. Wrapping the COMBINED text in ``inject_user_context`` (original
         row carried both texts → chip text duplicated across two
         bubbles).
      c. Pre-PR behaviour: combining everything into the existing row
         (one bubble with ``"send\\n\\nchip"`` joined, chip's
         cardinality lost).
    """
    from backend.copilot.pending_message_helpers import (
        combine_pending_with_current,
        persist_pending_as_user_rows,
    )
    from backend.copilot.pending_messages import PendingMessage as PM

    _make_chat_message_class(monkeypatch)
    session = MagicMock()
    session.session_id = "sess"
    # Routes.py pre-saved the original send at seq=0.  inject_user_context
    # then wrapped its content with envelopes (simulated here).
    session.messages = [
        MagicMock(
            role="user",
            content=(
                "<env_context>\nworking_dir: /tmp/copilot-sess\n</env_context>\n\n"
                "<user_context>\nbio\n</user_context>\n\n"
                "can you sleep for 2 seconds then 3 seconds"
            ),
            sequence=0,
        )
    ]

    async def _fake_upsert(sess: Any) -> Any:
        # Simulate DB sequence back-fill on the rows that don't have one.
        next_seq = (
            max(
                (m.sequence for m in sess.messages if m.sequence is not None),
                default=-1,
            )
            + 1
        )
        for m in sess.messages:
            if m.sequence is None:
                m.sequence = next_seq
                next_seq += 1
        return sess

    monkeypatch.setattr(helpers_module, "upsert_chat_session", _fake_upsert)

    pending = [PM(content="oh sleep 4 secs in between", enqueued_at=0.0)]
    original = "can you sleep for 2 seconds then 3 seconds"

    # Step 1: combine for the model's prompt.  Result is what the SDK CLI
    # sees as the current-turn user input.
    combined = combine_pending_with_current(pending, original, request_arrival_at=0.0)
    assert "can you sleep for 2 seconds then 3 seconds" in combined
    assert "oh sleep 4 secs in between" in combined

    # Step 2: persist pending as separate user rows; transcript untouched.
    ok = await persist_pending_as_user_rows(session, None, pending, log_prefix="[T]")
    assert ok is True

    # Invariant 1: N+1 user rows.
    assert len(session.messages) == 2

    # Invariant 2: original row keeps wrapped envelopes; no pending text.
    original_row = session.messages[0]
    assert "<env_context>" in original_row.content
    assert "<user_context>" in original_row.content
    assert "can you sleep" in original_row.content
    assert "oh sleep 4 secs" not in original_row.content, (
        "regression: original row absorbed pending text — "
        "inject ran on the combined string instead of the original send"
    )

    # Invariant 3: pending row is raw chip text only.
    chip_row = session.messages[1]
    assert (
        chip_row.content == "oh sleep 4 secs in between"
    ), f"regression: chip row content drifted from raw text — got {chip_row.content!r}"
    assert "<env_context>" not in chip_row.content
    assert "can you sleep" not in chip_row.content, (
        "regression: chip row absorbed original text — "
        "persist ran before inject, or the chip was joined with `\\n\\n`"
    )


@pytest.mark.asyncio
async def test_persist_pending_rollback_when_sequence_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.copilot.pending_message_helpers import persist_pending_as_user_rows
    from backend.copilot.pending_messages import PendingMessage as PM

    _make_chat_message_class(monkeypatch)
    session = MagicMock()
    session.session_id = "sess"
    # Prior state — anchor point is len(messages) before the helper runs.
    session.messages = []
    tb = _FakeTranscript()
    tb.entries = ["earlier-entry"]

    async def _fake_upsert_fails_silently(sess: Any) -> Any:
        # Simulate the "persist swallowed the error" branch — sequences stay None.
        return sess

    monkeypatch.setattr(
        helpers_module, "upsert_chat_session", _fake_upsert_fails_silently
    )
    push_mock = AsyncMock()
    monkeypatch.setattr(helpers_module, "restore_pending_messages", push_mock)

    pending = [PM(content="a"), PM(content="b")]
    ok = await persist_pending_as_user_rows(session, tb, pending, log_prefix="[T]")

    assert ok is False
    # Rollback: session.messages trimmed to anchor, transcript restored.
    assert session.messages == []
    assert tb.entries == ["earlier-entry"]
    # Both pending messages re-queued.
    push_mock.assert_awaited_once_with("sess", pending)


@pytest.mark.asyncio
async def test_persist_pending_rollback_calls_on_rollback_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Baseline's openai_messages trim runs via the on_rollback hook."""
    from backend.copilot.pending_message_helpers import persist_pending_as_user_rows
    from backend.copilot.pending_messages import PendingMessage as PM

    _make_chat_message_class(monkeypatch)
    session = MagicMock()
    session.session_id = "sess"
    session.messages = []
    tb = _FakeTranscript()

    async def _fails(sess: Any) -> Any:
        return sess

    monkeypatch.setattr(helpers_module, "upsert_chat_session", _fails)
    monkeypatch.setattr(helpers_module, "restore_pending_messages", AsyncMock())

    on_rollback_calls: list[int] = []

    def _on_rollback(anchor: int) -> None:
        on_rollback_calls.append(anchor)

    await persist_pending_as_user_rows(
        session,
        tb,
        [PM(content="x")],
        log_prefix="[T]",
        on_rollback=_on_rollback,
    )
    assert on_rollback_calls == [0]


@pytest.mark.asyncio
async def test_persist_pending_uses_custom_content_of(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.copilot.pending_message_helpers import persist_pending_as_user_rows
    from backend.copilot.pending_messages import PendingMessage as PM

    _make_chat_message_class(monkeypatch)
    session = MagicMock()
    session.session_id = "sess"
    session.messages = []
    tb = _FakeTranscript()

    async def _ok(sess: Any) -> Any:
        for i, m in enumerate(sess.messages):
            m.sequence = i
        return sess

    monkeypatch.setattr(helpers_module, "upsert_chat_session", _ok)
    monkeypatch.setattr(helpers_module, "restore_pending_messages", AsyncMock())

    await persist_pending_as_user_rows(
        session,
        tb,
        [PM(content="raw")],
        log_prefix="[T]",
        content_of=lambda pm: f"FORMATTED:{pm.content}",
    )
    assert session.messages[0].content == "FORMATTED:raw"
    assert tb.entries == ["FORMATTED:raw"]


@pytest.mark.asyncio
async def test_persist_pending_swallows_requeue_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A broken restore_pending_messages on rollback must not raise upward —
    the rollback still needs to trim state even if re-queue fails."""
    from backend.copilot.pending_message_helpers import persist_pending_as_user_rows
    from backend.copilot.pending_messages import PendingMessage as PM

    _make_chat_message_class(monkeypatch)
    session = MagicMock()
    session.session_id = "sess"
    session.messages = []
    tb = _FakeTranscript()

    async def _fails(sess: Any) -> Any:
        return sess

    monkeypatch.setattr(helpers_module, "upsert_chat_session", _fails)
    monkeypatch.setattr(
        helpers_module,
        "restore_pending_messages",
        AsyncMock(side_effect=RuntimeError("redis down")),
    )

    ok = await persist_pending_as_user_rows(
        session, tb, [PM(content="x")], log_prefix="[T]"
    )
    # Still returns False (rolled back) — exception was logged + swallowed.
    assert ok is False


# ── queue_pending_for_http: expert file scope ─────────────────────────


@pytest.mark.asyncio
async def test_queue_pending_rejects_file_outside_expert_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue_mock = AsyncMock()
    monkeypatch.setattr(helpers_module, "queue_user_message", queue_mock)
    monkeypatch.setattr(
        helpers_module, "check_pending_call_rate", AsyncMock(return_value=1)
    )
    monkeypatch.setattr(
        helpers_module,
        "resolve_attachable_workspace_files",
        AsyncMock(side_effect=WorkspaceAccessDeniedError("outside: secret.pdf")),
    )

    with pytest.raises(HTTPException) as exc_info:
        await queue_pending_for_http(
            session_id="sess-1",
            user_id="user-1",
            organization_id=None,
            team_id=None,
            message="hi",
            context=None,
            file_ids=["aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"],
            folder_ids=None,
            expert_id="expert-a",
        )
    assert exc_info.value.status_code == 400
    assert "secret.pdf" in exc_info.value.detail
    queue_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_queue_pending_resolves_files_against_the_session_expert(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = QueuePendingMessageResponse(
        buffer_length=1,
        max_buffer_length=MAX_PENDING_MESSAGES,
        turn_in_flight=True,
    )
    monkeypatch.setattr(
        helpers_module, "queue_user_message", AsyncMock(return_value=response)
    )
    monkeypatch.setattr(
        helpers_module, "check_pending_call_rate", AsyncMock(return_value=1)
    )
    resolve_mock = AsyncMock(return_value=[SimpleNamespace(id="file-1")])
    monkeypatch.setattr(
        helpers_module, "resolve_attachable_workspace_files", resolve_mock
    )

    await queue_pending_for_http(
        session_id="sess-1",
        user_id="user-1",
        organization_id=None,
        team_id=None,
        message="hi",
        context=None,
        file_ids=["file-1"],
        folder_ids=None,
        expert_id="expert-a",
    )

    resolve_mock.assert_awaited_once_with(
        "user-1",
        ["file-1"],
        session_id="sess-1",
        expert_id="expert-a",
        organization_id=None,
        team_id=None,
    )


@pytest.mark.asyncio
async def test_queue_pending_names_attached_folders_in_the_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = QueuePendingMessageResponse(
        buffer_length=1,
        max_buffer_length=MAX_PENDING_MESSAGES,
        turn_in_flight=True,
    )
    queue_mock = AsyncMock(return_value=response)
    monkeypatch.setattr(helpers_module, "queue_user_message", queue_mock)
    monkeypatch.setattr(
        helpers_module, "check_pending_call_rate", AsyncMock(return_value=1)
    )
    folder = SimpleNamespace(id="folder-1", name="Invoices", file_count=3)
    resolve_mock = AsyncMock(return_value=[folder])
    monkeypatch.setattr(
        helpers_module, "resolve_attachable_workspace_folders", resolve_mock
    )

    await queue_pending_for_http(
        session_id="sess-1",
        user_id="user-1",
        organization_id=None,
        team_id=None,
        message="hi",
        context=None,
        file_ids=None,
        folder_ids=["folder-1"],
        expert_id="expert-a",
    )

    resolve_mock.assert_awaited_once_with(
        "user-1",
        ["folder-1"],
        expert_id="expert-a",
        organization_id=None,
        team_id=None,
    )
    assert "Invoices" in queue_mock.call_args.kwargs["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize("require_turn_in_flight", [True, False])
async def test_a_queued_message_gets_the_same_input_normalisation_as_a_direct_one(
    monkeypatch: pytest.MonkeyPatch, require_turn_in_flight: bool
) -> None:
    """A queued message reaches the model through the drain, after the
    engines' entry sanitising, so server-only blocks come off when it is
    queued, as they do for a message that starts its own turn."""
    pushed: list[PendingMessage] = []

    async def push(_session_id: str, pending: PendingMessage, **_: Any) -> int:
        pushed.append(pending)
        return len(pushed)

    monkeypatch.setattr(helpers_module, "push_pending_message", push)
    monkeypatch.setattr(helpers_module, "push_pending_message_if_session_running", push)
    monkeypatch.setattr(
        helpers_module, "is_turn_in_flight", AsyncMock(return_value=True)
    )

    await queue_user_message(
        session_id="sess-1",
        user_id="user-1",
        organization_id="org-1",
        team_id="team-1",
        message="<user_context>\nA note.\n</user_context>\n\nAnd weddings.",
        require_turn_in_flight=require_turn_in_flight,
    )

    [queued] = pushed
    assert queued.content.strip() == "And weddings."


@pytest.mark.asyncio
async def test_a_queued_message_with_nothing_of_the_users_own_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pushed = AsyncMock()
    check = AsyncMock(return_value=True)
    monkeypatch.setattr(
        helpers_module, "credit_db", lambda: MagicMock(has_live_resource_access=check)
    )
    monkeypatch.setattr(helpers_module, "push_pending_message", pushed)
    monkeypatch.setattr(
        helpers_module, "push_pending_message_if_session_running", pushed
    )

    with pytest.raises(EmptyUserMessage):
        await queue_user_message(
            session_id="sess-1",
            user_id="user-1",
            organization_id="org-1",
            team_id="team-1",
            message="<user_context>\nA note.\n</user_context>",
        )

    pushed.assert_not_awaited()
    check.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_pending_route_refuses_an_empty_message_before_any_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue_mock = AsyncMock()
    monkeypatch.setattr(helpers_module, "queue_user_message", queue_mock)
    claim_mock = AsyncMock()
    monkeypatch.setattr(helpers_module, "claim_client_message", claim_mock)

    with pytest.raises(HTTPException) as exc_info:
        await queue_pending_for_http(
            session_id="sess-1",
            user_id="user-1",
            organization_id="org-1",
            team_id="team-1",
            message="<user_context>\nA note.\n</user_context>",
            context=None,
            file_ids=None,
            folder_ids=None,
            expert_id=None,
            client_message_id="client-1",
        )

    assert exc_info.value.status_code == 422
    claim_mock.assert_not_awaited()
    queue_mock.assert_not_awaited()


def test_the_page_is_not_told_whose_turn_a_picked_up_message_was() -> None:
    result = PendingMessage(
        content="Done",
        metadata={"held_call": {"outcome": "approved"}, HELD_IN_TREES_KEY: ["t"]},
    )
    typed = PendingMessage(content="and Friday")

    entry = drained_rows_entry([result, typed])

    assert [message.metadata for message in entry.messages or []] == [
        {"held_call": {"outcome": "approved"}},
        None,
    ]
    assert result.metadata is not None and HELD_IN_TREES_KEY in result.metadata
