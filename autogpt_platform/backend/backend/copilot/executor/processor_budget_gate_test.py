"""The executor checks the allowance of every platform turn it picks up.

Whatever queued the turn -- the chat route, a schedule, the AutoPilot block, a
sub-session, a chat bot -- a turn the allowance can't cover never runs: it
ends as a not-started pause, live and on a marker row, without an error. The
one exception is the AutoPilot block's turn, which runs on the credit balance
instead when the balance covers it.
"""

import logging
import threading
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest

from backend.copilot.config import ChatConfig
from backend.copilot.constants import AUTOPILOT_BLOCK_TOOL_NAME
from backend.copilot.executor.processor import (
    RATE_LIMIT_UNAVAILABLE_CODE,
    RATE_LIMIT_UNAVAILABLE_MESSAGE,
    CoPilotProcessor,
)
from backend.copilot.executor.utils import CoPilotExecutionEntry, CoPilotLogMetadata
from backend.copilot.limit_tracking import LimitReading, turn_surface
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.rate_limit import RateLimitUnavailable
from backend.copilot.response_model import StreamStart, StreamTurnPaused
from backend.copilot.token_tracking import persist_and_record_usage
from backend.copilot.turn_pause import TurnPause, pause_of
from backend.data.acting_for import ACTING_FOR_HEADER, ActingFor, acting_for_headers
from backend.util import posthog_client
from backend.util.exceptions import DatabaseError

_PROC = "backend.copilot.executor.processor"
PAUSE = TurnPause(
    reason="daily",
    resets_at=datetime(2026, 10, 15, tzinfo=UTC),
    checkpoint_saved=False,
    started=False,
)


pytestmark = pytest.mark.usefixtures("own_ledger_holds", "live_workspace_access")


@pytest.fixture(autouse=True)
def no_trial_attribution(mocker):
    store = MagicMock()
    store.get_usage_activation_state = AsyncMock(
        side_effect=lambda user_id: SimpleNamespace(
            user_id=user_id, generation=None, trial_id=None, ready=True
        )
    )
    mocker.patch(
        "backend.copilot.usage_activation.pro_activation_db", return_value=store
    )


class _Turn:
    """Runs ``_execute_async`` with the registry, session store and engine
    replaced, recording what the turn published and how it ended."""

    def __init__(self, session: ChatSession) -> None:
        self.session = session
        self.publish = AsyncMock()
        self.complete = AsyncMock()
        self.save = AsyncMock()
        self.engine = MagicMock(return_value=MagicMock())
        self.stream = MagicMock(return_value=_EmptyStream())

    async def run(
        self,
        entry: CoPilotExecutionEntry,
        refusal: AsyncMock,
        expert_refusal: AsyncMock | None = None,
    ) -> None:
        with (
            patch(f"{_PROC}.refusal_for", refusal),
            patch(
                f"{_PROC}.expert_refusal_for",
                expert_refusal or AsyncMock(return_value=None),
            ),
            patch(f"{_PROC}.stream_registry.publish_chunk", self.publish),
            patch(f"{_PROC}.stream_registry.mark_session_completed", self.complete),
            patch(f"{_PROC}.stream_registry.stream_and_publish", self.stream),
            patch(f"{_PROC}.ChatConfig", return_value=MagicMock(test_mode=True)),
            patch(f"{_PROC}.stream_chat_completion_dummy", self.engine),
            patch(
                "backend.copilot.model.get_chat_session",
                AsyncMock(return_value=self.session),
            ),
            patch("backend.copilot.budget_gate.upsert_chat_session", self.save),
        ):
            await CoPilotProcessor()._execute_async(
                entry,
                threading.Event(),
                MagicMock(),
                CoPilotLogMetadata(logger=logging.getLogger("test-copilot")),
            )

    def published(self) -> list:
        return [call.args[1] for call in self.publish.await_args_list]


class _EmptyStream:
    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration

    async def aclose(self) -> None:
        return None


def _entry(**update) -> CoPilotExecutionEntry:
    entry = CoPilotExecutionEntry(
        session_id="sess-1",
        turn_id="turn-1",
        user_id="user-1",
        message="summarise my inbox",
    )
    return entry.model_copy(update=update)


def _session(
    *messages: ChatMessage,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> ChatSession:
    session = ChatSession.new(
        "user-1", dry_run=False, organization_id=organization_id, team_id=team_id
    )
    session.session_id = "sess-1"
    session.messages = list(messages)
    return session


@pytest.mark.asyncio
async def test_a_refusal_saved_after_a_removal_is_refused_like_the_turns_writes():
    """The member is removed while the allowance is read, after the turn's
    first access check. The refusal's save acts for them in the chat's
    scope, so the database manager refuses it, as it refuses the turn's
    other writes: nothing is saved, and the turn still ends paused, live."""
    turn = _Turn(_session(organization_id="org-1", team_id="team-1"))
    removed = False
    saved: list[ChatSession] = []
    sent: list[dict[str, str]] = []

    async def read_the_allowance(*_args):
        nonlocal removed
        removed = True
        return PAUSE

    async def database_manager_save(session: ChatSession, *_args, **_kwargs):
        sent.append(acting_for_headers())
        if sent[-1] and removed:
            # As `upsert_chat_session` answers a batch refused in its call.
            raise DatabaseError("Failed to persist chat session sess-1")
        saved.append(session)
        return session

    turn.save.side_effect = database_manager_save
    await turn.run(
        _entry(organization_id="org-1", team_id="team-1"),
        AsyncMock(side_effect=read_the_allowance),
    )

    scope = ActingFor(
        user_id="user-1", organization_id="org-1", team_id="team-1", access="execute"
    ).model_dump_json()
    assert {
        "sent": sent,
        "saved": saved,
        "ends paused, live": isinstance(turn.published()[-1], StreamTurnPaused),
    } == {
        "sent": [{ACTING_FOR_HEADER: scope}],
        "saved": [],
        "ends paused, live": True,
    }


@pytest.mark.asyncio
async def test_a_refused_turn_ends_paused_without_running():
    turn = _Turn(_session(ChatMessage(role="assistant", content="Earlier.")))
    refusal = AsyncMock(return_value=PAUSE)

    await turn.run(_entry(), refusal)

    # Checked in the organization the chat runs in: here, none.
    refusal.assert_awaited_once_with("user-1", None)
    turn.engine.assert_not_called()
    turn.stream.assert_not_called()
    paused = [c for c in turn.published() if isinstance(c, StreamTurnPaused)]
    assert [c.pause for c in paused] == [PAUSE.as_part()]
    assert any(isinstance(c, StreamStart) for c in turn.published())
    for call in turn.publish.await_args_list:
        assert call.args[0] == "turn-1"
    # The chat keeps what was asked and why it didn't run.
    asked, marker = turn.session.messages[-2:]
    assert (asked.role, asked.content) == ("user", "summarise my inbox")
    assert pause_of(marker) == PAUSE
    turn.save.assert_awaited_once_with(turn.session)
    turn.complete.assert_awaited_once_with(
        "sess-1",
        error_message=None,
        error_code=None,
        turn_id="turn-1",
        skip_error_publish=False,
        turn_origin="chat",
    )


@pytest.mark.asyncio
async def test_a_message_the_route_already_saved_is_not_saved_twice():
    turn = _Turn(_session(ChatMessage(role="user", content="summarise my inbox")))

    await turn.run(_entry(), AsyncMock(return_value=PAUSE))

    assert [m.content for m in turn.session.messages if m.role == "user"] == [
        "summarise my inbox"
    ]
    assert pause_of(turn.session.messages[-1]) == PAUSE


@pytest.mark.asyncio
async def test_an_unreadable_allowance_fails_the_turn_closed():
    turn = _Turn(_session())

    await turn.run(_entry(), AsyncMock(side_effect=RateLimitUnavailable()))

    turn.engine.assert_not_called()
    turn.stream.assert_not_called()
    assert not any(isinstance(c, StreamTurnPaused) for c in turn.published())
    turn.complete.assert_awaited_once_with(
        "sess-1",
        error_message=RATE_LIMIT_UNAVAILABLE_MESSAGE,
        error_code=RATE_LIMIT_UNAVAILABLE_CODE,
        turn_id="turn-1",
        skip_error_publish=False,
        turn_origin="chat",
    )


@pytest.mark.asyncio
async def test_a_turn_the_allowance_covers_runs():
    turn = _Turn(_session())

    await turn.run(_entry(), AsyncMock(return_value=None))

    turn.engine.assert_called_once()
    turn.stream.assert_called_once()
    turn.save.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_expert_turn_over_budget_ends_paused_without_running():
    session = _session()
    session.expert_id = "expert-1"
    turn = _Turn(session)
    expert_pause = TurnPause(
        reason="weekly",
        resets_at=None,
        checkpoint_saved=False,
        started=False,
    )

    with patch(
        f"{_PROC}._normalize_private_expert_session_tenancy",
        AsyncMock(return_value=session),
    ):
        await turn.run(
            _entry(),
            AsyncMock(return_value=None),
            expert_refusal=AsyncMock(return_value=expert_pause),
        )

    turn.engine.assert_not_called()
    paused = [c for c in turn.published() if isinstance(c, StreamTurnPaused)]
    assert [c.pause for c in paused] == [expert_pause.as_part()]
    assert pause_of(turn.session.messages[-1]) == expert_pause


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_name, short_windows",
    [("chat_stream", True), (AUTOPILOT_BLOCK_TOOL_NAME, False)],
)
async def test_only_a_blocks_turn_skips_the_experts_short_limits(
    tool_name: str, short_windows: bool
):
    """The block's turn is part of a run that already started."""
    session = _session()
    session.expert_id = "expert-1"
    turn = _Turn(session)
    expert_refusal = AsyncMock(return_value=None)

    with patch(
        f"{_PROC}._normalize_private_expert_session_tenancy",
        AsyncMock(return_value=session),
    ):
        await turn.run(
            _entry(tool_name=tool_name),
            AsyncMock(return_value=None),
            expert_refusal=expert_refusal,
        )

    expert_refusal.assert_awaited_once_with(
        session.user_id, "expert-1", short_windows=short_windows
    )


@pytest.mark.asyncio
async def test_a_turn_on_the_users_own_subscription_is_not_checked():
    session = ChatSession.new(
        "user-1",
        dry_run=False,
        llm_auth_provider="microsoft_365_copilot",
        llm_credential_id="cred-microsoft",
    )
    session.session_id = "sess-1"
    turn = _Turn(session)
    refusal = AsyncMock(return_value=PAUSE)
    manager = MagicMock(acquire_lease=AsyncMock(side_effect=ValueError))

    with patch(f"{_PROC}.IntegrationCredentialsManager", return_value=manager):
        with pytest.raises(RuntimeError):
            await turn.run(
                _entry(
                    llm_auth_provider="microsoft_365_copilot",
                    llm_credential_id="cred-microsoft",
                ),
                refusal,
            )

    refusal.assert_not_awaited()
    manager.acquire_lease.assert_awaited_once()


class _SpendingStream:
    """A turn that records its cost the way an engine does, then ends."""

    def __init__(self, cost_usd: float) -> None:
        self.cost_usd = cost_usd
        self.done = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.done:
            self.done = True
            await persist_and_record_usage(
                session=None,
                user_id="user-1",
                prompt_tokens=1_000,
                completion_tokens=100,
                cost_usd=self.cost_usd,
            )
        raise StopAsyncIteration

    async def aclose(self) -> None:
        return None


_CREDITS_ON = "backend.copilot.credit_billing.settings.config.enable_credit"


@pytest.fixture
def credits(mocker) -> MagicMock:
    db = MagicMock()
    db.get_credits = AsyncMock(return_value=500)
    db.spend_credits = AsyncMock(return_value=0)
    db.get_org_credits = AsyncMock(return_value=0)
    db.spend_org_credits = AsyncMock(return_value=0)
    db.get_personal_org_owner = AsyncMock(return_value=None)
    mocker.patch("backend.copilot.credit_billing.credit_db", return_value=db)
    # A deployment that bills credits, on a route the SDK engine can take.
    mocker.patch(_CREDITS_ON, True)
    mocker.patch.object(
        ChatConfig, "thinking_available", new_callable=PropertyMock, return_value=True
    )
    return db


@pytest.fixture
def windows(mocker) -> AsyncMock:
    """What records spend on the plan's daily and weekly windows."""
    mocker.patch("backend.copilot.token_tracking._schedule_cost_log")
    return mocker.patch(
        "backend.copilot.token_tracking.record_cost_usage", new=AsyncMock()
    )


def _paused(turn: _Turn) -> list:
    return [c.pause for c in turn.published() if isinstance(c, StreamTurnPaused)]


@pytest.mark.asyncio
async def test_a_block_turn_past_its_allowance_runs_on_credits_and_pays_its_cost(
    credits, windows
):
    turn = _Turn(_session())
    turn.stream = MagicMock(return_value=_SpendingStream(cost_usd=0.1234))

    await turn.run(_entry(tool_name="autopilot_block"), AsyncMock(return_value=PAUSE))

    turn.engine.assert_called_once()
    assert _paused(turn) == []
    # $0.1234 is 1,234 tenths of a cent: the 12 whole credits as the cost
    # landed, and 1 more rounding it up when the turn ended.
    charges = [call.kwargs for call in credits.spend_credits.await_args_list]
    assert [charge["cost"] for charge in charges] == [12, 1]
    for charge in charges:
        assert charge["user_id"] == "user-1"
        assert charge["metadata"].chat_session_id == "sess-1"
        assert charge["metadata"].block == "AutoPilotBlock"
    windows.assert_not_awaited()
    turn.complete.assert_awaited_once_with(
        "sess-1",
        error_message=None,
        error_code=None,
        turn_id="turn-1",
        skip_error_publish=False,
        turn_origin="automation",
    )


@pytest.mark.asyncio
async def test_an_organizations_block_turn_is_charged_to_the_organization(
    credits, windows
):
    credits.get_org_credits.return_value = 300
    # The chat is the organization's, so its turn is queued there.
    turn = _Turn(_session(organization_id="org-1", team_id="team-1"))
    turn.stream = MagicMock(return_value=_SpendingStream(cost_usd=0.1234))

    await turn.run(
        _entry(tool_name="autopilot_block", organization_id="org-1", team_id="team-1"),
        AsyncMock(return_value=PAUSE),
    )

    credits.get_org_credits.assert_awaited_once_with(org_id="org-1")
    credits.spend_credits.assert_not_awaited()
    charges = [call.kwargs for call in credits.spend_org_credits.await_args_list]
    assert [(c["org_id"], c["team_id"], c["cost"]) for c in charges] == [
        ("org-1", "team-1", 12),
        ("org-1", "team-1", 1),
    ]


@pytest.mark.asyncio
async def test_a_turn_the_allowance_covers_still_spends_from_its_windows(
    credits, windows
):
    turn = _Turn(_session())
    turn.stream = MagicMock(return_value=_SpendingStream(cost_usd=0.1234))

    await turn.run(_entry(tool_name="autopilot_block"), AsyncMock(return_value=None))

    windows.assert_awaited_once()
    assert windows.await_args.kwargs["cost_microdollars"] == 123_400
    credits.get_credits.assert_not_awaited()
    credits.spend_credits.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_block_turn_the_balance_cant_cover_is_refused_and_charged_nothing(
    credits, windows
):
    credits.get_credits.return_value = 49
    turn = _Turn(_session())

    await turn.run(_entry(tool_name="autopilot_block"), AsyncMock(return_value=PAUSE))

    turn.engine.assert_not_called()
    turn.stream.assert_not_called()
    assert _paused(turn) == [PAUSE.as_part()]
    credits.spend_credits.assert_not_awaited()
    windows.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", [None, "chat", "run_sub_session"])
async def test_a_turn_the_block_didnt_start_is_refused_whatever_the_balance(
    credits, windows, tool_name
):
    credits.get_credits.return_value = 5_000
    turn = _Turn(_session())

    await turn.run(_entry(tool_name=tool_name), AsyncMock(return_value=PAUSE))

    turn.engine.assert_not_called()
    assert _paused(turn) == [PAUSE.as_part()]
    credits.get_credits.assert_not_awaited()
    credits.spend_credits.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_unreadable_allowance_fails_a_block_turn_closed_too(credits):
    turn = _Turn(_session())

    await turn.run(
        _entry(tool_name="autopilot_block"),
        AsyncMock(side_effect=RateLimitUnavailable()),
    )

    turn.engine.assert_not_called()
    assert _paused(turn) == []
    credits.get_credits.assert_not_awaited()
    turn.complete.assert_awaited_once_with(
        "sess-1",
        error_message=RATE_LIMIT_UNAVAILABLE_MESSAGE,
        error_code=RATE_LIMIT_UNAVAILABLE_CODE,
        turn_id="turn-1",
        skip_error_publish=False,
        turn_origin="automation",
    )


@pytest.mark.asyncio
async def test_an_unreadable_balance_fails_a_block_turn_closed(credits):
    credits.get_credits.side_effect = ConnectionError("db down")
    turn = _Turn(_session())

    await turn.run(_entry(tool_name="autopilot_block"), AsyncMock(return_value=PAUSE))

    turn.engine.assert_not_called()
    assert _paused(turn) == []
    credits.spend_credits.assert_not_awaited()
    turn.complete.assert_awaited_once_with(
        "sess-1",
        error_message=RATE_LIMIT_UNAVAILABLE_MESSAGE,
        error_code=RATE_LIMIT_UNAVAILABLE_CODE,
        turn_id="turn-1",
        skip_error_publish=False,
        turn_origin="automation",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "update, surface",
    [({}, "chat"), ({"unattended": True}, "background")],
    ids=["typed-message", "unattended-work"],
)
async def test_a_refused_turn_is_sent_to_posthog(chat_blocked_events, update, surface):
    turn = _Turn(_session())

    await turn.run(_entry(**update), AsyncMock(return_value=PAUSE))

    assert chat_blocked_events == [
        {
            "distinct_id": "user-1",
            "reason": "usage_limit",
            "limit": "daily",
            "outcome": "refused",
            "surface": surface,
            "tier": None,
            "used": None,
            "cap": None,
            "resets_at": PAUSE.resets_at.isoformat(),
        }
    ]


class _Chunks:
    def __init__(self, *chunks) -> None:
        self._chunks = list(chunks)
        self.surfaces: list[str] = []

    def __aiter__(self):
        return self

    async def __anext__(self):
        # What a check deep in the turn (a tool's platform spend) would read.
        self.surfaces.append(turn_surface())
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)

    async def aclose(self) -> None:
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pause, expected",
    [
        (
            TurnPause(reason="weekly", resets_at=datetime(2026, 10, 19, tzinfo=UTC)),
            [("weekly", "paused")],
        ),
        (TurnPause(reason="task", checkpoint_saved=False), [("task", "paused")]),
        # The engine refusing to go on to queued messages: not started.
        (TurnPause(reason="daily", started=False), [("daily", "refused")]),
        # A check-in after many steps is not a limit.
        (TurnPause(reason="steps", steps=200), []),
    ],
    ids=["weekly-landing", "task-budget", "auto-continue-refused", "step-check-in"],
)
async def test_a_pause_the_engine_streams_is_sent_to_posthog(
    chat_blocked_events, pause, expected
):
    turn = _Turn(_session())
    turn.stream = MagicMock(return_value=_Chunks(StreamTurnPaused.of(pause)))

    await turn.run(_entry(), AsyncMock(return_value=None))

    assert [(e["limit"], e["outcome"]) for e in chat_blocked_events] == expected
    assert all(e["surface"] == "chat" for e in chat_blocked_events)


@pytest.mark.asyncio
async def test_a_streamed_pause_keeps_the_reading_its_check_made(chat_blocked_events):
    # The engine's refusal to go on to queued messages read the account;
    # the card the client gets doesn't carry it, the event does.
    pause = TurnPause(
        reason="daily",
        started=False,
        checkpoint_saved=False,
        reading=LimitReading(tier="PRO", used=3.1, cap=3.0),
    )
    part = StreamTurnPaused.of(pause)
    assert "reading" not in part.pause and "reading" not in part.to_sse()
    turn = _Turn(_session())
    turn.stream = MagicMock(return_value=_Chunks(part))

    await turn.run(_entry(), AsyncMock(return_value=None))

    (event,) = chat_blocked_events
    assert (event["tier"], event["used"], event["cap"]) == ("PRO", 3.1, 3.0)


@pytest.mark.asyncio
async def test_checks_inside_a_bot_turn_report_the_bot_surface():
    session = _session()
    session.metadata.source_platform = "slack"
    chunks = _Chunks()
    turn = _Turn(session)
    turn.stream = MagicMock(return_value=chunks)

    await turn.run(_entry(), AsyncMock(return_value=None))

    assert chunks.surfaces and set(chunks.surfaces) == {"chat_bot"}


@pytest.mark.asyncio
async def test_a_refused_turn_an_admin_started_is_marked_impersonated(monkeypatch):
    marked: list[bool] = []

    def capture(distinct_id, event, properties=None, **_kwargs) -> bool:
        if event == "chat_blocked":
            marked.append(posthog_client.is_impersonated())
        return True

    monkeypatch.setattr(posthog_client, "capture", capture)
    try:
        await _Turn(_session()).run(
            _entry(impersonated=True), AsyncMock(return_value=PAUSE)
        )
    finally:
        posthog_client.set_impersonated(False)

    assert marked == [True]


@pytest.mark.asyncio
async def test_a_refused_turn_still_ends_paused_when_posthog_fails(monkeypatch):
    def broken(*_args, **_kwargs):
        raise RuntimeError("posthog down")

    monkeypatch.setattr(posthog_client, "capture", broken)
    turn = _Turn(_session())

    await turn.run(_entry(), AsyncMock(return_value=PAUSE))

    paused = [c for c in turn.published() if isinstance(c, StreamTurnPaused)]
    assert [c.pause for c in paused] == [PAUSE.as_part()]
    turn.engine.assert_not_called()


@pytest.mark.asyncio
async def test_a_pause_the_engine_sends_twice_is_one_event(chat_blocked_events):
    pause = TurnPause(reason="weekly", resets_at=datetime(2026, 10, 19, tzinfo=UTC))
    turn = _Turn(_session())
    turn.stream = MagicMock(
        return_value=_Chunks(StreamTurnPaused.of(pause), StreamTurnPaused.of(pause))
    )

    await turn.run(_entry(), AsyncMock(return_value=None))

    assert [e["limit"] for e in chat_blocked_events] == ["weekly"]


@pytest.mark.asyncio
async def test_a_streamed_pause_still_reaches_the_turn_when_posthog_fails(
    monkeypatch,
):
    def broken(*_args, **_kwargs):
        raise RuntimeError("posthog down")

    monkeypatch.setattr(posthog_client, "capture", broken)
    pause = TurnPause(reason="weekly", resets_at=datetime(2026, 10, 19, tzinfo=UTC))
    part = StreamTurnPaused.of(pause)
    after = StreamStart(messageId="m-2")
    chunks = _Chunks(part, after)
    turn = _Turn(_session())
    turn.stream = MagicMock(return_value=chunks)

    await turn.run(_entry(), AsyncMock(return_value=None))

    # The stream went on past the pause: every chunk was read.
    assert chunks._chunks == []
    turn.complete.assert_awaited_once()
