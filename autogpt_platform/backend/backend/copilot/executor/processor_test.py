"""Unit tests for engine routing in the processor.

Nothing outside the server can name an engine, so the decision is one
chain: the SDK kill switch, then a Claude Code subscription, then the
config default. The tests import the real production helper from
``processor.py`` so that chain has meaningful coverage.
"""

import asyncio
import concurrent.futures
import logging
import threading
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from types import MappingProxyType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from pydantic import SecretStr

from backend.api.features.experts.models import (
    PROTECTED_SOUL_RULES,
    CheckedExpert,
    Expert,
    ExpertSetupStatus,
)
from backend.copilot import after_turn, budget_gate, stream_registry, turn_save
from backend.copilot.ai_spans import current_span_id
from backend.copilot.background_task import BACKGROUND_TIMEOUT_MESSAGE
from backend.copilot.constants import EMPTY_COMPLETION_NOTICE, STREAM_INCOMPLETE_MARKER
from backend.copilot.engine import resolve_use_sdk
from backend.copilot.executor import stopped_reply as stopped_reply_module
from backend.copilot.executor.processor import (
    _CODEX_CREDENTIAL_ACQUIRE_TIMEOUT_SECONDS,
    CoPilotProcessor,
    _closing_at_model_output,
    _guard_stream_with_live_access,
    _normalize_private_expert_session_tenancy,
    _wait_for_expert_setup,
    sync_fail_close_session,
)
from backend.copilot.executor.utils import (
    CoPilotExecutionEntry,
    CoPilotLogMetadata,
    ScheduledTurnOrigin,
)
from backend.copilot.expert_context import (
    EXPERT_SESSION_MISSING_MESSAGE,
    EXPERT_SESSION_TEMPORARY_MESSAGE,
    ExpertSessionUnavailableError,
    build_expert_identity_suffix,
)
from backend.copilot.llm_attribution import (
    current_turn_origin,
    is_turn_impersonated,
    turn_trace_id,
)
from backend.copilot.model import ChatDeletedError, ChatMessage, ChatSession
from backend.copilot.prompting import VOICE_TURN_PREFIX
from backend.copilot.rate_limit import (
    SubscriptionTier,
    UserPaywalledError,
    get_user_tier,
)
from backend.copilot.response_model import (
    StreamError,
    StreamReasoningDelta,
    StreamStatus,
    StreamTextDelta,
    StreamToolInputAvailable,
    StreamToolInputStart,
)
from backend.copilot.service import format_user_context_prefix
from backend.copilot.tree import TurnEnvelope
from backend.copilot.trial_cost_context import get_trial_cost_context
from backend.copilot.trial_reads import SharedTrialReads, trial_reads_shared
from backend.copilot.turn_pause import TurnPause
from backend.copilot.turn_save import write_then_notify
from backend.copilot.turn_tracing import TurnTrace
from backend.copilot.usage_activation import get_ready_usage_state
from backend.data import db_accessors, tenancy
from backend.data.acting_for import ACTING_FOR_HEADER, ActingFor, acting_for_headers
from backend.data.model import OAuth2Credentials
from backend.data.pro_activation import UsageActivationState
from backend.integrations.codex.transport import (
    CodexCredentialBusyError,
    CodexCredentialIntegrityError,
)
from backend.util import platform_payment
from backend.util.exceptions import (
    DatabaseError,
    ExpertNotFoundError,
    ExpertPrivateTenancyNotFoundError,
)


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


@pytest.fixture(autouse=True)
def live_workspace_access(mocker):
    """Every turn starts after a check of its user's access to its session's
    workspace and streams under checks of it, both through ``credit_db``. Both
    are granted here, so a test of something else never reaches the
    DatabaseManager these tests don't run; the access tests patch their own."""
    mocker.patch(
        "backend.copilot.executor.processor.credit_db",
        return_value=_make_credit_store(),
    )


@pytest.fixture(autouse=True)
def allowance_admits_every_turn(mocker):
    """The pickup budget gate has its own tests (processor_budget_gate_test)."""
    mocker.patch(
        "backend.copilot.executor.processor.refusal_for",
        AsyncMock(return_value=None),
    )
    mocker.patch(
        "backend.copilot.background_execution.background_task_db",
        return_value=MagicMock(cancel_background_tasks=AsyncMock(return_value=[])),
    )


class TestResolveUseSdk:
    """Which engine runs a turn — entirely the server's call."""

    def test_subscription_override_routes_to_sdk(self):
        assert (
            resolve_use_sdk(
                use_claude_code_subscription=True,
                config_default=False,
            )
            is True
        )

    def test_config_default_routes_to_sdk(self):
        assert (
            resolve_use_sdk(
                use_claude_code_subscription=False,
                config_default=True,
            )
            is True
        )

    def test_everything_disabled_routes_to_baseline(self):
        assert (
            resolve_use_sdk(
                use_claude_code_subscription=False,
                config_default=False,
            )
            is False
        )

    def test_thinking_unavailable_forces_baseline(self):
        """The kill switch wins over subscription and config alike.

        Set where the SDK transport simply cannot run — today
        ``CHAT_USE_LOCAL=true``, since Ollama does not speak Anthropic's
        wire protocol.
        """
        assert (
            resolve_use_sdk(
                use_claude_code_subscription=True,
                config_default=True,
                thinking_available=False,
            )
            is False
        )


class _TrackedStream:
    """Minimal async-generator stand-in that records whether ``aclose``
    was called, so tests can verify the processor forces explicit cleanup
    of the published stream on every exit path (normal + break on cancel)."""

    def __init__(self, events: list):
        self._events = events
        self.aclose_called = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._events:
            raise StopAsyncIteration
        return self._events.pop(0)

    async def aclose(self) -> None:
        self.aclose_called = True


def _expert(
    *, name: str = "Maria", setup_status: ExpertSetupStatus = "ready"
) -> Expert:
    return Expert(
        id="expert-1",
        name=name,
        avatar_url=None,
        role="SEO Specialist",
        tagline=None,
        bio=None,
        skills=[],
        identity=f"You are {name}.",
        voice_preferences="Direct.",
        boundaries="Ask first.",
        protected_soul_rules=list(PROTECTED_SOUL_RULES),
        is_template=False,
        source_template_id=None,
        is_archived=False,
        workflows=[],
        setup_status=setup_status,
    )


def _checked_expert(
    organization_id: str, team_id: str | None, *, expert: Expert | None = None
) -> CheckedExpert:
    return CheckedExpert(
        expert=expert or _expert(),
        organization_id=organization_id,
        team_id=team_id,
    )


@contextmanager
def _expert_reads(store: MagicMock) -> Iterator[None]:
    """Answer the turn's expert reads from *store*: its check's one attempt
    (``expert_check_db``) and every other read (``experts_db``)."""
    with (
        patch("backend.data.db_accessors.experts_db", return_value=store),
        patch("backend.data.db_accessors.expert_check_db", return_value=store),
    ):
        yield


def _make_entry() -> CoPilotExecutionEntry:
    return CoPilotExecutionEntry(
        session_id="sess-1",
        turn_id="turn-1",
        user_id="user-1",
        message="hi",
        is_user_message=True,
        request_arrival_at=0.0,
    )


def _make_log() -> CoPilotLogMetadata:
    return CoPilotLogMetadata(logger=logging.getLogger("test-copilot"))


def _make_credit_store() -> MagicMock:
    store = MagicMock()
    store.has_live_resource_access = AsyncMock(return_value=True)
    return store


class TestExecuteAsyncScheduledTurnContext:
    """The executor hands a scheduled turn's ``unattended`` flag and
    credential pins to the tools through per-turn contextvars (SECRT-2804).
    Every tool test sets those directly, so this seam is checked here."""

    @staticmethod
    async def _seen_by_the_turn(
        entry: CoPilotExecutionEntry, session: ChatSession | None = None
    ) -> dict:
        from backend.copilot.context import get_current_turn_id, is_unattended_turn
        from backend.copilot.credential_selection import turn_credential_pins

        seen: dict = {}

        def stream(**_kwargs):
            seen["unattended"] = is_unattended_turn()
            seen["pins"] = dict(turn_credential_pins())
            seen["impersonated"] = is_turn_impersonated()
            seen["trace_id"] = turn_trace_id()
            seen["turn_origin"] = current_turn_origin()
            seen["span_id"] = current_span_id()
            seen["turn_id"] = get_current_turn_id()
            return MagicMock()

        with (
            patch(
                "backend.copilot.executor.processor.ChatConfig",
                return_value=MagicMock(test_mode=True),
            ),
            patch(
                "backend.copilot.executor.processor.stream_chat_completion_dummy",
                side_effect=stream,
            ),
            patch(
                "backend.copilot.executor.processor.stream_registry.stream_and_publish",
                return_value=_TrackedStream(events=[]),
            ),
            patch(
                "backend.copilot.executor.processor.stream_registry.mark_session_completed",
                new=AsyncMock(),
            ),
            patch(
                "backend.copilot.model.get_chat_session",
                new=AsyncMock(
                    return_value=session or ChatSession.new("user-1", dry_run=False)
                ),
            ),
        ):
            await asyncio.create_task(
                CoPilotProcessor()._execute_async(
                    entry, threading.Event(), MagicMock(), _make_log()
                )
            )
        return seen

    @pytest.mark.asyncio
    async def test_a_scheduled_turn_runs_unattended_on_its_pins(self) -> None:
        from backend.copilot.credential_selection import CredentialPin

        pin = CredentialPin(id="exa-new", title="Work key")
        entry = _make_entry().model_copy(
            update={"unattended": True, "credential_pins": {"exa": pin}}
        )

        seen = await self._seen_by_the_turn(entry)

        assert seen == {
            "unattended": True,
            "pins": {"exa": pin},
            "impersonated": False,
            "trace_id": "turn-1",
            "turn_origin": "scheduled",
            "span_id": "turn-1",
            "turn_id": "turn-1",
        }

    @pytest.mark.asyncio
    async def test_a_turn_whose_user_has_lost_access_never_starts(self, mocker) -> None:
        """Checked before the turn starts: without its user's access to the
        session's workspace, no model is asked, and the turn ends with an
        error the client is sent as its last event. Its writes are checked
        again as each is made."""
        store = _make_credit_store()
        store.has_live_resource_access = AsyncMock(return_value=False)
        mocker.patch("backend.copilot.executor.processor.credit_db", return_value=store)
        stream = MagicMock()
        completed = AsyncMock()

        with (
            patch(
                "backend.copilot.executor.processor.ChatConfig",
                return_value=MagicMock(test_mode=True),
            ),
            patch(
                "backend.copilot.executor.processor.stream_chat_completion_dummy",
                side_effect=stream,
            ),
            patch(
                "backend.copilot.executor.processor.stream_registry.mark_session_completed",
                new=completed,
            ),
            patch(
                "backend.copilot.model.get_chat_session",
                new=AsyncMock(return_value=ChatSession.new("user-1", dry_run=False)),
            ),
            pytest.raises(RuntimeError, match="workspace_access_revoked"),
        ):
            await asyncio.create_task(
                CoPilotProcessor()._execute_async(
                    _make_entry(), threading.Event(), MagicMock(), _make_log()
                )
            )

        store.has_live_resource_access.assert_awaited_once_with(
            "user-1", None, None, "execute"
        )
        stream.assert_not_called()
        ended = completed.await_args
        assert ended is not None
        assert {
            "error": ended.kwargs["error_message"],
            "published": not ended.kwargs["skip_error_publish"],
        } == {"error": "workspace_access_revoked", "published": True}

    @pytest.mark.asyncio
    async def test_a_typed_turn_is_watched_and_has_no_pins(self) -> None:
        seen = await self._seen_by_the_turn(_make_entry())

        assert seen == {
            "unattended": False,
            "pins": {},
            "impersonated": False,
            "trace_id": "turn-1",
            "turn_origin": "chat",
            "span_id": "turn-1",
            "turn_id": "turn-1",
        }

    @pytest.mark.asyncio
    async def test_a_workflow_blocks_turn_is_not_tagged_as_typed(self) -> None:
        """An AutoPilot block dispatches like a typed message; what dispatched
        the turn says nobody wrote the prompt."""
        session = ChatSession.new("user-1", dry_run=False, origin="automation")
        entry = _make_entry().model_copy(update={"tool_name": "autopilot_block"})

        seen = await self._seen_by_the_turn(entry, session)

        assert seen["turn_origin"] == "automation"
        assert seen["unattended"] is True

    @pytest.mark.asyncio
    async def test_an_impersonated_turn_is_marked_for_llm_analytics(self) -> None:
        entry = _make_entry().model_copy(update={"impersonated": True})

        seen = await self._seen_by_the_turn(entry)

        assert seen["impersonated"] is True

    @pytest.mark.asyncio
    async def test_the_turn_id_is_the_trace_of_its_llm_calls(self) -> None:
        """Every model call of one reply groups into one PostHog trace."""
        entry = _make_entry().model_copy(update={"turn_id": "turn-42"})

        seen = await self._seen_by_the_turn(entry)

        assert seen["trace_id"] == "turn-42"

    @pytest.mark.asyncio
    async def test_a_subtask_joins_the_trace_of_the_reply_it_works_for(
        self,
    ) -> None:
        """Its model and tool calls group with the reply at its tree's root,
        and its tool calls nest under the subtask's own span."""
        entry = _make_entry().model_copy(
            update={
                "turn_id": "child-turn",
                "envelope": TurnEnvelope(
                    tree_id="root-turn", depth=1, ai_trace_id="root-turn"
                ),
            }
        )

        seen = await self._seen_by_the_turn(entry)

        assert seen["trace_id"] == "root-turn"
        assert seen["span_id"] == "child-turn"
        assert seen["turn_id"] == "child-turn"


@pytest.mark.asyncio
async def test_turn_setup_shares_one_usage_state_read_until_the_model_answers() -> None:
    """The allowance gate, cost attribution and the setup's tier checks share
    one usage-state read; a lookup after the model's first output, like a
    tool's, reads it again."""
    usage_db = MagicMock()
    usage_db.get_usage_activation_state = AsyncMock(
        return_value=UsageActivationState(
            user_id="user-1", tier=SubscriptionTier.PRO, ready=True
        )
    )
    redis = MagicMock()
    redis.get = AsyncMock(return_value=None)

    async def stream(**_kwargs):
        await get_user_tier("user-1")
        await get_user_tier("user-1")
        yield StreamTextDelta(id="text-1", delta="Hi")
        await get_user_tier("user-1")

    with (
        patch(
            "backend.copilot.executor.processor.ChatConfig",
            return_value=MagicMock(test_mode=True),
        ),
        patch(
            "backend.copilot.executor.processor.stream_chat_completion_dummy",
            side_effect=stream,
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.stream_and_publish",
            side_effect=lambda **kwargs: kwargs["stream"],
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.mark_session_completed",
            new=AsyncMock(),
        ),
        patch(
            "backend.copilot.model.get_chat_session",
            new=AsyncMock(return_value=ChatSession.new("user-1", dry_run=False)),
        ),
        patch(
            "backend.copilot.usage_activation.pro_activation_db",
            return_value=usage_db,
        ),
        patch(
            "backend.copilot.rate_limit.get_redis_async",
            new=AsyncMock(return_value=redis),
        ),
        patch(
            "backend.copilot.rate_limit._fetch_cost_limits_flag",
            new=AsyncMock(return_value=None),
        ),
        patch(
            "backend.copilot.rate_limit.get_feature_flag_value",
            new=AsyncMock(return_value=None),
        ),
        patch.object(platform_payment.settings.config, "enable_platform_payment", True),
        # The real gate, whose own reads are the ones it must share.
        patch(
            "backend.copilot.executor.processor.refusal_for",
            new=budget_gate.refusal_for,
        ),
    ):
        await asyncio.create_task(
            CoPilotProcessor()._execute_async(
                _make_entry(), threading.Event(), MagicMock(), _make_log()
            )
        )

    assert usage_db.get_usage_activation_state.await_count == 2


@pytest.mark.asyncio
async def test_a_turn_held_for_a_hires_setup_is_charged_to_the_plan_after_it() -> None:
    """The allowance gate reads the plan, then the turn waits for a fresh
    hire's setup, and the user converts their trial meanwhile: the turn is
    charged to the plan they converted to, not the trial the gate saw."""
    session = ChatSession.new("user-1", dry_run=False, expert_id="expert-1")
    session.session_id = "sess-1"
    on_trial = UsageActivationState(
        user_id="user-1", tier=SubscriptionTier.TRIAL, trial_id="trial-1", ready=True
    )
    converted = UsageActivationState(
        user_id="user-1", tier=SubscriptionTier.PRO, ready=True
    )
    plan = [on_trial]
    usage_db = MagicMock()
    usage_db.get_usage_activation_state = AsyncMock(
        side_effect=lambda _user_id: plan[0]
    )

    async def setup_status(_user_id: str, _expert_id: str) -> str:
        if plan[0] is on_trial:
            plan[0] = converted
            return "installing"
        return "ready"

    expert_store = MagicMock()
    expert_store.check_private_expert = AsyncMock(
        side_effect=[
            _checked_expert(
                "personal-org",
                "personal-team",
                expert=_expert(setup_status="installing"),
            ),
            _checked_expert("personal-org", "personal-team"),
        ]
    )
    expert_store.expert_setup_status = AsyncMock(side_effect=setup_status)

    async def allowance_gate(user_id: str, _org_id: str | None) -> None:
        await get_ready_usage_state(user_id)

    charged_to: list[str | None] = []

    async def stream(**_kwargs):
        context = get_trial_cost_context("user-1")
        charged_to.append(context.trial_id if context else "nothing")
        yield StreamTextDelta(id="text-1", delta="Hi")

    # The expert's turn was queued in its private workspace.
    entry = _make_entry().model_copy(
        update={"organization_id": "personal-org", "team_id": "personal-team"}
    )
    with (
        patch(
            "backend.copilot.executor.processor.ChatConfig",
            return_value=MagicMock(test_mode=True),
        ),
        patch(
            "backend.copilot.executor.processor.stream_chat_completion_dummy",
            side_effect=stream,
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.stream_and_publish",
            side_effect=lambda **kwargs: kwargs["stream"],
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.publish_chunk",
            new=AsyncMock(),
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.mark_session_completed",
            new=AsyncMock(),
        ),
        patch(
            "backend.copilot.executor.processor.close_browser_daemon",
            new=AsyncMock(return_value=False),
        ),
        patch(
            "backend.copilot.model.get_chat_session",
            new=AsyncMock(return_value=session),
        ),
        _expert_reads(expert_store),
        patch(
            "backend.copilot.model.upsert_chat_session",
            new=AsyncMock(side_effect=lambda value, **_kwargs: value),
        ),
        patch("backend.copilot.executor.processor.EXPERT_SETUP_POLL_SECONDS", 0),
        patch(
            "backend.copilot.usage_activation.pro_activation_db",
            return_value=usage_db,
        ),
        patch(
            "backend.copilot.executor.processor.refusal_for",
            new=AsyncMock(side_effect=allowance_gate),
        ),
    ):
        await asyncio.create_task(
            CoPilotProcessor()._execute_async(
                entry, threading.Event(), MagicMock(), _make_log()
            )
        )

    assert charged_to == [None]
    assert expert_store.check_private_expert.await_count == 2


@pytest.mark.asyncio
async def test_closing_the_turn_stream_closes_the_engine_stream() -> None:
    engine_closed = False

    async def engine():
        nonlocal engine_closed
        try:
            yield StreamStatus(message="Working…")
            yield StreamTextDelta(id="text-1", delta="Hi")
        finally:
            engine_closed = True

    trial_reads = SharedTrialReads()
    stream = _closing_at_model_output(engine(), trial_reads)
    assert isinstance(await anext(stream), StreamStatus)
    assert trial_reads.open
    await stream.aclose()

    assert engine_closed


class TestExecuteAsyncAclose:
    """``_execute_async`` must call ``aclose`` on the published stream both
    when the loop exits naturally and when ``cancel`` is set mid-stream —
    otherwise ``stream_chat_completion_sdk`` stays suspended and keeps
    holding the per-session Redis lock until GC."""

    @pytest.fixture
    def turn_clock(self, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
        now = SimpleNamespace(monotonic=100.0, wall=1000.0)
        monkeypatch.setattr(
            "backend.copilot.turn_tracing.time",
            SimpleNamespace(
                monotonic=lambda: now.monotonic,
                time=lambda: now.wall,
            ),
        )
        return now

    def _patches(self, published_stream: _TrackedStream):
        """Shared mock context: patches every dependency ``_execute_async``
        touches so the aclose path is the only behaviour under test."""
        return [
            patch(
                "backend.copilot.executor.processor.ChatConfig",
                return_value=MagicMock(test_mode=True, use_claude_agent_sdk=True),
            ),
            patch(
                "backend.copilot.executor.processor.stream_chat_completion_dummy",
                return_value=MagicMock(),
            ),
            patch(
                "backend.copilot.executor.processor.stream_registry.stream_and_publish",
                return_value=published_stream,
            ),
            patch(
                "backend.copilot.executor.processor.stream_registry.mark_session_completed",
                new=AsyncMock(),
            ),
            patch(
                "backend.copilot.model.get_chat_session",
                new=AsyncMock(return_value=ChatSession.new("user-1", dry_run=False)),
            ),
        ]

    @pytest.mark.asyncio
    async def test_normal_exit_calls_aclose(self) -> None:
        published = _TrackedStream(events=[MagicMock(), MagicMock()])
        proc = CoPilotProcessor()
        cancel = threading.Event()
        cluster_lock = MagicMock()

        patches = self._patches(published)
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await proc._execute_async(_make_entry(), cancel, cluster_lock, _make_log())

        assert published.aclose_called is True

    @pytest.mark.asyncio
    async def test_cancel_break_calls_aclose(self) -> None:
        events = [MagicMock()]  # first chunk delivered, then cancel fires
        published = _TrackedStream(events=events)
        proc = CoPilotProcessor()
        cancel = threading.Event()
        cancel.set()  # pre-set so the loop breaks on the first chunk
        cluster_lock = MagicMock()

        patches = self._patches(published)
        with (
            patches[0],
            patches[1],
            patches[2],
            patches[3] as mark,
            patches[4],
            patch.object(stream_registry, "notify_stopped_turn_saved") as refresh,
        ):
            mark.return_value = True
            await proc._execute_async(_make_entry(), cancel, cluster_lock, _make_log())

        assert published.aclose_called is True
        mark.assert_awaited_once()
        refresh.assert_not_awaited()

    @contextmanager
    def _captured_notifiers(self) -> Iterator[list[asyncio.Task]]:
        """Collect the post-save notifier tasks so a test awaits each one
        instead of hoping a single loop turn lets it finish."""
        spawned: list[asyncio.Task] = []
        spawn = turn_save.spawn_background_task

        def capture(coro, *, name: str) -> asyncio.Task:
            task = spawn(coro, name=name)
            spawned.append(task)
            return task

        with patch.object(turn_save, "spawn_background_task", side_effect=capture):
            yield spawned

    @staticmethod
    def _stopped_turn_meta(meta: dict[str, str]) -> AsyncMock:
        redis = AsyncMock()
        redis.hgetall.side_effect = lambda *_: dict(meta)
        return redis

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("cancelled", "current_turn", "status", "should_refresh"),
        [
            (True, "turn-1", "failed", True),
            (True, "turn-2", "failed", False),
            (True, "turn-1", "running", False),
            (False, "turn-1", "failed", False),
        ],
    )
    async def test_only_a_late_stop_refreshes_the_same_turn_after_save(
        self, cancelled: bool, current_turn: str, status: str, should_refresh: bool
    ) -> None:
        order: list[str] = []

        async def save() -> None:
            order.append("saved")

        async def deliver_refresh(event, channel, *, raise_on_error) -> None:
            assert raise_on_error
            order.append("refresh")

        class SavingStream(_TrackedStream):
            async def aclose(self) -> None:
                await write_then_notify(
                    save(), engine.call_args.kwargs["on_turn_saved"]
                )
                # The notifier finishes before completion reads the flag.
                await asyncio.gather(*spawned)
                await super().aclose()

        published = SavingStream(events=[MagicMock()])
        cancel = threading.Event()
        if cancelled:
            cancel.set()
        redis = self._stopped_turn_meta(
            {"turn_id": current_turn, "user_id": "user-1", "status": status}
        )
        patches = self._patches(published)
        with (
            patches[0],
            patches[1] as engine,
            patches[2],
            patches[3] as mark,
            patches[4],
            self._captured_notifiers() as spawned,
            patch.object(stream_registry, "get_redis_async", return_value=redis),
            patch.object(stream_registry, "publish_chunk") as chunk,
            patch.object(
                stream_registry._notification_bus,
                "publish_event",
                side_effect=deliver_refresh,
            ) as deliver,
        ):
            mark.return_value = status == "running"
            await CoPilotProcessor()._execute_async(
                _make_entry(), cancel, MagicMock(), _make_log()
            )

        assert published.aclose_called
        assert len(spawned) == 1 and spawned[0].done()
        # The processor publishes its setup status before it starts the engine.
        chunk.assert_awaited_once()
        assert isinstance(chunk.await_args.args[1], StreamStatus)
        mark.assert_awaited_once()
        assert mark.await_args.kwargs["turn_saved"] is True
        redis.delete.assert_not_awaited()
        if not should_refresh:
            deliver.assert_not_awaited()
            assert order == ["saved"]
            return
        deliver.assert_awaited_once()
        assert order == ["saved", "refresh"]
        event, channel = deliver.await_args.args
        assert channel == event.user_id == "user-1"
        assert event.payload.model_dump() == {
            "type": "copilot_refresh",
            "event": "stopped_turn_saved",
            "session_id": "sess-1",
            "turn_id": "turn-1",
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize("save_before_completion", [True, False])
    async def test_a_stopped_turn_refreshes_once_its_completion_is_written(
        self, save_before_completion: bool
    ) -> None:
        """The save's notifier can find the turn still running. A completion
        that carries ``turn_saved`` needs no refresh; one that read the flag
        before the save gets the refresh once it has marked the turn failed."""
        order: list[str] = []
        meta = {"turn_id": "turn-1", "user_id": "user-1", "status": "running"}

        async def save() -> None:
            order.append("saved")

        async def save_and_notify() -> None:
            await write_then_notify(save(), engine.call_args.kwargs["on_turn_saved"])
            await asyncio.gather(*spawned)

        async def deliver_refresh(event, channel, *, raise_on_error) -> None:
            order.append(f"refresh:{meta['status']}")

        class SavingStream(_TrackedStream):
            async def aclose(self) -> None:
                if save_before_completion:
                    await save_and_notify()
                await super().aclose()

        async def complete(*_args, **_kwargs) -> bool:
            if not save_before_completion:
                # Lands after the completion read the flag.
                await save_and_notify()
            meta["status"] = "failed"
            order.append("completed")
            return True

        cancel = threading.Event()
        cancel.set()
        patches = self._patches(SavingStream(events=[MagicMock()]))
        with (
            patches[0],
            patches[1] as engine,
            patches[2],
            patches[3] as mark,
            patches[4],
            self._captured_notifiers() as spawned,
            patch.object(
                stream_registry,
                "get_redis_async",
                return_value=self._stopped_turn_meta(meta),
            ),
            patch.object(stream_registry, "publish_chunk"),
            patch.object(
                stream_registry._notification_bus,
                "publish_event",
                side_effect=deliver_refresh,
            ) as deliver,
        ):
            mark.side_effect = complete
            await CoPilotProcessor()._execute_async(
                _make_entry(), cancel, MagicMock(), _make_log()
            )

        assert len(spawned) == 1 and spawned[0].done()
        assert mark.await_args.kwargs["turn_saved"] is save_before_completion
        if save_before_completion:
            deliver.assert_not_awaited()
            assert order == ["saved", "completed"]
        else:
            deliver.assert_awaited_once()
            assert order == ["saved", "completed", "refresh:failed"]

    @pytest.mark.asyncio
    async def test_a_cancelled_turn_stops_sharing_its_trial_read(self) -> None:
        """Cancelled before the model's first output, the turn still ends its
        shared block, so nothing it started goes on reusing the turn's read."""
        published = _TrackedStream(events=[StreamStatus(message="Working…")])
        cancel = threading.Event()
        cancel.set()
        opened: list[SharedTrialReads] = []

        @contextmanager
        def recorded_block() -> Iterator[SharedTrialReads]:
            with trial_reads_shared() as shared:
                opened.append(shared)
                yield shared

        patches = self._patches(published)
        with (
            patches[0],
            patches[1],
            patches[2],
            patches[3],
            patches[4],
            patch(
                "backend.copilot.executor.processor.trial_reads_shared",
                recorded_block,
            ),
        ):
            await CoPilotProcessor()._execute_async(
                _make_entry(), cancel, MagicMock(), _make_log()
            )

        [shared] = opened
        assert not shared.open

    @pytest.mark.asyncio
    async def test_a_turn_is_one_transaction_in_the_dispatchers_trace(
        self, sentry_transactions, turn_clock
    ) -> None:
        trace_id, parent_span_id = "a" * 32, "b" * 16
        entry = _make_entry().model_copy(
            update={
                "trace_headers": {"sentry-trace": f"{trace_id}-{parent_span_id}-1"},
                "enqueued_at": turn_clock.wall - 2,
            }
        )
        published = _TrackedStream(
            events=[
                StreamStatus(message="Thinking…"),
                StreamTextDelta(id="t", delta="hi"),
                StreamToolInputAvailable(toolCallId="c", toolName="run_block"),
            ]
        )

        patches = self._patches(published)
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await CoPilotProcessor()._execute_async(
                entry, threading.Event(), MagicMock(), _make_log()
            )

        [turn] = sentry_transactions
        trace = turn["contexts"]["trace"]
        assert turn["transaction"] == "copilot.turn"
        assert trace["op"] == "copilot.turn"
        assert trace["trace_id"] == trace_id
        assert trace["parent_span_id"] == parent_span_id
        assert trace["status"] == "ok"
        assert turn["tags"] == {
            "copilot.llm_auth_provider": "platform",
            "copilot.model_tier": "default",
            "copilot.turn.origin": "chat",
            "copilot.turn.first": "true",
            "copilot.expert": "false",
            "copilot.engine": "dummy",
            "copilot.turn.outcome": "completed",
            "copilot.turn.shape": "text_first",
        }
        data = trace["data"]
        assert data["copilot.session_id"] == "sess-1"
        assert data["copilot.turn_id"] == "turn-1"
        assert data["copilot.turn.queue_wait_ms"] == 2000
        assert 0 <= data["copilot.turn.setup_ms"] <= data["copilot.turn.ttft_ms"]
        assert data["copilot.turn.ttft_ms"] <= data["copilot.turn.first_text_ms"]
        assert data["copilot.turn.first_text_ms"] <= data["copilot.turn.duration_ms"]
        assert data["copilot.turn.chunk_count"] == 3
        assert data["copilot.turn.tool_call_count"] == 1

    @pytest.mark.asyncio
    async def test_a_turn_times_its_first_token_and_text_from_the_request(
        self, sentry_transactions, turn_clock
    ) -> None:
        class TimedStream(_TrackedStream):
            async def __anext__(self):
                event = await super().__anext__()
                elapsed = 0.5 if isinstance(event, StreamReasoningDelta) else 4.5
                turn_clock.monotonic += elapsed
                turn_clock.wall += elapsed
                return event

        entry = _make_entry().model_copy(
            update={"request_arrival_at": turn_clock.wall - 3}
        )
        published = TimedStream(
            events=[
                StreamReasoningDelta(id="r", delta="thinking"),
                StreamTextDelta(id="t", delta="hi"),
            ]
        )

        patches = self._patches(published)
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await CoPilotProcessor()._execute_async(
                entry, threading.Event(), MagicMock(), _make_log()
            )

        [turn] = sentry_transactions
        data = turn["contexts"]["trace"]["data"]
        assert turn["tags"]["copilot.turn.waited"] == "false"
        assert data["copilot.turn.ttft_ms"] == 500
        assert data["copilot.turn.first_text_ms"] == 5000
        assert data["copilot.turn.request_to_ttft_ms"] == 3500
        assert data["copilot.turn.request_to_first_text_ms"] == 8000

    @pytest.mark.asyncio
    async def test_a_turn_that_waited_for_its_start_is_not_timed_from_the_request(
        self, sentry_transactions, turn_clock
    ) -> None:
        """Queued behind another turn, held at a limit or redelivered: the
        request is hours old, and timing from it would count the wait."""
        entry = _make_entry().model_copy(
            update={"request_arrival_at": turn_clock.wall - 2 * 3600}
        )
        published = _TrackedStream(events=[StreamTextDelta(id="t", delta="hi")])

        patches = self._patches(published)
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await CoPilotProcessor()._execute_async(
                entry, threading.Event(), MagicMock(), _make_log()
            )

        [turn] = sentry_transactions
        data = turn["contexts"]["trace"]["data"]
        assert turn["tags"]["copilot.turn.waited"] == "true"
        assert "copilot.turn.first_text_ms" in data
        assert "copilot.turn.request_to_ttft_ms" not in data
        assert "copilot.turn.request_to_first_text_ms" not in data

    @pytest.mark.asyncio
    async def test_a_turn_dispatched_without_a_request_has_no_request_timings(
        self, sentry_transactions
    ) -> None:
        published = _TrackedStream(events=[StreamTextDelta(id="t", delta="hi")])

        patches = self._patches(published)
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await CoPilotProcessor()._execute_async(
                _make_entry(), threading.Event(), MagicMock(), _make_log()
            )

        [turn] = sentry_transactions
        data = turn["contexts"]["trace"]["data"]
        assert "copilot.turn.first_text_ms" in data
        assert "copilot.turn.waited" not in turn["tags"]
        assert "copilot.turn.request_to_ttft_ms" not in data
        assert "copilot.turn.request_to_first_text_ms" not in data

    @pytest.mark.parametrize(
        "events, shape, answered",
        [
            (
                [
                    StreamToolInputStart(toolCallId="c", toolName="run_block"),
                    StreamToolInputAvailable(toolCallId="c", toolName="run_block"),
                    StreamTextDelta(id="t", delta="done"),
                ],
                "tool_first",
                True,
            ),
            (
                [
                    StreamReasoningDelta(id="r", delta="thinking"),
                    StreamToolInputStart(toolCallId="c", toolName="run_block"),
                ],
                "tool_first",
                False,
            ),
            # Whitespace on its own shows nothing: the tool call came first,
            # and the answer starts with the text after it.
            (
                [
                    StreamTextDelta(id="t", delta="\n\n"),
                    StreamToolInputStart(toolCallId="c", toolName="run_block"),
                    StreamToolInputAvailable(toolCallId="c", toolName="run_block"),
                    StreamTextDelta(id="t", delta="done"),
                ],
                "tool_first",
                True,
            ),
            ([StreamTextDelta(id="t", delta=" \n")], "none", False),
            ([StreamReasoningDelta(id="r", delta="thinking")], "none", False),
            ([StreamStatus(message="Thinking…")], "none", False),
            # A turn that ends without an answer streams a notice in its place.
            (
                [
                    StreamReasoningDelta(id="r", delta="thinking"),
                    StreamTextDelta(id="n", delta=EMPTY_COMPLETION_NOTICE),
                ],
                "none",
                False,
            ),
            ([StreamTextDelta(id="n", delta=STREAM_INCOMPLETE_MARKER)], "none", False),
        ],
    )
    @pytest.mark.asyncio
    async def test_a_turn_is_shaped_by_whether_text_or_a_tool_came_first(
        self, sentry_transactions, turn_clock, events, shape, answered
    ) -> None:
        entry = _make_entry().model_copy(update={"request_arrival_at": turn_clock.wall})

        patches = self._patches(_TrackedStream(events=events))
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await CoPilotProcessor()._execute_async(
                entry, threading.Event(), MagicMock(), _make_log()
            )

        [turn] = sentry_transactions
        data = turn["contexts"]["trace"]["data"]
        assert turn["tags"]["copilot.turn.shape"] == shape
        assert ("copilot.turn.first_text_ms" in data) is answered
        assert ("copilot.turn.request_to_first_text_ms" in data) is answered

    @pytest.mark.parametrize(
        "history, message, is_user_message, first",
        [
            # A follow-up the chat route saved before dispatching it.
            (
                [("user", "hi"), ("assistant", "hello"), ("user", "next")],
                "next",
                True,
                "false",
            ),
            # The chat's first message, saved by the chat route.
            ([("user", "hi")], "hi", True, "true"),
            # An expert's greeting before the chat's first user message.
            ([("assistant", "Welcome!"), ("user", "hi")], "hi", True, "true"),
            # A sub-session's first turn: nothing saved yet, the engine saves
            # the message when the turn starts.
            ([], "do this", True, "true"),
            # A sub-session's follow-up, dispatched without saving its message.
            ([("user", "hi"), ("assistant", "hello")], "do this", True, "false"),
            # Files sent with no text: an empty message, which nothing saves.
            ([], "", True, "true"),
            ([("user", "hi"), ("assistant", "hello")], "", True, "false"),
            # A first turn redelivered after it saved a tool call: the engine
            # saves its message again and resumes the chat.
            ([("user", "brief me"), ("assistant", "done")], "brief me", True, "false"),
            # A redelivered turn whose message the engine saved with its
            # server tags stripped: the same message, not a second one.
            (
                [("user", "do this")],
                "<user_context>x</user_context>do this",
                True,
                "true",
            ),
            # A voice chat's first message: the route saves and dispatches it
            # behind the voice instructions, which the turn's copy drops.
            (
                [("user", VOICE_TURN_PREFIX + "hi")],
                VOICE_TURN_PREFIX + "hi",
                True,
                "true",
            ),
            (
                [
                    ("user", VOICE_TURN_PREFIX + "hi"),
                    ("assistant", "hello"),
                    ("user", VOICE_TURN_PREFIX + "next"),
                ],
                VOICE_TURN_PREFIX + "next",
                True,
                "false",
            ),
            # A first turn redelivered after the engine saved its message
            # behind the user's context block, before anything answered it.
            ([("user", format_user_context_prefix("ctx") + "hi")], "hi", True, "true"),
            # The same, for a message that starts with a blank line: stripping
            # the block also takes the whitespace after it.
            (
                [("user", format_user_context_prefix("ctx") + "\n  hi")],
                "\n  hi",
                True,
                "true",
            ),
            # Scheduled follow-ups the scheduler stores as the model's, like a
            # recurring routine sending its prompt into its chat again.
            ([("user", "brief me"), ("assistant", "done")], "brief me", False, "false"),
            ([("user", "hi"), ("assistant", "hello")], "do this", False, "false"),
            # Keep going on a chat's first turn.
            ([("user", "hi"), ("assistant", "partly")], "continue", False, "false"),
            # A scheduled turn into a chat nobody has written to yet.
            ([], "do this", False, "true"),
            # A kickoff the platform posts as the chat's first message.
            ([("assistant", "kickoff")], "", False, "true"),
        ],
    )
    @pytest.mark.parametrize("expert_id", [None, "expert-1"])
    @pytest.mark.asyncio
    async def test_a_turn_is_tagged_with_the_kind_of_chat_it_is_in(
        self, sentry_transactions, history, message, is_user_message, first, expert_id
    ) -> None:
        session = ChatSession.new(
            "user-1",
            dry_run=False,
            organization_id="personal-org",
            team_id="personal-team",
            expert_id=expert_id,
        )
        session.session_id = "sess-1"
        session.messages = [
            ChatMessage(role=role, content=content) for role, content in history
        ]
        entry = _make_entry().model_copy(
            update={
                "message": message,
                "is_user_message": is_user_message,
                "organization_id": "personal-org",
                "team_id": "personal-team",
            }
        )
        expert_store = MagicMock()
        expert_store.check_private_expert = AsyncMock(
            return_value=_checked_expert("personal-org", "personal-team")
        )
        expert_store.expert_setup_status = AsyncMock(return_value="ready")

        patches = self._patches(_TrackedStream(events=[]))
        with (
            patches[0],
            patches[1],
            patches[2],
            patches[3],
            patch(
                "backend.copilot.model.get_chat_session",
                new=AsyncMock(return_value=session),
            ),
            _expert_reads(expert_store),
        ):
            await CoPilotProcessor()._execute_async(
                entry, threading.Event(), MagicMock(), _make_log()
            )

        [turn] = sentry_transactions
        assert turn["tags"]["copilot.turn.first"] == first
        assert turn["tags"]["copilot.expert"] == ("true" if expert_id else "false")

    @pytest.mark.asyncio
    async def test_a_turn_that_streams_an_error_is_failed(
        self, sentry_transactions
    ) -> None:
        published = _TrackedStream(events=[StreamError(errorText="provider down")])

        patches = self._patches(published)
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await CoPilotProcessor()._execute_async(
                _make_entry(), threading.Event(), MagicMock(), _make_log()
            )

        [turn] = sentry_transactions
        assert turn["tags"]["copilot.turn.outcome"] == "failed"
        assert turn["contexts"]["trace"]["status"] == "internal_error"
        assert "copilot.turn.ttft_ms" not in turn["contexts"]["trace"]["data"]

    @pytest.mark.asyncio
    async def test_a_cancelled_turn_is_cancelled(self, sentry_transactions) -> None:
        cancel = threading.Event()
        cancel.set()

        patches = self._patches(_TrackedStream(events=[MagicMock()]))
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            await CoPilotProcessor()._execute_async(
                _make_entry(), cancel, MagicMock(), _make_log()
            )

        [turn] = sentry_transactions
        assert turn["tags"]["copilot.turn.outcome"] == "cancelled"
        assert turn["contexts"]["trace"]["status"] == "cancelled"

    @pytest.mark.asyncio
    async def test_persisted_expert_session_is_passed_to_engine(self) -> None:
        published = _TrackedStream(events=[])
        session = ChatSession.new(
            "user-1",
            dry_run=False,
            organization_id="old-personal-org",
            team_id="old-personal-team",
            expert_id="expert-1",
        )
        session.session_id = "sess-1"
        session.credentials = {"github": {"id": "old-scope-credential"}}
        lifecycle: list[str] = []

        def stream(**_kwargs):
            lifecycle.append("stream")
            return MagicMock()

        stream_fn = MagicMock(side_effect=stream)

        expert_store = MagicMock()
        expert_store.check_private_expert = AsyncMock(
            return_value=_checked_expert(
                "current-personal-org", "current-personal-team"
            )
        )
        expert_store.expert_setup_status = AsyncMock(return_value="ready")

        async def persist(value, *, persist_tenancy: bool = False):
            assert persist_tenancy is True
            lifecycle.append("persist")
            return value

        upsert = AsyncMock(side_effect=persist)
        credit_store = _make_credit_store()
        entry = _make_entry().model_copy(
            update={
                "organization_id": "current-personal-org",
                "team_id": "current-personal-team",
            }
        )
        with (
            patch(
                "backend.copilot.executor.processor.ChatConfig",
                return_value=MagicMock(test_mode=True),
            ),
            patch(
                "backend.copilot.executor.processor.stream_chat_completion_dummy",
                stream_fn,
            ),
            patch(
                "backend.copilot.executor.processor.stream_registry.stream_and_publish",
                return_value=published,
            ),
            patch(
                "backend.copilot.executor.processor.stream_registry.publish_chunk",
                new=AsyncMock(),
            ),
            patch(
                "backend.copilot.executor.processor.stream_registry.mark_session_completed",
                new=AsyncMock(),
            ),
            patch(
                "backend.copilot.model.get_chat_session",
                new=AsyncMock(return_value=session),
            ) as get_session_mock,
            _expert_reads(expert_store),
            patch("backend.copilot.model.upsert_chat_session", new=upsert),
            patch(
                "backend.copilot.executor.processor.credit_db",
                return_value=credit_store,
            ),
        ):
            await CoPilotProcessor()._execute_async(
                entry,
                threading.Event(),
                MagicMock(),
                _make_log(),
            )

        get_session_mock.assert_awaited_once_with("sess-1", "user-1", participants=True)
        expert_store.check_private_expert.assert_awaited_once_with("user-1", "expert-1")
        upsert.assert_awaited_once_with(session, persist_tenancy=True)
        assert lifecycle == ["persist", "stream"]
        assert stream_fn.call_args.kwargs["session"] is session
        assert stream_fn.call_args.kwargs["session"].expert_id == "expert-1"
        assert session.organization_id == "current-personal-org"
        assert session.team_id == "current-personal-team"
        assert session.credentials == {}
        assert stream_fn.call_args.kwargs["organization_id"] == "current-personal-org"
        assert stream_fn.call_args.kwargs["team_id"] == "current-personal-team"


@pytest.mark.asyncio
async def test_guarded_driver_stream_stops_before_advancing_once_access_goes(
    monkeypatch, mocker
) -> None:
    """A turn holds no locks while it waits on the model and its tools; its
    access is checked once a second instead. Once a check finds it gone, the
    stream stops without asking the provider for another event."""
    live = True
    checks = 0
    provider_advanced_after_first_yield = False
    provider_closed = False

    async def has_access(*_args):
        nonlocal checks
        checks += 1
        return live

    scope_db = MagicMock(has_live_resource_access=AsyncMock(side_effect=has_access))
    mocker.patch("backend.copilot.executor.processor.credit_db", return_value=scope_db)
    monkeypatch.setattr(db_accessors.LiveResourceAccessGuard, "check_interval", 0.01)

    async def provider_stream():
        nonlocal provider_advanced_after_first_yield, provider_closed
        try:
            yield MagicMock()
            provider_advanced_after_first_yield = True
            yield MagicMock()
        finally:
            provider_closed = True

    guarded = _guard_stream_with_live_access(
        provider_stream(),
        "user-1",
        "org-1",
        "team-1",
    )

    await anext(guarded)
    live = False
    checked_before = checks
    for _ in range(500):
        if checks > checked_before:
            break
        await asyncio.sleep(0.01)
    with pytest.raises(
        db_accessors.LiveResourceAccessRevoked, match="workspace_access_revoked"
    ):
        await anext(guarded)

    assert checks > checked_before
    assert provider_advanced_after_first_yield is False
    assert provider_closed is True


@pytest.mark.asyncio
async def test_guarded_driver_stream_never_asks_the_provider_once_access_is_gone(
    mocker,
) -> None:
    """A turn whose user may no longer run things in its workspace stops
    before its first event: the provider is never asked for one."""
    provider_started = False
    scope_db = MagicMock(has_live_resource_access=AsyncMock(return_value=False))
    mocker.patch("backend.copilot.executor.processor.credit_db", return_value=scope_db)

    async def provider_stream():
        nonlocal provider_started
        provider_started = True
        yield MagicMock()

    guarded = _guard_stream_with_live_access(
        provider_stream(),
        "user-1",
        "org-1",
        "team-1",
    )

    with pytest.raises(
        db_accessors.LiveResourceAccessRevoked, match="workspace_access_revoked"
    ):
        await anext(guarded)

    assert provider_started is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("organization_id", "team_id"),
    [(None, None), ("org-1", None), ("org-1", "team-1")],
)
async def test_guarded_driver_stream_does_not_leak_callers_live_scopes_into_provider_tasks(
    mocker,
    organization_id: str | None,
    team_id: str | None,
) -> None:
    """The provider runs without the scopes its caller holds, so a barrier it
    enters takes its own locks rather than reusing ones from outside the turn,
    and what it sets in its own context lasts from one event to the next."""
    scope_db = MagicMock(has_live_resource_access=AsyncMock(return_value=True))
    mocker.patch("backend.copilot.executor.processor.credit_db", return_value=scope_db)
    inherited_contexts = []
    provider_state = ContextVar("provider_state", default="unset")
    observed_provider_state = []

    async def provider_stream():
        inherited_contexts.append(tenancy._active_live_scopes.get())
        observed_provider_state.append(provider_state.get())
        provider_state.set("preserved")
        yield MagicMock()
        inherited_contexts.append(tenancy._active_live_scopes.get())
        observed_provider_state.append(provider_state.get())
        yield MagicMock()

    token = tenancy._active_live_scopes.set(
        MappingProxyType({("caller", "org", "team"): tenancy._HeldRead(None)})
    )
    try:
        guarded = _guard_stream_with_live_access(
            provider_stream(),
            "user-1",
            organization_id,
            team_id,
        )
        await anext(guarded)
        await anext(guarded)
        await guarded.aclose()
    finally:
        tenancy._active_live_scopes.reset(token)

    assert inherited_contexts == [{}, {}]
    assert observed_provider_state == ["unset", "preserved"]


@pytest.mark.asyncio
async def test_the_stream_acts_for_its_user_in_its_steps_and_its_clean_up(
    mocker,
) -> None:
    """Each write the turn makes is checked in the call that makes it: the
    provider's steps run acting for the user in the session's scope, and so
    does its clean-up when the stream is closed early, which saves what it
    has. The caller's own context keeps no scope."""
    scope_db = MagicMock(has_live_resource_access=AsyncMock(return_value=True))
    mocker.patch("backend.copilot.executor.processor.credit_db", return_value=scope_db)
    seen: list[tuple[str, dict[str, str]]] = []

    async def provider_stream():
        try:
            seen.append(("step", acting_for_headers()))
            yield MagicMock()
            seen.append(("step", acting_for_headers()))
            yield MagicMock()
        finally:
            seen.append(("clean-up", acting_for_headers()))

    guarded = _guard_stream_with_live_access(
        provider_stream(), "user-1", "org-1", "team-1"
    )
    await anext(guarded)
    await anext(guarded)
    await guarded.aclose()

    scope = {
        ACTING_FOR_HEADER: ActingFor(
            user_id="user-1",
            organization_id="org-1",
            team_id="team-1",
            access="execute",
        ).model_dump_json()
    }
    assert (seen, acting_for_headers()) == (
        [("step", scope), ("step", scope), ("clean-up", scope)],
        {},
    )


@pytest.mark.asyncio
async def test_failed_expert_rehome_reloads_db_before_retrying_engine() -> None:
    stale = ChatSession.new(
        "user-1",
        dry_run=False,
        organization_id="old-personal-org",
        team_id="old-personal-team",
        expert_id="expert-1",
    )
    stale.session_id = "sess-1"
    stale.credentials = {"github": {"id": "old-scope-credential"}}
    state: dict[str, ChatSession | None] = {
        "db": stale.model_copy(deep=True),
        "cache": stale.model_copy(deep=True),
    }
    reads: list[str] = []
    lifecycle: list[str] = []
    save_attempts = 0

    async def get_session(
        _session_id: str, _user_id: str | None = None, *, participants: bool = False
    ):
        source = "cache" if state["cache"] is not None else "db"
        reads.append(source)
        loaded = state[source]
        assert loaded is not None
        return loaded.model_copy(deep=True)

    async def save_to_db(session: ChatSession, *_args, **_kwargs) -> None:
        nonlocal save_attempts
        save_attempts += 1
        if save_attempts == 1:
            raise RuntimeError("db unavailable")
        state["db"] = session.model_copy(deep=True)
        lifecycle.append("db")

    async def get_cached(_session_id: str):
        cached = state["cache"]
        return cached.model_copy(deep=True) if cached is not None else None

    async def cache_session(session: ChatSession) -> None:
        state["cache"] = session.model_copy(deep=True)
        lifecycle.append("cache")

    async def invalidate_cache(_session_id: str) -> None:
        state["cache"] = None
        lifecycle.append("evict")

    @asynccontextmanager
    async def session_lock(_session_id: str):
        yield True

    def stream(**_kwargs):
        lifecycle.append("stream")
        return MagicMock()

    stream_fn = MagicMock(side_effect=stream)
    expert_store = MagicMock()
    expert_store.check_private_expert = AsyncMock(
        return_value=_checked_expert("current-personal-org", "current-personal-team")
    )
    expert_store.expert_setup_status = AsyncMock(return_value="ready")
    session_db = MagicMock()
    session_db.get_next_sequence = AsyncMock(return_value=1)
    credit_store = _make_credit_store()
    session_db.get_chat_session_metadata = AsyncMock(return_value=None)
    published = _TrackedStream(events=[])

    with (
        patch(
            "backend.copilot.executor.processor.ChatConfig",
            return_value=MagicMock(test_mode=True),
        ),
        patch(
            "backend.copilot.executor.processor.stream_chat_completion_dummy",
            stream_fn,
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.stream_and_publish",
            return_value=published,
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.publish_chunk",
            new=AsyncMock(),
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.mark_session_completed",
            new=AsyncMock(),
        ),
        patch("backend.copilot.model.get_chat_session", new=get_session),
        _expert_reads(expert_store),
        patch("backend.copilot.model.chat_db", return_value=session_db),
        patch("backend.copilot.model._save_session_to_db", new=save_to_db),
        patch("backend.copilot.model._get_session_lock", new=session_lock),
        patch("backend.copilot.model._get_session_from_cache", new=get_cached),
        patch("backend.copilot.model.cache_chat_session", new=cache_session),
        patch(
            "backend.copilot.model.invalidate_session_cache",
            new=invalidate_cache,
        ),
        patch(
            "backend.copilot.executor.processor.credit_db",
            return_value=credit_store,
        ),
    ):
        with pytest.raises(DatabaseError, match="Failed to persist chat session"):
            await CoPilotProcessor()._execute_async(
                _make_entry().model_copy(
                    update={
                        "organization_id": "current-personal-org",
                        "team_id": "current-personal-team",
                    }
                ),
                threading.Event(),
                MagicMock(),
                _make_log(),
            )

        stream_fn.assert_not_called()
        assert reads == ["cache"]
        assert lifecycle == ["evict"]

        await CoPilotProcessor()._execute_async(
            _make_entry().model_copy(
                update={
                    "organization_id": "current-personal-org",
                    "team_id": "current-personal-team",
                }
            ),
            threading.Event(),
            MagicMock(),
            _make_log(),
        )

    assert reads == ["cache", "db"]
    assert save_attempts == 2
    assert lifecycle == ["evict", "db", "cache", "stream"]
    assert stream_fn.call_count == 1
    persisted = state["db"]
    assert persisted is not None
    assert persisted.organization_id == "current-personal-org"
    assert persisted.team_id == "current-personal-team"
    assert persisted.credentials == {}


@pytest.mark.asyncio
async def test_a_deleted_chats_turn_ends_where_its_scope_would_change() -> None:
    """The live access check after it asks about the workspace, not the chat."""
    session = ChatSession.new(
        "user-1", dry_run=False, organization_id="old-org", expert_id="expert-1"
    )
    expert_store = MagicMock()
    expert_store.check_private_expert = AsyncMock(
        return_value=_checked_expert("personal-org", "personal-team")
    )
    upsert = AsyncMock(side_effect=ChatDeletedError(session.session_id))

    with (
        _expert_reads(expert_store),
        patch("backend.copilot.model.upsert_chat_session", new=upsert),
        pytest.raises(RuntimeError, match="copilot_session_not_found"),
    ):
        await _normalize_private_expert_session_tenancy(session)


@pytest.mark.asyncio
async def test_current_expert_session_stays_pinned_and_keeps_credentials() -> None:
    session = ChatSession.new(
        "user-1",
        dry_run=False,
        organization_id="personal-org",
        team_id="personal-team",
        expert_id="expert-1",
    )
    session.credentials = {"github": {"id": "current-credential"}}
    expert_store = MagicMock()
    expert_store.check_private_expert = AsyncMock(
        return_value=_checked_expert("personal-org", "personal-team")
    )
    upsert = AsyncMock()

    with (
        _expert_reads(expert_store),
        patch("backend.copilot.model.upsert_chat_session", new=upsert),
    ):
        result = await _normalize_private_expert_session_tenancy(session)

    assert result is session
    assert session.credentials == {"github": {"id": "current-credential"}}
    expert_store.check_private_expert.assert_awaited_once_with("user-1", "expert-1")
    upsert.assert_not_awaited()


@pytest.mark.parametrize(
    "statuses, expected_reads, waits",
    [
        (["ready"], 1, False),
        (["installing", "installing", "ready"], 3, True),
        # A setup that never finishes: poll until the deadline, then run.
        (["installing"] * 50, None, True),
    ],
)
@pytest.mark.asyncio
async def test_expert_turn_waits_for_hire_setup(
    statuses, expected_reads, waits
) -> None:
    session = ChatSession.new("user-1", dry_run=False, expert_id="expert-1")
    expert_store = MagicMock()
    expert_store.expert_setup_status = AsyncMock(side_effect=statuses)

    with (
        patch("backend.data.db_accessors.experts_db", return_value=expert_store),
        patch("backend.copilot.executor.processor.EXPERT_SETUP_WAIT_SECONDS", 0.05),
        patch("backend.copilot.executor.processor.EXPERT_SETUP_POLL_SECONDS", 0.005),
    ):
        assert await _wait_for_expert_setup(session) is waits

    reads = expert_store.expert_setup_status.await_count
    if expected_reads is None:
        assert 1 < reads < len(statuses)
    else:
        assert reads == expected_reads


@pytest.mark.asyncio
async def test_autopilot_session_skips_expert_tenancy_normalization() -> None:
    published = _TrackedStream(events=[])
    session = ChatSession.new(
        "user-1",
        dry_run=False,
        organization_id="session-org",
        team_id="session-team",
    )
    session.session_id = "sess-1"
    session.credentials = {"github": {"id": "autopilot-credential"}}
    expert_store = MagicMock()
    expert_store.check_private_expert = AsyncMock()
    expert_store.expert_setup_status = AsyncMock()
    upsert = AsyncMock()
    credit_store = _make_credit_store()
    stream_fn = MagicMock(return_value=MagicMock())
    entry = _make_entry().model_copy(
        update={"organization_id": "session-org", "team_id": "session-team"}
    )

    with (
        patch(
            "backend.copilot.executor.processor.ChatConfig",
            return_value=MagicMock(test_mode=True),
        ),
        patch(
            "backend.copilot.executor.processor.stream_chat_completion_dummy",
            stream_fn,
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.stream_and_publish",
            return_value=published,
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.publish_chunk",
            new=AsyncMock(),
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.mark_session_completed",
            new=AsyncMock(),
        ),
        patch(
            "backend.copilot.executor.processor.close_browser_daemon",
            new=AsyncMock(return_value=False),
        ),
        patch(
            "backend.copilot.model.get_chat_session",
            new=AsyncMock(return_value=session),
        ),
        _expert_reads(expert_store),
        patch("backend.copilot.model.upsert_chat_session", new=upsert),
        patch(
            "backend.copilot.executor.processor.credit_db",
            return_value=credit_store,
        ),
    ):
        await CoPilotProcessor()._execute_async(
            entry,
            threading.Event(),
            MagicMock(),
            _make_log(),
        )

    assert (session.organization_id, session.team_id) == (
        "session-org",
        "session-team",
    )
    assert session.credentials == {"github": {"id": "autopilot-credential"}}
    expert_store.check_private_expert.assert_not_awaited()
    expert_store.expert_setup_status.assert_not_awaited()
    upsert.assert_not_awaited()
    assert stream_fn.call_args.kwargs["session"] is session
    assert stream_fn.call_args.kwargs["organization_id"] == "session-org"
    assert stream_fn.call_args.kwargs["team_id"] == "session-team"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refusal, message, code",
    [
        ("banned", "This account has been banned.", "account_banned"),
        # Kept within 14 days, the chat must not say the account is banned.
        ("closed", "This account is closed.", "account_closed"),
    ],
)
async def test_a_refused_owners_turn_ends_before_anything_runs(
    refusal: str, message: str, code: str
) -> None:
    """Every copilot turn reaches the executor, whatever queued it: schedules,
    the AutoPilot block, approval wakes, sub-sessions and chat bots."""
    entry = _make_entry().model_copy(
        update={"scheduled": ScheduledTurnOrigin(schedule_id="sched-1")}
    )
    get_session = AsyncMock()
    mark_completed = AsyncMock()

    with (
        patch(
            "backend.copilot.executor.processor.account_refusal",
            new=AsyncMock(return_value=refusal),
        ),
        patch("backend.copilot.model.get_chat_session", new=get_session),
        patch(
            "backend.copilot.executor.processor.stream_registry.mark_session_completed",
            new=mark_completed,
        ),
        patch(
            "backend.copilot.executor.scheduled_turn_alert.sentry_sdk.capture_message"
        ) as alert,
    ):
        await CoPilotProcessor()._execute_async(
            entry, threading.Event(), MagicMock(), _make_log()
        )

    get_session.assert_not_awaited()
    mark_completed.assert_awaited_once_with(
        "sess-1",
        error_message=message,
        error_code=code,
        turn_id="turn-1",
        skip_error_publish=False,
        turn_origin="scheduled",
        turn_saved=False,
    )
    alert.assert_not_called()


@pytest.mark.asyncio
async def test_unowned_expert_session_fails_before_engine_work() -> None:
    session = ChatSession.new(
        "user-1",
        dry_run=False,
        organization_id="victim-org",
        team_id="victim-team",
        expert_id="victim-expert",
    )
    session.session_id = "sess-1"
    expert_store = MagicMock()
    expert_store.check_private_expert = AsyncMock(
        side_effect=PermissionError("expert is not owned by user")
    )
    dummy_engine = MagicMock()
    baseline_engine = MagicMock()
    sdk_engine = MagicMock()
    upsert = AsyncMock()
    mark_completed = AsyncMock()

    with (
        patch(
            "backend.copilot.model.get_chat_session",
            new=AsyncMock(return_value=session),
        ),
        _expert_reads(expert_store),
        patch("backend.copilot.model.upsert_chat_session", new=upsert),
        patch(
            "backend.copilot.executor.processor.stream_chat_completion_dummy",
            dummy_engine,
        ),
        patch(
            "backend.copilot.executor.processor.stream_chat_completion_baseline",
            baseline_engine,
        ),
        patch(
            "backend.copilot.sdk.service.stream_chat_completion_sdk",
            sdk_engine,
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.mark_session_completed",
            new=mark_completed,
        ),
        pytest.raises(PermissionError, match="not owned"),
    ):
        await CoPilotProcessor()._execute_async(
            _make_entry(),
            threading.Event(),
            MagicMock(),
            _make_log(),
        )

    dummy_engine.assert_not_called()
    baseline_engine.assert_not_called()
    sdk_engine.assert_not_called()
    upsert.assert_not_awaited()
    mark_completed.assert_awaited_once_with(
        "sess-1",
        error_message="expert is not owned by user",
        error_code=None,
        turn_id="turn-1",
        skip_error_publish=False,
        turn_origin="chat",
        turn_saved=False,
    )


@pytest.mark.parametrize(
    ("domain_error", "expected_message"),
    [
        (ExpertNotFoundError("expert-1"), EXPERT_SESSION_MISSING_MESSAGE),
        (
            ExpertPrivateTenancyNotFoundError("expert-1"),
            EXPERT_SESSION_TEMPORARY_MESSAGE,
        ),
    ],
)
@pytest.mark.asyncio
async def test_expert_tenancy_errors_publish_actionable_copy(
    domain_error: Exception,
    expected_message: str,
) -> None:
    session = ChatSession.new(
        "user-1",
        dry_run=False,
        organization_id="personal-org",
        team_id="personal-team",
        expert_id="expert-1",
    )
    session.session_id = "sess-1"
    expert_store = MagicMock()
    expert_store.check_private_expert = AsyncMock(side_effect=domain_error)
    dummy_engine = MagicMock()
    baseline_engine = MagicMock()
    sdk_engine = MagicMock()
    mark_completed = AsyncMock()

    with (
        patch(
            "backend.copilot.model.get_chat_session",
            new=AsyncMock(return_value=session),
        ),
        _expert_reads(expert_store),
        patch(
            "backend.copilot.executor.processor.stream_chat_completion_dummy",
            dummy_engine,
        ),
        patch(
            "backend.copilot.executor.processor.stream_chat_completion_baseline",
            baseline_engine,
        ),
        patch(
            "backend.copilot.sdk.service.stream_chat_completion_sdk",
            sdk_engine,
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.mark_session_completed",
            new=mark_completed,
        ),
        pytest.raises(ExpertSessionUnavailableError) as exc_info,
    ):
        await CoPilotProcessor()._execute_async(
            _make_entry(),
            threading.Event(),
            MagicMock(),
            _make_log(),
        )

    assert str(exc_info.value) == expected_message
    assert exc_info.value.__cause__ is domain_error
    dummy_engine.assert_not_called()
    baseline_engine.assert_not_called()
    sdk_engine.assert_not_called()
    mark_completed.assert_awaited_once_with(
        "sess-1",
        error_message=expected_message,
        error_code=None,
        turn_id="turn-1",
        skip_error_publish=False,
        turn_origin="chat",
        turn_saved=False,
    )


class TestExpertTurnsCheckTheirExpert:
    """An expert's turn reads its expert once, before its engine runs; the
    setup wait and the identity block the engine builds use that read. The
    engine here builds the identity the way the real ones do, inside the turn
    and behind the processor's heartbeat stream."""

    @staticmethod
    def _session() -> ChatSession:
        session = ChatSession.new(
            "user-1",
            dry_run=False,
            organization_id="personal-org",
            team_id="personal-team",
            expert_id="expert-1",
        )
        session.session_id = "sess-1"
        return session

    @staticmethod
    def _entry() -> CoPilotExecutionEntry:
        """The turn, queued in the chat's workspace."""
        return _make_entry().model_copy(
            update={"organization_id": "personal-org", "team_id": "personal-team"}
        )

    @staticmethod
    def _store(check) -> MagicMock:
        store = MagicMock()
        store.check_private_expert = AsyncMock(side_effect=check)
        store.expert_setup_status = AsyncMock(return_value="ready")
        store.get_expert = AsyncMock(return_value=_expert(name="Someone else"))
        store.resolve_private_expert_tenancy = AsyncMock(
            return_value=("personal-org", "personal-team")
        )
        return store

    @staticmethod
    async def _run_turn(session: ChatSession, store: MagicMock, identities: list[str]):
        async def engine(*, session: ChatSession, **_kwargs):
            identities.append(
                await build_expert_identity_suffix(
                    session.user_id,
                    session.expert_id,
                    organization_id=session.organization_id,
                    team_id=session.team_id,
                )
            )
            yield StreamTextDelta(id="t", delta="hi")

        with (
            patch(
                "backend.copilot.executor.processor.ChatConfig",
                return_value=MagicMock(test_mode=True),
            ),
            patch(
                "backend.copilot.executor.processor.stream_chat_completion_dummy",
                engine,
            ),
            patch(
                "backend.copilot.executor.processor.stream_registry.stream_and_publish",
                side_effect=lambda **kwargs: kwargs["stream"],
            ),
            patch(
                "backend.copilot.executor.processor.stream_registry.publish_chunk",
                new=AsyncMock(),
            ),
            patch(
                "backend.copilot.executor.processor.stream_registry.mark_session_completed",
                new=AsyncMock(),
            ),
            patch(
                "backend.copilot.executor.processor.close_browser_daemon",
                new=AsyncMock(return_value=False),
            ),
            patch(
                "backend.copilot.model.get_chat_session",
                new=AsyncMock(return_value=session),
            ),
            _expert_reads(store),
            patch("backend.copilot.expert_context.experts_db", return_value=store),
            patch("backend.copilot.executor.processor.EXPERT_SETUP_POLL_SECONDS", 0),
        ):
            # The turn was queued in the chat's workspace.
            entry = _make_entry().model_copy(
                update={
                    "organization_id": session.organization_id,
                    "team_id": session.team_id,
                }
            )
            await CoPilotProcessor()._execute_async(
                entry, threading.Event(), MagicMock(), _make_log()
            )

    @pytest.mark.asyncio
    async def test_an_expert_turn_reads_its_expert_once(self) -> None:
        async def check(user_id: str, expert_id: str):
            return _checked_expert("personal-org", "personal-team")

        store = self._store(check)
        identities: list[str] = []
        await self._run_turn(self._session(), store, identities)

        store.check_private_expert.assert_awaited_once_with("user-1", "expert-1")
        store.expert_setup_status.assert_not_awaited()
        store.get_expert.assert_not_awaited()
        store.resolve_private_expert_tenancy.assert_not_awaited()
        assert len(identities) == 1
        assert "For this session you are Maria" in identities[0]

    @pytest.mark.asyncio
    async def test_the_turn_after_the_expert_went_away_is_refused(self) -> None:
        session = self._session()
        gone = False
        identities: list[str] = []

        async def check(user_id: str, expert_id: str):
            if gone:
                raise ExpertNotFoundError(expert_id)
            return _checked_expert("personal-org", "personal-team")

        store = self._store(check)
        await self._run_turn(session, store, identities)
        gone = True
        with pytest.raises(ExpertSessionUnavailableError):
            await self._run_turn(session, store, identities)

        assert len(identities) == 1
        assert "<expert_identity>" in identities[0]

    @pytest.mark.asyncio
    async def test_a_fresh_hire_still_waits_for_its_setup(self) -> None:
        store = self._store(
            [
                _checked_expert(
                    "personal-org",
                    "personal-team",
                    expert=_expert(setup_status="installing"),
                ),
                _checked_expert(
                    "personal-org",
                    "personal-team",
                    expert=_expert(name="Maria after setup"),
                ),
            ]
        )
        identities: list[str] = []
        statuses = iter(["installing", "ready"])

        async def setup_status(*args):
            assert identities == []
            return next(statuses)

        store.expert_setup_status = AsyncMock(side_effect=setup_status)
        await self._run_turn(self._session(), store, identities)

        assert store.expert_setup_status.await_count == 2
        assert store.check_private_expert.await_count == 2
        assert len(identities) == 1
        assert "For this session you are Maria after setup" in identities[0]

    @pytest.mark.parametrize(
        ("setup_statuses", "wait_seconds"),
        [
            pytest.param(["installing", "ready"], 1.0, id="ready"),
            pytest.param(["installing"], 0.0, id="timeout"),
        ],
    )
    @pytest.mark.asyncio
    async def test_a_waited_unchanged_expert_turn_bills_after_reauthorization(
        self,
        setup_statuses: list[ExpertSetupStatus],
        wait_seconds: float,
    ) -> None:
        initial = _checked_expert(
            "personal-org",
            "personal-team",
            expert=_expert(setup_status="installing"),
        )
        after_wait = _checked_expert(
            "personal-org",
            "personal-team",
            expert=_expert(name="Maria after setup"),
        )
        checks = iter([initial, after_wait])
        boundary_events: list[str] = []

        async def check_expert(_user_id: str, _expert_id: str):
            check = next(checks)
            if check is after_wait:
                boundary_events.append("reauthorized")
            return check

        store = self._store(check_expert)
        store.expert_setup_status = AsyncMock(side_effect=list(setup_statuses))
        identities: list[str] = []
        outputs: list[str] = []
        billing_events: list[str] = []
        billed_turns: list[object] = []
        pause = TurnPause(reason="daily", started=False)
        credit_turn = MagicMock(
            refusal=pause, cap_credits=5, budget=None, release=AsyncMock()
        )
        allowance_check = AsyncMock(return_value=pause)
        credit_check = AsyncMock(return_value=credit_turn)

        @asynccontextmanager
        async def billing_context(billed_turn):
            billed_turns.append(billed_turn)
            billing_events.append("opened")
            boundary_events.append("billing opened")
            try:
                yield
            finally:
                billing_events.append("charged")
                boundary_events.append("billing charged")

        async def engine(*, session: ChatSession, **_kwargs):
            boundary_events.append("engine")
            identities.append(
                await build_expert_identity_suffix(
                    session.user_id,
                    session.expert_id,
                    organization_id=session.organization_id,
                    team_id=session.team_id,
                )
            )
            yield StreamTextDelta(id="t", delta="hi")

        async def capture_output(*, stream, **_kwargs):
            async for chunk in stream:
                if isinstance(chunk, StreamTextDelta):
                    outputs.append(chunk.delta)
                    boundary_events.append("output")
                yield chunk

        with (
            patch(
                "backend.copilot.executor.processor.ChatConfig",
                return_value=MagicMock(test_mode=True),
            ),
            patch(
                "backend.copilot.executor.processor.stream_chat_completion_dummy",
                engine,
            ),
            patch(
                "backend.copilot.executor.processor.stream_registry.stream_and_publish",
                side_effect=capture_output,
            ),
            patch(
                "backend.copilot.executor.processor.stream_registry.publish_chunk",
                new=AsyncMock(),
            ),
            patch(
                "backend.copilot.executor.processor.stream_registry.mark_session_completed",
                new=AsyncMock(),
            ),
            patch(
                "backend.copilot.executor.processor.close_browser_daemon",
                new=AsyncMock(return_value=False),
            ),
            patch(
                "backend.copilot.model.get_chat_session",
                new=AsyncMock(return_value=self._session()),
            ),
            _expert_reads(store),
            patch("backend.copilot.expert_context.experts_db", return_value=store),
            patch(
                "backend.copilot.executor.processor.EXPERT_SETUP_WAIT_SECONDS",
                wait_seconds,
            ),
            patch("backend.copilot.executor.processor.EXPERT_SETUP_POLL_SECONDS", 0),
            patch(
                "backend.copilot.executor.processor.refusal_for",
                new=allowance_check,
            ),
            patch(
                "backend.copilot.executor.processor.bill_to_credits",
                new=credit_check,
            ),
            patch(
                "backend.copilot.executor.processor.credit_billing",
                new=billing_context,
            ),
        ):
            await CoPilotProcessor()._execute_async(
                self._entry(), threading.Event(), MagicMock(), _make_log()
            )

        assert store.check_private_expert.await_args_list == [
            call("user-1", "expert-1"),
            call("user-1", "expert-1"),
        ]
        assert len(identities) == 1
        assert "For this session you are Maria after setup" in identities[0]
        assert outputs == ["hi"]
        assert billing_events == ["opened", "charged"]
        assert billed_turns == [credit_turn]
        credit_turn.release.assert_awaited()
        assert boundary_events == [
            "reauthorized",
            "billing opened",
            "engine",
            "output",
            "billing charged",
        ]
        allowance_check.assert_awaited_once_with("user-1", "personal-org")
        credit_check.assert_awaited_once()
        assert credit_check.await_args.kwargs["organization_id"] == "personal-org"
        assert credit_check.await_args.kwargs["team_id"] == "personal-team"

    @pytest.mark.parametrize(
        ("change", "after_wait", "expected_message"),
        [
            pytest.param(
                "archived",
                ExpertNotFoundError("expert-1"),
                EXPERT_SESSION_MISSING_MESSAGE,
                id="archived",
            ),
            pytest.param(
                "visibility",
                ExpertNotFoundError("expert-1"),
                EXPERT_SESSION_MISSING_MESSAGE,
                id="visibility",
            ),
            pytest.param(
                "owner",
                ExpertNotFoundError("expert-1"),
                EXPERT_SESSION_MISSING_MESSAGE,
                id="owner",
            ),
            pytest.param(
                "organization",
                _checked_expert("other-org", "personal-team"),
                EXPERT_SESSION_TEMPORARY_MESSAGE,
                id="organization",
            ),
            pytest.param(
                "team",
                _checked_expert("personal-org", "other-team"),
                EXPERT_SESSION_TEMPORARY_MESSAGE,
                id="team",
            ),
        ],
    )
    @pytest.mark.parametrize(
        ("setup_statuses", "wait_seconds"),
        [
            pytest.param(["installing", "ready"], 1.0, id="ready"),
            pytest.param(["installing"], 0.0, id="timeout"),
        ],
    )
    @pytest.mark.asyncio
    async def test_a_waited_expert_turn_rechecks_scope_before_billing_and_engine(
        self,
        change: str,
        after_wait: CheckedExpert | Exception,
        expected_message: str,
        setup_statuses: list[ExpertSetupStatus],
        wait_seconds: float,
    ) -> None:
        initial = _checked_expert(
            "personal-org",
            "personal-team",
            expert=_expert(setup_status="installing"),
        )
        store = self._store([initial, after_wait])
        store.expert_setup_status = AsyncMock(side_effect=list(setup_statuses))
        engine_calls: list[str] = []
        identities: list[str] = []
        billing_events: list[str] = []
        pause = TurnPause(reason="daily", started=False)
        credit_turn = MagicMock(
            refusal=pause, cap_credits=5, budget=None, release=AsyncMock()
        )
        allowance_check = AsyncMock(return_value=pause)
        credit_check = AsyncMock(return_value=credit_turn)

        @asynccontextmanager
        async def billing_context(_credit_turn):
            billing_events.append("opened")
            try:
                yield
            finally:
                billing_events.append("charged")

        async def engine(*, session: ChatSession, **_kwargs):
            engine_calls.append("called")
            identities.append(
                await build_expert_identity_suffix(
                    session.user_id,
                    session.expert_id,
                    organization_id=session.organization_id,
                    team_id=session.team_id,
                )
            )
            yield StreamTextDelta(id="t", delta="hi")

        refused: ExpertSessionUnavailableError | None = None
        with (
            patch(
                "backend.copilot.executor.processor.ChatConfig",
                return_value=MagicMock(test_mode=True),
            ),
            patch(
                "backend.copilot.executor.processor.stream_chat_completion_dummy",
                engine,
            ),
            patch(
                "backend.copilot.executor.processor.stream_registry.stream_and_publish",
                side_effect=lambda **kwargs: kwargs["stream"],
            ),
            patch(
                "backend.copilot.executor.processor.stream_registry.publish_chunk",
                new=AsyncMock(),
            ),
            patch(
                "backend.copilot.executor.processor.stream_registry.mark_session_completed",
                new=AsyncMock(),
            ),
            patch(
                "backend.copilot.executor.processor.close_browser_daemon",
                new=AsyncMock(return_value=False),
            ),
            patch(
                "backend.copilot.model.get_chat_session",
                new=AsyncMock(return_value=self._session()),
            ),
            _expert_reads(store),
            patch("backend.copilot.expert_context.experts_db", return_value=store),
            patch(
                "backend.copilot.executor.processor.EXPERT_SETUP_WAIT_SECONDS",
                wait_seconds,
            ),
            patch("backend.copilot.executor.processor.EXPERT_SETUP_POLL_SECONDS", 0),
            patch(
                "backend.copilot.executor.processor.refusal_for",
                new=allowance_check,
            ),
            patch(
                "backend.copilot.executor.processor.bill_to_credits",
                new=credit_check,
            ),
            patch(
                "backend.copilot.executor.processor.credit_billing",
                new=billing_context,
            ),
        ):
            try:
                await CoPilotProcessor()._execute_async(
                    self._entry(), threading.Event(), MagicMock(), _make_log()
                )
            except ExpertSessionUnavailableError as error:
                refused = error

        assert (
            str(refused) if refused is not None else None,
            engine_calls,
            identities,
            billing_events,
        ) == (
            expected_message,
            [],
            [],
            [],
        ), change
        assert store.check_private_expert.await_count == 2
        allowance_check.assert_awaited_once_with("user-1", "personal-org")
        credit_check.assert_awaited_once()


def _codex_entry(
    *,
    credential_id: str = "cred-1",
) -> CoPilotExecutionEntry:
    return CoPilotExecutionEntry(
        session_id="sess-codex",
        turn_id="turn-codex",
        user_id="user-1",
        message="hi",
        llm_auth_provider="codex",
        llm_credential_id=credential_id,
    )


def _codex_session(
    *, credential_id: str = "cred-1", builder_graph_id: str | None = None
) -> ChatSession:
    session = ChatSession.new(
        "user-1",
        dry_run=False,
        llm_auth_provider="codex",
        llm_credential_id=credential_id,
    )
    session.session_id = "sess-codex"
    session.metadata.builder_graph_id = builder_graph_id
    return session


def _microsoft_365_copilot_entry() -> CoPilotExecutionEntry:
    return CoPilotExecutionEntry(
        session_id="sess-microsoft",
        turn_id="turn-microsoft",
        user_id="user-1",
        message="hi",
        llm_auth_provider="microsoft_365_copilot",
        llm_credential_id="cred-microsoft",
    )


def _microsoft_365_copilot_session() -> ChatSession:
    session = ChatSession.new(
        "user-1",
        dry_run=False,
        llm_auth_provider="microsoft_365_copilot",
        llm_credential_id="cred-microsoft",
    )
    session.session_id = "sess-microsoft"
    return session


@pytest.mark.asyncio
async def test_microsoft_365_copilot_route_acquires_oauth_lease_and_streams():
    from backend.integrations.oauth.microsoft_365_copilot import (
        Microsoft365CopilotDeviceAuthHandler,
    )

    published = _TrackedStream(events=[])
    lease = MagicMock()
    lease.credentials = OAuth2Credentials(
        provider="microsoft_365_copilot",
        id="cred-microsoft",
        access_token=SecretStr("graph-token"),
        refresh_token=SecretStr("refresh-token"),
        scopes=Microsoft365CopilotDeviceAuthHandler.CHAT_SCOPES,
    )
    lease.release = AsyncMock()
    manager = MagicMock()
    manager.acquire_lease = AsyncMock(return_value=lease)
    microsoft_stream = MagicMock(return_value=MagicMock())
    baseline_stream = MagicMock()
    sdk_stream = MagicMock()

    with (
        patch(
            "backend.copilot.model.get_chat_session",
            new=AsyncMock(return_value=_microsoft_365_copilot_session()),
        ),
        patch(
            "backend.copilot.executor.processor.IntegrationCredentialsManager",
            return_value=manager,
        ),
        patch(
            "backend.copilot.executor.processor.stream_chat_completion_microsoft_365",
            microsoft_stream,
        ),
        patch(
            "backend.copilot.executor.processor.stream_chat_completion_baseline",
            baseline_stream,
        ),
        patch(
            "backend.copilot.sdk.service.stream_chat_completion_sdk",
            sdk_stream,
        ),
        patch(
            "backend.copilot.executor.processor.wrap_stream_with_heartbeat",
            return_value=MagicMock(),
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.stream_and_publish",
            return_value=published,
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.publish_chunk",
            new=AsyncMock(),
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.mark_session_completed",
            new=AsyncMock(),
        ),
    ):
        await CoPilotProcessor()._execute_async(
            _microsoft_365_copilot_entry(),
            threading.Event(),
            MagicMock(),
            _make_log(),
        )

    manager.acquire_lease.assert_awaited_once_with("user-1", "cred-microsoft")
    lease.release.assert_awaited_once()
    microsoft_stream.assert_called_once()
    assert microsoft_stream.call_args.kwargs["credential_lease"] is lease
    baseline_stream.assert_not_called()
    sdk_stream.assert_not_called()


@pytest.mark.asyncio
async def test_codex_route_uses_claude_sdk_for_builder_and_releases_lease():
    published = _TrackedStream(events=[])
    lease = MagicMock()
    lease.credentials = SimpleNamespace(type="oauth2", id="cred-1")
    lease.release = AsyncMock()
    transport = MagicMock()
    transport.acquire_runtime_lease = AsyncMock(return_value=lease)
    baseline_stream = MagicMock()
    sdk_stream = MagicMock(return_value=MagicMock())

    with (
        patch(
            "backend.copilot.model.get_chat_session",
            new=AsyncMock(return_value=_codex_session(builder_graph_id="graph-1")),
        ),
        patch(
            "backend.integrations.codex.transport.get_codex_transport",
            return_value=transport,
        ),
        patch("backend.integrations.codex.credential_codec.bundle_from_credentials"),
        patch(
            "backend.copilot.executor.processor.stream_chat_completion_baseline",
            baseline_stream,
        ),
        patch(
            "backend.copilot.sdk.service.stream_chat_completion_sdk",
            sdk_stream,
        ),
        patch(
            "backend.copilot.executor.processor.wrap_stream_with_heartbeat",
            return_value=MagicMock(),
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.stream_and_publish",
            return_value=published,
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.mark_session_completed",
            new=AsyncMock(),
        ),
    ):
        await CoPilotProcessor()._execute_async(
            _codex_entry(),
            threading.Event(),
            MagicMock(),
            _make_log(),
        )

    transport.acquire_runtime_lease.assert_awaited_once_with(
        "user-1",
        "cred-1",
        lock_timeout_seconds=_CODEX_CREDENTIAL_ACQUIRE_TIMEOUT_SECONDS,
    )
    lease.release.assert_awaited_once()
    sdk_stream.assert_called_once()
    assert sdk_stream.call_args.kwargs["credential_lease"] is lease
    assert sdk_stream.call_args.kwargs["session"].session_id == "sess-codex"
    baseline_stream.assert_not_called()


async def _stop_a_codex_turn(
    *,
    on_aclose,
    release,
    extend_saved,
    complete,
    notify,
) -> tuple[MagicMock, AsyncMock, list[asyncio.Task]]:
    """Run a stopped Codex turn on the SDK engine, with the marker step's
    save, the credential release and the completion supplied by the test.
    Returns the engine mock, the completion mock and the notifier tasks."""
    lease = MagicMock()
    lease.credentials = SimpleNamespace(type="oauth2", id="cred-1")
    lease.release = AsyncMock(side_effect=release)
    transport = MagicMock()
    transport.acquire_runtime_lease = AsyncMock(return_value=lease)
    sdk_stream = MagicMock(return_value=MagicMock())
    spawned: list[asyncio.Task] = []
    spawn = turn_save.spawn_background_task

    def capture(coro, *, name: str) -> asyncio.Task:
        task = spawn(coro, name=name)
        spawned.append(task)
        return task

    class StoppedStream(_TrackedStream):
        async def aclose(self) -> None:
            await on_aclose(sdk_stream.call_args.kwargs["on_turn_saved"])
            await super().aclose()

    cancel = threading.Event()
    cancel.set()
    with (
        patch(
            "backend.copilot.model.get_chat_session",
            new=AsyncMock(return_value=_codex_session()),
        ),
        patch(
            "backend.integrations.codex.transport.get_codex_transport",
            return_value=transport,
        ),
        patch("backend.integrations.codex.credential_codec.bundle_from_credentials"),
        patch("backend.copilot.sdk.service.stream_chat_completion_sdk", sdk_stream),
        patch(
            "backend.copilot.executor.processor.wrap_stream_with_heartbeat",
            return_value=MagicMock(),
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.stream_and_publish",
            return_value=StoppedStream(events=[MagicMock()]),
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.mark_session_completed",
            new=AsyncMock(side_effect=complete),
        ) as mark,
        patch(
            "backend.copilot.executor.processor.stream_registry.publish_chunk",
            new=AsyncMock(),
        ),
        patch.object(stream_registry, "notify_stopped_turn_saved", new=notify),
        patch.object(stopped_reply_module, "extend_saved_session", new=extend_saved),
        patch.object(turn_save, "spawn_background_task", side_effect=capture),
    ):
        await CoPilotProcessor()._execute_async(
            _codex_entry(), cancel, MagicMock(), _make_log()
        )
        await asyncio.gather(*spawned)
    lease.release.assert_awaited_once()
    return sdk_stream, mark, spawned


@pytest.mark.asyncio
async def test_a_stopped_turns_refresh_goes_out_after_the_credential_checkpoint():
    """The refresh is a read hint. Sent first, a stalled publish could use up
    the held cancel's cleanup time and cost the Codex credential checkpoint."""
    order: list[str] = []

    async def save_during_the_turn(on_turn_saved) -> None:
        await on_turn_saved()

    async def checkpoint() -> None:
        order.append("checkpoint")

    async def notify(*_args) -> bool:
        order.append("refresh")
        return True

    sdk_stream, _, _ = await _stop_a_codex_turn(
        on_aclose=save_during_the_turn,
        release=checkpoint,
        extend_saved=AsyncMock(return_value=True),
        complete=AsyncMock(return_value=True),
        notify=AsyncMock(side_effect=notify),
    )

    sdk_stream.assert_called_once()
    assert order == ["checkpoint", "refresh"]


@pytest.mark.asyncio
async def test_a_stopped_turn_still_owed_its_marker_is_not_reported_saved():
    """The engine's save held the lock through the marker step, then commits
    during the credential release. While the marker is retried the completion
    must not say the turn is saved: the refresh after it waits for the marker."""
    order: list[str] = []
    lock_free = asyncio.Event()
    attempts = 0
    engine_saved: list = []

    async def keep_saver(on_turn_saved) -> None:
        engine_saved.append(on_turn_saved)

    async def extend_saved(_session_id, _extend) -> bool:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            # The engine's save still holds the chat's lock.
            return False
        await lock_free.wait()
        order.append("marker")
        return True

    async def save() -> None:
        order.append("saved")

    async def checkpoint() -> None:
        await write_then_notify(save(), engine_saved[0])

    async def complete(*_args, **_kwargs) -> bool:
        order.append("completed")
        lock_free.set()
        return True

    async def notify(*_args) -> bool:
        order.append("refresh")
        return True

    refresh = AsyncMock(side_effect=notify)
    _, mark, spawned = await _stop_a_codex_turn(
        on_aclose=keep_saver,
        release=checkpoint,
        extend_saved=extend_saved,
        complete=complete,
        notify=refresh,
    )

    assert len(spawned) == 1 and spawned[0].done()
    mark.assert_awaited_once()
    assert mark.await_args.kwargs["turn_saved"] is False
    refresh.assert_awaited()
    assert order[:2] == ["saved", "completed"]
    assert order.index("marker") < order.index("refresh")


@pytest.mark.asyncio
async def test_a_stopped_turn_whose_marker_never_lands_sends_no_refresh():
    """The marker retry can miss the chat's lock again. A refresh would tell an
    idle tab the stopped turn is saved, and it would stop reading on a reply
    that ends unmarked. Its timed reads still pick up whatever lands later."""
    engine_saved: list = []

    async def keep_saver(on_turn_saved) -> None:
        engine_saved.append(on_turn_saved)

    async def checkpoint() -> None:
        await write_then_notify(asyncio.sleep(0), engine_saved[0])

    refresh = AsyncMock(return_value=True)
    _, mark, spawned = await _stop_a_codex_turn(
        on_aclose=keep_saver,
        release=checkpoint,
        # The lock is never had, so no attempt adds the marker.
        extend_saved=AsyncMock(return_value=False),
        complete=AsyncMock(return_value=True),
        notify=refresh,
    )

    assert len(spawned) == 1 and spawned[0].done()
    assert mark.await_args.kwargs["turn_saved"] is False
    refresh.assert_not_awaited()


@pytest.mark.asyncio
async def test_codex_release_failure_does_not_fail_successful_turn():
    published = _TrackedStream(events=[])
    lease = MagicMock()
    lease.credentials = SimpleNamespace(type="oauth2", id="cred-1")
    lease.release = AsyncMock(side_effect=RuntimeError("Redis release failed"))
    transport = MagicMock()
    transport.acquire_runtime_lease = AsyncMock(return_value=lease)
    mark_completed = AsyncMock()

    with (
        patch(
            "backend.copilot.model.get_chat_session",
            new=AsyncMock(return_value=_codex_session()),
        ),
        patch(
            "backend.integrations.codex.transport.get_codex_transport",
            return_value=transport,
        ),
        patch("backend.integrations.codex.credential_codec.bundle_from_credentials"),
        patch(
            "backend.copilot.sdk.service.stream_chat_completion_sdk",
            return_value=MagicMock(),
        ),
        patch(
            "backend.copilot.executor.processor.wrap_stream_with_heartbeat",
            return_value=MagicMock(),
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.stream_and_publish",
            return_value=published,
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.mark_session_completed",
            mark_completed,
        ),
    ):
        await CoPilotProcessor()._execute_async(
            _codex_entry(),
            threading.Event(),
            MagicMock(),
            _make_log(),
        )

    lease.release.assert_awaited_once()
    mark_completed.assert_awaited_once_with(
        "sess-codex",
        error_message=None,
        error_code=None,
        turn_id="turn-codex",
        skip_error_publish=False,
        turn_origin="chat",
        turn_saved=False,
    )


@pytest.mark.asyncio
async def test_codex_checkpoint_failure_fails_closed_after_successful_turn():
    published = _TrackedStream(events=[])
    lease = MagicMock()
    lease.credentials = SimpleNamespace(type="oauth2", id="cred-1")
    lease.release = AsyncMock(
        side_effect=CodexCredentialIntegrityError("codex_credential_checkpoint_failed")
    )
    transport = MagicMock()
    transport.acquire_runtime_lease = AsyncMock(return_value=lease)
    mark_completed = AsyncMock()

    with (
        patch(
            "backend.copilot.model.get_chat_session",
            new=AsyncMock(return_value=_codex_session()),
        ),
        patch(
            "backend.integrations.codex.transport.get_codex_transport",
            return_value=transport,
        ),
        patch("backend.integrations.codex.credential_codec.bundle_from_credentials"),
        patch(
            "backend.copilot.sdk.service.stream_chat_completion_sdk",
            return_value=MagicMock(),
        ),
        patch(
            "backend.copilot.executor.processor.wrap_stream_with_heartbeat",
            return_value=MagicMock(),
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.stream_and_publish",
            return_value=published,
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.mark_session_completed",
            mark_completed,
        ),
    ):
        await CoPilotProcessor()._execute_async(
            _codex_entry(),
            threading.Event(),
            MagicMock(),
            _make_log(),
        )

    lease.release.assert_awaited_once()
    mark_completed.assert_awaited_once_with(
        "sess-codex",
        error_message="codex_credential_checkpoint_failed",
        error_code=None,
        turn_id="turn-codex",
        skip_error_publish=False,
        turn_origin="chat",
        turn_saved=False,
    )


@pytest.mark.asyncio
async def test_codex_queue_route_mismatch_fails_before_credential_acquire():
    transport = MagicMock()
    transport.acquire_runtime_lease = AsyncMock()
    mark_completed = AsyncMock()
    with (
        patch(
            "backend.copilot.model.get_chat_session",
            new=AsyncMock(return_value=_codex_session(credential_id="authoritative")),
        ),
        patch(
            "backend.integrations.codex.transport.get_codex_transport",
            return_value=transport,
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.mark_session_completed",
            mark_completed,
        ),
    ):
        with pytest.raises(RuntimeError, match="codex_session_route_mismatch"):
            await CoPilotProcessor()._execute_async(
                _codex_entry(credential_id="queued-stale"),
                threading.Event(),
                MagicMock(),
                _make_log(),
            )

    transport.acquire_runtime_lease.assert_not_awaited()
    mark_completed.assert_awaited_once_with(
        "sess-codex",
        error_message="codex_session_route_mismatch",
        error_code=None,
        turn_id="turn-codex",
        skip_error_publish=False,
        turn_origin="chat",
        turn_saved=False,
    )


@pytest.mark.asyncio
async def test_codex_entitlement_is_checked_before_credential_acquire():
    transport = MagicMock()
    transport.acquire_runtime_lease = AsyncMock()
    mark_completed = AsyncMock()
    gate = AsyncMock(side_effect=UserPaywalledError("Max plan required"))

    with (
        patch(
            "backend.copilot.model.get_chat_session",
            new=AsyncMock(return_value=_codex_session()),
        ),
        patch(
            "backend.integrations.codex.transport.get_codex_transport",
            return_value=transport,
        ),
        patch(
            "backend.integrations.codex.access.enforce_codex_access",
            new=gate,
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.mark_session_completed",
            mark_completed,
        ),
        pytest.raises(UserPaywalledError, match="Max plan required"),
    ):
        await CoPilotProcessor()._execute_async(
            _codex_entry(),
            threading.Event(),
            MagicMock(),
            _make_log(),
        )

    gate.assert_awaited_once_with("user-1")
    transport.acquire_runtime_lease.assert_not_awaited()
    mark_completed.assert_awaited_once_with(
        "sess-codex",
        error_message="Max plan required",
        error_code=None,
        turn_id="turn-codex",
        skip_error_publish=False,
        turn_origin="chat",
        turn_saved=False,
    )


@pytest.mark.asyncio
async def test_codex_busy_credential_fails_closed_without_platform_fallback():
    transport = MagicMock()
    transport.acquire_runtime_lease = AsyncMock(
        side_effect=CodexCredentialBusyError("codex_credential_busy")
    )
    mark_completed = AsyncMock()
    baseline_stream = MagicMock()
    sdk_stream = MagicMock()
    with (
        patch(
            "backend.copilot.model.get_chat_session",
            new=AsyncMock(return_value=_codex_session()),
        ),
        patch(
            "backend.integrations.codex.transport.get_codex_transport",
            return_value=transport,
        ),
        patch(
            "backend.copilot.executor.processor.stream_chat_completion_baseline",
            baseline_stream,
        ),
        patch(
            "backend.copilot.sdk.service.stream_chat_completion_sdk",
            sdk_stream,
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.mark_session_completed",
            mark_completed,
        ),
    ):
        with pytest.raises(RuntimeError, match="codex_credential_busy"):
            await CoPilotProcessor()._execute_async(
                _codex_entry(),
                threading.Event(),
                MagicMock(),
                _make_log(),
            )

    baseline_stream.assert_not_called()
    sdk_stream.assert_not_called()
    mark_completed.assert_awaited_once_with(
        "sess-codex",
        error_message="codex_credential_busy",
        error_code=None,
        turn_id="turn-codex",
        skip_error_publish=False,
        turn_origin="chat",
        turn_saved=False,
    )


@pytest.fixture
def exec_loop():
    """Long-lived asyncio loop on a daemon thread — mirrors the layout
    ``CoPilotProcessor`` sets up (``execution_loop`` + ``execution_thread``)
    so ``sync_fail_close_session`` has a real cross-thread loop to submit
    into via ``run_coroutine_threadsafe``."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        yield loop
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        loop.close()


class TestSyncFailCloseSession:
    """``sync_fail_close_session`` is the last-line-of-defense invoked from
    ``CoPilotProcessor.execute``'s ``finally``. It must call
    ``mark_session_completed`` via the processor's long-lived
    ``execution_loop`` (cross-thread submit) and must swallow Redis
    failures so a transient outage doesn't propagate out of the finally."""

    @pytest.mark.parametrize(
        "failure", ["deadline", "cancel", "work", "cleanup", "slow-cleanup"]
    )
    def test_background_deadline_is_acknowledged_but_execution_errors_are_rejected(
        self, exec_loop, failure: str
    ) -> None:
        from backend.copilot.executor.manager import CoPilotExecutor

        proc = CoPilotProcessor()
        proc.execution_loop = exec_loop
        entry = _make_entry().model_copy(
            update={
                "message_metadata": {"background_task_id": "background-task"},
                "envelope": TurnEnvelope(
                    tree_id="tree",
                    depth=1,
                    deadline_at=datetime.now(UTC) + timedelta(seconds=5),
                ),
            }
        )
        cluster_lock = MagicMock()
        polled_at = [time.monotonic()]

        def refresh() -> None:
            # Each 1 s poll of a running turn refreshes its lock, and a turn on
            # a slow runner can outlast a poll. A refresh within half a poll of
            # the last one means the worker polled a turn that had already failed.
            now = time.monotonic()
            if now - polled_at[-1] < 0.5:  # pragma: no cover
                raise AssertionError(
                    "The worker polled a completed deadline error instead of exiting"
                )
            if len(polled_at) > 20:  # pragma: no cover
                raise AssertionError("The turn never ended")
            polled_at.append(now)

        cluster_lock.refresh.side_effect = refresh
        mark_completed = AsyncMock()
        finish_background = AsyncMock()
        error = TimeoutError(f"{failure} request timed out")
        cancel = threading.Event()

        async def work(*_args, **_kwargs):
            if failure == "work":
                raise error
            if failure == "cancel":
                cancel.set()
                raise asyncio.CancelledError
            await asyncio.sleep(0.3)
            pytest.fail("The background deadline did not stop the turn")

        async def close_browser_daemon(*_args):
            if failure == "slow-cleanup":
                # Outlasts the worker's 1 s wait, so it polls the running turn.
                await asyncio.sleep(1.2)
            if failure in ("cleanup", "slow-cleanup"):
                raise error
            return False

        with (
            patch(
                "backend.copilot.executor.processor.claim_background_execution",
                AsyncMock(return_value=True),
            ),
            patch(
                "backend.copilot.executor.processor.background_timeout",
                return_value=0.025,
            ),
            patch("backend.copilot.model.get_chat_session", work),
            patch(
                "backend.copilot.executor.processor.stream_registry.publish_chunk",
                AsyncMock(),
            ),
            patch(
                "backend.copilot.executor.processor.finish_background_execution",
                finish_background,
            ),
            patch(
                "backend.copilot.executor.processor.close_browser_daemon",
                close_browser_daemon,
            ),
            patch(
                "backend.copilot.executor.processor.stream_registry.mark_session_completed",
                mark_completed,
            ),
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool,
        ):
            future = pool.submit(proc.execute, entry, cancel, cluster_lock)
            exception = future.exception(timeout=30)

        if failure in ("deadline", "cancel"):
            assert exception is None
        else:
            assert isinstance(exception, TimeoutError)
            assert str(exception) == str(error)
        reason = str(error) if failure == "work" else BACKGROUND_TIMEOUT_MESSAGE
        if failure == "cancel":
            reason = "Operation cancelled"
        finish_background.assert_awaited_once_with(entry, reason)
        assert mark_completed.await_args_list[0].kwargs["error_message"] == reason
        assert mark_completed.await_args_list[0].kwargs["turn_id"] == entry.turn_id

        manager = CoPilotExecutor()
        manager._executor = MagicMock()
        manager._executor.submit.return_value = future
        cluster_lock.try_acquire.return_value = manager.executor_id
        channel = MagicMock()
        channel.connection.add_callback_threadsafe.side_effect = lambda callback: (
            callback()
        )
        with (
            patch(
                "backend.copilot.executor.manager.ClusterLock",
                return_value=cluster_lock,
            ),
            patch(
                "backend.copilot.executor.manager.redis.get_redis",
                return_value=MagicMock(exists=MagicMock(return_value=0)),
            ),
            # The done-callback's registry bookkeeping without its Redis-backed
            # engine switch: a turn left registered would defer later wakes.
            patch(
                "backend.copilot.executor.manager._dispatch_after_turn",
                new=lambda _session_id, turn_id, _error: after_turn.turn_finished(
                    turn_id
                ),
            ),
        ):
            manager._handle_run_message(
                channel,
                MagicMock(delivery_tag=42),
                MagicMock(),
                entry.model_dump_json().encode(),
            )
        if failure in ("deadline", "cancel"):
            channel.basic_ack.assert_called_once_with(42)
            channel.basic_nack.assert_not_called()
        else:
            channel.basic_nack.assert_called_once_with(42, requeue=False)
            channel.basic_ack.assert_not_called()
        cluster_lock.release.assert_called_once()
        assert manager.active_tasks == {}

    def test_invokes_mark_session_completed_with_shutdown_message(
        self, exec_loop
    ) -> None:
        mock_mark = AsyncMock()
        with patch(
            "backend.copilot.executor.processor.stream_registry.mark_session_completed",
            new=mock_mark,
        ):
            sync_fail_close_session(
                "sess-1", "turn-1", _make_log(), exec_loop, "scheduled"
            )

        mock_mark.assert_awaited_once()
        assert mock_mark.await_args is not None
        assert mock_mark.await_args.args[0] == "sess-1"
        assert "shut down" in mock_mark.await_args.kwargs["error_message"].lower()
        assert mock_mark.await_args.kwargs["turn_id"] == "turn-1"
        # A turn nobody sent stays off the phone when the worker shuts down.
        assert mock_mark.await_args.kwargs["turn_origin"] == "scheduled"

    def test_swallows_redis_error(self, exec_loop) -> None:
        # Raising from the mock ensures the helper catches the exception
        # instead of propagating it back into execute()'s finally block.
        mock_mark = AsyncMock(side_effect=RuntimeError("redis down"))
        with patch(
            "backend.copilot.executor.processor.stream_registry.mark_session_completed",
            new=mock_mark,
        ):
            sync_fail_close_session(
                "sess-2", "turn-2", _make_log(), exec_loop
            )  # must not raise

        mock_mark.assert_awaited_once()

    def test_closed_execution_loop_skipped_cleanly(self) -> None:
        """If cleanup_worker has already stopped the execution_loop by the
        time the safety net fires, ``run_coroutine_threadsafe`` raises
        RuntimeError. Expected behavior: log + return without propagating."""
        dead_loop = asyncio.new_event_loop()
        dead_loop.close()

        mock_mark = AsyncMock()
        with patch(
            "backend.copilot.executor.processor.stream_registry.mark_session_completed",
            new=mock_mark,
        ):
            # Must not raise even though the loop is closed
            sync_fail_close_session(
                "sess-closed-loop", "turn-3", _make_log(), dead_loop
            )

        # mark_session_completed was never scheduled because the loop was dead
        mock_mark.assert_not_awaited()

    def test_bounded_timeout_when_redis_hangs(self, exec_loop) -> None:
        """Scenario D: Redis unreachable — the inner ``asyncio.wait_for``
        must fire and the helper must return without blocking the worker.

        Simulates a wedged Redis by sleeping past the 10s fail-close budget.
        The helper must return within the configured grace (+ a small
        scheduler margin) and must not re-raise.
        """
        import time as _time

        from backend.copilot.executor.processor import _FAIL_CLOSE_REDIS_TIMEOUT

        async def _hang(*_args, **_kwargs):
            await asyncio.sleep(_FAIL_CLOSE_REDIS_TIMEOUT + 5)

        with patch(
            "backend.copilot.executor.processor.stream_registry.mark_session_completed",
            new=_hang,
        ):
            start = _time.monotonic()
            sync_fail_close_session(
                "sess-hang", "turn-4", _make_log(), exec_loop
            )  # must not raise
            elapsed = _time.monotonic() - start

        # wait_for fires at _FAIL_CLOSE_REDIS_TIMEOUT; outer future.result
        # has +2s slack. If the timeout is missing/broken the helper would
        # block the full sleep duration (~15s).
        assert elapsed < _FAIL_CLOSE_REDIS_TIMEOUT + 4.0, (
            f"sync_fail_close_session hung for {elapsed:.1f}s — bounded "
            f"timeout did not fire"
        )


# ---------------------------------------------------------------------------
# End-to-end execute() safety-net coverage — the PR's core invariant
# ---------------------------------------------------------------------------


class TestExecuteSafetyNet:
    """``CoPilotProcessor.execute`` must always invoke
    ``sync_fail_close_session`` in its ``finally`` so a session never stays
    ``status=running`` in Redis.

    Validates the four deploy-time scenarios the PR targets:

    * A — SIGTERM mid-turn: ``cancel`` event fires, ``_execute`` returns,
      safety net still runs.
    * B — happy path: normal completion, safety net runs (cheap CAS no-op).
    * C — zombie Redis state: the async ``mark_session_completed`` in
      ``_execute_async`` blows up, but the outer safety net marks the
      session failed anyway.
    * D — covered by ``TestSyncFailCloseSession::test_bounded_timeout…``.
    """

    def _attach_exec_loop(self, proc: CoPilotProcessor, loop) -> None:
        """``execute`` dispatches the safety net onto ``self.execution_loop``.
        Tests don't call ``on_executor_start`` (which spawns the real
        per-worker loop), so wire the shared fixture loop in directly."""
        proc.execution_loop = loop

    def _run_execute_in_thread(self, proc: CoPilotProcessor, cancel: threading.Event):
        """``CoPilotProcessor.execute`` expects to be called from a pool
        worker thread that has *no* running event loop, so we always run
        it off the main thread to preserve that invariant. Returns the
        future so callers can inspect both result and exception paths."""
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        try:
            fut = pool.submit(proc.execute, _make_entry(), cancel, MagicMock())
            # Block until execute() returns (or raises) so the safety net
            # has run by the time we inspect mocks.
            try:
                fut.result(timeout=30)
            except BaseException:
                pass
            return fut
        finally:
            pool.shutdown(wait=True)

    def test_happy_path_invokes_safety_net(self, exec_loop) -> None:
        """Scenario B: normal completion still runs the sync safety net.
        Proves the ``finally`` always fires, even when nothing went wrong —
        ``mark_session_completed``'s atomic CAS makes this a cheap no-op
        in production."""
        mock_mark = AsyncMock()
        proc = CoPilotProcessor()
        self._attach_exec_loop(proc, exec_loop)
        with (
            patch.object(proc, "_execute"),
            patch(
                "backend.copilot.executor.processor.stream_registry.mark_session_completed",
                new=mock_mark,
            ),
        ):
            self._run_execute_in_thread(proc, threading.Event())

        mock_mark.assert_awaited_once()
        assert mock_mark.await_args is not None
        assert mock_mark.await_args.args[0] == "sess-1"

    def test_sigterm_mid_turn_invokes_safety_net(self, exec_loop) -> None:
        """Scenario A: worker raises (simulating future.cancel + grace
        timeout escaping ``_execute``); ``execute`` must still reach the
        safety net in its ``finally`` and mark the session failed."""
        mock_mark = AsyncMock()
        proc = CoPilotProcessor()
        self._attach_exec_loop(proc, exec_loop)
        with (
            patch.object(
                proc,
                "_execute",
                side_effect=concurrent.futures.TimeoutError("grace expired"),
            ),
            patch(
                "backend.copilot.executor.processor.stream_registry.mark_session_completed",
                new=mock_mark,
            ),
        ):
            self._run_execute_in_thread(proc, threading.Event())

        mock_mark.assert_awaited_once()

    def test_zombie_redis_async_path_still_marks_session_failed(
        self, exec_loop
    ) -> None:
        """Scenario C: ``_execute_async``'s own ``mark_session_completed``
        call is broken (simulating the exact async-Redis hiccup that caused
        the original zombie sessions). The outer ``sync_fail_close_session``
        runs on the processor's long-lived ``execution_loop`` and succeeds
        where the async path failed."""
        call_log: list[str] = []

        async def _ok(*args, **kwargs):
            call_log.append("sync-ok")

        def _broken_execute(entry, cancel, cluster_lock, log):
            # Simulate the async path raising because its Redis client is
            # wedged (the pre-fix zombie-session scenario).
            raise RuntimeError("async Redis client broken")

        proc = CoPilotProcessor()
        self._attach_exec_loop(proc, exec_loop)
        with (
            patch.object(proc, "_execute", side_effect=_broken_execute),
            patch(
                "backend.copilot.executor.processor.stream_registry.mark_session_completed",
                new=_ok,
            ),
        ):
            self._run_execute_in_thread(proc, threading.Event())

        # The sync safety net must have fired despite the async path
        # blowing up — this is the core guarantee of the PR.
        assert call_log == [
            "sync-ok"
        ], f"expected sync_fail_close_session to run once, got {call_log!r}"

    def test_cancel_waits_for_async_task_to_finish(self, exec_loop) -> None:
        """A cancel request must not let ``_execute`` return while the
        underlying asyncio task is still cleaning up. Returning early would
        make the manager release the session lock while late stream writes
        are still possible."""
        proc = CoPilotProcessor()
        self._attach_exec_loop(proc, exec_loop)

        started = threading.Event()
        cancel_seen = threading.Event()
        release_cleanup = threading.Event()
        finished = threading.Event()

        async def _stubborn_cancel(*_args, **_kwargs):
            started.set()
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                cancel_seen.set()
                while not release_cleanup.is_set():
                    await asyncio.sleep(0.01)
            finally:
                finished.set()

        proc._execute_async = _stubborn_cancel  # type: ignore[method-assign]

        cancel = threading.Event()
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        try:
            fut = pool.submit(
                proc._execute,
                _make_entry(),
                cancel,
                MagicMock(),
                _make_log(),
            )
            assert started.wait(timeout=5)

            cancel.set()
            assert cancel_seen.wait(timeout=5)
            assert not fut.done()

            release_cleanup.set()
            fut.result(timeout=5)
            assert finished.is_set()
        finally:
            pool.shutdown(wait=True)

    def test_cancel_wait_has_bounded_escape_hatch(self, exec_loop) -> None:
        """A wedged async cleanup must not keep the worker refreshing the
        session lock forever; after the grace window, ``_execute`` returns
        so ``execute`` can run the sync fail-close safety net."""
        proc = CoPilotProcessor()
        self._attach_exec_loop(proc, exec_loop)

        started = threading.Event()
        cancel_seen = threading.Event()
        release_cleanup = threading.Event()
        finished = threading.Event()

        async def _wedged_cancel(*_args, **_kwargs):
            started.set()
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                cancel_seen.set()
                while not release_cleanup.is_set():
                    try:
                        await asyncio.sleep(0.01)
                    except asyncio.CancelledError:
                        pass
            finally:
                finished.set()

        proc._execute_async = _wedged_cancel  # type: ignore[method-assign]

        cancel = threading.Event()
        cluster_lock = MagicMock()
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        try:
            with patch(
                "backend.copilot.executor.processor._CANCEL_GRACE_SECONDS",
                0.05,
            ):
                fut = pool.submit(
                    proc._execute,
                    _make_entry(),
                    cancel,
                    cluster_lock,
                    _make_log(),
                )
                assert started.wait(timeout=5)

                cancel.set()
                assert cancel_seen.wait(timeout=5)
                fut.result(timeout=5)

            assert not finished.is_set()
            assert cluster_lock.refresh.call_count < 10

            release_cleanup.set()
            assert finished.wait(timeout=5)
        finally:
            pool.shutdown(wait=True)


class TestLocalPCPinsSdk:
    """Only the SDK engine is bound to the user's machine. A Local PC chat
    must never run on the baseline engine, whose tools use a cloud sandbox."""

    @pytest.mark.parametrize(
        ("kind", "use_sdk", "thinking_available", "expected"),
        [
            ("local", False, True, True),
            ("local", True, True, True),
            # No SDK transport: stays on baseline, which refuses the turn.
            ("local", False, False, False),
            ("cloud", False, True, False),
        ],
    )
    def test_a_local_pc_chat_runs_on_the_sdk_engine(
        self, kind: str, use_sdk: bool, thinking_available: bool, expected: bool
    ):
        from backend.copilot.executor.processor import _pin_local_pc_to_sdk

        session = MagicMock()
        session.metadata.execution_target.kind = kind

        assert (
            _pin_local_pc_to_sdk(
                session, use_sdk, thinking_available=thinking_available
            )
            is expected
        )


class TestBuildingModeForcesSdk:
    """Engine pinning: a session whose history shows building mode must run
    on the SDK engine even when the request asked for Fast."""

    @pytest.mark.asyncio
    async def test_forces_sdk_when_history_shows_building_mode(self):
        from backend.copilot.executor.processor import _building_mode_forces_sdk

        session = MagicMock()
        with (
            patch(
                "backend.copilot.model.get_chat_session",
                new=AsyncMock(return_value=session),
            ),
            patch(
                "backend.copilot.tools.helpers.session_entered_building_mode",
                return_value=True,
            ),
        ):
            assert await _building_mode_forces_sdk("sess-1") is True

    @pytest.mark.asyncio
    async def test_no_force_without_building_history(self):
        from backend.copilot.executor.processor import _building_mode_forces_sdk

        session = MagicMock()
        with (
            patch(
                "backend.copilot.model.get_chat_session",
                new=AsyncMock(return_value=session),
            ),
            patch(
                "backend.copilot.tools.helpers.session_entered_building_mode",
                return_value=False,
            ),
        ):
            assert await _building_mode_forces_sdk("sess-1") is False

    @pytest.mark.asyncio
    async def test_missing_session_does_not_force(self):
        from backend.copilot.executor.processor import _building_mode_forces_sdk

        with patch(
            "backend.copilot.model.get_chat_session",
            new=AsyncMock(return_value=None),
        ):
            assert await _building_mode_forces_sdk("sess-1") is False

    @pytest.mark.asyncio
    async def test_real_session_with_enter_call_forces_sdk(self):
        """End-to-end through the real helper: a real ChatSession whose
        history carries the enter_agent_building_mode call pins the engine."""
        from backend.copilot.executor.processor import _building_mode_forces_sdk
        from backend.copilot.model import ChatMessage, ChatSession

        session = ChatSession.new(user_id="user-1", dry_run=False)
        session.messages = [
            ChatMessage(
                role="assistant",
                content="",
                tool_calls=[{"function": {"name": "enter_agent_building_mode"}}],
            )
        ]
        with patch(
            "backend.copilot.model.get_chat_session",
            new=AsyncMock(return_value=session),
        ):
            assert await _building_mode_forces_sdk(session.session_id) is True


def test_a_chat_platform_session_promotes_its_envelope_to_tainted():
    """A chat-platform prompt is authored off-platform by someone who need not
    be the account owner, so the turn's envelope must carry taint. This is the
    taint bit's only producer today and nothing asserted it.
    """
    from backend.copilot.executor.processor import taint_for_source_platform
    from backend.copilot.tree import root_envelope

    clean = root_envelope("turn-1")
    assert clean.tainted is False

    web = MagicMock()
    web.metadata.source_platform = None
    assert taint_for_source_platform(clean, web) is clean

    slack = MagicMock()
    slack.metadata.source_platform = "slack"
    promoted = taint_for_source_platform(clean, slack)
    assert promoted.tainted is True
    assert promoted.tree_id == clean.tree_id

    # No envelope (a legacy queue entry) stays None rather than inventing one.
    assert taint_for_source_platform(None, slack) is None


class TestExecuteAsyncLoadTestAccounts:
    """A load-test account's turn runs on the engine its address names
    (``backend/copilot/load_test.py``); every other account's turn keeps its
    usual engine, on the same preview at the same time."""

    @staticmethod
    async def _engines_run(
        load_test: str | None,
        model_url: str = "http://scripted-model:4010/api/v1",
    ) -> dict:
        calls: dict = {}

        def engine(name: str):
            def stream(**kwargs):
                calls[name] = kwargs
                return MagicMock()

            return stream

        config = MagicMock(
            test_mode=False,
            load_test_email_domain="previews.agpt.co",
            load_test_model_url=model_url,
        )
        with (
            patch("backend.copilot.executor.processor.ChatConfig", return_value=config),
            patch(
                "backend.copilot.executor.processor.load_test_engine",
                AsyncMock(return_value=load_test),
            ),
            patch(
                "backend.copilot.executor.processor.resolve_use_sdk",
                MagicMock(return_value=True),
            ),
            patch(
                "backend.copilot.executor.processor.stream_chat_completion_dummy",
                side_effect=engine("dummy"),
            ),
            patch(
                "backend.copilot.executor.processor.sdk_service.stream_chat_completion_sdk",
                side_effect=engine("sdk"),
            ),
            patch(
                "backend.copilot.executor.processor.stream_chat_completion_baseline",
                side_effect=engine("baseline"),
            ),
            patch(
                "backend.copilot.executor.processor.stream_registry.stream_and_publish",
                return_value=_TrackedStream(events=[]),
            ),
            patch(
                "backend.copilot.executor.processor.stream_registry.mark_session_completed",
                new=AsyncMock(),
            ),
            patch(
                "backend.copilot.model.get_chat_session",
                new=AsyncMock(return_value=ChatSession.new("user-1", dry_run=False)),
            ),
        ):
            await asyncio.create_task(
                CoPilotProcessor()._execute_async(
                    _make_entry(), threading.Event(), MagicMock(), _make_log()
                )
            )
        return calls

    @pytest.mark.asyncio
    async def test_a_dummy_account_runs_on_the_dummy_engine(self) -> None:
        calls = await self._engines_run("dummy")

        assert list(calls) == ["dummy"]

    @pytest.mark.asyncio
    async def test_a_scripted_account_runs_the_sdk_engine_on_the_scripted_model(
        self,
    ) -> None:
        calls = await self._engines_run("scripted")

        assert list(calls) == ["sdk"]
        assert calls["sdk"]["stand_in_model_url"] == "http://scripted-model:4010/api/v1"

    @pytest.mark.asyncio
    async def test_any_other_account_keeps_its_usual_engine(self) -> None:
        calls = await self._engines_run(None)

        assert list(calls) == ["sdk"]
        assert "stand_in_model_url" not in calls["sdk"]

    @pytest.mark.asyncio
    async def test_a_scripted_account_never_falls_through_to_a_real_model(
        self,
    ) -> None:
        with (
            patch.object(TurnTrace, "load_test_account", autospec=True) as tagged,
            pytest.raises(RuntimeError, match="load_test_model_url_unset"),
        ):
            await self._engines_run("scripted", model_url="")

        # Tagged before the check fails it.
        assert [call.args[1] for call in tagged.call_args_list] == ["scripted"]

    @pytest.mark.asyncio
    async def test_a_banned_load_test_accounts_turn_is_still_tagged(self) -> None:
        with (
            patch(
                "backend.copilot.executor.processor.account_refusal",
                new=AsyncMock(return_value="banned"),
            ),
            patch.object(TurnTrace, "load_test_account", autospec=True) as tagged,
        ):
            calls = await self._engines_run("dummy")

        assert calls == {}
        assert [call.args[1] for call in tagged.call_args_list] == ["dummy"]
