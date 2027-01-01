"""Unit tests for token_tracking.persist_and_record_usage.

Covers both the baseline (prompt+completion only) and SDK (with cache breakdown)
calling conventions, session persistence, and rate-limit recording.
"""

import asyncio
from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest

from backend.integrations.credential_scope import TeamExpertActor, acting_as

from . import rate_limit, token_tracking
from .model import ChatSession, Usage
from .token_tracking import drain_pending_cost_logs, persist_and_record_usage

# The cap on a wait a test expects to finish: only there to stop a hung test.
_HANG_SECONDS = 10


def _make_session() -> ChatSession:
    """Return a minimal in-memory ChatSession for testing."""
    return ChatSession(
        session_id="sess-test",
        user_id="user-test",
        title=None,
        messages=[],
        usage=[],
        started_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
    )


# ---------------------------------------------------------------------------
# Return value / total_tokens semantics
# ---------------------------------------------------------------------------


class TestTotalTokens:
    @pytest.mark.asyncio
    async def test_returns_prompt_plus_completion(self):
        """total_tokens = prompt + completion (cache excluded from total)."""
        with patch(
            "backend.copilot.token_tracking.record_cost_usage",
            new_callable=AsyncMock,
        ):
            total = await persist_and_record_usage(
                session=None,
                user_id=None,
                prompt_tokens=300,
                completion_tokens=200,
            )
        assert total == 500

    @pytest.mark.asyncio
    async def test_returns_zero_when_no_tokens(self):
        """Returns 0 early when both prompt and completion are zero."""
        total = await persist_and_record_usage(
            session=None,
            user_id=None,
            prompt_tokens=0,
            completion_tokens=0,
        )
        assert total == 0

    @pytest.mark.asyncio
    async def test_cache_tokens_excluded_from_total(self):
        """Cache tokens are stored separately and not added to total_tokens."""
        with patch(
            "backend.copilot.token_tracking.record_cost_usage",
            new_callable=AsyncMock,
        ):
            total = await persist_and_record_usage(
                session=None,
                user_id=None,
                prompt_tokens=100,
                completion_tokens=50,
                cache_read_tokens=5000,
                cache_creation_tokens=200,
            )
        # total = prompt + completion only (5000 + 200 cache excluded)
        assert total == 150

    @pytest.mark.asyncio
    async def test_baseline_path_no_cache(self):
        """Baseline (OpenRouter) path passes no cache tokens; total = prompt + completion."""
        with patch(
            "backend.copilot.token_tracking.record_cost_usage",
            new_callable=AsyncMock,
        ):
            total = await persist_and_record_usage(
                session=None,
                user_id="u1",
                prompt_tokens=1000,
                completion_tokens=400,
                log_prefix="[Baseline]",
            )
        assert total == 1400

    @pytest.mark.asyncio
    async def test_sdk_path_with_cache(self):
        """SDK (Anthropic) path passes cache tokens; total still = prompt + completion."""
        with patch(
            "backend.copilot.token_tracking.record_cost_usage",
            new_callable=AsyncMock,
        ):
            total = await persist_and_record_usage(
                session=None,
                user_id="u2",
                prompt_tokens=200,
                completion_tokens=100,
                cache_read_tokens=8000,
                cache_creation_tokens=400,
                log_prefix="[SDK]",
                cost_usd=0.0015,
            )
        assert total == 300


# ---------------------------------------------------------------------------
# Session persistence
# ---------------------------------------------------------------------------


class TestSessionPersistence:
    @pytest.mark.asyncio
    async def test_appends_usage_to_session(self):
        session = _make_session()
        with patch(
            "backend.copilot.token_tracking.record_cost_usage",
            new_callable=AsyncMock,
        ):
            await persist_and_record_usage(
                session=session,
                user_id=None,
                prompt_tokens=100,
                completion_tokens=50,
            )
        assert len(session.usage) == 1
        usage: Usage = session.usage[0]
        assert usage.prompt_tokens == 100
        assert usage.completion_tokens == 50
        assert usage.total_tokens == 150
        assert usage.cache_read_tokens == 0
        assert usage.cache_creation_tokens == 0

    @pytest.mark.asyncio
    async def test_appends_cache_breakdown_to_session(self):
        session = _make_session()
        with patch(
            "backend.copilot.token_tracking.record_cost_usage",
            new_callable=AsyncMock,
        ):
            await persist_and_record_usage(
                session=session,
                user_id=None,
                prompt_tokens=200,
                completion_tokens=80,
                cache_read_tokens=3000,
                cache_creation_tokens=500,
            )
        usage: Usage = session.usage[0]
        assert usage.cache_read_tokens == 3000
        assert usage.cache_creation_tokens == 500

    @pytest.mark.asyncio
    async def test_multiple_turns_append_multiple_records(self):
        session = _make_session()
        with patch(
            "backend.copilot.token_tracking.record_cost_usage",
            new_callable=AsyncMock,
        ):
            await persist_and_record_usage(
                session=session, user_id=None, prompt_tokens=100, completion_tokens=50
            )
            await persist_and_record_usage(
                session=session, user_id=None, prompt_tokens=200, completion_tokens=70
            )
        assert len(session.usage) == 2

    @pytest.mark.asyncio
    async def test_none_session_does_not_raise(self):
        """When session is None (e.g. error path), no exception should be raised."""
        with patch(
            "backend.copilot.token_tracking.record_cost_usage",
            new_callable=AsyncMock,
        ):
            total = await persist_and_record_usage(
                session=None,
                user_id=None,
                prompt_tokens=100,
                completion_tokens=50,
            )
        assert total == 150

    @pytest.mark.asyncio
    async def test_no_append_when_zero_tokens(self):
        """When tokens are zero, function returns early — session unchanged."""
        session = _make_session()
        total = await persist_and_record_usage(
            session=session,
            user_id=None,
            prompt_tokens=0,
            completion_tokens=0,
        )
        assert total == 0
        assert len(session.usage) == 0


# ---------------------------------------------------------------------------
# Rate-limit recording
# ---------------------------------------------------------------------------


class TestRateLimitRecording:
    @pytest.mark.asyncio
    async def test_calls_record_cost_usage_when_cost_and_user_id_present(self):
        """Rate-limit counter is charged with the real provider cost (microdollars)."""
        mock_record = AsyncMock()
        with patch(
            "backend.copilot.token_tracking.record_cost_usage",
            new=mock_record,
        ):
            await persist_and_record_usage(
                session=None,
                user_id="user-abc",
                prompt_tokens=100,
                completion_tokens=50,
                cache_read_tokens=1000,
                cache_creation_tokens=200,
                cost_usd=0.0123,
            )
        mock_record.assert_awaited_once_with(
            user_id="user-abc",
            cost_microdollars=12_300,
            skip_daily=False,
        )

    @pytest.mark.asyncio
    async def test_skip_daily_flag_propagates_to_record_cost_usage(self):
        """Dream pass passes ``skip_daily=True`` so background spend doesn't
        eat the user's interactive daily cap. Threading must reach
        ``record_cost_usage`` unchanged."""
        mock_record = AsyncMock()
        with patch(
            "backend.copilot.token_tracking.record_cost_usage",
            new=mock_record,
        ):
            await persist_and_record_usage(
                session=None,
                user_id="user-abc",
                prompt_tokens=100,
                completion_tokens=50,
                cost_usd=0.0123,
                skip_daily=True,
            )
        mock_record.assert_awaited_once_with(
            user_id="user-abc",
            cost_microdollars=12_300,
            skip_daily=True,
        )

    @pytest.mark.asyncio
    async def test_skips_record_when_cost_is_missing(self):
        """Without a provider cost we have no authoritative figure to charge."""
        mock_record = AsyncMock()
        with patch(
            "backend.copilot.token_tracking.record_cost_usage",
            new=mock_record,
        ):
            await persist_and_record_usage(
                session=None,
                user_id="user-abc",
                prompt_tokens=100,
                completion_tokens=50,
            )
        mock_record.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_skips_record_when_user_id_is_none(self):
        """Anonymous sessions should not create Redis keys."""
        mock_record = AsyncMock()
        with patch(
            "backend.copilot.token_tracking.record_cost_usage",
            new=mock_record,
        ):
            await persist_and_record_usage(
                session=None,
                user_id=None,
                prompt_tokens=100,
                completion_tokens=50,
                cost_usd=0.001,
            )
        mock_record.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_record_usage_bubbles_unexpected_error(self):
        """Unexpected errors from record_cost_usage must propagate.

        record_cost_usage() owns its own (RedisError, ConnectionError, OSError)
        fail-open handling. Anything else is a real accounting bug and
        should not be silently swallowed at this layer.
        """
        mock_record = AsyncMock(side_effect=RuntimeError("boom"))
        with patch(
            "backend.copilot.token_tracking.record_cost_usage",
            new=mock_record,
        ):
            with pytest.raises(RuntimeError, match="boom"):
                await persist_and_record_usage(
                    session=None,
                    user_id="user-xyz",
                    prompt_tokens=100,
                    completion_tokens=50,
                    cost_usd=0.002,
                )

    @pytest.mark.asyncio
    async def test_skips_record_when_zero_tokens_and_no_cost(self):
        """Returns 0 before calling record_cost_usage when there is nothing to record."""
        mock_record = AsyncMock()
        with patch(
            "backend.copilot.token_tracking.record_cost_usage",
            new=mock_record,
        ):
            await persist_and_record_usage(
                session=None,
                user_id="user-abc",
                prompt_tokens=0,
                completion_tokens=0,
            )
        mock_record.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_platform_paid_spend_is_logged_without_touching_the_plan(
        self, monkeypatch
    ):
        """Spend the platform pays for still lands in the cost log, but charges
        neither the user's plan windows, nor their credits, nor a turn tree."""
        from backend.copilot import token_tracking
        from backend.copilot.context import set_execution_context
        from backend.copilot.tree import TurnEnvelope

        record_cost = AsyncMock()
        record_credits = AsyncMock(return_value=False)
        charge_tree = AsyncMock()
        logged: list = []
        monkeypatch.setattr(token_tracking, "record_cost_usage", record_cost)
        monkeypatch.setattr(token_tracking, "record_credit_billed_cost", record_credits)
        monkeypatch.setattr(token_tracking, "charge_turn", charge_tree)
        monkeypatch.setattr(token_tracking, "_schedule_cost_log", logged.append)

        set_execution_context(
            "user-abc", None, envelope=TurnEnvelope(tree_id="tree-1", depth=1)
        )
        try:
            await persist_and_record_usage(
                session=None,
                user_id="user-abc",
                prompt_tokens=400,
                completion_tokens=0,
                cost_usd=0.0012,
                provider="google",
                block_name_override="onboarding:voice_interview",
                charge_plan=False,
            )
        finally:
            set_execution_context(None, None, envelope=None)

        record_cost.assert_not_awaited()
        record_credits.assert_not_awaited()
        charge_tree.assert_not_awaited()
        assert len(logged) == 1
        assert logged[0].cost_microdollars == 1_200
        assert logged[0].block_name == "onboarding:voice_interview"


# ---------------------------------------------------------------------------
# PlatformCostLog integration
# ---------------------------------------------------------------------------


class TestPlatformCostLogging:
    @pytest.mark.asyncio
    async def test_logs_cost_entry_with_cost_usd(self):
        """When cost_usd is provided, tracking_type should be 'cost_usd'."""
        mock_log = AsyncMock()
        with (
            patch(
                "backend.copilot.token_tracking.record_cost_usage",
                new_callable=AsyncMock,
            ),
            patch(
                "backend.copilot.token_tracking.platform_cost_db",
                return_value=type(
                    "FakePlatformCostDb", (), {"log_platform_cost": mock_log}
                )(),
            ),
        ):
            await persist_and_record_usage(
                session=_make_session(),
                user_id="user-cost",
                prompt_tokens=200,
                completion_tokens=100,
                cost_usd=0.005,
                model="gpt-4",
                provider="anthropic",
                log_prefix="[SDK]",
            )
            await asyncio.sleep(0)
        mock_log.assert_awaited_once()
        entry = mock_log.call_args[0][0]
        assert entry.user_id == "user-cost"
        assert entry.provider == "anthropic"
        assert entry.model == "gpt-4"
        assert entry.cost_microdollars == 5000
        assert entry.input_tokens == 200
        assert entry.output_tokens == 100
        assert entry.tracking_type == "cost_usd"
        assert entry.metadata["tracking_type"] == "cost_usd"
        assert entry.metadata["tracking_amount"] == 0.005
        assert entry.block_name == "copilot:SDK"
        assert entry.chat_session_id == "sess-test"
        assert entry.graph_exec_id is None

    @pytest.mark.parametrize(
        "overrides,expected",
        [
            ({"graph_exec_id_override": "pass-1"}, ("pass-1", None)),
            ({"chat_session_id_override": "chat-9"}, (None, "chat-9")),
        ],
        ids=["dream-pass", "voice"],
    )
    @pytest.mark.asyncio
    async def test_a_dream_pass_is_logged_under_its_own_id_not_as_a_chat(
        self, overrides, expected
    ):
        mock_log = AsyncMock()
        with (
            patch(
                "backend.copilot.token_tracking.record_cost_usage",
                new_callable=AsyncMock,
            ),
            patch(
                "backend.copilot.token_tracking.platform_cost_db",
                return_value=type(
                    "FakePlatformCostDb", (), {"log_platform_cost": mock_log}
                )(),
            ),
        ):
            await persist_and_record_usage(
                session=None,
                user_id="user-cost",
                prompt_tokens=10,
                completion_tokens=5,
                cost_usd=0.001,
                **overrides,
            )
            await asyncio.sleep(0)
        entry = mock_log.call_args[0][0]
        assert (entry.graph_exec_id, entry.chat_session_id) == expected

    @pytest.mark.parametrize("expert_id", ["expert-1", None])
    @pytest.mark.asyncio
    async def test_the_expert_the_spend_ran_for_reaches_the_row(self, expert_id):
        mock_log = AsyncMock()
        with (
            patch("backend.copilot.token_tracking.add_weekly_spend", AsyncMock()),
            patch(
                "backend.copilot.token_tracking.record_cost_usage",
                new_callable=AsyncMock,
            ),
            patch(
                "backend.copilot.token_tracking.platform_cost_db",
                return_value=type(
                    "FakePlatformCostDb", (), {"log_platform_cost": mock_log}
                )(),
            ),
        ):
            await persist_and_record_usage(
                session=None,
                user_id="user-cost",
                prompt_tokens=10,
                completion_tokens=5,
                cost_usd=0.001,
                expert_id=expert_id,
            )
            await asyncio.sleep(0)
        assert mock_log.call_args[0][0].expert_id == expert_id

    @pytest.mark.parametrize(
        "prompt,completion,cache_read,cache_write",
        [(100, 50, 0, 0), (0, 0, 100, 0), (0, 0, 0, 100), (0, 0, 100, 100)],
    )
    @pytest.mark.asyncio
    async def test_logs_cost_entry_without_cost_usd(
        self, prompt, completion, cache_read, cache_write
    ):
        """When cost_usd is None, tracking_type should be 'tokens'."""
        mock_log = AsyncMock()
        with (
            patch(
                "backend.copilot.token_tracking.record_cost_usage",
                new_callable=AsyncMock,
            ),
            patch(
                "backend.copilot.token_tracking.platform_cost_db",
                return_value=type(
                    "FakePlatformCostDb", (), {"log_platform_cost": mock_log}
                )(),
            ),
        ):
            await persist_and_record_usage(
                session=None,
                user_id="user-tokens",
                prompt_tokens=prompt,
                completion_tokens=completion,
                cache_read_tokens=cache_read,
                cache_creation_tokens=cache_write,
                log_prefix="[Baseline]",
            )
            await asyncio.sleep(0)
        mock_log.assert_awaited_once()
        entry = mock_log.call_args[0][0]
        assert entry.cost_microdollars is None
        assert entry.tracking_type == "tokens"
        assert entry.metadata["tracking_type"] == "tokens"
        assert entry.metadata["tracking_amount"] == prompt + completion
        assert entry.graph_exec_id is None
        assert entry.block_name == "copilot:Baseline"

        assert entry.cache_read_tokens == (cache_read or None)
        assert entry.cache_creation_tokens == (cache_write or None)

    @pytest.mark.asyncio
    async def test_skips_cost_log_when_no_user_id(self):
        """No PlatformCostLog entry when user_id is None."""
        mock_log = AsyncMock()
        with (
            patch(
                "backend.copilot.token_tracking.record_cost_usage",
                new_callable=AsyncMock,
            ),
            patch(
                "backend.copilot.token_tracking.platform_cost_db",
                return_value=type(
                    "FakePlatformCostDb", (), {"log_platform_cost": mock_log}
                )(),
            ),
        ):
            await persist_and_record_usage(
                session=None,
                user_id=None,
                prompt_tokens=100,
                completion_tokens=50,
            )
            await asyncio.sleep(0)
        mock_log.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_cost_usd_invalid_string_falls_back_to_tokens(self):
        """Invalid cost_usd string should fall back to tokens tracking."""
        mock_log = AsyncMock()
        with (
            patch(
                "backend.copilot.token_tracking.record_cost_usage",
                new_callable=AsyncMock,
            ),
            patch(
                "backend.copilot.token_tracking.platform_cost_db",
                return_value=type(
                    "FakePlatformCostDb", (), {"log_platform_cost": mock_log}
                )(),
            ),
        ):
            await persist_and_record_usage(
                session=None,
                user_id="user-invalid",
                prompt_tokens=100,
                completion_tokens=50,
                cost_usd="not-a-number",
            )
            await asyncio.sleep(0)
        mock_log.assert_awaited_once()
        entry = mock_log.call_args[0][0]
        assert entry.cost_microdollars is None
        assert entry.metadata["tracking_type"] == "tokens"

    @pytest.mark.asyncio
    async def test_cost_usd_string_number_is_parsed(self):
        """String-encoded cost_usd (e.g. from OpenRouter) should be parsed."""
        mock_log = AsyncMock()
        with (
            patch(
                "backend.copilot.token_tracking.record_cost_usage",
                new_callable=AsyncMock,
            ),
            patch(
                "backend.copilot.token_tracking.platform_cost_db",
                return_value=type(
                    "FakePlatformCostDb", (), {"log_platform_cost": mock_log}
                )(),
            ),
        ):
            await persist_and_record_usage(
                session=None,
                user_id="user-str",
                prompt_tokens=100,
                completion_tokens=50,
                cost_usd="0.01",
            )
            await asyncio.sleep(0)
        mock_log.assert_awaited_once()
        entry = mock_log.call_args[0][0]
        assert entry.cost_microdollars == 10_000
        assert entry.metadata["tracking_type"] == "cost_usd"

    @pytest.mark.asyncio
    async def test_empty_log_prefix_produces_copilot_block_name(self):
        """Empty log_prefix results in block_name='copilot'."""
        mock_log = AsyncMock()
        with (
            patch(
                "backend.copilot.token_tracking.record_cost_usage",
                new_callable=AsyncMock,
            ),
            patch(
                "backend.copilot.token_tracking.platform_cost_db",
                return_value=type(
                    "FakePlatformCostDb", (), {"log_platform_cost": mock_log}
                )(),
            ),
        ):
            await persist_and_record_usage(
                session=None,
                user_id="user-empty",
                prompt_tokens=10,
                completion_tokens=5,
                log_prefix="",
            )
            await asyncio.sleep(0)
        entry = mock_log.call_args[0][0]
        assert entry.block_name == "copilot"

    @pytest.mark.asyncio
    async def test_cache_tokens_included_in_metadata(self):
        """Cache token counts should be present in the metadata."""
        mock_log = AsyncMock()
        with (
            patch(
                "backend.copilot.token_tracking.record_cost_usage",
                new_callable=AsyncMock,
            ),
            patch(
                "backend.copilot.token_tracking.platform_cost_db",
                return_value=type(
                    "FakePlatformCostDb", (), {"log_platform_cost": mock_log}
                )(),
            ),
        ):
            await persist_and_record_usage(
                session=None,
                user_id="user-cache",
                prompt_tokens=100,
                completion_tokens=50,
                cache_read_tokens=5000,
                cache_creation_tokens=300,
            )
            await asyncio.sleep(0)
        entry = mock_log.call_args[0][0]
        assert entry.metadata["cache_read_tokens"] == 5000
        assert entry.metadata["cache_creation_tokens"] == 300
        assert entry.metadata["source"] == "copilot"

    @pytest.mark.asyncio
    async def test_logs_cost_only_when_tokens_zero(self):
        """Zero prompt+completion tokens with cost_usd set still logs the entry."""
        mock_log = AsyncMock()
        with (
            patch(
                "backend.copilot.token_tracking.record_cost_usage",
                new_callable=AsyncMock,
            ),
            patch(
                "backend.copilot.token_tracking.platform_cost_db",
                return_value=type(
                    "FakePlatformCostDb", (), {"log_platform_cost": mock_log}
                )(),
            ),
        ):
            await persist_and_record_usage(
                session=None,
                user_id="user-cached",
                prompt_tokens=0,
                completion_tokens=0,
                cost_usd=0.005,
                model="claude-3-5-sonnet",
                provider="anthropic",
                log_prefix="[SDK]",
            )
            await asyncio.sleep(0)
        # Guard: total_tokens == 0 but cost_usd is set — must still log
        mock_log.assert_awaited_once()
        entry = mock_log.call_args[0][0]
        assert entry.user_id == "user-cached"
        assert entry.tracking_type == "cost_usd"
        assert entry.cost_microdollars == 5000
        assert entry.input_tokens == 0
        assert entry.output_tokens == 0

    @pytest.mark.asyncio
    async def test_logs_cache_only_tokens_with_no_cost(self):
        """A fully-cached response nobody could price (no provider cost, no
        catalog price) still leaves its billed tokens in the ledger."""
        mock_log = AsyncMock()
        with (
            patch(
                "backend.copilot.token_tracking.record_cost_usage",
                new_callable=AsyncMock,
            ),
            patch(
                "backend.copilot.token_tracking.platform_cost_db",
                return_value=type(
                    "FakePlatformCostDb", (), {"log_platform_cost": mock_log}
                )(),
            ),
        ):
            await persist_and_record_usage(
                session=None,
                user_id="user-cache-only",
                prompt_tokens=0,
                completion_tokens=0,
                cache_read_tokens=10_000,
                model="uncatalogued-model",
                provider="open_router",
                log_prefix="[dream:consolidate]",
            )
            await asyncio.sleep(0)
        mock_log.assert_awaited_once()
        entry = mock_log.call_args[0][0]
        assert entry.cost_microdollars is None
        assert entry.tracking_type == "tokens"
        assert entry.metadata["cache_read_tokens"] == 10_000

    @pytest.mark.asyncio
    async def test_negative_cost_usd_falls_back_to_tokens(self):
        """Negative cost_usd must be rejected — val >= 0 guard in persist_and_record_usage."""
        mock_log = AsyncMock()
        with (
            patch(
                "backend.copilot.token_tracking.record_cost_usage",
                new_callable=AsyncMock,
            ),
            patch(
                "backend.copilot.token_tracking.platform_cost_db",
                return_value=type(
                    "FakePlatformCostDb", (), {"log_platform_cost": mock_log}
                )(),
            ),
        ):
            await persist_and_record_usage(
                session=None,
                user_id="user-negative",
                prompt_tokens=100,
                completion_tokens=50,
                cost_usd=-0.01,
            )
            await asyncio.sleep(0)
        mock_log.assert_awaited_once()
        entry = mock_log.call_args[0][0]
        # Negative cost rejected — falls back to token-based tracking
        assert entry.cost_microdollars is None
        assert entry.metadata["tracking_type"] == "tokens"


@pytest.mark.asyncio
async def test_usage_charges_the_tree_ledger(monkeypatch):
    """The tree charge is the only thing that makes the spend ceiling bind;
    nothing asserted it was reached, or with what amount."""
    from backend.copilot import token_tracking
    from backend.copilot.context import set_execution_context
    from backend.copilot.tree import TurnEnvelope

    charged: list[tuple[str, int]] = []

    async def _charge(envelope, microdollars):
        charged.append((envelope.tree_id, microdollars))

    monkeypatch.setattr(token_tracking, "charge_turn", _charge)
    monkeypatch.setattr(token_tracking, "record_cost_usage", AsyncMock())
    monkeypatch.setattr(token_tracking, "_schedule_cost_log", lambda entry: None)

    set_execution_context("u1", None, envelope=TurnEnvelope(tree_id="tree-9", depth=1))
    try:
        await token_tracking.persist_and_record_usage(
            session=None,
            user_id="u1",
            prompt_tokens=10,
            completion_tokens=5,
            cost_usd=0.25,
        )
    finally:
        set_execution_context(None, None, envelope=None)

    assert charged == [("tree-9", 250_000)]


class TestExpertSpendMetering:
    """Issue #18292: a chat turn is the expert's spend whatever the limits are."""

    @staticmethod
    def _expert_session(expert_id: str | None = "expert-1") -> ChatSession:
        session = _make_session()
        session.expert_id = expert_id
        return session

    @pytest.mark.asyncio
    async def test_expert_session_turn_adds_credits_to_the_expert(self, monkeypatch):
        added = AsyncMock()
        monkeypatch.setattr(token_tracking, "add_weekly_spend", added)
        monkeypatch.setattr(token_tracking, "record_cost_usage", AsyncMock())
        monkeypatch.setattr(token_tracking, "_schedule_cost_log", lambda entry: None)

        await persist_and_record_usage(
            session=self._expert_session(),
            user_id="user-abc",
            prompt_tokens=100,
            completion_tokens=50,
            cost_usd=0.0123,
        )

        # $0.0123 is 1.23 credits at 100 credits = $1.
        added.assert_awaited_once_with("expert-1", pytest.approx(1.23))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("known_by", ["the chat", "the turn"])
    async def test_a_teams_experts_thinking_uses_none_of_its_credit_limits(
        self, monkeypatch, known_by
    ):
        """It is its member's usage in the organization, which still counts."""
        added, recorded = AsyncMock(), AsyncMock()
        monkeypatch.setattr(token_tracking, "add_weekly_spend", added)
        monkeypatch.setattr(token_tracking, "record_cost_usage", recorded)
        monkeypatch.setattr(token_tracking, "_schedule_cost_log", lambda entry: None)
        session = self._expert_session()
        session.metadata.team_expert = known_by == "the chat"
        actor = TeamExpertActor(
            expert_id="expert-1", organization_id="o", team_id="t", user_id="user-abc"
        )

        with acting_as(actor if known_by == "the turn" else None):
            await persist_and_record_usage(
                session=session,
                user_id="user-abc",
                prompt_tokens=100,
                completion_tokens=50,
                cost_usd=0.05,
            )

        added.assert_not_awaited()
        assert recorded.await_args is not None
        assert recorded.await_args.kwargs["cost_microdollars"] == 50_000

    @pytest.mark.asyncio
    async def test_unlimited_global_limits_still_record_expert_spend(self, monkeypatch):
        """Global limits of -1 turn enforcement off for the plan windows; the
        expert's counter is a separate ledger and must still move."""
        plan_limits = rate_limit._chat_config
        monkeypatch.setattr(plan_limits, "daily_cost_limit_microdollars", -1)
        monkeypatch.setattr(plan_limits, "weekly_cost_limit_microdollars", -1)
        added = AsyncMock()
        monkeypatch.setattr(token_tracking, "add_weekly_spend", added)
        monkeypatch.setattr(token_tracking, "_schedule_cost_log", lambda entry: None)
        monkeypatch.setattr(
            token_tracking, "record_credit_billed_cost", AsyncMock(return_value=False)
        )
        # The plan recorder is the ledger the -1 limits switch off; it can do
        # nothing at all and the expert's counter still moves.
        monkeypatch.setattr(token_tracking, "record_cost_usage", AsyncMock())

        await persist_and_record_usage(
            session=self._expert_session(),
            user_id="user-abc",
            prompt_tokens=10,
            completion_tokens=5,
            cost_usd=0.05,
        )

        added.assert_awaited_once_with("expert-1", pytest.approx(5.0))

    @pytest.mark.asyncio
    async def test_explicit_expert_id_wins_over_the_session(self, monkeypatch):
        added = AsyncMock()
        monkeypatch.setattr(token_tracking, "add_weekly_spend", added)
        monkeypatch.setattr(token_tracking, "record_cost_usage", AsyncMock())
        monkeypatch.setattr(token_tracking, "_schedule_cost_log", lambda entry: None)

        await persist_and_record_usage(
            session=self._expert_session("from-session"),
            user_id="user-abc",
            prompt_tokens=1,
            completion_tokens=1,
            cost_usd=0.01,
            expert_id="explicit",
        )

        added.assert_awaited_once_with("explicit", pytest.approx(1.0))

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("expert_id", "cost_usd", "charge_plan"),
        [
            (None, 0.05, True),  # the account's own chat
            ("expert-1", None, True),  # provider reported no cost
            ("expert-1", 0.0, True),
            ("expert-1", 0.05, False),  # the platform paid for it
        ],
    )
    async def test_nothing_is_metered_without_an_expert_cost_or_user_spend(
        self, monkeypatch, expert_id, cost_usd, charge_plan
    ):
        added = AsyncMock()
        monkeypatch.setattr(token_tracking, "add_weekly_spend", added)
        monkeypatch.setattr(token_tracking, "record_cost_usage", AsyncMock())
        monkeypatch.setattr(token_tracking, "_schedule_cost_log", lambda entry: None)

        await persist_and_record_usage(
            session=self._expert_session(expert_id),
            user_id="user-abc",
            prompt_tokens=10,
            completion_tokens=5,
            cost_usd=cost_usd,
            charge_plan=charge_plan,
        )

        added.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_cost_log_row_names_the_session_expert(self, monkeypatch):
        entries = []
        monkeypatch.setattr(token_tracking, "add_weekly_spend", AsyncMock())
        monkeypatch.setattr(token_tracking, "record_cost_usage", AsyncMock())
        monkeypatch.setattr(token_tracking, "_schedule_cost_log", entries.append)

        await persist_and_record_usage(
            session=self._expert_session(),
            user_id="user-abc",
            prompt_tokens=10,
            completion_tokens=5,
            cost_usd=0.05,
        )

        assert [e.expert_id for e in entries] == ["expert-1"]


# ---------------------------------------------------------------------------
# Draining cost logs in flight at shutdown
# ---------------------------------------------------------------------------


class TestDrainPendingCostLogs:
    @pytest.mark.asyncio
    async def test_waits_for_cost_logs_in_flight(self):
        finished: list[int] = []

        async def _slow() -> None:
            await asyncio.sleep(0.01)
            finished.append(1)

        task = asyncio.ensure_future(_slow())
        with token_tracking._pending_log_tasks_lock:
            token_tracking._pending_log_tasks.add(task)
        task.add_done_callback(token_tracking._pending_log_tasks.discard)

        await drain_pending_cost_logs(timeout=2.0)
        assert finished == [1]

    @pytest.mark.asyncio
    async def test_gives_up_on_a_cost_log_at_the_timeout(self):
        async def _stuck() -> None:
            await asyncio.Event().wait()

        task = asyncio.ensure_future(_stuck())
        with token_tracking._pending_log_tasks_lock:
            token_tracking._pending_log_tasks.add(task)
        try:
            await asyncio.wait_for(
                drain_pending_cost_logs(timeout=0.05), timeout=_HANG_SECONDS
            )
            assert not task.done()
        finally:
            task.cancel()
            with token_tracking._pending_log_tasks_lock:
                token_tracking._pending_log_tasks.discard(task)
