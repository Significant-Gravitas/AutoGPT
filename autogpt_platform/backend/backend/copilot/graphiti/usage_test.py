"""Memory's own model calls reach the cost log, under the right account and
expert (issue #18395)."""

import asyncio
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from graphiti_core.llm_client import LLMConfig
from graphiti_core.nodes import EpisodeType

from backend.copilot import credit_billing
from backend.copilot.credit_billing import CreditBilledTurn, credit_billed_turn
from backend.copilot.tools import graphiti_search
from backend.copilot.trial_cost_context import (
    TrialCostContext,
    get_trial_cost_context,
    restore_cost_context,
)
from backend.copilot.turn_pause import TurnPause
from backend.util.clients import OPENROUTER_BASE_URL

from . import client as client_mod
from . import context, ingest, usage
from .config import GraphitiConfig
from .reranker import CompatOpenAIRerankerClient
from .scope import MemoryScope
from .scope_lock import LockState
from .tiers import MemoryTier, TierTarget
from .usage import (
    MemoryUsageSink,
    MeteredOpenAIEmbedder,
    MeteredTokenTracker,
    cost_usd_for,
    provider_for,
    report_rerank,
    usage_from_response,
    using_billing_scope,
)

USER_ID = str(uuid.uuid4())
EXPERT_ID = str(uuid.uuid4())


async def _drain() -> None:
    for _ in range(8):
        await asyncio.sleep(0)


@pytest.fixture
def persist(mocker) -> AsyncMock:
    return mocker.patch.object(usage, "persist_and_record_usage", AsyncMock())


def _sink(expert: bool = False) -> MemoryUsageSink:
    scope = (
        MemoryScope.for_expert(USER_ID, EXPERT_ID)
        if expert
        else MemoryScope.for_user(USER_ID)
    )
    sink = MemoryUsageSink(scope.group_id)
    sink.bind(scope)
    return sink


@asynccontextmanager
async def _held_graph_lock(_group_id, wait_seconds):
    yield LockState.HELD


def _stub_metered_write(mocker, seen: list[tuple[str | None, object]]) -> None:
    client = MagicMock()

    async def get_client(_group_id, scope=None):
        context = get_trial_cost_context(USER_ID)
        seen.append(
            (context.generation if context else None, credit_billed_turn(USER_ID))
        )
        return client

    mocker.patch.object(ingest, "_register_dream_schedules")
    mocker.patch.object(ingest, "get_graphiti_client", get_client)
    mocker.patch.object(ingest, "ensure_indices_once", AsyncMock())
    mocker.patch.object(ingest.marked_write, "marked", AsyncMock(return_value=None))
    mocker.patch.object(ingest, "_dropped_as_forgotten", AsyncMock(return_value=True))
    mocker.patch.object(ingest.marked_write, "withdrawn", AsyncMock())
    mocker.patch.object(ingest, "owns_memory_scope", AsyncMock(return_value=True))
    mocker.patch.object(ingest, "graph_write_lock", _held_graph_lock)


async def _enqueue_and_drain(scope: MemoryScope, name: str, generation: str) -> None:
    with restore_cost_context(
        USER_ID,
        TrialCostContext(user_id=USER_ID, trial_id="trial-1", generation=generation),
    ):
        payload = {
            "name": name,
            "episode_body": "fact",
            "source": EpisodeType.text,
            "source_description": "test",
            "reference_time": datetime.now(timezone.utc),
            "group_id": scope.group_id,
            "custom_extraction_instructions": "",
        }
        assert await ingest._enqueue_payload(scope, payload)
        queue = ingest._get_loop_state().group_queues[scope.group_id]
        await asyncio.wait_for(queue.join(), timeout=10)


async def _stop_worker(group_id: str) -> None:
    worker = ingest._get_loop_state().group_workers.get(group_id)
    if worker is None:
        return
    worker.cancel()
    await asyncio.gather(worker, return_exceptions=True)


class TestProviderAndCost:
    @pytest.mark.parametrize(
        "base_url,expected",
        [
            (None, "openai"),
            ("", "openai"),
            ("https://api.openai.com/v1", "openai"),
            ("https://proxy.example/api.openai.com/v1", "custom"),
            (OPENROUTER_BASE_URL, "open_router"),
            (OPENROUTER_BASE_URL + "/", "open_router"),
            ("http://localhost:11434/v1", "custom"),
        ],
    )
    def test_provider_for(self, base_url, expected):
        assert provider_for(base_url) == expected

    def test_embedding_priced_per_million_input_tokens(self):
        cost = cost_usd_for(
            "embedding",
            provider="openai",
            model="text-embedding-3-small",
            input_tokens=1_000_000,
            output_tokens=0,
        )
        assert cost == pytest.approx(0.02)

    def test_embedding_with_openrouter_prefix_is_priced(self):
        cost = cost_usd_for(
            "embedding",
            provider="open_router",
            model="openai/text-embedding-3-large",
            input_tokens=2_000_000,
            output_tokens=0,
        )
        assert cost == pytest.approx(0.26)

    def test_unknown_embedding_model_is_unknown_not_free(self):
        assert (
            cost_usd_for(
                "embedding",
                provider="openai",
                model="mystery-embed",
                input_tokens=10,
                output_tokens=0,
            )
            is None
        )

    def test_custom_endpoint_is_never_priced(self):
        assert (
            cost_usd_for(
                "extraction",
                provider="custom",
                model="gpt-4.1-mini",
                input_tokens=100,
                output_tokens=10,
            )
            is None
        )

    def test_unknown_llm_model_is_unknown_not_free(self):
        assert (
            cost_usd_for(
                "extraction",
                provider="open_router",
                model="no/such-model",
                input_tokens=100,
                output_tokens=10,
            )
            is None
        )

    def test_nitro_rerank_is_priced_at_twice_the_list_rate(self):
        standard = cost_usd_for(
            "rerank",
            provider="open_router",
            model="gpt-6-luna",
            input_tokens=1_000_000,
            output_tokens=0,
        )
        nitro = cost_usd_for(
            "rerank",
            provider="open_router",
            model="gpt-6-luna:nitro",
            input_tokens=1_000_000,
            output_tokens=0,
        )
        assert standard == pytest.approx(0.10)
        assert nitro == pytest.approx(0.20)

    def test_cached_prompt_tokens_use_the_cache_read_rate(self):
        cost = cost_usd_for(
            "extraction",
            provider="openai",
            model="gpt-6-luna",
            input_tokens=1_000_000,
            output_tokens=0,
            cache_read_tokens=1_000_000,
        )
        assert cost == pytest.approx(0.01)

    def test_flex_calls_take_the_half_price_discount(self):
        cost = cost_usd_for(
            "extraction",
            provider="openai",
            model="gpt-6-luna",
            input_tokens=1_000_000,
            output_tokens=0,
            discount=0.5,
        )
        assert cost == pytest.approx(0.05)


class TestSink:
    async def test_charges_the_account_for_otto_memory(self, persist):
        await _sink().report_async(
            "extraction",
            model="gpt-4.1-mini",
            base_url=None,
            input_tokens=120,
            output_tokens=30,
        )

        persist.assert_awaited_once()
        kwargs = persist.await_args.kwargs
        assert kwargs["user_id"] == USER_ID
        assert kwargs["expert_id"] is None
        assert kwargs["prompt_tokens"] == 120
        assert kwargs["completion_tokens"] == 30
        assert kwargs["block_name_override"] == "copilot:memory_extraction"
        assert kwargs["provider"] == "openai"
        assert kwargs["skip_daily"] is True
        assert kwargs["session"] is None
        assert kwargs["extra_metadata"]["memory_call"] == "extraction"

    async def test_charges_the_expert_for_expert_memory(self, persist):
        await _sink(expert=True).report_async(
            "embedding",
            model="text-embedding-3-small",
            base_url=None,
            input_tokens=500,
        )

        kwargs = persist.await_args.kwargs
        assert kwargs["user_id"] == USER_ID
        assert kwargs["expert_id"] == EXPERT_ID
        assert kwargs["block_name_override"] == "copilot:memory_embedding"
        assert kwargs["cost_usd"] == pytest.approx(500 * 0.02 / 1_000_000)

    async def test_unbound_sink_records_nothing(self, persist):
        sink = MemoryUsageSink("g")

        await sink.report_async(
            "rerank", model="m", base_url=None, input_tokens=5, output_tokens=1
        )

        persist.assert_not_awaited()

    async def test_scope_for_another_graph_is_refused(self, persist):
        sink = MemoryUsageSink(MemoryScope.for_user(USER_ID).group_id)

        sink.bind(MemoryScope.for_expert(USER_ID, EXPERT_ID))
        await sink.report_async(
            "rerank", model="m", base_url=None, input_tokens=5, output_tokens=1
        )

        assert sink.scope is None
        persist.assert_not_awaited()

    async def test_zero_tokens_record_nothing(self, persist):
        await _sink().report_async(
            "embedding", model="text-embedding-3-small", base_url=None, input_tokens=0
        )

        persist.assert_not_awaited()

    async def test_a_recording_failure_never_reaches_the_memory_call(self, persist):
        persist.side_effect = RuntimeError("db down")

        await _sink().report_async(
            "extraction", model="m", base_url=None, input_tokens=1, output_tokens=1
        )

    async def test_sync_report_records_from_a_background_task(self, persist):
        _sink().report(
            "extraction", model="m", base_url=None, input_tokens=7, output_tokens=2
        )
        for _ in range(5):
            await asyncio.sleep(0)

        persist.assert_awaited_once()
        assert persist.await_args.kwargs["prompt_tokens"] == 7


class TestTokenTracker:
    async def test_record_keeps_graphiti_stats_without_charging(self, persist):
        tracker = MeteredTokenTracker(
            _sink(expert=True), model="gpt-4.1-mini", base_url=OPENROUTER_BASE_URL
        )

        tracker.record("extract_nodes", 100, 20)
        await _drain()

        assert tracker.get_usage()["extract_nodes"].total_input_tokens == 100
        persist.assert_not_awaited()

    def test_record_outside_a_loop_does_not_raise(self):
        tracker = MeteredTokenTracker(_sink(), model="m", base_url=None)

        tracker.record("p", 10, 1)

        assert tracker.get_usage()["p"].call_count == 1


class TestEmbedder:
    @staticmethod
    def _embedder(tokens: int | None = 42) -> MeteredOpenAIEmbedder:
        embedder = MeteredOpenAIEmbedder(
            config=MagicMock(
                embedding_model="text-embedding-3-small", base_url=None, embedding_dim=2
            ),
            client=MagicMock(),
        )
        usage_obj = (
            None
            if tokens is None
            else SimpleNamespace(prompt_tokens=tokens, total_tokens=tokens)
        )
        embedder.client.embeddings.create = AsyncMock(
            return_value=SimpleNamespace(
                data=[SimpleNamespace(embedding=[1.0, 2.0, 3.0])] * 2, usage=usage_obj
            )
        )
        return embedder

    async def test_create_returns_the_vector_and_reports_tokens(self, persist):
        embedder = self._embedder()
        embedder.usage_sink = _sink()

        vector = await embedder.create("hello")
        await _drain()

        assert vector == [1.0, 2.0]
        assert persist.await_args.kwargs["prompt_tokens"] == 42
        assert persist.await_args.kwargs["block_name_override"] == (
            "copilot:memory_embedding"
        )

    async def test_create_batch_reports_one_row(self, persist):
        embedder = self._embedder()
        embedder.usage_sink = _sink()

        vectors = await embedder.create_batch(["a", "b"])
        await _drain()

        assert vectors == [[1.0, 2.0], [1.0, 2.0]]
        persist.assert_awaited_once()

    async def test_response_without_usage_still_embeds(self, persist):
        embedder = self._embedder(tokens=None)
        embedder.usage_sink = _sink()

        assert await embedder.create("hello") == [1.0, 2.0]
        persist.assert_not_awaited()

    async def test_without_a_sink_it_is_the_stock_embedder(self, persist):
        assert await self._embedder().create("hello") == [1.0, 2.0]
        persist.assert_not_awaited()

    async def test_tiny_embeddings_accumulate_until_a_microdollar(self, persist):
        embedder = self._embedder(tokens=10)
        embedder.usage_sink = _sink()

        await embedder.create("a")
        await _drain()
        persist.assert_not_awaited()

        await embedder.create("a")
        await embedder.create("a")
        await _drain()

        persist.assert_awaited_once()
        assert persist.await_args.kwargs["prompt_tokens"] == 30


class TestRerank:
    @staticmethod
    def _response(prompt: int, completion: int):
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion)
        )

    async def test_one_row_sums_every_classifier_call(self, persist):
        await report_rerank(
            _sink(),
            model="gpt-6-luna",
            base_url=None,
            responses=[self._response(50, 1), self._response(60, 2), object()],
        )
        await _drain()

        persist.assert_awaited_once()
        kwargs = persist.await_args.kwargs
        assert kwargs["prompt_tokens"] == 110
        assert kwargs["completion_tokens"] == 3
        assert kwargs["block_name_override"] == "copilot:memory_rerank"

    async def test_without_a_sink_nothing_happens(self, persist):
        await report_rerank(None, model="m", base_url=None, responses=[])

        persist.assert_not_awaited()

    async def test_rank_reports_the_pass(self, persist):
        reranker = CompatOpenAIRerankerClient(
            config=MagicMock(model="gpt-4.1-mini", base_url=None, api_key="k")
        )
        reranker.usage_sink = _sink()
        logprob = SimpleNamespace(token="True", logprob=-0.1)
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    logprobs=SimpleNamespace(
                        content=[SimpleNamespace(top_logprobs=[logprob])]
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=30, completion_tokens=1),
        )
        reranker.client = MagicMock()
        reranker.client.chat.completions.create = AsyncMock(return_value=response)

        await reranker.rank("q", ["p1", "p2"])
        await _drain()

        assert persist.await_args.kwargs["prompt_tokens"] == 60

    async def test_a_failed_pass_still_charges_completed_classifiers(self, persist):
        reranker = CompatOpenAIRerankerClient(
            config=MagicMock(model="gpt-4.1-mini", base_url=None, api_key="k")
        )
        reranker.usage_sink = _sink()
        ok = self._response(30, 1)
        reranker.client = MagicMock()
        reranker.client.chat.completions.create = AsyncMock(
            side_effect=[ok, RuntimeError("classifier down")]
        )

        with pytest.raises(RuntimeError, match="classifier down"):
            await reranker.rank("q", ["p1", "p2"])
        await _drain()

        persist.assert_awaited()
        assert persist.await_args.kwargs["prompt_tokens"] == 30


class TestClientWiring:
    @staticmethod
    def _build(mocker, scope):
        captured: dict = {}

        class _FakeGraphiti:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        mocker.patch("graphiti_core.Graphiti", _FakeGraphiti)
        mocker.patch.object(
            client_mod,
            "graphiti_config",
            GraphitiConfig.model_construct(
                llm_api_key="k", llm_base_url=None, llm_model="gpt-4.1-mini"
            ),
        )
        llm_client = MagicMock()
        llm_client.config = LLMConfig(
            api_key="k", model="gpt-4.1-mini", small_model="gpt-4.1-mini"
        )
        graphiti = client_mod._build_graphiti(
            scope.group_id, llm_client, graph_driver=MagicMock(), scope=scope
        )
        return graphiti, llm_client, captured

    def test_every_model_boundary_shares_one_bound_sink(self, mocker):
        scope = MemoryScope.for_expert(USER_ID, EXPERT_ID)

        graphiti, llm_client, captured = self._build(mocker, scope)

        sink = graphiti.usage_sink
        assert sink.scope == scope
        assert isinstance(llm_client.token_tracker, MeteredTokenTracker)
        assert llm_client.token_tracker._sink is sink
        assert isinstance(captured["embedder"], MeteredOpenAIEmbedder)
        assert captured["embedder"].usage_sink is sink
        assert captured["cross_encoder"].usage_sink is sink

    def test_the_forget_wrapper_reports_through_the_same_tracker(self, mocker):
        scope = MemoryScope.for_user(USER_ID)

        _, llm_client, captured = self._build(mocker, scope)

        assert captured["llm_client"].token_tracker is llm_client.token_tracker

    def test_a_cached_client_is_bound_on_the_next_scoped_fetch(self):
        scope = MemoryScope.for_expert(USER_ID, EXPERT_ID)
        client = SimpleNamespace(usage_sink=MemoryUsageSink(scope.group_id))

        client_mod.bind_usage_scope(client, scope)

        assert client.usage_sink.scope == scope

    def test_binding_a_client_with_no_sink_or_no_scope_is_harmless(self):
        client_mod.bind_usage_scope(SimpleNamespace(), MemoryScope.for_user(USER_ID))
        client = SimpleNamespace(usage_sink=MemoryUsageSink("g"))
        client_mod.bind_usage_scope(client, None)
        assert client.usage_sink.scope is None


class TestIngestScope:
    @pytest.mark.parametrize("expert", [False, True])
    async def test_a_queued_write_carries_its_scope_to_the_worker(self, mocker, expert):
        scope = (
            MemoryScope.for_expert(USER_ID, EXPERT_ID)
            if expert
            else MemoryScope.for_user(USER_ID)
        )
        mocker.patch.object(ingest, "_register_dream_schedules")
        mocker.patch.object(ingest, "_ingestion_worker", AsyncMock())
        mocker.patch.object(
            ingest,
            "capture_org_cost_context",
            AsyncMock(return_value=None),
        )
        payload: dict = {"name": "n"}

        assert await ingest._enqueue_payload(scope, payload) is True

        assert payload["_scope"] == scope
        assert "_cost_context" in payload

    async def test_enqueue_still_queues_when_cost_capture_fails(self, mocker):
        scope = MemoryScope.for_user(USER_ID)
        mocker.patch.object(ingest, "_register_dream_schedules")
        mocker.patch.object(ingest, "_ingestion_worker", AsyncMock())
        mocker.patch.object(
            ingest,
            "capture_org_cost_context",
            AsyncMock(side_effect=RuntimeError("usage state unavailable")),
        )
        payload: dict = {"name": "n"}

        assert await ingest._enqueue_payload(scope, payload) is True
        assert payload["_cost_context"] is None

    async def test_write_locked_passes_the_payload_scope_to_the_client(self, mocker):
        scope = MemoryScope.for_expert(USER_ID, EXPERT_ID)
        client = MagicMock()
        get_client = mocker.patch.object(
            ingest, "get_graphiti_client", AsyncMock(return_value=client)
        )
        mocker.patch.object(ingest, "ensure_indices_once", AsyncMock())
        mocker.patch.object(ingest.marked_write, "marked", AsyncMock(return_value=None))
        mocker.patch.object(
            ingest, "_dropped_as_forgotten", AsyncMock(return_value=True)
        )
        mocker.patch.object(ingest.marked_write, "withdrawn", AsyncMock())
        mocker.patch.object(ingest, "graph_write_lock", _held_graph_lock)

        written = await ingest._write_locked(
            USER_ID,
            scope.group_id,
            {"_scope": scope, "name": "n"},
            None,
        )

        assert written is True
        get_client.assert_awaited_once_with(scope.group_id, scope=scope)

    async def test_a_reused_worker_bills_the_payload_not_the_turn_that_started_it(
        self, mocker
    ):
        scope = MemoryScope.for_user(USER_ID)
        seen: list[tuple[str | None, object]] = []
        _stub_metered_write(mocker, seen)
        generations = ["g1", "g2", "g2"]

        async def capture(_user_id, _org_id):
            return TrialCostContext(
                user_id=USER_ID, trial_id="trial-1", generation=generations.pop(0)
            )

        mocker.patch.object(ingest, "capture_org_cost_context", capture)
        turn = CreditBilledTurn(
            user_id=USER_ID,
            session_id="session-1",
            cap_credits=100,
            refusal=TurnPause(reason="daily", checkpoint_saved=False, started=False),
        )
        token = credit_billing._credit_billed_turn.set(turn)
        try:
            await _enqueue_and_drain(scope, "first", "g1")
            credit_billing._credit_billed_turn.reset(token)
            token = None
            await _enqueue_and_drain(scope, "second", "g2")
            await _stop_worker(scope.group_id)
            token = credit_billing._credit_billed_turn.set(turn)
            await _enqueue_and_drain(scope, "replacement", "g2")
        finally:
            if token is not None:
                credit_billing._credit_billed_turn.reset(token)
            await _stop_worker(scope.group_id)

        assert seen == [("g1", None), ("g2", None), ("g2", None)]


def test_malformed_usage_fields_record_zero_tokens():
    response = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens="nope", completion_tokens=2),
        service_tier=None,
    )
    assert usage_from_response(response) == (0, 0, 0, None, None)


@pytest.mark.asyncio
async def test_a_shared_graph_write_bills_the_actor_not_the_cached_client(persist):
    actor = MemoryScope.for_user(USER_ID)
    sink = MemoryUsageSink("org_shared")
    sink.bind(actor)
    assert sink.scope is None

    with using_billing_scope(actor):
        await sink.report_async(
            "rerank", model="m", base_url=None, input_tokens=5, output_tokens=1
        )

    persist.assert_awaited_once()
    assert persist.await_args.kwargs["user_id"] == USER_ID


@pytest.mark.asyncio
async def test_background_reporting_keeps_the_write_billing_scope(persist):
    actor = MemoryScope.for_user(USER_ID)
    sink = MemoryUsageSink("org_shared")

    with using_billing_scope(actor):
        sink.report("extraction", model="m", base_url=None, input_tokens=5)

    await _drain()
    persist.assert_awaited_once()
    assert persist.await_args.kwargs["user_id"] == USER_ID


@pytest.mark.asyncio
async def test_embedding_flush_keeps_the_rounding_residual(persist):
    sink = _sink()
    await sink.report_async(
        "embedding",
        model="text-embedding-3-small",
        base_url=None,
        input_tokens=10,
    )
    persist.assert_not_awaited()
    await sink.flush_embeddings()
    persist.assert_awaited_once()
    assert persist.await_args.kwargs["prompt_tokens"] == 10

    persist.reset_mock()
    await sink.report_async(
        "embedding",
        model="text-embedding-3-small",
        base_url=None,
        input_tokens=30,
    )
    persist.assert_awaited_once()
    raw = 30 * 0.02 / 1_000_000
    (held,) = sink._held.values()
    assert held.cost == pytest.approx(raw - 0.000001)


async def _embed(sink: MemoryUsageSink, scope: MemoryScope, tokens: int) -> None:
    with using_billing_scope(scope):
        await sink.report_async(
            "embedding",
            model="text-embedding-3-small",
            base_url=None,
            input_tokens=tokens,
        )


@pytest.mark.asyncio
async def test_embedding_balances_are_held_per_payer_on_a_shared_graph(persist):
    first = MemoryScope.for_user(USER_ID)
    second_id = str(uuid.uuid4())
    second = MemoryScope.for_user(second_id)
    sink = MemoryUsageSink("org_shared")
    seen: list[tuple[str, str | None]] = []

    async def record(**kwargs):
        context = get_trial_cost_context(kwargs["user_id"])
        seen.append((kwargs["user_id"], context.generation if context else None))

    persist.side_effect = record
    first_context = TrialCostContext(
        user_id=USER_ID, trial_id="trial-a", generation="gen-a"
    )
    second_context = TrialCostContext(
        user_id=second_id, trial_id="trial-b", generation="gen-b"
    )

    with restore_cost_context(USER_ID, first_context):
        await _embed(sink, first, 10)
    with restore_cost_context(second_id, second_context):
        await _embed(sink, second, 10)
    with restore_cost_context(USER_ID, first_context):
        await _embed(sink, first, 10)

    # Switching payers flushes nobody's fraction as a rounded-away zero.
    persist.assert_not_awaited()

    await sink.flush_embeddings()

    assert sorted(seen) == sorted([(USER_ID, "gen-a"), (second_id, "gen-b")])
    by_user = {c.kwargs["user_id"]: c.kwargs for c in persist.await_args_list}
    assert by_user[USER_ID]["prompt_tokens"] == 20
    assert by_user[second_id]["prompt_tokens"] == 10


@pytest.mark.asyncio
async def test_a_leftover_after_a_charge_stays_with_its_payer(persist):
    first = MemoryScope.for_user(USER_ID)
    second = MemoryScope.for_user(str(uuid.uuid4()))
    sink = MemoryUsageSink("org_shared")

    await _embed(sink, first, 30)
    persist.assert_awaited_once()
    persist.reset_mock()

    await _embed(sink, second, 10)
    persist.assert_not_awaited()
    held = {h.scope.owner_user_id: h for h in sink._held.values()}
    assert held[USER_ID].cost == pytest.approx(30 * 0.02 / 1_000_000 - 0.000001)
    assert held[second.owner_user_id].cost == pytest.approx(10 * 0.02 / 1_000_000)


@pytest.mark.asyncio
async def test_one_users_experts_keep_separate_embedding_balances(persist):
    otto = MemoryScope.for_user(USER_ID)
    expert = MemoryScope.for_expert(USER_ID, str(uuid.uuid4()))
    sink = MemoryUsageSink("org_shared")

    await _embed(sink, otto, 10)
    await _embed(sink, expert, 10)
    persist.assert_not_awaited()
    await sink.flush_embeddings()

    experts = sorted(str(c.kwargs["expert_id"]) for c in persist.await_args_list)
    assert experts == sorted(["None", expert.expert_id])


@pytest.mark.asyncio
async def test_a_flush_of_a_balance_with_no_cost_context_ignores_the_callers(persist):
    scope = MemoryScope.for_user(USER_ID)
    sink = MemoryUsageSink(scope.group_id)
    seen: list[str | None] = []

    async def record(**kwargs):
        context = get_trial_cost_context(kwargs["user_id"])
        seen.append(context.generation if context else None)

    persist.side_effect = record
    await _embed(sink, scope, 10)
    caller = TrialCostContext(user_id=USER_ID, trial_id="trial-b", generation="gen-b")
    with restore_cost_context(USER_ID, caller):
        await sink.flush_embeddings()

    assert seen == [None]


@pytest.mark.asyncio
async def test_flex_sink_records_the_flex_execution_path(persist):
    sink = MemoryUsageSink(
        MemoryScope.for_user(USER_ID).group_id, execution_path="flex"
    )
    sink.bind(MemoryScope.for_user(USER_ID))
    await sink.report_async(
        "extraction", model="m", base_url=None, input_tokens=5, output_tokens=1
    )
    assert persist.await_args.kwargs["execution_path"] == "flex"


@pytest.mark.asyncio
@pytest.mark.parametrize("read", ["warm_context", "search_tool"])
async def test_a_shared_tier_read_bills_the_member_who_searched(mocker, persist, read):
    sink = MemoryUsageSink("org_shared")

    async def search_(**_kwargs):
        await sink.report_async(
            "rerank", model="m", base_url=None, input_tokens=5, output_tokens=1
        )

    module = context if read == "warm_context" else graphiti_search
    client = MagicMock(search_=search_)
    mocker.patch.object(module, "get_graphiti_client", AsyncMock(return_value=client))
    mocker.patch.object(
        module, "filter_active_shared_edges", AsyncMock(return_value=[])
    )
    target = TierTarget(group_id="org_shared", tier=MemoryTier.org, label="Org")
    scope = MemoryScope.for_user(USER_ID)

    if read == "warm_context":
        await context._fetch_tier(scope, target, "hello", MagicMock())
    else:
        await graphiti_search._search_shared(target, "hello", "", scope)

    persist.assert_awaited_once()
    assert persist.await_args.kwargs["user_id"] == USER_ID
