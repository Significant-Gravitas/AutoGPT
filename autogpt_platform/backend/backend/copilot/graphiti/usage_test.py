"""Memory's own model calls reach the cost log, under the right account and
expert (issue #18395)."""

import asyncio
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from graphiti_core.llm_client import LLMConfig

from backend.util.clients import OPENROUTER_BASE_URL

from . import client as client_mod
from . import ingest, usage
from .config import GraphitiConfig
from .reranker import CompatOpenAIRerankerClient
from .scope import MemoryScope
from .usage import (
    MemoryUsageSink,
    MeteredOpenAIEmbedder,
    MeteredTokenTracker,
    cost_usd_for,
    provider_for,
    report_rerank,
    report_rerank_tokens,
    using_usage_scope,
)

USER_ID = str(uuid.uuid4())
EXPERT_ID = str(uuid.uuid4())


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


class TestProviderAndCost:
    @pytest.mark.parametrize(
        "base_url,expected",
        [
            (None, "openai"),
            ("", "openai"),
            ("https://api.openai.com/v1", "openai"),
            (OPENROUTER_BASE_URL, "open_router"),
            (OPENROUTER_BASE_URL + "/", "open_router"),
            ("http://localhost:11434/v1", "custom"),
            ("https://evil.example/api.openai.com/v1", "custom"),
            ("https://api.openai.com.evil.example/v1", "custom"),
            ("https://proxy.example/?next=api.openai.com", "custom"),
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

    def test_openrouter_nitro_variant_uses_the_bare_catalog_price(self):
        bare = cost_usd_for(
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
        assert bare is not None
        assert nitro == bare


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
        assert kwargs["org_id"] is None
        assert kwargs["execution_path"] == "sync"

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

    async def test_a_shared_write_charges_the_actor_without_binding(self, persist):
        actor = MemoryScope.build(USER_ID, organization_id="org-1")
        sink = MemoryUsageSink("org_org-1")
        sink.bind(actor)
        assert sink.scope is None

        with using_usage_scope(actor):
            await sink.report_async(
                "extraction",
                model="gpt-4.1-mini",
                base_url=None,
                input_tokens=10,
                output_tokens=2,
            )

        kwargs = persist.await_args.kwargs
        assert kwargs["user_id"] == USER_ID
        assert kwargs["org_id"] == "org-1"

    async def test_concurrent_shared_actors_keep_their_own_charge(self, persist):
        first = MemoryScope.for_user(USER_ID)
        second_id = str(uuid.uuid4())
        second = MemoryScope.for_user(second_id)
        sink = MemoryUsageSink("org_shared")

        async def charge(scope: MemoryScope) -> None:
            with using_usage_scope(scope):
                await asyncio.sleep(0)
                await sink.report_async(
                    "embedding",
                    model="text-embedding-3-small",
                    base_url=None,
                    input_tokens=4,
                )

        await asyncio.gather(charge(first), charge(second))

        charged = {call.kwargs["user_id"] for call in persist.await_args_list}
        assert charged == {USER_ID, second_id}
        assert sink.scope is None

    async def test_a_flex_sink_records_the_flex_path(self, persist):
        scope = MemoryScope.for_user(USER_ID)
        sink = MemoryUsageSink(scope.group_id, execution_path="flex")
        sink.bind(scope)

        await sink.report_async(
            "extraction",
            model="gpt-4.1-mini",
            base_url=None,
            input_tokens=3,
            output_tokens=1,
        )

        assert persist.await_args.kwargs["execution_path"] == "flex"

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
    async def test_record_keeps_graphiti_stats_and_reports(self, persist):
        tracker = MeteredTokenTracker(
            _sink(expert=True), model="gpt-4.1-mini", base_url=OPENROUTER_BASE_URL
        )

        tracker.record("extract_nodes", 100, 20)
        for _ in range(5):
            await asyncio.sleep(0)

        assert tracker.get_usage()["extract_nodes"].total_input_tokens == 100
        kwargs = persist.await_args.kwargs
        assert kwargs["expert_id"] == EXPERT_ID
        assert kwargs["provider"] == "open_router"
        assert kwargs["model"] == "gpt-4.1-mini"

    def test_record_outside_a_loop_does_not_raise(self):
        tracker = MeteredTokenTracker(_sink(), model="m", base_url=None)

        tracker.record("p", 10, 1)

        assert tracker.get_usage()["p"].call_count == 1

    async def test_anthropic_meters_every_response_even_ones_graphiti_rejects(
        self, persist
    ):
        from backend.copilot.graphiti.usage import meter_anthropic_messages

        replies = [
            SimpleNamespace(usage=SimpleNamespace(input_tokens=100, output_tokens=10)),
            SimpleNamespace(usage=SimpleNamespace(input_tokens=200, output_tokens=20)),
        ]
        messages = SimpleNamespace(create=AsyncMock(side_effect=replies))
        client = SimpleNamespace(client=SimpleNamespace(messages=messages))
        tracker = MeteredTokenTracker(
            _sink(),
            model="claude-haiku-4-5",
            base_url=None,
            provider="anthropic",
            report=False,
        )
        meter_anthropic_messages(
            client, _sink(), model="claude-haiku-4-5", provider="anthropic"
        )

        # graphiti-core records after parsing; a rejected answer never gets there.
        for _ in replies:
            await client.client.messages.create()
        tracker.record("extract", 200, 20)
        for _ in range(5):
            await asyncio.sleep(0)

        charged = [call.kwargs["prompt_tokens"] for call in persist.await_args_list]
        assert charged == [100, 200]

    async def test_flex_calls_are_priced_at_the_flex_discount(self, persist):
        scope = MemoryScope.for_user(USER_ID)
        sync_sink = MemoryUsageSink(scope.group_id, execution_path="sync")
        flex_sink = MemoryUsageSink(scope.group_id, execution_path="flex")
        for sink in (sync_sink, flex_sink):
            sink.bind(scope)
            await sink.report_async(
                "extraction",
                model="gpt-4.1-mini",
                base_url=None,
                input_tokens=1000,
                output_tokens=100,
            )

        sync_cost, flex_cost = (
            call.kwargs["cost_usd"] for call in persist.await_args_list
        )
        assert sync_cost is not None and flex_cost is not None
        assert flex_cost == pytest.approx(sync_cost * 0.5)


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
        for _ in range(5):
            await asyncio.sleep(0)

        assert vector == [1.0, 2.0]
        assert persist.await_args.kwargs["prompt_tokens"] == 42
        assert persist.await_args.kwargs["block_name_override"] == (
            "copilot:memory_embedding"
        )

    async def test_create_batch_reports_one_row(self, persist):
        embedder = self._embedder()
        embedder.usage_sink = _sink()

        vectors = await embedder.create_batch(["a", "b"])
        for _ in range(5):
            await asyncio.sleep(0)

        assert vectors == [[1.0, 2.0], [1.0, 2.0]]
        persist.assert_awaited_once()

    async def test_response_without_usage_still_embeds(self, persist):
        embedder = self._embedder(tokens=None)
        embedder.usage_sink = _sink()

        assert await embedder.create("hello") == [1.0, 2.0]
        persist.assert_not_awaited()

    async def test_nonnumeric_prompt_tokens_still_embed(self, persist):
        embedder = self._embedder()
        embedder.client.embeddings.create = AsyncMock(
            return_value=SimpleNamespace(
                data=[SimpleNamespace(embedding=[1.0, 2.0, 3.0])],
                usage=SimpleNamespace(prompt_tokens="n/a", total_tokens=None),
            )
        )
        embedder.usage_sink = _sink()

        assert await embedder.create("hello") == [1.0, 2.0]
        persist.assert_not_awaited()

    async def test_without_a_sink_it_is_the_stock_embedder(self, persist):
        assert await self._embedder().create("hello") == [1.0, 2.0]
        persist.assert_not_awaited()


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
        # The pass is written by a background task.
        for _ in range(5):
            await asyncio.sleep(0)

        assert persist.await_args.kwargs["prompt_tokens"] == 60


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
        payload: dict = {"name": "n"}

        assert await ingest._enqueue_payload(scope, payload) is True

        assert payload["_scope"] == scope


class TestAnthropicProvider:
    """Memory on Anthropic's own API has no base URL to name it by."""

    async def test_extraction_is_labelled_and_priced_as_anthropic(self, persist):
        tracker = MeteredTokenTracker(
            _sink(),
            model="claude-haiku-4-5",
            base_url=None,
            provider="anthropic",
        )

        tracker.record("extract_nodes", 1_000, 200)
        await asyncio.sleep(0)
        await asyncio.sleep(0)

        kwargs = persist.await_args.kwargs
        assert kwargs["provider"] == "anthropic"
        assert kwargs["model"] == "claude-haiku-4-5"
        assert kwargs["block_name_override"] == "copilot:memory_extraction"
        assert kwargs["cost_usd"] is not None and kwargs["cost_usd"] > 0

    async def test_without_a_provider_the_endpoint_names_it(self, persist):
        await _sink().report_async(
            "extraction",
            model="gpt-4.1-mini",
            base_url=OPENROUTER_BASE_URL,
            input_tokens=10,
        )

        assert persist.await_args.kwargs["provider"] == "open_router"

    async def test_rerank_tokens_are_one_anthropic_row(self, persist):
        await report_rerank_tokens(
            _sink(),
            model="claude-haiku-4-5",
            provider="anthropic",
            input_tokens=300,
            output_tokens=40,
        )

        kwargs = persist.await_args.kwargs
        assert kwargs["provider"] == "anthropic"
        assert kwargs["prompt_tokens"] == 300
        assert kwargs["completion_tokens"] == 40
        assert kwargs["block_name_override"] == "copilot:memory_rerank"

    async def test_rerank_tokens_without_a_sink_do_nothing(self, persist):
        await report_rerank_tokens(
            None, model="m", provider="anthropic", input_tokens=1, output_tokens=1
        )

        persist.assert_not_awaited()

    def test_an_anthropic_deployment_wires_the_provider_into_every_boundary(
        self, mocker
    ):
        from .anthropic_reranker import AnthropicRerankerClient

        scope = MemoryScope.for_expert(USER_ID, EXPERT_ID)
        captured: dict = {}

        class _FakeGraphiti:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        mocker.patch("graphiti_core.Graphiti", _FakeGraphiti)
        mocker.patch.object(
            client_mod,
            "graphiti_config",
            GraphitiConfig.model_construct(
                llm_provider="anthropic",
                llm_api_key="k",
                llm_base_url=None,
                llm_model="claude-haiku-4-5",
            ),
        )
        llm_client = MagicMock()
        llm_client.config = LLMConfig(api_key="k", model="claude-haiku-4-5")

        graphiti = client_mod._build_graphiti(
            scope.group_id, llm_client, graph_driver=MagicMock(), scope=scope
        )

        assert llm_client.token_tracker._provider == "anthropic"
        cross_encoder = captured["cross_encoder"]
        assert isinstance(cross_encoder, AnthropicRerankerClient)
        assert cross_encoder.usage_sink is graphiti.usage_sink
        assert cross_encoder.usage_provider == "anthropic"
