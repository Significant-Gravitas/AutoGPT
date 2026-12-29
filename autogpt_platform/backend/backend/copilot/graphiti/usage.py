"""Usage metering for Graphiti memory's own model calls.

Memory makes three kinds of paid calls outside any chat turn: LLM extraction
(``add_episode``), embeddings (on write and on recall) and the reranker's
per-candidate classifier. graphiti-core drops what each of them used, so
without this module none of it reached the cost log, the user's usage or an
expert's spend counters.

A ``MemoryUsageSink`` is built with each Graphiti client and told which
memory scope the client serves (``bind``). The three call sites hand it what
they used; it prices the call and writes one cost row through
``persist_and_record_usage``, attributed to the account and, for an expert's
memory, to that expert. Memory work is background work the user did not ask
for turn by turn, so its spend counts toward the weekly window only
(``skip_daily``), as the dream's does.

Metering never fails a memory call: every error here is logged and dropped.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Literal
from urllib.parse import urlparse

from graphiti_core.embedder import OpenAIEmbedder
from graphiti_core.llm_client.token_tracker import TokenUsageTracker
from pydantic import BaseModel

from backend.copilot.price_card import compute_cost_usd, price_for
from backend.copilot.token_tracking import persist_and_record_usage
from backend.copilot.trial_cost_context import (
    TrialCostContext,
    clear_cost_context,
    get_trial_cost_context,
    restore_cost_context,
)
from backend.data.platform_cost import MICRODOLLARS_PER_USD, usd_to_microdollars
from backend.util.background import spawn_background_task
from backend.util.clients import OPENROUTER_BASE_URL

from .scope import MemoryScope

logger = logging.getLogger(__name__)

MemoryCallKind = Literal["extraction", "embedding", "rerank"]

# The cost row's ``block_name`` per kind, which the admin cost view groups by.
_BLOCK_NAMES: dict[MemoryCallKind, str] = {
    "extraction": "copilot:memory_extraction",
    "embedding": "copilot:memory_embedding",
    "rerank": "copilot:memory_rerank",
}

# USD per million input tokens for OpenAI's embedding models. The LLM catalog
# prices chat models only, so an embedding call would otherwise log tokens
# with an unknown cost and leave every spend counter alone.
_EMBEDDING_USD_PER_MTOK: dict[str, float] = {
    "text-embedding-3-small": 0.02,
    "text-embedding-3-large": 0.13,
    "text-embedding-ada-002": 0.10,
}

# OpenRouter ``:nitro`` is the priority/throughput tier, documented as twice
# the standard token price (graphiti config). ``:floor`` stays at list.
_VARIANT_MULTIPLIER = {"nitro": 2.0, "floor": 1.0}

# OpenAI flex is billed at about half the list rate.
_FLEX_DISCOUNT = 0.5

# Per-write billing identity. A cached client serves one graph; a shared
# graph's client is reused by every member, so the actor for this write
# cannot live on the sink.
_billing_scope: ContextVar[MemoryScope | None] = ContextVar(
    "memory_billing_scope", default=None
)


@contextmanager
def using_billing_scope(scope: MemoryScope | None) -> Iterator[None]:
    """Attribute model calls in this task to *scope*, including shared graphs."""
    token = _billing_scope.set(scope)
    try:
        yield
    finally:
        _billing_scope.reset(token)


def provider_for(base_url: str | None) -> str:
    """The cost row's provider label for an endpoint: OpenAI itself (no base
    URL), OpenRouter, or ``custom`` for anything else (a self-hosted backend
    among them, whose calls bill nobody)."""
    if not base_url:
        return "openai"
    host = (urlparse(base_url).hostname or "").lower()
    if host == "openrouter.ai" or base_url.rstrip("/") == OPENROUTER_BASE_URL.rstrip(
        "/"
    ):
        return "open_router"
    if host == "api.openai.com":
        return "openai"
    return "custom"


def _priced_model(model: str) -> tuple[str, float]:
    """Catalog slug and the OpenRouter variant multiplier, if any."""
    for variant, multiplier in _VARIANT_MULTIPLIER.items():
        suffix = f":{variant}"
        if model.endswith(suffix):
            return model[: -len(suffix)], multiplier
    return model, 1.0


def cost_usd_for(
    kind: MemoryCallKind,
    *,
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    discount: float = 0.0,
    reported_cost: float | None = None,
) -> float | None:
    """What a call cost, or ``None`` when that cannot be known: a ``custom``
    endpoint may be a local model that bills nobody, and a model neither the
    catalog nor the embedding table prices is unknown, never zero.

    A provider-reported cost wins when it is present. Cached prompt tokens
    are priced at the cache-read rate; ``prompt_tokens`` includes them."""
    if provider == "custom":
        return None
    if reported_cost is not None:
        return reported_cost
    if kind == "embedding":
        rate = _EMBEDDING_USD_PER_MTOK.get(model.rsplit("/", 1)[-1])
        if rate is None:
            return None
        return input_tokens * rate / 1_000_000
    priced, multiplier = _priced_model(model)
    card = price_for(priced)
    if card is None:
        return None
    cached = max(0, cache_read_tokens)
    uncached = max(0, input_tokens - cached)
    return (
        compute_cost_usd(
            price=card,
            input_tokens=uncached,
            output_tokens=output_tokens,
            cache_read_tokens=cached,
            discount=discount,
        )
        * multiplier
    )


def usage_from_response(
    response: Any,
) -> tuple[int, int, int, float | None, str | None]:
    """Tokens, cached tokens, provider cost and service tier from a raw reply."""
    usage = getattr(response, "usage", None)
    tier = getattr(response, "service_tier", None)
    if usage is None:
        return 0, 0, 0, None, tier
    try:
        input_tokens = int(
            getattr(usage, "prompt_tokens", None)
            or getattr(usage, "input_tokens", None)
            or 0
        )
        output_tokens = int(
            getattr(usage, "completion_tokens", None)
            or getattr(usage, "output_tokens", None)
            or 0
        )
        details = getattr(usage, "prompt_tokens_details", None) or getattr(
            usage, "input_tokens_details", None
        )
        cached = int(getattr(details, "cached_tokens", 0) or 0) if details else 0
    except (TypeError, ValueError):
        logger.warning("Memory usage fields were not numeric; recording zero tokens")
        return 0, 0, 0, None, tier
    reported = getattr(usage, "cost", None)
    try:
        reported_cost = float(reported) if reported is not None else None
    except (TypeError, ValueError):
        reported_cost = None
    return input_tokens, output_tokens, cached, reported_cost, tier


class _HeldEmbedding(BaseModel):
    """Embedding usage held below one microdollar for one payer."""

    scope: MemoryScope
    cost_context: TrialCostContext | None
    model: str = ""
    base_url: str | None = None
    tokens: int = 0
    cost: float = 0.0


class MemoryUsageSink:
    """Where one Graphiti client reports what its model calls used.

    ``bind`` names the memory scope the client serves; calls before that
    cannot be attributed to anyone and are dropped with a warning. A client
    serves one graph, and a graph belongs to one account (and expert), so the
    first scope bound is the right one for the client's life.
    """

    def __init__(self, group_id: str, *, execution_path: str = "sync") -> None:
        self.group_id = group_id
        self.execution_path = execution_path
        self._scope: MemoryScope | None = None
        self._warned = False
        # Sub-microdollar embedding cost, held per payer (account, expert and
        # trial generation) so a shared graph's members never pay for, or
        # lose, each other's fractions.
        self._held: dict[
            tuple[str, str | None, TrialCostContext | None], _HeldEmbedding
        ] = {}

    def bind(self, scope: MemoryScope) -> None:
        if scope.group_id != self.group_id:
            logger.error(
                "Memory usage sink for graph %s was given scope for graph %s; "
                "ignoring it",
                self.group_id[:16],
                scope.group_id[:16],
            )
            return
        self._scope = scope

    @property
    def scope(self) -> MemoryScope | None:
        return self._scope

    def report(
        self,
        kind: MemoryCallKind,
        *,
        model: str,
        base_url: str | None,
        input_tokens: int,
        output_tokens: int = 0,
        cache_read_tokens: int = 0,
        discount: float = 0.0,
        reported_cost: float | None = None,
    ) -> None:
        """Record a call from synchronous code (graphiti's token tracker):
        the cost row is written by a background task on the running loop."""
        if input_tokens <= 0 and output_tokens <= 0:
            return
        coro = self.report_async(
            kind,
            model=model,
            base_url=base_url,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            discount=discount,
            reported_cost=reported_cost,
        )
        try:
            spawn_background_task(coro, name=f"memory-usage-{kind}")
        except RuntimeError:
            coro.close()
            logger.warning("No running loop to record memory %s usage", kind)

    async def report_async(
        self,
        kind: MemoryCallKind,
        *,
        model: str,
        base_url: str | None,
        input_tokens: int,
        output_tokens: int = 0,
        cache_read_tokens: int = 0,
        discount: float = 0.0,
        reported_cost: float | None = None,
        accumulate: bool = True,
    ) -> None:
        """Record a call: one cost row, charged to the scope's account and
        expert. Never raises."""
        scope = _billing_scope.get() or self._scope
        if scope is None:
            if not self._warned:
                self._warned = True
                logger.warning(
                    "Memory usage for graph %s has no scope bound; its "
                    "model calls are not being metered",
                    self.group_id[:16],
                )
            return
        if input_tokens <= 0 and output_tokens <= 0:
            return
        provider = provider_for(base_url)
        cost = cost_usd_for(
            kind,
            provider=provider,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            discount=discount,
            reported_cost=reported_cost,
        )
        if accumulate and kind == "embedding" and cost is not None:
            try:
                cost_context = get_trial_cost_context(scope.owner_user_id)
            except ValueError:
                logger.warning(
                    "Memory embedding usage for graph %s ran under another "
                    "user's cost context; not metered",
                    self.group_id[:16],
                )
                return
            # No await between taking the balance and adding to it.
            flushed = self._accumulate_embedding(
                model, base_url, input_tokens, cost, scope, cost_context
            )
            if flushed is None:
                return
            input_tokens, cost = flushed
        cached = max(0, cache_read_tokens)
        try:
            await persist_and_record_usage(
                session=None,
                user_id=scope.owner_user_id,
                prompt_tokens=max(0, input_tokens - cached),
                completion_tokens=output_tokens,
                cache_read_tokens=cached,
                log_prefix=f"[memory:{kind}]",
                cost_usd=cost,
                model=model,
                provider=provider,
                block_name_override=_BLOCK_NAMES[kind],
                extra_metadata={"source": "memory", "memory_call": kind},
                skip_daily=True,
                expert_id=scope.expert_id,
                execution_path=self.execution_path,
            )
        except Exception:
            logger.warning(
                "Failed to record memory %s usage for graph %s",
                kind,
                self.group_id[:16],
                exc_info=True,
            )

    def _accumulate_embedding(
        self,
        model: str,
        base_url: str | None,
        tokens: int,
        cost: float,
        scope: MemoryScope,
        cost_context: TrialCostContext | None,
    ) -> tuple[int, float] | None:
        """Hold sub-microdollar embedding cost until it rounds to a charge.
        The balance is the payer's own: it is keyed by account, expert and
        cost context, and a charge never touches another payer's."""
        key = (scope.owner_user_id, scope.expert_id, cost_context)
        held = self._held.get(key)
        if held is None:
            held = self._held[key] = _HeldEmbedding(
                scope=scope, cost_context=cost_context
            )
        held.tokens += tokens
        held.cost += cost
        held.model = model
        held.base_url = base_url
        held.scope = scope
        micro = usd_to_microdollars(held.cost) or 0
        if micro < 1:
            return None
        charged = micro / MICRODOLLARS_PER_USD
        flushed = (held.tokens, charged)
        held.tokens = 0
        held.cost -= charged
        return flushed

    async def flush_embeddings(self) -> None:
        """Record every payer's embedding tokens still held below one
        microdollar, each under its own account, expert and cost context."""
        taken = [h for h in self._held.values() if h.tokens > 0]
        self._held = {}
        for held in taken:
            with using_billing_scope(held.scope):
                if held.cost_context is not None:
                    flush_context = restore_cost_context(
                        held.scope.owner_user_id, held.cost_context
                    )
                else:
                    # Accrued with no captured context: do not let the
                    # caller's generation tag it.
                    flush_context = clear_cost_context()
                with flush_context:
                    await self._report_flushed_embedding(
                        held.model, held.base_url, held.tokens, held.cost
                    )

    async def _report_flushed_embedding(
        self,
        model: str,
        base_url: str | None,
        tokens: int,
        cost: float,
    ) -> None:
        await self.report_async(
            "embedding",
            model=model,
            base_url=base_url,
            input_tokens=tokens,
            reported_cost=cost if cost > 0 else None,
            accumulate=False,
        )


class MeteredTokenTracker(TokenUsageTracker):
    """graphiti's per-client token tracker, reporting each call as it lands.

    The LLM client calls ``record`` once per successful ``generate_response``;
    the tokens are also kept in the tracker as usual.
    """

    def __init__(
        self, sink: MemoryUsageSink, *, model: str, base_url: str | None
    ) -> None:
        super().__init__()
        self._sink = sink
        self._model = model
        self._base_url = base_url

    def record(
        self, prompt_name: str | None, input_tokens: int, output_tokens: int
    ) -> None:
        # Usage is reported from each raw provider response, including
        # attempts graphiti later rejects. The tracker only keeps stats.
        super().record(prompt_name, input_tokens, output_tokens)


class MeteredOpenAIEmbedder(OpenAIEmbedder):
    """``OpenAIEmbedder`` that reports the tokens each embedding call used."""

    usage_sink: MemoryUsageSink | None = None

    async def _embed(self, input_data: Any) -> Any:
        result = await self.client.embeddings.create(
            input=input_data, model=self.config.embedding_model
        )
        sink = self.usage_sink
        usage = getattr(result, "usage", None)
        if sink is not None and usage is not None:
            tokens = getattr(usage, "prompt_tokens", None)
            if tokens is None:
                tokens = getattr(usage, "total_tokens", 0)
            sink.report(
                "embedding",
                model=str(self.config.embedding_model),
                base_url=self.config.base_url,
                input_tokens=int(tokens or 0),
            )
        return result

    async def create(self, input_data: Any) -> list[float]:
        result = await self._embed(input_data)
        return result.data[0].embedding[: self.config.embedding_dim]

    async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        result = await self._embed(input_data_list)
        return [e.embedding[: self.config.embedding_dim] for e in result.data]


async def report_rerank(
    sink: MemoryUsageSink | None,
    *,
    model: str,
    base_url: str | None,
    responses: list[Any],
) -> None:
    """Record one rerank pass: its classifier responses' tokens, summed into a
    single row so a 40-candidate rerank is one row, not forty."""
    if sink is None:
        return
    input_tokens = 0
    output_tokens = 0
    cache_read_tokens = 0
    reported_cost = 0.0
    saw_cost = False
    for response in responses:
        if response is None:
            continue
        prompt, completion, cached, cost, _tier = usage_from_response(response)
        input_tokens += prompt
        output_tokens += completion
        cache_read_tokens += cached
        if cost is not None:
            reported_cost += cost
            saw_cost = True
    sink.report(
        "rerank",
        model=model,
        base_url=base_url,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        reported_cost=reported_cost if saw_cost else None,
    )


__all__ = [
    "MemoryUsageSink",
    "MeteredOpenAIEmbedder",
    "MeteredTokenTracker",
    "cost_usd_for",
    "provider_for",
    "using_billing_scope",
    "report_rerank",
    "usage_from_response",
]
