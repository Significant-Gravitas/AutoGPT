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

import asyncio
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlparse

from graphiti_core.embedder import OpenAIEmbedder
from graphiti_core.llm_client.token_tracker import TokenUsageTracker

from backend.copilot.price_card import compute_cost_usd, price_for
from backend.copilot.token_tracking import persist_and_record_usage
from backend.util.background import spawn_background_task
from backend.util.clients import OPENROUTER_BASE_URL

from .models import bare_model

if TYPE_CHECKING:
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

# Share of the list price OpenAI's flex tier takes off (~50%, the figure
# ``community_rebuild_use_flex_tier`` is documented with). Embeddings never run
# on flex, so they get none.
_FLEX_DISCOUNT = 0.5

# The actor whose write is in flight. A shared graph's cached client cannot
# keep one bound scope: the next member would replace it. The write sets this
# for its own task, and a report snapshots it before any background persist.
_active_usage_scope: ContextVar["MemoryScope | None"] = ContextVar(
    "graphiti_active_usage_scope", default=None
)


def push_usage_scope(scope: "MemoryScope"):
    """Attribute this task's memory model calls to *scope* until reset."""
    return _active_usage_scope.set(scope)


def reset_usage_scope(token) -> None:
    _active_usage_scope.reset(token)


@contextmanager
def using_usage_scope(scope: "MemoryScope | None") -> Iterator[None]:
    """Attribute this task's memory model calls to *scope* for the block."""
    if scope is None:
        yield
        return
    token = push_usage_scope(scope)
    try:
        yield
    finally:
        reset_usage_scope(token)


def rerank_was_cancelled() -> bool:
    """True while the current task is unwinding a cancellation."""
    task = asyncio.current_task()
    return task is not None and task.cancelling() > 0


def _token_count(value: Any) -> int:
    """A usage field as a non-negative int. Non-numeric values count as 0 so
    metering never fails the model call."""
    try:
        count = int(value or 0)
    except (TypeError, ValueError):
        return 0
    return count if count > 0 else 0


def _hostname(base_url: str) -> str:
    parsed = urlparse(base_url if "://" in base_url else f"https://{base_url}")
    return (parsed.hostname or "").lower()


def provider_for(base_url: str | None) -> str:
    """The cost row's provider label for an endpoint: OpenAI itself (no base
    URL), OpenRouter, or ``custom`` for anything else (a self-hosted backend
    among them, whose calls bill nobody)."""
    if not base_url:
        return "openai"
    if base_url.rstrip("/") == OPENROUTER_BASE_URL.rstrip("/"):
        return "open_router"
    if _hostname(base_url) == "api.openai.com":
        return "openai"
    return "custom"


def cost_usd_for(
    kind: MemoryCallKind,
    *,
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    discount: float = 0.0,
) -> float | None:
    """What a call cost, or ``None`` when that cannot be known: a ``custom``
    endpoint may be a local model that bills nobody, and a model neither the
    catalog nor the embedding table prices is unknown, never zero."""
    if provider == "custom":
        return None
    if kind == "embedding":
        rate = _EMBEDDING_USD_PER_MTOK.get(model.rsplit("/", 1)[-1])
        if rate is None:
            return None
        return input_tokens * rate / 1_000_000
    # OpenRouter variants (``gpt-6-luna:nitro``) share the catalog slug.
    card = price_for(bare_model(model))
    if card is None:
        return None
    return compute_cost_usd(
        price=card,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        discount=discount,
    )


class MemoryUsageSink:
    """Where one Graphiti client reports what its model calls used.

    ``bind`` names the memory scope the client serves; calls before that
    cannot be attributed to anyone and are dropped with a warning. A personal
    graph belongs to one account, so the bound scope stays for the client's
    life. A shared graph is written by many members: ``bind`` refuses a scope
    whose group is not this graph, and the write names the actor with
    ``using_usage_scope`` so concurrent members cannot replace each other.
    """

    def __init__(self, group_id: str, execution_path: str = "sync") -> None:
        self.group_id = group_id
        self.execution_path = execution_path
        self._scope: MemoryScope | None = None
        self._warned = False

    def _scope_for_report(self) -> MemoryScope | None:
        return _active_usage_scope.get() or self._scope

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
        provider: str | None = None,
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
            provider=provider,
            scope=self._scope_for_report(),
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
        provider: str | None = None,
        scope: MemoryScope | None = None,
    ) -> None:
        """Record a call: one cost row, charged to the scope's account and
        expert. Never raises."""
        scope = scope or self._scope_for_report()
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
        provider = provider or provider_for(base_url)
        try:
            await persist_and_record_usage(
                session=None,
                user_id=scope.owner_user_id,
                prompt_tokens=input_tokens,
                completion_tokens=output_tokens,
                log_prefix=f"[memory:{kind}]",
                cost_usd=cost_usd_for(
                    kind,
                    provider=provider,
                    model=model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    discount=(
                        _FLEX_DISCOUNT
                        if self.execution_path == "flex" and kind != "embedding"
                        else 0.0
                    ),
                ),
                model=model,
                provider=provider,
                block_name_override=_BLOCK_NAMES[kind],
                extra_metadata={"source": "memory", "memory_call": kind},
                skip_daily=True,
                expert_id=scope.expert_id,
                org_id=scope.organization_id,
                execution_path=self.execution_path,
            )
        except Exception:
            logger.warning(
                "Failed to record memory %s usage for graph %s",
                kind,
                self.group_id[:16],
                exc_info=True,
            )


class MeteredTokenTracker(TokenUsageTracker):
    """graphiti's per-client token tracker, reporting each call as it lands.

    The OpenAI-compatible LLM client calls ``record`` once per successful
    ``generate_response``; the tokens are also kept in the tracker as usual.
    Anthropic's client records only after it has parsed an answer, so a
    response it rejects would go unmetered: ``report=False`` leaves that
    client to ``meter_anthropic_messages``, which reports every response.
    """

    def __init__(
        self,
        sink: MemoryUsageSink,
        *,
        model: str,
        base_url: str | None,
        provider: str | None = None,
        report: bool = True,
    ) -> None:
        super().__init__()
        self._sink = sink
        self._model = model
        self._base_url = base_url
        self._provider = provider
        self._report = report

    def record(
        self, prompt_name: str | None, input_tokens: int, output_tokens: int
    ) -> None:
        super().record(prompt_name, input_tokens, output_tokens)
        if not self._report:
            return
        self._sink.report(
            "extraction",
            model=self._model,
            base_url=self._base_url,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            provider=self._provider,
        )


def meter_anthropic_messages(
    client: Any, sink: MemoryUsageSink, *, model: str, provider: str | None
) -> None:
    """Report every response graphiti-core's Anthropic client pays for.

    The client records tokens only after it has parsed a ``tool_use`` block, and
    retries up to twice when it cannot: an empty answer, a refusal or a
    ``max_tokens`` stop is billed but never recorded. Metering
    ``messages.create`` itself reports each response's ``usage`` before any
    parsing, so a retried call is charged once per request.
    """
    messages = client.client.messages
    original = messages.create

    async def create(*args: Any, **kwargs: Any) -> Any:
        result = await original(*args, **kwargs)
        usage = getattr(result, "usage", None)
        if usage is not None:
            sink.report(
                "extraction",
                model=model,
                base_url=None,
                input_tokens=_token_count(getattr(usage, "input_tokens", 0)),
                output_tokens=_token_count(getattr(usage, "output_tokens", 0)),
                provider=provider,
            )
        return result

    messages.create = create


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
            # Not awaited: a cost write must not hold up a query embedding, and
            # a warm-context timeout must not cancel one half way.
            sink.report(
                "embedding",
                model=str(self.config.embedding_model),
                base_url=self.config.base_url,
                input_tokens=_token_count(tokens),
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
    provider: str | None = None,
    scope: "MemoryScope | None" = None,
) -> None:
    """Record one rerank pass: its classifier responses' tokens, summed into a
    single row so a 40-candidate rerank is one row, not forty."""
    if sink is None:
        return
    input_tokens = 0
    output_tokens = 0
    for response in responses:
        usage = getattr(response, "usage", None)
        if usage is None:
            continue
        input_tokens += _token_count(getattr(usage, "prompt_tokens", 0))
        output_tokens += _token_count(getattr(usage, "completion_tokens", 0))
    await sink.report_async(
        "rerank",
        model=model,
        base_url=base_url,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        provider=provider,
        scope=scope,
    )


def schedule_rerank_report(
    sink: MemoryUsageSink | None,
    *,
    model: str,
    base_url: str | None,
    responses: list[Any],
    provider: str | None = None,
) -> None:
    """Record a cancelled rerank without holding the caller on the cost write."""
    if sink is None:
        return
    coro = report_rerank(
        sink,
        model=model,
        base_url=base_url,
        responses=responses,
        provider=provider,
        scope=sink._scope_for_report(),
    )
    try:
        spawn_background_task(coro, name="memory-usage-rerank")
    except RuntimeError:
        coro.close()
        logger.warning("No running loop to record memory rerank usage")


async def report_rerank_tokens(
    sink: MemoryUsageSink | None,
    *,
    model: str,
    provider: str,
    input_tokens: int,
    output_tokens: int,
    scope: "MemoryScope | None" = None,
) -> None:
    """Record one rerank pass whose token totals the caller already summed
    (Anthropic's ``usage`` counts ``input_tokens``, not ``prompt_tokens``)."""
    if sink is None:
        return
    await sink.report_async(
        "rerank",
        model=model,
        base_url=None,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        provider=provider,
        scope=scope,
    )


def schedule_rerank_tokens(
    sink: MemoryUsageSink | None,
    *,
    model: str,
    provider: str,
    input_tokens: int,
    output_tokens: int,
) -> None:
    """Record a cancelled Anthropic rerank without holding the caller."""
    if sink is None:
        return
    coro = report_rerank_tokens(
        sink,
        model=model,
        provider=provider,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        scope=sink._scope_for_report(),
    )
    try:
        spawn_background_task(coro, name="memory-usage-rerank")
    except RuntimeError:
        coro.close()
        logger.warning("No running loop to record memory rerank usage")


__all__ = [
    "MemoryUsageSink",
    "MeteredOpenAIEmbedder",
    "MeteredTokenTracker",
    "cost_usd_for",
    "meter_anthropic_messages",
    "provider_for",
    "report_rerank",
    "report_rerank_tokens",
    "rerank_was_cancelled",
    "schedule_rerank_report",
    "schedule_rerank_tokens",
    "using_usage_scope",
]
