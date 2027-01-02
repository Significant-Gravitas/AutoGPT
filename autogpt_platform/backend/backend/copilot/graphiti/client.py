"""Graphiti client management with per-group_id isolation and LRU caching."""

import asyncio
import functools
import hashlib
import logging
import re
import weakref

from cachetools import TTLCache

from .config import graphiti_config

logger = logging.getLogger(__name__)

_GROUP_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]+$")
_MAX_GROUP_ID_LEN = 128


# Graphiti clients wrap redis.asyncio connections whose internal Futures are
# pinned to the event loop they were first used on. The CoPilot executor runs
# one asyncio loop per worker thread, so a process-wide client cache would
# hand a loop-1-bound connection to a task running on loop 2 → RuntimeError
# "got Future attached to a different loop". Scope the cache, and the
# builds in flight, per running loop so each loop gets its own clients.
class _LoopState:
    __slots__ = ("cache", "building", "indexed")

    def __init__(self) -> None:
        self.cache: TTLCache = _EvictingTTLCache(
            maxsize=graphiti_config.client_cache_maxsize,
            ttl=graphiti_config.client_cache_ttl,
        )
        # The client being built for each group_id that missed the cache, so
        # concurrent callers share one build (see ``get_graphiti_client``).
        self.building: dict[str, asyncio.Task] = {}
        # group_ids whose indices this loop has already ensured. Unbounded
        # but one short string per group actually *written* to, which is a
        # far smaller set than the user base — see ``ensure_indices_once``.
        self.indexed: set[str] = set()


_loop_state: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _LoopState]" = (
    weakref.WeakKeyDictionary()
)


def _get_loop_state() -> _LoopState:
    loop = asyncio.get_running_loop()
    state = _loop_state.get(loop)
    if state is None:
        state = _LoopState()
        _loop_state[loop] = state
    return state


def _derive_prefixed_group_id(raw_id: str, *, prefix: str, id_label: str) -> str:
    """Derive a deterministic, injection-safe group_id from an entity id.

    Strips to ``[a-zA-Z0-9_-]``, enforces max length, and applies the
    tier ``prefix`` (``user_`` / ``team_`` / ``org_``). Raises if
    sanitization changed the input so a tenant id can never silently
    collapse into a different tenant's namespace.
    """
    if not raw_id:
        raise ValueError(f"{id_label} must be non-empty to derive group_id")

    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", raw_id)[:_MAX_GROUP_ID_LEN]
    if not safe_id:
        raise ValueError(
            f"{id_label} '{raw_id[:32]}...' yields empty group_id after sanitization"
        )

    if safe_id != raw_id:
        raise ValueError(
            f"{id_label} contains invalid characters for group_id derivation "
            f"(original length={len(raw_id)}, sanitized='{safe_id[:32]}'). "
            f"Only [a-zA-Z0-9_-] are allowed."
        )

    group_id = f"{prefix}{safe_id}"
    if not _GROUP_ID_PATTERN.match(group_id):
        raise ValueError(f"Generated group_id '{group_id}' fails validation")

    return group_id


def derive_group_id(user_id: str) -> str:
    """Derive the personal-tier group_id (``user_<id>``) for a user.

    THE chokepoint for personal memory isolation — FalkorDB database
    name + Redisearch tag filter both key off this value.
    """
    return _derive_prefixed_group_id(user_id, prefix="user_", id_label="user_id")


def derive_team_group_id(team_id: str) -> str:
    """Derive the team-tier group_id (``team_<id>``) for a team."""
    return _derive_prefixed_group_id(team_id, prefix="team_", id_label="team_id")


def derive_org_group_id(org_id: str) -> str:
    """Derive the org-tier group_id (``org_<id>``) for an organization."""
    return _derive_prefixed_group_id(org_id, prefix="org_", id_label="org_id")


def derive_memory_group_id(
    user_id: str, expert_id: str | None = None, organization_id: str | None = None
) -> str:
    """Derive the Graphiti namespace for an Otto or expert session.

    Explicit organization scopes include owner, organization and optional expert.
    The canonical None organization preserves the original personal namespaces:
    user_<user_id> and the existing digest of a globally unique expert ID.
    Runtime boundaries normalize saved organization IDs before deriving a group.
    """
    user_group_id = derive_group_id(user_id)
    if organization_id is not None:
        derive_org_group_id(organization_id)
        if expert_id is not None:
            derive_memory_group_id(user_id, expert_id)
        identity = repr((user_id, organization_id, expert_id)).encode()
        return f"private_{hashlib.sha256(identity).hexdigest()}"
    if expert_id is None:
        return user_group_id
    if not expert_id:
        raise ValueError("expert_id must be non-empty to derive memory group_id")

    safe_expert_id = re.sub(r"[^a-zA-Z0-9_-]", "", expert_id)
    if not safe_expert_id:
        raise ValueError(
            f"expert_id '{expert_id[:32]}...' yields empty group_id after sanitization"
        )
    if safe_expert_id != expert_id:
        raise ValueError(
            "expert_id contains invalid characters for group_id derivation "
            f"(original length={len(expert_id)}, "
            f"sanitized='{safe_expert_id[:32]}'). "
            "Only [a-zA-Z0-9_-] are allowed."
        )

    scope_digest = hashlib.sha256(expert_id.encode()).hexdigest()
    return f"expert_{scope_digest}"


def derive_memory_scope_key(
    user_id: str, expert_id: str | None = None, organization_id: str | None = None
) -> str:
    """Stable internal key for queues, locks, and background markers.

    Otto keeps the legacy raw user key where existing Redis contracts use
    it. Expert scopes use the same opaque ID as their Graphiti namespace.
    """
    if expert_id is None and organization_id is None:
        # Validate the opaque user ID while preserving the legacy raw Redis key.
        derive_group_id(user_id)
        return user_id
    return derive_memory_group_id(user_id, expert_id, organization_id)


def _close_client_driver(client) -> None:
    """Best-effort close of a Graphiti client's graph driver.

    Called on cache eviction (TTL expiry or manual pop) to prevent
    leaked FalkorDB connections.  Runs the async ``driver.close()``
    in a fire-and-forget task if an event loop is running, otherwise
    logs and moves on.
    """
    driver = getattr(client, "graph_driver", None) or getattr(client, "driver", None)
    if driver is None or not hasattr(driver, "close"):
        return

    try:
        loop = asyncio.get_running_loop()
        loop.create_task(driver.close())
    except RuntimeError:
        logger.debug("No running event loop — skipping driver.close() on eviction")


class _EvictingTTLCache(TTLCache):
    """TTLCache that closes Graphiti drivers on TTL expiry and capacity eviction.

    Overrides ``expire()`` (not ``__delitem__``) per cachetools maintainer
    guidance — ``expire()`` is the only hook that fires for TTL-expired items
    since the internal expiry path uses ``Cache.__delitem__`` directly,
    bypassing subclass overrides.  ``popitem()`` handles capacity eviction.
    See https://github.com/tkem/cachetools/issues/205.
    """

    def expire(self, time=None):
        expired = super().expire(time)
        for _key, client in expired:
            _close_client_driver(client)
        return expired

    def popitem(self):
        key, client = super().popitem()
        _close_client_driver(client)
        return key, client


def _get_cache() -> TTLCache:
    """Return the client cache for the current running event loop."""
    return _get_loop_state().cache


def _build_llm_config():
    """Shared ``LLMConfig`` for graphiti's LLM + cross-encoder paths."""
    from graphiti_core.llm_client import LLMConfig

    return LLMConfig(
        api_key=graphiti_config.resolve_llm_api_key(),
        model=graphiti_config.llm_model,
        small_model=graphiti_config.llm_model,  # avoid gpt-4.1-nano dedup hallucination (#760)
        base_url=graphiti_config.resolve_llm_base_url(),
    )


def _new_llm_client():
    """The memory LLM client on the configured provider (default tier)."""
    if graphiti_config.llm_provider == "anthropic":
        from graphiti_core.llm_client.anthropic_client import AnthropicClient

        return AnthropicClient(config=_build_llm_config())
    from .llm_client import GraphitiOpenAIClient

    return GraphitiOpenAIClient(config=_build_llm_config())


def _usage_provider() -> str | None:
    """The cost row's provider for the memory LLM: Anthropic's own API has no
    base URL to tell it apart by, so it is named; the OpenAI-compatible path
    derives its label from the endpoint (``None``)."""
    return "anthropic" if graphiti_config.llm_provider == "anthropic" else None


def _build_graphiti(
    group_id: str,
    llm_client,
    *,
    graph_driver,
    embedder=None,
    cross_encoder=None,
    scope=None,
    execution_path: str = "sync",
):
    """Construct a ``Graphiti`` instance on ``graph_driver``, the group's graph.

    Pure factory: no caching, no I/O. Callers decide whether to memoize.
    ``llm_client`` lets the caller pick the LLM-tier behavior (sync vs
    flex) without disturbing the embedder + cross-encoder defaults.
    ``graph_driver`` is required: building its client does network I/O, so
    production callers build it off the event loop
    (``falkordb_driver.connect_driver``) before calling this.

    The embedder / cross-encoder overrides exist so integration tests can
    substitute individual boundaries (and pass a driver bound to a scratch
    database) while still building the client through THIS function. One
    construction site means a kwarg added here reaches the tests too,
    instead of silently drifting from a hand-mirrored copy. Production passes
    neither; each defaults to the real component. ``group_id`` is not
    consulted (the driver names the graph); ``llm_client`` is wrapped in
    ``recall_ingest.ForgetAwareLLMClient``.

    The client carries a ``usage_sink`` (``usage.MemoryUsageSink``) that its
    extraction, embedding and rerank calls report to. ``scope`` binds it to
    the account and expert the graph belongs to; a caller that has none here
    binds it later (``get_graphiti_client(..., scope=...)``).
    """
    from graphiti_core import Graphiti
    from graphiti_core.embedder import OpenAIEmbedderConfig
    from graphiti_core.llm_client import LLMConfig

    from .anthropic_reranker import AnthropicRerankerClient
    from .recall_ingest import ForgetAwareLLMClient
    from .reranker import CompatOpenAIRerankerClient
    from .usage import (
        MemoryUsageSink,
        MeteredOpenAIEmbedder,
        MeteredTokenTracker,
        meter_anthropic_messages,
    )

    sink = MemoryUsageSink(group_id, execution_path=execution_path)
    if scope is not None:
        sink.bind(scope)
    llm_config = getattr(llm_client, "config", None)
    # Wrapped below, and the wrapper shares this tracker.
    llm_client.token_tracker = MeteredTokenTracker(
        sink,
        model=getattr(llm_config, "model", None) or graphiti_config.llm_model,
        base_url=getattr(llm_config, "base_url", None),
        provider=_usage_provider(),
        report=graphiti_config.llm_provider != "anthropic",
    )
    if graphiti_config.llm_provider == "anthropic":
        meter_anthropic_messages(
            llm_client,
            sink,
            model=getattr(llm_config, "model", None) or graphiti_config.llm_model,
            provider=_usage_provider(),
        )

    if embedder is None:
        embedder_config = OpenAIEmbedderConfig(
            api_key=graphiti_config.resolve_embedder_api_key(),
            embedding_model=graphiti_config.embedder_model,
            base_url=graphiti_config.resolve_embedder_base_url(),
        )
        embedder = MeteredOpenAIEmbedder(config=embedder_config)
        embedder.usage_sink = sink

    # P-1.4: cross-encoder reranker for warm-context retrieval.
    # Runs concurrent boolean-classifier prompts (one per candidate
    # edge) and uses log-probabilities to rank. Costs one small call per
    # candidate (up to 2 * context_max_facts) on the reranker model
    # (gpt-6-luna by default) per session-start search; through OpenRouter
    # the model is sent as a variant (``resolve_reranker_model``). The Compat
    # subclass fixes the stock client's max_tokens=1, which OpenAI-compatible
    # upstreams now reject with a 400 (minimum is 16).
    if cross_encoder is None:
        reranker_config = LLMConfig(
            api_key=graphiti_config.resolve_llm_api_key(),
            model=graphiti_config.resolve_reranker_model(),
            base_url=graphiti_config.resolve_llm_base_url(),
        )
        cross_encoder = (
            AnthropicRerankerClient(config=reranker_config)
            if graphiti_config.llm_provider == "anthropic"
            else CompatOpenAIRerankerClient(config=reranker_config)
        )
        cross_encoder.usage_sink = sink
        cross_encoder.usage_provider = _usage_provider()

    graphiti = Graphiti(
        llm_client=ForgetAwareLLMClient(llm_client),
        embedder=embedder,
        cross_encoder=cross_encoder,
        graph_driver=graph_driver,
        max_coroutines=graphiti_config.semaphore_limit,
    )
    graphiti.usage_sink = sink  # pyright: ignore[reportAttributeAccessIssue]
    return graphiti


def bind_usage_scope(client, scope) -> None:
    """Tell a client's usage sink whose graph it serves, so its model calls
    are metered to that account (and expert). A no-op for a client built
    without a sink (a test double) or a call with no scope."""
    sink = getattr(client, "usage_sink", None)
    if scope is not None and sink is not None and hasattr(sink, "bind"):
        sink.bind(scope)


async def get_graphiti_client(group_id: str, scope=None):
    """Return a Graphiti client scoped to the given group_id.

    Each group_id gets its own ``Graphiti`` instance to prevent the
    ``self.driver`` mutation race condition when different groups are
    accessed concurrently.  Instances are cached with a TTL to bound
    memory usage.

    A miss builds the client in a task of its own that every concurrent
    caller for the group awaits, so a group is built once. The build runs
    off the event loop (``_new_graphiti_client``), which keeps a slow or
    unreachable server from stalling the loop, and nothing is locked across
    groups meanwhile. A caller that stops waiting (a cancelled warm context
    refresh) leaves the build running: it caches the client when it
    finishes, or fails at the short probe deadline
    (``falkordb_socket_connect_timeout``), and the next call starts afresh.

    ``scope`` (the ``MemoryScope`` whose graph this is) is what the client's
    memory model calls are metered to; pass it wherever the caller has one.

    Returns a ``graphiti_core.Graphiti`` instance.
    """
    client = await _cached_or_built_client(group_id)
    bind_usage_scope(client, scope)
    return client


async def _cached_or_built_client(group_id: str):
    state = _get_loop_state()
    client = state.cache.get(group_id)
    if client is not None:
        return client
    building = state.building.get(group_id)
    if building is None:
        building = asyncio.create_task(
            _build_cached_client(state, group_id),
            name=f"graphiti-client-{group_id[:16]}",
        )
        state.building[group_id] = building
        building.add_done_callback(functools.partial(_built, state, group_id))
    return await asyncio.shield(building)


async def _build_cached_client(state: _LoopState, group_id: str):
    from .falkordb_connect import build_off_loop

    client = await build_off_loop(functools.partial(_new_graphiti_client, group_id))
    state.cache[group_id] = client
    return client


def _new_graphiti_client(group_id: str):
    """The group's client on the default LLM tier, built on the calling
    thread. Blocking: its FalkorDB client probes the server
    (``falkordb_connect.new_falkordb_client``) and each OpenAI client loads
    its TLS roots, hundreds of milliseconds between them. Made off the loop,
    the driver schedules no index build, which its default skips anyway."""
    from .falkordb_connect import new_falkordb_client
    from .falkordb_driver import AutoGPTFalkorDriver

    driver = AutoGPTFalkorDriver(falkor_db=new_falkordb_client(), database=group_id)
    return _build_graphiti(group_id, _new_llm_client(), graph_driver=driver)


def _built(state: _LoopState, group_id: str, task: asyncio.Task) -> None:
    """Forget a finished build. A failure was raised to every caller still
    waiting; reading it here keeps asyncio from reporting it again when no
    caller was left."""
    state.building.pop(group_id, None)
    if not task.cancelled() and task.exception() is not None:
        logger.debug("Graphiti client build failed for %s", group_id[:16])


async def ensure_indices_once(group_id: str, client) -> None:
    """Build a graph's indices the first time this loop writes to it.

    ``AutoGPTFalkorDriver`` defaults to ``build_indices=False`` so that
    constructing a driver can never materialize a graph (see its docstring —
    an init-time ``CREATE INDEX`` is what produced ~13.7k empty graphs in
    prod). Write paths call this instead: the graph is about to exist
    anyway, so indexing it is free of that hazard.

    Idempotent and best-effort. Memoized per event loop, so a graph is
    indexed once per worker rather than on every episode. A failure here
    must not fail the write, so it is logged and swallowed — the next
    write for this group retries.
    """
    state = _get_loop_state()
    if group_id in state.indexed:
        return

    driver = getattr(client, "graph_driver", None) or getattr(client, "driver", None)
    if driver is None:
        return

    try:
        await driver.ensure_indices()
    except Exception:
        logger.warning(
            "Index creation failed for group %s — memory writes continue "
            "unindexed; will retry on next write",
            group_id[:16],
            exc_info=True,
        )
        return

    state.indexed.add(group_id)


async def make_flex_graphiti_client(group_id: str, scope=None):
    """Return a fresh Graphiti client whose LLM calls run on the flex tier.

    NOT cached: nightly community rebuild is the only caller today and
    runs once a week per user. The returned client owns its own
    FalkorDB driver — the caller is responsible for closing it via
    ``close_graphiti_client(...)`` when the rebuild finishes, otherwise
    the connection lingers until the process exits.

    Transport veto: the OpenAI ``service_tier="flex"`` parameter only
    delivers the ~50% discount through OpenRouter's pass-through to
    OpenAI / Google upstreams. Other transports (Anthropic direct,
    Claude Code subscription, local Ollama / vLLM) either ignore the
    extra_body kwarg silently or — in the local case — would dispatch
    via the OpenAI Responses API endpoint (`responses.parse`) which
    the backend doesn't speak, returning a 404 mid-rebuild. When the
    active ``TransportProfile.supports_flex_tier`` is ``False`` we
    swap in the regular cached ``OpenAIClient`` so the rebuild still
    runs — at full sync price, but it runs.
    """
    from backend.copilot.sdk.env import config as chat_cfg

    from .falkordb_driver import connect_driver
    from .flex_client import FlexOpenAIClient

    execution_path = "sync"
    if graphiti_config.llm_provider == "anthropic":
        # Anthropic has no flex tier: run the rebuild at the regular price.
        llm_client = _new_llm_client()
    elif not chat_cfg.transport.supports_flex_tier:
        from .llm_client import GraphitiOpenAIClient

        logger.info(
            "Graphiti community rebuild: flex tier not available on "
            "transport=%s; falling back to sync OpenAIClient.",
            chat_cfg.transport.name,
        )
        llm_client = GraphitiOpenAIClient(config=_build_llm_config())
    else:
        llm_client = FlexOpenAIClient(config=_build_llm_config())
        execution_path = "flex"
    return _build_graphiti(
        group_id,
        llm_client,
        graph_driver=await connect_driver(group_id),
        scope=scope,
        execution_path=execution_path,
    )


async def close_graphiti_client(client) -> None:
    """Close a Graphiti client's graph driver (best-effort).

    Safe to call on cached or uncached clients. Use after
    ``make_flex_graphiti_client`` to release the FalkorDB connection.
    """
    driver = getattr(client, "graph_driver", None) or getattr(client, "driver", None)
    if driver and hasattr(driver, "close"):
        try:
            await driver.close()
        except Exception:
            logger.debug("Failed to close graphiti driver", exc_info=True)


async def evict_client(group_id: str) -> None:
    """Remove a cached client and close its driver connection."""
    cache = _get_cache()
    # pop() may return None for expired or missing keys.
    # _EvictingTTLCache.expire() handles TTL-expired cleanup separately.
    client = cache.pop(group_id, None)
    if client is not None:
        driver = getattr(client, "graph_driver", None) or getattr(
            client, "driver", None
        )
        if driver and hasattr(driver, "close"):
            try:
                await driver.close()
            except Exception:
                logger.debug("Failed to close driver for %s", group_id, exc_info=True)
