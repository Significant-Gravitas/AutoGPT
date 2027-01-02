"""Is memory set up to work? Plain answers for tools, logs and diagnostics.

Memory needs two AI providers on top of the graph database: an embeddings
model (OpenAI by default) for every search and every stored memory, and an
extraction model (OpenRouter by default) that turns a stored memory into
facts. With no key, or a key the provider rejects, every call fails with an
``openai.AuthenticationError``. The tools used to turn that into a generic
"temporarily unavailable", and a stored memory only failed later in a
background worker, so nothing showed that memory was broken.

This module names the cause in words an operator can act on, and a
shorter line the chat can show:

- ``embedder_setup_problem`` / ``llm_setup_problem``: a key is missing. A
  config check, no network. A custom or local server may need no key.
- ``is_rejected_key``: whether a raised exception is a provider refusing
  the key.
- ``failure_message``: the operator line for logs and the admin card.
- ``user_failure_message``: the line a memory tool gives the chat.
- ``log_ingest_failure``: one clear, rate-limited error line for the
  background worker.
- ``probe_embedder`` / ``probe_llm``: one tiny real request, cached and
  shared by concurrent callers, for diagnostics and save.
"""

import asyncio
import logging
import weakref
from collections.abc import Awaitable, Callable, Iterator
from time import monotonic
from typing import Literal, TypeVar

import anthropic
import openai

from backend.util.clients import OPENROUTER_BASE_URL
from backend.util.llm.provider_billing import is_provider_out_of_credits
from backend.util.llm.provider_names import is_one_of

from .config import graphiti_config

logger = logging.getLogger(__name__)

# The same refusals from either SDK the memory LLM may run on.
_AUTHENTICATION_ERRORS = (openai.AuthenticationError, anthropic.AuthenticationError)
_STATUS_ERRORS = (openai.APIStatusError, anthropic.APIStatusError)
_StatusError = openai.APIStatusError | anthropic.APIStatusError

# The resolvers in ``config.py`` read these in this order, so a rejected key
# is only fixed by changing the first one that is set.
EMBEDDER_KEY_HINT = (
    "GRAPHITI_EMBEDDER_API_KEY, else CHAT_OPENAI_API_KEY, else OPENAI_API_KEY "
    "(the first one that is set is used)"
)
LLM_KEY_HINT = (
    "GRAPHITI_LLM_API_KEY, else CHAT_API_KEY, else OPEN_ROUTER_API_KEY "
    "(the first one that is set is used; with GRAPHITI_LLM_PROVIDER=anthropic: "
    "GRAPHITI_LLM_API_KEY, else ANTHROPIC_API_KEY)"
)

MISSING_EMBEDDER_KEY = (
    "Memory is not set up: there is no API key for the embeddings model, so "
    f"nothing can be saved or searched. Set {EMBEDDER_KEY_HINT} and restart "
    "the process that runs memory, or point GRAPHITI_EMBEDDER_BASE_URL at a "
    "local embeddings server."
)
MISSING_LLM_KEY = (
    "Memory is not set up: there is no API key for the model that extracts "
    f"facts from saved memories. Set {LLM_KEY_HINT} and restart the process "
    "that runs memory."
)
REJECTED_KEY = (
    "Memory is not working: the AI provider rejected the API key (401). "
    f"Check {EMBEDDER_KEY_HINT} and {LLM_KEY_HINT}, then restart the process "
    "that runs memory."
)
NO_CREDIT = (
    "Memory is not working: the AI provider's account has no credit left, or "
    "reached its spending limit. Check the accounts behind the embeddings key "
    f"({EMBEDDER_KEY_HINT}) and the extraction key ({LLM_KEY_HINT})."
)
REQUEST_REFUSED = (
    "Memory is not working: the AI provider refused a request (403). The key may "
    "not be allowed to use the model, its spending limit may be used up, or the "
    f"provider blocked this memory's text. Check {EMBEDDER_KEY_HINT} and "
    f"{LLM_KEY_HINT}."
)
MODEL_NOT_FOUND = (
    "Memory is not working: the AI provider does not have the configured model, "
    "or its address is wrong (404). Check GRAPHITI_EMBEDDER_MODEL and "
    "GRAPHITI_EMBEDDER_BASE_URL, and GRAPHITI_LLM_MODEL and "
    "GRAPHITI_LLM_BASE_URL."
)
GENERIC_UNAVAILABLE = "Memory is temporarily unavailable."
USER_NOT_SET_UP = "Memory isn't set up. Ask whoever runs this instance to finish setup."
USER_KEY_REJECTED = (
    "Memory isn't working. Ask whoever runs this instance to check the keys."
)
USER_NO_CREDIT = (
    "Memory isn't working: the AI provider's account has no credit left, or "
    "reached its spending limit. Ask whoever runs this instance to check it."
)
USER_MODEL_NOT_ALLOWED = (
    "Memory isn't working: the key isn't allowed to use the model memory needs, "
    "or its spending limit is used up. Ask whoever runs this instance to check "
    "the keys."
)
USER_MODEL_NOT_FOUND = (
    "Memory isn't working: the AI provider doesn't have the model memory is set "
    "to use, or its address is wrong. Ask whoever runs this instance to check "
    "the memory settings."
)
USER_REQUEST_NOT_TAKEN = (
    "Memory isn't working: the AI provider refuses its requests, which usually "
    "means the model is set wrong. Ask whoever runs this instance to check the "
    "memory settings."
)

# How long a repeated failure stays quiet in the logs.
_LOG_INTERVAL_SECONDS = 600.0
# How long a probe result is reused, so a diagnostics page refreshed in a
# loop does not bill an embedding per refresh.
_PROBE_TTL_SECONDS = 60.0
_PROBE_TIMEOUT_SECONDS = 8.0

# "refused" is any answer but a rejected key (401): the service is there and said
# no. "unreachable" is no answer at all.
ProbeStatus = Literal["ok", "missing_key", "rejected", "refused", "unreachable"]

# What a provider's refusal means for whoever runs the instance. Its own text
# stays out: it can quote the key or the request.
_REFUSALS = {
    400: "it does not take memory's requests; the model name may be wrong",
    402: "the account has no credit left, or reached its spending limit",
    403: "the key is not allowed to use this model, or its spending limit is used up",
    404: "it does not have this model, or the address is wrong",
    429: "there were too many requests, or the quota is used up",
}
_OWN_PROBLEM = "it has a problem of its own"
# The same for an answer that failed after the request was taken.
_FAILED_ANSWERS = {
    "rate_limit_exceeded": _REFUSALS[429],
    "content_filter": "its content filter stopped the answer",
}
# The refusals that waiting does not fix: the ingest worker would drop the
# memory, so a save says so instead. The others may pass, and are queued. A 400
# is one because the check sends the same kind of request as extraction: OpenRouter
# answers it for a model it does not have. Only the check's own fixed sentence is
# judged here, never someone's memory, so one memory the provider will not take
# stops no other save.
_LASTING_REFUSALS = {
    400: USER_REQUEST_NOT_TAKEN,
    402: USER_NO_CREDIT,
    403: USER_MODEL_NOT_ALLOWED,
    404: USER_MODEL_NOT_FOUND,
}
# The same for the ingest log, which can name the settings. Not a 400: there it
# can be about that one memory's text.
_LOGGED_REFUSALS = {402: NO_CREDIT, 403: REQUEST_REFUSED, 404: MODEL_NOT_FOUND}
# OpenRouter's 402 for too many requests at once on a small balance. It clears
# as they finish. https://openrouter.ai/docs/api_reference/limits
_IN_FLIGHT_BUDGET = "openrouter_in_flight_budget"


def embedder_setup_problem() -> str | None:
    """Why embeddings cannot work, or None.

    A missing key only matters when the embedder talks to OpenAI directly:
    a custom base URL (a local server) may not need one.
    """
    if graphiti_config.resolve_embedder_api_key():
        return None
    if graphiti_config.resolve_embedder_base_url():
        return None
    return MISSING_EMBEDDER_KEY


def llm_setup_problem() -> str | None:
    """Why fact extraction cannot work, or None.

    A missing key only matters when extraction talks to Anthropic or to
    OpenRouter directly: a custom or local server may not need one.
    """
    if graphiti_config.resolve_llm_api_key():
        return None
    if (
        graphiti_config.llm_provider != "anthropic"
        and graphiti_config.resolve_llm_base_url() != OPENROUTER_BASE_URL
    ):
        return None
    return MISSING_LLM_KEY


def setup_problem() -> str | None:
    """The first setup problem that stops memory, or None."""
    return embedder_setup_problem() or llm_setup_problem()


def is_rejected_key(exc: BaseException) -> bool:
    """True when ``exc``, or anything it was raised from, is a provider
    answering 401 to the key."""
    return any(isinstance(e, _AUTHENTICATION_ERRORS) for e in _chain(exc))


def _chain(exc: BaseException) -> Iterator[BaseException]:
    """``exc`` and everything it was raised from, outermost first."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        yield current
        seen.add(id(current))
        current = current.__cause__ or current.__context__


def _is_in_flight_budget(exc: _StatusError) -> bool:
    metadata = exc.body.get("metadata") if isinstance(exc.body, dict) else None
    return (
        isinstance(metadata, dict) and metadata.get("limit_source") == _IN_FLIGHT_BUDGET
    )


def _lasting_refusal(exc: _StatusError) -> int | None:
    """The HTTP status that names a refusal waiting does not fix, or None. An
    empty account is a 402, also when OpenAI sends it as a 429."""
    if _is_in_flight_budget(exc):
        return None
    if is_provider_out_of_credits(exc):
        return 402
    return exc.status_code if exc.status_code in _LASTING_REFUSALS else None


def _logged_refusal(exc: BaseException) -> str | None:
    """The operator line for a refusal waiting does not fix, or None."""
    if is_rejected_key(exc):
        return REJECTED_KEY
    for error in _chain(exc):
        if isinstance(error, _STATUS_ERRORS):
            code = _lasting_refusal(error)
            return None if code is None else _LOGGED_REFUSALS.get(code)
    return None


def failure_message(exc: BaseException | None = None) -> str:
    """The operator message for a failed memory call: the config problem if
    there is one, the refusal if ``exc`` is one waiting does not fix, else
    the generic line."""
    problem = setup_problem()
    if problem is not None:
        return problem
    refusal = _logged_refusal(exc) if exc is not None else None
    return refusal or GENERIC_UNAVAILABLE


def user_setup_problem() -> str | None:
    """The chat line when memory is not set up, or None."""
    if setup_problem() is None:
        return None
    return USER_NOT_SET_UP


def user_failure_message(exc: BaseException | None = None) -> str:
    """The chat line for a failed search or forget. Both need only the
    embeddings key, so a missing extraction key is not why. Setting names stay
    in logs and on the admin card."""
    if embedder_setup_problem() is not None:
        return USER_NOT_SET_UP
    if exc is not None and is_rejected_key(exc):
        return USER_KEY_REJECTED
    return GENERIC_UNAVAILABLE


_last_logged: dict[str, float] = {}


def _quiet(key: str, now: float) -> bool:
    last = _last_logged.get(key)
    if last is not None and now - last < _LOG_INTERVAL_SECONDS:
        return True
    _last_logged[key] = now
    return False


def log_ingest_failure(exc: BaseException) -> None:
    """One plain error line for a key, credit or model problem, at most once
    per interval.

    Other failures are left to the caller's own warning.
    """
    message = failure_message(exc)
    if message == GENERIC_UNAVAILABLE or _quiet(message, monotonic()):
        return
    logger.error("Memory ingestion is failing: %s", message)


def log_startup_problem() -> None:
    """Log a missing key once when the process that runs memory starts."""
    problem = setup_problem()
    if problem is not None and not _quiet(problem, monotonic()):
        logger.error("Memory will not work: %s", problem)


class ProbeResult:
    __slots__ = ("status", "message", "checked_at", "lasting_refusal")

    def __init__(
        self,
        status: ProbeStatus,
        message: str | None,
        checked_at: float,
        lasting_refusal: int | None = None,
    ):
        self.status = status
        self.message = message
        self.checked_at = checked_at
        self.lasting_refusal = lasting_refusal


def user_save_problem(result: ProbeResult) -> str | None:
    """The chat line when this answer means a saved memory would be lost, or
    None."""
    if result.status == "rejected":
        return USER_KEY_REJECTED
    if result.status != "refused" or result.lasting_refusal is None:
        return None
    return _LASTING_REFUSALS[result.lasting_refusal]


_probe_cache: ProbeResult | None = None
_llm_probe_cache: ProbeResult | None = None
# Each copilot worker runs its own event loop. An asyncio.Lock binds to the
# loop that first contends it, so a process-global lock raises RuntimeError
# on the next worker. Keep one lock per running loop.
_probe_locks: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
    weakref.WeakKeyDictionary()
)
_llm_probe_locks: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
    weakref.WeakKeyDictionary()
)

_T = TypeVar("_T")
# Close is bounded even after the probe budget is spent, so a stuck client
# cannot hold the diagnostics request open.
_CLEANUP_TIMEOUT_SECONDS = 0.5


def _loop_lock(
    locks: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock],
) -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        locks[loop] = lock
    return lock


def _embedder_lock() -> asyncio.Lock:
    return _loop_lock(_probe_locks)


def _llm_lock() -> asyncio.Lock:
    return _loop_lock(_llm_probe_locks)


def _remaining(deadline: float) -> float:
    return deadline - monotonic()


async def _await_before(awaitable: Awaitable[_T], deadline: float) -> _T:
    timeout = _remaining(deadline)
    if timeout <= 0:
        if asyncio.iscoroutine(awaitable):
            awaitable.close()
        raise TimeoutError("memory health probe ran out of time")
    return await asyncio.wait_for(awaitable, timeout=timeout)


async def _close_before(
    close: Callable[[], Awaitable[object]], deadline: float
) -> None:
    timeout = min(_CLEANUP_TIMEOUT_SECONDS, max(_remaining(deadline), 0.05))
    try:
        await asyncio.wait_for(close(), timeout=timeout)
    except Exception:
        logger.debug("Closing a memory health probe client failed")


def _cached(cache: ProbeResult | None, now: float) -> ProbeResult | None:
    if cache is not None and now - cache.checked_at < _PROBE_TTL_SECONDS:
        return cache
    return None


def _reusable_probe(
    cache: ProbeResult | None, *, arrived: float, force: bool
) -> ProbeResult | None:
    """A cached probe this caller can use.

    Refresh skips a result written before the caller arrived, and reuses one
    written by a probe that was already running when the caller arrived.
    """
    if cache is None:
        return None
    if force:
        return cache if cache.checked_at >= arrived else None
    return _cached(cache, monotonic())


def _probe_refused(service: str, exc: _StatusError, now: float) -> ProbeResult:
    code = exc.status_code
    lasting = _lasting_refusal(exc)
    if _is_in_flight_budget(exc):
        reason = "too many requests are running at once for the account's balance"
    else:
        reason = _REFUSALS.get(lasting or code) or (
            _OWN_PROBLEM if code >= 500 else "it refused the request"
        )
    return ProbeResult(
        "refused",
        f"{service} answered a test request with HTTP {code}: {reason}.",
        now,
        lasting_refusal=lasting,
    )


def _probe_timed_out(message: str) -> ProbeResult:
    return ProbeResult("unreachable", message, monotonic())


async def probe_embedder(*, force: bool = False) -> ProbeResult:
    """Embed a few words with the configured embedder, to see that it works.

    Costs one tiny embedding request; the result is reused for a minute.
    Concurrent callers share one in-flight request. ``force`` skips a cached
    result written before this call, and reuses a probe already running.
    The eight-second budget includes time spent waiting for that probe.
    Never raises.
    """
    global _probe_cache
    arrived = monotonic()
    deadline = arrived + _PROBE_TIMEOUT_SECONDS
    cached = _reusable_probe(_probe_cache, arrived=arrived, force=force)
    if cached is not None:
        return cached
    async with _embedder_lock():
        cached = _reusable_probe(_probe_cache, arrived=arrived, force=force)
        if cached is not None:
            return cached
        if _remaining(deadline) <= 0:
            return _probe_timed_out(
                "The embeddings service did not answer a test request (TimeoutError)."
            )
        result = await _run_embedder_probe(monotonic(), deadline)
        result.checked_at = monotonic()
        _probe_cache = result
        return result


async def probe_llm(*, force: bool = False) -> ProbeResult:
    """Send the extraction model a tiny extraction request, to see that it works.

    Costs one answer of at most 16 tokens, and after a 400 a second request at
    extraction's own limit; the result is reused for a minute. Concurrent callers
    share one in-flight probe. ``force`` skips a cached result written before this
    call, and reuses a probe already running. The eight-second budget covers both
    requests and time spent waiting for that probe.
    Never raises.
    """
    global _llm_probe_cache
    arrived = monotonic()
    deadline = arrived + _PROBE_TIMEOUT_SECONDS
    cached = _reusable_probe(_llm_probe_cache, arrived=arrived, force=force)
    if cached is not None:
        return cached
    async with _llm_lock():
        cached = _reusable_probe(_llm_probe_cache, arrived=arrived, force=force)
        if cached is not None:
            return cached
        if _remaining(deadline) <= 0:
            return _probe_timed_out(
                "The extraction service did not answer a test request (TimeoutError)."
            )
        result = await _run_llm_probe(monotonic(), deadline)
        result.checked_at = monotonic()
        _llm_probe_cache = result
        return result


async def _run_embedder_probe(now: float, deadline: float) -> ProbeResult:
    problem = embedder_setup_problem()
    if problem is not None:
        return ProbeResult("missing_key", problem, now)
    # Imported here: graphiti-core is heavy, and most of this module needs none.
    from graphiti_core.embedder import OpenAIEmbedder, OpenAIEmbedderConfig

    client: openai.AsyncOpenAI | None = None
    try:
        # Built inside the handler: a malformed base URL raises here.
        client = openai.AsyncOpenAI(
            api_key=graphiti_config.resolve_embedder_api_key() or "not-needed",
            base_url=graphiti_config.resolve_embedder_base_url(),
            timeout=max(_remaining(deadline), 0.001),
            max_retries=0,
        )
        # Asked as a save asks, with a list: a server may take only one form.
        embedder = OpenAIEmbedder(
            OpenAIEmbedderConfig(embedding_model=graphiti_config.embedder_model), client
        )
        await _await_before(embedder.create(["memory health check"]), deadline)
        return ProbeResult("ok", None, now)
    except openai.AuthenticationError:
        return ProbeResult("rejected", REJECTED_KEY, now)
    except openai.APIStatusError as exc:
        logger.warning("Memory embedder probe failed: HTTP %s", exc.status_code)
        return _probe_refused("The embeddings service", exc, now)
    except Exception as exc:
        logger.warning("Memory embedder probe failed: %s", type(exc).__name__)
        return ProbeResult(
            "unreachable",
            "The embeddings service did not answer a test request "
            f"({type(exc).__name__}).",
            now,
        )
    finally:
        if client is not None:
            await _close_before(client.close, deadline)


def _llm_probe_request(
    timeout: float,
) -> tuple[
    openai.AsyncOpenAI | anthropic.AsyncAnthropic, Callable[[], Awaitable[None]]
]:
    """A client of the memory LLM's provider, and the request that checks it.
    Anthropic's key goes to Anthropic alone, never to the OpenAI-compatible
    address. The request goes through extraction's own client, so the check
    cannot fail on a request extraction never sends."""
    # Imported here: graphiti-core is heavy, and most of this module needs none.
    from graphiti_core.llm_client import LLMConfig
    from graphiti_core.llm_client.anthropic_client import AnthropicClient

    from .llm_client import GraphitiOpenAIClient, ask_smallest_anthropic

    api_key = graphiti_config.resolve_llm_api_key()
    config = LLMConfig(model=graphiti_config.llm_model)
    if graphiti_config.llm_provider == "anthropic":
        claude = anthropic.AsyncAnthropic(
            api_key=api_key, timeout=timeout, max_retries=0
        )
        extraction = AnthropicClient(config=config, client=claude)
        return claude, lambda: ask_smallest_anthropic(extraction)
    client = openai.AsyncOpenAI(
        api_key=api_key or "not-needed",
        base_url=graphiti_config.resolve_llm_base_url(),
        timeout=timeout,
        max_retries=0,
    )
    return client, GraphitiOpenAIClient(config=config, client=client).ask_smallest


async def _run_llm_probe(now: float, deadline: float) -> ProbeResult:
    problem = llm_setup_problem()
    if problem is not None:
        return ProbeResult("missing_key", problem, now)
    # Imported here: graphiti-core is heavy, and most of this module needs none.
    from .llm_client import FailedAnswer

    client: openai.AsyncOpenAI | anthropic.AsyncAnthropic | None = None
    try:
        client, ask = _llm_probe_request(max(_remaining(deadline), 0.001))
        await _await_before(ask(), deadline)
        return ProbeResult("ok", None, now)
    except _AUTHENTICATION_ERRORS:
        return ProbeResult("rejected", REJECTED_KEY, now)
    except _STATUS_ERRORS as exc:
        logger.warning("Memory extraction probe failed: HTTP %s", exc.status_code)
        return _probe_refused("The extraction service", exc, now)
    except FailedAnswer as exc:
        logger.warning("Memory extraction probe failed: the answer failed")
        reason = (
            _FAILED_ANSWERS[exc.code]
            if is_one_of(exc.code, _FAILED_ANSWERS)
            else _OWN_PROBLEM
        )
        return ProbeResult(
            "refused",
            f"The extraction service took a test request but failed to answer it: {reason}.",
            now,
        )
    except Exception as exc:
        logger.warning("Memory extraction probe failed: %s", type(exc).__name__)
        return ProbeResult(
            "unreachable",
            "The extraction service did not answer a test request "
            f"({type(exc).__name__}).",
            now,
        )
    finally:
        if client is not None:
            await _close_before(client.close, deadline)


async def probe_database() -> str | None:
    """None when the graph database answers, else a plain message. Never
    raises."""
    from .falkordb_connect import build_off_loop, new_falkordb_client

    client = None
    deadline = monotonic() + _PROBE_TIMEOUT_SECONDS
    try:
        client = await _await_before(build_off_loop(new_falkordb_client), deadline)
        await _await_before(client.list_graphs(), deadline)
        return None
    except Exception as exc:
        logger.warning("Memory database probe failed: %s", type(exc).__name__)
        return (
            "The memory database (FalkorDB) did not answer "
            f"({type(exc).__name__}). Check that it is running and that "
            "GRAPHITI_FALKORDB_HOST, port and password are right."
        )
    finally:
        if client is not None:
            await _close_before(client.aclose, deadline)


def reset_for_tests() -> None:
    global _probe_cache, _llm_probe_cache
    _probe_cache = None
    _llm_probe_cache = None
    _probe_locks.clear()
    _llm_probe_locks.clear()
    _last_logged.clear()
