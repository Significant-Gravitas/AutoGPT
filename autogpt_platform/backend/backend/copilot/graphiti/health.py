"""Is memory set up to work? Plain answers for tools, logs and diagnostics.

Memory needs two AI providers on top of the graph database: an embeddings
model (OpenAI by default) for every search and every stored memory, and an
extraction model (OpenRouter by default) that turns a stored memory into
facts. With no key, or a key the provider rejects, every call fails with an
``openai.AuthenticationError``. The tools used to turn that into a generic
"temporarily unavailable", and a stored memory only failed later in a
background worker, so nothing showed that memory was broken.

This module names the cause in words an operator can act on:

- ``embedder_setup_problem`` / ``llm_setup_problem``: a key is missing. A
  config check, no network.
- ``is_rejected_key``: whether a raised exception is a provider refusing
  the key.
- ``failure_message``: the message a tool gives the chat for any failure.
- ``log_ingest_failure``: one clear, rate-limited error line for the
  background worker.
- ``probe_embedder``: one tiny real embedding, cached, for diagnostics.
"""

import asyncio
import logging
import time
from typing import Literal

import openai

from .config import graphiti_config

logger = logging.getLogger(__name__)

# The resolvers in ``config.py`` read these in this order, so a rejected key
# is only fixed by changing the first one that is set.
EMBEDDER_KEY_HINT = (
    "GRAPHITI_EMBEDDER_API_KEY, else CHAT_OPENAI_API_KEY, else OPENAI_API_KEY "
    "(the first one that is set is used)"
)
LLM_KEY_HINT = (
    "GRAPHITI_LLM_API_KEY, else CHAT_API_KEY, else OPEN_ROUTER_API_KEY "
    "(the first one that is set is used)"
)

MISSING_EMBEDDER_KEY = (
    "Memory is not set up: there is no API key for the embeddings model, so "
    f"nothing can be saved or searched. Set {EMBEDDER_KEY_HINT} and restart "
    "the copilot executor, or point GRAPHITI_EMBEDDER_BASE_URL at a local "
    "embeddings server."
)
MISSING_LLM_KEY = (
    "Memory is not set up: there is no API key for the model that extracts "
    f"facts from saved memories. Set {LLM_KEY_HINT} and restart the copilot "
    "executor."
)
REJECTED_KEY = (
    "Memory is not working: the AI provider rejected the API key (401). "
    f"Check {EMBEDDER_KEY_HINT} and {LLM_KEY_HINT}, then restart the copilot "
    "executor."
)
GENERIC_UNAVAILABLE = "Memory is temporarily unavailable."

# How long a repeated failure stays quiet in the logs.
_LOG_INTERVAL_SECONDS = 600.0
# How long a probe result is reused, so a diagnostics page refreshed in a
# loop does not bill an embedding per refresh.
_PROBE_TTL_SECONDS = 60.0
_PROBE_TIMEOUT_SECONDS = 8.0

ProbeStatus = Literal["ok", "missing_key", "rejected", "unreachable"]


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
    """Why fact extraction cannot work, or None."""
    if graphiti_config.resolve_llm_api_key():
        return None
    return MISSING_LLM_KEY


def setup_problem() -> str | None:
    """The first setup problem that stops memory, or None."""
    return embedder_setup_problem() or llm_setup_problem()


def is_rejected_key(exc: BaseException) -> bool:
    """True when ``exc``, or anything it was raised from, is a provider
    answering 401 to the key."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, openai.AuthenticationError):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


def failure_message(exc: BaseException | None = None) -> str:
    """The message for a failed memory call: the config problem if there is
    one, a rejected key if ``exc`` is one, else the generic line."""
    problem = setup_problem()
    if problem is not None:
        return problem
    if exc is not None and is_rejected_key(exc):
        return REJECTED_KEY
    return GENERIC_UNAVAILABLE


_last_logged: dict[str, float] = {}


def _quiet(key: str, now: float) -> bool:
    last = _last_logged.get(key)
    if last is not None and now - last < _LOG_INTERVAL_SECONDS:
        return True
    _last_logged[key] = now
    return False


def log_ingest_failure(exc: BaseException) -> None:
    """One plain error line for a key problem, at most once per interval.

    Other failures are left to the caller's own warning.
    """
    message = failure_message(exc)
    if message == GENERIC_UNAVAILABLE or _quiet(message, time.monotonic()):
        return
    logger.error("Memory ingestion is failing: %s", message)


def log_startup_problem() -> None:
    """Log a missing key once when the process that runs memory starts."""
    problem = setup_problem()
    if problem is not None and not _quiet(problem, time.monotonic()):
        logger.error("Memory will not work: %s", problem)


class ProbeResult:
    __slots__ = ("status", "message", "checked_at")

    def __init__(self, status: ProbeStatus, message: str | None, checked_at: float):
        self.status = status
        self.message = message
        self.checked_at = checked_at


_probe_cache: ProbeResult | None = None


async def probe_embedder() -> ProbeResult:
    """Embed a few words with the configured embedder, to see that it works.

    Costs one tiny embedding request; the result is reused for a minute.
    Never raises.
    """
    global _probe_cache
    now = time.monotonic()
    cached = _probe_cache
    if cached is not None and now - cached.checked_at < _PROBE_TTL_SECONDS:
        return cached

    result = await _run_probe(now)
    _probe_cache = result
    return result


async def _run_probe(now: float) -> ProbeResult:
    problem = embedder_setup_problem()
    if problem is not None:
        return ProbeResult("missing_key", problem, now)
    client: openai.AsyncOpenAI | None = None
    try:
        # Built inside the handler: a malformed base URL raises here.
        client = openai.AsyncOpenAI(
            api_key=graphiti_config.resolve_embedder_api_key() or "not-needed",
            base_url=graphiti_config.resolve_embedder_base_url(),
            timeout=_PROBE_TIMEOUT_SECONDS,
            max_retries=0,
        )
        await asyncio.wait_for(
            client.embeddings.create(
                model=graphiti_config.embedder_model, input="memory health check"
            ),
            timeout=_PROBE_TIMEOUT_SECONDS + 2,
        )
        return ProbeResult("ok", None, now)
    except openai.AuthenticationError:
        return ProbeResult("rejected", REJECTED_KEY, now)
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
            await client.close()


async def probe_database() -> str | None:
    """None when the graph database answers, else a plain message. Never
    raises."""
    from .falkordb_connect import build_off_loop, new_falkordb_client

    client = None
    try:
        client = await asyncio.wait_for(
            build_off_loop(new_falkordb_client), timeout=_PROBE_TIMEOUT_SECONDS
        )
        await asyncio.wait_for(client.list_graphs(), timeout=_PROBE_TIMEOUT_SECONDS)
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
            try:
                await client.aclose()
            except Exception:
                logger.debug("Closing the probe's FalkorDB client failed")


def reset_for_tests() -> None:
    global _probe_cache
    _probe_cache = None
    _last_logged.clear()
