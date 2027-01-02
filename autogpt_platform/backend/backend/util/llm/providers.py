"""Per-provider LLM call helper — the single seam every caller delegates to.

Owns the raw per-provider SDK call so the block-layer ``_llm_call``,
the dream-pass ``structured_completion``, and the copilot chat
dispatch all route through one implementation. Adding a new
execution mode (``batch``, ``flex``) or a new provider lands once
and every caller picks it up.

What this module IS responsible for:
  * Dispatching the call to the correct provider SDK based on
    ``provider`` argument
  * Normalizing the per-provider response shape into ``ProviderResponse``
  * Wrapping the call in a hard timeout
  * Sanitizing message content for UTF-8 transport
  * Switching on ``execution_mode`` (``sync`` today, ``batch`` +
    ``flex`` in later steps)

What this module is NOT responsible for (caller wraps):
  * ``LLMModel``-aware token-budget computation (caller passes
    pre-computed ``max_tokens``)
  * Prompt compression (``compress_context``) — block layer needs it,
    dream may not
  * Retry on validation failure (block layer's ``retry`` parameter)
  * Pydantic ``response_model`` validation (dream's
    ``structured_completion`` does this on top)
  * Cost-log writes / rate-limit charging — caller decides which
    billing path to use, ``ProviderResponse.cost_usd`` just surfaces
    the number
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import functools
import json as json_module
import logging
import re
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from typing import Any, Literal, cast

import anthropic
import httpx
import ollama
import openai
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam
from openai.types.shared_params import Reasoning, ResponseFormatJSONObject
from pydantic import Field
from pydantic.dataclasses import dataclass

from backend.data.llm_registry.llm_models import (
    CLAUDE_5_FAMILY_PREFIXES,
    MODEL_DATE_SUFFIX_RE,
    strip_anthropic_vendor_prefix,
)
from backend.util.clients import OPENROUTER_BASE_URL
from backend.util.egress_proxy import egress_proxy_url
from backend.util.llm.conversions import (
    ToolCall,
    ToolContentBlock,
    convert_openai_tool_fmt_to_anthropic,
    extract_openai_reasoning,
    extract_openai_tool_calls,
    extract_openrouter_cost,
    sanitize_messages_for_utf8,
)
from backend.util.llm.http_attempts import (
    attempt_logging_http_client,
    record_http_request,
    record_http_response,
)
from backend.util.openai_responses import (
    convert_tools_to_responses_format,
    extract_responses_content,
    extract_responses_reasoning,
    extract_responses_tool_calls,
    extract_responses_usage,
)
from backend.util.prompt import without_estimate_keys
from backend.util.request import ResponseTooLargeError, parse_url, validate_url_host
from backend.util.settings import Settings

settings = Settings()
logger = logging.getLogger(__name__)


# Non-streaming calls emit no bytes until the completion is done, so this
# budget has to span the entire generation, not time-to-first-byte.
DEFAULT_REQUEST_TIMEOUT_SECONDS: int = settings.config.llm_request_timeout_seconds

# The phases where no generation happens: waiting on a SYN, or queueing for a
# free connection. Only read/write carry the generation budget. 5.0 matches the
# OpenAI/Anthropic SDK connect default.
FAST_FAIL_TIMEOUT_SECONDS = 5.0


def request_timeout(timeout_seconds: float) -> httpx.Timeout:
    """Bound one request: generation budget on read/write, fast-fail elsewhere.

    A scalar would set every phase, so a blackholed SYN — or, on the one shared
    client (the copilot aux singleton), a saturated pool — would park a worker
    for the whole deadline. Per-call clients are uncontended on the pool phase;
    the pin costs them nothing.
    """
    return httpx.Timeout(
        timeout_seconds,
        connect=FAST_FAIL_TIMEOUT_SECONDS,
        pool=FAST_FAIL_TIMEOUT_SECONDS,
    )


# Provider names accepted by ``call_provider``. Kept as a string Literal
# (not an enum) so the helper stays provider-name-agnostic — callers
# pass whatever string their model metadata reports.
ProviderLiteral = Literal[
    "openai",
    "anthropic",
    "groq",
    "ollama",
    "open_router",
    "llama_api",
    "aiml_api",
    "v0",
    "xai",
]

# OpenAI-compatible providers that need nothing beyond their own base URL.
XAI_BASE_URL = "https://api.grok.com/v1"

_PLAIN_OPENAI_COMPAT_URLS = {
    "v0": "https://api.v0.dev/v1",
    "xai": XAI_BASE_URL,
}

# The least ``reasoning_effort`` each direct xAI model takes, asked for on a
# small call: the user pays xAI for reasoning tokens a short answer doesn't need.
# They don't count against ``max_tokens``. From
# docs.grok.com/developers/model-capabilities/text/reasoning on 2026-12-31.
_XAI_LEAST_REASONING_EFFORT = {"grok-4.7": "low", "grok-4.3": "none"}

ExecutionMode = Literal["sync", "batch", "flex"]

# Providers that accept ``service_tier="flex"``. OpenAI exposes it
# natively on its Responses API; OpenRouter forwards the param through
# to OpenAI- and Google-backed models (the only flex-capable upstreams
# they support). Anthropic + Groq + Ollama + the open-weight gateways
# have no flex equivalent — callers asking for flex on them get a
# sync fallback with a log line.
_FLEX_SUPPORTED_PROVIDERS: set[str] = {"openai", "open_router"}

# Claude 5 thinks adaptively on OpenRouter, and the thinking counts against
# max_tokens: a call capped this low for a short answer can think its whole cap
# away and answer nothing (1 in 5 store categories, 7 in 9 consult verdicts).
NO_REASONING_MAX_TOKENS = 512

# The native OpenAI and Anthropic paths: the least reasoning each model that
# workflows move onto (#17071) accepts, from its provider's page on 2026-11-19.
# Reasoning tokens count toward OpenAI's ``max_output_tokens``. A reply they use
# up ends ``incomplete`` with no text, so AI Condition's 16-token call answers
# nothing. GPT-6.1 Sol rejects ``none`` and ``minimal``, so ``low`` is its least.
# GPT-6.2 Sol rejects ``none`` too; OpenAI lists no other effort for it, and
# ``low`` is the next one on the GPT-6 models whose lists it gives. The Code
# Generation block reads this too.
OPENAI_LEAST_REASONING_EFFORT: dict[str, str] = {
    "gpt-6-luna": "none",
    "gpt-6.1-terra": "none",
    "gpt-5.6-sol": "none",
    "gpt-6.1-sol": "low",
    "gpt-6.2-sol": "low",
}
# OpenAI models that don't reason, or whose effort defaults to ``none``: a small
# call keeps the cap it asked for, natively and as ``openai/...`` on OpenRouter.
# Optional, like every entry: one left out gets the floor. Named without the
# date, so a dated snapshot matches too.
_OPENAI_NOT_REASONING_BY_DEFAULT = frozenset(
    {
        "gpt-4o",
        "gpt-4o-mini",
        "gpt-4.1",
        "gpt-4.1-mini",
        "gpt-4.1-nano",
        "gpt-5-chat-latest",
        "gpt-5.2",
        "gpt-5.4",
        "gpt-5.4-mini",
    }
)
_OPENAI_DATE_SUFFIX_RE = re.compile(r"-\d{4}-\d{2}-\d{2}$")
# A small call on a model that may still reason is capped at no less than this,
# so the reasoning leaves room for the answer. That covers every model on the
# OpenAI, Anthropic and OpenRouter paths except the ones a table below lists as
# not reasoning (by default, or once a small call turns it off), so a new model
# needs no entry. Entries are optional: they ask a model to reason less, or let
# one that doesn't reason keep the cap it asked for. Each path marks a model
# that doesn't reason by default its own way: ``_OPENAI_NOT_REASONING_BY_DEFAULT``
# on OpenAI, a ``{}`` entry in ``_ANTHROPIC_LEAST_THINKING`` on Anthropic, and
# ``_REASONING_NOT_BY_DEFAULT`` in ``_OPENROUTER_LEAST_REASONING_EFFORT``.
SMALL_CALL_REASONING_FLOOR = 2048
# Not OpenRouter efforts, two more ways a small call can reason least:
# ``_REASONING_OFF`` sends ``reasoning.enabled: false``, for a model whose
# reasoning is optional and on by default but takes no effort level;
# ``_REASONING_DEFAULT`` sends no reasoning field, for a model that must reason
# and takes no effort level, so only the floor applies.
_REASONING_OFF = "off"
_REASONING_DEFAULT = "default"
# A model that doesn't reason unless asked: sent nothing, and keeps its cap.
_REASONING_NOT_BY_DEFAULT = "not_by_default"
# OpenRouter models and the least reasoning a small call asks each for, or
# ``_REASONING_NOT_BY_DEFAULT`` for one that doesn't reason unless asked. Start
# from the model's ``reasoning`` in OpenRouter's models API
# (``mandatory``, ``supported_efforts``): ``none`` or ``_REASONING_OFF`` where
# reasoning is optional, else its lowest effort, or ``_REASONING_DEFAULT`` when
# it lists none. Then confirm it with a live call: that list can name an effort
# the provider rejects, and some models reason by default without saying so.
# Their reasoning counts against ``max_tokens``, so a short call can spend its
# whole cap on it and answer nothing. A model that still reasons (anything but
# ``none`` and ``_REASONING_OFF``) gets a small call capped at no less than
# ``SMALL_CALL_REASONING_FLOOR``, like any model with no entry. Claude 5 is
# handled by its family prefix instead (reasoning off), and Claude 4.x and the
# OpenAI models that don't reason by the native tables. Read and checked live on
# 2026-12-03 with AI Condition's 16-token call.
_OPENROUTER_LEAST_REASONING_EFFORT: dict[str, str] = {
    # Reasoning is mandatory; ``low`` is the lowest effort each takes.
    "google/gemini-3.1-pro-preview": "low",
    "google/gemini-3.8-flash": "low",
    "google/gemini-4-argon": "low",
    "google/gemini-4-carbon": "low",
    "google/gemini-4-hydrogen": "low",
    "google/gemini-4-neon": "low",
    "meta/muse-glimmer-1.5": "low",
    "meta/muse-spark-open": "low",
    "openai/gpt-oss-120b": "low",
    "openai/gpt-oss-20b": "low",
    "x-ai/grok-4.20-multi-agent": "low",
    "x-ai/grok-4.7": "low",
    "z-ai/glm-5.3": "low",
    "z-ai/glm-5.3-flash": "low",
    "z-ai/glm-5.4": "low",
    "minimax/minimax-m3.1-flash": "low",
    # Answered nothing at 16 tokens on one of three short prompts (live,
    # 2026-12-09); ``low`` with the floor answered each.
    "minimax/minimax-m4": "low",
    # Reasons at ``high`` by default. OpenRouter lists [high, none], but
    # ``none`` and ``enabled: false`` get a 400 from Mistral, which takes only
    # high, medium and low; at ``low`` a 16-token call still reasons its whole
    # cap away, hence the floor.
    "mistralai/mistral-large-4-0": "low",
    # Reasoning is mandatory and on by default (``high``); OpenRouter lists
    # [max, high, low] as the efforts, so ``low`` is the least either takes
    # (listing read 2026-12-17). The floor keeps a 16-token call from
    # reasoning its whole cap away.
    "mistralai/mistral-5-flash": "low",
    "mistralai/mistral-5-nano": "low",
    # Reasoning is mandatory; OpenRouter lists [max, xhigh, high, medium, low]
    # (listing read 2026-12-25).
    "moonshotai/kimi-k3.2-flash": "low",
    # Reasoning is mandatory; ``minimal`` is the lowest effort each takes.
    "google/gemini-3.5-flash": "minimal",
    "google/gemini-3.5-flash-lite": "minimal",
    "google/gemini-helium": "minimal",
    "meta/muse-ember": "minimal",
    "meta/muse-ember-1.1": "minimal",
    "meta/muse-spark-1.3": "minimal",
    "meta/muse-spark-1.3-contributor": "minimal",
    "meta/muse-wonder": "minimal",
    "qwen/qwen3.8-max-0902": "minimal",
    # Takes only max, xhigh and high.
    "sakana/fugu-ultra-v2": "high",
    # Reasoning is mandatory and OpenRouter lists no effort level. Command A+
    # answers 400 to ``enabled: false`` and ``effort: none`` ("thinking must be
    # enabled").
    "cohere/command-a-plus": _REASONING_DEFAULT,
    "deepseek/deepseek-r1-0528": _REASONING_DEFAULT,
    "perplexity/sonar-deep-research": _REASONING_DEFAULT,
    "perplexity/sonar-reasoning-pro": _REASONING_DEFAULT,
    # Reasoning is optional, on by default, and takes ``none``.
    "deepseek/deepseek-v4-pro-0813": "none",
    "deepseek/deepseek-v4.1-flash": "none",
    "google/gemini-3.1-flash-lite": "none",
    "google/gemini-3.1-flash-lite-preview": "none",
    "moonshotai/kimi-k3": "none",
    "moonshotai/kimi-k3.1-pro": "none",
    "qwen/qwen4-max": "none",
    "tencent/hy4": "none",
    "tencent/hy4-preview": "none",
    "tencent/hy4.1-flash": "none",
    # Reasoning is optional and on by default, with no effort levels. OpenRouter
    # doesn't flag GLM 4.6, 4.6V and MiMo V2.6 as on by default, but they spent
    # 9 to 16 of the 16 tokens on it.
    "inclusionai/ling-3.0-flash-vl": _REASONING_OFF,
    "moonshotai/kimi-k2.5": _REASONING_OFF,
    "moonshotai/kimi-k2.6": _REASONING_OFF,
    "qwen/qwen3.8-flash": _REASONING_OFF,
    "xiaomi/mimo-v2.6-flash": _REASONING_OFF,
    "xiaomi/mimo-v2.6-pro": _REASONING_OFF,
    "z-ai/glm-4.6": _REASONING_OFF,
    "z-ai/glm-4.6v": _REASONING_OFF,
    "z-ai/glm-4.7": _REASONING_OFF,
    "z-ai/glm-4.7-flash": _REASONING_OFF,
    "z-ai/glm-5": _REASONING_OFF,
    "z-ai/glm-5-turbo": _REASONING_OFF,
    "z-ai/glm-5v-turbo": _REASONING_OFF,
    # Don't reason unless asked: OpenRouter's models API doesn't flag reasoning
    # as on by default for them (Gemini 3 Flash Preview, and Mistral Medium 3.5
    # and Small 2603, list a default effort, but not as on), and a 16-token AI
    # Condition call spent no tokens on it (read 2026-12-03). They keep the cap
    # they asked for.
    "amazon/nova-lite-v1": _REASONING_NOT_BY_DEFAULT,
    "amazon/nova-micro-v1": _REASONING_NOT_BY_DEFAULT,
    "amazon/nova-pro-v1": _REASONING_NOT_BY_DEFAULT,
    "cohere/command-a-03-2025": _REASONING_NOT_BY_DEFAULT,
    "deepseek/deepseek-chat": _REASONING_NOT_BY_DEFAULT,
    "google/gemini-2.5-flash-lite": _REASONING_NOT_BY_DEFAULT,
    "google/gemini-3-flash-preview": _REASONING_NOT_BY_DEFAULT,
    "google/gemma-4-31b-it": _REASONING_NOT_BY_DEFAULT,
    "gryphe/mythomax-l2-13b": _REASONING_NOT_BY_DEFAULT,
    # No longer served on OpenRouter (404 on 2026-12-03).
    "inception/mercury-2.5": _REASONING_NOT_BY_DEFAULT,
    "meta-llama/llama-4-maverick": _REASONING_NOT_BY_DEFAULT,
    "meta-llama/llama-4-scout": _REASONING_NOT_BY_DEFAULT,
    "microsoft/phi-4": _REASONING_NOT_BY_DEFAULT,
    "mistralai/codestral-2508": _REASONING_NOT_BY_DEFAULT,
    "mistralai/ministral-14b-2512": _REASONING_NOT_BY_DEFAULT,
    "mistralai/ministral-3b-2512": _REASONING_NOT_BY_DEFAULT,
    "mistralai/ministral-8b-2512": _REASONING_NOT_BY_DEFAULT,
    "mistralai/mistral-large-2512": _REASONING_NOT_BY_DEFAULT,
    "mistralai/mistral-medium-3-5": _REASONING_NOT_BY_DEFAULT,
    "mistralai/mistral-small-2603": _REASONING_NOT_BY_DEFAULT,
    "perplexity/sonar": _REASONING_NOT_BY_DEFAULT,
    "perplexity/sonar-pro": _REASONING_NOT_BY_DEFAULT,
    "qwen/qwen3-coder": _REASONING_NOT_BY_DEFAULT,
    # No longer served on OpenRouter (404 on 2026-12-03).
    "unbiased/pareto": _REASONING_NOT_BY_DEFAULT,
    "x-ai/grok-4.20": _REASONING_NOT_BY_DEFAULT,
}
# Native Anthropic models that think before they answer when a request leaves
# out ``thinking``, and the least thinking a small call asks each for, from
# Anthropic's thinking and effort pages on 2026-12-09
# (platform.claude.com/docs/en/build-with-claude/thinking and .../effort). Their
# thinking counts against ``max_tokens``, so a short call can think its whole
# cap away and answer nothing. Claude 4.x doesn't think unless asked, so it is
# listed to keep its cap, natively and on OpenRouter.
_ANTHROPIC_LEAST_THINKING: dict[str, dict[str, Any]] = {
    # ``disabled`` returns a 400; ``between_tools`` turns up-front thinking off.
    "claude-sonnet-5-5": {"thinking": {"type": "between_tools"}},
    # ``low``, the least effort, with thinking left on. At ``low`` the model can
    # still think, so the call is also capped at no less than
    # ``SMALL_CALL_REASONING_FLOOR``. Opus 5.5 and Fable can't turn thinking off
    # (``disabled`` and ``between_tools`` return a 400). Opus 5, Sonnet 5 and
    # Haiku 5.5 can, but then they reason in the answer itself: on a 16-token
    # AI Condition call that needs a step of reasoning they wrote it out and
    # were cut off, while at ``low`` they answered (live, 2026-12-10).
    "claude-opus-5": {"output_config": {"effort": "low"}},
    "claude-sonnet-5": {"output_config": {"effort": "low"}},
    "claude-haiku-5-5": {"output_config": {"effort": "low"}},
    "claude-opus-5-5": {"output_config": {"effort": "low"}},
    "claude-fable-5-1": {"output_config": {"effort": "low"}},
    "claude-fable-5-2": {"output_config": {"effort": "low"}},
    # Thinking can't be turned off (``_ANTHROPIC_ALWAYS_THINKS``).
    "claude-opus-5-6": {"output_config": {"effort": "low"}},
    "claude-sonnet-5-6": {"output_config": {"effort": "low"}},
    # Don't think unless asked: sent nothing, and they keep the cap they asked
    # for.
    "claude-haiku-4-5": {},
    "claude-sonnet-4-5": {},
    "claude-sonnet-4-6": {},
    "claude-opus-4-5": {},
    "claude-opus-4-6": {},
    "claude-opus-4-7": {},
    "claude-opus-4-8": {},
    "claude-sonnet-4": {},
    "claude-opus-4": {},
    "claude-opus-4-1": {},
}
# Claude models whose thinking can't be turned off: Anthropic answers 400 to
# ``between_tools`` and OpenRouter to ``enabled: false``. A 16-token call to
# one spent its whole cap thinking and answered nothing (live, 2026-12-21), so
# a small call asks for low effort and gets ``SMALL_CALL_REASONING_FLOOR``.
_ANTHROPIC_ALWAYS_THINKS: frozenset[str] = frozenset(
    {
        "claude-opus-5-5",
        "claude-opus-5-6",
        "claude-sonnet-5-6",
    }
)

# Anthropic deprecated ``temperature`` on its newest model generation —
# the API rejects it outright with "`temperature` is deprecated for
# this model." (verified live: opus-4-7 and opus-4-8 reject;
# sonnet-4-6 accepts). Strip the param for known-rejecting families.
# The sync path additionally retries once without it on that exact
# error, so unknown future models self-heal; this list only matters
# for batch submissions, whose errors come back hours later in the
# result rows.
# 4.7/4.8 verified live; the whole Claude 5 family per litellm
# supports_sampling_params=false. Load-bearing for batch submissions
# (dream), which have no retry self-heal. Membership currently coincides
# with CLAUDE_5_TOKENIZER_GENERATION_PREFIXES (both traits shipped with
# the 4.7 generation) but is maintained separately: temperature rejection
# is verified per-model against the live API, not inferred from the
# tokenizer lineage.
_ANTHROPIC_TEMPERATURE_DEPRECATED_PREFIXES = (
    "claude-opus-4-7",
    "claude-opus-4-8",
) + CLAUDE_5_FAMILY_PREFIXES


def _anthropic_accepts_temperature(model: str) -> bool:
    return not strip_anthropic_vendor_prefix(model).startswith(
        _ANTHROPIC_TEMPERATURE_DEPRECATED_PREFIXES
    )


def _is_temperature_deprecation_error(exc: anthropic.BadRequestError) -> bool:
    # The Claude 5 family's rejection wording is unverified (4.7/4.8 say
    # "deprecated") — match the sibling phrasings so the sync-path
    # self-heal fires for future families regardless of the exact word.
    error_text = str(exc).lower()
    return "temperature" in error_text and any(
        phrase in error_text
        for phrase in ("deprecated", "not supported", "unsupported", "removed")
    )


# Anthropic's newest models reject a forced ``tool_choice`` (``{"type":
# "tool", ...}`` or ``{"type": "any"}``) with a 400 — ``tool_choice: type
# "tool" and "any" are not supported for this model.`` — on the Messages API
# and on the Message Batches API, where it only comes back hours later in the
# result rows. ``tool_use.structured_tool_choice`` sends ``auto`` to these
# models instead. The dream pass's sync call also retries once with ``auto``
# on that exact error (``is_forced_tool_choice_rejection``), so an unlisted
# model self-heals there; batch submissions rely on this list alone.
#
# Maintained apart from the temperature list above because the two
# restrictions cover different models: every Claude 5 model and Opus 4.7/4.8
# reject ``temperature``, but only these reject a forced tool — Sonnet 5 and
# Opus 5 still honour one. Hence exact native slugs rather than family
# prefixes (``claude-opus-5`` is a prefix of ``claude-opus-5-5``), compared
# after the vendor prefix and any ``-YYYYMMDD`` snapshot suffix are stripped.
# Anthropic documents the restriction for Opus/Sonnet 5.5 and 5.6, the Fable 5.1 /
# Mythos 5.1 line and Fable 5.2; add a model here when it documents the same
# for another.
_ANTHROPIC_FORCED_TOOL_CHOICE_UNSUPPORTED: frozenset[str] = frozenset(
    {
        "claude-opus-5-5",
        "claude-opus-5-6",
        "claude-sonnet-5-5",
        "claude-sonnet-5-6",
        "claude-fable-5-1",
        "claude-fable-5-2",
        "claude-mythos-5-1",
    }
)


def anthropic_api_model_id(model: str) -> str:
    """*model* as Anthropic's own API names it: ``anthropic/claude-opus-5.5``
    → ``claude-opus-5-5``. A snapshot date stays, an OpenRouter variant goes."""
    return strip_anthropic_vendor_prefix(model).split(":", 1)[0].replace(".", "-")


def _native_anthropic_slug(model: str) -> str:
    """``anthropic/claude-opus-5.5``, ``claude-opus-5-5`` or a dated snapshot
    of either → ``claude-opus-5-5``."""
    return MODEL_DATE_SUFFIX_RE.sub("", anthropic_api_model_id(model))


def anthropic_accepts_forced_tool_choice(model: str) -> bool:
    """False for a model that answers a forced ``tool_choice`` with a 400,
    in any spelling."""
    return (
        _native_anthropic_slug(model) not in _ANTHROPIC_FORCED_TOOL_CHOICE_UNSUPPORTED
    )


def is_forced_tool_choice_rejection(exc: BaseException) -> bool:
    """Whether *exc* is Anthropic's 400 for a forced ``tool_choice`` on a
    model that takes none: an ``anthropic.BadRequestError`` reading
    ``tool_choice: type "tool" and "any" are not supported for this
    model.`` Nothing else counts, not even another error quoting that text:
    a 5xx or a failure of our own is not a reason to drop the forced tool."""
    if not isinstance(exc, anthropic.BadRequestError):
        return False
    error_text = str(exc).lower()
    return "tool_choice" in error_text and "not supported" in error_text


# ---------------------------------------------------------------------------
# Result + submission carriers
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ProviderResponse:
    """Normalized response from any sync-mode provider call.

    Fields with default 0 / None / empty are absent on providers that
    don't surface them (e.g. Anthropic doesn't return USD cost,
    Ollama / Groq don't have cache tokens).
    """

    content: str
    prompt_tokens: int
    completion_tokens: int
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    tool_calls: list[ToolContentBlock] | None = None
    reasoning: str | None = None
    cost_usd: float | None = None
    stop_reason: str | None = None
    # Provider-native response object for callers that need raw access.
    # Kept out of repr + pydantic serialization (it's an opaque SDK object).
    raw_response: Any = Field(default=None, repr=False, exclude=True)


@dataclass(slots=True)
class BatchSubmissionRef:
    """Handle returned when ``execution_mode='batch'``.

    Apply step happens asynchronously when the batch poller (Step 4)
    delivers results keyed by ``custom_id``. Callers persist this
    handle and register a per-``custom_id`` callback with the
    ``BatchExecutor`` service.
    """

    provider: ProviderLiteral
    provider_batch_id: str
    custom_id: str
    submitted_at: datetime


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


async def call_provider(
    *,
    provider: ProviderLiteral,
    model: str,
    api_key: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float | None = None,
    execution_mode: ExecutionMode = "sync",
    tools: list[dict] | None = None,
    tool_choice: dict | None = None,
    force_json_output: bool = False,
    parallel_tool_calls: bool | openai.Omit = openai.omit,
    ollama_host: str = "localhost:11434",
    custom_id: str | None = None,
    timeout_seconds: float | None = None,
    max_tokens_ceiling: int | None = None,
) -> ProviderResponse | BatchSubmissionRef:
    """Dispatch a single LLM call to the correct provider SDK.

    ``max_tokens_ceiling`` is the most output the context window has room for
    after the prompt. The reasoning floor for small calls never lifts
    ``max_tokens`` above it, so a near-full prompt stays inside the window.

    Sync mode (``execution_mode="sync"``) returns a ``ProviderResponse``
    with content + token counts + optional cost. Batch mode (Step 4)
    returns a ``BatchSubmissionRef`` — apply happens later via the
    batch poller. Flex mode (Step 8) returns a ``ProviderResponse``
    like sync but with the provider's discounted tier latency.

    Raises ``TimeoutError`` if the call exceeds ``timeout_seconds``
    (sync mode only; batch submissions are bounded by the provider's
    own SLA and the poller's own timeout policy). ``timeout_seconds=None``
    reads ``DEFAULT_REQUEST_TIMEOUT_SECONDS`` when the call is made, so a
    test can monkeypatch it; the value itself is still read from settings
    once, at import.
    """
    if timeout_seconds is None:
        timeout_seconds = DEFAULT_REQUEST_TIMEOUT_SECONDS
    # Keys the token estimate reads are not part of any provider's API.
    messages = without_estimate_keys(messages)
    if execution_mode == "batch":
        if not custom_id:
            raise ValueError(
                "execution_mode='batch' requires a non-empty custom_id "
                "for result routing once the batch completes."
            )
        sanitize_messages_for_utf8(messages)
        return await _submit_batch_one_request(
            provider=provider,
            model=model,
            api_key=api_key,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=tools,
            tool_choice=tool_choice,
            custom_id=custom_id,
        )
    # Flex tier is OpenAI's discounted-async-latency tier (~50% off, may
    # queue for up to 15 min). OpenRouter forwards ``service_tier=flex``
    # through to the upstream OpenAI/Google model. Other providers have
    # no flex equivalent — Anthropic's cost-saver is batch (Step 4), not
    # flex; Groq + the open-weight gateways just don't expose it. For
    # those we log and fall through to sync so dream/chat callers don't
    # have to know which providers support what.
    service_tier: str | None = None
    if execution_mode == "flex":
        if provider in _FLEX_SUPPORTED_PROVIDERS:
            service_tier = "flex"
        else:
            logger.warning(
                "execution_mode='flex' requested for provider=%s which has "
                "no flex tier; falling through to sync.",
                provider,
            )

    sanitize_messages_for_utf8(messages)

    try:
        return await asyncio.wait_for(
            _dispatch_sync(
                provider=provider,
                model=model,
                api_key=api_key,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                tools=tools,
                tool_choice=tool_choice,
                force_json_output=force_json_output,
                parallel_tool_calls=parallel_tool_calls,
                ollama_host=ollama_host,
                timeout_seconds=timeout_seconds,
                service_tier=service_tier,
                max_tokens_ceiling=max_tokens_ceiling,
            ),
            timeout=timeout_seconds,
        )
    except asyncio.TimeoutError as exc:
        raise timeout_error(f"{provider}/{model}", timeout_seconds) from exc


# ---------------------------------------------------------------------------
# Sync dispatch
# ---------------------------------------------------------------------------


async def _dispatch_sync(
    *,
    provider: ProviderLiteral,
    model: str,
    api_key: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float | None,
    tools: list[dict] | None,
    tool_choice: dict | None,
    force_json_output: bool,
    parallel_tool_calls: bool | openai.Omit,
    ollama_host: str,
    timeout_seconds: float,
    service_tier: str | None = None,
    max_tokens_ceiling: int | None = None,
) -> ProviderResponse:
    if provider == "openai":
        return await _call_openai_responses(
            model=model,
            api_key=api_key,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=tools,
            force_json_output=force_json_output,
            parallel_tool_calls=parallel_tool_calls,
            timeout_seconds=timeout_seconds,
            service_tier=service_tier,
            max_tokens_ceiling=max_tokens_ceiling,
        )
    if provider == "anthropic":
        return await _call_anthropic_messages(
            model=model,
            api_key=api_key,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=tools,
            tool_choice=tool_choice,
            timeout_seconds=timeout_seconds,
            max_tokens_ceiling=max_tokens_ceiling,
        )
    if provider == "groq":
        return await _call_groq(
            model=model,
            api_key=api_key,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=tools,
            force_json_output=force_json_output,
            timeout_seconds=timeout_seconds,
        )
    if provider == "ollama":
        return await _call_ollama(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=tools,
            force_json_output=force_json_output,
            ollama_host=ollama_host,
            timeout_seconds=timeout_seconds,
        )
    if provider == "open_router":
        return await _call_openai_compat(
            base_url=OPENROUTER_BASE_URL,
            model=model,
            api_key=api_key,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=tools,
            force_json_output=force_json_output,
            parallel_tool_calls=parallel_tool_calls,
            timeout_seconds=timeout_seconds,
            include_openrouter_extras=True,
            service_tier=service_tier,
            max_tokens_ceiling=max_tokens_ceiling,
        )
    if provider == "llama_api":
        return await _call_openai_compat(
            base_url="https://api.llama.com/compat/v1/",
            model=model,
            api_key=api_key,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=tools,
            force_json_output=False,  # llama_api doesn't honor it
            parallel_tool_calls=parallel_tool_calls,
            timeout_seconds=timeout_seconds,
            include_openrouter_extras=False,
            extra_headers={"HTTP-Referer": "https://agpt.co", "X-Title": "AutoGPT"},
        )
    if provider == "aiml_api":
        return await _call_openai_compat(
            base_url="https://api.aimlapi.com/v1",
            model=model,
            api_key=api_key,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=None,  # AI/ML API path historically passes no tools
            force_json_output=False,
            parallel_tool_calls=openai.omit,
            timeout_seconds=timeout_seconds,
            include_openrouter_extras=False,
            default_headers={
                "X-Project": "AutoGPT",
                "X-Title": "AutoGPT",
                "HTTP-Referer": "https://github.com/Significant-Gravitas/AutoGPT",
                "X-AIMLAPI-Source": "agent/autogpt",
                "X-AIMLAPI-Partner-ID": "part_T70zDIEvQLKSMzMQ7asjdtKR",
            },
        )
    if provider in _PLAIN_OPENAI_COMPAT_URLS:
        return await _call_openai_compat(
            base_url=_PLAIN_OPENAI_COMPAT_URLS[provider],
            model=model,
            api_key=api_key,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=tools,
            force_json_output=force_json_output,
            parallel_tool_calls=parallel_tool_calls,
            timeout_seconds=timeout_seconds,
            include_openrouter_extras=False,
            reasoning_effort=(
                _XAI_LEAST_REASONING_EFFORT.get(model)
                if max_tokens <= NO_REASONING_MAX_TOKENS
                else None
            ),
        )

    raise ValueError(f"Unsupported LLM provider: {provider}")


# ---------------------------------------------------------------------------
# OpenAI Responses API (native)
# ---------------------------------------------------------------------------


async def _call_openai_responses(
    *,
    model: str,
    api_key: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float | None,
    tools: list[dict] | None,
    force_json_output: bool,
    parallel_tool_calls: bool | openai.Omit,
    timeout_seconds: float,
    service_tier: str | None = None,
    max_tokens_ceiling: int | None = None,
) -> ProviderResponse:
    reasoning, max_tokens = small_call_openai_reasoning(
        model, max_tokens, max_tokens_ceiling
    )
    tools_param = convert_tools_to_responses_format(tools) if tools else openai.omit
    text_config: Any = openai.omit
    if force_json_output:
        text_config = {"format": {"type": "json_object"}}

    # ``service_tier`` lives in ``extra_body`` because OpenAI ships it on
    # the Responses payload but the openai-python SDK doesn't surface it
    # as a typed kwarg on every SDK release. ``extra_body`` is the
    # forward-compatible escape hatch.
    extra_body: dict[str, Any] = {}
    if service_tier:
        extra_body["service_tier"] = service_tier

    http_client = attempt_logging_http_client(openai.DefaultAsyncHttpxClient)
    try:
        client = openai.AsyncOpenAI(api_key=api_key, http_client=http_client)
        response = await client.responses.create(
            model=model,
            input=messages,  # type: ignore[arg-type]
            tools=tools_param,  # type: ignore[arg-type]
            max_output_tokens=max_tokens,
            reasoning=reasoning if reasoning is not None else openai.omit,
            # Reasoning models (o-series) reject ``temperature`` — same guard
            # as the Anthropic path: only send the field when the caller set
            # one, never a default.
            temperature=temperature if temperature is not None else openai.omit,
            parallel_tool_calls=parallel_tool_calls,
            text=text_config,  # type: ignore[arg-type]
            # ``store=False`` keeps conversation state out of OpenAI's servers —
            # we replay the full input on every turn instead. The cost is that a
            # reasoning item (gpt-5*, o3*) emitted on turn N can't be referenced
            # by its ``rs_...`` id on turn N+1 (nothing was persisted to look up;
            # OpenAI 404s with "Item with id 'rs_...' not found"). Asking for
            # ``reasoning.encrypted_content`` makes OpenAI return the reasoning
            # item with an opaque encrypted blob the orchestrator re-inlines
            # verbatim next turn, so the model gets its prior reasoning back
            # without server-side state. Harmless for non-reasoning models
            # (gpt-4.1/4o) — they emit no reasoning items, so nothing comes back.
            # See OPEN-3187.
            store=False,
            include=["reasoning.encrypted_content"],
            timeout=request_timeout(timeout_seconds),
            # ``omit`` is only valid for TYPED params — the SDK strips it
            # there. ``extra_body`` flows raw into ``options.extra_json``
            # (``make_request_options`` checks ``is not None``), and
            # ``_merge_mappings`` raises ``TypeError: 'Omit' object is not a
            # mapping`` on the sentinel. Absent extra_body must be ``None``.
            extra_body=extra_body or None,
        )
    finally:
        await http_client.aclose()

    raw_tool_calls = extract_responses_tool_calls(response)
    tool_calls = None
    if raw_tool_calls:
        tool_calls = [
            ToolContentBlock(
                id=tc["id"],
                type=tc["type"],
                function=ToolCall(
                    name=tc["function"]["name"],
                    arguments=tc["function"]["arguments"],
                ),
            )
            for tc in raw_tool_calls
        ]
    prompt_tokens, completion_tokens = extract_responses_usage(response)

    return ProviderResponse(
        content=extract_responses_content(response),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        tool_calls=tool_calls,
        reasoning=extract_responses_reasoning(response),
        raw_response=response,
    )


# ---------------------------------------------------------------------------
# Anthropic Messages API (native)
# ---------------------------------------------------------------------------


async def _call_anthropic_messages(
    *,
    model: str,
    api_key: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float | None,
    tools: list[dict] | None,
    tool_choice: dict | None,
    timeout_seconds: float,
    max_tokens_ceiling: int | None = None,
) -> ProviderResponse:
    an_tools = convert_openai_tool_fmt_to_anthropic(tools)
    # Cache tool definitions alongside the system prompt — placing
    # cache_control on the last tool caches all tool schemas as a
    # single prefix. Cache reads bill at a fraction of the input rate:
    # 10% on most Claude models, 5% on Opus 5.5, 2.5% on Fable 5.1/5.2 (the
    # catalog's provider cache-read prices carry each model's figure).
    if isinstance(an_tools, list) and an_tools:
        an_tools[-1] = {**an_tools[-1], "cache_control": {"type": "ephemeral"}}

    system_messages = [p["content"] for p in messages if p["role"] == "system"]
    sysprompt = " ".join(system_messages)

    anth_messages: list[dict] = []
    last_role: str | None = None
    for p in messages:
        if p["role"] in ["user", "assistant"]:
            if (
                p["role"] == last_role
                and anth_messages
                and isinstance(anth_messages[-1]["content"], str)
                and isinstance(p["content"], str)
            ):
                anth_messages[-1]["content"] += p["content"]
            else:
                anth_messages.append({"role": p["role"], "content": p["content"]})
                last_role = p["role"]

    create_kwargs: dict[str, Any] = dict(
        model=model,
        messages=anth_messages,
        max_tokens=max_tokens,
        tools=an_tools,
        timeout=request_timeout(timeout_seconds),
    )
    if temperature is not None and _anthropic_accepts_temperature(model):
        create_kwargs["temperature"] = temperature
    if tool_choice is not None:
        create_kwargs["tool_choice"] = tool_choice
    least_thinking, create_kwargs["max_tokens"] = small_call_anthropic_thinking(
        model, max_tokens, max_tokens_ceiling
    )
    create_kwargs.update(least_thinking)
    if sysprompt.strip():
        # Anthropic rejects empty text blocks (HTTP 400) — only attach
        # the system field for non-whitespace prompts.
        create_kwargs["system"] = [
            {
                "type": "text",
                "text": sysprompt,
                "cache_control": {"type": "ephemeral"},
            }
        ]

    http_client = attempt_logging_http_client(anthropic.DefaultAsyncHttpxClient)
    try:
        client = anthropic.AsyncAnthropic(api_key=api_key, http_client=http_client)
        try:
            resp = await client.messages.create(**create_kwargs)
        except anthropic.BadRequestError as exc:
            # Self-heal for models the deny-list doesn't know yet.
            if "temperature" not in create_kwargs or not (
                _is_temperature_deprecation_error(exc)
            ):
                raise
            logger.warning(
                "Anthropic model %s rejected temperature — retrying without it. "
                "Add the model to _ANTHROPIC_TEMPERATURE_DEPRECATED_PREFIXES.",
                model,
            )
            create_kwargs.pop("temperature")
            resp = await client.messages.create(**create_kwargs)
    finally:
        await http_client.aclose()
    if not resp.content:
        raise ValueError("No content returned from Anthropic.")

    tool_calls: list[ToolContentBlock] | None = None
    for content_block in resp.content:
        if content_block.type == "tool_use":
            if tool_calls is None:
                tool_calls = []
            tool_calls.append(
                ToolContentBlock(
                    id=content_block.id,
                    type=content_block.type,
                    function=ToolCall(
                        name=content_block.name,
                        arguments=json_module.dumps(content_block.input),
                    ),
                )
            )

    if not tool_calls and resp.stop_reason == "tool_use":
        logger.warning(
            "Anthropic returned stop_reason='tool_use' but no tool calls "
            "were extractable from content."
        )

    reasoning: str | None = None
    for content_block in resp.content:
        if hasattr(content_block, "type") and content_block.type == "thinking":
            reasoning = content_block.thinking
            break

    first_block = next(iter(_anthropic_answer_blocks(resp)), None)
    content_text = (
        first_block.name
        if isinstance(first_block, anthropic.types.ToolUseBlock)
        else getattr(first_block, "text", "")
    )

    return ProviderResponse(
        content=content_text,
        prompt_tokens=resp.usage.input_tokens,
        completion_tokens=resp.usage.output_tokens,
        cache_read_tokens=getattr(resp.usage, "cache_read_input_tokens", None) or 0,
        cache_creation_tokens=getattr(resp.usage, "cache_creation_input_tokens", None)
        or 0,
        tool_calls=tool_calls,
        reasoning=reasoning,
        stop_reason=resp.stop_reason,
        raw_response=resp,
    )


# ---------------------------------------------------------------------------
# Groq (OpenAI-shaped chat completions, no tools)
# ---------------------------------------------------------------------------


async def _call_groq(
    *,
    model: str,
    api_key: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float | None,
    tools: list[dict] | None,
    force_json_output: bool,
    timeout_seconds: float,
) -> ProviderResponse:
    if tools:
        raise ValueError("Groq does not support tools.")

    import groq  # local import — heavy SDK

    response_format = {"type": "json_object"} if force_json_output else None
    create_kwargs: dict[str, Any] = dict(
        model=model,
        messages=messages,
        response_format=response_format,
        max_tokens=max_tokens,
        timeout=request_timeout(timeout_seconds),
    )
    # Same guard as the Anthropic path — only send ``temperature`` when
    # the caller set one, so models that reject it never see the field.
    if temperature is not None:
        create_kwargs["temperature"] = temperature
    http_client = attempt_logging_http_client(groq.DefaultAsyncHttpxClient)
    try:
        client = groq.AsyncGroq(api_key=api_key, http_client=http_client)
        response = await client.chat.completions.create(**create_kwargs)
    finally:
        await http_client.aclose()
    if not response.choices:
        raise ValueError("Groq returned empty choices in response")
    return ProviderResponse(
        content=response.choices[0].message.content or "",
        prompt_tokens=response.usage.prompt_tokens if response.usage else 0,
        completion_tokens=(response.usage.completion_tokens if response.usage else 0),
        raw_response=response.choices[0].message,
    )


# ---------------------------------------------------------------------------
# Ollama (local-runner chat API)
# ---------------------------------------------------------------------------

_OLLAMA_DEFAULT_PORT = 11434
_SCHEME_PORTS = {"http": 80, "https": 443}
# A chat answer is one JSON object holding the completion's text.
_OLLAMA_MAX_RESPONSE_BYTES = 16 * 1024 * 1024


def _ollama_url(host: str) -> str:
    """*host* as a URL naming the port Ollama's client would connect to: 11434
    for a host given with neither scheme nor port, otherwise its scheme's."""
    url = parse_url(host)
    # parse_url adds "http://" itself to a host that names no scheme.
    scheme_given = "://" in host.replace("\\", "/")
    port = _SCHEME_PORTS.get(url.scheme) if scheme_given else _OLLAMA_DEFAULT_PORT
    if url.port is None and port is not None:
        url = url._replace(netloc=f"{url.netloc}:{port}")
    return url.geturl()


def _configured_ollama_url() -> httpx.URL | None:
    try:
        return httpx.URL(_ollama_url(settings.config.ollama_host))
    except (ValueError, httpx.InvalidURL):
        return None


async def _scope_ollama_key(request: httpx.Request) -> None:
    """Drop the process's OLLAMA_API_KEY, which ollama.AsyncClient sends with
    every request, redirects included, unless this request goes to the
    configured Ollama endpoint itself, in scheme, host and port alike.

    Being trusted is not enough: trust ignores the scheme, lets any port
    through for an entry configured without one, and covers the copilot's chat
    endpoint. httpx also keeps the header on an http-to-https redirect."""
    url, configured = request.url, _configured_ollama_url()
    # Both read by httpx: IDNA-encoded host, a scheme's default port as None.
    if configured is None or (url.scheme, url.raw_host, url.port) != (
        configured.scheme,
        configured.raw_host,
        configured.port,
    ):
        request.headers.pop("authorization", None)


async def _call_ollama(
    *,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float | None,
    tools: list[dict] | None,
    force_json_output: bool,
    ollama_host: str,
    timeout_seconds: float,
) -> ProviderResponse:
    if tools:
        raise ValueError("Ollama does not support tools.")

    messages = _prepare_ollama_messages(messages)

    # SSRF guard — the host can be user-supplied (block-layer input
    # field), so it must match an operator-configured trust list.
    checked, is_trusted, _ = await validate_url_host(
        _ollama_url(ollama_host), trusted_hostnames=_trusted_ollama_hostnames()
    )
    if checked.port == 0:
        # Ollama's client reads port 0 as no port and connects to its default.
        raise ValueError(f"Ollama host {ollama_host!r} has an invalid port")
    # Connect to the URL that was checked, never the raw input: Ollama's own
    # parser reads some spellings (a backslash before "@", a leading "//") as a
    # different host.
    host = checked.geturl()

    # ``num_predict`` is Ollama's OUTPUT token cap. ``num_ctx`` (the
    # input context window) is deliberately left at the model default —
    # setting it from ``max_tokens`` silently truncated long prompts to
    # the output budget.
    options: dict[str, Any] = {"num_predict": max_tokens}
    if temperature is not None:
        options["temperature"] = temperature

    response = await _send_ollama_chat(
        host,
        is_trusted=is_trusted,
        timeout_seconds=timeout_seconds,
        model=model,
        messages=messages,
        json_format=force_json_output,
        options=options,
    )
    return ProviderResponse(
        content=response.message.content or "",
        prompt_tokens=response.prompt_eval_count or 0,
        completion_tokens=response.eval_count or 0,
        raw_response=response,
    )


def _prepare_ollama_messages(messages: list[dict]) -> list[dict]:
    prepared: list[dict] = []
    for message in messages:
        images = message.get("images")
        if images is None:
            prepared.append(message)
            continue
        if not isinstance(images, (list, tuple)):
            raise ValueError(
                "Ollama images must be a list of base64-encoded image data"
            )
        prepared.append(
            {**message, "images": [_decode_ollama_image(image) for image in images]}
        )
    return prepared


def _decode_ollama_image(image: object) -> bytes:
    if isinstance(image, bytes):
        return image
    if not isinstance(image, str):
        raise ValueError("Ollama images must contain base64-encoded image data")
    try:
        return base64.b64decode(
            image.replace("\r", "").replace("\n", ""), validate=True
        )
    except (binascii.Error, ValueError) as exc:
        raise ValueError(
            "Ollama images must contain base64-encoded image data"
        ) from exc


async def _send_ollama_chat(
    host: str,
    *,
    is_trusted: bool,
    timeout_seconds: float,
    model: str,
    messages: list[dict],
    json_format: bool,
    options: dict[str, Any],
) -> ollama.ChatResponse:
    """Send one chat to the checked *host*, connecting the way its trust
    allows."""
    client_kwargs: dict[str, Any] = {
        "host": host,
        "timeout": request_timeout(timeout_seconds),
        "headers": {"Accept-Encoding": "identity"},
        "event_hooks": {
            "request": [_scope_ollama_key, record_http_request],
            "response": [record_http_response, _bound_ollama_response],
        },
    }
    if not is_trusted:
        # The host passed the address check, but ollama.AsyncClient hands the
        # name to httpx, which resolves it again to connect and follows
        # redirects on its own: a changed DNS answer or a redirect could still
        # reach an internal address. The egress proxy checks every address it
        # dials, on every hop. Trusted operator hosts connect without it: they
        # are usually loopback, which the public-only proxy refuses.
        client_kwargs["proxy"] = egress_proxy_url()

    client = ollama.AsyncClient(**client_kwargs)
    try:
        return await client.chat(
            model=model,
            messages=messages,
            stream=False,
            format="json" if json_format else None,
            options=options,
        )
    except httpx.ProxyError as e:
        if is_trusted:
            raise
        # httpx's wording names a proxy the user never configured.
        raise ConnectionError(
            f"Could not connect to Ollama at {host}: it is unreachable or "
            "not on a public address."
        ) from e


async def _bound_ollama_response(response: httpx.Response) -> None:
    """Refuse an answer compressed against the request's ``Accept-Encoding:
    identity``, and stop reading one past ``_OLLAMA_MAX_RESPONSE_BYTES``.

    Runs before httpx reads the body, so the count is of bytes as they arrive."""
    encoding = response.headers.get("content-encoding", "identity").strip().lower()
    if encoding not in ("", "identity"):
        raise ValueError(f"Ollama answered with a {encoding!r}-encoded body")
    # An AsyncClient's response stream is always an async one.
    stream = cast(httpx.AsyncByteStream, response.stream)
    response.stream = _CappedStream(stream, _OLLAMA_MAX_RESPONSE_BYTES)


class _CappedStream(httpx.AsyncByteStream):
    """A response body that raises once it passes *limit* bytes."""

    def __init__(self, stream: httpx.AsyncByteStream, limit: int) -> None:
        self._stream = stream
        self._limit = limit

    async def __aiter__(self) -> AsyncIterator[bytes]:
        received = 0
        async for chunk in self._stream:
            received += len(chunk)
            if received > self._limit:
                raise ResponseTooLargeError(self._limit)
            yield chunk

    async def aclose(self) -> None:
        await self._stream.aclose()


def _trusted_ollama_hostnames() -> list[str]:
    """Hosts an Ollama call may target without IP-resolution checks.

    Two operator-set config values can name the local LLM endpoint, and
    both are equally trusted:

      * ``Config.ollama_host`` — the block layer's Ollama setting.
      * ``ChatConfig.base_url`` (``CHAT_BASE_URL``) — the copilot chat
        endpoint, which the dream pass normalizes into ``ollama_host``
        on the local transport.

    Deriving the allowlist from only the former made every local dream
    phase fail the SSRF check whenever the two were configured
    differently (e.g. backend in Docker with
    ``CHAT_BASE_URL=http://host.docker.internal:11434/v1`` while
    ``Config.ollama_host`` sat at its ``localhost:11434`` default).
    """
    trusted = [settings.config.ollama_host]
    chat_base_url = _chat_config_base_url()
    if chat_base_url:
        trusted.append(chat_base_url)
    return trusted


def _chat_config_base_url() -> str | None:
    """Read the copilot ``ChatConfig.base_url`` for the Ollama trust list.

    A broken chat config must not take down block-layer Ollama calls —
    on any failure fall back to the block-layer trust list only. The
    failure is deliberately NOT memoized (``lru_cache`` doesn't cache
    exceptions), so a fixed config is picked up on a later dispatch.
    """
    try:
        return _read_chat_config_base_url()
    except Exception:
        logger.warning(
            "Could not read ChatConfig.base_url for the Ollama trusted-host "
            "list; falling back to Config.ollama_host only.",
            exc_info=True,
        )
        return None


@functools.lru_cache(maxsize=1)
def _read_chat_config_base_url() -> str | None:
    """Construct ``ChatConfig`` once and memoize its ``base_url``.

    ``ChatConfig`` is a pydantic-settings class with ``env_file=".env"``,
    so each construction does synchronous dotenv disk I/O plus the full
    validator chain (including repeated validator warnings) — per-call
    construction meant that ran on every Ollama dispatch for a value
    that only changes with the environment.

    Lazy import: ``backend.copilot.config`` imports this module (for
    ``ProviderLiteral``), so a top-level import here would be circular.
    """
    from backend.copilot.config import ChatConfig

    return ChatConfig().base_url


# ---------------------------------------------------------------------------
# OpenAI-compatible chat completions (OpenRouter, Llama API, AI/ML, v0, xAI)
# ---------------------------------------------------------------------------


async def _call_openai_compat(
    *,
    base_url: str,
    model: str,
    api_key: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float | None,
    tools: list[dict] | None,
    force_json_output: bool,
    parallel_tool_calls: bool | openai.Omit,
    timeout_seconds: float,
    include_openrouter_extras: bool,
    extra_headers: dict[str, str] | None = None,
    default_headers: dict[str, str] | None = None,
    service_tier: str | None = None,
    max_tokens_ceiling: int | None = None,
    reasoning_effort: str | None = None,
) -> ProviderResponse:
    client_kwargs: dict[str, Any] = {"base_url": base_url, "api_key": api_key}
    if default_headers:
        client_kwargs["default_headers"] = default_headers

    call_kwargs: dict[str, Any] = dict(
        model=model,
        messages=cast(list[ChatCompletionMessageParam], messages),
        max_tokens=max_tokens,
        tools=(cast(list[ChatCompletionToolParam], tools) if tools else openai.omit),
        parallel_tool_calls=parallel_tool_calls,
        response_format=(
            ResponseFormatJSONObject(type="json_object")
            if force_json_output
            else openai.omit
        ),
        timeout=request_timeout(timeout_seconds),
    )
    # Same guard as the Anthropic path — only send ``temperature`` when
    # the caller set one, so upstreams that reject it (some reasoning
    # models behind OpenRouter) never see the field.
    if temperature is not None:
        call_kwargs["temperature"] = temperature
    extra_body: dict[str, Any] = {}
    if include_openrouter_extras:
        # Ask OpenRouter to surface per-request USD cost on `usage.cost`.
        # Same shape used by backend/executor/simulator.py — keep aligned.
        extra_body["usage"] = {"include": True}
        reasoning, call_kwargs["max_tokens"] = small_call_reasoning(
            model, max_tokens, max_tokens_ceiling
        )
        extra_body.update(reasoning)
        call_kwargs["extra_headers"] = {
            "HTTP-Referer": "https://agpt.co",
            "X-Title": "AutoGPT",
        }
    elif extra_headers:
        call_kwargs["extra_headers"] = extra_headers
    if reasoning_effort:
        extra_body["reasoning_effort"] = reasoning_effort
    if service_tier:
        # OpenRouter forwards ``service_tier`` to OpenAI- and Google-backed
        # models. Setting it for other upstreams is harmless — OpenRouter
        # drops unknown params silently rather than failing the request.
        extra_body["service_tier"] = service_tier
    if extra_body:
        call_kwargs["extra_body"] = extra_body

    http_client = attempt_logging_http_client(openai.DefaultAsyncHttpxClient)
    try:
        client = openai.AsyncOpenAI(**client_kwargs, http_client=http_client)
        response = await client.chat.completions.create(**call_kwargs)
    finally:
        await http_client.aclose()
    if not response.choices:
        raise ValueError(f"{base_url} returned empty choices in response")

    cache_read, cache_creation = _extract_openai_compat_cache_tokens(response)
    finish_reason = response.choices[0].finish_reason

    return ProviderResponse(
        content=response.choices[0].message.content or "",
        # Callers check Anthropic's "max_tokens"; OpenAI calls it "length".
        stop_reason="max_tokens" if finish_reason == "length" else finish_reason,
        prompt_tokens=response.usage.prompt_tokens if response.usage else 0,
        completion_tokens=(response.usage.completion_tokens if response.usage else 0),
        cache_read_tokens=cache_read,
        cache_creation_tokens=cache_creation,
        tool_calls=extract_openai_tool_calls(response),
        reasoning=extract_openai_reasoning(response),
        cost_usd=(
            extract_openrouter_cost(response) if include_openrouter_extras else None
        ),
        raw_response=response.choices[0].message,
    )


def _extract_openai_compat_cache_tokens(response: Any) -> tuple[int, int]:
    """Extract (cache_read, cache_creation) from an OpenAI-compat usage block.

    Provider quirks this navigates:
      * Standard OpenAI: ``usage.prompt_tokens_details.cached_tokens``
      * OpenRouter routing to Anthropic: cache writes surface as
        ``prompt_tokens_details.model_extra["cache_write_tokens"]``
      * Anthropic-via-OpenAI-compat (rare): writes under
        ``cache_creation_input_tokens`` on the same ``model_extra`` blob

    Returns ``(0, 0)`` when no usage object is present so cost
    computation degrades gracefully on providers that don't return it.
    """
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0
    ptd = getattr(usage, "prompt_tokens_details", None)
    if ptd is None:
        return 0, 0
    cache_read = int(getattr(ptd, "cached_tokens", 0) or 0)
    ptd_extras = getattr(ptd, "model_extra", None) or {}
    cache_creation = int(
        ptd_extras.get("cache_write_tokens")
        or ptd_extras.get("cache_creation_input_tokens")
        or 0
    )
    return cache_read, cache_creation


# ---------------------------------------------------------------------------
# Streaming dispatch (chat baseline)
# ---------------------------------------------------------------------------
#
# The chat baseline path needs the raw provider stream so it can iterate
# chunks for delta-emitted SSE events, accumulate per-chunk token /
# cost / cache deltas into its ``_BaselineStreamState``, and react to
# tool-call partials as they arrive. Returning a normalized
# ``ProviderResponse`` would collapse those incremental signals — so
# the streaming entry-point returns the SDK's ``AsyncStream`` object
# directly. The caller still owns chunk parsing; the helper centralizes
# client instantiation + the OpenAI-compat ``create_kwargs`` assembly
# (``extra_body``, ``extra_headers``, ``stream_options``, tools).
#
# Client factory injection:
#   Callers that need an ``openai.AsyncOpenAI`` subclass pass it as
#   ``client_factory`` (any subclass with the same constructor) and the
#   helper builds the client from it. Defaults to ``openai.AsyncOpenAI``.


# Wider than ``ProviderResponse`` because the caller picks up chunks
# directly. Typed as ``Any`` to avoid importing the SDK's private
# stream typevars across the helper boundary — the openai SDK is the
# source of truth for chunk shape and callers are already openai-shape
# aware (they came here from a direct SDK call).
StreamResponse = Any


async def call_provider_stream(
    *,
    model: str,
    messages: list[dict],
    client: openai.AsyncOpenAI | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    extra_body: dict[str, Any] | None = None,
    extra_headers: dict[str, str] | None = None,
    stream_options: dict[str, Any] | None = None,
    tools: list[dict] | None = None,
    max_tokens: int | openai.Omit = openai.omit,
    timeout: float | openai.Omit = openai.omit,
    client_factory: type[openai.AsyncOpenAI] = openai.AsyncOpenAI,
) -> StreamResponse:
    """Open an OpenAI-compatible streaming chat completion and return
    the raw ``AsyncStream`` for the caller to iterate.

    Used by the chat baseline path. The non-streaming sync helper
    (``call_provider``) is the right choice for everything else — only
    consumers that need chunk-level deltas (tool partials, incremental
    SSE tokens) belong here.

    Either pass a pre-built ``client`` (the chat layer caches its
    client at module level) OR pass
    ``base_url`` + ``api_key`` and the helper builds one via
    ``client_factory``. The chat layer prefers the pre-built path so
    TCP connections stay pooled across turns; tests pass a mocked
    client. Default factory is ``openai.AsyncOpenAI``.

    Does NOT wrap the call in ``asyncio.wait_for`` and defaults
    ``timeout`` to ``openai.omit`` so the SDK / client's own per-request
    default applies. A streaming chat request can legitimately run
    minutes (long reasoning, large tool-call payloads) and the
    streaming protocol already exposes keepalive failures via chunk
    timeouts; the caller's outer cancel scope is the right place to
    bound total time. Pass an explicit ``timeout`` only when you
    really mean per-request inter-chunk read timeout.
    """
    sanitize_messages_for_utf8(messages)
    if client is None:
        if base_url is None or api_key is None:
            raise ValueError(
                "call_provider_stream: pass either `client` or both "
                "`base_url` and `api_key`."
            )
        client = client_factory(base_url=base_url, api_key=api_key)
    create_kwargs: dict[str, Any] = {
        "model": model,
        "messages": cast(list[ChatCompletionMessageParam], messages),
        "stream": True,
    }
    if not isinstance(timeout, openai.Omit):
        create_kwargs["timeout"] = timeout
    # Only set ``max_tokens`` when the caller passed a real value. Some
    # transports (OpenRouter on thinking routes) inject their own
    # default and 400 on a redundant client-side limit, so the chat
    # baseline path passes ``openai.omit`` to skip the field
    # entirely.
    if not isinstance(max_tokens, openai.Omit):
        create_kwargs["max_tokens"] = max_tokens
    if extra_body:
        create_kwargs["extra_body"] = extra_body
    if extra_headers:
        create_kwargs["extra_headers"] = extra_headers
    if stream_options:
        create_kwargs["stream_options"] = stream_options
    if tools:
        create_kwargs["tools"] = cast(list[ChatCompletionToolParam], list(tools))
    return await client.chat.completions.create(**create_kwargs)


async def call_provider_openai_compat_sync(
    *,
    model: str,
    messages: list[dict],
    max_tokens: int,
    client: openai.AsyncOpenAI | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    extra_body: dict[str, Any] | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout_seconds: float | None = None,
    temperature: float | None = None,
    client_factory: type[openai.AsyncOpenAI] = openai.AsyncOpenAI,
) -> Any:
    """Non-streaming OpenAI-compat chat call, returns the raw SDK
    ``ChatCompletion`` so callers that already navigate
    ``response.usage`` / ``response.choices`` directly don't need to
    rewrite their extraction logic.

    Used by the chat title-generation path. New callers without
    SDK-specific extraction logic should prefer ``call_provider``
    which normalizes into ``ProviderResponse``.

    Either pass a pre-built ``client`` OR ``base_url`` + ``api_key``
    + (optionally) ``client_factory``. See ``call_provider_stream``
    for rationale.
    """
    if timeout_seconds is None:
        timeout_seconds = DEFAULT_REQUEST_TIMEOUT_SECONDS
    sanitize_messages_for_utf8(messages)
    if client is None:
        if base_url is None or api_key is None:
            raise ValueError(
                "call_provider_openai_compat_sync: pass either `client` "
                "or both `base_url` and `api_key`."
            )
        client = client_factory(base_url=base_url, api_key=api_key)
    create_kwargs: dict[str, Any] = {
        "model": model,
        "messages": cast(list[ChatCompletionMessageParam], messages),
        "max_tokens": max_tokens,
        "timeout": request_timeout(timeout_seconds),
    }
    if temperature is not None:
        create_kwargs["temperature"] = temperature
    if client.base_url.host == httpx.URL(OPENROUTER_BASE_URL).host:
        reasoning, create_kwargs["max_tokens"] = small_call_reasoning(model, max_tokens)
        extra_body = {**(extra_body or {}), **reasoning}
    if extra_body:
        create_kwargs["extra_body"] = extra_body
    if extra_headers:
        create_kwargs["extra_headers"] = extra_headers
    # Same total-duration guarantee as ``call_provider``: the per-request httpx
    # timeout alone is per ATTEMPT, and the SDK's own max_retries multiplies it.
    try:
        return await asyncio.wait_for(
            client.chat.completions.create(**create_kwargs),
            timeout=timeout_seconds,
        )
    except asyncio.TimeoutError as exc:
        raise timeout_error(model, timeout_seconds) from exc


def small_call_reasoning(
    model: str, max_tokens: int, ceiling: int | None = None
) -> tuple[dict[str, Any], int]:
    """OpenRouter ``extra_body`` reasoning and ``max_tokens`` for a small call.

    A call capped at ``NO_REASONING_MAX_TOKENS`` or less turns reasoning off on
    Claude 5, or asks for low effort where Claude always thinks. On a model in
    ``_OPENROUTER_LEAST_REASONING_EFFORT`` it asks for
    that model's least reasoning (an effort, reasoning off, or the model's
    default). Any other model keeps its own reasoning. A model that may still
    reason is capped at no less than ``SMALL_CALL_REASONING_FLOOR``, or
    ``ceiling`` (the room left in the context window) when that is lower, so a
    model with no entry still has room to answer. Bigger calls go as they are.
    """
    if max_tokens > NO_REASONING_MAX_TOKENS:
        return {}, max_tokens
    if _is_small_always_thinking_call(model, max_tokens):
        return {"reasoning": {"effort": "low"}}, max(
            max_tokens, _reasoning_floor(ceiling)
        )
    if strip_anthropic_vendor_prefix(model).startswith(CLAUDE_5_FAMILY_PREFIXES):
        return {"reasoning": {"enabled": False}}, max_tokens
    # A routing variant (``:nitro``, ``:free``) reasons like the model itself.
    base = model.split(":", 1)[0]
    effort = _OPENROUTER_LEAST_REASONING_EFFORT.get(base)
    if effort is None and _keeps_small_cap_natively(base):
        effort = _REASONING_NOT_BY_DEFAULT
    if effort is None:
        return {}, max(max_tokens, _reasoning_floor(ceiling))
    if effort == _REASONING_NOT_BY_DEFAULT:
        return {}, max_tokens
    if effort == _REASONING_OFF:
        return {"reasoning": {"enabled": False}}, max_tokens
    if effort != "none":
        max_tokens = max(max_tokens, _reasoning_floor(ceiling))
    if effort == _REASONING_DEFAULT:
        return {}, max_tokens
    return {"reasoning": {"effort": effort}}, max_tokens


def _keeps_small_cap_natively(model: str) -> bool:
    """Whether an OpenRouter Claude or OpenAI model is one the native tables
    list as not reasoning unless asked."""
    if model.startswith("openai/"):
        return _openai_base_name(model.removeprefix("openai/")) in (
            _OPENAI_NOT_REASONING_BY_DEFAULT
        )
    return _ANTHROPIC_LEAST_THINKING.get(_native_anthropic_slug(model)) == {}


def _openai_base_name(model: str) -> str:
    return _OPENAI_DATE_SUFFIX_RE.sub("", model)


def _is_small_always_thinking_call(model: str, max_tokens: int) -> bool:
    """Whether a call this small would go to a Claude model that thinks first
    whatever it is sent."""
    return (
        max_tokens <= NO_REASONING_MAX_TOKENS
        and _native_anthropic_slug(model) in _ANTHROPIC_ALWAYS_THINKS
    )


def _reasoning_floor(ceiling: int | None) -> int:
    """``SMALL_CALL_REASONING_FLOOR``, but never past the room in the window."""
    if ceiling is None:
        return SMALL_CALL_REASONING_FLOOR
    return min(SMALL_CALL_REASONING_FLOOR, ceiling)


def small_call_openai_reasoning(
    model: str, max_tokens: int, ceiling: int | None = None
) -> tuple[Reasoning | None, int]:
    """``reasoning`` and ``max_output_tokens`` for a native OpenAI call.

    A call capped at ``NO_REASONING_MAX_TOKENS`` or less, on a model in
    ``OPENAI_LEAST_REASONING_EFFORT``, asks for that model's least effort; any
    other model keeps its own. A model that may still reason is capped at no
    less than ``SMALL_CALL_REASONING_FLOOR``, or ``ceiling`` when that is
    lower, so a model with no entry still has room to answer. Bigger calls go
    as they are.
    """
    if max_tokens > NO_REASONING_MAX_TOKENS:
        return None, max_tokens
    name = _openai_base_name(model)
    if name in _OPENAI_NOT_REASONING_BY_DEFAULT:
        return None, max_tokens
    effort = OPENAI_LEAST_REASONING_EFFORT.get(name)
    if effort is None:
        return None, max(max_tokens, _reasoning_floor(ceiling))
    if effort != "none":
        max_tokens = max(max_tokens, _reasoning_floor(ceiling))
    # The API takes ``none``; this SDK's ``ReasoningEffort`` predates it.
    return cast(Reasoning, {"effort": effort}), max_tokens


def small_call_anthropic_thinking(
    model: str, max_tokens: int, ceiling: int | None = None
) -> tuple[dict[str, Any], int]:
    """Request fields and ``max_tokens`` for a native Anthropic call.

    A call capped at ``NO_REASONING_MAX_TOKENS`` or less, on a model in
    ``_ANTHROPIC_LEAST_THINKING``, asks for that model's least thinking: off
    where the model allows it, else its least effort; any other model keeps its
    own. A model that may still think is capped at no less than
    ``SMALL_CALL_REASONING_FLOOR``, or ``ceiling`` when that is lower, so a
    model with no entry still has room to answer. Bigger calls go as they are.
    """
    if max_tokens > NO_REASONING_MAX_TOKENS:
        return {}, max_tokens
    native = strip_anthropic_vendor_prefix(model).replace(".", "-")
    least = _ANTHROPIC_LEAST_THINKING.get(MODEL_DATE_SUFFIX_RE.sub("", native))
    if least is None:
        return {}, max(max_tokens, _reasoning_floor(ceiling))
    if "output_config" in least:
        max_tokens = max(max_tokens, _reasoning_floor(ceiling))
    return least, max_tokens


def timeout_error(target: str, timeout_seconds: float) -> TimeoutError:
    """Provider-agnostic timeout text. The block layer adds its own UI-specific
    remedy, which does not belong in a module dream/briefing/copilot also use."""
    return TimeoutError(
        f"LLM request to {target} exceeded {timeout_seconds}s and was cancelled. "
        "If the model was still generating, shorten the prompt or pick a faster "
        "model."
    )


# ---------------------------------------------------------------------------
# Batch submission (Anthropic Messages Batches API)
# ---------------------------------------------------------------------------


async def _submit_batch_one_request(
    *,
    provider: ProviderLiteral,
    model: str,
    api_key: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float | None,
    tools: list[dict] | None,
    tool_choice: dict | None,
    custom_id: str,
) -> BatchSubmissionRef:
    """Submit a single-request batch and return the provider's handle.

    The shared helper takes one ``call_provider(execution_mode="batch")``
    invocation = one batch submission with exactly one request. Callers
    that want to group several requests into one batch (e.g. dream
    submitting 3 phases together for a single ``custom_id`` namespace)
    can layer their own grouping on top — for the in-process orchestrator
    today, one request per submission is the right granularity because
    each phase has its own ``custom_id`` and ``apply`` handler anyway.

    Result apply is async — the BatchExecutor service polls Anthropic
    every 30s → 5min backoff, downloads results when ``processing_status
    == 'ended'``, and dispatches to a caller-registered callback keyed
    on ``custom_id``.
    """
    if provider == "anthropic":
        return await _submit_anthropic_batch(
            model=model,
            api_key=api_key,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            tools=tools,
            tool_choice=tool_choice,
            custom_id=custom_id,
        )
    if provider == "openai":
        raise NotImplementedError(
            "OpenAI batch submission is a follow-up to Step 4 "
            "(Anthropic-first; OpenAI batch lands when we add OpenAI "
            "models to the dream pass)."
        )
    raise NotImplementedError(
        f"execution_mode='batch' is only supported for provider='anthropic' "
        f"today; got provider={provider!r}. Callers should route to sync_baseline."
    )


async def _submit_anthropic_batch(
    *,
    model: str,
    api_key: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float | None,
    tools: list[dict] | None,
    tool_choice: dict | None,
    custom_id: str,
) -> BatchSubmissionRef:
    """Call ``client.messages.batches.create`` for a single-request batch.

    Anthropic accepts ``requests=[{custom_id, params}]`` where ``params``
    is a ``MessageCreateParams`` dict. We reuse the same message reshape
    + system-prompt wrapping logic the sync Anthropic path uses, so a
    batch request and its sync equivalent produce semantically identical
    LLM behaviour.
    """
    an_tools = convert_openai_tool_fmt_to_anthropic(tools)
    if isinstance(an_tools, list) and an_tools:
        an_tools[-1] = {**an_tools[-1], "cache_control": {"type": "ephemeral"}}

    system_messages = [p["content"] for p in messages if p["role"] == "system"]
    sysprompt = " ".join(system_messages)

    anth_messages: list[dict] = []
    last_role: str | None = None
    for p in messages:
        if p["role"] in ("user", "assistant"):
            if (
                p["role"] == last_role
                and anth_messages
                and isinstance(anth_messages[-1]["content"], str)
                and isinstance(p["content"], str)
            ):
                anth_messages[-1]["content"] += p["content"]
            else:
                anth_messages.append({"role": p["role"], "content": p["content"]})
                last_role = p["role"]

    params: dict[str, Any] = {
        "model": model,
        "messages": anth_messages,
        "max_tokens": max_tokens,
    }
    # Batch errors surface hours later in the result rows — never submit
    # temperature to models that reject it (no cheap retry exists here).
    if temperature is not None and _anthropic_accepts_temperature(model):
        params["temperature"] = temperature
    # Only attach tools / tool_choice when the caller actually passed
    # them — Anthropic rejects empty arrays with HTTP 400.
    if isinstance(an_tools, list) and an_tools:
        params["tools"] = an_tools
        if tool_choice is not None:
            params["tool_choice"] = tool_choice
    if sysprompt.strip():
        params["system"] = [
            {
                "type": "text",
                "text": sysprompt,
                "cache_control": {"type": "ephemeral"},
            }
        ]

    client = anthropic.AsyncAnthropic(api_key=api_key)
    # Anthropic's typed Request union is too strict for our dynamic
    # params shape (we conditionally include ``system`` / ``tools`` /
    # ``tool_choice``). The runtime contract accepts any dict matching
    # ``MessageCreateParamsNonStreaming`` — cast to ``Any`` to bypass
    # pyright's nominal check.
    batch_requests: Any = [{"custom_id": custom_id, "params": params}]
    batch = await client.messages.batches.create(requests=batch_requests)

    return BatchSubmissionRef(
        provider="anthropic",
        provider_batch_id=batch.id,
        custom_id=custom_id,
        submitted_at=datetime.now(timezone.utc),
    )


async def cancel_batch(
    *, provider: ProviderLiteral, provider_batch_id: str, api_key: str
) -> bool:
    """Best-effort cancel of an in-flight provider batch.

    Used when local bookkeeping fails *after* the provider already
    accepted a batch submission (e.g. the BatchExecutor pending-queue
    write fails): without a cancel the provider would run the paid batch
    to completion with no callback to consume it, orphaning the spend.
    Never raises — returns ``True`` only when the provider acknowledged
    the cancel.
    """
    try:
        if provider == "anthropic":
            client = anthropic.AsyncAnthropic(api_key=api_key)
            await client.messages.batches.cancel(provider_batch_id)
            return True
        logger.warning(
            "cancel_batch: no cancel path for provider=%s (batch=%s)",
            provider,
            provider_batch_id,
        )
        return False
    except Exception:
        logger.exception(
            "cancel_batch: failed to cancel provider=%s batch=%s",
            provider,
            provider_batch_id,
        )
        return False


# ---------------------------------------------------------------------------
# Batch poll + download (used by the BatchExecutor service)
# ---------------------------------------------------------------------------


BatchStatusLiteral = Literal["pending", "processing", "ended", "failed"]


@dataclass(slots=True)
class BatchResultRow:
    """One row from a downloaded batch result.

    Mirrors what ``dream/batch/models.BatchResult`` carries — kept as a
    plain dataclass at this layer so callers don't have to pull the
    dream-pass module into shared infrastructure.
    """

    custom_id: str
    content: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    error: str | None = None
    # Provider-native result object for callers that need raw access.
    # Kept out of repr + pydantic serialization (it's an opaque SDK object).
    raw_result: Any = Field(default=None, repr=False, exclude=True)

    def with_content(self, content: str) -> BatchResultRow:
        """This row with *content* in place of the provider's text, every
        other field kept: the dream callback stores the JSON it parsed out
        of a text answer."""
        return BatchResultRow(
            custom_id=self.custom_id,
            content=content,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cache_read_tokens=self.cache_read_tokens,
            cache_creation_tokens=self.cache_creation_tokens,
            error=self.error,
            raw_result=self.raw_result,
        )


async def poll_batch(
    *, provider: ProviderLiteral, provider_batch_id: str, api_key: str
) -> BatchStatusLiteral:
    """Return the current normalized status of a submitted batch.

    Maps Anthropic's ``processing_status`` (``in_progress`` /
    ``canceling`` / ``ended``) onto a small four-state enum the
    BatchExecutor switches on. ``canceling`` collapses to
    ``processing`` because callers can't act on it differently — we
    let Anthropic finish the cancellation and the next poll catches
    ``ended`` / ``failed``.
    """
    if provider != "anthropic":
        raise NotImplementedError(
            f"poll_batch only supports provider='anthropic' today; "
            f"got {provider!r}."
        )
    client = anthropic.AsyncAnthropic(api_key=api_key)
    batch = await client.messages.batches.retrieve(provider_batch_id)
    status = getattr(batch, "processing_status", None)
    if status == "ended":
        return "ended"
    if status == "in_progress":
        return "processing"
    if status == "canceling":
        return "processing"
    # Unknown / future states → log + report pending so the caller polls again.
    logger.warning(
        "Unknown Anthropic batch processing_status=%r — reporting pending.",
        status,
    )
    return "pending"


async def download_batch_results(
    *, provider: ProviderLiteral, provider_batch_id: str, api_key: str
) -> list[BatchResultRow]:
    """Download all per-request rows for a completed batch.

    Anthropic streams results as JSONL (one JSON object per line). For
    each line we extract:

      * ``custom_id`` — caller routing key
      * Either ``message.content`` (succeeded) → flatten to a JSON
        string for the dream parser, OR an error string
      * Per-row usage (input/output/cache_read/cache_creation)

    The downloaded rows are returned in submission order so callers
    can correlate by index when they don't care about ``custom_id``.
    """
    if provider != "anthropic":
        raise NotImplementedError(
            f"download_batch_results only supports provider='anthropic' "
            f"today; got {provider!r}."
        )
    client = anthropic.AsyncAnthropic(api_key=api_key)
    rows: list[BatchResultRow] = []
    async for entry in await client.messages.batches.results(provider_batch_id):
        custom_id = getattr(entry, "custom_id", "") or ""
        result = getattr(entry, "result", None)
        result_type = getattr(result, "type", None) if result is not None else None
        if result_type == "succeeded":
            message = getattr(result, "message", None)
            content_text = _anthropic_content_to_text(message)
            usage = getattr(message, "usage", None) if message is not None else None
            input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
            output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
            cache_read = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
            cache_creation = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
            rows.append(
                BatchResultRow(
                    custom_id=custom_id,
                    content=content_text,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cache_read_tokens=cache_read,
                    cache_creation_tokens=cache_creation,
                    error=(
                        "max_tokens"
                        if message is not None and message.stop_reason == "max_tokens"
                        else None
                    ),
                    raw_result=entry,
                )
            )
        else:
            # ``errored`` / ``canceled`` / ``expired`` — surface the
            # error string but keep token counts at 0 (the request
            # didn't run, so we don't owe Anthropic anything for it).
            error_obj = getattr(result, "error", None) if result is not None else None
            error_str = (
                str(error_obj) if error_obj is not None else (result_type or "errored")
            )
            rows.append(
                BatchResultRow(
                    custom_id=custom_id,
                    content="",
                    input_tokens=0,
                    output_tokens=0,
                    error=error_str,
                    raw_result=entry,
                )
            )
    return rows


def _anthropic_answer_blocks(
    message: anthropic.types.Message | None,
) -> list[anthropic.types.ContentBlock]:
    if message is None:
        return []
    return [
        block
        for block in message.content
        if block.type not in ("thinking", "redacted_thinking")
    ]


def _anthropic_content_to_text(message: anthropic.types.Message | None) -> str:
    """Flatten an Anthropic ``message.content`` blob into a string.

    Two shapes the BatchExecutor's downstream parser handles:
      * A ``tool_use`` block → ``json.dumps(input)`` of the first one. This
        is the "structured output" path: the dream pass offers one output
        tool, forced where the model accepts that (exactly one tool_use
        block) and left to the model's choice (``auto``) where it doesn't,
        in which case a short text block can come before the call. The
        dream pass parses the JSON straight into a Pydantic model.
      * No ``tool_use`` block → the ``text`` blocks joined with newlines
        (a single text block comes back as is).

    Returns ``""`` when the message is missing or empty.
    """
    content = _anthropic_answer_blocks(message)
    tool_use = next((block for block in content if block.type == "tool_use"), None)
    if tool_use is not None:
        return json_module.dumps(getattr(tool_use, "input", {}) or {})
    return "\n".join(
        getattr(block, "text", "") or ""
        for block in content
        if getattr(block, "type", None) == "text"
    )
