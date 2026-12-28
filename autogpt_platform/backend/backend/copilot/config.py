"""Configuration management for chat system."""

import json
import logging
import os
from typing import Annotated, Literal
from urllib.parse import urlparse

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from backend.util.clients import OPENROUTER_BASE_URL
from backend.util.llm.providers import ProviderLiteral

logger = logging.getLogger(__name__)


def _host_matches(base_url: str | None, suffix: str) -> bool:
    """True when ``base_url``'s parsed hostname equals or ends with
    ``.suffix``.

    Substring checks (``"anthropic.com" in base_url``) are flagged by
    CodeQL as incomplete URL sanitization — an attacker-controlled URL
    like ``https://evil.com/anthropic.com/x`` would match.  Parse the
    URL and compare the hostname so only the actual host is considered.
    """
    if not base_url:
        return False
    host = (urlparse(base_url).hostname or "").lower()
    suffix = suffix.lower()
    return host == suffix or host.endswith("." + suffix)


# Anthropic's OpenAI-compatible endpoint. Used by the baseline path when
# ``use_openrouter=False`` so the OpenAI SDK stays in place but talks
# directly to api.anthropic.com instead of going through OpenRouter.
ANTHROPIC_OPENAI_COMPAT_BASE_URL = "https://api.anthropic.com/v1/"

# Default values for the cloud-routed auxiliary models. The local transport
# auto-overrides them when left at default — see ``_apply_local_aux_models``
# below. Kept as module constants so the validator and the field defaults
# can't drift.
_DEFAULT_TITLE_MODEL = "anthropic/claude-haiku-5.5"
_DEFAULT_SIMULATION_MODEL = "google/gemini-2.5-flash-lite"
# The onboarding interview's floor: a fast model with thinking off reaches its
# first token in well under a second on the interviewer prompt.
_DEFAULT_ONBOARDING_INTERVIEW_MODEL = "anthropic/claude-haiku-5.5"
# Default for ``fast_advanced_model`` — kept in sync with the field default
# below. ``_apply_local_aux_models`` reads this to detect "operator left it
# at the cloud default" so it can rewrite to ``fast_standard_model`` under
# local transport (otherwise an "advanced" tier request 404s against
# Ollama's OpenAI shim — no ``anthropic/`` slugs there).
_DEFAULT_FAST_ADVANCED_MODEL = "anthropic/claude-opus-5-6"

# Vendor prefixes that exist in the OpenRouter catalog (i.e. accepted by the
# cloud transports and rejected by Ollama's OpenAI shim). Kept as an explicit
# set rather than detecting any '/' so a custom registry path
# ('myregistry.io/foo') used as a model name isn't taken for a cloud slug.
_CLOUD_VENDOR_PREFIXES = (
    "openai/",
    "anthropic/",
    "google/",
    "meta-llama/",
    "mistralai/",
    "deepseek/",
    "qwen/",
    "x-ai/",
    "cohere/",
)


def is_cloud_vendor_slug(model: str) -> bool:
    """Whether ``model`` names a cloud vendor's model, which a local server
    doesn't have. Bare tags and custom registry paths don't."""
    return model.startswith(_CLOUD_VENDOR_PREFIXES)


TransportName = Literal["subscription", "openrouter", "direct_anthropic", "local"]
CopilotLlmAuthProvider = Literal["platform", "codex", "microsoft_365_copilot"]


class TransportProfile(BaseModel):
    """Per-transport behaviour table.

    Each row collapses what *was* a scattered set of ``if config.use_X``
    checks (model-vendor validation, SDK availability, api_key fallback
    chain, auxiliary-model derivation) into named capabilities the
    config can read once. Adding a new transport (vLLM, llama.cpp,
    LocalAI, …) becomes "add a row to ``_TRANSPORT_PROFILES``" instead
    of "find every transport branch and extend the if/else."

    Read at call sites via ``ChatConfig.transport`` — never instantiate
    directly. Frozen so the ``_TRANSPORT_PROFILES`` constants table is
    immutable at runtime.
    """

    model_config = ConfigDict(frozen=True)

    name: TransportName
    # Whether the Claude Agent SDK CLI can be invoked under this transport.
    # The CLI speaks Anthropic's wire protocol, so only Anthropic-compatible
    # transports qualify. ``local`` (Ollama et al.) → False, downgraded to
    # baseline at request time.
    supports_sdk: bool
    # If set, the SDK model slug must come from this provider — otherwise
    # ``_validate_sdk_model_vendor_compatibility`` raises at config load.
    # ``None`` means "no vendor constraint" (OpenRouter accepts any slug;
    # subscription resolves to None and bypasses the check; local skips
    # the SDK entirely).
    sdk_model_vendor_constraint: str | None
    # Env vars consulted in order when ``CHAT_API_KEY`` is unset. Empty
    # tuple = no fallback — the transport requires CHAT_API_KEY explicitly
    # (local) or doesn't use api_key at all (subscription).
    api_key_fallback_envs: tuple[str, ...]
    # When True, ``title_model`` / ``simulation_model`` left at their cloud
    # defaults are overridden to ``fast_standard_model`` so operators don't
    # have to set every CHAT_*_MODEL slug. Cloud transports leave them
    # alone — operators can mix providers per field if they want.
    inherit_fast_model_for_aux: bool
    # Free-form provider string persisted to ``PlatformCostLog.provider`` for
    # rows attributable to this transport. Kept on the profile so the
    # baseline path, the simulator, the activity-status generator, and any
    # future cost-emitting call site share a single source of truth — a
    # ``provider="open_router"`` row from a local Ollama turn would
    # falsely show up as OR spend on the admin dashboard.
    cost_log_provider: str
    # Provider literal that any out-of-chat caller (dream pass, graphiti
    # memory ingest, future scheduled batch jobs) should pass to
    # ``backend.util.llm.providers.call_provider``. Maps the transport's
    # OpenAI-compat / direct-Anthropic / OpenRouter / Ollama endpoint
    # back into the typed ``ProviderLiteral`` ``call_provider`` accepts.
    # Read by ``backend.copilot.transport_routing`` to build the actual
    # provider kwargs; kept on the profile so adding a new transport row
    # automatically tells dream + graphiti where to dispatch.
    dispatch_provider: ProviderLiteral
    # Whether OpenAI's ``service_tier="flex"`` flows end-to-end on this
    # transport. True only for ``openrouter`` today: OpenRouter forwards
    # ``extra_body.service_tier`` to OpenAI-backed upstreams and gets the
    # ~50% discount; OpenAI native would also support it but we don't have
    # a "direct OpenAI" transport. False on subscription / direct_anthropic
    # (Anthropic has no flex tier — their cost-saver is batch) and on
    # ``local`` (Ollama silently ignores ``service_tier`` and there's no
    # discount to chase). Read by graphiti's flex-client builder to fall
    # back to the sync client when the active transport can't honour it.
    supports_flex_tier: bool


_TRANSPORT_PROFILES: dict[TransportName, TransportProfile] = {
    "subscription": TransportProfile(
        name="subscription",
        supports_sdk=True,
        sdk_model_vendor_constraint=None,
        api_key_fallback_envs=(),
        inherit_fast_model_for_aux=False,
        cost_log_provider="anthropic",
        dispatch_provider="anthropic",
        supports_flex_tier=False,
    ),
    "openrouter": TransportProfile(
        name="openrouter",
        supports_sdk=True,
        sdk_model_vendor_constraint=None,
        api_key_fallback_envs=("OPEN_ROUTER_API_KEY", "OPENAI_API_KEY"),
        inherit_fast_model_for_aux=False,
        cost_log_provider="open_router",
        dispatch_provider="open_router",
        supports_flex_tier=True,
    ),
    "direct_anthropic": TransportProfile(
        name="direct_anthropic",
        supports_sdk=True,
        sdk_model_vendor_constraint="anthropic",
        api_key_fallback_envs=("OPEN_ROUTER_API_KEY", "OPENAI_API_KEY"),
        inherit_fast_model_for_aux=False,
        cost_log_provider="anthropic",
        dispatch_provider="anthropic",
        supports_flex_tier=False,
    ),
    "local": TransportProfile(
        name="local",
        supports_sdk=False,
        sdk_model_vendor_constraint=None,
        api_key_fallback_envs=(),
        inherit_fast_model_for_aux=True,
        cost_log_provider="ollama",
        dispatch_provider="ollama",
        supports_flex_tier=False,
    ),
}

# Per-request routing mode for a single chat turn.
# - 'fast': route to the baseline OpenAI-compatible path with the cheaper model.
# - 'extended_thinking': route to the Claude Agent SDK path with the default
#   (opus) model.
# ``None`` means "no override"; the server falls back to the Claude Code
# subscription flag → config.use_claude_agent_sdk.
CopilotMode = Literal["fast", "extended_thinking"]

# Per-request model tier set by the frontend model toggle.
# 'standard' picks the cheaper everyday model for the active path —
#   ``fast_standard_model`` on the baseline path, ``thinking_standard_model``
#   on the SDK path.
# 'advanced' picks the premium model for the active path — ``fast_advanced_model``
#   on the baseline path, ``thinking_advanced_model`` on the SDK path (both
#   default to Opus today).
# None means no preference — falls through to LD per-user targeting, then config.
# Using tier names instead of model names keeps the contract model-agnostic.
CopilotLLMModel = Literal["standard", "advanced"]


class ChatConfig(BaseSettings):
    """Configuration for the chat system."""

    # Chat model tiers — a 2×2 of (path, tier).  ``path`` = ``CopilotMode``
    # (``"fast"`` → baseline OpenAI-compat / any OpenRouter model;
    # ``"extended_thinking"`` → Claude Agent SDK, Anthropic-only CLI).
    # ``tier`` = ``CopilotLLMModel`` (``"standard"`` / ``"advanced"``).
    # Each cell has its own config so the two paths can evolve
    # independently (cheap provider on baseline, Anthropic on SDK) at each
    # tier without conflating one path's needs with the other's constraint.
    #
    # Historical env var names (``CHAT_MODEL`` / ``CHAT_ADVANCED_MODEL`` /
    # ``CHAT_FAST_MODEL``) are preserved via ``validation_alias`` so
    # existing deployments continue to override the same effective cell.
    fast_standard_model: str = Field(
        default="anthropic/claude-sonnet-5-6",
        validation_alias=AliasChoices(
            "CHAT_FAST_STANDARD_MODEL",
            "CHAT_FAST_MODEL",
        ),
        description="Baseline path, 'standard' / ``None`` tier.  Per-user "
        "overrides flow through ``copilot-model-routing[fast][standard]`` "
        "(see ``copilot/model_router.py``); this value is the fallback.",
    )
    fast_advanced_model: str = Field(
        default=_DEFAULT_FAST_ADVANCED_MODEL,
        validation_alias=AliasChoices("CHAT_FAST_ADVANCED_MODEL"),
        description="Baseline path, 'advanced' tier.  LD override: "
        "``copilot-model-routing[fast][advanced]``. Auto-overridden to "
        "match ``fast_standard_model`` under ``use_local`` when left at "
        "the cloud default — see ``_apply_local_aux_models``.",
    )
    thinking_standard_model: str = Field(
        default="anthropic/claude-sonnet-5-6",
        validation_alias=AliasChoices(
            "CHAT_THINKING_STANDARD_MODEL",
            "CHAT_MODEL",
        ),
        description="SDK (extended-thinking) path, 'standard' / ``None`` "
        "tier.  LD override: ``copilot-model-routing[thinking][standard]``.",
    )
    thinking_advanced_model: str = Field(
        default="anthropic/claude-opus-5-6",
        validation_alias=AliasChoices(
            "CHAT_THINKING_ADVANCED_MODEL",
            "CHAT_ADVANCED_MODEL",
        ),
        description="SDK (extended-thinking) path, 'advanced' tier.  LD "
        "override: ``copilot-model-routing[thinking][advanced]``.",
    )
    onboarding_interview_model: str = Field(
        default=_DEFAULT_ONBOARDING_INTERVIEW_MODEL,
        description="Model for Otto's onboarding interview, which always runs "
        "on the baseline path with thinking off and ignores the tier toggle. "
        "The catalog's ``copilot_onboarding_interview`` routing cell comes "
        "first (see ``copilot/model_router.py``); this value is the fallback. "
        "Auto-overridden to match ``fast_standard_model`` under ``use_local`` "
        "when left at the cloud default — see ``_apply_local_aux_models``.",
    )
    learning_reviewer_model: str = Field(
        default="",
        description="Model for the nightly skill-learning review. Empty (the "
        "default) routes to ``fast_standard_model`` through the normal chat "
        "transport so the reviewer follows the same routing and accounting "
        "as ordinary work; set ``CHAT_LEARNING_REVIEWER_MODEL`` to pin a "
        "model chosen through evaluation.",
    )
    title_model: str = Field(
        default=_DEFAULT_TITLE_MODEL,
        description="Model to use for generating session titles (should be "
        "fast/cheap). Default is Anthropic Haiku so direct-Anthropic "
        "deployments (``CHAT_USE_OPENROUTER=false``) can route the title "
        "call through the same client without 404-ing on a non-Anthropic "
        "vendor prefix.  OpenRouter deployments can override to a cheaper "
        "non-Anthropic alternative (e.g. ``CHAT_TITLE_MODEL=openai/gpt-4o-mini``) "
        "via env without code changes. Auto-overridden to match "
        "``fast_standard_model`` under ``use_local`` when left at the cloud "
        "default — see ``_apply_local_aux_models``.",
    )
    simulation_model: str = Field(
        default=_DEFAULT_SIMULATION_MODEL,
        description="Model for dry-run block simulation. Constraints: "
        "(1) the LLM-simulation path calls OpenRouter's OpenAI-compat "
        "endpoint with ``response_format=json_object`` and "
        "``json.loads()`` the response — Claude wraps JSON in markdown "
        "fences here, Gemini doesn't; (2) the orchestrator BUILT_IN "
        "dry-run path dispatches on ``llm_model.metadata.provider`` — "
        "a Claude default would hit ``api.anthropic.com`` with the "
        "platform OR key and 401, while Gemini has provider=open_router "
        "and routes correctly. Flash-Lite satisfies both and keeps "
        "platform OR cost low. Auto-overridden to match "
        "``fast_standard_model`` under ``use_local`` when left at the "
        "cloud default — see ``_apply_local_aux_models``.",
    )
    gate_model: str = Field(
        default="anthropic/claude-haiku-4-5",
        description="Model backing the auto-mode action supervisor "
        "(``copilot/gate/classifier.py``). Deliberately NOT routed through "
        "``_apply_local_aux_models``: silently swapping a security "
        "classifier for whichever small model a local operator happens to "
        "run is exactly the substitution nobody would notice.",
    )
    gate_content_model: str = Field(
        default="anthropic/claude-sonnet-5",
        description="Model backing the content judge on outside reads "
        "(``copilot/gate/content.py``); Haiku missed most injections in pages "
        "past a few hundred characters. Not routed through "
        "``_apply_local_aux_models``, for the same reason as ``gate_model``.",
    )
    gate_timeout_s: float = Field(
        default=6.0,
        description="Hard timeout for one gate classification. Expiry is not "
        "an error path — it resolves to 'ask'.",
    )
    gate_first_stage: Literal["none", "jev"] = Field(
        default="jev",
        description="First stage of the action supervisor: Jev decides every "
        "judged call and the LLM (``gate_model``) runs only on an ask, to write "
        "the reason. Off without ``TYPESAFE_API_KEY``.",
    )
    gate_jev_model: str = Field(
        default="jev-1.13.0",
        description="Pinned Jev version. Once TypeSafe retires it, calls run on "
        "``jev-latest`` and log an ERROR naming it.",
    )
    gate_jev_ask_threshold: float | None = Field(
        default=None,
        description="Unset: Jev's allow/ask choice decides. Set: the call also "
        "asks when Jev's must-ask probability reaches it (0.4 was measured).",
    )
    gate_jev_timeout_s: float = Field(
        default=2.0,
        description="Timeout for one Jev call; expiry falls through to the LLM.",
    )
    gate_shadow_arms: dict[str, Annotated[float, Field(ge=0.0, le=1.0)]] = Field(
        default_factory=lambda: {"tuned": 1.0},
        description="Judges that run beside the action gate's own in shadow mode "
        "(``gate/arms/``), by name (``tuned``), each with the share of the shadow's "
        "chats it judges, 0 to 1. JSON in ``CHAT_GATE_SHADOW_ARMS``; one left out or "
        "at 0 is off and an unknown name is ignored.",
    )
    gate_tuned_jev_model: str = Field(
        default="jev-latest",
        description="Jev model of the gate's tuned judge's first stage; each "
        "decision records the version that answered.",
    )
    gate_tuned_llm_model: str = Field(
        default="anthropic/claude-sonnet-5-5",
        description="Model of the gate's tuned judge's second stage, on the "
        "gate's own model client.",
    )
    read_screen_shadow_sample_rate: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Share of chats whose reads the read screen's shadow mode "
        "(``copilot-read-screen`` = shadow) judges and records, 0 to 1. Picked "
        "per chat, so a sampled chat is recorded whole.",
    )
    gate_shadow_sample_rate: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Share of chats whose tool calls the action gate's shadow mode "
        "(``copilot-auto-mode`` = shadow) judges and records, 0 to 1. Picked per "
        "chat, so a sampled chat is recorded whole.",
    )
    content_judge_timeout_s: float = Field(
        default=15.0,
        description="Hard timeout for one content-judge call on an outside "
        "read. Provisional until the supervisor measurement sets it from the "
        "judge's p95; expiry holds the read.",
    )
    api_key: str | None = Field(default=None, description="OpenAI API key")
    base_url: str | None = Field(
        default=OPENROUTER_BASE_URL,
        description="Base URL for API (e.g., for OpenRouter)",
    )

    # Auxiliary client credentials — used for non-Anthropic models (title
    # generation, simulator, builder helpers).  Kept independent of the
    # main client so flipping ``use_openrouter=False`` (main → direct
    # Anthropic) does not break aux calls that need OpenAI / Google / etc.
    # via OpenRouter.  Default to OpenRouter; fall back to the main
    # ``api_key`` / ``base_url`` when unset (preserves current behaviour
    # for deployments that haven't split the keys yet).
    aux_api_key: str | None = Field(
        default=None,
        description="API key for auxiliary models (title, builder helpers). "
        "Kept separate from ``api_key`` so direct-Anthropic main mode does not "
        "break non-Anthropic aux models. Falls back to OPEN_ROUTER_API_KEY / "
        "``api_key`` when unset.",
    )
    aux_base_url: str | None = Field(
        default=None,
        description="Base URL for auxiliary models. Falls back to ``base_url`` "
        "when unset (i.e. OpenRouter).",
    )

    direct_anthropic_api_key: str | None = Field(
        default=None,
        description="Anthropic API key for direct mode (use_openrouter=False). "
        "Used by the baseline OpenAI-compat client when pointed at "
        "api.anthropic.com. Falls back to ANTHROPIC_API_KEY env var.",
    )

    # Session TTL Configuration - 12 hours
    session_ttl: int = Field(default=43200, description="Session TTL in seconds")

    # Documented in docs/platform/rate-limits.md: update it with any change here.
    max_agent_runs: int = Field(default=30, description="Maximum number of agent runs")
    # Documented in docs/platform/rate-limits.md: update it with any change here.
    max_agent_schedules: int = Field(
        default=30, description="Maximum number of agent schedules"
    )

    # Stream registry configuration for SSE reconnection
    stream_ttl: int = Field(
        default=3600,
        description="TTL in seconds for stream data in Redis (1 hour)",
    )
    stream_lock_ttl: int = Field(
        default=120,
        description="TTL in seconds for stream lock (2 minutes). Short timeout allows "
        "reconnection after refresh/crash without long waits.",
    )

    # Redis key prefixes for stream registry
    session_meta_prefix: str = Field(
        default="chat:task:meta:",
        description="Prefix for session metadata hash keys",
    )
    turn_stream_prefix: str = Field(
        default="chat:stream:",
        description="Prefix for turn message stream keys",
    )

    # System prompt managed in PostHog (backend/util/posthog_prompts.py)
    system_prompt_name: str = Field(
        default="copilot-prompt",
        description="Name of the PostHog prompt the AutoPilot system prompt is "
        "read from",
    )
    system_prompt_cache_ttl: int = Field(
        default=300,
        ge=0,
        validation_alias=AliasChoices(
            "CHAT_SYSTEM_PROMPT_CACHE_TTL",
            "CHAT_LANGFUSE_PROMPT_CACHE_TTL",
        ),
        description="How long a process may serve a cached system prompt before "
        "re-fetching it from PostHog (0 to disable caching). Override via "
        "CHAT_SYSTEM_PROMPT_CACHE_TTL (legacy CHAT_LANGFUSE_PROMPT_CACHE_TTL still "
        "accepted).",
    )

    # PostHog LLM analytics (copilot/ai_spans.py)
    posthog_builtin_tool_spans: bool = Field(
        default=True,
        description="Send a PostHog ``$ai_span`` for each call of the SDK "
        "CLI's built-in tools (Task/Agent, WebSearch, ...), sub-agents' calls "
        "included. Off, only platform tools get spans. The high-volume lookups "
        "in ``ai_spans.UNTRACED_BUILTIN_TOOLS`` (Read, Grep, TodoWrite, ...) "
        "never get one.",
    )

    # Rate limiting — cost-based limits per day and per week, stored in
    # microdollars (1 USD = 1_000_000).  The counter tracks the real
    # generation cost reported by the provider (OpenRouter ``usage.cost``
    # or Claude Agent SDK ``total_cost_usd``), so cache discounts and
    # cross-model price differences are already reflected — no token
    # weighting or model multiplier is applied on top.
    # Checked at the HTTP layer (routes.py) before each turn.
    #
    # These are base limits for the FREE tier.  Higher tiers (PRO, BUSINESS,
    # ENTERPRISE) multiply these by their tier multiplier (see
    # rate_limit.TIER_MULTIPLIERS).  User tier is stored in the
    # User.subscriptionTier DB column and resolved inside
    # get_global_rate_limits().
    #
    # These defaults act as the ceiling when PostHog is unreachable;
    # the live per-tier values come from the COPILOT_*_COST_LIMIT flags.
    #
    # A negative value disables that window's cap. Self-hosted distributions
    # (the single-container image and the unraid template) export -1 for both
    # because the operator pays the model provider directly and, without
    # PostHog, every account resolves to NO_TIER → BASIC multiplier and
    # would otherwise inherit these cloud ceilings. The defaults here stay
    # positive so a PostHog outage on cloud never removes the cap.
    # Documented in docs/platform/rate-limits.md: update it with any change here.
    daily_cost_limit_microdollars: int = Field(
        default=2_500_000,
        description="Max cost per day in microdollars, resets at midnight UTC. "
        "0 means no spend allowed (will block); a negative value disables the "
        "daily cap (the self-hosted default).",
    )
    # Documented in docs/platform/rate-limits.md: update it with any change here.
    weekly_cost_limit_microdollars: int = Field(
        default=5_000_000,
        description="Max cost per week in microdollars, resets Monday 00:00 UTC. "
        "0 means no spend allowed (will block); a negative value disables the "
        "weekly cap (the self-hosted default).",
    )

    # Cost (in credits / cents) to reset the daily rate limit using credits.
    # When a user hits their daily limit, they can spend this amount to reset
    # the daily counter and keep working.  Set to 0 to disable the feature.
    # Documented in docs/platform/rate-limits.md: update it with any change here.
    rate_limit_reset_cost: int = Field(
        default=500,
        ge=0,
        description="Credit cost (in cents) for resetting the daily rate limit. 0 = disabled.",
    )
    # Documented in docs/platform/rate-limits.md: update it with any change here.
    max_daily_resets: int = Field(
        default=5,
        ge=0,
        description="Maximum number of credit-based rate limit resets per user per day. 0 = unlimited.",
    )

    # Claude Agent SDK Configuration
    use_claude_agent_sdk: bool = Field(
        default=True,
        description="Use Claude Agent SDK (True) or OpenAI-compatible LLM baseline (False)",
    )
    claude_agent_model: str | None = Field(
        default=None,
        description="Model for the Claude Agent SDK path. If None, derives from "
        "`thinking_standard_model` by stripping the OpenRouter provider prefix.",
    )
    claude_agent_max_buffer_size: int = Field(
        default=10 * 1024 * 1024,  # 10MB (default SDK is 1MB)
        description="Max buffer size in bytes for Claude Agent SDK JSON message parsing. "
        "Increase if tool outputs exceed the limit.",
    )
    claude_agent_max_subtasks: int = Field(
        default=10,
        description="Max number of concurrent sub-agent Tasks the SDK can run per session.",
    )
    claude_agent_use_resume: bool = Field(
        default=True,
        description="Use --resume for multi-turn conversations instead of "
        "history compression. Falls back to compression when unavailable.",
    )
    claude_agent_fallback_model: str = Field(
        default="",
        description="Fallback model when the primary model is unavailable (e.g. 529 "
        "overloaded). The SDK automatically retries with this cheaper model. "
        "Empty string disables the fallback (no --fallback-model flag passed to CLI).",
    )
    agent_max_turns: int = Field(
        default=100,
        ge=1,
        le=10000,
        validation_alias=AliasChoices(
            "CHAT_AGENT_MAX_TURNS",
            "CHAT_CLAUDE_AGENT_MAX_TURNS",
        ),
        description="Maximum number of tool-call rounds per turn on the "
        "baseline path, which has no spend governor. The Claude Agent SDK path, "
        "Codex models included, uses ``sdk_step_checkin`` instead. Override via "
        "CHAT_AGENT_MAX_TURNS env var (legacy CHAT_CLAUDE_AGENT_MAX_TURNS still "
        "accepted).",
    )
    sdk_step_checkin: int = Field(
        default=450,
        ge=1,
        le=10000,
        description="Model calls an SDK turn may make before its tools are "
        "refused for a check-in: the agent writes a progress summary and the "
        "user can choose to keep going, which starts a fresh count. The CLI's "
        "own max_turns sits a little above this as a backstop. Spend, not "
        "steps, is what bounds cost: the governor lands a turn at its budget.",
    )
    claude_agent_max_budget_usd: float = Field(
        default=10.0,
        ge=0.01,
        le=1000.0,
        description="Maximum spend in USD per SDK query — a backstop, not a "
        "target: it sits ~10x above the observed per-TURN p90. Measured over "
        "60 days ending 2026-09-02, one PlatformCostLog row = one turn: "
        "sonnet-5 p50 $0.28 / p75 $0.46 / p90 $0.93 (n=707); "
        "opus-4-8 p50 $0.49 / p90 $1.34 (n=18). Note request < turn < session: "
        "over half of all rows are near-zero utility calls (flash-lite, haiku, "
        "sonar), so unfiltered aggregates understate a real turn. "
        "Override via CHAT_CLAUDE_AGENT_MAX_BUDGET_USD env var.",
    )
    tree_ceiling_fraction_of_daily: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Share of the user's tier-scaled DAILY limit that one tree "
        "(a root turn plus everything it spawns) may consume. Scaling off the "
        "tier rather than a flat number keeps the ceiling proportionate: a "
        "NO_TIER user (multiplier 0.0) gets 0, i.e. no spawns at all.",
    )
    tree_ceiling_floor_microdollars: int = Field(
        default=500_000,
        ge=0,
        description="Lower bound on a tree ceiling, in microdollars ($0.50), so "
        "a small daily limit still affords a tree at least one real turn — "
        "per-SESSION spend is p50 $0.49 / p75 $1.14 / p90 $3.25 (n=319, "
        "60 days ending 2026-09-02).",
    )
    tree_ceiling_microdollars: int = Field(
        default=10_000_000,
        ge=0,
        description="Absolute cap on a tree ceiling, in microdollars ($10.00), "
        "applied after the tier-scaled fraction and the floor. The effective "
        "ceiling is min(remaining budget, max(fraction x tier daily, floor), "
        "this cap). Admission reads settled spend, so a tree can overshoot by "
        "up to (max_nodes - 1) concurrently admitted turns; the node cap is "
        "what bounds it.",
    )
    spend_ceiling_reset: Literal["never", "daily"] = Field(
        default="daily",
        description="When a chat's spend ceiling starts over: at each UTC "
        "midnight, like the daily usage limit (the ceiling and any approved "
        "raises reset with the day), or never within the chat.",
    )
    tree_max_nodes: int = Field(
        default=8,
        ge=1,
        description="Max turns (root included) one root turn may spawn, "
        "counted per tree rather than per node so it is enforceable atomically.",
    )
    tree_budget_signal_enabled: bool = Field(
        default=True,
        description="Prepend a one-line <budget_status> block to every turn's "
        "message, and the wrap-up checkpoint once the tree crosses "
        "``tree_wrapup_threshold``. Off, or on a turn with no tree envelope, "
        "the prompt is byte-identical to what it was before.",
    )
    tree_wrapup_threshold: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Share of a tree's ceiling at which the wrap-up checkpoint "
        "is injected, once per tree. Below 1.0 on purpose: the instruction is "
        "only useful while there is still budget to act on it.",
    )
    claude_agent_context_window: int = Field(
        default=200_000,
        ge=100_000,
        le=1_000_000,
        validation_alias=AliasChoices("CHAT_CLAUDE_AGENT_CONTEXT_WINDOW"),
        description="Context window the SDK subprocess is held to, in tokens "
        "(sets ``CLAUDE_CODE_AUTO_COMPACT_WINDOW``; see ``sdk/env.py``). "
        "Moonshot routes use the lower of this and the SKU's catalog window; "
        "Anthropic routes take it as given.",
    )
    claude_agent_autocompact_pct_override: int = Field(
        default=50,
        ge=0,
        le=100,
        description="Auto-compaction trigger threshold as a percentage of the "
        "CLI's perceived window (sets ``CLAUDE_AUTOCOMPACT_PCT_OVERRIDE`` on the "
        "SDK subprocess). The CLI caps at its default (~93% of window); values "
        "above that have no effect. 50 (= 100K of a 200K window) keeps Anthropic "
        "context creation costs down. Set to 0 to omit the env var entirely "
        "and let the CLI use its default ~93% threshold — useful when the "
        "post-compaction floor (system prompt + tool defs ≈ 65-110K) is close "
        "to the trigger and a more aggressive value causes back-to-back "
        "compaction cascades. Skipped unconditionally for Moonshot routes.",
    )
    claude_agent_max_thinking_tokens: int = Field(
        default=8192,
        ge=0,
        le=128000,
        description="Maximum thinking/reasoning tokens per LLM call. Applies "
        "to both the Claude Agent SDK path (as ``max_thinking_tokens``) and "
        "the baseline path (as ``extra_body.reasoning.max_tokens`` on "
        "OpenRouter Anthropic routes, and as ``extra_body.thinking.budget_tokens`` "
        "on direct-Anthropic OpenAI-compat routes — the OAI-compat schema has "
        "no ``effort`` equivalent so this remains the only knob there). "
        "Extended thinking on Opus can generate 50k+ tokens at $75/M — capping "
        "this is the single biggest cost lever. 8192 is sufficient for most "
        "tasks; increase for complex reasoning. Set to 0 to disable extended "
        "thinking on both paths (kill switch): baseline skips the ``reasoning`` "
        "extra_body; SDK omits the ``max_thinking_tokens`` kwarg so the CLI "
        "falls back to model default (which, without the flag, leaves "
        "extended thinking off). On the SDK path with Claude 4.7+, prefer "
        "``claude_agent_thinking_effort`` for adaptive control — the SDK "
        "ignores ``max_thinking_tokens`` for those models.",
    )
    stream_replay_count: int = Field(
        default=200,
        ge=1,
        le=10000,
        description="Redis stream entries read per replay batch on SSE reconnect.",
    )
    claude_agent_thinking_effort: Literal["low", "medium", "high", "max"] | None = (
        # TODO: add xhigh when SDK support catches up
        Field(
            default=None,
            description="Thinking effort level: 'low', 'medium', 'high', 'max', or None. "
            "Applies to models that emit a reasoning channel — Sonnet, Opus, "
            "and Mythos (adaptive thinking) and Kimi K2.6 "
            "(OpenRouter ``reasoning`` extension lit up by #12871). "
            "Check https://platform.claude.com/docs/en/build-with-claude/adaptive-thinking "  # noqa
            "for model compatibility and guidance. "
            "None = let the model decide. Override via CHAT_CLAUDE_AGENT_THINKING_EFFORT.",
        )
    )
    claude_agent_max_transient_retries: int = Field(
        default=3,
        ge=0,
        le=10,
        description="Maximum number of retries for transient API errors "
        "(429, 5xx, ECONNRESET) before surfacing the error to the user.",
    )
    claude_agent_cross_user_prompt_cache: bool = Field(
        default=False,
        description="Include the Claude Code default prompt as a cacheable prefix "
        "shared across all users, with our custom prompt appended after it. "
        "Dynamic sections (working dir, git status, auto-memory) are excluded "
        "from the prefix. Set to True to opt in. When False, our system prompt "
        "is passed as a raw string and replaces the Claude Code default prompt.",
    )
    baseline_prompt_cache_ttl: str = Field(
        default="1h",
        description="TTL for the ephemeral prompt-cache markers on the baseline "
        "OpenRouter path. Anthropic supports only `5m` (default, 1.25x input "
        "price for the write) or `1h` (2x input price for the write). 1h is "
        "strictly cheaper overall when the static prefix gets >7 reads per "
        "write-window; since the system prompt + tools array is identical "
        "across all users in our workspace, 1h is the default so cross-user "
        "reads amortise the higher write cost. Anthropic has no longer "
        "(24h, permanent) TTL option — see "
        "https://platform.claude.com/docs/en/build-with-claude/prompt-caching.",
    )
    sdk_include_partial_messages: bool = Field(
        default=True,
        description="Stream SDK responses token-by-token instead of in "
        "one lump at the end.  Set to False if the SDK path starts "
        "double-writing text or dropping the tail of long messages.",
    )
    sdk_reconcile_openrouter_cost: bool = Field(
        default=True,
        description="Query OpenRouter's ``/api/v1/generation?id=`` after each "
        "SDK turn and record the authoritative ``total_cost`` instead of the "
        "Claude Agent SDK CLI's estimate.  Covers every OpenRouter-routed "
        "SDK turn regardless of vendor — the CLI's static Anthropic pricing "
        "table is accurate for Anthropic models (Sonnet/Opus via OpenRouter "
        "bill at Anthropic's own rates, penny-for-penny), but the reconcile "
        "catches any future rate change the CLI hasn't picked up and makes "
        "non-Anthropic cost (Kimi et al) correct — real billed amount, "
        "matching the baseline path's ``usage.cost`` read since #12864.  "
        "Kill-switch for emergencies: set ``CHAT_SDK_RECONCILE_OPENROUTER_COST"
        "=false`` to fall back to the CLI's ``total_cost_usd`` reported "
        "synchronously (accurate-for-Anthropic / over-billed-for-Kimi).  "
        "Tradeoff: 0.5-2s window between turn end and cost write; rate-limit "
        "counter briefly unaware, back-to-back turns in that window see "
        "stale state.  The alternative (writing an estimate sync then a "
        "correction delta) would double-count the rate limit.",
    )
    claude_agent_cli_path: str | None = Field(
        default=None,
        description="Optional explicit path to a Claude Code CLI binary. "
        "When set, the SDK uses this binary instead of the version bundled "
        "with the installed `claude-agent-sdk` package — letting us pin "
        "the Python SDK and the CLI independently. Critical for keeping "
        "OpenRouter compatibility while still picking up newer SDK API "
        "features (the bundled CLI version in 0.1.46+ is broken against "
        "OpenRouter — see PR #12294 and "
        "anthropics/claude-agent-sdk-python#789). Falls back to the "
        "bundled binary when unset. Reads from `CHAT_CLAUDE_AGENT_CLI_PATH` "
        "or the unprefixed `CLAUDE_AGENT_CLI_PATH` environment variable "
        "(same pattern as `api_key` / `base_url`).",
    )
    use_openrouter: bool = Field(
        default=True,
        description="Route copilot LLM calls through the OpenRouter proxy. "
        "Default is ``True`` so all turns (main + aux: title, simulation, "
        "future builder helpers) flow through OpenRouter for unified "
        "observability and cost broadcasting.  Set ``CHAT_USE_OPENROUTER=false`` "
        "(with ``CHAT_DIRECT_ANTHROPIC_API_KEY`` or ``ANTHROPIC_API_KEY``) to "
        "route the main path direct to api.anthropic.com.  The actual decision "
        "also requires the credentials to be valid — use the ``openrouter_active`` "
        "property for the final answer.",
    )
    openrouter_provider_order: Annotated[list[str], NoDecode] = Field(
        default_factory=list,
        description="Ordered allowed providers for Claude-only OpenRouter SDK sessions. "
        "Empty preserves default routing; a nonempty list forbids outside fallbacks.",
    )
    use_claude_code_subscription: bool = Field(
        default=False,
        description="For personal/dev use: use Claude Code CLI subscription auth instead of API keys. Requires `claude login` on the host. Only works with SDK mode.",
    )
    local_request_timeout_s: float = Field(
        default=1800.0,
        ge=60.0,
        description="HTTP request timeout (seconds) for the OpenAI-compatible "
        "client when ``use_local`` is True. The OpenAI Python client defaults "
        "to 600 s — tighter than what an 8 B model running on a CPU-only host "
        "needs for a single Otto turn (system prompt ≈ 8 k tokens; the "
        "tool-call loop multiplies that across iterations). Set to the longest "
        "single-call wait an operator is willing to tolerate before bailing. "
        "30 minutes accommodates CPU-only setups; drop it to ≤120 s if you "
        "have a GPU and want fast-fail on hangs. Ignored under cloud "
        "transports — those keep the OpenAI client default.",
    )
    use_local: bool = Field(
        default=False,
        description="Route chat through a self-hosted, OpenAI-compatible LLM "
        "endpoint (typically Ollama at ``http://host:11434/v1``). When True: "
        "(a) ``effective_transport`` is ``'local'`` regardless of OpenRouter "
        "or subscription credentials; (b) ``thinking_available`` is False — "
        "the Claude Agent SDK CLI speaks Anthropic's wire protocol and cannot "
        "route to Ollama, so requests with ``mode='extended_thinking'`` are "
        "downgraded to ``'fast'`` with a logged warning; (c) the "
        "``CHAT_*_MODEL`` fields should be set to bare names served by the "
        "local backend (e.g. ``llama3.2:3b``) — OpenRouter-style "
        "``provider/model`` slugs are passed through verbatim and will not "
        "resolve. ``CHAT_BASE_URL`` and ``CHAT_API_KEY`` must still be set "
        "(api_key can be any non-empty string for Ollama). Override via "
        "``CHAT_USE_LOCAL``.",
    )
    test_mode: bool = Field(
        default=False,
        description="Use dummy service instead of real LLM calls. "
        "Send __test_transient_error__, __test_fatal_error__, or "
        "__test_slow_response__ to trigger specific scenarios.",
    )
    load_test_email_domain: str = Field(
        default="",
        description="Email domain of the accounts a load test sends chat turns "
        "from. An account named loadtest-dummy-…@<domain> runs its turns on the "
        "dummy engine, and loadtest-scripted-…@<domain> on the SDK engine "
        "against load_test_model_url; every other account keeps its usual "
        "engine and model (backend/copilot/load_test.py). Empty, the default, "
        "routes no account and looks nothing up.",
    )
    load_test_model_url: str = Field(
        default="",
        description="Base URL, ending in /v1, of the scripted model that plays "
        "the provider for loadtest-scripted accounts (autogpt_platform/"
        "scripted_model). Their CLI gets it without /v1 as ANTHROPIC_BASE_URL, "
        "with a placeholder token rather than the deployment's key. Unset, "
        "their turns fail rather than reach a real model.",
    )

    # E2B Sandbox Configuration
    use_e2b_sandbox: bool = Field(
        default=True,
        description="Use E2B cloud sandboxes for persistent bash/python execution. "
        "When enabled, bash_exec routes commands to E2B and SDK file tools "
        "operate directly on the sandbox via E2B's filesystem API.",
    )
    e2b_api_key: str | None = Field(
        default=None,
        description="E2B API key. Falls back to E2B_API_KEY environment variable.",
    )
    e2b_sandbox_template: str = Field(
        default="agpt-desktop-1x2-a8372fd1",
        description="E2B sandbox template for copilot sessions. The default is our "
        "own image (E2B's desktop image at 1 vCPU / 2 GiB, ~$0.08/h running, "
        "no display started), built on the team automatically the first time "
        "it is needed; see backend.util.e2b_template. Any other value is used "
        "as-is and must already exist on the team, and it must carry what the "
        "desktop needs (Xvfb, XFCE, x11vnc and noVNC, as E2B's desktop image "
        "does): the screen is turned on inside this same box, so a plain "
        "image such as 'base' makes every start_desktop fail.",
    )
    e2b_sandbox_timeout: int = Field(
        default=420,  # 7 min safety net — allows headroom for compaction retries
        description="E2B sandbox running-time timeout (seconds). "
        "E2B timeout is wall-clock (not idle). Explicit per-turn pause is the primary "
        "mechanism; this is the safety net.",
    )
    e2b_sandbox_on_timeout: Literal["kill", "pause"] = Field(
        default="pause",
        description="E2B lifecycle action on timeout: 'pause' (default, free) or 'kill'.",
    )
    e2b_desktop_usd_per_hour: float = Field(
        default=0.08,
        ge=0,
        allow_inf_nan=False,
        description="What a box's running time costs, charged to the user's usage "
        "allowance when they open its desktop from the Computer tab or side panel. "
        "The default is E2B's price for the default template; 0 charges nothing.",
    )

    # --- Local PC executor ---
    local_pc_executor_oauth_client_id: str = Field(
        default="autogpt-local-executor",
        min_length=1,
        description="Only OAuth access tokens issued to this client may bind a local executor.",
    )
    local_llm_policy: Literal["never", "prefer_for_fast", "always"] = Field(
        default="never",
        description=(
            "When the local PC shim advertises local_llm + a non-empty "
            "local_llm_models list AND the LD flag LOCAL_LLM_ROUTING is on "
            "for the user, this field sets routing aggression: 'never' "
            "disables, 'prefer_for_fast' routes fast-mode only, 'always' "
            "routes any mode that has a tier-matched model. See "
            "autogpt-local-executor/docs/LOCAL_LLM.md."
        ),
    )

    @property
    def openrouter_active(self) -> bool:
        """True when OpenRouter config is shape-valid (flag + credentials).

        Indicates whether OpenRouter settings are present and usable —
        ``use_openrouter`` set, plus ``api_key`` + a valid ``base_url``,
        mirroring the fallback logic in ``build_sdk_env``.

        Note: this is a **config-shape check only**.  Runtime SDK routing
        is governed by ``effective_transport`` — subscription mode
        bypasses OpenRouter entirely even when these fields are set, so
        callers asking "will the SDK actually route through OpenRouter
        for this turn?" should use ``effective_transport`` instead.
        """
        if not self.use_openrouter:
            return False
        base = (self.base_url or "").rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        return bool(self.api_key and base and base.startswith("http"))

    @property
    def effective_transport(self) -> TransportName:
        """The transport the chat path actually uses for this turn.

        Detection order:

        1. ``local`` — ``use_local`` is True. Wins over every other mode
           because operators opting into ``CHAT_USE_LOCAL`` have explicitly
           chosen self-hosted; we don't silently route to OpenRouter just
           because credentials happen to be in the env.
        2. ``subscription`` — ``use_claude_code_subscription`` is True;
           the CLI uses OAuth from the keychain or ``CLAUDE_CODE_OAUTH_TOKEN``
           and ignores ``CHAT_BASE_URL`` / ``CHAT_API_KEY`` entirely
           (``build_sdk_env`` mode 1).
        3. ``openrouter`` — ``openrouter_active`` (use_openrouter +
           api_key + a valid base_url).
        4. ``direct_anthropic`` — fallback (CLI talks to api.anthropic.com
           with ``ANTHROPIC_API_KEY`` from the parent env).

        For per-transport *behaviour* (vendor constraints, SDK availability,
        api_key fallback chain, …) read ``self.transport`` instead of
        branching on this string at every call site.
        """
        if self.use_local:
            return "local"
        if self.use_claude_code_subscription:
            return "subscription"
        if self.openrouter_active:
            return "openrouter"
        return "direct_anthropic"

    @property
    def transport(self) -> TransportProfile:
        """The active transport's behaviour descriptor.

        Single source of truth for "what does this transport allow / require"
        — replaces the scattered ``if config.use_X`` checks that used to
        live in the validators, the SDK env builder, the request-path mode
        resolver, and the api_key fallback. See ``TransportProfile`` and
        ``_TRANSPORT_PROFILES``.
        """
        return _TRANSPORT_PROFILES[self.effective_transport]

    @property
    def thinking_available(self) -> bool:
        """Backwards-compatible alias for ``self.transport.supports_sdk``.

        Existing call sites in ``executor.processor`` consume this as a
        named kwarg; keeping the property avoids a churning rename across
        the request path.
        """
        return self.transport.supports_sdk

    @property
    def baseline_provider(self) -> Literal["local", "openrouter", "anthropic"]:
        """Endpoint + wire dialect the baseline OpenAI-compat client speaks.

        The single source of truth that ``main_client_credentials`` (which
        picks the endpoint) and the baseline request-shaping / cost path
        (wire format + cost attribution) both read, so the dialect can never
        disagree with the endpoint the client actually dialed.  Resolved
        ``local → openrouter_active → anthropic`` — the same ladder as
        ``main_client_credentials``.

        Deliberately *not* ``effective_transport`` / ``transport.name``: in
        subscription mode the CLI authenticates via OAuth, which can't drive
        an OpenAI-compat client, so the baseline falls back to
        OR-if-available-else-direct.  Keying the dialect on
        ``transport.name == "openrouter"`` (which is ``"subscription"`` here)
        while ``main_client_credentials`` still routes to OpenRouter (gated on
        ``openrouter_active``) would send direct-Anthropic shape to an
        OpenRouter endpoint.  ``local`` is checked first because its default
        ``api_key`` of ``ollama`` also satisfies the shape-only
        ``openrouter_active``.
        """
        if self.transport.name == "local":
            return "local"
        if self.openrouter_active:
            return "openrouter"
        return "anthropic"

    @property
    def main_client_credentials(self) -> tuple[str | None, str | None]:
        """``(api_key, base_url)`` for the main OpenAI-compatible client.

        Gated on ``openrouter_active`` (use_openrouter + valid creds), not
        the raw flag, so the baseline path matches the SDK's
        ``effective_transport`` behaviour: when ``CHAT_USE_OPENROUTER=true``
        but the OR creds aren't actually present, both paths fall back to
        direct Anthropic instead of attempting OR with no key.

        - **OpenRouter active**: returns ``(api_key, base_url)`` — the
          existing OR creds.
        - **Local transport**: returns ``(api_key, base_url)`` — the
          operator-supplied self-hosted endpoint creds; bypasses the
          OpenRouter / Anthropic fallback that doesn't apply here.
        - **Otherwise** (direct mode or OR misconfigured): returns
          ``(direct_anthropic_api_key, ANTHROPIC_OPENAI_COMPAT_BASE_URL)``
          so the baseline OpenAI-compat client talks straight to
          api.anthropic.com.
        """
        if self.baseline_provider in ("local", "openrouter"):
            return self.api_key, self.base_url
        return self.direct_anthropic_api_key, ANTHROPIC_OPENAI_COMPAT_BASE_URL

    @property
    def aux_client_credentials(self) -> tuple[str | None, str | None]:
        """``(api_key, base_url)`` for the auxiliary client.

        Auxiliary calls (title generation, builder helpers) use this
        client.  Defaults to OpenRouter; can be split from the main
        client via ``CHAT_AUX_API_KEY`` / ``CHAT_AUX_BASE_URL`` so
        flipping main to direct-Anthropic does not break non-Anthropic
        aux models like ``openai/gpt-4o-mini``.

        Resolution order:

        1. **Both aux env vars unset** — fall back to
           ``main_client_credentials``.  In a single-key direct-Anthropic
           deployment this routes aux through Anthropic (the title model
           must be Anthropic too — boot validator catches mismatches);
           in a single-key OpenRouter deployment it routes through OR
           with the existing OR key; in a single-key local deployment
           it routes aux through the same self-hosted endpoint.
        2. **At least one aux env var set** — use the resolved aux
           values, falling back to the raw ``api_key`` / ``base_url``
           for whichever wasn't set.  This is the explicit-split flow.

        Step 1 matters for the direct-Anthropic case where the raw
        ``api_key`` is None and ``base_url`` defaults to OpenRouter:
        without this, aux would silently get
        ``(None, https://openrouter.ai/api/v1)`` and 401 every call.
        """
        if self.aux_api_key is None and self.aux_base_url is None:
            return self.main_client_credentials
        api_key = self.aux_api_key or self.api_key
        base_url = self.aux_base_url or self.base_url
        return api_key, base_url

    @property
    def aux_uses_openrouter(self) -> bool:
        """True when the aux client is pointed at OpenRouter.

        Used to gate OR-specific request fields (extra_body keys like
        ``usage.include`` and PostHog tracing) at the call site.
        """
        _, base_url = self.aux_client_credentials
        return _host_matches(base_url, "openrouter.ai")

    @property
    def aux_provider_label(self) -> str:
        """Cost-log ``provider`` label tracking the aux client's actual
        transport.

        Four buckets:

        - ``"ollama"`` (or whatever the local transport's
          ``cost_log_provider`` is) — local transport. Aux falls back to
          main creds under local, so the host-match heuristics below
          would otherwise mis-label the Ollama URL as ``"openai"`` and
          split the admin dashboard's per-provider rollup between
          ``"openai"`` (titles) and ``"ollama"`` (turns) for the same
          deployment.
        - ``"open_router"`` — base URL points at OpenRouter.
        - ``"anthropic"`` — base URL points at api.anthropic.com.  A
          single-key direct-Anthropic deployment falls into this case
          when ``aux_*`` is unset, because ``aux_client_credentials``
          inherits from the (Anthropic-pointed) main creds.
        - ``"openai"`` — anything else (custom OAI-compat endpoint,
          plain api.openai.com, ...).
        """
        if self.transport.name == "local":
            return self.transport.cost_log_provider
        _, base_url = self.aux_client_credentials
        if not base_url:
            return "openai"
        if _host_matches(base_url, "openrouter.ai"):
            return "open_router"
        if _host_matches(base_url, "anthropic.com"):
            return "anthropic"
        return "openai"

    @property
    def e2b_active(self) -> bool:
        """True when E2B is enabled and the API key is present.

        Single source of truth for "should we use E2B right now?".
        Prefer this over combining ``use_e2b_sandbox`` and ``e2b_api_key``
        separately at call sites.
        """
        return self.use_e2b_sandbox and bool(self.e2b_api_key)

    @property
    def active_e2b_api_key(self) -> str | None:
        """Return the E2B API key when E2B is enabled and configured, else None.

        Combines the ``use_e2b_sandbox`` flag check and key presence into one.
        Use in callers::

            if api_key := config.active_e2b_api_key:
                # E2B is active; api_key is narrowed to str
        """
        return self.e2b_api_key if self.e2b_active else None

    @field_validator("e2b_api_key", mode="before")
    @classmethod
    def get_e2b_api_key(cls, v):
        """Get E2B API key from environment if not provided."""
        if not v:
            v = os.getenv("CHAT_E2B_API_KEY") or os.getenv("E2B_API_KEY")
        return v

    @field_validator("api_key", mode="before")
    @classmethod
    def get_api_key(cls, v):
        """Pick up ``CHAT_API_KEY`` from env if the field is unset.

        The transport-specific cross-key fallback (e.g. ``OPEN_ROUTER_API_KEY``,
        ``OPENAI_API_KEY``) runs in the model_validator so it can consult
        the resolved transport via ``self.transport.api_key_fallback_envs``
        — see ``_apply_transport_api_key_fallback``. Note: ``ANTHROPIC_API_KEY``
        is intentionally *never* in any fallback chain, because the SDK CLI
        reads it directly from the parent env — pairing it with an OpenRouter
        base_url at the chat layer would cause auth failures.
        """
        if not v:
            v = os.getenv("CHAT_API_KEY")
        return v

    @field_validator("base_url", mode="before")
    @classmethod
    def get_base_url(cls, v):
        """Get base URL from environment if not provided."""
        if not v:
            # Check for OpenRouter or custom base URL
            v = os.getenv("CHAT_BASE_URL")
            if not v:
                v = os.getenv("OPENROUTER_BASE_URL")
            if not v:
                v = os.getenv("OPENAI_BASE_URL")
            if not v:
                v = OPENROUTER_BASE_URL
        return v

    @field_validator("aux_api_key", mode="before")
    @classmethod
    def get_aux_api_key(cls, v):
        """Auxiliary API key — explicit ``CHAT_AUX_API_KEY`` only.

        Deliberately does NOT fall back to ``OPEN_ROUTER_API_KEY`` like
        ``api_key`` does.  An explicit aux key signals "I'm splitting
        the aux client from main"; an env-pulled OR key would silently
        force aux to OR even in direct-Anthropic deployments where a
        leftover ``OPEN_ROUTER_API_KEY`` happens to be in the env —
        producing OR-key-with-Anthropic-URL 401s on every title call.

        When unset, ``aux_client_credentials`` inherits
        ``main_client_credentials`` (which itself reads
        ``OPEN_ROUTER_API_KEY`` for OR mode), so single-key
        deployments keep working unchanged.
        """
        if not v:
            v = os.getenv("CHAT_AUX_API_KEY")
        return v

    @field_validator("aux_base_url", mode="before")
    @classmethod
    def get_aux_base_url(cls, v):
        """Auxiliary base URL — defaults to OpenRouter."""
        if not v:
            v = os.getenv("CHAT_AUX_BASE_URL")
        return v

    @field_validator("direct_anthropic_api_key", mode="before")
    @classmethod
    def get_direct_anthropic_api_key(cls, v):
        """Anthropic API key for direct mode.

        Reads ``CHAT_DIRECT_ANTHROPIC_API_KEY`` first (Pydantic prefix),
        then plain ``ANTHROPIC_API_KEY`` so the same env var the SDK CLI
        already consumes also drives the baseline OpenAI-compat client.
        """
        if not v:
            v = os.getenv("CHAT_DIRECT_ANTHROPIC_API_KEY") or os.getenv(
                "ANTHROPIC_API_KEY"
            )
        return v

    @field_validator("openrouter_provider_order", mode="before")
    @classmethod
    def split_openrouter_provider_order(cls, v):
        """Read a comma-separated provider list or a JSON array."""
        if isinstance(v, str):
            v = v.strip()
            if not v:
                return []
            try:
                parsed = json.loads(v)
            except json.JSONDecodeError:
                if v.startswith(("[", "{")):
                    raise
                return [name.strip().strip("\"'") for name in v.split(",")]
            return [parsed] if isinstance(parsed, str) else parsed
        return v

    @field_validator("openrouter_provider_order")
    @classmethod
    def validate_openrouter_provider_order(cls, v: list[str]) -> list[str]:
        names = [name.strip() for name in v]
        if any(not name for name in names):
            raise ValueError("Provider entries must not be blank")
        return names

    @field_validator("claude_agent_cli_path", mode="before")
    @classmethod
    def get_claude_agent_cli_path(cls, v):
        """Resolve the Claude Code CLI override path from environment.

        Accepts either the Pydantic-prefixed ``CHAT_CLAUDE_AGENT_CLI_PATH``
        or the unprefixed ``CLAUDE_AGENT_CLI_PATH`` (matching the same
        fallback pattern used by ``api_key`` / ``base_url``). Keeping the
        unprefixed form working is important because the field is
        primarily an operator escape hatch set via container/host env,
        and the unprefixed name is what the PR description, the field
        docstrings, and the reproduction test in
        ``cli_openrouter_compat_test.py`` refer to.
        """
        if not v:
            v = os.getenv("CHAT_CLAUDE_AGENT_CLI_PATH")
            if not v:
                v = os.getenv("CLAUDE_AGENT_CLI_PATH")
        if v:
            if not os.path.exists(v):
                raise ValueError(
                    f"claude_agent_cli_path '{v}' does not exist. "
                    "Check the path or unset CLAUDE_AGENT_CLI_PATH to use "
                    "the bundled CLI."
                )
            if not os.path.isfile(v):
                raise ValueError(f"claude_agent_cli_path '{v}' is not a regular file.")
            if not os.access(v, os.X_OK):
                raise ValueError(
                    f"claude_agent_cli_path '{v}' exists but is not executable. "
                    "Check file permissions."
                )
        return v

    @model_validator(mode="after")
    def _validate_local_transport_requirements(self) -> "ChatConfig":
        """Fail fast at config load when ``use_local`` lacks an explicit
        endpoint or auth token.

        Without this guard, ``CHAT_USE_LOCAL=true`` silently inherits the
        ``OPENROUTER_BASE_URL`` default from the ``base_url`` field
        validator and Otto routes local-intended traffic at
        OpenRouter — usually with the operator's `OPENAI_API_KEY` as the
        bearer (since the api_key fallback chain ran in OpenRouter's
        order before the model_validator phase). The user gets an opaque
        401 on the first turn instead of a clear "you turned on local
        but didn't tell me where" error at boot.

        Runs before ``_apply_transport_api_key_fallback`` (model_validators
        execute in definition order under pydantic 2) so we see
        ``api_key`` exactly as the operator set it (or didn't), not after
        a fallback has masked the omission.
        """
        if self.transport.name != "local":
            return self
        if not self.base_url or self.base_url.rstrip("/") == OPENROUTER_BASE_URL.rstrip(
            "/"
        ):
            raise ValueError(
                "CHAT_USE_LOCAL=true requires an explicit CHAT_BASE_URL "
                "(an OpenAI-compatible /v1 endpoint, e.g. "
                "http://host.docker.internal:11434/v1 for Ollama). "
                "The OpenRouter default isn't valid here — see "
                "docs/platform/copilot-local-llm.md."
            )
        if not self.api_key:
            raise ValueError(
                "CHAT_USE_LOCAL=true requires an explicit CHAT_API_KEY. "
                "Ollama doesn't validate it — any non-empty placeholder "
                "(e.g. 'ollama') is fine. See "
                "docs/platform/copilot-local-llm.md."
            )
        return self

    @model_validator(mode="after")
    def _apply_transport_api_key_fallback(self) -> "ChatConfig":
        """Fill ``api_key`` from the active transport's env fallback chain.

        Field validators see env vars before the model exists, so the
        per-transport policy ("openrouter falls back to OPEN_ROUTER_API_KEY,
        local does not fall back at all") cannot live in
        ``get_api_key``. Running it here keeps a single source of truth
        — ``self.transport.api_key_fallback_envs`` — and prevents the
        biggest local-transport footgun: a stray ``OPENAI_API_KEY`` set
        for graphiti / embedders silently overriding ``CHAT_API_KEY=ollama``.
        """
        if self.api_key:
            return self
        for env_name in self.transport.api_key_fallback_envs:
            if v := os.getenv(env_name):
                # Pydantic doesn't re-trigger field validators on object_setattr
                # — that's fine, we already have the value we want.
                object.__setattr__(self, "api_key", v)
                break
        return self

    @model_validator(mode="after")
    def _apply_local_aux_models(self) -> "ChatConfig":
        """Inherit ``fast_standard_model`` for the auxiliary model fields
        when the transport asks for it.

        The cloud defaults are ``openai/gpt-4o-mini`` / ``google/gemini-...``
        / ``anthropic/claude-opus-5-6`` — fine on OpenRouter, instant 404
        on a local backend (no provider slugs there). Operators on the
        local transport otherwise have to repeat the same Ollama slug
        across half a dozen ``CHAT_*_MODEL`` envs. Only fires when the
        field is still at the cloud default — explicit overrides win.

        Covers ``title_model`` + ``simulation_model`` (aux call sites),
        ``onboarding_interview_model`` (the interview's own route)
        AND ``fast_advanced_model`` (the "advanced" baseline tier);
        without the advanced derivation, a user clicking the advanced
        toggle in the UI sends ``anthropic/claude-opus-5-6`` to Ollama
        and gets a model-not-found 404. The boot-time vendor validator
        is skipped under local transport so this misconfig wouldn't
        surface until the first advanced-tier turn.

        Overrides fire when the field still carries the cloud default
        OR carries a known cloud-vendor prefix (``openai/``,
        ``anthropic/``, ``google/``, ``meta-llama/``, ``mistralai/``,
        ``deepseek/``, ``qwen/``, ``x-ai/``, ``cohere/``). The
        cloud-vendor check catches operators who pinned a non-default
        cloud slug (e.g. ``CHAT_FAST_ADVANCED_MODEL=anthropic/claude-opus-4.6``)
        before switching to local — without it, the request-time 404
        would only surface on first use and
        ``_validate_sdk_model_vendor_compatibility`` is explicitly
        skipped under ``use_local=True`` so nothing catches it at boot.

        Custom registry paths (``myregistry.io/llama3.1``,
        ``huggingface.co/microsoft/phi-3``) are NOT touched — those are
        legitimate Ollama / OAI-compat model references. Bare slugs
        without a slash (``llama3.1:8b-instruct-q4_K_M``) are also
        treated as deliberate local-side overrides and left alone.

        For any slash-containing slug that does NOT match a known cloud
        vendor, we log a single startup WARNING so an operator who
        intentionally chose a non-default path sees a clear breadcrumb
        if the model later 404s at request time, rather than scratching
        their head about config-load behavior.
        """
        if not self.transport.inherit_fast_model_for_aux:
            return self

        for field_name, default in (
            ("title_model", _DEFAULT_TITLE_MODEL),
            ("simulation_model", _DEFAULT_SIMULATION_MODEL),
            ("fast_advanced_model", _DEFAULT_FAST_ADVANCED_MODEL),
            ("onboarding_interview_model", _DEFAULT_ONBOARDING_INTERVIEW_MODEL),
        ):
            current = getattr(self, field_name)
            if current == default or is_cloud_vendor_slug(current):
                object.__setattr__(self, field_name, self.fast_standard_model)
            elif "/" in current:
                logger.warning(
                    "Local transport: %s=%r contains '/' but no known cloud "
                    "vendor prefix; passing through unchanged. If Ollama "
                    "404s on this slug, override CHAT_%s_MODEL with a bare "
                    "Ollama tag (e.g. %s).",
                    field_name,
                    current,
                    field_name.upper().replace("_MODEL", ""),
                    self.fast_standard_model,
                )
        return self

    @model_validator(mode="after")
    def _validate_sdk_model_vendor_compatibility(self) -> "ChatConfig":
        """Fail at config load when an SDK model slug is incompatible with
        the operator's *explicit* opt-out from OpenRouter.

        The SDK path's ``_normalize_model_name`` raises ``ValueError`` when
        a non-Anthropic vendor slug (e.g. ``moonshotai/kimi-k2.6``) is paired
        with direct-Anthropic mode — but that fires inside the request loop,
        so a misconfigured deployment would surface a 500 to every user
        instead of failing visibly at boot. Catching it at config load
        makes the misconfig obvious.

        Gated on **explicit operator intent flags**, NOT on the resolved
        ``effective_transport``. The credential-missing case (default
        ``use_openrouter=True`` but no ``api_key`` in env) makes
        ``effective_transport`` fall through to ``direct_anthropic`` —
        which would falsely trip a vendor-constraint check on configs
        that are merely "not yet wired up". Build environments and
        OpenAPI-schema export jobs construct ``ChatConfig()`` without any
        OpenRouter credentials in the env; that's not a misconfiguration,
        it's "config loads ok, but no SDK turn will succeed until creds
        are wired". The runtime guard in ``_normalize_model_name`` still
        catches the credential-missing path on the first SDK turn.

        Skipped when:
        - ``use_local=True`` — SDK never invoked under local transport.
        - ``use_claude_code_subscription=True`` — subscription resolves
          the static config to ``None`` (CLI default) and bypasses
          ``_normalize_model_name``. An LD-served override under
          subscription does flow through; the runtime guard handles it.
        - ``use_openrouter=True`` — operator hasn't opted out; the
          credential-missing case is OK at boot.

        Empty fallback strings are also skipped (no fallback configured).

        Covers every model field that flows through
        ``normalize_model_for_transport``: SDK tiers
        (``thinking_standard_model``, ``thinking_advanced_model``),
        baseline tiers (``fast_standard_model``,
        ``fast_advanced_model``), the SDK fallback
        (``claude_agent_fallback_model`` via ``_resolve_fallback_model``),
        and the onboarding interview's floor (``onboarding_interview_model``).
        """
        if self.use_local:
            return self
        if self.use_claude_code_subscription:
            return self
        if self.use_openrouter:
            return self
        # Explicit direct-Anthropic mode — read the constraint from the
        # profile so the value is single-sourced (still ``"anthropic"``).
        constraint = _TRANSPORT_PROFILES["direct_anthropic"].sdk_model_vendor_constraint
        if constraint is None:
            return self
        for field_name in (
            "thinking_standard_model",
            "thinking_advanced_model",
            "fast_standard_model",
            "fast_advanced_model",
            "claude_agent_fallback_model",
            "onboarding_interview_model",
        ):
            value: str = getattr(self, field_name)
            if not value:
                continue
            if "/" in value:
                if value.split("/", 1)[0] != constraint:
                    raise ValueError(
                        f"Direct-Anthropic mode (use_openrouter=False) "
                        f"requires a {constraint}/* model for {field_name}, "
                        f"got {value!r}. Set CHAT_THINKING_STANDARD_MODEL / "
                        f"CHAT_THINKING_ADVANCED_MODEL / "
                        f"CHAT_FAST_STANDARD_MODEL / "
                        f"CHAT_FAST_ADVANCED_MODEL / "
                        f"CHAT_CLAUDE_AGENT_FALLBACK_MODEL / "
                        f"CHAT_ONBOARDING_INTERVIEW_MODEL to an "
                        f"``{constraint}/*`` or ``claude-*`` slug, or set "
                        f"CHAT_USE_OPENROUTER=true."
                    )
            elif not value.startswith("claude-"):
                # Bare slug must be ``claude-*`` to be valid for direct
                # Anthropic — bare ``gpt-4o-mini`` would otherwise pass
                # the ``"/" not in value`` short-circuit and fail at
                # request time (``normalize_model_for_transport`` raises).
                raise ValueError(
                    f"Direct-Anthropic mode (use_openrouter=False) "
                    f"requires an {constraint} model slug for {field_name}, "
                    f"got {value!r}. Use an ``{constraint}/*`` or "
                    f"``claude-*`` slug, or set CHAT_USE_OPENROUTER=true."
                )
        return self

    @model_validator(mode="after")
    def _validate_aux_client_for_direct_main(self) -> "ChatConfig":
        """Fail at boot when the resolved aux client + ``title_model``
        combination would 401 / 404 on every title call.

        The validator is **transport-driven**, not gated on the main
        ``use_openrouter`` flag.  Three observed traps:

        1. ``aux_base_url`` set with no resolvable api key — the aux
           client would route to that URL with no creds and 401 on
           every title call regardless of title model.  Catches the
           operator-typo case (set ``CHAT_AUX_BASE_URL`` but forgot
           ``CHAT_AUX_API_KEY``).
        2. Non-Anthropic ``title_model`` with the aux client landing
           on the Anthropic OpenAI-compat endpoint (``aux_base_url``
           explicitly set to api.anthropic.com, OR aux falls back to
           a direct-Anthropic main).  Anthropic 404s ``gpt-4o-mini``.
        3. Subscription mode (``use_claude_code_subscription=True``) +
           ``use_openrouter=False`` + neither aux creds nor
           ``direct_anthropic_api_key`` — the SDK CLI uses OAuth so
           direct creds are optional for it, but the **aux** client
           still runs the baseline OpenAI-compat path and inherits
           ``(None, api.anthropic.com)`` from main, 401-ing every call.

        Skipped when the resolved aux transport is OpenRouter — OR can
        serve any vendor prefix.  Also skipped under local transport —
        aux routes to the same self-hosted backend, never Anthropic.
        Also skipped on a fully-empty config (no main creds + no aux
        creds + no subscription) so build / OpenAPI-schema-export
        environments that construct ``ChatConfig()`` without env vars
        don't fail.
        """
        # Local transport routes aux through the same self-hosted
        # endpoint as main (Ollama, vLLM, …); the Anthropic-only title
        # constraint doesn't apply.  ``_apply_local_aux_models`` already
        # rewrote ``title_model`` to ``fast_standard_model`` (typically
        # a bare local slug like ``llama3.1:8b``) — the title check
        # below would otherwise reject every local config.
        if self.transport.name == "local":
            return self
        # Empty-config escape hatch: build / openapi-export / pytest-
        # collection environments construct ``ChatConfig()`` without any
        # creds.  In that shape ``main_client_credentials`` returns
        # ``(None, api.anthropic.com)`` (because ``openrouter_active``
        # requires a key) and aux inherits the same — so
        # ``aux_uses_openrouter`` is False even though the operator
        # never opted in to direct-Anthropic.  Skip the title-model
        # check when no creds are wired and aux/direct are untouched;
        # real-request credential errors still surface as 401s
        # downstream via the title-cost log path.
        if (
            not self.use_claude_code_subscription
            and not self.api_key
            and not self.aux_api_key
            and not self.direct_anthropic_api_key
            and not self.aux_base_url
        ):
            return self
        # An explicit ``aux_base_url`` without a resolvable key fails
        # fast regardless of which transport that URL points at — the
        # aux client would route to that URL with ``(None, aux_base_url)``
        # and 401 every call.  Catches the operator-typo case where
        # ``CHAT_AUX_BASE_URL`` is set but ``CHAT_AUX_API_KEY`` was
        # forgotten (and ``CHAT_API_KEY`` is also absent).
        if self.aux_base_url and not (self.aux_api_key or self.api_key):
            raise ValueError(
                "CHAT_AUX_BASE_URL is set but no CHAT_AUX_API_KEY (and "
                "no fallback CHAT_API_KEY) — the aux client would 401 "
                "every title call.  Either unset CHAT_AUX_BASE_URL to "
                "inherit the main client, or set CHAT_AUX_API_KEY."
            )
        # Fast-path: aux's resolved transport is OpenRouter — OR serves
        # any vendor prefix so the title-model check doesn't apply.
        if self.aux_uses_openrouter:
            return self
        # Subscription mode trap: SDK uses OAuth so direct creds are
        # optional for it, but the aux client still runs the baseline
        # OpenAI-compat path.  When use_openrouter=False AND no aux
        # creds AND no direct_anthropic_api_key, aux inherits
        # ``(None, api.anthropic.com)`` from main and 401s every title
        # call.  (Skipped when use_openrouter=True because that would
        # have hit the aux_uses_openrouter fast-path above.)
        if (
            self.use_claude_code_subscription
            and not self.use_openrouter
            and self.aux_api_key is None
            and self.aux_base_url is None
            and not self.direct_anthropic_api_key
        ):
            raise ValueError(
                "Subscription mode (CHAT_USE_CLAUDE_CODE_SUBSCRIPTION=true) "
                "with CHAT_USE_OPENROUTER=false and no CHAT_AUX_API_KEY: "
                "the aux client (title generation, builder helpers) would "
                "inherit (None, api.anthropic.com) and 401 every call. "
                "Set CHAT_AUX_API_KEY (recommended: route aux through "
                "OpenRouter via CHAT_AUX_API_KEY+CHAT_AUX_BASE_URL), or "
                "set CHAT_DIRECT_ANTHROPIC_API_KEY so aux can reach "
                "Anthropic directly with the title model on Claude."
            )
        # Only ``title_model`` is checked here.  ``simulation_model``
        # uses its own client acquisition path
        # (``backend.util.clients.get_openai_client(prefer_openrouter=True)``)
        # backed by the platform-level OR key — independent of
        # ``ChatConfig`` aux settings — so validating it here would
        # block valid configs that wire the simulator separately.
        title = self.title_model
        if not title:
            return self
        if "/" in title and title.split("/", 1)[0] == "anthropic":
            return self
        # Bare slug must start with ``claude-`` to be valid for direct
        # Anthropic — bare ``gpt-4o-mini`` would otherwise pass the
        # ``"/" not in title`` short-circuit and fail later at request
        # time.  Mirrors the runtime guard in
        # ``normalize_model_for_transport``.
        if "/" not in title and title.startswith("claude-"):
            return self
        raise ValueError(
            f"Aux client resolves to a non-OpenRouter transport but "
            f"title_model={title!r} is non-Anthropic — Anthropic's API "
            f"will 404 the request.  Either set CHAT_AUX_API_KEY + "
            f"CHAT_AUX_BASE_URL=https://openrouter.ai/api/v1 so title "
            f"generation routes through OpenRouter, or override "
            f"CHAT_TITLE_MODEL to an ``anthropic/`` or ``claude-`` slug."
        )

    # --- Voice mode TTS (see ``copilot/speech.py``) ---
    voice_tts_model: str = Field(
        default="gpt-4o-mini-tts",
        description="OpenAI speech model used for voice-mode replies.",
    )
    voice_tts_voice: str = Field(
        default="marin",
        description="Default OpenAI voice. Must be in ``speech.ALLOWED_VOICES``.",
    )
    voice_tts_instructions: str = Field(
        default=(
            "Speak like a colleague at the next desk: natural pace, warm and "
            "engaged, never flat. Move briskly through comma-separated lists — "
            "items get a light separation, not a pause each. No newsreader "
            "delivery and no slowing down for emphasis."
        ),
        description="Delivery instruction for a spoken reply. gpt-4o-mini-tts "
        "takes its pacing from this rather than from ``speed``.",
    )
    voice_tts_speed: float = Field(
        default=1.2,
        ge=0.25,
        le=4.0,
        description="Playback rate for synthesis. The instruction alone barely "
        "moves comma-heavy listings; this does (12.6s to 10.3s at 1.3).",
    )
    voice_tts_usd_per_1k_chars: float = Field(
        default=0.02,
        ge=0,
        # A negative or non-finite rate yields a cost the usage recorder
        # cannot write — and TTS has no token counts to fall back on, so
        # synthesis would keep running unmetered.
        allow_inf_nan=False,
        description="Metering rate for voice-mode TTS. gpt-4o-mini-tts bills "
        "per audio token, which the request does not report; ~$0.015/min of "
        "speech at ~750 chars/min is the estimate behind this default.",
    )

    # --- Task keeper (``copilot/tasks``; runs only with tasks on) ---
    task_keeper_jev_enabled: bool = Field(
        default=True,
        description="Level 2 of the task keeper: Jev's typed checks after each "
        "turn. Also off without ``TYPESAFE_API_KEY``.",
    )
    task_keeper_llm_enabled: bool = Field(
        default=True,
        description="Level 3 of the task keeper: a small model writes the "
        "result line (and, on its first turn, the title) of a task the saved "
        "facts or Jev closed, and settles a finish Jev was unsure of. It never "
        "words an open task. Off uses plain fallbacks.",
    )
    task_keeper_timeout_s: float = Field(
        default=20.0,
        gt=0,
        description="Hard limit on one keeper run after a turn; past it the "
        "run stops and the task keeps its last saved state.",
    )
    task_early_start_timeout_s: float = Field(
        default=5.0,
        gt=0,
        description="Hard limit on starting a task during the reply, off the "
        "turn's path; past it the keeper starts it after the turn.",
    )
    task_title_timeout_s: float = Field(
        default=8.0,
        gt=0,
        description="Hard limit on writing a new task's short title in the "
        "background, apart from its creation's own limit; past it the task "
        "keeps the plain title it was created with.",
    )
    task_keeper_level1_reserve_s: float = Field(
        default=5.0,
        gt=0,
        description="The last seconds of a keeper run, kept for level 1's "
        "reads and writes: levels 2 and 3 start no call that could run into "
        "them.",
    )
    task_keeper_packet_max_bytes: int = Field(
        default=12_000,
        ge=1_000,
        # Jev reads about 31,000 bytes per call after its state is encoded
        # twice, questions included. Level 2 halves a packet whose request
        # would be cut (quotes and backslashes cost up to four bytes there),
        # so a larger cap would mostly be halved away.
        le=24_000,
        description="Total size cap on what the keeper reads about one task.",
    )
    task_keeper_step_window: int = Field(
        default=6,
        ge=1,
        # Each step in the window is one more question in the Jev call.
        le=8,
        description="Steps after the current one the keeper reads.",
    )
    task_keeper_message_count: int = Field(
        default=4,
        ge=1,
        description="Latest chat messages the keeper reads per task.",
    )
    task_keeper_message_max_chars: int = Field(
        default=600,
        ge=50,
        le=4_000,
        description="Each message the keeper reads is cut to this length.",
    )
    task_keeper_action_max_chars: int = Field(
        default=160,
        ge=20,
        le=1_000,
        description="Each line about a tool call the keeper reads is cut to this.",
    )
    task_keeper_jev_timeout_s: float = Field(
        default=2.0,
        gt=0,
        description="Timeout for the keeper's one Jev call; expiry changes nothing.",
    )
    task_keeper_jev_min_probability: float = Field(
        default=0.6,
        gt=0,
        lt=1,
        description="Jev answers below this probability read as unsure.",
    )
    task_keeper_jev_model: str | None = Field(
        default=None,
        description="Jev version for the keeper; unset uses ``gate_jev_model``.",
    )
    task_keeper_llm_timeout_s: float = Field(
        default=6.0,
        gt=0,
        description="Timeout for the keeper's one small-model call per task; "
        "expiry changes nothing.",
    )

    @property
    def task_keeper_jev_wait_s(self) -> float:
        """The longest one keeper Jev call is waited on: its timeout, and
        half a second outside it."""
        return self.task_keeper_jev_timeout_s + 0.5

    @property
    def task_keeper_llm_wait_s(self) -> float:
        """The longest one keeper small-model call is waited on: its timeout,
        and a second outside it."""
        return self.task_keeper_llm_timeout_s + 1.0

    @model_validator(mode="after")
    def _check_task_keeper_budget(self) -> "ChatConfig":
        """One task's slowest levels (Jev's which-task pick and its check, and
        one small-model call) must fit a keeper run with level 1's reserve
        left over; otherwise a level could never run."""
        slowest = 2 * self.task_keeper_jev_wait_s + self.task_keeper_llm_wait_s
        room = self.task_keeper_timeout_s - self.task_keeper_level1_reserve_s
        if slowest > room:
            raise ValueError(
                f"The task keeper's calls can take {slowest:g}s for one task "
                f"(two Jev calls and one small-model call, each with its "
                f"margin), but a run leaves them {room:g}s "
                "(CHAT_TASK_KEEPER_TIMEOUT_S less "
                "CHAT_TASK_KEEPER_LEVEL1_RESERVE_S). Lower the call timeouts "
                "or raise the run's."
            )
        return self

    # Prompt paths for different contexts
    PROMPT_PATHS: dict[str, str] = {
        "default": "prompts/chat_system.md",
        "onboarding": "prompts/onboarding_system.md",
    }

    model_config = SettingsConfigDict(
        env_prefix="CHAT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # Ignore extra environment variables
        # Accept both the Python attribute name and the validation_alias when
        # constructing a ``ChatConfig`` directly (e.g. in tests passing
        # ``thinking_standard_model=...``).  Without this, pydantic only
        # accepts the alias names (``CHAT_THINKING_STANDARD_MODEL`` env) and
        # rejects field-name kwargs — breaking ``ChatConfig(field=...)`` in
        # every test that constructs a config.
        populate_by_name=True,
    )
