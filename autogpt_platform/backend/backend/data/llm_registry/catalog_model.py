"""Catalog schema — the shape of the canonical LLM catalog file.

The catalog file (``catalog.py`` in this package) IS the model database:
model facts, per-model credit costs, and routing cells, updated by PR and
propagated by deploy (catalog-as-code). This module defines and validates
its shape; ``catalog_test.py`` is the referential-integrity guard.

Deliberately excluded: provider credentials (env/settings as always) and
anything per-install (retirement records live in the DB, see
``LlmModelMigration``).
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

CATALOG_SCHEMA_VERSION = 1

ModelVisibility = Literal["GA", "EMPLOYEES", "ADMINS", "HIDDEN"]

# Guard against a runaway generator expanding into an unreviewable file.
MAX_CATALOG_MODELS = 2000

_NAME_PATTERN = r"^[a-z0-9][a-z0-9._-]{0,99}$"
# Model slugs may be provider-prefixed and contain "/" (e.g. "openai/gpt-4o").
_SLUG_PATTERN = r"^[a-zA-Z0-9][a-zA-Z0-9/._:-]{0,199}$"


class CatalogProvider(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str = Field(pattern=_NAME_PATTERN)
    display_name: str = Field(min_length=1, max_length=200)
    description: str | None = None


class CatalogCreator(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str = Field(pattern=_NAME_PATTERN)
    display_name: str = Field(min_length=1, max_length=200)
    description: str | None = None
    website_url: str | None = None
    logo_url: str | None = None


class CatalogModelCost(BaseModel):
    """Per-model credit pricing.

    ``run_credits`` is the flat credits-per-run tier; the ``*_per_1m``
    fields are credits per 1,000,000 tokens. These ARE the billing
    source: ``backend/data/block_cost_config.py`` derives its
    ``MODEL_COST``/``TOKEN_COST`` lookups from them, and
    ``catalog_test.py`` pins the values billed at cutover via the
    pre-catalog snapshot.
    """

    model_config = ConfigDict(frozen=True)

    run_credits: int | None = Field(default=None, ge=0)
    input_credits_per_1m: float | None = Field(default=None, ge=0)
    output_credits_per_1m: float | None = Field(default=None, ge=0)
    cache_read_credits_per_1m: float | None = Field(default=None, ge=0)
    cache_creation_credits_per_1m: float | None = Field(default=None, ge=0)
    # What the PROVIDER charges us (USD list price per 1M tokens). Read for
    # in-turn cost estimation where it diverges from a transport module's
    # family default (e.g. copilot/moonshot.py), and as the price source for
    # background inference's USD spend accounting (copilot/price_card.py,
    # e.g. the dream pass's cost rows). Still not the billing source: the
    # credits fields above are what users pay.
    provider_input_usd_per_1m: float | None = Field(default=None, ge=0)
    provider_output_usd_per_1m: float | None = Field(default=None, ge=0)
    # The provider's prompt-cache list prices (USD per 1M tokens), billed
    # on top of the uncached input, never instead of it. Read by the
    # background-inference price card (``backend/copilot/price_card.py``).
    provider_cache_read_usd_per_1m: float | None = Field(default=None, ge=0)
    provider_cache_creation_usd_per_1m: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _provider_usd_both_or_neither(self) -> "CatalogModelCost":
        # A half-authored provider price would silently fall back to the
        # transport module's (cheaper) family default — underpricing a
        # premium SKU with no error. Refuse the partial state at authoring.
        if (self.provider_input_usd_per_1m is None) != (
            self.provider_output_usd_per_1m is None
        ):
            raise ValueError(
                "provider_input_usd_per_1m and provider_output_usd_per_1m "
                "must be set together"
            )
        return self

    @model_validator(mode="after")
    def _provider_cache_usd_needs_base_price(self) -> "CatalogModelCost":
        # A cache price alone would price the cache buckets of a call while
        # its plain input and output stayed unpriced.
        has_cache_price = (
            self.provider_cache_read_usd_per_1m is not None
            or self.provider_cache_creation_usd_per_1m is not None
        )
        if has_cache_price and (
            self.provider_input_usd_per_1m is None
            or self.provider_output_usd_per_1m is None
        ):
            raise ValueError(
                "provider cache USD prices require provider_input_usd_per_1m "
                "and provider_output_usd_per_1m"
            )
        return self


# How a model reasons when a request leaves reasoning out, and so the least
# reasoning a short call (capped at ``NO_REASONING_MAX_TOKENS`` or less, such as
# AI Condition's 16 tokens) asks it for. Reasoning counts against the output
# cap, so a model that reasons by default can spend a short call's whole cap
# on it and answer nothing. ``backend/util/llm/providers.py`` turns the value
# into each provider's request:
#   not_by_default  reasons only when asked: nothing is sent.
#   off             reasoning turned off with the provider's switch: OpenRouter
#                   ``reasoning.enabled: false``, Anthropic ``thinking.type:
#                   disabled``.
#   between_tools   Anthropic ``thinking.type: between_tools`` (up-front
#                   thinking off), for a model that rejects ``disabled``.
#   none            reasoning effort ``none``.
#   minimal, low,   the lowest effort the model takes: it still reasons, so
#   medium, high    the call is also capped at no less than
#                   ``SMALL_CALL_REASONING_FLOOR``.
#   mandatory       must reason and takes no effort level: nothing is sent,
#                   and the floor applies.
# Start from the provider's own docs (Anthropic's thinking and effort pages,
# OpenAI's model pages) or OpenRouter's models API (``reasoning``:
# ``mandatory``, ``default_enabled``, ``supported_efforts``), then confirm with
# a 16-token call: a listed effort can be rejected, and some models reason by
# default without saying so. ``catalog_test`` fails when an enabled model on
# OpenAI, Anthropic or OpenRouter has no value.
SmallCallReasoning = Literal[
    "not_by_default",
    "off",
    "between_tools",
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "mandatory",
]
# Values whose model still reasons, so a short call's cap is raised.
SMALL_CALL_STILL_REASONS: frozenset[str] = frozenset(
    {"minimal", "low", "medium", "high", "mandatory"}
)
# The values each provider's request can carry.
SMALL_CALL_REASONING_BY_PROVIDER: dict[str, frozenset[str]] = {
    "openai": frozenset({"not_by_default", "none", "minimal", "low", "medium", "high"}),
    "anthropic": frozenset(
        {"not_by_default", "off", "between_tools", "low", "medium", "high"}
    ),
    "open_router": frozenset(
        {
            "not_by_default",
            "off",
            "none",
            "minimal",
            "low",
            "medium",
            "high",
            "mandatory",
        }
    ),
}


class CatalogModel(BaseModel):
    model_config = ConfigDict(frozen=True)

    slug: str = Field(pattern=_SLUG_PATTERN)
    display_name: str = Field(min_length=1, max_length=200)
    description: str | None = None
    provider: str = Field(pattern=_NAME_PATTERN)  # FK by CatalogProvider.name
    creator: str | None = Field(default=None, pattern=_NAME_PATTERN)
    context_window: int = Field(gt=0)
    # The largest prompt the blocks send, when it is below the window: the
    # provider bills a longer prompt at a long-context rate above this
    # model's credits (OpenAI above 272K input tokens). None: the window.
    max_input_tokens: int | None = Field(default=None, gt=0)
    max_output_tokens: int | None = Field(default=None, gt=0)
    price_tier: Literal[1, 2, 3] = 1
    is_enabled: bool = True
    is_recommended: bool = False
    # Who can SEE the model. Non-GA models are excluded from block picker
    # metadata today; per-role tiers (EMPLOYEES/ADMINS) get distinct
    # treatment when the catalog-driven picker ships. Orthogonal to
    # is_enabled: is_enabled=False is the kill switch (copilot refuses,
    # picker hides); visibility="HIDDEN" still SERVES when explicitly
    # routed — the pre-launch testing state.
    visibility: ModelVisibility = "GA"
    # Standing replacement pointer. A block given this model while it is
    # switched off runs, and is billed for, the fallback instead, when the
    # fallback is enabled and from the same provider; it also pre-fills the
    # retirement CLI's replacement.
    fallback_model_slug: str | None = Field(default=None, pattern=_SLUG_PATTERN)
    # The day (UTC) the provider stops serving a switched-off model. Until
    # then a block given it runs the model itself; from that day on, the
    # fallback. Without a date the fallback applies at once.
    shutdown_at: date | None = None
    supports_tools: bool = False
    supports_json_output: bool = False
    supports_reasoning: bool = False
    # See ``SmallCallReasoning``. None: not declared (only allowed off the
    # three provider paths that send small-call reasoning, or when disabled).
    small_call_reasoning: SmallCallReasoning | None = None
    supports_parallel_tool_calls: bool = False
    # Files the LLM blocks may send with a prompt: images (PNG, JPEG, GIF,
    # WebP) and PDFs. Set from the input modalities OpenRouter lists for the
    # model (its list names its own, OpenAI's and Anthropic's models). The
    # provider counts image and PDF tokens in the input usage it reports, so
    # a flagged model must be billed by usage (catalog_test checks).
    supports_image_input: bool = False
    supports_pdf_input: bool = False
    cost: CatalogModelCost | None = None

    @model_validator(mode="after")
    def _max_input_tokens_within_window(self) -> "CatalogModel":
        if (
            self.max_input_tokens is not None
            and self.max_input_tokens > self.context_window
        ):
            raise ValueError("max_input_tokens must not exceed context_window")
        return self

    @model_validator(mode="after")
    def _small_call_reasoning_fits_provider(self) -> "CatalogModel":
        value = self.small_call_reasoning
        if value is None:
            return self
        allowed = SMALL_CALL_REASONING_BY_PROVIDER.get(
            self.provider, frozenset({"not_by_default"})
        )
        if value not in allowed:
            raise ValueError(
                f"small_call_reasoning={value!r} can't be sent on {self.provider}"
            )
        return self


class CatalogPayload(BaseModel):
    model_config = ConfigDict(frozen=True)

    schema_version: int
    generated_at: datetime
    providers: list[CatalogProvider]
    creators: list[CatalogCreator]
    models: list[CatalogModel] = Field(max_length=MAX_CATALOG_MODELS)
    # surface -> mode -> tier -> model slug (e.g. routing["copilot"]["fast"]
    # ["standard"]). The admin-set config layer of model resolution: LD
    # per-user override above it, ChatConfig env defaults below it.
    routing: dict[str, dict[str, dict[str, str]]] = {}
