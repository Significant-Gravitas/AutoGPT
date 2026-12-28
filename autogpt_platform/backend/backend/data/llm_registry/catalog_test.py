"""Forever-guards for the canonical catalog file.

These tests ARE the review for catalog-only PRs (the /review bot fast-path
relies on them): if one fails, the catalog edit is wrong — fix the data,
never the test.
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest

from backend.blocks._base import BlockCostType
from backend.blocks.llm import (
    LEGACY_MODEL_MAPPINGS,
    MODEL_METADATA,
    AITextGeneratorBlock,
    LLMModel,
)
from backend.data.block_cost_config import BLOCK_COSTS, MODEL_COST, TOKEN_COST
from backend.data.llm_registry import llm_models
from backend.data.llm_registry.catalog import get_catalog
from backend.data.llm_registry.catalog_model import CATALOG_SCHEMA_VERSION, CatalogModel
from backend.data.llm_registry.llm_models import retired_model_fallback
from backend.util.llm.attachments import check_model_accepts

CATALOG = get_catalog()


def test_catalog_declares_current_schema_version():
    assert CATALOG.schema_version == CATALOG_SCHEMA_VERSION


def test_catalog_is_not_suspiciously_small():
    assert len(CATALOG.models) > 50, "catalog lost most of its models"


def test_model_slugs_are_unique():
    slugs = [m.slug for m in CATALOG.models]
    assert len(slugs) == len(set(slugs)), "duplicate model slugs"


def test_provider_and_creator_references_resolve():
    provider_names = {p.name for p in CATALOG.providers}
    creator_names = {c.name for c in CATALOG.creators}
    for m in CATALOG.models:
        assert m.provider in provider_names, f"{m.slug}: unknown provider {m.provider}"
        if m.creator:
            assert m.creator in creator_names, f"{m.slug}: unknown creator {m.creator}"


def test_fallback_references_resolve():
    by_slug = {m.slug: m for m in CATALOG.models}
    for m in CATALOG.models:
        if m.fallback_model_slug:
            assert (
                m.fallback_model_slug in by_slug
            ), f"{m.slug}: fallback {m.fallback_model_slug} is not in the catalog"
            assert m.fallback_model_slug != m.slug, f"{m.slug}: fallback is itself"
            # The retire CLI refuses a disabled replacement, and a chain of
            # fallbacks would move graphs twice.
            assert by_slug[
                m.fallback_model_slug
            ].is_enabled, f"{m.slug}: fallback {m.fallback_model_slug} is disabled"


# Models their provider has shut down, or has dated a shutdown for, and the
# model a block given one runs instead: read 2026-11-19 from OpenAI's
# https://developers.openai.com/api/docs/deprecations and Anthropic's
# https://platform.claude.com/docs/en/about-claude/model-deprecations. A model
# still served goes to the replacement its provider lists, from its shutdown
# date, which the catalog holds as ``shutdown_at``. One already shut down moves
# unasked at boot, so it goes to the current model at its price instead (o1's
# listed gpt-5.6-sol costs less than o1 did).
PROVIDER_SHUTDOWNS: dict[str, str] = {
    "gpt-5-chat-latest": "gpt-6.1-sol",
    "gpt-5.1-codex": "gpt-6.1-sol",
    "gpt-5.3-chat-latest": "gpt-6.1-sol",
    "o1": "gpt-5.6-sol",
    "o1-mini": "gpt-6.1-terra",
    "o3-mini": "gpt-6.1-terra",
    "o4-mini": "gpt-6.1-terra",
    "gpt-4.1-nano": "gpt-6-luna",
    "claude-sonnet-4-5-20250929": "claude-sonnet-5-5",
    "gpt-5-2025-08-07": "gpt-6.1-sol",
    "gpt-5-pro": "gpt-6.1-sol",
    "o3-2025-04-16": "gpt-6.1-sol",
    "o3-pro": "gpt-6.1-sol",
    "gpt-5-mini-2025-08-07": "gpt-6.1-terra",
    "gpt-5-nano-2025-08-07": "gpt-6-luna",
    # Read 2026-11-30: OpenRouter's https://openrouter.ai/api/v1/models
    # expiration_date for Gemini 2.5. Every other model below has no endpoint
    # on https://openrouter.ai/api/v1/models/<slug>/endpoints.
    "google/gemini-2.5-flash": "google/gemini-3.5-flash-lite",
    "google/gemini-2.5-pro": "google/gemini-3.8-flash",
    "x-ai/grok-3": "x-ai/grok-4.7",
    "x-ai/grok-4": "x-ai/grok-4.7",
    "x-ai/grok-4-fast": "x-ai/grok-4.7",
    "x-ai/grok-4.1-fast": "x-ai/grok-4.7",
    "x-ai/grok-code-fast-1": "x-ai/grok-4.7",
    "google/gemini-2.0-flash-001": "google/gemini-3.5-flash-lite",
    "google/gemini-2.0-flash-lite-001": "google/gemini-3.1-flash-lite",
    "cohere/command-a-reasoning-08-2025": "cohere/command-a-03-2025",
    "cohere/command-a-translate-08-2025": "cohere/command-a-03-2025",
    "cohere/command-a-vision-07-2025": "cohere/command-a-03-2025",
    "moonshotai/kimi-k2-thinking": "moonshotai/kimi-k2.6",
    "qwen/qwen3-235b-a22b-thinking-2507": "qwen/qwen3.8-flash",
    "nousresearch/hermes-3-llama-3.1-405b": "meta/muse-ember",
    "nousresearch/hermes-3-llama-3.1-70b": "meta/muse-ember",
    "mistralai/mistral-medium-3.1": "mistralai/mistral-large-4-0",
    # Read 2026-12-02. No OpenRouter endpoint serves Mercury 2.5 or Pareto.
    # Google deprecated the Gemini 3.1 Flash Lite preview (2026-05-25) and
    # reroutes 3.5 Flash to 3.6 Flash
    # (https://aistudio.google.com/docs/deprecations); OpenRouter still lists
    # both, and each goes to a successor at the same price or less.
    "inception/mercury-2.5": "xiaomi/mimo-v2.6-flash",
    "unbiased/pareto": "google/gemini-4-hydrogen",
    "google/gemini-3.1-flash-lite-preview": "google/gemini-3.1-flash-lite",
    "google/gemini-3.5-flash": "google/gemini-3.8-flash",
    # Dated: OpenRouter's expiration_date (Phi-4), Mistral's models page
    # (https://docs.mistral.ai/getting-started/models/, read 2026-12-09: Medium
    # 3.5 and Large 3 retire 2027-04-30, alternative Large 4), OpenAI's and
    # Anthropic's deprecation pages above. GPT-5.1 goes to gpt-6.1-sol, the
    # same price as the listed gpt-6.2-sol. gpt-5.3-codex (shut 2027-04-01)
    # stays on: it is the Codex block's own default, which moves with that block.
    "microsoft/phi-4": "xiaomi/mimo-v2.6-flash",
    "gpt-4o": "gpt-6-luna",
    "gpt-4o-mini": "gpt-6-luna",
    "gpt-4.1-2025-04-14": "gpt-6-luna",
    "gpt-4.1-mini-2025-04-14": "gpt-6-luna",
    "claude-opus-4-5-20251101": "claude-opus-5-5",
    "mistralai/mistral-medium-3-5": "mistralai/mistral-large-4-0",
    "mistralai/mistral-large-2512": "mistralai/mistral-large-4-0",
    "gpt-5.1-2025-11-13": "gpt-6.1-sol",
    "gpt-5.4-nano-2026-03-17": "gpt-6-luna",
    # Read 2026-12-10: Mistral's models page
    # (https://docs.mistral.ai/getting-started/models/) and OpenRouter's
    # expiration_date both retire Codestral 2508 on 2026-12-31. Mistral lists
    # no alternative and no code model of its own stays on; Small 4 unifies
    # instruct, reasoning and coding.
    "mistralai/codestral-2508": "mistralai/mistral-small-2603",
}
# Still served when switched off: these run as themselves until shutdown_at.
STILL_SERVED = frozenset(
    {
        "claude-sonnet-4-5-20250929",
        "gpt-5-2025-08-07",
        "gpt-5-pro",
        "o3-2025-04-16",
        "o3-pro",
        "gpt-5-mini-2025-08-07",
        "gpt-5-nano-2025-08-07",
        "google/gemini-2.5-flash",
        "google/gemini-2.5-pro",
        "microsoft/phi-4",
        "gpt-4o",
        "gpt-4o-mini",
        "gpt-4.1-2025-04-14",
        "gpt-4.1-mini-2025-04-14",
        "claude-opus-4-5-20251101",
        "mistralai/mistral-medium-3-5",
        "mistralai/mistral-large-2512",
        "gpt-5.1-2025-11-13",
        "gpt-5.4-nano-2026-03-17",
        "mistralai/codestral-2508",
    }
)


@pytest.mark.parametrize("slug", sorted(PROVIDER_SHUTDOWNS))
def test_models_their_provider_shuts_down_are_switched_off(
    slug: str, monkeypatch: pytest.MonkeyPatch
):
    """Off in the block picker and refused by the copilot, with the model a
    block given it runs instead, from its shutdown date if it is still served,
    and its graphs go to as the retire CLI's default target."""
    by_slug = {m.slug: m for m in CATALOG.models}
    replacement = PROVIDER_SHUTDOWNS[slug]
    shutdown_at = by_slug[slug].shutdown_at

    assert not by_slug[slug].is_enabled
    assert by_slug[slug].fallback_model_slug == replacement
    assert by_slug[replacement].is_enabled
    assert replacement not in PROVIDER_SHUTDOWNS
    assert (shutdown_at is not None) == (slug in STILL_SERVED)
    if shutdown_at is not None:
        monkeypatch.setattr(
            llm_models, "_today", lambda: shutdown_at - timedelta(days=1)
        )
        assert retired_model_fallback(slug) is None
        monkeypatch.setattr(llm_models, "_today", lambda: shutdown_at)
    assert retired_model_fallback(slug) == LLMModel(replacement)


def test_codestral_falls_back_to_a_cheaper_current_mistral_model():
    """A saved Codestral node runs Mistral Small 4 from 2026-12-31, on the
    same OpenRouter credentials, at a lower rate and with room for the same
    prompts. Small 4 reads no PDF files, so a node that sends one fails
    before any call, naming the model."""
    by_slug = {m.slug: m for m in CATALOG.models}
    codestral = by_slug["mistralai/codestral-2508"]
    small = by_slug[codestral.fallback_model_slug or ""]

    assert small.slug == "mistralai/mistral-small-2603"
    assert small.is_enabled and small.shutdown_at is None
    assert (small.provider, small.creator) == (codestral.provider, codestral.creator)
    assert small.context_window >= codestral.context_window
    assert small.cost and codestral.cost
    assert small.cost.run_credits == codestral.cost.run_credits
    assert (small.cost.input_credits_per_1m or 0) < (
        codestral.cost.input_credits_per_1m or 0
    )
    assert (small.cost.output_credits_per_1m or 0) < (
        codestral.cost.output_credits_per_1m or 0
    )

    check_model_accepts(LLMModel.CODESTRAL, {"pdf"})
    with pytest.raises(ValueError, match="Mistral Small 4 can't read PDF files"):
        check_model_accepts(LLMModel.MISTRAL_SMALL_4, {"pdf"})


# Models shut down with their provider's whole service, or for every account
# without a contract, so their fallback is another provider's model. Read
# 2026-12-01: Meta closed the Llama API public preview (api.llama.com) on
# 2026-07-06, https://www.promptfoo.dev/docs/providers/llamaApi/; Groq's
# https://console.groq.com/docs/deprecations dates its two Llama models'
# shutdown 2026-08-16 for free and developer accounts. Each fallback is
# Meta's current Muse Ember on OpenRouter, billed at the cost OpenRouter
# reports. Read 2026-12-02 from OpenRouter's model API: Ember $0.10/$0.50 per
# 1M against Llama 4 Scout's $0.10/$0.30 and Maverick's $0.35/$1.00, and an
# Artificial Analysis Intelligence Index of 36.1 (Maverick's was 18 at its
# release, per DataCamp). Ember always reasons, at max effort unless asked for
# less ("minimal" is its least).
# Read 2026-12-02: Vercel's v0 Model API route
# (https://api.v0.dev/v1/chat/completions) returns 404 and its docs page is
# gone. v0's MD models go to Claude Sonnet 5.5 and its LG model to Claude
# Opus 5.5, Anthropic's current mid and top tiers.
SHUT_DOWN_WITH_THEIR_PROVIDER: dict[str, str] = {
    "Llama-4-Maverick-17B-128E-Instruct-FP8": "meta/muse-ember",
    "Llama-4-Scout-17B-16E-Instruct-FP8": "meta/muse-ember",
    "Llama-3.3-70B-Instruct": "meta/muse-ember",
    "Llama-3.3-8B-Instruct": "meta/muse-ember",
    "llama-3.3-70b-versatile": "meta/muse-ember",
    "llama-3.1-8b-instant": "meta/muse-ember",
    "v0-1.0-md": "claude-sonnet-5-5",
    "v0-1.5-md": "claude-sonnet-5-5",
    "v0-1.5-lg": "claude-opus-5-5",
}


@pytest.mark.parametrize("slug", sorted(SHUT_DOWN_WITH_THEIR_PROVIDER))
def test_models_shut_down_with_their_provider_are_switched_off(slug: str):
    """Off in the block picker and refused by the copilot, with an enabled
    model of another provider as the retire CLI's default target. A block
    given one still runs it as it is: the node's credentials are for the
    provider that shut it down, so no run-time fallback can swap it."""
    by_slug = {m.slug: m for m in CATALOG.models}
    replacement = SHUT_DOWN_WITH_THEIR_PROVIDER[slug]

    assert not by_slug[slug].is_enabled
    assert by_slug[slug].shutdown_at is None
    assert by_slug[slug].fallback_model_slug == replacement
    assert by_slug[replacement].is_enabled
    assert by_slug[replacement].provider != by_slug[slug].provider
    # The retire CLI writes the slug as it is; the boot pass would move a value
    # outside the enum to the platform default.
    assert replacement in {m.value for m in LLMModel}
    assert replacement not in SHUT_DOWN_WITH_THEIR_PROVIDER
    assert replacement not in PROVIDER_SHUTDOWNS
    assert retired_model_fallback(slug) is None


# Models still served but switched off for their age (Nova V1, released
# 2024-12-05; MythoMax L2 13B, 2023-07), each with a current OpenRouter model
# as its fallback. With no shutdown date, a block given one runs the fallback
# at once, billed at the cost OpenRouter reports.
SWITCHED_OFF_FOR_AGE: dict[str, str] = {
    "amazon/nova-micro-v1": "mistralai/ministral-8b-2512",
    "amazon/nova-lite-v1": "mistralai/ministral-14b-2512",
    "amazon/nova-pro-v1": "mistralai/mistral-large-4-0",
    "gryphe/mythomax-l2-13b": "mistralai/ministral-8b-2512",
}


@pytest.mark.parametrize("slug", sorted(SWITCHED_OFF_FOR_AGE))
def test_models_switched_off_for_age_run_their_fallback(slug: str):
    """Off in the block picker; a block given one runs its fallback from
    today, on the same OpenRouter credentials. (The copilot's refusal of a
    switched-off model is tested in its own tests.)"""
    by_slug = {m.slug: m for m in CATALOG.models}
    replacement = SWITCHED_OFF_FOR_AGE[slug]

    assert not by_slug[slug].is_enabled
    assert by_slug[slug].shutdown_at is None
    assert by_slug[slug].fallback_model_slug == replacement
    assert by_slug[replacement].is_enabled
    assert by_slug[replacement].provider == by_slug[slug].provider
    assert replacement not in SWITCHED_OFF_FOR_AGE
    assert replacement not in PROVIDER_SHUTDOWNS
    assert retired_model_fallback(slug) == LLMModel(replacement)


def test_only_a_switched_off_model_has_a_shutdown_date():
    """A date on a model the catalog serves would mean nothing: the fallback
    only applies to a switched-off model."""
    dated_but_served = [
        m.slug for m in CATALOG.models if m.shutdown_at is not None and m.is_enabled
    ]
    assert not dated_but_served


def test_legacy_mappings_agree_with_the_catalog_fallback():
    """A model both in ``LEGACY_MODEL_MAPPINGS`` and in the catalog moves at
    boot to the model a block given it runs: its catalog fallback. Two
    sources for one target would let them drift apart."""
    by_slug = {m.slug: m for m in CATALOG.models}
    disagree = {
        legacy: (target.value, by_slug[legacy].fallback_model_slug)
        for legacy, target in LEGACY_MODEL_MAPPINGS.items()
        if legacy in by_slug and by_slug[legacy].fallback_model_slug != target.value
    }
    assert not disagree


def test_legacy_mappings_never_move_graphs_onto_a_shut_down_model():
    """The boot pass rewrites each LEGACY_MODEL_MAPPINGS key to its target, so
    a target that is off, or that its provider shuts down, strands the graph
    again."""
    by_slug = {m.slug: m for m in CATALOG.models}
    stranded = {
        legacy: target.value
        for legacy, target in LEGACY_MODEL_MAPPINGS.items()
        if not by_slug[target.value].is_enabled or target.value in PROVIDER_SHUTDOWNS
    }
    assert not stranded


def _resolve_cell(by_slug: dict, value: str):
    """Slug-tolerant cell resolution mirroring the router's gate: exact,
    vendor-stripped, and dots-to-dashes forms (cells carry transport
    spellings, not canonical slugs — see the spelling-convention test)."""
    candidates = {value, value.split("/", 1)[-1]}
    candidates |= {c.replace(".", "-") for c in set(candidates)}
    for c in candidates:
        if c in by_slug:
            return by_slug[c]
    return None


def test_routing_cells_reference_enabled_models():
    by_slug = {m.slug: m for m in CATALOG.models}
    for surface, modes in CATALOG.routing.items():
        for mode, tiers in modes.items():
            for tier, slug in tiers.items():
                cell = f"routing[{surface}][{mode}][{tier}]"
                model = _resolve_cell(by_slug, slug)
                assert model is not None, f"{cell}: unknown model {slug}"
                assert model.is_enabled, f"{cell}: model {slug} is disabled"


# NOTE: there is deliberately no "matrix fully specified" guard. Cells ship
# empty and get claimed one at a time — an unset cell means env vars keep
# that (mode, tier), which is the intended rollout-safe default. Cells that
# DO exist are governed by the reference and spelling tests above/below.


_SNAPSHOT_PATH = Path(__file__).parent / "pre_catalog_costs_snapshot.json"

# open_router models bill via COST_USD against the response's x-total-cost,
# never from TOKEN_COST (block_cost_config._open_router_llm_cost). Their
# per-1M rates are display only, and OpenRouter reprices continuously, so
# pinning those values to the cutover snapshot pins a number that is
# expected to drift and that no user is ever charged. Their *presence* in
# the snapshot stays pinned by the absence-parity check below; only the
# values are exempt. Every genuinely billed provider keeps full parity.
_DISPLAY_ONLY_TOKEN_COST_SLUGS = frozenset(
    m.slug for m in CATALOG.models if m.provider == "open_router"
)


def test_billing_matches_pre_catalog_snapshot():
    """Cutover-parity proof: the catalog-derived cost dicts reproduce the
    exact prices billed by the hand-maintained literals they replaced
    (snapshot captured 2026-07-20). New models add entries freely; changing
    a pre-cutover model's price is a deliberate two-line diff (catalog +
    snapshot) so review sees old→new explicitly. Deletable once the
    cutover has soaked a release.
    """
    snapshot = json.loads(_SNAPSHOT_PATH.read_text())
    for slug, credits in snapshot["model_cost"].items():
        assert MODEL_COST[LLMModel(slug)] == credits, slug
    for slug, rate in snapshot["token_cost"].items():
        if slug in _DISPLAY_ONLY_TOKEN_COST_SLUGS:
            continue
        assert TOKEN_COST[LLMModel(slug)].model_dump() == rate, slug
    # Absence parity: the cutover itself must not silently move a model
    # between flat-rate and token billing. Presence is still pinned for the
    # display-only slugs above — only their values are allowed to move.
    pre_cutover = set(snapshot["model_cost"])
    token_billed = {m.value for m in TOKEN_COST}
    assert token_billed & pre_cutover == set(snapshot["token_cost"])


def test_metadata_matches_pre_catalog_snapshot():
    """Same parity proof for the block-facing metadata projection.

    DISCLOSED DELTA: 7 display cells in the snapshot were updated to the
    catalog's names — the cutover intentionally renames them:
    provider_name "V0" → "v0 by Vercel" and creator_name "V0" →
    "v0 by Vercel" (v0-1.0-md, v0-1.5-md, v0-1.5-lg), plus provider_name
    "AI/ML" → "AI/ML API" (meta-llama/Llama-3.3-70B-Instruct-Turbo).
    Later deliberate change: qwen/qwen3-coder price_tier 3 → 1
    (2026-12-02, its $0.30/$1.00 rate sits with the tier-1 models).
    Every other cell is the deleted literal, byte-for-byte.
    """
    snapshot = json.loads(_SNAPSHOT_PATH.read_text())
    for slug, fields in snapshot["model_metadata"].items():
        assert MODEL_METADATA[LLMModel(slug)]._asdict() == fields, slug


def test_exactly_one_enabled_recommended_model():
    """DEFAULT_LLM_MODEL derives from is_recommended in catalog order — a
    second recommended entry would silently shift the platform default."""
    recommended = [m.slug for m in CATALOG.models if m.is_recommended and m.is_enabled]
    assert len(recommended) == 1, recommended


def test_kimi_k3_bills_at_authored_rates():
    """The flagship catalog-native model's billing projections — flat tier
    and per-1M token rates — must match its authored catalog entry.

    Re-checked live against OpenRouter on 2026-09-25: still $3.00/$15.00
    per Mtok, no drift. Cache read is newly authored at $0.30/1M (was
    previously unpublished/unset)."""
    k3 = LLMModel("moonshotai/kimi-k3")
    assert MODEL_COST[k3] == 9
    assert TOKEN_COST[k3].model_dump() == {
        "input": 450.0,
        "output": 2250.0,
        "cache_read": 45.0,
        "cache_creation": 0.0,
    }


def test_kimi_k3_1_pro_bills_at_authored_rates():
    """Kimi K3.1 Pro (OpenRouter, $2/$10 per 1M, $0.20/1M cached input) —
    flat tier and per-1M projections must match the authored entry."""
    k31 = LLMModel("moonshotai/kimi-k3.1-pro")
    assert k31 is LLMModel.KIMI_K3_1_PRO
    assert MODEL_COST[k31] == 9
    assert TOKEN_COST[k31].model_dump() == {
        "input": 300.0,
        "output": 1500.0,
        "cache_read": 30.0,
        "cache_creation": 0.0,
    }
    entry = next(m for m in CATALOG.models if m.slug == "moonshotai/kimi-k3.1-pro")
    assert entry.cost.provider_cache_read_usd_per_1m == 0.20
    assert entry.price_tier == 3
    assert entry.context_window == 1048576
    assert entry.max_output_tokens == 943718
    assert entry.supports_tools is True
    assert entry.supports_reasoning is True


def test_kimi_k3_2_flash_bills_at_authored_rates():
    """Kimi K3.2 Flash (OpenRouter, $0.30/$1.20 per 1M, $0.006/1M cached
    input): flat tier and per-1M projections must match the authored entry."""
    flash = LLMModel("moonshotai/kimi-k3.2-flash")
    assert flash is LLMModel.KIMI_K3_2_FLASH
    assert MODEL_COST[flash] == 1
    assert TOKEN_COST[flash].model_dump() == {
        "input": 45.0,
        "output": 180.0,
        "cache_read": 0.9,
        "cache_creation": 0.0,
    }
    entry = next(m for m in CATALOG.models if m.slug == "moonshotai/kimi-k3.2-flash")
    assert entry.cost.provider_cache_read_usd_per_1m == 0.006
    assert entry.price_tier == 1
    assert entry.context_window == 1048576
    assert entry.max_output_tokens == 943718
    assert entry.supports_tools is True
    assert entry.supports_reasoning is True


def test_deepseek_chat_display_rate_tracks_openrouter():
    """SECRT-2701 regression pin: deepseek-chat's shown price had drifted to
    ~3x understated ($0.14/$0.28 displayed against a live $0.32/$0.89) and
    nothing caught it. These figures are display only — open_router settles
    COST_USD against x-total-cost — but a wrong number shown before the user
    picks a model is still wrong. Re-derive with
    ``poetry run python scripts/check_openrouter_prices.py`` and move both
    sides together when OpenRouter reprices.

    OpenRouter moved back to $0.32/$0.89 live; these pins were moved to
    match on 2026-10-17. On 2026-12-02 the script's reference became the
    median provider (DeepSeek no longer serves V3 itself): StreamLake,
    $0.2574/$1.0287.
    """
    chat = LLMModel("deepseek/deepseek-chat")
    assert TOKEN_COST[chat].model_dump() == {
        "input": 38.61,  # $0.2574/1M x 150 cr/$
        "output": 154.305,  # $1.0287/1M x 150 cr/$
        "cache_read": 0.0,
        "cache_creation": 0.0,
    }


def test_gpt5_6_terra_bills_at_authored_rates():
    """GPT-5.6 Terra (OpenAI list price $2/$12 per 1M, read 2026-12-02).
    Direct OpenAI models bill these credits, so they sit at the 1.5x
    margin; the flat tier matches gpt-6-sol at the same $2 input."""
    terra = LLMModel("gpt-5.6-terra")
    assert MODEL_COST[terra] == 4
    assert TOKEN_COST[terra].model_dump() == {
        "input": 300.0,
        "output": 1800.0,
        "cache_read": 0.0,
        "cache_creation": 0.0,
    }
    entry = next(m for m in CATALOG.models if m.slug == "gpt-5.6-terra")
    assert entry.price_tier == 2


def test_gpt5_6_luna_bills_at_authored_rates():
    """GPT-5.6 Luna (OpenAI list price $0.20/$1.20 per 1M, read
    2026-12-02), at the 1.5x margin; the flat tier matches gpt-5.4-nano at
    the same $0.20 input."""
    luna = LLMModel("gpt-5.6-luna")
    assert MODEL_COST[luna] == 1
    assert TOKEN_COST[luna].model_dump() == {
        "input": 30.0,
        "output": 180.0,
        "cache_read": 0.0,
        "cache_creation": 0.0,
    }
    entry = next(m for m in CATALOG.models if m.slug == "gpt-5.6-luna")
    assert entry.price_tier == 1


@pytest.mark.parametrize(
    "slug, credits, long_context_usd",
    [
        ("gpt-5.6-sol", (750.0, 4500.0), (10.0, 45.0)),
        ("gpt-5.6-terra", (300.0, 1800.0), (4.0, 18.0)),
        ("gpt-5.6-luna", (30.0, 180.0), (0.4, 1.8)),
    ],
)
def test_gpt5_6_prompts_stop_where_their_rate_bills_below_cost(
    slug, credits, long_context_usd
):
    """OpenAI bills a GPT-5.6 Sol, Terra or Luna prompt over 272K input
    tokens at its long-context rate (pricing page, read 2026-12-02), above
    the catalog's input credits, so the blocks send at most 272K. The
    window stays at 1.05M."""
    model = LLMModel(slug)
    rate = TOKEN_COST[model]
    assert (rate.input, rate.output) == credits
    assert rate.input < long_context_usd[0] * 100
    assert model.max_input_tokens == 272000
    assert model.context_window == 1050000


def test_input_price_step_leaves_otto_compaction_alone():
    """Otto's routes bill what the provider reports, so its history
    compaction still works from the real 1.05M window."""
    from backend.util.prompt import get_compression_target

    assert get_compression_target("gpt-5.6-terra") == 1050000 - 60000


def test_max_input_tokens_cannot_exceed_the_window():
    entry = next(m for m in CATALOG.models if m.slug == "gpt-5.6-terra")
    with pytest.raises(ValueError, match="max_input_tokens"):
        CatalogModel.model_validate(entry.model_dump() | {"context_window": 200000})


# OpenAI models whose list price has no long-context step (developers.openai
# .com pricing page, read 2026-12-02), so one flat rate covers their whole
# window. Every other OpenAI model bills prompts over 272K input tokens at a
# higher rate the catalog can't express. Disabled models count too: stored
# graphs can still run on one until its shutdown date.
_OPENAI_FLAT_PRICED_OVER_272K = {
    "gpt-4.1-2025-04-14",
    "gpt-4.1-mini-2025-04-14",
    "gpt-4.1-nano",
    "gpt-5-2025-08-07",
    "gpt-5-chat-latest",
    "gpt-5-mini-2025-08-07",
    "gpt-5-nano-2025-08-07",
    "gpt-5-pro",
    "gpt-5.1-2025-11-13",
    "gpt-5.1-codex",
    "gpt-5.2-2025-12-11",
    "gpt-5.2-pro",
    "gpt-5.3-codex",
    "gpt-5.4-mini-2026-03-17",
    "gpt-5.4-nano-2026-03-17",
}
# OpenAI prices these above 272K too, but their catalog credits already
# cover the long-context price, so a longer prompt still bills above cost.
# None today: at the 1.5x margin no model's credits reach that price.
_OPENAI_LONG_CONTEXT_COVERED: set[str] = set()


def test_openai_prompts_stop_at_the_272k_price_step():
    """A direct OpenAI model bills our credits at its up-to-272K rate, so a
    block sending a prompt past 272K would bill it below what OpenAI
    charges. A long-window model needs max_input_tokens at 272K, or goes on
    an allowlist only when OpenAI's pricing page shows no long-context rate
    for it, or its credits cover that rate."""
    over = sorted(
        m.slug
        for m in CATALOG.models
        if m.provider == "openai"
        and (m.max_input_tokens or m.context_window) > 272000
        and m.slug not in _OPENAI_FLAT_PRICED_OVER_272K
        and m.slug not in _OPENAI_LONG_CONTEXT_COVERED
    )
    assert over == []


def test_claude_sonnet_5_bills_at_authored_rates():
    """Sonnet 5 (Anthropic list price $2/$10 per 1M, cache read $0.20,
    5m cache write $2.50, read 2026-12-03) at the 1.5x margin — flat tier
    and per-1M projections must match the authored catalog entry."""
    s5 = LLMModel("claude-sonnet-5")
    assert MODEL_COST[s5] == 9
    assert TOKEN_COST[s5].model_dump() == {
        "input": 300.0,
        "output": 1500.0,
        "cache_read": 30.0,
        "cache_creation": 375.0,
    }
    assert MODEL_METADATA[s5].max_output_tokens == 128000


def test_claude_sonnet_5_5_bills_at_authored_rates():
    """Claude Sonnet 5.5 (Anthropic sticker $2/$10 per 1M, undercutting
    Sonnet 5's $3/$15) — flat tier and per-1M projections must match the
    authored catalog entry. This is the default standard-tier copilot
    model, so a silent repricing here moves every standard chat."""
    s55 = LLMModel("claude-sonnet-5-5")
    assert MODEL_COST[s55] == 9
    # Cache reads at 1.5x Anthropic's $0.10/1M (5% of input on Sonnet 5.5).
    assert TOKEN_COST[s55].model_dump() == {
        "input": 300.0,
        "output": 1500.0,
        "cache_read": 15.0,
        "cache_creation": 375.0,
    }
    assert MODEL_METADATA[s55].max_output_tokens == 128000
    s55_entry = next(m for m in CATALOG.models if m.slug == "claude-sonnet-5-5")
    assert s55_entry.price_tier == 3
    assert s55_entry.context_window == 200000


def test_claude_haiku_5_5_bills_at_authored_rates():
    """Claude Haiku 5.5 (OpenRouter live base tier $0.10/$0.50 per 1M) —
    flat tier and per-1M projections must match the authored catalog entry."""
    haiku = LLMModel("claude-haiku-5-5")
    assert haiku is LLMModel.CLAUDE_5_5_HAIKU
    assert MODEL_COST[haiku] == 1
    assert TOKEN_COST[haiku].model_dump() == {
        "input": 15.0,
        "output": 75.0,
        "cache_read": 1.5,
        "cache_creation": 18.75,
    }
    assert MODEL_METADATA[haiku].max_output_tokens == 128000
    haiku_entry = next(m for m in CATALOG.models if m.slug == "claude-haiku-5-5")
    assert haiku_entry.price_tier == 2
    # Capped at the 100K base price tier (flat-rate billing).
    assert haiku_entry.context_window == 100000
    # OpenRouter's dotted slug resolves to the enum member.
    assert LLMModel("anthropic/claude-haiku-5.5") is haiku


def test_claude_opus_5_bills_at_authored_rates():
    opus = LLMModel("claude-opus-5")
    assert MODEL_COST[opus] == 14
    assert TOKEN_COST[opus].model_dump() == {
        "input": 750.0,
        "output": 3750.0,
        "cache_read": 75.0,
        "cache_creation": 938.0,
    }
    assert MODEL_METADATA[opus].max_output_tokens == 128000


def test_claude_opus_5_5_bills_at_authored_rates():
    """Claude Opus 5.5 (Anthropic list price $4/$20 per 1M, undercutting
    Opus 5's $5/$25) — flat tier and per-1M projections must match the
    authored catalog entry."""
    opus55 = LLMModel("claude-opus-5-5")
    assert MODEL_COST[opus55] == 11
    assert TOKEN_COST[opus55].model_dump() == {
        "input": 600.0,
        "output": 3000.0,
        "cache_read": 30.0,
        "cache_creation": 750.0,
    }
    assert MODEL_METADATA[opus55].max_output_tokens == 128000
    opus55_entry = next(m for m in CATALOG.models if m.slug == "claude-opus-5-5")
    assert opus55_entry.price_tier == 3
    assert opus55_entry.context_window == 200000


@pytest.mark.parametrize(
    ("slug", "dotted", "run_credits", "rates"),
    [
        ("claude-opus-5-6", "claude-opus-5.6", 11, (600.0, 3000.0, 30.0, 750.0)),
        ("claude-sonnet-5-6", "claude-sonnet-5.6", 9, (300.0, 1500.0, 15.0, 375.0)),
    ],
)
def test_claude_5_6_bills_at_authored_rates(
    slug: str, dotted: str, run_credits: int, rates: tuple[float, ...]
):
    """Opus 5.6 ($4/$20 per 1M, cache read $0.20) and Sonnet 5.6 ($2/$10,
    cache read $0.10) at the 1.5x margin."""
    model = LLMModel(slug)
    assert MODEL_COST[model] == run_credits
    assert (
        tuple(
            TOKEN_COST[model].model_dump()[key]
            for key in ("input", "output", "cache_read", "cache_creation")
        )
        == rates
    )
    assert MODEL_METADATA[model].max_output_tokens == 128000
    entry = next(m for m in CATALOG.models if m.slug == slug)
    assert entry.is_enabled
    assert entry.price_tier == 3
    assert entry.context_window == 200000
    # OpenRouter's dotted slug resolves to the enum member.
    assert LLMModel(f"anthropic/{dotted}") is model


def test_gpt6_astra_bills_at_authored_rates():
    """GPT-6 Astra (OpenAI list price $10/$50 per 1M) — flat tier and
    per-1M projections must match the authored catalog entry."""
    astra = LLMModel("gpt-6-astra")
    assert MODEL_COST[astra] == 20
    assert TOKEN_COST[astra].model_dump() == {
        "input": 1500.0,
        "output": 7500.0,
        "cache_read": 0.0,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[astra].max_output_tokens == 128000
    astra_entry = next(m for m in CATALOG.models if m.slug == "gpt-6-astra")
    assert astra_entry.price_tier == 3
    assert astra_entry.context_window == 1050000
    assert astra_entry.max_input_tokens == 272000


def test_gpt6_2_astra_bills_at_authored_rates():
    """GPT-6.2 Astra ($8/$40 per 1M, $0.40/1M cached input) -- flat tier
    and per-1M projections must match the authored catalog entry."""
    astra = LLMModel("gpt-6.2-astra")
    assert astra is LLMModel.GPT6_2_ASTRA
    assert MODEL_COST[astra] == 16
    assert TOKEN_COST[astra].model_dump() == {
        "input": 1200.0,
        "output": 6000.0,
        "cache_read": 60.0,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[astra].max_output_tokens == 128000
    entry = next(m for m in CATALOG.models if m.slug == "gpt-6.2-astra")
    assert entry.price_tier == 3
    # Capped at the 272K base-price tier (longer prompts bill at $16/$60).
    assert entry.context_window == 272000


def test_gpt6_3_astra_bills_at_authored_rates():
    """GPT-6.3 Astra ($8/$40 per 1M, $0.40/1M cached input, same as 6.2
    Astra) -- flat tier and per-1M projections must match the authored
    catalog entry."""
    astra = LLMModel("gpt-6.3-astra")
    assert astra is LLMModel.GPT6_3_ASTRA
    assert MODEL_COST[astra] == 16
    assert TOKEN_COST[astra].model_dump() == {
        "input": 1200.0,
        "output": 6000.0,
        "cache_read": 60.0,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[astra].max_output_tokens == 128000
    entry = next(m for m in CATALOG.models if m.slug == "gpt-6.3-astra")
    assert entry.price_tier == 3
    assert entry.context_window == 1050000
    # Prompts stop at the 272K base-price tier (longer ones bill at $16/$60).
    assert entry.max_input_tokens == 272000


def test_gpt6_sol_bills_at_authored_rates():
    """GPT-6 Sol (OpenAI list price $2/$10 per 1M, the cost-efficient
    high-end tier below Astra) — flat tier and per-1M projections must
    match the authored catalog entry."""
    sol = LLMModel("gpt-6-sol")
    assert MODEL_COST[sol] == 4
    assert TOKEN_COST[sol].model_dump() == {
        "input": 300.0,
        "output": 1500.0,
        "cache_read": 0.0,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[sol].max_output_tokens == 128000
    sol_entry = next(m for m in CATALOG.models if m.slug == "gpt-6-sol")
    assert sol_entry.price_tier == 2
    assert sol_entry.context_window == 1050000
    assert sol_entry.max_input_tokens == 272000


def test_gpt6_1_sol_bills_at_authored_rates():
    """GPT-6.1 Sol (OpenAI list price $2/$10 per 1M, same as GPT-6 Sol) —
    flat tier and per-1M projections must match the authored catalog
    entry."""
    sol = LLMModel("gpt-6.1-sol")
    assert MODEL_COST[sol] == 4
    assert TOKEN_COST[sol].model_dump() == {
        "input": 300.0,
        "output": 1500.0,
        "cache_read": 15.0,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[sol].max_output_tokens == 128000
    sol_entry = next(m for m in CATALOG.models if m.slug == "gpt-6.1-sol")
    assert sol_entry.price_tier == 2
    assert sol_entry.context_window == 1050000
    assert sol_entry.max_input_tokens == 272000


def test_gpt6_2_sol_bills_at_authored_rates():
    """GPT-6.2 Sol ($2/$10 per 1M, $0.10/1M cached input) -- flat tier
    and per-1M projections must match the authored catalog entry."""
    sol = LLMModel("gpt-6.2-sol")
    assert sol is LLMModel.GPT6_2_SOL
    assert MODEL_COST[sol] == 4
    assert TOKEN_COST[sol].model_dump() == {
        "input": 300.0,
        "output": 1500.0,
        "cache_read": 15.0,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[sol].max_output_tokens == 128000
    entry = next(m for m in CATALOG.models if m.slug == "gpt-6.2-sol")
    assert entry.price_tier == 2
    assert entry.context_window == 272000


def test_gpt6_1_terra_bills_at_authored_rates():
    """GPT-6.1 Terra (OpenAI list price $1/$5 per 1M, $0.05/1M cached
    input) — flat tier and per-1M projections must match the authored
    catalog entry."""
    terra = LLMModel("gpt-6.1-terra")
    assert terra is LLMModel.GPT6_1_TERRA
    assert MODEL_COST[terra] == 2
    assert TOKEN_COST[terra].model_dump() == {
        "input": 150.0,
        "output": 750.0,
        "cache_read": 7.5,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[terra].max_output_tokens == 128000
    terra_entry = next(m for m in CATALOG.models if m.slug == "gpt-6.1-terra")
    assert terra_entry.price_tier == 2
    assert terra_entry.context_window == 1050000
    assert terra_entry.max_input_tokens == 272000


def test_gpt6_luna_bills_at_authored_rates():
    """GPT-6 Luna (OpenAI list price $0.10/$0.50 per 1M, the fast/cheapest
    GPT-6 tier) — flat tier and per-1M projections must match the
    authored catalog entry."""
    luna = LLMModel("gpt-6-luna")
    assert MODEL_COST[luna] == 1
    assert TOKEN_COST[luna].model_dump() == {
        "input": 15.0,
        "output": 75.0,
        "cache_read": 0.0,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[luna].max_output_tokens == 128000
    luna_entry = next(m for m in CATALOG.models if m.slug == "gpt-6-luna")
    assert luna_entry.price_tier == 1
    assert luna_entry.context_window == 1050000
    assert luna_entry.max_input_tokens == 272000


def test_claude_fable_5_1_bills_at_authored_rates():
    """Claude Fable 5.1 (Anthropic list price $10/$50 per 1M, cache reads cut
    75% to $0.25/1M) — flat tier and per-1M projections must match the
    authored catalog entry."""
    fable = LLMModel("claude-fable-5-1")
    assert MODEL_COST[fable] == 20
    assert TOKEN_COST[fable].model_dump() == {
        "input": 1500.0,
        "output": 7500.0,
        "cache_read": 37.5,
        "cache_creation": 1875.0,
    }
    assert MODEL_METADATA[fable].max_output_tokens == 128000
    fable_entry = next(m for m in CATALOG.models if m.slug == "claude-fable-5-1")
    assert fable_entry.price_tier == 3
    assert fable_entry.context_window == 200000


def test_claude_fable_5_2_bills_at_authored_rates():
    """Claude Fable 5.2 (Anthropic list price $8/$40 per 1M, cache reads
    $0.20/1M, 5m cache writes $10/1M) — flat tier and per-1M projections
    must match the authored catalog entry."""
    fable = LLMModel("claude-fable-5-2")
    assert MODEL_COST[fable] == 16
    assert TOKEN_COST[fable].model_dump() == {
        "input": 1200.0,
        "output": 6000.0,
        "cache_read": 30.0,
        "cache_creation": 1500.0,
    }
    assert MODEL_METADATA[fable].max_output_tokens == 128000
    fable_entry = next(m for m in CATALOG.models if m.slug == "claude-fable-5-2")
    assert fable_entry.price_tier == 3
    assert fable_entry.context_window == 200000
    assert fable_entry.supports_tools and fable_entry.supports_reasoning


def test_gemini_4_argon_bills_at_authored_rates():
    """Gemini 4 Argon (OpenRouter, Google's own endpoint $4/$20 per 1M,
    $0.20/1M cached read, $0.375/1M cache write, 2026-12-02; the earlier
    $2/$10 was the Flex tier) — flat tier and per-1M projections must
    match the authored catalog entry."""
    argon = LLMModel("google/gemini-4-argon")
    assert argon is LLMModel.GEMINI_4_ARGON
    assert MODEL_COST[argon] == 5
    assert TOKEN_COST[argon].model_dump() == {
        "input": 600.0,
        "output": 3000.0,
        "cache_read": 30.0,
        "cache_creation": 56.25,
    }
    assert MODEL_METADATA[argon].max_output_tokens == 65536
    entry = next(m for m in CATALOG.models if m.slug == "google/gemini-4-argon")
    assert entry.price_tier == 3
    assert entry.context_window == 1048576
    assert entry.supports_tools is True
    assert entry.supports_json_output is True
    assert entry.supports_reasoning is True


def test_gemini_4_hydrogen_bills_at_authored_rates():
    """Gemini 4 Hydrogen (OpenRouter, $1.50/$7.50 per 1M, $0.075/1M cached
    read) must match the authored catalog entry."""
    hydrogen = LLMModel("google/gemini-4-hydrogen")
    assert hydrogen is LLMModel.GEMINI_4_HYDROGEN
    assert MODEL_COST[hydrogen] == 4
    assert TOKEN_COST[hydrogen].model_dump() == {
        "input": 225.0,
        "output": 1125.0,
        "cache_read": 11.25,
        "cache_creation": 12.5,
    }
    assert MODEL_METADATA[hydrogen].max_output_tokens == 65536
    entry = next(m for m in CATALOG.models if m.slug == "google/gemini-4-hydrogen")
    assert entry.price_tier == 2
    assert entry.context_window == 1048576
    assert entry.supports_tools is True
    assert entry.supports_json_output is True
    assert entry.supports_reasoning is True


def test_gemini_helium_bills_at_authored_rates():
    """Gemini Helium (OpenRouter, $1.50/$7.50 per 1M, $0.075/1M cached
    read, 2026-12-18) must match the authored catalog entry."""
    helium = LLMModel("google/gemini-helium")
    assert helium is LLMModel.GEMINI_HELIUM
    assert MODEL_COST[helium] == 4
    assert TOKEN_COST[helium].model_dump() == {
        "input": 225.0,
        "output": 1125.0,
        "cache_read": 11.25,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[helium].max_output_tokens == 65536
    entry = next(m for m in CATALOG.models if m.slug == "google/gemini-helium")
    assert entry.price_tier == 2
    assert entry.context_window == 1048576
    assert entry.supports_image_input is True
    assert entry.supports_pdf_input is True
    assert entry.supports_tools is True
    assert entry.supports_json_output is True
    assert entry.supports_reasoning is True


def test_gemini_4_carbon_bills_at_authored_rates():
    """Gemini 4 Carbon (OpenRouter, Google's own endpoint $4/$20 per 1M,
    $0.20/1M cached read, $0.375/1M cache write, 2026-12-02) must match
    the authored catalog entry."""
    carbon = LLMModel("google/gemini-4-carbon")
    assert carbon is LLMModel.GEMINI_4_CARBON
    assert MODEL_COST[carbon] == 5
    assert TOKEN_COST[carbon].model_dump() == {
        "input": 600.0,
        "output": 3000.0,
        "cache_read": 30.0,
        "cache_creation": 56.25,
    }
    assert MODEL_METADATA[carbon].max_output_tokens == 65536
    entry = next(m for m in CATALOG.models if m.slug == "google/gemini-4-carbon")
    assert entry.price_tier == 3
    assert entry.context_window == 1048576
    assert entry.supports_tools is True
    assert entry.supports_json_output is True
    assert entry.supports_reasoning is True


def test_gemini_4_neon_bills_at_authored_rates():
    """Gemini 4 Neon (OpenRouter, $3/$15 per 1M, $0.15/1M cached read,
    $0.0833/1M cache write) must match the authored catalog entry."""
    neon = LLMModel("google/gemini-4-neon")
    assert neon is LLMModel.GEMINI_4_NEON
    assert MODEL_COST[neon] == 8
    assert TOKEN_COST[neon].model_dump() == {
        "input": 450.0,
        "output": 2250.0,
        "cache_read": 22.5,
        "cache_creation": 12.5,
    }
    assert MODEL_METADATA[neon].max_output_tokens == 65536
    entry = next(m for m in CATALOG.models if m.slug == "google/gemini-4-neon")
    assert entry.price_tier == 3
    assert entry.context_window == 1048576
    assert entry.supports_tools is True
    assert entry.supports_json_output is True
    assert entry.supports_reasoning is True


def test_gemini_3_8_flash_bills_at_authored_rates():
    """Gemini 3.8 Flash (OpenRouter, Google's own endpoint $0.75/$3.75
    per 1M on 2026-12-02; Google lists $1.50/$7.50 from 2027-01-01) —
    flat tier and per-1M projections must match the authored catalog
    entry."""
    flash = LLMModel("google/gemini-3.8-flash")
    assert MODEL_COST[flash] == 3
    assert TOKEN_COST[flash].model_dump() == {
        "input": 112.5,
        "output": 562.5,
        "cache_read": 0.0,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[flash].max_output_tokens == 65536
    flash_entry = next(m for m in CATALOG.models if m.slug == "google/gemini-3.8-flash")
    assert flash_entry.price_tier == 1
    assert flash_entry.context_window == 1048576


def test_gemini_3_5_flash_bills_at_authored_rates():
    """Gemini 3.5 Flash (OpenRouter list price $1.50/$9.00 per 1M,
    $0.15/1M cached input as of 2026-09-30) — flat tier and per-1M
    projections must match the authored catalog entry."""
    flash = LLMModel("google/gemini-3.5-flash")
    assert MODEL_COST[flash] == 4
    assert TOKEN_COST[flash].model_dump() == {
        "input": 225.0,
        "output": 1350.0,
        "cache_read": 22.5,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[flash].max_output_tokens == 65536
    flash_entry = next(m for m in CATALOG.models if m.slug == "google/gemini-3.5-flash")
    assert flash_entry.price_tier == 2
    assert flash_entry.context_window == 1048576
    assert flash_entry.supports_tools is True


def test_gemini_3_5_flash_lite_bills_at_authored_rates():
    """Gemini 3.5 Flash Lite (OpenRouter list price $0.30/$2.50 per 1M,
    $0.03/1M cached input as of 2026-09-30) — flat tier and per-1M
    projections must match the authored catalog entry."""
    lite = LLMModel("google/gemini-3.5-flash-lite")
    assert MODEL_COST[lite] == 1
    assert TOKEN_COST[lite].model_dump() == {
        "input": 45.0,
        "output": 375.0,
        "cache_read": 4.5,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[lite].max_output_tokens == 65536
    lite_entry = next(
        m for m in CATALOG.models if m.slug == "google/gemini-3.5-flash-lite"
    )
    assert lite_entry.price_tier == 1
    assert lite_entry.context_window == 1048576
    assert lite_entry.supports_tools is True


def test_gemini_3_1_flash_lite_bills_at_authored_rates():
    """Gemini 3.1 Flash Lite GA (OpenRouter list price $0.25/$1.50 per 1M,
    $0.025/1M cached input as of 2026-09-30, same as the preview) — flat
    tier and per-1M projections must match the authored catalog entry."""
    lite = LLMModel("google/gemini-3.1-flash-lite")
    assert MODEL_COST[lite] == 1
    assert TOKEN_COST[lite].model_dump() == {
        "input": 37.5,
        "output": 225.0,
        "cache_read": 3.75,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[lite].max_output_tokens == 65536
    lite_entry = next(
        m for m in CATALOG.models if m.slug == "google/gemini-3.1-flash-lite"
    )
    assert lite_entry.price_tier == 1
    assert lite_entry.context_window == 1048576
    assert lite_entry.supports_tools is True


def test_muse_glimmer_1_5_bills_at_authored_rates():
    """Muse Glimmer 1.5 (OpenRouter, $0.30/$1.20 per 1M, $0.04/1M cached
    read, 2026-12-19) must match the authored catalog entry."""
    glimmer = LLMModel("meta/muse-glimmer-1.5")
    assert glimmer is LLMModel.META_MUSE_GLIMMER_1_5
    assert MODEL_COST[glimmer] == 1
    assert TOKEN_COST[glimmer].model_dump() == {
        "input": 45.0,
        "output": 180.0,
        "cache_read": 6.0,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[glimmer].max_output_tokens == 943718
    entry = next(m for m in CATALOG.models if m.slug == "meta/muse-glimmer-1.5")
    assert entry.price_tier == 1
    assert entry.context_window == 1048576
    assert entry.supports_image_input is True
    assert entry.supports_tools is True
    assert entry.supports_json_output is True
    assert entry.supports_reasoning is True


def test_muse_spark_1_3_bills_at_authored_rates():
    """Muse Spark 1.3 (OpenRouter, Meta list price $1.25/$4.25 per 1M) —
    flat tier and per-1M projections must match the authored catalog
    entry."""
    muse_spark = LLMModel("meta/muse-spark-1.3")
    assert MODEL_COST[muse_spark] == 3
    assert TOKEN_COST[muse_spark].model_dump() == {
        "input": 187.5,
        "output": 637.5,
        "cache_read": 0.0,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[muse_spark].max_output_tokens == 1000000
    muse_spark_entry = next(
        m for m in CATALOG.models if m.slug == "meta/muse-spark-1.3"
    )
    assert muse_spark_entry.price_tier == 1
    assert muse_spark_entry.context_window == 1048576
    assert muse_spark_entry.supports_tools is True
    assert muse_spark_entry.supports_json_output is True
    assert muse_spark_entry.supports_reasoning is True


def test_muse_spark_1_3_contributor_bills_at_authored_rates():
    """Muse Spark 1.3 Contributor (OpenRouter, Meta list price
    $0.10/$0.20 per 1M, $0.002/1M cached input) — the discounted
    data-sharing tier — flat tier and per-1M projections must match the
    authored catalog entry."""
    contributor = LLMModel("meta/muse-spark-1.3-contributor")
    assert MODEL_COST[contributor] == 1
    assert TOKEN_COST[contributor].model_dump() == {
        "input": 15.0,
        "output": 30.0,
        "cache_read": 0.3,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[contributor].max_output_tokens == 1000000
    contributor_entry = next(
        m for m in CATALOG.models if m.slug == "meta/muse-spark-1.3-contributor"
    )
    assert contributor_entry.price_tier == 1
    assert contributor_entry.context_window == 1048576
    assert contributor_entry.supports_tools is True
    assert contributor_entry.supports_json_output is True
    assert contributor_entry.supports_reasoning is True


def test_muse_spark_open_bills_at_authored_rates():
    """Muse Spark Open (OpenRouter, Meta list price $1.25/$4.25 per 1M, $0.15/1M
    cached input) — flat tier and per-1M projections must match the authored
    catalog entry."""
    spark_open = LLMModel("meta/muse-spark-open")
    assert spark_open is LLMModel.META_MUSE_SPARK_OPEN
    assert MODEL_COST[spark_open] == 3
    assert TOKEN_COST[spark_open].model_dump() == {
        "input": 187.5,
        "output": 637.5,
        "cache_read": 22.5,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[spark_open].max_output_tokens == 943718
    entry = next(m for m in CATALOG.models if m.slug == "meta/muse-spark-open")
    assert entry.price_tier == 1
    assert entry.context_window == 1048576
    assert entry.supports_tools is True
    assert entry.supports_json_output is True
    assert entry.supports_reasoning is True


def test_muse_wonder_bills_at_authored_rates():
    """Muse Wonder (OpenRouter, Meta list price $4/$20 per 1M, $0.20/1M
    cached input) — flat tier and per-1M projections must match the
    authored catalog entry."""
    wonder = LLMModel("meta/muse-wonder")
    assert wonder is LLMModel.META_MUSE_WONDER
    assert MODEL_COST[wonder] == 11
    assert TOKEN_COST[wonder].model_dump() == {
        "input": 600.0,
        "output": 3000.0,
        "cache_read": 30.0,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[wonder].max_output_tokens == 943718
    entry = next(m for m in CATALOG.models if m.slug == "meta/muse-wonder")
    assert entry.price_tier == 3
    assert entry.context_window == 1048576
    assert entry.supports_tools is True
    assert entry.supports_json_output is True
    assert entry.supports_reasoning is True


def test_muse_ember_bills_at_authored_rates():
    """Muse Ember (OpenRouter, Meta list price $0.10/$0.50 per 1M, cache
    read $0.004/1M) — flat tier and per-1M projections must match the
    authored catalog entry."""
    ember = LLMModel("meta/muse-ember")
    assert ember is LLMModel.META_MUSE_EMBER
    assert MODEL_COST[ember] == 1
    assert TOKEN_COST[ember].model_dump() == {
        "input": 15.0,
        "output": 75.0,
        "cache_read": 0.6,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[ember].max_output_tokens == 943718
    entry = next(m for m in CATALOG.models if m.slug == "meta/muse-ember")
    assert entry.price_tier == 1
    assert entry.context_window == 1048576
    assert entry.supports_tools is True
    assert entry.supports_json_output is True
    assert entry.supports_reasoning is True


def test_muse_ember_1_1_bills_at_authored_rates():
    """Muse Ember 1.1 (OpenRouter, Meta list price $0.07/$0.35 per 1M, cache
    read $0.002/1M) — flat tier and per-1M projections must match the
    authored catalog entry."""
    ember = LLMModel("meta/muse-ember-1.1")
    assert ember is LLMModel.META_MUSE_EMBER_1_1
    assert MODEL_COST[ember] == 1
    assert TOKEN_COST[ember].model_dump() == {
        "input": 10.5,
        "output": 52.5,
        "cache_read": 0.3,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[ember].max_output_tokens == 943718
    entry = next(m for m in CATALOG.models if m.slug == "meta/muse-ember-1.1")
    assert entry.price_tier == 1
    assert entry.context_window == 1048576
    assert entry.supports_tools is True
    assert entry.supports_json_output is True
    assert entry.supports_reasoning is True


def test_qwen3_8_max_0902_bills_at_authored_rates():
    """Qwen 3.8 Max (0902) (OpenRouter, Alibaba list price $2.00/$6.00 per
    1M) — flat tier and per-1M projections must match the authored catalog
    entry."""
    qwen_max = LLMModel("qwen/qwen3.8-max-0902")
    assert MODEL_COST[qwen_max] == 5
    assert TOKEN_COST[qwen_max].model_dump() == {
        "input": 300.0,
        "output": 900.0,
        "cache_read": 0.0,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[qwen_max].max_output_tokens == 131072
    qwen_max_entry = next(
        m for m in CATALOG.models if m.slug == "qwen/qwen3.8-max-0902"
    )
    assert qwen_max_entry.price_tier == 2
    assert qwen_max_entry.context_window == 262144


def test_qwen4_max_bills_at_authored_rates():
    """Qwen 4 Max (OpenRouter, $1.425/$4.275 per 1M, $0.07125/1M cached
    read, $1.78125/1M cache write) must match the authored catalog entry."""
    qwen = LLMModel("qwen/qwen4-max")
    assert qwen is LLMModel.QWEN4_MAX
    assert MODEL_COST[qwen] == 4
    assert TOKEN_COST[qwen].model_dump() == {
        "input": 213.75,
        "output": 641.25,
        "cache_read": 10.6875,
        "cache_creation": 267.1875,
    }
    assert MODEL_METADATA[qwen].max_output_tokens == 393216
    entry = next(m for m in CATALOG.models if m.slug == "qwen/qwen4-max")
    assert entry.price_tier == 2
    assert entry.context_window == 1000000
    assert entry.supports_tools is True
    assert entry.supports_json_output is True
    assert entry.supports_reasoning is True


def test_qwen3_8_flash_bills_at_authored_rates():
    """Qwen 3.8 Flash (OpenRouter, Alibaba first-party list price
    $0.15/$0.47 per 1M, $0.016/1M cached input, $0.20/1M cache write) —
    flat tier and per-1M projections must match the authored catalog
    entry."""
    qwen_flash = LLMModel("qwen/qwen3.8-flash")
    assert MODEL_COST[qwen_flash] == 1
    assert TOKEN_COST[qwen_flash].model_dump() == {
        "input": 22.5,
        "output": 70.5,
        "cache_read": 2.4,
        "cache_creation": 30.0,
    }
    assert MODEL_METADATA[qwen_flash].max_output_tokens == 131072
    qwen_flash_entry = next(m for m in CATALOG.models if m.slug == "qwen/qwen3.8-flash")
    assert qwen_flash_entry.price_tier == 1
    assert qwen_flash_entry.context_window == 1000000
    assert qwen_flash_entry.supports_tools is True
    assert qwen_flash_entry.supports_json_output is True
    assert qwen_flash_entry.supports_reasoning is True


def test_deepseek_v4_1_flash_bills_at_authored_rates():
    """DeepSeek V4.1 Flash (OpenRouter, median of 28 providers on
    2026-12-09: $0.225/$0.90 per 1M, $0.075/1M cached input; DeepSeek
    does not serve it there itself) — flat tier and per-1M projections
    must match the authored catalog entry."""
    flash = LLMModel("deepseek/deepseek-v4.1-flash")
    assert MODEL_COST[flash] == 1
    assert TOKEN_COST[flash].model_dump() == {
        "input": 33.75,
        "output": 135.0,
        "cache_read": 11.25,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[flash].max_output_tokens == 384000
    flash_entry = next(
        m for m in CATALOG.models if m.slug == "deepseek/deepseek-v4.1-flash"
    )
    assert flash_entry.price_tier == 1
    assert flash_entry.context_window == 1048576


@pytest.mark.parametrize(
    "slug, member, run_credits, rates, max_output, tier, window",
    [
        # DeepSeek's own endpoint, $0.66/$1.98 per 1M, $0.022 cached read.
        (
            "deepseek/deepseek-v4-pro-0813",
            LLMModel.DEEPSEEK_V4_PRO_0813,
            2,
            (99.0, 297.0, 3.3),
            393216,
            2,
            1048576,
        ),
        # Cohere's own endpoint, $0.30/$1.50 per 1M, $0.15 cached read.
        (
            "cohere/command-a-plus",
            LLMModel.COHERE_COMMAND_A_PLUS,
            1,
            (45.0, 225.0, 22.5),
            64000,
            1,
            192000,
        ),
        # MiniMax's own endpoint, $0.15/$0.60 per 1M, $0.015 cached read.
        (
            "minimax/minimax-m3.1-flash",
            LLMModel.MINIMAX_M3_1_FLASH,
            1,
            (22.5, 90.0, 2.25),
            524288,
            1,
            1048576,
        ),
        # Z.AI's own endpoint, $0.15/$0.50 per 1M, $0.03 cached read.
        (
            "z-ai/glm-5.3-flash",
            LLMModel.ZAI_GLM_5_3_FLASH,
            1,
            (22.5, 75.0, 4.5),
            131072,
            1,
            1048576,
        ),
    ],
)
def test_models_added_in_december_2026_bill_at_authored_rates(
    slug: str,
    member: LLMModel,
    run_credits: int,
    rates: tuple[float, float, float],
    max_output: int,
    tier: int,
    window: int,
):
    """OpenRouter models added 2026-12-03 at 150 credits per provider
    dollar of their creator's own endpoint: each must be served through
    OpenRouter, enabled, and show the authored display rates."""
    model = LLMModel(slug)
    assert model is member
    assert MODEL_COST[model] == run_credits
    assert TOKEN_COST[model].model_dump() == {
        "input": rates[0],
        "output": rates[1],
        "cache_read": rates[2],
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[model].max_output_tokens == max_output
    assert MODEL_METADATA[model].provider == "open_router"
    entry = next(m for m in CATALOG.models if m.slug == slug)
    assert entry.is_enabled is True
    assert entry.price_tier == tier
    assert entry.context_window == window
    assert entry.supports_tools is True
    assert entry.supports_json_output is True
    assert entry.supports_reasoning is True


def test_command_a_plus_prompts_stop_at_cohere_input_cap():
    """Cohere's only endpoint takes at most 128K prompt tokens of the 192K
    window; a longer prompt must be compressed, not sent and refused."""
    model = LLMModel.COHERE_COMMAND_A_PLUS
    assert model.max_input_tokens == 128000
    assert model.context_window == 192000


def test_fugu_ultra_v2_bills_at_authored_rates():
    """Sakana Fugu Ultra v2 (OpenRouter, Sakana list price $5.00/$30.00 per
    1M, $0.50/1M cached input) — flat tier and per-1M projections must
    match the authored catalog entry."""
    fugu = LLMModel("sakana/fugu-ultra-v2")
    assert MODEL_COST[fugu] == 1
    assert TOKEN_COST[fugu].model_dump() == {
        "input": 750.0,
        "output": 4500.0,
        "cache_read": 75.0,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[fugu].max_output_tokens == 1048576
    fugu_entry = next(m for m in CATALOG.models if m.slug == "sakana/fugu-ultra-v2")
    assert fugu_entry.price_tier == 3
    assert fugu_entry.context_window == 1048576
    assert fugu_entry.supports_tools is True
    assert fugu_entry.supports_json_output is True
    assert fugu_entry.supports_reasoning is True


def test_mercury_2_5_bills_at_authored_rates():
    """Inception Mercury 2.5 (OpenRouter, Inception list price $0.04/$0.15
    per 1M, $0.004/1M cached input) — flat tier and per-1M projections must
    match the authored catalog entry."""
    mercury = LLMModel("inception/mercury-2.5")
    assert MODEL_COST[mercury] == 1
    assert TOKEN_COST[mercury].model_dump() == {
        "input": 6.0,
        "output": 22.5,
        "cache_read": 0.6,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[mercury].max_output_tokens == 65536
    mercury_entry = next(m for m in CATALOG.models if m.slug == "inception/mercury-2.5")
    assert mercury_entry.price_tier == 1
    assert mercury_entry.context_window == 260000
    assert mercury_entry.supports_tools is True
    assert mercury_entry.supports_json_output is True
    assert mercury_entry.supports_reasoning is True
    assert mercury_entry.supports_parallel_tool_calls is True


def test_hy4_bills_at_authored_rates():
    """Tencent Hy4 (OpenRouter, live list price $0.417/$1.2505 per 1M,
    $0.021/1M cached input): flat tier and per-1M projections must match
    the authored catalog entry."""
    hy4 = LLMModel("tencent/hy4")
    assert MODEL_COST[hy4] == 2
    assert TOKEN_COST[hy4].model_dump() == {
        "input": 62.55,
        "output": 187.575,
        "cache_read": 3.15,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[hy4].max_output_tokens == 65536
    hy4_entry = next(m for m in CATALOG.models if m.slug == "tencent/hy4")
    assert hy4_entry.price_tier == 2
    assert hy4_entry.context_window == 1048576
    assert hy4_entry.supports_tools is True
    assert hy4_entry.supports_reasoning is True


def test_hy4_1_flash_bills_at_authored_rates():
    """Tencent Hy4.1 Flash (OpenRouter, list price $0.07/$0.281 per 1M,
    $0.003/1M cached input): flat tier and per-1M projections must match
    the authored catalog entry."""
    flash = LLMModel("tencent/hy4.1-flash")
    assert MODEL_COST[flash] == 1
    assert TOKEN_COST[flash].model_dump() == {
        "input": 10.5,
        "output": 42.15,
        "cache_read": 0.45,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[flash].max_output_tokens == 65536
    flash_entry = next(m for m in CATALOG.models if m.slug == "tencent/hy4.1-flash")
    assert flash_entry.price_tier == 1
    assert flash_entry.context_window == 1048576
    assert flash_entry.supports_tools is True
    assert flash_entry.supports_reasoning is True


def test_hy4_preview_bills_at_authored_rates():
    """Tencent Hy4 Preview (OpenRouter, live list price $0.834/$2.501 per
    1M, $0.042/1M cached input) — flat tier and per-1M projections must
    match the authored catalog entry."""
    hy4 = LLMModel("tencent/hy4-preview")
    assert MODEL_COST[hy4] == 2
    assert TOKEN_COST[hy4].model_dump() == {
        "input": 125.1,
        "output": 375.15,
        "cache_read": 6.3,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[hy4].max_output_tokens == 64000
    hy4_entry = next(m for m in CATALOG.models if m.slug == "tencent/hy4-preview")
    assert hy4_entry.price_tier == 2
    assert hy4_entry.context_window == 1048576
    assert hy4_entry.supports_tools is True
    assert hy4_entry.supports_reasoning is True


def test_pareto_bills_at_authored_rates():
    """Unbiased Pareto (OpenRouter, list price $2.50/$7.50 per 1M, $0.25/1M
    cached input) — flat tier and per-1M projections must match the
    authored catalog entry."""
    pareto = LLMModel("unbiased/pareto")
    assert MODEL_COST[pareto] == 1
    assert TOKEN_COST[pareto].model_dump() == {
        "input": 375.0,
        "output": 1125.0,
        "cache_read": 37.5,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[pareto].max_output_tokens == 131072
    pareto_entry = next(m for m in CATALOG.models if m.slug == "unbiased/pareto")
    assert pareto_entry.price_tier == 2
    assert pareto_entry.context_window == 262144
    assert pareto_entry.supports_tools is True


def test_ling_3_0_flash_vl_bills_at_authored_rates():
    """InclusionAI Ling 3.0 Flash VL (OpenRouter live rate $0.06/$0.18
    per 1M, $0.0042/1M cached input as of 2026-10-17) — flat tier and per-1M projections must match the
    authored catalog entry."""
    ling = LLMModel("inclusionai/ling-3.0-flash-vl")
    assert MODEL_COST[ling] == 1
    assert TOKEN_COST[ling].model_dump() == {
        "input": 9.0,
        "output": 27.0,
        "cache_read": 0.63,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[ling].max_output_tokens == 32768
    ling_entry = next(
        m for m in CATALOG.models if m.slug == "inclusionai/ling-3.0-flash-vl"
    )
    assert ling_entry.price_tier == 1
    assert ling_entry.context_window == 131072
    assert ling_entry.supports_tools is True
    assert ling_entry.supports_json_output is True
    assert ling_entry.supports_reasoning is True


def test_gemma_4_31b_it_bills_at_authored_rates():
    """Google Gemma 4 31B (OpenRouter, median of 13 providers on
    2026-12-05: $0.135/$0.51 per 1M, $0.075/1M cached input) — flat tier
    and per-1M projections must match the authored catalog entry."""
    gemma = LLMModel("google/gemma-4-31b-it")
    assert MODEL_COST[gemma] == 1
    assert TOKEN_COST[gemma].model_dump() == {
        "input": 20.25,
        "output": 76.5,
        "cache_read": 11.25,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[gemma].max_output_tokens == 16384
    gemma_entry = next(m for m in CATALOG.models if m.slug == "google/gemma-4-31b-it")
    assert gemma_entry.price_tier == 1
    assert gemma_entry.context_window == 262144


@pytest.mark.parametrize(
    "slug, usd_in, usd_out, context_window, max_output_tokens",
    [
        ("mistralai/mistral-medium-3-5", 1.50, 7.50, 262144, 209715),
        ("mistralai/mistral-small-2603", 0.15, 0.60, 262144, 209715),
        ("mistralai/ministral-14b-2512", 0.20, 0.20, 262144, 209715),
        ("mistralai/ministral-8b-2512", 0.15, 0.15, 262144, 209715),
        ("mistralai/ministral-3b-2512", 0.10, 0.10, 131072, 104857),
    ],
)
def test_mistral_lineup_matches_openrouter_listing(
    slug: str,
    usd_in: float,
    usd_out: float,
    context_window: int,
    max_output_tokens: int,
):
    """The builder's per-1M label shows OpenRouter's USD price (read
    2026-10-06), and blocks budget against OpenRouter's window and output cap."""
    model = LLMModel(slug)
    entry = next(
        c
        for c in BLOCK_COSTS[AITextGeneratorBlock]
        if c.cost_filter.get("model") == model
    )
    assert entry.token_rate is not None
    assert entry.token_rate.input_usd_per_1m == pytest.approx(usd_in)
    assert entry.token_rate.output_usd_per_1m == pytest.approx(usd_out)
    assert MODEL_METADATA[model].context_window == context_window
    assert MODEL_METADATA[model].max_output_tokens == max_output_tokens


def test_provider_usd_prices_are_all_or_nothing():
    """A half-authored provider USD price must refuse to construct — it
    would silently underprice against the transport family default."""
    from backend.data.llm_registry.catalog_model import CatalogModelCost

    with pytest.raises(ValueError, match="must be set together"):
        CatalogModelCost(run_credits=1, provider_input_usd_per_1m=3.0)


def test_routing_cells_use_transport_ready_spellings():
    """Routing cells are sent to providers (nearly) verbatim, so they must use
    the spelling the transport expects — NOT the catalog's canonical slug.

    Convention: Anthropic cells use the vendor-prefixed DOT form
    (``anthropic/claude-sonnet-4.6``) — the form OpenRouter serves and the
    direct-Anthropic normalizer accepts. Bare ``claude-*`` 404s on OpenRouter;
    dash-form ``anthropic/claude-*-4-6`` exists on no transport. Cells still
    gate against the catalog via the resolver's slug-tolerant lookup.
    """
    slugs = {m.slug for m in CATALOG.models}

    def tolerant_match(value: str) -> bool:
        candidates = {value, value.split("/", 1)[-1]}
        candidates |= {c.replace(".", "-") for c in set(candidates)}
        return any(c in slugs for c in candidates)

    for surface, modes in CATALOG.routing.items():
        for mode, tiers in modes.items():
            for tier, cell in tiers.items():
                where = f"routing[{surface}][{mode}][{tier}] = {cell!r}"
                assert tolerant_match(cell), f"{where} matches no catalog model"
                assert not cell.startswith("claude-"), (
                    f"{where}: bare claude-* cells 404 on OpenRouter — use "
                    "the vendor-prefixed dot form (anthropic/claude-…4.6)"
                )
                if cell.startswith("anthropic/"):
                    tail = cell.split("/", 1)[1]
                    assert "." in tail, (
                        f"{where}: dash-form anthropic/ cells exist on no "
                        "transport — use the dot form (anthropic/claude-…4.6)"
                    )


def test_mistral_large_4_bills_at_authored_rates():
    """Mistral Large 4 (OpenRouter live rate $0.70/$2.10 per 1M, $0.07/1M
    cached input as of 2026-10-29) — flat tier and per-1M projections must
    match the authored catalog entry."""
    large = LLMModel("mistralai/mistral-large-4-0")
    assert MODEL_COST[large] == 2
    assert TOKEN_COST[large].model_dump() == {
        "input": 105.0,
        "output": 315.0,
        "cache_read": 10.5,
        "cache_creation": 0.0,
    }
    assert MODEL_METADATA[large].max_output_tokens == 262144
    large_entry = next(
        m for m in CATALOG.models if m.slug == "mistralai/mistral-large-4-0"
    )
    assert large_entry.price_tier == 2
    assert large_entry.context_window == 524288
    # It reasons by default on OpenRouter.
    assert large_entry.supports_reasoning is True


def test_mistral_5_models_bill_at_authored_rates():
    """Mistral 5 Flash and Nano (OpenRouter live rate as of 2026-12-17, with
    its 50% launch discount applied): flat tier and per-1M projections must
    match the authored catalog entries."""
    expected = {
        "mistralai/mistral-5-flash": (15.75, 45.0, 1.875),
        "mistralai/mistral-5-nano": (7.875, 22.5, 0.9375),
    }
    for slug, (usd_in, usd_out, cache_read) in expected.items():
        model = LLMModel(slug)
        assert MODEL_COST[model] == 1
        assert TOKEN_COST[model].model_dump() == {
            "input": usd_in,
            "output": usd_out,
            "cache_read": cache_read,
            "cache_creation": 0.0,
        }
        assert MODEL_METADATA[model].max_output_tokens == 262144
        entry = next(m for m in CATALOG.models if m.slug == slug)
        assert entry.price_tier == 1
        assert entry.context_window == 1048576
        assert entry.supports_image_input is True
        # They reason by default on OpenRouter.
        assert entry.supports_reasoning is True


# ---- files sent with a prompt (OPEN-2502) ---------------------------------

# The providers ``backend.util.llm.attachments.user_message`` shapes file
# parts for, and has been tested against.
_FILE_INPUT_PROVIDERS = {"anthropic", "openai", "open_router"}


def test_models_that_read_files_are_billed_for_them():
    """Image and PDF tokens are billed through the usage the provider reports:
    token rates for Anthropic and OpenAI, OpenRouter's own cost for its
    models. A model billed a flat price per run would carry the files free."""
    for model in CATALOG.models:
        if not (model.supports_image_input or model.supports_pdf_input):
            continue
        assert model.provider in _FILE_INPUT_PROVIDERS, model.slug
        if model.provider == "open_router":
            member = LLMModel(model.slug)
            rules = [
                cost
                for cost in BLOCK_COSTS[AITextGeneratorBlock]
                if cost.cost_filter.get("model") == member
            ]
            assert rules, model.slug
            assert all(r.cost_type == BlockCostType.COST_USD for r in rules), model.slug
        else:
            assert model.cost is not None, model.slug
            assert model.cost.input_credits_per_1m is not None, model.slug
            member = LLMModel(model.slug)
            assert member in TOKEN_COST, model.slug


def test_file_input_capabilities_reach_the_block_models():
    assert LLMModel.CLAUDE_4_6_SONNET.supports_image_input
    assert LLMModel.CLAUDE_4_6_SONNET.supports_pdf_input
    assert LLMModel.GPT5_4.supports_image_input
    assert LLMModel.GPT5_4.supports_pdf_input
    assert LLMModel.GEMINI_3_5_FLASH.supports_pdf_input
    assert LLMModel.META_LLAMA_4_SCOUT.supports_image_input
    assert not LLMModel.META_LLAMA_4_SCOUT.supports_pdf_input
    for text_only in (
        LLMModel.OPENAI_GPT_OSS_120B,
        LLMModel.DEEPSEEK_CHAT,
        LLMModel.OLLAMA_LLAMA3_2,
    ):
        assert not text_only.supports_image_input, text_only
        assert not text_only.supports_pdf_input, text_only
