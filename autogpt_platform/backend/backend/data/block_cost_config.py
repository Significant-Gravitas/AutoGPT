import importlib
import math
from collections.abc import Callable, Iterator, MutableMapping
from typing import TYPE_CHECKING, Any, Type

from pydantic import BaseModel

from backend.blocks._base import Block, BlockCost, BlockCostType, TokenRateDisplay
from backend.data.block import BlockInput
from backend.data.llm_registry.catalog import get_catalog
from backend.data.llm_registry.llm_models import MODEL_METADATA, LLMModel
from backend.data.model import APIKeyCredentials, Credentials
from backend.integrations.credentials_store import (
    aiml_api_credentials,
    anthropic_credentials,
    apollo_credentials,
    did_credentials,
    e2b_credentials,
    elevenlabs_credentials,
    enrichlayer_credentials,
    fal_credentials,
    google_maps_credentials,
    groq_credentials,
    jina_credentials,
    llama_api_credentials,
    mem0_credentials,
    nvidia_credentials,
    open_router_credentials,
    openai_credentials,
    openweathermap_credentials,
    replicate_credentials,
    screenshotone_credentials,
    smartlead_credentials,
    unreal_credentials,
    v0_credentials,
    webshare_proxy_credentials,
    zerobounce_credentials,
)

if TYPE_CHECKING:
    from backend.data.model import NodeExecutionStats


# =============== Configure the cost for each LLM Model call =============== #


def _enum_members_by_value() -> dict[str, LLMModel]:
    return {m.value: m for m in LLMModel}


def _model_cost_from_catalog() -> dict[LLMModel, int]:
    """Flat credits-per-run tiers, read from the catalog — the single
    source of truth for model pricing.

    Deliberately does NOT filter on ``is_enabled``: the kill switch stops
    a model from being SERVED to new work, but stored graphs that still
    reference it keep executing — and an execution that happens must be
    billed. Filtering here would make killed-model usage free. (A killed
    model with a fallback runs, and is billed, as the fallback from its
    shutdown date: ``block_usage_cost``.)"""
    members = _enum_members_by_value()
    costs: dict[LLMModel, int] = {}
    for model in get_catalog().models:
        member = members.get(model.slug)
        if member is None or model.cost is None or model.cost.run_credits is None:
            continue
        costs[member] = model.cost.run_credits
    return costs


MODEL_COST: dict[LLMModel, int] = _model_cost_from_catalog()

for model in LLMModel:
    if model not in MODEL_COST:
        raise ValueError(f"Missing MODEL_COST for model: {model}")


class TokenRate(BaseModel):
    """Per-token credit rates for a specific model.

    Each field is credits per 1,000,000 tokens of the corresponding kind.
    Cache-read and cache-write are 0 by default for providers that don't
    surface them (most non-Anthropic). Amounts use float so small rates
    (e.g. 0.2 credits / 1M Gemini Flash input) don't round away.
    """

    input: float
    output: float
    cache_read: float = 0.0
    cache_creation: float = 0.0


# TOKEN_COST populates gradually as we migrate LLM blocks to the TOKENS
# cost type: only catalog models carrying per-1M rates get an entry; the
# rest fall back to the flat MODEL_COST tier via the RUN-based LLM_COST
# list. Rates live in the catalog (credits/1M tokens at the current
# credit-to-USD conversion, 1 credit ≈ $0.01, uniform 1.5x margin over
# the published provider price).
def _token_cost_from_catalog() -> dict[LLMModel, TokenRate]:
    members = _enum_members_by_value()
    rates: dict[LLMModel, TokenRate] = {}
    for model in get_catalog().models:
        member = members.get(model.slug)
        cost = model.cost
        if member is None or cost is None:
            continue
        if cost.input_credits_per_1m is None or cost.output_credits_per_1m is None:
            continue
        rates[member] = TokenRate(
            input=cost.input_credits_per_1m,
            output=cost.output_credits_per_1m,
            cache_read=cost.cache_read_credits_per_1m or 0.0,
            cache_creation=cost.cache_creation_credits_per_1m or 0.0,
        )
    return rates


TOKEN_COST: dict[LLMModel, TokenRate] = _token_cost_from_catalog()


def compute_token_credits(
    input_data: BlockInput, stats: "NodeExecutionStats | None"
) -> int:
    """Compute the credit charge for a TOKENS-billed LLM call from stats.

    Falls back to MODEL_COST[model] (the per-model flat tier) when the
    model has no TOKEN_COST entry or stats haven't been populated yet
    (pre-flight). Callers in block_usage_cost handle the TOKENS branch.
    """
    if stats is None:
        # Pre-flight — use the flat MODEL_COST entry as an estimate.
        raw_model = input_data.get("model")
        model = _lookup_llm_model(raw_model)
        return MODEL_COST.get(model, 0) if model else 0

    raw_model = input_data.get("model")
    model = _lookup_llm_model(raw_model)
    rate = TOKEN_COST.get(model) if model else None
    if rate is None:
        # Unmapped model — charge the per-call flat tier so we don't under-bill.
        return MODEL_COST.get(model, 0) if model else 0

    total = (
        stats.input_token_count * rate.input
        + stats.output_token_count * rate.output
        + stats.cache_read_token_count * rate.cache_read
        + stats.cache_creation_token_count * rate.cache_creation
    )
    return max(0, math.ceil(total / 1_000_000))


def _lookup_llm_model(raw: "str | LLMModel | None") -> "LLMModel | None":
    if raw is None:
        return None
    if isinstance(raw, LLMModel):
        return raw
    try:
        return LLMModel(raw)
    except ValueError:
        return None


# TOKEN_COST stores credits per 1M tokens at a uniform 1.5x margin over the
# published provider price (1 credit ≈ $0.01). Convert back to the public USD
# rate for UI display so the builder shows real provider pricing instead of
# the internal credit number. 150 = 100 cr/$ × 1.5x margin.
_USD_PER_1M_DIVISOR = 150


def _token_rate_display(model: LLMModel) -> TokenRateDisplay | None:
    """Return the published per-1M-token USD `TokenRateDisplay` for `model`,
    or None if the model has no TOKEN_COST entry. cache_* fields are set
    only when the provider publishes a distinct cached-token rate (most
    non-Anthropic providers store 0 in TOKEN_COST and surface None here).
    """
    rate = TOKEN_COST.get(model)
    if rate is None:
        return None
    return TokenRateDisplay(
        input_usd_per_1m=rate.input / _USD_PER_1M_DIVISOR,
        output_usd_per_1m=rate.output / _USD_PER_1M_DIVISOR,
        cache_read_usd_per_1m=(
            rate.cache_read / _USD_PER_1M_DIVISOR if rate.cache_read else None
        ),
        cache_creation_usd_per_1m=(
            rate.cache_creation / _USD_PER_1M_DIVISOR if rate.cache_creation else None
        ),
    )


def _tokens_llm_cost(model: LLMModel, credentials: APIKeyCredentials) -> BlockCost:
    """Build a TOKENS BlockCost for `model` + `credentials`, attaching the
    public per-1M-token USD rates when the model has a TOKEN_COST entry.
    """
    return BlockCost(
        cost_type=BlockCostType.TOKENS,
        cost_filter={
            "model": model,
            "credentials": {
                "id": credentials.id,
                "provider": credentials.provider,
                "type": credentials.type,
            },
        },
        cost_amount=MODEL_COST[model],
        token_rate=_token_rate_display(model),
    )


def _groq_llm_cost(model: LLMModel) -> BlockCost:
    """Groq variant of `_tokens_llm_cost` — keeps the legacy id-only
    cost_filter shape so older graphs that stored just the credential id
    continue to match.
    """
    return BlockCost(
        cost_type=BlockCostType.TOKENS,
        cost_filter={
            "model": model,
            "credentials": {"id": groq_credentials.id},
        },
        cost_amount=MODEL_COST[model],
        token_rate=_token_rate_display(model),
    )


def _open_router_llm_cost(model: LLMModel) -> BlockCost:
    """OpenRouter variant — bills via COST_USD against x-total-cost, but
    still exposes the same per-1M-token USD rates so the builder UI shows
    the "$X in / $Y out per 1M tokens" pair instead of "Pay-as-you-go".
    """
    return BlockCost(
        cost_type=BlockCostType.COST_USD,
        cost_filter={
            "model": model,
            "credentials": {
                "id": open_router_credentials.id,
                "provider": open_router_credentials.provider,
                "type": open_router_credentials.type,
            },
        },
        cost_amount=150,
        token_rate=_token_rate_display(model),
    )


LLM_COST = (
    # Anthropic Models
    [
        _tokens_llm_cost(model, anthropic_credentials)
        for model in MODEL_COST
        if MODEL_METADATA[model].provider == "anthropic"
    ]
    # OpenAI Models
    + [
        _tokens_llm_cost(model, openai_credentials)
        for model in MODEL_COST
        if MODEL_METADATA[model].provider == "openai"
    ]
    # Groq Models (credentials filter intentionally only uses id; rate-table
    # lookup keys on model, so omitting provider/type avoids breaking older
    # graphs that stored just the id).
    + [
        _groq_llm_cost(model)
        for model in MODEL_COST
        if MODEL_METADATA[model].provider == "groq"
    ]
    # Open Router Models: OpenRouter returns x-total-cost on every
    # response. Bill 150 cr/$ (1.5x margin) against the authoritative
    # USD value instead of maintaining per-model TOKEN_COST rates —
    # provider pricing drift is handled upstream. We still surface
    # input/output_usd_per_1m for display so the builder UI shows the
    # same "$X / $Y per 1M" pair as direct-billed providers — final
    # charge still settles against x-total-cost regardless.
    + [
        _open_router_llm_cost(model)
        for model in MODEL_COST
        if MODEL_METADATA[model].provider == "open_router"
    ]
    # Llama API Models
    + [
        _tokens_llm_cost(model, llama_api_credentials)
        for model in MODEL_COST
        if MODEL_METADATA[model].provider == "llama_api"
    ]
    # v0 by Vercel Models
    + [
        _tokens_llm_cost(model, v0_credentials)
        for model in MODEL_COST
        if MODEL_METADATA[model].provider == "v0"
    ]
    # AI/ML Api Models
    + [
        _tokens_llm_cost(model, aiml_api_credentials)
        for model in MODEL_COST
        if MODEL_METADATA[model].provider == "aiml_api"
    ]
    # Ollama: self-hosted, no provider charge. Explicit zero-cost entry so
    # the builder UI can render "Free" instead of an empty cost label (which
    # the user reads as "unknown" / missing data).
    + [
        BlockCost(
            cost_type=BlockCostType.RUN,
            cost_amount=0,
            cost_filter={"model": model},
        )
        for model in MODEL_COST
        if MODEL_METADATA[model].provider == "ollama"
    ]
)


# =============== Per-block cost builders (lazy — zero block SDK imports at module load) =============== #


def _cred_filter(creds: Credentials) -> dict[str, Any]:
    return {
        "id": creds.id,
        "provider": creds.provider,
        "type": creds.type,
    }


def _llm_costs() -> list[BlockCost]:
    return LLM_COST


def _codex_costs() -> list[BlockCost]:
    # CodeGenerationBlock (Codex): block computes USD from response usage with
    # the selected model's rate and emits provider_cost + cost_usd. COST_USD
    # 150 cr/$ matches the TOKEN_COST margin. A saved retired model gets the
    # same entry: the gate's estimate and the spend check price a node's
    # input before its schema reads the value as the model that runs.
    from backend.blocks.codex import RETIRED_CODEX_MODELS, CodexModel

    return [
        BlockCost(
            cost_type=BlockCostType.COST_USD,
            cost_filter={
                "model": codex_model,
                "credentials": _cred_filter(openai_credentials),
            },
            cost_amount=150,
        )
        for codex_model in [*CodexModel, *RETIRED_CODEX_MODELS]
    ]


def _talking_head_costs() -> list[BlockCost]:
    # D-ID: $5.90/min of generated video. Median 10-sec clip ≈ $0.98 →
    # 148 cr at 1.5x. 100 cr flat is a conservative middle; long clips
    # still under-bill, short clips over-bill modestly. Revisit if the
    # block starts surfacing per-call duration from D-ID's response.
    return [
        BlockCost(
            cost_amount=100,
            cost_filter={"credentials": _cred_filter(did_credentials)},
        )
    ]


def _jina_search_costs() -> list[BlockCost]:
    # Jina Reader Search: $0.01/query on the paid tier. 150 cr/$ matches
    # the 1.5x margin baseline used across every other COST_USD block.
    return [
        BlockCost(
            cost_amount=150,
            cost_type=BlockCostType.COST_USD,
            cost_filter={"credentials": _cred_filter(jina_credentials)},
        )
    ]


def _jina_extract_costs() -> list[BlockCost]:
    return [
        BlockCost(
            cost_amount=1,
            cost_filter={
                "raw_content": False,
                "credentials": _cred_filter(jina_credentials),
            },
        )
    ]


def _replicate_flux_advanced_costs() -> list[BlockCost]:
    return [
        BlockCost(
            cost_amount=10,
            cost_filter={"credentials": _cred_filter(replicate_credentials)},
        )
    ]


def _replicate_model_costs() -> list[BlockCost]:
    # ReplicateModelBlock is a generic wrapper — users pass ANY Replicate
    # model ref. The block reads prediction.metrics.predict_time after
    # completion and bills predict_time × $/sec via COST_USD 150 cr/$.
    # Replicate's API doesn't expose hardware tier per prediction, so the
    # block uses a single $/sec rate sized to cover up to A100-80GB
    # without under-billing; cheaper hardware is over-billed slightly.
    return [
        BlockCost(
            cost_amount=150,
            cost_type=BlockCostType.COST_USD,
            cost_filter={"credentials": _cred_filter(replicate_credentials)},
        )
    ]


def _ai_image_editor_costs() -> list[BlockCost]:
    from backend.blocks.flux_kontext import FluxKontextModelName

    rep = _cred_filter(replicate_credentials)
    return [
        BlockCost(
            cost_amount=10,
            cost_filter={
                "model": FluxKontextModelName.FLUX_KONTEXT_PRO,
                "credentials": rep,
            },
        ),
        BlockCost(
            cost_amount=12,  # Flux Kontext Max: ~$0.08/image @ 1.5x margin
            cost_filter={
                "model": FluxKontextModelName.FLUX_KONTEXT_MAX,
                "credentials": rep,
            },
        ),
        BlockCost(
            cost_amount=14,  # Nano Banana Pro
            cost_filter={
                "model": FluxKontextModelName.NANO_BANANA_PRO,
                "credentials": rep,
            },
        ),
        BlockCost(
            cost_amount=14,  # Nano Banana 2
            cost_filter={
                "model": FluxKontextModelName.NANO_BANANA_2,
                "credentials": rep,
            },
        ),
        BlockCost(
            # Nano Banana 3: $0.0336/image at 1K x 1.5 = 5.04, rounded up.
            # Source: replicate.com/google/nano-banana-3 pricing, read 2026-12-10.
            cost_amount=6,
            cost_filter={
                "model": FluxKontextModelName.NANO_BANANA_3,
                "credentials": rep,
            },
        ),
    ]


def _ai_music_generator_costs() -> list[BlockCost]:
    # Replicate bills each model per track; credits at 1.5x. A node saved on
    # a MusicGen version runs on, and is priced as, Lyria 3.5.
    from backend.blocks.ai_music_generator import MusicModel

    rep = _cred_filter(replicate_credentials)
    return [
        BlockCost(
            cost_amount=12,  # Lyria 3.5: $0.08 per track
            cost_filter={
                "music_gen_model_version": MusicModel.LYRIA_3_5,
                "credentials": rep,
            },
        ),
        BlockCost(
            cost_amount=30,  # Stable Audio 2.5: $0.20 per track
            cost_filter={
                "music_gen_model_version": MusicModel.STABLE_AUDIO_2_5,
                "credentials": rep,
            },
        ),
    ]


def _jina_embedding_costs() -> list[BlockCost]:
    return [
        BlockCost(
            cost_amount=12,
            cost_filter={"credentials": _cred_filter(jina_credentials)},
        )
    ]


def _unreal_tts_costs() -> list[BlockCost]:
    # Unreal Speech: $16 / 1M chars = $0.000016/char. Block emits
    # provider_cost=chars*0.000016, cost_usd; 150 cr/$ keeps the 1.5x
    # platform-wide margin. Replaces the prior flat 5 cr RUN which
    # under-billed long narrations by 10x+.
    return [
        BlockCost(
            cost_amount=150,
            cost_type=BlockCostType.COST_USD,
            cost_filter={"credentials": _cred_filter(unreal_credentials)},
        )
    ]


def _enrichlayer_costs(amount: int) -> Callable[[], list[BlockCost]]:
    def _build() -> list[BlockCost]:
        return [
            BlockCost(
                cost_amount=amount,
                cost_filter={"credentials": _cred_filter(enrichlayer_credentials)},
            )
        ]

    return _build


def _apollo_orgs_costs() -> list[BlockCost]:
    # Apollo Search blocks: bill per returned record. Blocks already emit
    # provider_cost=float(len(people/organizations)) with
    # provider_cost_type="items" via merge_stats, so ITEMS multiplies the
    # count by cost_amount post-flight. Pre-flight returns 0 (unknown
    # result count). enrich_info=True doubles the provider-side unit cost
    # (email enrichment), so we bill 2cr/person vs 1cr/person.
    return [
        BlockCost(
            cost_amount=1,
            cost_type=BlockCostType.ITEMS,
            cost_divisor=2,
            cost_filter={"credentials": _cred_filter(apollo_credentials)},
        )
    ]


def _apollo_people_costs() -> list[BlockCost]:
    apollo = _cred_filter(apollo_credentials)
    return [
        BlockCost(
            cost_amount=2,
            cost_type=BlockCostType.ITEMS,
            cost_filter={"enrich_info": True, "credentials": apollo},
        ),
        BlockCost(
            cost_amount=1,
            cost_type=BlockCostType.ITEMS,
            cost_filter={"enrich_info": False, "credentials": apollo},
        ),
    ]


def _apollo_person_costs() -> list[BlockCost]:
    return [
        BlockCost(
            cost_amount=1,
            cost_filter={"credentials": _cred_filter(apollo_credentials)},
        )
    ]


def _ai_image_generator_costs() -> list[BlockCost]:
    from backend.blocks.ai_image_generator_block import ImageGenModel

    rep = _cred_filter(replicate_credentials)
    return [
        BlockCost(
            cost_amount=5,  # SD3.5 Medium: ~$0.035 per image
            cost_filter={"model": ImageGenModel.SD3_5, "credentials": rep},
        ),
        BlockCost(
            cost_amount=6,  # Flux 1.1 Pro: ~$0.04 per image
            cost_filter={"model": ImageGenModel.FLUX, "credentials": rep},
        ),
        BlockCost(
            cost_amount=10,  # Flux 1.1 Pro Ultra: ~$0.08 per image
            cost_filter={"model": ImageGenModel.FLUX_ULTRA, "credentials": rep},
        ),
        BlockCost(
            cost_amount=7,  # Recraft v3: ~$0.05 per image
            cost_filter={"model": ImageGenModel.RECRAFT, "credentials": rep},
        ),
        BlockCost(
            cost_amount=21,  # Nano Banana Pro: $0.14/image at 2K @ 1.5x margin
            cost_filter={"model": ImageGenModel.NANO_BANANA_PRO, "credentials": rep},
        ),
        BlockCost(
            cost_amount=21,  # Nano Banana 2: same pricing tier as Pro
            cost_filter={"model": ImageGenModel.NANO_BANANA_2, "credentials": rep},
        ),
        BlockCost(
            # Nano Banana 3: $0.0504/image at 2K x 1.5 = 7.56, rounded up.
            # Source: replicate.com/google/nano-banana-3 pricing, read 2026-12-10.
            cost_amount=8,
            cost_filter={"model": ImageGenModel.NANO_BANANA_3, "credentials": rep},
        ),
    ]


def _ai_image_customizer_costs() -> list[BlockCost]:
    from backend.blocks.ai_image_customizer import GeminiImageModel

    rep = _cred_filter(replicate_credentials)
    return [
        BlockCost(
            cost_amount=10,  # Nano Banana (original)
            cost_filter={"model": GeminiImageModel.NANO_BANANA, "credentials": rep},
        ),
        BlockCost(
            cost_amount=21,  # Nano Banana Pro: $0.14/image at 2K @ 1.5x margin
            cost_filter={
                "model": GeminiImageModel.NANO_BANANA_PRO,
                "credentials": rep,
            },
        ),
        BlockCost(
            cost_amount=21,  # Nano Banana 2: same pricing tier as Pro
            cost_filter={"model": GeminiImageModel.NANO_BANANA_2, "credentials": rep},
        ),
        BlockCost(
            # Nano Banana 3: $0.0336/image at 1K x 1.5 = 5.04, rounded up.
            # Source: replicate.com/google/nano-banana-3 pricing, read 2026-12-10.
            cost_amount=6,
            cost_filter={"model": GeminiImageModel.NANO_BANANA_3, "credentials": rep},
        ),
    ]


def _perplexity_costs() -> list[BlockCost]:
    # PerplexityBlock: OpenRouter returns x-total-cost per request; block
    # emits provider_cost + cost_usd via execution_stats. COST_USD at 150
    # cr/$ matches the 1.5× margin baked into TOKEN_COST. Deep Research at
    # $0.20 → 30 cr; Sonar at $0.001 → 1 cr (ceil). Replaces the prior
    # per-model flat RUN tiers (1/5/10 cr) that severely under-billed
    # Deep Research sessions.
    from backend.blocks.perplexity import PerplexityModel

    or_creds = _cred_filter(open_router_credentials)
    return [
        BlockCost(
            cost_amount=150,
            cost_type=BlockCostType.COST_USD,
            cost_filter={
                "model": PerplexityModel.SONAR_DEEP_RESEARCH,
                "credentials": or_creds,
            },
        ),
        BlockCost(
            cost_amount=150,
            cost_type=BlockCostType.COST_USD,
            cost_filter={"model": PerplexityModel.SONAR_PRO, "credentials": or_creds},
        ),
        BlockCost(
            cost_amount=150,
            cost_type=BlockCostType.COST_USD,
            cost_filter={"model": PerplexityModel.SONAR, "credentials": or_creds},
        ),
    ]


def _jina_fact_checker_costs() -> list[BlockCost]:
    return [
        BlockCost(
            cost_amount=1,
            cost_filter={"credentials": _cred_filter(jina_credentials)},
        )
    ]


def _video_narration_costs() -> list[BlockCost]:
    # VideoNarrationBlock: block computes ElevenLabs USD from script
    # length (~$0.000167/char Starter tier) and emits cost_usd. 150 cr/$
    # margin matches TOKEN_COST — a 5K-char narration ≈ $0.83 → 125 cr
    # (was flat 5 cr, ~25× under-bill on long scripts).
    return [
        BlockCost(
            cost_amount=150,
            cost_type=BlockCostType.COST_USD,
            cost_filter={"credentials": _cred_filter(elevenlabs_credentials)},
        )
    ]


def _mem0_costs() -> list[BlockCost]:
    # Mem0: Starter $19/mo for 50K adds + 5K retrievals → $0.0004/add,
    # $0.004/retrieval. Floor at 1 credit covers raw cost with margin.
    return [
        BlockCost(
            cost_amount=1,
            cost_filter={"credentials": _cred_filter(mem0_credentials)},
        )
    ]


def _screenshotone_costs() -> list[BlockCost]:
    # ScreenshotOne: $17 / 2K screenshots = $0.0085/call (Basic tier).
    return [
        BlockCost(
            cost_amount=2,
            cost_filter={"credentials": _cred_filter(screenshotone_credentials)},
        )
    ]


def _nvidia_deepfake_costs() -> list[BlockCost]:
    # NVIDIA NIM hosted endpoints: no public per-call SKU; estimate based on
    # peer deepfake APIs (Hive/Sightengine ~$0.005-0.01/call).
    return [
        BlockCost(
            cost_amount=2,
            cost_filter={"credentials": _cred_filter(nvidia_credentials)},
        )
    ]


def _smartlead_costs(amount: int) -> Callable[[], list[BlockCost]]:
    # Smartlead: $39/mo Basic = $0.0065 per email-equivalent. Campaign
    # creation touches multiple records → 2 credits; per-lead and config
    # writes are lighter → 1 credit.
    def _build() -> list[BlockCost]:
        return [
            BlockCost(
                cost_amount=amount,
                cost_filter={"credentials": _cred_filter(smartlead_credentials)},
            )
        ]

    return _build


def _zerobounce_costs() -> list[BlockCost]:
    # ZeroBounce: ~$0.008-$0.02/validation depending on tier. 150 cr/$
    # normalizes the margin to the 1.5x baseline used across other
    # COST_USD blocks (was 250 cr/$ = 2.5x margin).
    return [
        BlockCost(
            cost_amount=150,
            cost_type=BlockCostType.COST_USD,
            cost_filter={"credentials": _cred_filter(zerobounce_credentials)},
        )
    ]


def _e2b_costs() -> list[BlockCost]:
    # E2B code-execution blocks: Hobby tier ~$0.000014/vCPU-s × 2 vCPU ≈
    # $0.000028/s. Charge 1 credit per 10 seconds of walltime (~$0.0003)
    # — recovers infra cost with margin and scales with session length.
    # Pre-flight returns 0 (walltime unknown); reconciliation charges the
    # true walltime after the block finishes (manager.py calls
    # billing.charge_reconciled_usage on completion).
    return [
        BlockCost(
            cost_amount=1,
            cost_type=BlockCostType.SECOND,
            cost_divisor=10,
            cost_filter={"credentials": _cred_filter(e2b_credentials)},
        )
    ]


def _model_catalog_costs(credentials: APIKeyCredentials) -> list[BlockCost]:
    from backend.blocks.model_catalog.costs import CREDITS_PER_USD

    return [
        BlockCost(
            cost_amount=CREDITS_PER_USD,
            cost_type=BlockCostType.COST_USD,
            cost_filter={"action": "run", "credentials": _cred_filter(credentials)},
        )
    ]


def _fal_video_costs() -> list[BlockCost]:
    # The block reports fal's price for the clip it asked for (model x length) as
    # provider_cost once fal accepts the job; 150 cr/$ is the usual 1.5x margin.
    return [
        BlockCost(
            cost_amount=150,
            cost_type=BlockCostType.COST_USD,
            cost_filter={"credentials": _cred_filter(fal_credentials)},
        )
    ]


def _youtube_transcribe_costs() -> list[BlockCost]:
    # Webshare is a flat monthly proxy subscription — the per-call cost to us
    # is effectively zero, but the transcription step itself consumes compute
    # time we haven't otherwise charged for. 1 credit is a tooling-tax floor.
    return [
        BlockCost(
            cost_amount=1,
            cost_filter={"credentials": _cred_filter(webshare_proxy_credentials)},
        )
    ]


def _weather_costs() -> list[BlockCost]:
    # OpenWeatherMap's current-weather call costs next to nothing; 1 credit is
    # the same floor as Mem0 and the YouTube transcript block.
    return [
        BlockCost(
            cost_amount=1,
            cost_filter={"credentials": _cred_filter(openweathermap_credentials)},
        )
    ]


def _claude_code_costs() -> list[BlockCost]:
    # ClaudeCodeBlock: the platform's E2B sandbox, by walltime at the E2B blocks'
    # rate. The model runs on the user's own Anthropic key, so it is not billed.
    return [
        BlockCost(
            cost_amount=1,
            cost_type=BlockCostType.SECOND,
            cost_divisor=10,
            cost_filter={"e2b_credentials": _cred_filter(e2b_credentials)},
        )
    ]


def _pinecone_run_costs() -> list[BlockCost]:
    # Pinecone: user brings their own Pinecone API key — they pay the
    # provider directly. 1 cr/run covers platform execution overhead. Upserts
    # use ITEMS (scales with batch size) so high-volume ingestion pays
    # proportionally.
    return [BlockCost(cost_amount=1, cost_type=BlockCostType.RUN)]


def _pinecone_insert_costs() -> list[BlockCost]:
    return [BlockCost(cost_amount=1, cost_type=BlockCostType.ITEMS)]


def _jina_chunking_costs() -> list[BlockCost]:
    # Jina chunking: $0.02/1M tokens. Flat 1 credit floor so the block is not
    # wallet-free; embedding/search already have their own entries.
    return [
        BlockCost(
            cost_amount=1,
            cost_filter={"credentials": _cred_filter(jina_credentials)},
        )
    ]


def _google_maps_costs() -> list[BlockCost]:
    # Google Maps Search, when the platform's Maps key is used. Each page of up
    # to 20 places is one Places API (New) Text Search request, billed at the
    # Enterprise rate ($0.035) because the phone, website and rating fields
    # are requested. x1.5 at 1 credit = $0.01 rounds up to 6 credits a
    # request, billed after the run from the number of requests Google
    # answered (a search that finds nothing is still one request). People who
    # bring their own key pay Google directly.
    return [
        BlockCost(
            cost_amount=6,
            cost_type=BlockCostType.ITEMS,
            cost_filter={"credentials": _cred_filter(google_maps_credentials)},
        )
    ]


# =============== Exhaustive list of cost specs for each priced Block =============== #
#
# BLOCK_COSTS drives the **credit wallet** — the user-facing balance that funds
# block executions regardless of where they run (builder, graph execution,
# copilot ``run_block`` tool). A missing entry here makes the block run for
# free from the wallet's perspective, even when the upstream provider charges
# real USD. See ``backend.executor.utils::block_usage_cost`` for the lookup
# and ``backend.copilot.tools.helpers::execute_block`` for the copilot-side
# charge path.
#
# Credits are **not** the same as copilot microdollar rate-limit counters
# (``backend.copilot.rate_limit``). Microdollars track AutoGPT's infra cost
# (OpenRouter / Anthropic inference spend) and gate the chat loop; credits
# track the user's prepaid balance. A block running inside copilot ``run_block``
# decrements only the credit wallet via this table — microdollars stay scoped
# to copilot LLM turns and are not double-charged from block execution.
# See the module docstring on ``backend.copilot.rate_limit`` for the full
# boundary.
#
# Ayrshare post blocks use the @cost(...) decorator directly on each block
# class (see backend/blocks/ayrshare/_cost.py). They can't be listed here
# because post_to_*.py imports from backend.sdk, which imports from this
# module — registering via decorator avoids the circular import.
_BLOCK_COST_BUILDERS: dict[tuple[str, str], Callable[[], list[BlockCost]]] = {
    ("backend.blocks.ai_condition", "AIConditionBlock"): _llm_costs,
    ("backend.blocks.llm", "AIConversationBlock"): _llm_costs,
    ("backend.blocks.llm", "AITextGeneratorBlock"): _llm_costs,
    ("backend.blocks.llm", "AIStructuredResponseGeneratorBlock"): _llm_costs,
    ("backend.blocks.llm", "AITextSummarizerBlock"): _llm_costs,
    ("backend.blocks.llm", "AIListGeneratorBlock"): _llm_costs,
    ("backend.blocks.codex", "CodeGenerationBlock"): _codex_costs,
    ("backend.blocks.talking_head", "CreateTalkingAvatarVideoBlock"): (
        _talking_head_costs
    ),
    ("backend.blocks.jina.search", "SearchTheWebBlock"): _jina_search_costs,
    ("backend.blocks.jina.search", "ExtractWebsiteContentBlock"): _jina_extract_costs,
    ("backend.blocks.replicate.flux_advanced", "ReplicateFluxAdvancedModelBlock"): (
        _replicate_flux_advanced_costs
    ),
    ("backend.blocks.replicate.replicate_block", "ReplicateModelBlock"): (
        _replicate_model_costs
    ),
    ("backend.blocks.flux_kontext", "AIImageEditorBlock"): _ai_image_editor_costs,
    ("backend.blocks.ai_music_generator", "AIMusicGeneratorBlock"): (
        _ai_music_generator_costs
    ),
    ("backend.blocks.jina.embeddings", "JinaEmbeddingBlock"): _jina_embedding_costs,
    ("backend.blocks.text_to_speech_block", "UnrealTextToSpeechBlock"): (
        _unreal_tts_costs
    ),
    ("backend.blocks.enrichlayer.linkedin", "GetLinkedinProfileBlock"): (
        _enrichlayer_costs(1)
    ),
    ("backend.blocks.enrichlayer.linkedin", "LinkedinPersonLookupBlock"): (
        _enrichlayer_costs(2)
    ),
    ("backend.blocks.enrichlayer.linkedin", "LinkedinRoleLookupBlock"): (
        _enrichlayer_costs(3)
    ),
    ("backend.blocks.enrichlayer.linkedin", "GetLinkedinProfilePictureBlock"): (
        _enrichlayer_costs(1)
    ),
    ("backend.blocks.apollo.organization", "SearchOrganizationsBlock"): (
        _apollo_orgs_costs
    ),
    ("backend.blocks.apollo.people", "SearchPeopleBlock"): _apollo_people_costs,
    ("backend.blocks.apollo.person", "GetPersonDetailBlock"): _apollo_person_costs,
    ("backend.blocks.ai_image_generator_block", "AIImageGeneratorBlock"): (
        _ai_image_generator_costs
    ),
    ("backend.blocks.ai_image_customizer", "AIImageCustomizerBlock"): (
        _ai_image_customizer_costs
    ),
    ("backend.blocks.perplexity", "PerplexityBlock"): _perplexity_costs,
    ("backend.blocks.jina.fact_checker", "FactCheckerBlock"): _jina_fact_checker_costs,
    ("backend.blocks.orchestrator", "OrchestratorBlock"): _llm_costs,
    ("backend.blocks.video.narration", "VideoNarrationBlock"): _video_narration_costs,
    ("backend.blocks.mem0", "AddMemoryBlock"): _mem0_costs,
    ("backend.blocks.mem0", "SearchMemoryBlock"): _mem0_costs,
    ("backend.blocks.mem0", "GetAllMemoriesBlock"): _mem0_costs,
    ("backend.blocks.mem0", "GetLatestMemoryBlock"): _mem0_costs,
    ("backend.blocks.screenshotone", "ScreenshotWebPageBlock"): _screenshotone_costs,
    ("backend.blocks.nvidia.deepfake", "NvidiaDeepfakeDetectBlock"): (
        _nvidia_deepfake_costs
    ),
    ("backend.blocks.smartlead.campaign", "CreateCampaignBlock"): _smartlead_costs(2),
    ("backend.blocks.smartlead.campaign", "AddLeadToCampaignBlock"): (
        _smartlead_costs(1)
    ),
    ("backend.blocks.smartlead.campaign", "SaveCampaignSequencesBlock"): (
        _smartlead_costs(1)
    ),
    ("backend.blocks.zerobounce.validate_emails", "ValidateEmailsBlock"): (
        _zerobounce_costs
    ),
    ("backend.blocks.code_executor", "ExecuteCodeBlock"): _e2b_costs,
    ("backend.blocks.code_executor", "InstantiateCodeSandboxBlock"): _e2b_costs,
    ("backend.blocks.code_executor", "ExecuteCodeStepBlock"): _e2b_costs,
    ("backend.blocks.model_catalog.blocks", "FalModelCatalogBlock"): (
        lambda: _model_catalog_costs(fal_credentials)
    ),
    ("backend.blocks.model_catalog.blocks", "ReplicateModelCatalogBlock"): (
        lambda: _model_catalog_costs(replicate_credentials)
    ),
    ("backend.blocks.fal.ai_video_generator", "AIVideoGeneratorBlock"): (
        _fal_video_costs
    ),
    ("backend.blocks.youtube", "TranscribeYoutubeVideoBlock"): (
        _youtube_transcribe_costs
    ),
    ("backend.blocks.search", "GetWeatherInformationBlock"): _weather_costs,
    ("backend.blocks.claude_code", "ClaudeCodeBlock"): _claude_code_costs,
    ("backend.blocks.pinecone", "PineconeInitBlock"): _pinecone_run_costs,
    ("backend.blocks.pinecone", "PineconeQueryBlock"): _pinecone_run_costs,
    ("backend.blocks.pinecone", "PineconeInsertBlock"): _pinecone_insert_costs,
    ("backend.blocks.jina.chunking", "JinaChunkingBlock"): _jina_chunking_costs,
    ("backend.blocks.google_maps", "GoogleMapsSearchBlock"): _google_maps_costs,
}


class _LazyBlockCosts(MutableMapping[Type[Block], list[BlockCost]]):
    """Mapping of ``Type[Block] -> list[BlockCost]`` that avoids importing heavy
    block modules at startup.

    Lookups for a single block class (``BLOCK_COSTS[cls]``, ``BLOCK_COSTS.get(cls)``,
    ``cls in BLOCK_COSTS``) resolve only that class's spec by ``(module, qualname)``
    in O(1) without importing unrelated blocks. Full iteration, ``len()``, and
    ``copy()`` (including ``unittest.mock.patch.dict(BLOCK_COSTS)``) materialize
    all configured entries transparently.
    """

    def __init__(
        self, builders: dict[tuple[str, str], Callable[[], list[BlockCost]]]
    ) -> None:
        self._builders = builders
        self._data: dict[Type[Block], list[BlockCost]] = {}
        self._deleted: set[Type[Block]] = set()
        self._materialized = False
        self._cleared = False

    def _materialize_key(self, key: Any) -> bool:
        if key in self._data:
            return True
        if self._cleared or key in self._deleted or not isinstance(key, type):
            return False
        builder = self._builders.get((key.__module__, key.__qualname__))
        if builder is None:
            return False
        self._data[key] = builder()
        return True

    def _materialize_all(self) -> None:
        if self._materialized or self._cleared:
            return
        for (mod_name, qualname), builder in self._builders.items():
            mod = importlib.import_module(mod_name)
            cls: Type[Block] = getattr(mod, qualname)
            if cls not in self._data and cls not in self._deleted:
                self._data[cls] = builder()
        self._materialized = True

    def __getitem__(self, key: Type[Block]) -> list[BlockCost]:
        if self._materialize_key(key):
            return self._data[key]
        raise KeyError(key)

    def get(self, key: Any, default: Any = None) -> Any:
        if self._materialize_key(key):
            return self._data[key]
        return default

    def __contains__(self, key: object) -> bool:
        return self._materialize_key(key)

    def __setitem__(self, key: Type[Block], value: list[BlockCost]) -> None:
        self._deleted.discard(key)
        self._data[key] = value

    def __delitem__(self, key: Type[Block]) -> None:
        if not self._materialize_key(key):
            raise KeyError(key)
        del self._data[key]
        self._deleted.add(key)

    def __iter__(self) -> Iterator[Type[Block]]:
        self._materialize_all()
        return iter(self._data)

    def __len__(self) -> int:
        self._materialize_all()
        return len(self._data)

    def copy(self) -> dict[Type[Block], list[BlockCost]]:
        self._materialize_all()
        return dict(self._data)

    def clear(self) -> None:
        self._data.clear()
        self._deleted.clear()
        self._cleared = True
        self._materialized = True


BLOCK_COSTS: MutableMapping[Type[Block], list[BlockCost]] = _LazyBlockCosts(
    _BLOCK_COST_BUILDERS
)


def _validate_codex_costs() -> None:
    """Keep Codex pricing exhaustive (enforced by CI tests rather than at import
    time so ``block_cost_config`` stays decoupled from ``backend.blocks.codex``).

    ``LLMModel`` has module-load completeness guards; ``CodexModel`` does not, so
    a Codex model added without a matching ``BlockCost`` would silently bill as
    free.
    """
    from backend.blocks.codex import CodeGenerationBlock, CodexModel

    for codex_model in CodexModel:
        if not any(
            block_cost.cost_filter.get("model") == codex_model
            for block_cost in BLOCK_COSTS[CodeGenerationBlock]
        ):
            raise ValueError(
                f"Missing CodeGenerationBlock cost for Codex model: {codex_model}"
            )
