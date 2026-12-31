"""The canonical LLM catalog — catalog-as-code.

This file IS the model database. Edit it by PR; catalog-only diffs are
fast-tracked by the /review bot and may ride hotfix/* branches straight
to master for incident-speed changes (kills, routing swaps). CD deploys
it; every environment loads it at startup into the in-process registry
cache (``registry.load_catalog``).

Field defaults keep entries short: visibility=GA, is_enabled=True,
capabilities empty. See ``catalog_model.py`` for every field and
``catalog_test.py`` for the integrity + cost-drift guards that review
this file so humans don't have to.


Deliberate exception to the ~300-line file guideline: this file IS
the model database (data-as-code); splitting it would scatter the one
place model facts live.
"""

from datetime import date, datetime, timezone

from backend.data.llm_registry.catalog_model import (
    CATALOG_SCHEMA_VERSION,
    CatalogCreator,
    CatalogModel,
    CatalogModelCost,
    CatalogPayload,
    CatalogProvider,
)

_catalog_cache: CatalogPayload | None = None


def get_catalog() -> CatalogPayload:
    """Build-once accessor for the catalog payload.

    Raises on an invalid catalog literal. The catalog is LOAD-BEARING:
    ``llm_models``/``block_cost_config`` call this at module import, so a
    bad catalog stops every process at boot (the intended fail-hard —
    CI's catalog tests catch it long before a deploy does)."""
    global _catalog_cache
    if _catalog_cache is None:
        _catalog_cache = _build_catalog()
    return _catalog_cache


def _build_catalog() -> CatalogPayload:
    return CatalogPayload(
        schema_version=CATALOG_SCHEMA_VERSION,
        generated_at=datetime(2026, 7, 18, tzinfo=timezone.utc),
        providers=[
            CatalogProvider(name="aiml_api", display_name="AI/ML API"),
            CatalogProvider(name="anthropic", display_name="Anthropic"),
            CatalogProvider(name="groq", display_name="Groq"),
            CatalogProvider(name="llama_api", display_name="Llama API"),
            CatalogProvider(name="ollama", display_name="Ollama"),
            CatalogProvider(name="open_router", display_name="OpenRouter"),
            CatalogProvider(name="openai", display_name="OpenAI"),
            CatalogProvider(name="regolo", display_name="Regolo.ai"),
            CatalogProvider(name="v0", display_name="v0 by Vercel"),
        ],
        creators=[
            CatalogCreator(name="amazon", display_name="Amazon"),
            CatalogCreator(name="anthropic", display_name="Anthropic"),
            CatalogCreator(name="apertus", display_name="Apertus"),
            CatalogCreator(name="bricks", display_name="Bricks"),
            CatalogCreator(name="cohere", display_name="Cohere"),
            CatalogCreator(name="deepseek", display_name="DeepSeek"),
            CatalogCreator(name="glm", display_name="GLM"),
            CatalogCreator(name="google", display_name="Google"),
            CatalogCreator(name="gryphe", display_name="Gryphe"),
            CatalogCreator(name="inception", display_name="Inception Labs"),
            CatalogCreator(name="inclusionai", display_name="InclusionAI"),
            CatalogCreator(name="meta", display_name="Meta"),
            CatalogCreator(name="microsoft", display_name="Microsoft"),
            CatalogCreator(name="minimax", display_name="MiniMax"),
            CatalogCreator(name="mistral-ai", display_name="Mistral AI"),
            CatalogCreator(name="moonshot-ai", display_name="Moonshot AI"),
            CatalogCreator(name="nous-research", display_name="Nous Research"),
            CatalogCreator(name="openai", display_name="OpenAI"),
            CatalogCreator(name="perplexity", display_name="Perplexity"),
            CatalogCreator(name="qwen", display_name="Qwen"),
            CatalogCreator(name="sakana", display_name="Sakana AI"),
            CatalogCreator(name="tencent", display_name="Tencent"),
            CatalogCreator(name="unbiased", display_name="Unbiased"),
            CatalogCreator(name="v0", display_name="v0 by Vercel"),
            CatalogCreator(name="xai", display_name="xAI"),
            CatalogCreator(name="xiaomi", display_name="Xiaomi"),
            CatalogCreator(name="z.ai", display_name="Z.ai"),
        ],
        models=[
            # ----- AI/ML API -----
            CatalogModel(
                slug="meta-llama/Llama-3.3-70B-Instruct-Turbo",
                display_name="Llama 3.3 70B Instruct Turbo",
                provider="aiml_api",
                creator="meta",
                context_window=128000,
                price_tier=1,
                cost=CatalogModelCost(run_credits=1),
            ),
            # ----- Anthropic -----
            CatalogModel(
                slug="claude-haiku-4-5-20251001",
                display_name="Claude Haiku 4.5",
                provider="anthropic",
                creator="anthropic",
                context_window=200000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=64000,
                price_tier=2,
                # Anthropic list price $1/$5 per Mtok; cache read 0.1x input
                # ($0.10), cache write (5m) 1.25x input ($1.25).
                cost=CatalogModelCost(
                    run_credits=4,
                    input_credits_per_1m=150.0,
                    output_credits_per_1m=750.0,
                    cache_read_credits_per_1m=15.0,
                    cache_creation_credits_per_1m=188.0,
                    provider_input_usd_per_1m=1.00,
                    provider_output_usd_per_1m=5.00,
                    provider_cache_read_usd_per_1m=0.10,
                    provider_cache_creation_usd_per_1m=1.25,
                ),
            ),
            CatalogModel(
                slug="claude-haiku-5-5",
                display_name="Claude Haiku 5.5",
                provider="anthropic",
                creator="anthropic",
                # Native window is 1M, but Anthropic bills prompts above
                # 100K tokens at 5x ($0.50/$2.50) and token billing here is
                # flat-rate. Capping at 100K keeps prompt compression and
                # the max_tokens budget inside the base price tier.
                context_window=100000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=128000,
                price_tier=2,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # OpenRouter live listing 2026-10-08 (anthropic/claude-haiku-5.5):
                # $0.10/1M in, $0.50/1M out, cache read $0.01/1M, cache write
                # (5m) $0.125/1M. Credits use that base tier (standard 1.5x
                # margin, i.e. USD x 150); see context_window for >100K.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=15.0,
                    output_credits_per_1m=75.0,
                    cache_read_credits_per_1m=1.5,
                    cache_creation_credits_per_1m=18.75,
                    provider_input_usd_per_1m=0.10,
                    provider_output_usd_per_1m=0.50,
                    provider_cache_read_usd_per_1m=0.01,
                    provider_cache_creation_usd_per_1m=0.125,
                ),
            ),
            CatalogModel(
                slug="claude-opus-4-5-20251101",
                display_name="Claude Opus 4.5",
                provider="anthropic",
                creator="anthropic",
                context_window=200000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=64000,
                price_tier=3,
                # Anthropic retires it 2027-01-22; its listed replacement is
                # claude-opus-5-5.
                is_enabled=False,
                fallback_model_slug="claude-opus-5-5",
                shutdown_at=date(2027, 1, 22),
                cost=CatalogModelCost(
                    run_credits=14,
                    input_credits_per_1m=750.0,
                    output_credits_per_1m=3750.0,
                    cache_read_credits_per_1m=75.0,
                    cache_creation_credits_per_1m=938.0,
                ),
            ),
            CatalogModel(
                slug="claude-opus-4-6",
                display_name="Claude Opus 4.6",
                provider="anthropic",
                creator="anthropic",
                context_window=200000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=128000,
                price_tier=3,
                cost=CatalogModelCost(
                    run_credits=14,
                    input_credits_per_1m=750.0,
                    output_credits_per_1m=3750.0,
                    cache_read_credits_per_1m=75.0,
                    cache_creation_credits_per_1m=938.0,
                ),
            ),
            CatalogModel(
                slug="claude-opus-4-7",
                display_name="Claude Opus 4.7",
                provider="anthropic",
                creator="anthropic",
                context_window=200000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=128000,
                price_tier=3,
                cost=CatalogModelCost(
                    run_credits=14,
                    input_credits_per_1m=750.0,
                    output_credits_per_1m=3750.0,
                    cache_read_credits_per_1m=75.0,
                    cache_creation_credits_per_1m=938.0,
                    provider_input_usd_per_1m=5.00,
                    provider_output_usd_per_1m=25.00,
                    provider_cache_read_usd_per_1m=0.50,
                    provider_cache_creation_usd_per_1m=6.25,
                ),
            ),
            CatalogModel(
                slug="claude-opus-4-8",
                display_name="Claude Opus 4.8",
                provider="anthropic",
                creator="anthropic",
                context_window=200000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=128000,
                price_tier=3,
                # Same generation/tokenizer as 4.7 (CLAUDE_5_TOKENIZER_
                # GENERATION_PREFIXES already lists claude-opus-4-8, and
                # util/llm/providers.py already strips `temperature` for
                # it — verified live). It shipped between 4.7 and Opus 5
                # at the same list price as 4.7, so it was never priced
                # separately; carrying 4.7's rate forward here.
                cost=CatalogModelCost(
                    run_credits=14,
                    input_credits_per_1m=750.0,
                    output_credits_per_1m=3750.0,
                    cache_read_credits_per_1m=75.0,
                    cache_creation_credits_per_1m=938.0,
                    provider_input_usd_per_1m=5.00,
                    provider_output_usd_per_1m=25.00,
                    provider_cache_read_usd_per_1m=0.50,
                    provider_cache_creation_usd_per_1m=6.25,
                ),
            ),
            CatalogModel(
                slug="claude-opus-5",
                display_name="Claude Opus 5",
                provider="anthropic",
                creator="anthropic",
                # Keep the existing Anthropic compaction cap; native window is 1M.
                context_window=200000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=128000,
                price_tier=3,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # Anthropic list price $5/$25 per Mtok; cache read $0.50,
                # cache write (5m) $6.25.
                cost=CatalogModelCost(
                    run_credits=14,
                    input_credits_per_1m=750.0,
                    output_credits_per_1m=3750.0,
                    cache_read_credits_per_1m=75.0,
                    cache_creation_credits_per_1m=938.0,
                    provider_input_usd_per_1m=5.00,
                    provider_output_usd_per_1m=25.00,
                    provider_cache_read_usd_per_1m=0.50,
                    provider_cache_creation_usd_per_1m=6.25,
                ),
            ),
            CatalogModel(
                slug="claude-opus-5-5",
                display_name="Claude Opus 5.5",
                provider="anthropic",
                creator="anthropic",
                # Keep the existing Anthropic compaction cap; native window is 1M.
                context_window=200000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=128000,
                price_tier=3,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # Sticker price $4/$20 per Mtok, undercutting Opus 5's
                # $5/$25 at launch. Cache read $0.20/1M, cache write
                # (5m) $5/1M — live OpenRouter rates as of 2026-09-22.
                cost=CatalogModelCost(
                    run_credits=11,
                    input_credits_per_1m=600.0,
                    output_credits_per_1m=3000.0,
                    cache_read_credits_per_1m=30.0,
                    cache_creation_credits_per_1m=750.0,
                    provider_input_usd_per_1m=4.00,
                    provider_output_usd_per_1m=20.00,
                    provider_cache_read_usd_per_1m=0.20,
                    provider_cache_creation_usd_per_1m=5.00,
                ),
            ),
            CatalogModel(
                slug="claude-opus-5-6",
                display_name="Claude Opus 5.6",
                provider="anthropic",
                creator="anthropic",
                # Keep the existing Anthropic compaction cap; native window is 1M.
                context_window=200000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=128000,
                price_tier=3,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # $4/$20 per Mtok, cache read $0.20, cache write (5m) $5: the
                # same prices as Opus 5.5 (Anthropic's pricing page and
                # OpenRouter, read 2026-12-21).
                cost=CatalogModelCost(
                    run_credits=11,
                    input_credits_per_1m=600.0,
                    output_credits_per_1m=3000.0,
                    cache_read_credits_per_1m=30.0,
                    cache_creation_credits_per_1m=750.0,
                    provider_input_usd_per_1m=4.00,
                    provider_output_usd_per_1m=20.00,
                    provider_cache_read_usd_per_1m=0.20,
                    provider_cache_creation_usd_per_1m=5.00,
                ),
            ),
            CatalogModel(
                slug="claude-sonnet-4-5-20250929",
                display_name="Claude Sonnet 4.5",
                provider="anthropic",
                creator="anthropic",
                context_window=200000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=64000,
                price_tier=3,
                # Anthropic retires it 2026-11-30; its listed replacement is
                # claude-sonnet-5-5.
                is_enabled=False,
                fallback_model_slug="claude-sonnet-5-5",
                shutdown_at=date(2026, 11, 30),
                cost=CatalogModelCost(
                    run_credits=9,
                    input_credits_per_1m=450.0,
                    output_credits_per_1m=2250.0,
                    cache_read_credits_per_1m=45.0,
                    cache_creation_credits_per_1m=563.0,
                ),
            ),
            CatalogModel(
                slug="claude-sonnet-4-6",
                display_name="Claude Sonnet 4.6",
                provider="anthropic",
                creator="anthropic",
                context_window=200000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=64000,
                price_tier=3,
                cost=CatalogModelCost(
                    run_credits=9,
                    input_credits_per_1m=450.0,
                    output_credits_per_1m=2250.0,
                    cache_read_credits_per_1m=45.0,
                    cache_creation_credits_per_1m=563.0,
                    provider_input_usd_per_1m=3.00,
                    provider_output_usd_per_1m=15.00,
                    provider_cache_read_usd_per_1m=0.30,
                    provider_cache_creation_usd_per_1m=3.75,
                ),
            ),
            CatalogModel(
                slug="claude-sonnet-5",
                display_name="Claude Sonnet 5",
                provider="anthropic",
                creator="anthropic",
                # True window is 1M; capped at 200K like every Anthropic
                # entry until the Claude-5 tokenizer correction factor has
                # soaked (the family tokenizes ~30% denser than 4.x, so
                # estimate-based compaction targets need the margin).
                context_window=200000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=128000,
                price_tier=3,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # Anthropic list price $2/$10 per Mtok; cache read $0.20,
                # cache write (5m) $2.50 (platform.claude.com pricing page,
                # read 2026-12-03; the scheduled rise to $3/$15 was
                # cancelled). Credits at the standard 1.5x margin.
                cost=CatalogModelCost(
                    run_credits=9,
                    input_credits_per_1m=300.0,
                    output_credits_per_1m=1500.0,
                    cache_read_credits_per_1m=30.0,
                    cache_creation_credits_per_1m=375.0,
                    provider_input_usd_per_1m=2.00,
                    provider_output_usd_per_1m=10.00,
                    provider_cache_read_usd_per_1m=0.20,
                    provider_cache_creation_usd_per_1m=2.50,
                ),
            ),
            CatalogModel(
                slug="claude-sonnet-5-5",
                display_name="Claude Sonnet 5.5",
                provider="anthropic",
                creator="anthropic",
                # Same compaction-cap convention as the rest of the Claude
                # 5 family: native window is 1M, capped at 200K here.
                context_window=200000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=128000,
                price_tier=3,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # Sticker price $2/$10 per Mtok, undercutting Sonnet 5's
                # $3/$15 sticker. Cache read $0.10/1M (5% of input on Sonnet
                # 5.5, not the usual 10%), cache write (5m) $2.50/1M, (1h)
                # $4.00/1M, per Anthropic's sonnet-5-5 overview (checked
                # 2026-10-12); no intro-pricing end date is published,
                # unlike Sonnet 5. Credits at the standard 1.5x margin.
                cost=CatalogModelCost(
                    run_credits=9,
                    input_credits_per_1m=300.0,
                    output_credits_per_1m=1500.0,
                    cache_read_credits_per_1m=15.0,
                    cache_creation_credits_per_1m=375.0,
                    provider_input_usd_per_1m=2.00,
                    provider_output_usd_per_1m=10.00,
                    provider_cache_read_usd_per_1m=0.10,
                    provider_cache_creation_usd_per_1m=2.50,
                ),
            ),
            CatalogModel(
                slug="claude-sonnet-5-6",
                display_name="Claude Sonnet 5.6",
                provider="anthropic",
                creator="anthropic",
                # Same compaction-cap convention as the rest of the Claude
                # 5 family: native window is 1M, capped at 200K here.
                context_window=200000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=128000,
                price_tier=3,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # $2/$10 per Mtok, cache read $0.10, cache write (5m) $2.50:
                # the same prices as Sonnet 5.5 (Anthropic's pricing page and
                # OpenRouter, read 2026-12-21).
                cost=CatalogModelCost(
                    run_credits=9,
                    input_credits_per_1m=300.0,
                    output_credits_per_1m=1500.0,
                    cache_read_credits_per_1m=15.0,
                    cache_creation_credits_per_1m=375.0,
                    provider_input_usd_per_1m=2.00,
                    provider_output_usd_per_1m=10.00,
                    provider_cache_read_usd_per_1m=0.10,
                    provider_cache_creation_usd_per_1m=2.50,
                ),
            ),
            CatalogModel(
                slug="claude-fable-5-1",
                display_name="Claude Fable 5.1",
                provider="anthropic",
                creator="anthropic",
                # Same compaction-cap convention as the rest of the Claude
                # 5 family: native window is 1M, capped at 200K here.
                context_window=200000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=128000,
                price_tier=3,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # $10/1M in, $50/1M out (Anthropic list price, unchanged
                # from Fable 5) at the catalog's standard usd_per_1m x 150
                # factor -> 1500/7500 credits, matching gpt-6-astra which
                # ships the same $10/$50 rate. Cache reads are Fable 5.1's
                # headline price cut: $0.25/1M (75% below Fable 5) rather
                # than the family's usual 0.1x-of-input ratio. Cache writes
                # keep the standard 1.25x-of-input convention ($12.50/1M).
                cost=CatalogModelCost(
                    run_credits=20,
                    input_credits_per_1m=1500.0,
                    output_credits_per_1m=7500.0,
                    cache_read_credits_per_1m=37.5,
                    cache_creation_credits_per_1m=1875.0,
                    provider_input_usd_per_1m=10.00,
                    provider_output_usd_per_1m=50.00,
                    provider_cache_read_usd_per_1m=0.25,
                    provider_cache_creation_usd_per_1m=12.50,
                ),
            ),
            CatalogModel(
                slug="claude-fable-5-2",
                display_name="Claude Fable 5.2",
                provider="anthropic",
                creator="anthropic",
                # Same compaction-cap convention as the rest of the Claude
                # 5 family: native window is 1M, capped at 200K here.
                context_window=200000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=128000,
                price_tier=3,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # $8/1M in, $40/1M out (Anthropic list price, 20% below
                # Fable 5.1's $10/$50; checked 2026-11-10 against the
                # models/fable-5-2 "What's new" pricing table) at the
                # catalog's standard usd_per_1m x 150 factor -> 1200/6000
                # credits. Cache reads keep Fable 5.1's 0.025x-of-input
                # multiplier ($0.20/1M); cache writes (5m) keep the 1.25x
                # convention ($10/1M).
                cost=CatalogModelCost(
                    run_credits=16,
                    input_credits_per_1m=1200.0,
                    output_credits_per_1m=6000.0,
                    cache_read_credits_per_1m=30.0,
                    cache_creation_credits_per_1m=1500.0,
                    provider_input_usd_per_1m=8.00,
                    provider_output_usd_per_1m=40.00,
                    provider_cache_read_usd_per_1m=0.20,
                    provider_cache_creation_usd_per_1m=10.00,
                ),
            ),
            # ----- Groq -----
            CatalogModel(
                slug="llama-3.1-8b-instant",
                display_name="Llama 3.1 8B Instant",
                provider="groq",
                creator="meta",
                context_window=128000,
                max_output_tokens=8192,
                price_tier=1,
                # Groq shut it down 2026-08-16 for every account without an
                # enterprise contract. Muse Ember is Meta's current small model,
                # billed per token as this one was.
                # Another provider's model, so a block given this one still runs
                # it as it is. The retire CLI moves only the model, not the node's
                # credentials.
                is_enabled=False,
                fallback_model_slug="meta/muse-ember",
                cost=CatalogModelCost(
                    run_credits=1, input_credits_per_1m=8.0, output_credits_per_1m=12.0
                ),
            ),
            CatalogModel(
                slug="llama-3.3-70b-versatile",
                display_name="Llama 3.3 70B Versatile",
                provider="groq",
                creator="meta",
                context_window=128000,
                max_output_tokens=32768,
                price_tier=1,
                # Groq shut it down 2026-08-16 for every account without an
                # enterprise contract. Muse Ember is Meta's current model that
                # scores above it for less, billed per token as this one was.
                # Another provider's model, so a block given this one still runs
                # it as it is. The retire CLI moves only the model, not the node's
                # credentials.
                is_enabled=False,
                fallback_model_slug="meta/muse-ember",
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=89.0,
                    output_credits_per_1m=119.0,
                ),
            ),
            # ----- Llama API -----
            CatalogModel(
                slug="Llama-3.3-70B-Instruct",
                display_name="Llama 3.3 70B Instruct",
                provider="llama_api",
                creator="meta",
                context_window=128000,
                max_output_tokens=4028,
                price_tier=1,
                # Meta closed the Llama API (api.llama.com) 2026-07-06. Muse Ember
                # is Meta's current model that scores above it for less.
                # Another provider's model, so a block given this one still runs
                # it as it is. The retire CLI moves only the model, not the node's
                # credentials.
                is_enabled=False,
                fallback_model_slug="meta/muse-ember",
                cost=CatalogModelCost(run_credits=1),
            ),
            CatalogModel(
                slug="Llama-3.3-8B-Instruct",
                display_name="Llama 3.3 8B Instruct",
                provider="llama_api",
                creator="meta",
                context_window=128000,
                max_output_tokens=4028,
                price_tier=1,
                # Meta closed the Llama API (api.llama.com) 2026-07-06. Muse Ember
                # is Meta's current small model.
                # Another provider's model, so a block given this one still runs
                # it as it is. The retire CLI moves only the model, not the node's
                # credentials.
                is_enabled=False,
                fallback_model_slug="meta/muse-ember",
                cost=CatalogModelCost(run_credits=1),
            ),
            CatalogModel(
                slug="Llama-4-Maverick-17B-128E-Instruct-FP8",
                display_name="Llama 4 Maverick 17B 128E Instruct FP8",
                provider="llama_api",
                creator="meta",
                context_window=128000,
                max_output_tokens=4028,
                price_tier=1,
                # Meta closed the Llama API (api.llama.com) 2026-07-06. Muse Ember
                # is Meta's current model that scores above it for less.
                # Another provider's model, so a block given this one still runs
                # it as it is. The retire CLI moves only the model, not the node's
                # credentials.
                is_enabled=False,
                fallback_model_slug="meta/muse-ember",
                cost=CatalogModelCost(run_credits=1),
            ),
            CatalogModel(
                slug="Llama-4-Scout-17B-16E-Instruct-FP8",
                display_name="Llama 4 Scout 17B 16E Instruct FP8",
                provider="llama_api",
                creator="meta",
                context_window=128000,
                max_output_tokens=4028,
                price_tier=1,
                # Meta closed the Llama API (api.llama.com) 2026-07-06. Muse Ember
                # is Meta's current small model.
                # Another provider's model, so a block given this one still runs
                # it as it is. The retire CLI moves only the model, not the node's
                # credentials.
                is_enabled=False,
                fallback_model_slug="meta/muse-ember",
                cost=CatalogModelCost(run_credits=1),
            ),
            # ----- Ollama -----
            CatalogModel(
                slug="dolphin-mistral:latest",
                display_name="Dolphin Mistral Latest",
                provider="ollama",
                creator="mistral-ai",
                context_window=32768,
                price_tier=1,
                cost=CatalogModelCost(run_credits=1),
            ),
            CatalogModel(
                slug="llama3",
                display_name="Llama 3",
                provider="ollama",
                creator="meta",
                context_window=8192,
                price_tier=1,
                cost=CatalogModelCost(run_credits=1),
            ),
            CatalogModel(
                slug="llama3.1:405b",
                display_name="Llama 3.1 405B",
                provider="ollama",
                creator="meta",
                context_window=8192,
                price_tier=1,
                cost=CatalogModelCost(run_credits=1),
            ),
            CatalogModel(
                slug="llama3.2",
                display_name="Llama 3.2",
                provider="ollama",
                creator="meta",
                context_window=8192,
                price_tier=1,
                cost=CatalogModelCost(run_credits=1),
            ),
            CatalogModel(
                slug="llama3.3",
                display_name="Llama 3.3",
                provider="ollama",
                creator="meta",
                context_window=8192,
                price_tier=1,
                cost=CatalogModelCost(run_credits=1),
            ),
            # ----- OpenRouter -----
            # OpenRouter entries bill via COST_USD against the response's
            # x-total-cost at 150 cr/$ (block_cost_config._open_router_llm_cost
            # -> executor/utils.py COST_USD branch), so input/output_credits_per_1m
            # below are DISPLAY ONLY — they fill the builder's "$X in / $Y out
            # per 1M" label and never reach a charge. OpenRouter reprices
            # continuously, so these drift by design; regenerate the comparison
            # with:
            #   python3 scripts/check_openrouter_prices.py
            CatalogModel(
                slug="amazon/nova-lite-v1",
                display_name="Nova Lite V1",
                provider="open_router",
                creator="amazon",
                context_window=300000,
                supports_image_input=True,
                max_output_tokens=5120,
                price_tier=1,
                # Released 2024-12-05 and still served (OpenRouter via Bedrock,
                # checked 2026-12-03), but switched off as too old to offer.
                # Ministral 3 14B is a current vision model: $0.20/$0.20 per 1M
                # vs $0.06/$0.24.
                is_enabled=False,
                fallback_model_slug="mistralai/ministral-14b-2512",
                cost=CatalogModelCost(run_credits=1),
            ),
            CatalogModel(
                slug="amazon/nova-micro-v1",
                display_name="Nova Micro V1",
                provider="open_router",
                creator="amazon",
                context_window=128000,
                max_output_tokens=5120,
                price_tier=1,
                # Released 2024-12-05 and still served (OpenRouter via Bedrock,
                # checked 2026-12-03), but switched off as too old to offer.
                # Ministral 3 8B is a current small model: $0.15/$0.15 per 1M
                # vs $0.035/$0.14.
                is_enabled=False,
                fallback_model_slug="mistralai/ministral-8b-2512",
                cost=CatalogModelCost(run_credits=1),
            ),
            CatalogModel(
                slug="amazon/nova-pro-v1",
                display_name="Nova Pro V1",
                provider="open_router",
                creator="amazon",
                context_window=300000,
                supports_image_input=True,
                max_output_tokens=5120,
                price_tier=1,
                # Released 2024-12-05 and still served (OpenRouter via Bedrock,
                # checked 2026-12-03), but switched off as too old to offer.
                # Mistral Large 4 is newer and cheaper: $0.70/$2.10 per 1M vs
                # $0.80/$3.20. It reasons by default; a small call asks for low
                # effort. (Mistral Large 3 retires 2027-04-30, and a fallback
                # must be a model the catalog keeps on.)
                is_enabled=False,
                fallback_model_slug="mistralai/mistral-large-4-0",
                cost=CatalogModelCost(run_credits=1),
            ),
            CatalogModel(
                slug="cohere/command-a-03-2025",
                display_name="Command A 03.2025",
                provider="open_router",
                creator="cohere",
                context_window=256000,
                max_output_tokens=8192,
                price_tier=2,
                cost=CatalogModelCost(
                    run_credits=3,
                    input_credits_per_1m=375.0,
                    output_credits_per_1m=1500.0,
                ),
            ),
            CatalogModel(
                slug="cohere/command-a-plus",
                display_name="Command A+",
                provider="open_router",
                creator="cohere",
                context_window=192000,
                # Cohere's endpoint refuses prompts over 128K tokens.
                max_input_tokens=128000,
                max_output_tokens=64000,
                price_tier=1,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # Live OpenRouter listing 2026-12-03: Cohere is the only
                # endpoint, $0.30/$1.50 per 1M, cache read $0.15/1M.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=45.0,
                    output_credits_per_1m=225.0,
                    cache_read_credits_per_1m=22.5,
                ),
            ),
            CatalogModel(
                slug="cohere/command-a-reasoning-08-2025",
                display_name="Command A Reasoning 08.2025",
                provider="open_router",
                creator="cohere",
                context_window=256000,
                max_output_tokens=32768,
                price_tier=3,
                # OpenRouter no longer knows this slug (checked 2026-11-30);
                # command-a-03-2025 still serves, as OpenRouter's cohere/command-a.
                is_enabled=False,
                fallback_model_slug="cohere/command-a-03-2025",
                cost=CatalogModelCost(run_credits=6),
            ),
            CatalogModel(
                slug="cohere/command-a-translate-08-2025",
                display_name="Command A Translate 08.2025",
                provider="open_router",
                creator="cohere",
                context_window=128000,
                max_output_tokens=8192,
                price_tier=2,
                # OpenRouter no longer knows this slug (checked 2026-11-30);
                # command-a-03-2025 still serves, as OpenRouter's cohere/command-a.
                is_enabled=False,
                fallback_model_slug="cohere/command-a-03-2025",
                cost=CatalogModelCost(run_credits=3),
            ),
            CatalogModel(
                slug="cohere/command-a-vision-07-2025",
                display_name="Command A Vision 07.2025",
                provider="open_router",
                creator="cohere",
                context_window=128000,
                max_output_tokens=8192,
                price_tier=2,
                # OpenRouter no longer knows this slug (checked 2026-11-30);
                # command-a-03-2025 still serves, as OpenRouter's cohere/command-a.
                is_enabled=False,
                fallback_model_slug="cohere/command-a-03-2025",
                cost=CatalogModelCost(run_credits=3),
            ),
            CatalogModel(
                slug="deepseek/deepseek-chat",
                display_name="DeepSeek Chat",
                provider="open_router",
                creator="deepseek",
                context_window=64000,
                max_output_tokens=2048,
                price_tier=1,
                # OpenRouter 2026-12-02, median of 2 providers (StreamLake):
                # $0.2574/$1.0287 per 1M.
                cost=CatalogModelCost(
                    run_credits=2,
                    input_credits_per_1m=38.61,
                    output_credits_per_1m=154.305,
                ),
            ),
            CatalogModel(
                slug="deepseek/deepseek-r1-0528",
                display_name="DeepSeek R1 0528",
                provider="open_router",
                creator="deepseek",
                context_window=163840,
                max_output_tokens=163840,
                price_tier=1,
                supports_reasoning=True,
                # OpenRouter 2026-12-02, median of 4 providers (SiliconFlow):
                # $0.50/$2.18 per 1M.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=75.0,
                    output_credits_per_1m=327.0,
                ),
            ),
            CatalogModel(
                slug="deepseek/deepseek-v4.1-flash",
                display_name="DeepSeek V4.1 Flash",
                provider="open_router",
                creator="deepseek",
                context_window=1048576,
                supports_image_input=True,
                max_output_tokens=384000,
                price_tier=1,
                supports_reasoning=True,
                # OpenRouter 2026-12-09, median of 28 providers:
                # $0.225/$0.90 per 1M, cache read $0.075.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=33.75,
                    output_credits_per_1m=135.0,
                    cache_read_credits_per_1m=11.25,
                ),
            ),
            CatalogModel(
                slug="deepseek/deepseek-v4-pro-0813",
                display_name="DeepSeek V4 Pro 0813",
                provider="open_router",
                creator="deepseek",
                context_window=1048576,
                max_output_tokens=393216,
                price_tier=2,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # Live OpenRouter listing 2026-12-09: DeepSeek's own endpoint
                # is $0.66/$1.98 per 1M, cache read $0.022/1M; double that
                # on weekdays 01:00-04:00 and 06:00-10:00 UTC. The headline
                # price is one outlier provider's.
                cost=CatalogModelCost(
                    run_credits=2,
                    input_credits_per_1m=99.0,
                    output_credits_per_1m=297.0,
                    cache_read_credits_per_1m=3.3,
                ),
            ),
            CatalogModel(
                slug="google/gemini-2.0-flash-001",
                display_name="Gemini 2.0 Flash 001",
                provider="open_router",
                creator="google",
                context_window=1048576,
                max_output_tokens=8192,
                price_tier=1,
                # Shut down by Google 2026-06-01; no OpenRouter endpoint serves it
                # (checked 2026-11-30). Gemini 3.5 Flash Lite keeps its per-run price.
                is_enabled=False,
                fallback_model_slug="google/gemini-3.5-flash-lite",
                cost=CatalogModelCost(
                    run_credits=1, input_credits_per_1m=15.0, output_credits_per_1m=60.0
                ),
            ),
            CatalogModel(
                slug="google/gemini-2.0-flash-lite-001",
                display_name="Gemini 2.0 Flash Lite 001",
                provider="open_router",
                creator="google",
                context_window=1048576,
                max_output_tokens=8192,
                price_tier=1,
                # Shut down by Google 2026-06-01; no OpenRouter endpoint serves it
                # (checked 2026-11-30).
                is_enabled=False,
                fallback_model_slug="google/gemini-3.1-flash-lite",
                cost=CatalogModelCost(
                    run_credits=1, input_credits_per_1m=11.0, output_credits_per_1m=45.0
                ),
            ),
            CatalogModel(
                slug="google/gemini-2.5-flash",
                display_name="Gemini 2.5 Flash",
                provider="open_router",
                creator="google",
                context_window=1048576,
                max_output_tokens=65535,
                price_tier=1,
                # OpenRouter stops serving it 2026-12-01 (its expiration_date);
                # Google's replacement in the catalog is gemini-3.5-flash-lite.
                is_enabled=False,
                fallback_model_slug="google/gemini-3.5-flash-lite",
                shutdown_at=date(2026, 12, 1),
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=45.0,
                    output_credits_per_1m=375.0,
                ),
            ),
            CatalogModel(
                slug="google/gemini-2.5-flash-lite",
                display_name="Gemini 2.5 Flash Lite",
                provider="open_router",
                creator="google",
                context_window=1048576,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=65535,
                price_tier=1,
                cost=CatalogModelCost(
                    run_credits=1, input_credits_per_1m=15.0, output_credits_per_1m=60.0
                ),
            ),
            CatalogModel(
                slug="google/gemini-2.5-pro",
                display_name="Gemini 2.5 Pro",
                provider="open_router",
                creator="google",
                context_window=1048576,
                max_output_tokens=65536,
                price_tier=2,
                # OpenRouter stops serving it 2026-12-01 (its expiration_date);
                # Google's replacement in the catalog is gemini-3.8-flash.
                is_enabled=False,
                fallback_model_slug="google/gemini-3.8-flash",
                shutdown_at=date(2026, 12, 1),
                cost=CatalogModelCost(
                    run_credits=4,
                    input_credits_per_1m=187.5,
                    output_credits_per_1m=1500.0,
                ),
            ),
            CatalogModel(
                slug="google/gemini-3-flash-preview",
                display_name="Gemini 3 Flash Preview",
                provider="open_router",
                creator="google",
                context_window=1048576,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=65536,
                price_tier=1,
                cost=CatalogModelCost(
                    run_credits=2,
                    input_credits_per_1m=75.0,
                    output_credits_per_1m=450.0,
                ),
            ),
            CatalogModel(
                slug="google/gemini-3.1-flash-lite",
                display_name="Gemini 3.1 Flash Lite",
                provider="open_router",
                creator="google",
                context_window=1048576,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=65536,
                price_tier=1,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=37.5,
                    output_credits_per_1m=225.0,
                    cache_read_credits_per_1m=3.75,
                ),
            ),
            CatalogModel(
                slug="google/gemini-3.1-flash-lite-preview",
                display_name="Gemini 3.1 Flash Lite Preview",
                provider="open_router",
                creator="google",
                context_window=1048576,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=65536,
                price_tier=1,
                supports_reasoning=True,
                # Google deprecated the preview 2026-05-25 (OpenRouter still lists
                # it). The GA model is the same price.
                is_enabled=False,
                fallback_model_slug="google/gemini-3.1-flash-lite",
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=37.5,
                    output_credits_per_1m=225.0,
                ),
            ),
            CatalogModel(
                slug="google/gemini-3.1-pro-preview",
                display_name="Gemini 3.1 Pro Preview",
                provider="open_router",
                creator="google",
                context_window=1048576,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=65536,
                price_tier=2,
                supports_reasoning=True,
                cost=CatalogModelCost(
                    run_credits=5,
                    input_credits_per_1m=300.0,
                    output_credits_per_1m=1800.0,
                ),
            ),
            CatalogModel(
                slug="google/gemini-3.5-flash",
                display_name="Gemini 3.5 Flash",
                provider="open_router",
                creator="google",
                context_window=1048576,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=65536,
                price_tier=2,
                # Google reroutes this endpoint to gemini-3.6-flash (OpenRouter
                # still lists it). Gemini 3.8 Flash is newer and cheaper.
                is_enabled=False,
                fallback_model_slug="google/gemini-3.8-flash",
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                cost=CatalogModelCost(
                    run_credits=4,
                    input_credits_per_1m=225.0,
                    output_credits_per_1m=1350.0,
                    cache_read_credits_per_1m=22.5,
                ),
            ),
            CatalogModel(
                slug="google/gemini-3.5-flash-lite",
                display_name="Gemini 3.5 Flash Lite",
                provider="open_router",
                creator="google",
                context_window=1048576,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=65536,
                price_tier=1,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=45.0,
                    output_credits_per_1m=375.0,
                    cache_read_credits_per_1m=4.5,
                ),
            ),
            CatalogModel(
                slug="google/gemini-3.8-flash",
                display_name="Gemini 3.8 Flash",
                provider="open_router",
                creator="google",
                context_window=1048576,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=65536,
                price_tier=1,
                supports_reasoning=True,
                # OpenRouter 2026-12-02, Google AI Studio's own endpoint:
                # $0.75/$3.75 per 1M.
                cost=CatalogModelCost(
                    run_credits=3,
                    input_credits_per_1m=112.5,
                    output_credits_per_1m=562.5,
                ),
            ),
            CatalogModel(
                slug="google/gemini-4-argon",
                display_name="Gemini 4 Argon",
                provider="open_router",
                creator="google",
                context_window=1048576,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=65536,
                price_tier=3,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # OpenRouter 2026-12-02, Google's own endpoint:
                # $4.00/$20.00 per 1M, cache read $0.20, cache write $0.375.
                cost=CatalogModelCost(
                    run_credits=5,
                    input_credits_per_1m=600.0,
                    output_credits_per_1m=3000.0,
                    cache_read_credits_per_1m=30.0,
                    cache_creation_credits_per_1m=56.25,
                ),
            ),
            CatalogModel(
                slug="google/gemini-4-hydrogen",
                display_name="Gemini 4 Hydrogen",
                provider="open_router",
                creator="google",
                context_window=1048576,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=65536,
                price_tier=2,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # Live OpenRouter listing 2026-11-13: $1.50/$7.50 per Mtok,
                # cache read $0.075/1M, cache write $0.0833/1M.
                cost=CatalogModelCost(
                    run_credits=4,
                    input_credits_per_1m=225.0,
                    output_credits_per_1m=1125.0,
                    cache_read_credits_per_1m=11.25,
                    cache_creation_credits_per_1m=12.5,
                ),
            ),
            CatalogModel(
                slug="google/gemini-helium",
                display_name="Gemini Helium",
                provider="open_router",
                creator="google",
                context_window=1048576,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=65536,
                price_tier=2,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # Live OpenRouter listing 2026-12-18, Google's successor to
                # Gemini 4 Hydrogen: $1.50/$7.50 per Mtok, cache read $0.075/1M.
                cost=CatalogModelCost(
                    run_credits=4,
                    input_credits_per_1m=225.0,
                    output_credits_per_1m=1125.0,
                    cache_read_credits_per_1m=11.25,
                ),
            ),
            CatalogModel(
                slug="google/gemini-4-carbon",
                display_name="Gemini 4 Carbon",
                provider="open_router",
                creator="google",
                context_window=1048576,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=65536,
                price_tier=3,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # OpenRouter 2026-12-02, Google's own endpoint:
                # $4.00/$20.00 per 1M, cache read $0.20, cache write $0.375.
                cost=CatalogModelCost(
                    run_credits=5,
                    input_credits_per_1m=600.0,
                    output_credits_per_1m=3000.0,
                    cache_read_credits_per_1m=30.0,
                    cache_creation_credits_per_1m=56.25,
                ),
            ),
            CatalogModel(
                slug="google/gemini-4-neon",
                display_name="Gemini 4 Neon",
                provider="open_router",
                creator="google",
                context_window=1048576,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=65536,
                price_tier=3,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # Live OpenRouter listing 2026-11-19: $3/$15 per Mtok,
                # cache read $0.15/1M, cache write $0.0833/1M.
                cost=CatalogModelCost(
                    run_credits=8,
                    input_credits_per_1m=450.0,
                    output_credits_per_1m=2250.0,
                    cache_read_credits_per_1m=22.5,
                    cache_creation_credits_per_1m=12.5,
                ),
            ),
            CatalogModel(
                slug="google/gemma-4-31b-it",
                display_name="Gemma 4 31B",
                provider="open_router",
                creator="google",
                context_window=262144,
                supports_image_input=True,
                max_output_tokens=16384,
                price_tier=1,
                # OpenRouter 2026-12-05, median of 13 providers:
                # $0.135/$0.51 per 1M, cache read $0.075.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=20.25,
                    output_credits_per_1m=76.5,
                    cache_read_credits_per_1m=11.25,
                ),
            ),
            CatalogModel(
                slug="gryphe/mythomax-l2-13b",
                display_name="MythoMax L2 13B",
                provider="open_router",
                creator="gryphe",
                context_window=4096,
                max_output_tokens=4096,
                price_tier=1,
                # Released 2023-07 and still served (checked 2026-12-03), but
                # switched off as too old to offer. Ministral 3 8B is a current
                # model near its size: $0.15/$0.15 per 1M vs $0.08/$0.11 on its
                # cheapest route.
                is_enabled=False,
                fallback_model_slug="mistralai/ministral-8b-2512",
                cost=CatalogModelCost(run_credits=1),
            ),
            CatalogModel(
                slug="inclusionai/ling-3.0-flash-vl",
                display_name="Ling 3.0 Flash VL",
                provider="open_router",
                creator="inclusionai",
                context_window=131072,
                supports_image_input=True,
                max_output_tokens=32768,
                price_tier=1,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                supports_parallel_tool_calls=True,
                # Live OpenRouter rate as of 2026-10-17: $0.06/$0.18 per
                # 1M, cache read $0.0042/1M (flagged by
                # check_openrouter_prices.py).
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=9,
                    output_credits_per_1m=27,
                    cache_read_credits_per_1m=0.63,
                ),
            ),
            CatalogModel(
                slug="meta-llama/llama-4-maverick",
                display_name="Llama 4 Maverick",
                provider="open_router",
                creator="meta",
                context_window=1048576,
                supports_image_input=True,
                max_output_tokens=1000000,
                price_tier=1,
                # OpenRouter 2026-12-02, its only provider (Parasail):
                # $0.35/$1.00 per 1M.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=52.5,
                    output_credits_per_1m=150.0,
                ),
            ),
            CatalogModel(
                slug="meta-llama/llama-4-scout",
                display_name="Llama 4 Scout",
                provider="open_router",
                creator="meta",
                context_window=131072,
                supports_image_input=True,
                max_output_tokens=131072,
                price_tier=1,
                cost=CatalogModelCost(
                    run_credits=1, input_credits_per_1m=15.0, output_credits_per_1m=45.0
                ),
            ),
            CatalogModel(
                slug="meta/muse-spark-1.3",
                display_name="Muse Spark 1.3",
                provider="open_router",
                creator="meta",
                context_window=1048576,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=1000000,
                price_tier=1,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                cost=CatalogModelCost(
                    run_credits=3,
                    input_credits_per_1m=187.5,
                    output_credits_per_1m=637.5,
                ),
            ),
            CatalogModel(
                slug="meta/muse-spark-1.3-contributor",
                display_name="Muse Spark 1.3 Contributor",
                provider="open_router",
                creator="meta",
                context_window=1048576,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=1000000,
                price_tier=1,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=15.0,
                    output_credits_per_1m=30.0,
                    cache_read_credits_per_1m=0.3,
                ),
            ),
            CatalogModel(
                slug="meta/muse-glimmer-1.5",
                display_name="Muse Glimmer 1.5",
                provider="open_router",
                creator="meta",
                context_window=1048576,
                supports_image_input=True,
                max_output_tokens=943718,
                price_tier=1,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # Meta's 30B open-weight model. Live OpenRouter listing
                # 2026-12-19 (DeepInfra and Inworld agree): $0.30/$1.20 per
                # Mtok, cache read $0.04/1M.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=45.0,
                    output_credits_per_1m=180.0,
                    cache_read_credits_per_1m=6.0,
                ),
            ),
            CatalogModel(
                slug="meta/muse-spark-open",
                display_name="Muse Spark Open",
                provider="open_router",
                creator="meta",
                context_window=1048576,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=943718,
                price_tier=1,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # Meta list price $1.25/$4.25 per Mtok, cache read $0.15/1M --
                # live OpenRouter listing 2026-10-16 (meta/muse-spark-open).
                cost=CatalogModelCost(
                    run_credits=3,
                    input_credits_per_1m=187.5,
                    output_credits_per_1m=637.5,
                    cache_read_credits_per_1m=22.5,
                ),
            ),
            CatalogModel(
                slug="meta/muse-wonder",
                display_name="Muse Wonder",
                provider="open_router",
                creator="meta",
                context_window=1048576,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=943718,
                price_tier=3,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # Meta list price $4/$20 per Mtok, cache read $0.20/1M --
                # live OpenRouter listing 2026-10-13 (meta/muse-wonder).
                cost=CatalogModelCost(
                    run_credits=11,
                    input_credits_per_1m=600.0,
                    output_credits_per_1m=3000.0,
                    cache_read_credits_per_1m=30.0,
                ),
            ),
            CatalogModel(
                slug="meta/muse-ember",
                display_name="Muse Ember",
                provider="open_router",
                creator="meta",
                context_window=1048576,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=943718,
                price_tier=1,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # Meta list price $0.10/$0.50 per Mtok, cache read
                # $0.004/1M -- live OpenRouter listing 2026-11-10
                # (meta/muse-ember).
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=15.0,
                    output_credits_per_1m=75.0,
                    cache_read_credits_per_1m=0.6,
                ),
            ),
            CatalogModel(
                slug="meta/muse-ember-1.1",
                display_name="Muse Ember 1.1",
                provider="open_router",
                creator="meta",
                context_window=1048576,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=943718,
                price_tier=1,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # Meta list price $0.07/$0.35 per Mtok, cache read
                # $0.002/1M -- live OpenRouter listing 2026-12-22
                # (meta/muse-ember-1.1).
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=10.5,
                    output_credits_per_1m=52.5,
                    cache_read_credits_per_1m=0.3,
                ),
            ),
            CatalogModel(
                slug="microsoft/phi-4",
                display_name="Phi-4",
                provider="open_router",
                creator="microsoft",
                context_window=16384,
                max_output_tokens=16384,
                price_tier=1,
                # OpenRouter's expiration_date is 2026-12-31. Microsoft has no
                # successor there, so the fallback is a current model at its size.
                is_enabled=False,
                fallback_model_slug="xiaomi/mimo-v2.6-flash",
                shutdown_at=date(2026, 12, 31),
                cost=CatalogModelCost(run_credits=1),
            ),
            CatalogModel(
                slug="minimax/minimax-m3.1-flash",
                display_name="MiniMax M3.1 Flash",
                provider="open_router",
                creator="minimax",
                context_window=1048576,
                max_output_tokens=524288,
                price_tier=1,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # Live OpenRouter listing 2026-12-03: MiniMax's own endpoint
                # (and the median of 12) is $0.15/$0.60 per 1M, cache read
                # $0.015/1M; half that off-peak.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=22.5,
                    output_credits_per_1m=90.0,
                    cache_read_credits_per_1m=2.25,
                ),
            ),
            CatalogModel(
                slug="mistralai/codestral-2508",
                display_name="Codestral 2508",
                provider="open_router",
                creator="mistral-ai",
                context_window=256000,
                supports_pdf_input=True,
                price_tier=1,
                # Mistral retires it 2026-12-31 and lists no alternative
                # (https://docs.mistral.ai/getting-started/models/, read
                # 2026-12-10); OpenRouter's expiration_date is the same day.
                # Mistral has no code model left, so it goes to Mistral Small 4
                # ("unifying instruct, reasoning, and coding"), which is cheaper
                # ($0.15/$0.60 per 1M vs $0.30/$0.90) but reads no PDF files: from
                # that day a node that sends one fails, naming the model.
                is_enabled=False,
                fallback_model_slug="mistralai/mistral-small-2603",
                shutdown_at=date(2026, 12, 31),
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=45.0,
                    output_credits_per_1m=135.0,
                ),
            ),
            CatalogModel(
                slug="mistralai/ministral-14b-2512",
                display_name="Ministral 3 14B 2512",
                provider="open_router",
                creator="mistral-ai",
                context_window=262144,
                supports_image_input=True,
                max_output_tokens=209715,
                price_tier=1,
                supports_tools=True,
                supports_json_output=True,
                # Live OpenRouter rate as of 2026-10-06: $0.20/$0.20 per 1M,
                # cache read $0.02/1M.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=30.0,
                    output_credits_per_1m=30.0,
                    cache_read_credits_per_1m=3.0,
                ),
            ),
            CatalogModel(
                slug="mistralai/ministral-8b-2512",
                display_name="Ministral 3 8B 2512",
                provider="open_router",
                creator="mistral-ai",
                context_window=262144,
                supports_image_input=True,
                max_output_tokens=209715,
                price_tier=1,
                supports_tools=True,
                supports_json_output=True,
                # Live OpenRouter rate as of 2026-10-06: $0.15/$0.15 per 1M,
                # cache read $0.015/1M.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=22.5,
                    output_credits_per_1m=22.5,
                    cache_read_credits_per_1m=2.25,
                ),
            ),
            CatalogModel(
                slug="mistralai/ministral-3b-2512",
                display_name="Ministral 3 3B 2512",
                provider="open_router",
                creator="mistral-ai",
                context_window=131072,
                supports_image_input=True,
                max_output_tokens=104857,
                price_tier=1,
                supports_tools=True,
                supports_json_output=True,
                # Live OpenRouter rate as of 2026-10-06: $0.10/$0.10 per 1M,
                # cache read $0.01/1M.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=15.0,
                    output_credits_per_1m=15.0,
                    cache_read_credits_per_1m=1.5,
                ),
            ),
            CatalogModel(
                slug="mistralai/mistral-large-2512",
                display_name="Mistral Large 3 2512",
                provider="open_router",
                creator="mistral-ai",
                context_window=262144,
                supports_image_input=True,
                supports_pdf_input=True,
                price_tier=2,
                # Mistral retires it 2027-04-30, with Mistral Large 4 as the
                # alternative (https://docs.mistral.ai/getting-started/models/,
                # read 2026-12-09). Large 4 reads no PDF files.
                is_enabled=False,
                fallback_model_slug="mistralai/mistral-large-4-0",
                shutdown_at=date(2027, 4, 30),
                # Live OpenRouter rate as of 2026-09-25: $0.50/$1.50 per 1M
                # (dropped from $2.00/$6.00; verified via check_openrouter_prices.py).
                cost=CatalogModelCost(
                    run_credits=2,
                    input_credits_per_1m=75.0,
                    output_credits_per_1m=225.0,
                ),
            ),
            CatalogModel(
                slug="mistralai/mistral-large-4-0",
                display_name="Mistral Large 4",
                provider="open_router",
                creator="mistral-ai",
                context_window=524288,
                supports_image_input=True,
                max_output_tokens=262144,
                price_tier=2,
                # Reasons by default; a small call asks for low effort
                # (``small_call_reasoning``).
                supports_reasoning=True,
                # Live OpenRouter rate as of 2026-10-29: $0.70/$2.10 per 1M
                # on every Mistral route (down from the $1.36/$4.18 seen on
                # 2026-10-21); cache read $0.07; 150 credits per USD.
                cost=CatalogModelCost(
                    run_credits=2,
                    input_credits_per_1m=105.0,
                    output_credits_per_1m=315.0,
                    cache_read_credits_per_1m=10.5,
                ),
            ),
            CatalogModel(
                slug="mistralai/mistral-5-flash",
                display_name="Mistral 5 Flash",
                provider="open_router",
                creator="mistral-ai",
                context_window=1048576,
                supports_image_input=True,
                max_output_tokens=262144,
                price_tier=1,
                # Reasons by default (mandatory on OpenRouter); a small call
                # asks for low effort (``small_call_reasoning``).
                supports_reasoning=True,
                # Live OpenRouter rate as of 2026-12-17: $0.105/$0.30 per 1M, cache read $0.0125.
                # OpenRouter applies a 50% launch discount on the Mistral
                # route, so the list rate may double when it ends; 150 credits
                # per USD.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=15.75,
                    output_credits_per_1m=45.0,
                    cache_read_credits_per_1m=1.875,
                ),
            ),
            CatalogModel(
                slug="mistralai/mistral-5-nano",
                display_name="Mistral 5 Nano",
                provider="open_router",
                creator="mistral-ai",
                context_window=1048576,
                supports_image_input=True,
                max_output_tokens=262144,
                price_tier=1,
                # Reasons by default (mandatory on OpenRouter); a small call
                # asks for low effort (``small_call_reasoning``).
                supports_reasoning=True,
                # Live OpenRouter rate as of 2026-12-17: $0.0525/$0.15 per 1M, cache read $0.00625.
                # OpenRouter applies a 50% launch discount on the Mistral
                # route, so the list rate may double when it ends; 150 credits
                # per USD.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=7.875,
                    output_credits_per_1m=22.5,
                    cache_read_credits_per_1m=0.9375,
                ),
            ),
            CatalogModel(
                slug="mistralai/mistral-medium-3.1",
                display_name="Mistral Medium 3.1",
                provider="open_router",
                creator="mistral-ai",
                context_window=131072,
                price_tier=2,
                # Retired by Mistral 2026-08-31. Medium 3.5 retires too
                # (2027-04-30), so it goes to Mistral Large 4.
                is_enabled=False,
                fallback_model_slug="mistralai/mistral-large-4-0",
                cost=CatalogModelCost(
                    run_credits=2,
                    input_credits_per_1m=60.0,
                    output_credits_per_1m=300.0,
                ),
            ),
            CatalogModel(
                slug="mistralai/mistral-medium-3-5",
                display_name="Mistral Medium 3.5",
                provider="open_router",
                creator="mistral-ai",
                context_window=262144,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=209715,
                price_tier=2,
                # Mistral retires it 2027-04-30, with Mistral Large 4 as the
                # alternative (https://docs.mistral.ai/getting-started/models/,
                # read 2026-12-09; OpenRouter lists no expiration_date). Large 4
                # is newer and cheaper, but reads no PDF files: from that day a
                # node that sends one fails, naming the model, before any call.
                # No Mistral model that reads PDF files stays on past that day.
                is_enabled=False,
                fallback_model_slug="mistralai/mistral-large-4-0",
                shutdown_at=date(2027, 4, 30),
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # Live OpenRouter rate as of 2026-10-06: $1.50/$7.50 per 1M,
                # no cached rate published.
                cost=CatalogModelCost(
                    run_credits=3,
                    input_credits_per_1m=225.0,
                    output_credits_per_1m=1125.0,
                ),
            ),
            CatalogModel(
                slug="mistralai/mistral-small-3.2-24b-instruct",
                display_name="Mistral Small 3.2 24B",
                provider="open_router",
                creator="mistral-ai",
                context_window=131072,
                supports_image_input=True,
                max_output_tokens=131072,
                price_tier=1,
                # Retired by Mistral 2026-07-31 in favour of Small 4.
                is_enabled=False,
                fallback_model_slug="mistralai/mistral-small-2603",
                # OpenRouter 2026-12-02, median of 3 providers (DeepInfra):
                # $0.075/$0.20 per 1M.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=11.25,
                    output_credits_per_1m=30.0,
                ),
            ),
            CatalogModel(
                slug="mistralai/mistral-small-2603",
                display_name="Mistral Small 4",
                provider="open_router",
                creator="mistral-ai",
                context_window=262144,
                supports_image_input=True,
                max_output_tokens=209715,
                price_tier=1,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # Live OpenRouter rate as of 2026-10-06: $0.15/$0.60 per 1M,
                # cache read $0.015/1M.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=22.5,
                    output_credits_per_1m=90.0,
                    cache_read_credits_per_1m=2.25,
                ),
            ),
            CatalogModel(
                slug="moonshotai/kimi-k2-thinking",
                display_name="Kimi K2 Thinking",
                provider="open_router",
                creator="moonshot-ai",
                context_window=262144,
                max_output_tokens=262144,
                price_tier=2,
                # No OpenRouter endpoint serves it (checked 2026-11-30); kimi-k2.6 is
                # the current Kimi at the same per-run price.
                is_enabled=False,
                fallback_model_slug="moonshotai/kimi-k2.6",
                cost=CatalogModelCost(
                    run_credits=2,
                    input_credits_per_1m=90.0,
                    output_credits_per_1m=375.0,
                ),
            ),
            CatalogModel(
                slug="moonshotai/kimi-k2.5",
                display_name="Kimi K2.5",
                provider="open_router",
                creator="moonshot-ai",
                context_window=262144,
                supports_image_input=True,
                max_output_tokens=262144,
                price_tier=1,
                supports_reasoning=True,
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=75,
                    output_credits_per_1m=375,
                    # The dearer of K2.5's two OpenRouter endpoints (Amazon
                    # Bedrock; SiliconFlow is $0.50/$2.50), read 2026-12-03 from
                    # /api/v1/models/moonshotai/kimi-k2.5/endpoints.
                    provider_input_usd_per_1m=0.60,
                    provider_output_usd_per_1m=3.00,
                ),
            ),
            CatalogModel(
                slug="moonshotai/kimi-k2.6",
                display_name="Kimi K2.6",
                provider="open_router",
                creator="moonshot-ai",
                context_window=262144,
                supports_image_input=True,
                max_output_tokens=262144,
                price_tier=2,
                supports_reasoning=True,
                # OpenRouter 2026-12-02, Moonshot AI's own endpoint: $0.95/$4.00 per 1M.
                cost=CatalogModelCost(
                    run_credits=2,
                    input_credits_per_1m=142.5,
                    output_credits_per_1m=600.0,
                    # Provider cost for the failed-lookup fallback: the dearest
                    # K2.6 endpoint on OpenRouter (DeepInfra's priority tier),
                    # read 2026-12-03 from
                    # /api/v1/models/moonshotai/kimi-k2.6/endpoints: no listed
                    # endpoint charges more, so a turn priced here never records
                    # less than it cost. Moonshot's own endpoint ($0.95/$4.00)
                    # isn't the reference: Moonshot retires it by end of Dec 2026.
                    provider_input_usd_per_1m=1.125,
                    provider_output_usd_per_1m=5.25,
                ),
            ),
            CatalogModel(
                slug="moonshotai/kimi-k3",
                display_name="Kimi K3",
                provider="open_router",
                creator="moonshot-ai",
                context_window=1048576,
                supports_image_input=True,
                # OpenRouter publishes no completion cap for K3 (verified
                # live: top_provider.max_completion_tokens = null) — None
                # means "unknown/no published cap"; block runtime falls
                # back to its own 32K default.
                max_output_tokens=None,
                price_tier=3,
                supports_tools=True,
                supports_reasoning=True,
                # Moonshot's premium tier — re-checked live 2026-09-25:
                # the $0.8845/$10.5346 rate this entry was briefly moved to
                # was itself a same-day snapshot that had already drifted;
                # OpenRouter's default route is back to $3.00/$15.00 per
                # Mtok (verified via check_openrouter_prices.py), so this
                # reverts to the pinned $3/$15 rate. Cache read is now
                # live at $0.30/1M (previously unset) so that's authored
                # here for the first time.
                cost=CatalogModelCost(
                    run_credits=9,
                    input_credits_per_1m=450.0,
                    output_credits_per_1m=2250.0,
                    cache_read_credits_per_1m=45.0,
                    provider_input_usd_per_1m=3.00,
                    provider_output_usd_per_1m=15.00,
                ),
            ),
            CatalogModel(
                slug="moonshotai/kimi-k3.1-pro",
                display_name="Kimi K3.1 Pro",
                provider="open_router",
                creator="moonshot-ai",
                context_window=1048576,
                supports_image_input=True,
                max_output_tokens=943718,
                price_tier=3,
                supports_tools=True,
                supports_reasoning=True,
                # Moonshot's K3 successor (multimodal reasoning). OpenRouter's
                # default Moonshot AI route is $2/$10 per Mtok, cache read
                # $0.20/1M -- live listing 2026-10-24. Kimi K3 is untouched.
                cost=CatalogModelCost(
                    run_credits=9,
                    input_credits_per_1m=300.0,
                    output_credits_per_1m=1500.0,
                    cache_read_credits_per_1m=30.0,
                    provider_input_usd_per_1m=2.00,
                    provider_output_usd_per_1m=10.00,
                    provider_cache_read_usd_per_1m=0.20,
                ),
            ),
            CatalogModel(
                slug="moonshotai/kimi-k3.2-flash",
                display_name="Kimi K3.2 Flash",
                provider="open_router",
                creator="moonshot-ai",
                context_window=1048576,
                supports_image_input=True,
                max_output_tokens=943718,
                price_tier=1,
                supports_tools=True,
                supports_reasoning=True,
                # Moonshot AI's own OpenRouter route: $0.30/$1.20 per Mtok,
                # cache read $0.006/1M -- live listing 2026-12-25.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=45.0,
                    output_credits_per_1m=180.0,
                    cache_read_credits_per_1m=0.9,
                    provider_input_usd_per_1m=0.30,
                    provider_output_usd_per_1m=1.20,
                    provider_cache_read_usd_per_1m=0.006,
                ),
            ),
            CatalogModel(
                slug="nousresearch/hermes-3-llama-3.1-405b",
                display_name="Hermes 3 Llama 3.1 405B",
                provider="open_router",
                creator="nous-research",
                context_window=131000,
                max_output_tokens=4096,
                price_tier=1,
                # No OpenRouter endpoint serves it (checked 2026-11-30) and Nous
                # has no successor there; Muse Ember is Meta's current small
                # model, cheaper than Llama 4 Maverick, which has one provider.
                is_enabled=False,
                fallback_model_slug="meta/muse-ember",
                cost=CatalogModelCost(run_credits=1),
            ),
            CatalogModel(
                slug="nousresearch/hermes-3-llama-3.1-70b",
                display_name="Hermes 3 Llama 3.1 70B",
                provider="open_router",
                creator="nous-research",
                context_window=12288,
                max_output_tokens=12288,
                price_tier=1,
                # No OpenRouter endpoint serves it (checked 2026-11-30) and Nous
                # has no successor there; Muse Ember is Meta's current small
                # model, cheaper than Llama 4 Maverick, which has one provider.
                is_enabled=False,
                fallback_model_slug="meta/muse-ember",
                cost=CatalogModelCost(run_credits=1),
            ),
            CatalogModel(
                slug="openai/gpt-oss-120b",
                display_name="GPT-OSS 120B",
                provider="open_router",
                creator="openai",
                context_window=131072,
                max_output_tokens=131072,
                price_tier=1,
                supports_reasoning=True,
                # OpenRouter 2026-12-02, median of 21 providers (BaseTen):
                # $0.10/$0.50 per 1M.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=15.0,
                    output_credits_per_1m=75.0,
                ),
            ),
            CatalogModel(
                slug="openai/gpt-oss-20b",
                display_name="GPT-OSS 20B",
                provider="open_router",
                creator="openai",
                context_window=131072,
                max_output_tokens=32768,
                price_tier=1,
                supports_reasoning=True,
                # OpenRouter 2026-12-02, median of 10 providers (Parasail):
                # $0.03/$0.15 per 1M.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=4.5,
                    output_credits_per_1m=22.5,
                ),
            ),
            CatalogModel(
                slug="perplexity/sonar",
                display_name="Sonar",
                provider="open_router",
                creator="perplexity",
                context_window=127000,
                supports_image_input=True,
                max_output_tokens=8000,
                price_tier=1,
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=150.0,
                    output_credits_per_1m=150.0,
                ),
            ),
            CatalogModel(
                slug="perplexity/sonar-deep-research",
                display_name="Sonar Deep Research",
                provider="open_router",
                creator="perplexity",
                context_window=128000,
                max_output_tokens=16000,
                price_tier=3,
                supports_reasoning=True,
                cost=CatalogModelCost(
                    run_credits=10,
                    input_credits_per_1m=300.0,
                    output_credits_per_1m=1200.0,
                ),
            ),
            CatalogModel(
                slug="perplexity/sonar-pro",
                display_name="Sonar Pro",
                provider="open_router",
                creator="perplexity",
                context_window=200000,
                supports_image_input=True,
                max_output_tokens=8000,
                price_tier=2,
                cost=CatalogModelCost(
                    run_credits=5,
                    input_credits_per_1m=450.0,
                    output_credits_per_1m=2250.0,
                ),
            ),
            CatalogModel(
                slug="perplexity/sonar-reasoning-pro",
                display_name="Sonar Reasoning Pro",
                provider="open_router",
                creator="perplexity",
                context_window=128000,
                supports_image_input=True,
                max_output_tokens=8000,
                price_tier=2,
                supports_reasoning=True,
                cost=CatalogModelCost(
                    run_credits=5,
                    input_credits_per_1m=300.0,
                    output_credits_per_1m=1200.0,
                ),
            ),
            CatalogModel(
                slug="qwen/qwen3-235b-a22b-thinking-2507",
                display_name="Qwen 3 235B A22B Thinking 2507",
                provider="open_router",
                creator="qwen",
                context_window=262144,
                max_output_tokens=262144,
                price_tier=1,
                # No OpenRouter endpoint serves it (checked 2026-11-30); qwen3.8-flash
                # is the current Qwen at the same per-run price.
                is_enabled=False,
                fallback_model_slug="qwen/qwen3.8-flash",
                cost=CatalogModelCost(run_credits=1),
            ),
            CatalogModel(
                slug="qwen/qwen3.8-max-0902",
                display_name="Qwen 3.8 Max (0902)",
                provider="open_router",
                creator="qwen",
                context_window=262144,
                supports_image_input=True,
                max_output_tokens=131072,
                price_tier=2,
                supports_reasoning=True,
                cost=CatalogModelCost(
                    run_credits=5,
                    input_credits_per_1m=300.0,
                    output_credits_per_1m=900.0,
                ),
            ),
            CatalogModel(
                slug="qwen/qwen3.8-flash",
                display_name="Qwen 3.8 Flash",
                provider="open_router",
                creator="qwen",
                context_window=1000000,
                supports_image_input=True,
                max_output_tokens=131072,
                price_tier=1,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # OpenRouter live pricing (Alibaba first-party): $0.15/$0.47
                # per Mtok, $0.016/Mtok cached input, $0.20/Mtok cache write
                # — credit rates at the standard 1.5x margin (verified live
                # 2026-12-12).
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=22.5,
                    output_credits_per_1m=70.5,
                    cache_read_credits_per_1m=2.4,
                    cache_creation_credits_per_1m=30.0,
                ),
            ),
            CatalogModel(
                slug="qwen/qwen4-max",
                display_name="Qwen 4 Max",
                provider="open_router",
                creator="qwen",
                context_window=1000000,
                supports_image_input=True,
                max_output_tokens=393216,
                price_tier=2,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # Live OpenRouter listing 2026-11-17: $1.425/$4.275 per Mtok,
                # cache read $0.07125/1M, cache write $1.78125/1M.
                cost=CatalogModelCost(
                    run_credits=4,
                    input_credits_per_1m=213.75,
                    output_credits_per_1m=641.25,
                    cache_read_credits_per_1m=10.6875,
                    cache_creation_credits_per_1m=267.1875,
                ),
            ),
            CatalogModel(
                slug="qwen/qwen3-coder",
                display_name="Qwen 3 Coder",
                provider="open_router",
                creator="qwen",
                context_window=262144,
                max_output_tokens=262144,
                price_tier=1,
                # OpenRouter 2026-12-02, median of 2 providers (DeepInfra):
                # $0.30/$1.00 per 1M.
                cost=CatalogModelCost(
                    run_credits=9,
                    input_credits_per_1m=45.0,
                    output_credits_per_1m=150.0,
                ),
            ),
            CatalogModel(
                slug="x-ai/grok-3",
                display_name="Grok 3",
                provider="open_router",
                creator="xai",
                context_window=131072,
                max_output_tokens=131072,
                price_tier=2,
                # Retired by xAI 2026-05-15; no OpenRouter endpoint serves it
                # (checked 2026-11-30).
                is_enabled=False,
                fallback_model_slug="x-ai/grok-4.7",
                cost=CatalogModelCost(
                    run_credits=3,
                    input_credits_per_1m=450.0,
                    output_credits_per_1m=2250.0,
                ),
            ),
            CatalogModel(
                slug="x-ai/grok-4",
                display_name="Grok 4",
                provider="open_router",
                creator="xai",
                context_window=256000,
                max_output_tokens=256000,
                price_tier=3,
                # Retired by xAI 2026-05-15; no OpenRouter endpoint serves it
                # (checked 2026-11-30).
                is_enabled=False,
                fallback_model_slug="x-ai/grok-4.7",
                cost=CatalogModelCost(
                    run_credits=9,
                    input_credits_per_1m=450.0,
                    output_credits_per_1m=2250.0,
                ),
            ),
            CatalogModel(
                slug="x-ai/grok-4-fast",
                display_name="Grok 4 Fast",
                provider="open_router",
                creator="xai",
                context_window=2000000,
                max_output_tokens=30000,
                price_tier=1,
                # Retired by xAI 2026-05-15; no OpenRouter endpoint serves it
                # (checked 2026-11-30).
                is_enabled=False,
                fallback_model_slug="x-ai/grok-4.7",
                cost=CatalogModelCost(
                    run_credits=1, input_credits_per_1m=30.0, output_credits_per_1m=75.0
                ),
            ),
            CatalogModel(
                slug="x-ai/grok-4.1-fast",
                display_name="Grok 4.1 Fast",
                provider="open_router",
                creator="xai",
                context_window=2000000,
                max_output_tokens=30000,
                price_tier=1,
                # Retired by xAI 2026-05-15; no OpenRouter endpoint serves it
                # (checked 2026-11-30).
                is_enabled=False,
                fallback_model_slug="x-ai/grok-4.7",
                cost=CatalogModelCost(
                    run_credits=1, input_credits_per_1m=30.0, output_credits_per_1m=75.0
                ),
            ),
            CatalogModel(
                slug="x-ai/grok-4.20",
                display_name="Grok 4.20",
                provider="open_router",
                creator="xai",
                context_window=2000000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=100000,
                price_tier=3,
                cost=CatalogModelCost(
                    run_credits=5,
                    input_credits_per_1m=187.5,
                    output_credits_per_1m=375.0,
                ),
            ),
            CatalogModel(
                slug="x-ai/grok-4.7",
                display_name="Grok 4.7",
                provider="open_router",
                creator="xai",
                context_window=500000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=450000,
                price_tier=3,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                cost=CatalogModelCost(
                    run_credits=5,
                    input_credits_per_1m=300.0,
                    output_credits_per_1m=900.0,
                    cache_read_credits_per_1m=60.0,
                ),
            ),
            CatalogModel(
                slug="x-ai/grok-4.20-multi-agent",
                display_name="Grok 4.20 Multi-Agent",
                provider="open_router",
                creator="xai",
                context_window=2000000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=100000,
                price_tier=3,
                supports_reasoning=True,
                # OpenRouter 2026-12-02, xAI's own endpoint: $1.25/$2.50 per 1M.
                cost=CatalogModelCost(
                    run_credits=5,
                    input_credits_per_1m=187.5,
                    output_credits_per_1m=375.0,
                ),
            ),
            CatalogModel(
                slug="x-ai/grok-code-fast-1",
                display_name="Grok Code Fast 1",
                provider="open_router",
                creator="xai",
                context_window=256000,
                max_output_tokens=10000,
                price_tier=1,
                # Retired by xAI 2026-05-15; no OpenRouter endpoint serves it
                # (checked 2026-11-30).
                is_enabled=False,
                fallback_model_slug="x-ai/grok-4.7",
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=30.0,
                    output_credits_per_1m=225.0,
                ),
            ),
            CatalogModel(
                slug="minimax/minimax-m4",
                display_name="MiniMax M4",
                provider="open_router",
                creator="minimax",
                context_window=1000000,
                max_output_tokens=524288,
                price_tier=2,
                supports_reasoning=True,
                cost=CatalogModelCost(
                    run_credits=3,
                    input_credits_per_1m=120.0,
                    output_credits_per_1m=465.0,
                    cache_read_credits_per_1m=7.5,
                ),
            ),
            CatalogModel(
                slug="xiaomi/mimo-v2.6-pro",
                display_name="MiMo-V2.6-Pro",
                provider="open_router",
                creator="xiaomi",
                supports_tools=True,
                supports_json_output=True,
                context_window=1050000,
                supports_image_input=True,
                max_output_tokens=131072,
                price_tier=1,
                supports_reasoning=True,
                # Live OpenRouter rate as of 2026-09-28: $0.435/$0.87 per 1M,
                # cache read $0.0036/1M. Xiaomi's flagship MiMo-V2.6 reasoning
                # model, released 2026-09-22 (unpriced change from V2.5-Pro).
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=65.25,
                    output_credits_per_1m=130.5,
                    cache_read_credits_per_1m=0.54,
                ),
            ),
            CatalogModel(
                slug="xiaomi/mimo-v2.6-flash",
                display_name="MiMo-V2.6-Flash",
                provider="open_router",
                creator="xiaomi",
                supports_tools=True,
                supports_json_output=True,
                context_window=1048576,
                supports_image_input=True,
                max_output_tokens=131072,
                price_tier=1,
                supports_reasoning=True,
                # Live OpenRouter rate as of 2026-09-28: $0.14/$0.28 per 1M,
                # cache read $0.0028/1M. Xiaomi's cheap high-frequency MiMo-V2.6
                # tier, released 2026-09-22 (unpriced change from V2.5).
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=21.0,
                    output_credits_per_1m=42.0,
                    cache_read_credits_per_1m=0.42,
                ),
            ),
            CatalogModel(
                slug="z-ai/glm-4.6",
                display_name="GLM 4.6",
                provider="open_router",
                creator="z.ai",
                context_window=204800,
                max_output_tokens=204800,
                price_tier=1,
                supports_reasoning=True,
                # OpenRouter 2026-12-02, Z.AI's own endpoint: $0.60/$2.20 per 1M.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=90.0,
                    output_credits_per_1m=330.0,
                ),
            ),
            CatalogModel(
                slug="z-ai/glm-4.6v",
                display_name="GLM 4.6V",
                provider="open_router",
                creator="z.ai",
                context_window=131072,
                supports_image_input=True,
                max_output_tokens=131072,
                price_tier=1,
                supports_reasoning=True,
                # OpenRouter 2026-12-02, Z.AI's own endpoint: $0.30/$0.90 per 1M.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=45.0,
                    output_credits_per_1m=135.0,
                ),
            ),
            CatalogModel(
                slug="z-ai/glm-4.7",
                display_name="GLM 4.7",
                provider="open_router",
                creator="z.ai",
                context_window=202752,
                max_output_tokens=65535,
                price_tier=1,
                supports_reasoning=True,
                # OpenRouter 2026-12-02, Z.AI's own endpoint: $0.60/$2.20 per 1M.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=90.0,
                    output_credits_per_1m=330.0,
                ),
            ),
            CatalogModel(
                slug="z-ai/glm-4.7-flash",
                display_name="GLM 4.7 Flash",
                provider="open_router",
                creator="z.ai",
                context_window=202752,
                max_output_tokens=202752,
                price_tier=1,
                supports_reasoning=True,
                # OpenRouter 2026-12-02, its only provider (Cloudflare):
                # $0.0605/$0.40 per 1M.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=9.075,
                    output_credits_per_1m=60.0,
                ),
            ),
            CatalogModel(
                slug="z-ai/glm-5",
                display_name="GLM 5",
                provider="open_router",
                creator="z.ai",
                context_window=80000,
                max_output_tokens=80000,
                price_tier=2,
                supports_reasoning=True,
                # OpenRouter 2026-12-02, Z.AI's own endpoint: $1.00/$3.20 per 1M.
                cost=CatalogModelCost(
                    run_credits=2,
                    input_credits_per_1m=150.0,
                    output_credits_per_1m=480.0,
                ),
            ),
            CatalogModel(
                slug="z-ai/glm-5-turbo",
                display_name="GLM 5 Turbo",
                provider="open_router",
                creator="z.ai",
                context_window=202752,
                max_output_tokens=131072,
                price_tier=3,
                supports_reasoning=True,
                # OpenRouter 2026-12-02, Z.AI's own endpoint: $1.20/$4.00 per 1M.
                cost=CatalogModelCost(
                    run_credits=4,
                    input_credits_per_1m=180.0,
                    output_credits_per_1m=600.0,
                ),
            ),
            CatalogModel(
                slug="z-ai/glm-5v-turbo",
                display_name="GLM 5V Turbo",
                provider="open_router",
                creator="z.ai",
                context_window=202752,
                supports_image_input=True,
                max_output_tokens=131072,
                price_tier=3,
                supports_reasoning=True,
                # OpenRouter 2026-12-02, Z.AI's own endpoint: $1.20/$4.00 per 1M.
                cost=CatalogModelCost(
                    run_credits=4,
                    input_credits_per_1m=180.0,
                    output_credits_per_1m=600.0,
                ),
            ),
            CatalogModel(
                slug="z-ai/glm-5.3",
                display_name="GLM 5.3",
                provider="open_router",
                creator="z.ai",
                context_window=1048575,
                max_output_tokens=943717,
                price_tier=3,
                supports_reasoning=True,
                # OpenRouter 2026-12-02, Z.AI's own endpoint: $1.40/$4.40 per 1M.
                cost=CatalogModelCost(
                    run_credits=5,
                    input_credits_per_1m=210.0,
                    output_credits_per_1m=660.0,
                ),
            ),
            CatalogModel(
                slug="z-ai/glm-5.4",
                display_name="GLM 5.4",
                provider="open_router",
                creator="z.ai",
                context_window=1048576,
                supports_image_input=True,
                max_output_tokens=131072,
                price_tier=3,
                cost=CatalogModelCost(
                    run_credits=5,
                    input_credits_per_1m=210.0,
                    output_credits_per_1m=660.0,
                    cache_read_credits_per_1m=39.0,
                ),
            ),
            CatalogModel(
                slug="z-ai/glm-5.3-flash",
                display_name="GLM 5.3 Flash",
                provider="open_router",
                creator="z.ai",
                context_window=1048576,
                max_output_tokens=131072,
                price_tier=1,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                # Live OpenRouter listing 2026-12-03: Z.AI's own endpoint is
                # $0.15/$0.50 per 1M, cache read $0.03/1M (median of 37:
                # $0.14/$0.50).
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=22.5,
                    output_credits_per_1m=75.0,
                    cache_read_credits_per_1m=4.5,
                ),
            ),
            # ----- OpenAI -----
            CatalogModel(
                slug="gpt-4.1-2025-04-14",
                display_name="GPT-4.1",
                provider="openai",
                creator="openai",
                context_window=1047576,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=32768,
                price_tier=1,
                # OpenAI shuts it down 2027-01-14; its listed replacement is gpt-6-luna.
                is_enabled=False,
                fallback_model_slug="gpt-6-luna",
                shutdown_at=date(2027, 1, 14),
                cost=CatalogModelCost(
                    run_credits=2,
                    input_credits_per_1m=300.0,
                    output_credits_per_1m=1200.0,
                ),
            ),
            CatalogModel(
                slug="gpt-4.1-mini-2025-04-14",
                display_name="GPT-4.1 Mini",
                provider="openai",
                creator="openai",
                context_window=1047576,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=32768,
                price_tier=1,
                # OpenAI shuts it down 2027-01-14; its listed replacement is gpt-6-luna.
                is_enabled=False,
                fallback_model_slug="gpt-6-luna",
                shutdown_at=date(2027, 1, 14),
                # OpenAI list price $0.40/$1.60 per Mtok, cached input $0.10;
                # GPT-4.1 mini bills nothing for writing the cache.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=60.0,
                    output_credits_per_1m=240.0,
                    provider_input_usd_per_1m=0.40,
                    provider_output_usd_per_1m=1.60,
                    provider_cache_read_usd_per_1m=0.10,
                    provider_cache_creation_usd_per_1m=0.0,
                ),
            ),
            CatalogModel(
                slug="gpt-4o",
                display_name="GPT-4o",
                provider="openai",
                creator="openai",
                context_window=128000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=16384,
                price_tier=2,
                # OpenAI shuts it down 2027-01-14; its listed replacement is gpt-6-luna.
                is_enabled=False,
                fallback_model_slug="gpt-6-luna",
                shutdown_at=date(2027, 1, 14),
                cost=CatalogModelCost(
                    run_credits=3,
                    input_credits_per_1m=375.0,
                    output_credits_per_1m=1500.0,
                    provider_input_usd_per_1m=2.50,
                    provider_output_usd_per_1m=10.00,
                    provider_cache_read_usd_per_1m=1.25,
                    provider_cache_creation_usd_per_1m=0.00,
                ),
            ),
            CatalogModel(
                slug="gpt-4o-mini",
                display_name="GPT-4o Mini",
                provider="openai",
                creator="openai",
                context_window=128000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=16384,
                price_tier=1,
                # OpenAI shuts it down 2027-01-14; its listed replacement is gpt-6-luna.
                is_enabled=False,
                fallback_model_slug="gpt-6-luna",
                shutdown_at=date(2027, 1, 14),
                cost=CatalogModelCost(
                    run_credits=1, input_credits_per_1m=23.0, output_credits_per_1m=90.0
                ),
            ),
            CatalogModel(
                slug="gpt-5-2025-08-07",
                display_name="GPT-5",
                provider="openai",
                creator="openai",
                context_window=400000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=128000,
                price_tier=1,
                # OpenAI shuts it down 2026-12-11; listed replacement gpt-6.1-sol.
                is_enabled=False,
                fallback_model_slug="gpt-6.1-sol",
                shutdown_at=date(2026, 12, 11),
                # OpenAI list price $1.25/$10 per Mtok, cached input $0.125;
                # GPT-5 bills nothing for writing the cache.
                cost=CatalogModelCost(
                    run_credits=2,
                    input_credits_per_1m=188.0,
                    output_credits_per_1m=1500.0,
                    provider_input_usd_per_1m=1.25,
                    provider_output_usd_per_1m=10.00,
                    provider_cache_read_usd_per_1m=0.125,
                    provider_cache_creation_usd_per_1m=0.0,
                ),
            ),
            CatalogModel(
                slug="gpt-5-chat-latest",
                display_name="GPT-5 Chat Latest",
                provider="openai",
                creator="openai",
                context_window=400000,
                max_output_tokens=16384,
                price_tier=2,
                # Shut down by OpenAI 2026-07-23 (listed replacement gpt-5.6-sol).
                # Graphs move unasked at boot, so to the current model at its
                # price instead.
                is_enabled=False,
                fallback_model_slug="gpt-6.1-sol",
                cost=CatalogModelCost(
                    run_credits=5,
                    input_credits_per_1m=188.0,
                    output_credits_per_1m=1500.0,
                ),
            ),
            CatalogModel(
                slug="gpt-5-mini-2025-08-07",
                display_name="GPT-5 Mini",
                provider="openai",
                creator="openai",
                context_window=400000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=128000,
                price_tier=1,
                # OpenAI shuts it down 2026-12-11; listed replacement gpt-6.1-terra.
                is_enabled=False,
                fallback_model_slug="gpt-6.1-terra",
                shutdown_at=date(2026, 12, 11),
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=38.0,
                    output_credits_per_1m=300.0,
                ),
            ),
            CatalogModel(
                slug="gpt-5-nano-2025-08-07",
                display_name="GPT-5 Nano",
                provider="openai",
                creator="openai",
                context_window=400000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=128000,
                price_tier=1,
                # OpenAI shuts it down 2026-12-11; listed replacement gpt-6-luna.
                is_enabled=False,
                fallback_model_slug="gpt-6-luna",
                shutdown_at=date(2026, 12, 11),
                cost=CatalogModelCost(
                    run_credits=1, input_credits_per_1m=8.0, output_credits_per_1m=60.0
                ),
            ),
            CatalogModel(
                slug="gpt-5.1-2025-11-13",
                display_name="GPT-5.1",
                provider="openai",
                creator="openai",
                context_window=400000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=128000,
                price_tier=2,
                # OpenAI shuts it down 2027-04-01 and lists gpt-6.2-sol; gpt-6.1-sol
                # costs the same and has its least reasoning effort set (providers.py).
                is_enabled=False,
                fallback_model_slug="gpt-6.1-sol",
                shutdown_at=date(2027, 4, 1),
                cost=CatalogModelCost(
                    run_credits=5,
                    input_credits_per_1m=188.0,
                    output_credits_per_1m=1500.0,
                ),
            ),
            CatalogModel(
                slug="gpt-5.2-2025-12-11",
                display_name="GPT-5.2",
                provider="openai",
                creator="openai",
                context_window=400000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=128000,
                price_tier=3,
                cost=CatalogModelCost(
                    run_credits=6,
                    input_credits_per_1m=263.0,
                    output_credits_per_1m=2100.0,
                ),
            ),
            CatalogModel(
                slug="o4-mini",
                display_name="O4 Mini",
                provider="openai",
                creator="openai",
                context_window=200000,
                max_output_tokens=100000,
                price_tier=2,
                # Shut down by OpenAI 2026-10-23 (listed replacement gpt-5.6-terra).
                # Graphs move unasked at boot, so to the current model at its
                # price instead.
                is_enabled=False,
                fallback_model_slug="gpt-6.1-terra",
                cost=CatalogModelCost(
                    run_credits=2,
                    input_credits_per_1m=165.0,
                    output_credits_per_1m=660.0,
                ),
            ),
            CatalogModel(
                slug="o3-pro",
                display_name="O3 Pro",
                provider="openai",
                creator="openai",
                context_window=200000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=100000,
                price_tier=3,
                # OpenAI shuts it down 2026-12-11; listed replacement gpt-6.1-sol
                # in pro reasoning mode, which no block requests.
                is_enabled=False,
                fallback_model_slug="gpt-6.1-sol",
                shutdown_at=date(2026, 12, 11),
                cost=CatalogModelCost(
                    run_credits=30,
                    input_credits_per_1m=3000.0,
                    output_credits_per_1m=12000.0,
                ),
            ),
            CatalogModel(
                slug="o1",
                display_name="O1",
                provider="openai",
                creator="openai",
                context_window=200000,
                max_output_tokens=100000,
                price_tier=3,
                # Shut down by OpenAI 2026-10-23; listed replacement gpt-5.6-sol.
                is_enabled=False,
                fallback_model_slug="gpt-5.6-sol",
                cost=CatalogModelCost(
                    run_credits=16,
                    input_credits_per_1m=2250.0,
                    output_credits_per_1m=9000.0,
                ),
            ),
            CatalogModel(
                slug="o1-mini",
                display_name="O1 Mini",
                provider="openai",
                creator="openai",
                context_window=128000,
                max_output_tokens=65536,
                price_tier=2,
                # Shut down by OpenAI 2025-10-27. Its listed replacement, o4-mini,
                # shut down 2026-10-23, so this follows o4-mini to gpt-6.1-terra.
                is_enabled=False,
                fallback_model_slug="gpt-6.1-terra",
                cost=CatalogModelCost(
                    run_credits=2,
                    input_credits_per_1m=165.0,
                    output_credits_per_1m=660.0,
                ),
            ),
            CatalogModel(
                slug="gpt-6-astra",
                display_name="GPT-6 Astra",
                provider="openai",
                creator="openai",
                context_window=1050000,
                supports_image_input=True,
                supports_pdf_input=True,
                # OpenAI bills prompts above 272K input tokens at $20/$75,
                # above these credits, so the blocks stop there.
                max_input_tokens=272000,
                max_output_tokens=128000,
                # $10/1M in, $50/1M out — OpenAI list price at launch,
                # credited at the catalog's standard usd_per_1m x 150
                # factor (same factor every other entry in this file
                # uses, e.g. claude-sonnet-5: $2 -> 300). At 1500 input
                # credits this is 2x the highest tier-2 model in the
                # catalog, so it's filed as tier 3 to keep the picker's
                # price badge accurate.
                price_tier=3,
                cost=CatalogModelCost(
                    run_credits=20,
                    input_credits_per_1m=1500.0,
                    output_credits_per_1m=7500.0,
                ),
            ),
            CatalogModel(
                slug="gpt-6-sol",
                display_name="GPT-6 Sol",
                provider="openai",
                creator="openai",
                context_window=1050000,
                supports_image_input=True,
                supports_pdf_input=True,
                # OpenAI bills prompts above 272K input tokens at $4/$15,
                # above these credits, so the blocks stop there.
                max_input_tokens=272000,
                max_output_tokens=128000,
                # $2/1M in, $10/1M out — the cost-efficient high-end tier
                # below flagship Astra, live OpenRouter rate as of
                # 2026-09-22. Filed as tier 2 like the prior generation's
                # Sol tier (gpt-5.6-sol).
                price_tier=2,
                cost=CatalogModelCost(
                    run_credits=4,
                    input_credits_per_1m=300.0,
                    output_credits_per_1m=1500.0,
                ),
            ),
            CatalogModel(
                slug="gpt-6.1-sol",
                display_name="GPT-6.1 Sol",
                provider="openai",
                creator="openai",
                context_window=1050000,
                supports_image_input=True,
                supports_pdf_input=True,
                # OpenAI bills prompts above 272K input tokens at $4/$15,
                # above these credits, so the blocks stop there.
                max_input_tokens=272000,
                max_output_tokens=128000,
                # $2/1M in, $10/1M out — same list price as gpt-6-sol,
                # live OpenRouter rate as of 2026-09-30. Tier 2 like
                # gpt-6-sol.
                price_tier=2,
                cost=CatalogModelCost(
                    run_credits=4,
                    input_credits_per_1m=300.0,
                    output_credits_per_1m=1500.0,
                    cache_read_credits_per_1m=15.0,
                ),
            ),
            CatalogModel(
                slug="gpt-6.2-sol",
                display_name="GPT-6.2 Sol",
                provider="openai",
                creator="openai",
                # Capped at the 272K base-price tier: OpenAI bills prompts
                # above 272K at $4/$15 and the catalog has no tiered
                # billing, so a larger window would under-bill.
                context_window=272000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=128000,
                # $2/1M in, $10/1M out, $0.10/1M cache read -- live
                # OpenRouter rate as of 2026-11-18, same list price as
                # gpt-6.1-sol (which stays listed and remains the default
                # until Codex advertises this model). Tier 2 like gpt-6.1-sol.
                price_tier=2,
                cost=CatalogModelCost(
                    run_credits=4,
                    input_credits_per_1m=300.0,
                    output_credits_per_1m=1500.0,
                    cache_read_credits_per_1m=15.0,
                ),
            ),
            CatalogModel(
                slug="gpt-6.1-terra",
                display_name="GPT-6.1 Terra",
                provider="openai",
                creator="openai",
                context_window=1050000,
                supports_image_input=True,
                supports_pdf_input=True,
                # OpenAI bills prompts above 272K input tokens at $2/$7.50,
                # above these credits, so the blocks stop there.
                max_input_tokens=272000,
                max_output_tokens=128000,
                # $1/1M in, $5/1M out, $0.05/1M cache read -- live
                # OpenRouter rate as of 2026-10-27. Mid tier between
                # gpt-6-luna and gpt-6.1-sol; gpt-5.6-terra stays listed.
                price_tier=2,
                cost=CatalogModelCost(
                    run_credits=2,
                    input_credits_per_1m=150.0,
                    output_credits_per_1m=750.0,
                    cache_read_credits_per_1m=7.5,
                ),
            ),
            CatalogModel(
                slug="gpt-6.2-astra",
                display_name="GPT-6.2 Astra",
                provider="openai",
                creator="openai",
                # Capped at the 272K base-price tier: OpenAI bills prompts
                # above 272K at $16/$60 and the catalog has no tiered
                # billing, so a larger window would under-bill.
                context_window=272000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=128000,
                # $8/1M in, $40/1M out, $0.40/1M cache read -- live
                # OpenRouter rate as of 2026-11-17. Cheaper successor to
                # gpt-6-astra (which stays listed). Tier 3 like gpt-6-astra.
                price_tier=3,
                cost=CatalogModelCost(
                    run_credits=16,
                    input_credits_per_1m=1200.0,
                    output_credits_per_1m=6000.0,
                    cache_read_credits_per_1m=60.0,
                ),
            ),
            CatalogModel(
                slug="gpt-6.3-astra",
                display_name="GPT-6.3 Astra",
                provider="openai",
                creator="openai",
                context_window=1050000,
                supports_image_input=True,
                supports_pdf_input=True,
                # OpenAI bills prompts above 272K input tokens at $16/$60,
                # above these credits, so the blocks stop there.
                max_input_tokens=272000,
                max_output_tokens=128000,
                # $8/1M in, $40/1M out, $0.40/1M cache read -- live
                # OpenRouter rate as of 2026-12-12, same price as
                # gpt-6.2-astra (which stays listed). Tier 3 like it.
                price_tier=3,
                cost=CatalogModelCost(
                    run_credits=16,
                    input_credits_per_1m=1200.0,
                    output_credits_per_1m=6000.0,
                    cache_read_credits_per_1m=60.0,
                ),
            ),
            CatalogModel(
                slug="gpt-6-luna",
                display_name="GPT-6 Luna",
                provider="openai",
                creator="openai",
                context_window=1050000,
                supports_image_input=True,
                supports_pdf_input=True,
                # OpenAI bills prompts above 272K input tokens at $0.20/$0.75,
                # above these credits, so the blocks stop there.
                max_input_tokens=272000,
                max_output_tokens=128000,
                # $0.10/1M in, $0.50/1M out — the fast, cheapest GPT-6
                # tier, live OpenRouter rate as of 2026-09-22.
                price_tier=1,
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=15.0,
                    output_credits_per_1m=75.0,
                    provider_input_usd_per_1m=0.10,
                    provider_output_usd_per_1m=0.50,
                    provider_cache_read_usd_per_1m=0.01,
                    provider_cache_creation_usd_per_1m=0.125,
                ),
            ),
            CatalogModel(
                slug="gpt-5.6-sol",
                display_name="GPT-5.6 Sol",
                provider="openai",
                creator="openai",
                context_window=1050000,
                supports_image_input=True,
                supports_pdf_input=True,
                # OpenAI bills prompts above 272K input tokens at $10/$45,
                # above these credits, so the blocks stop there.
                max_input_tokens=272000,
                max_output_tokens=128000,
                price_tier=2,
                cost=CatalogModelCost(
                    run_credits=10,
                    input_credits_per_1m=750.0,
                    output_credits_per_1m=4500.0,
                ),
            ),
            CatalogModel(
                slug="gpt-5.6-terra",
                display_name="GPT-5.6 Terra",
                provider="openai",
                creator="openai",
                context_window=1050000,
                supports_image_input=True,
                supports_pdf_input=True,
                # OpenAI bills prompts above 272K input tokens at $4/$18,
                # above these credits, so the blocks stop there.
                max_input_tokens=272000,
                max_output_tokens=128000,
                price_tier=2,
                is_recommended=True,
                # OpenAI list price $2/$12 per 1M (developers.openai.com
                # pricing page, read 2026-12-02); flat tier as gpt-6-sol.
                cost=CatalogModelCost(
                    run_credits=4,
                    input_credits_per_1m=300.0,
                    output_credits_per_1m=1800.0,
                ),
            ),
            CatalogModel(
                slug="gpt-5.6-luna",
                display_name="GPT-5.6 Luna",
                provider="openai",
                creator="openai",
                context_window=1050000,
                supports_image_input=True,
                supports_pdf_input=True,
                # OpenAI bills prompts above 272K input tokens at $0.40/$1.80,
                # above these credits, so the blocks stop there.
                max_input_tokens=272000,
                max_output_tokens=128000,
                price_tier=1,
                # OpenAI list price $0.20/$1.20 per 1M (developers.openai.com
                # pricing page, read 2026-12-02); flat tier as gpt-5.4-nano.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=30.0,
                    output_credits_per_1m=180.0,
                ),
            ),
            CatalogModel(
                slug="gpt-5.5-2026-04-23",
                display_name="GPT-5.5",
                provider="openai",
                creator="openai",
                context_window=1050000,
                supports_image_input=True,
                supports_pdf_input=True,
                # OpenAI bills prompts above 272K input tokens at $10/$45,
                # above these credits, so the blocks stop there.
                max_input_tokens=272000,
                max_output_tokens=128000,
                price_tier=2,
                cost=CatalogModelCost(
                    run_credits=10,
                    input_credits_per_1m=750.0,
                    output_credits_per_1m=4500.0,
                ),
            ),
            CatalogModel(
                slug="gpt-5.5-pro",
                display_name="GPT-5.5 Pro",
                provider="openai",
                creator="openai",
                context_window=1050000,
                supports_image_input=True,
                supports_pdf_input=True,
                # OpenAI bills prompts above 272K input tokens at $60/$270,
                # above these credits, so the blocks stop there.
                max_input_tokens=272000,
                max_output_tokens=128000,
                price_tier=3,
                cost=CatalogModelCost(
                    run_credits=60,
                    input_credits_per_1m=4500.0,
                    output_credits_per_1m=27000.0,
                ),
            ),
            CatalogModel(
                slug="gpt-5.4-2026-03-05",
                display_name="GPT-5.4",
                provider="openai",
                creator="openai",
                context_window=1050000,
                supports_image_input=True,
                supports_pdf_input=True,
                # OpenAI bills prompts above 272K input tokens at $5/$22.50,
                # above these credits, so the blocks stop there.
                max_input_tokens=272000,
                max_output_tokens=128000,
                price_tier=2,
                cost=CatalogModelCost(
                    run_credits=6,
                    input_credits_per_1m=375.0,
                    output_credits_per_1m=2250.0,
                ),
            ),
            CatalogModel(
                slug="gpt-5.4-mini-2026-03-17",
                display_name="GPT-5.4 Mini",
                provider="openai",
                creator="openai",
                context_window=400000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=128000,
                price_tier=1,
                cost=CatalogModelCost(
                    run_credits=2,
                    input_credits_per_1m=113.0,
                    output_credits_per_1m=675.0,
                ),
            ),
            CatalogModel(
                slug="gpt-5.4-nano-2026-03-17",
                display_name="GPT-5.4 Nano",
                provider="openai",
                creator="openai",
                context_window=400000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=128000,
                price_tier=1,
                # OpenAI shuts it down 2027-04-01; its listed replacement is gpt-6-luna.
                is_enabled=False,
                fallback_model_slug="gpt-6-luna",
                shutdown_at=date(2027, 4, 1),
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=30.0,
                    output_credits_per_1m=188.0,
                ),
            ),
            CatalogModel(
                slug="gpt-5.4-pro",
                display_name="GPT-5.4 Pro",
                provider="openai",
                creator="openai",
                context_window=1050000,
                supports_image_input=True,
                supports_pdf_input=True,
                # OpenAI bills prompts above 272K input tokens at $60/$270,
                # above these credits, so the blocks stop there.
                max_input_tokens=272000,
                max_output_tokens=128000,
                price_tier=3,
                cost=CatalogModelCost(
                    run_credits=60,
                    input_credits_per_1m=4500.0,
                    output_credits_per_1m=27000.0,
                ),
            ),
            CatalogModel(
                slug="gpt-5.3-chat-latest",
                display_name="GPT-5.3",
                provider="openai",
                creator="openai",
                context_window=128000,
                max_output_tokens=16384,
                price_tier=2,
                # Shut down by OpenAI 2026-08-10 (listed replacement gpt-5.6-sol).
                # Graphs move unasked at boot, so to the current model at its
                # price instead.
                is_enabled=False,
                fallback_model_slug="gpt-6.1-sol",
                cost=CatalogModelCost(
                    run_credits=5,
                    input_credits_per_1m=263.0,
                    output_credits_per_1m=2100.0,
                ),
            ),
            CatalogModel(
                slug="gpt-5.3-codex",
                display_name="GPT-5.3 Codex",
                provider="openai",
                creator="openai",
                context_window=400000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=128000,
                price_tier=2,
                cost=CatalogModelCost(
                    run_credits=5,
                    input_credits_per_1m=263.0,
                    output_credits_per_1m=2100.0,
                ),
            ),
            CatalogModel(
                slug="gpt-5.2-pro",
                display_name="GPT-5.2 Pro",
                provider="openai",
                creator="openai",
                context_window=400000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=128000,
                price_tier=3,
                cost=CatalogModelCost(
                    run_credits=60,
                    input_credits_per_1m=3150.0,
                    output_credits_per_1m=25200.0,
                ),
            ),
            CatalogModel(
                slug="gpt-5.1-codex",
                display_name="GPT-5.1 Codex",
                provider="openai",
                creator="openai",
                context_window=400000,
                supports_image_input=True,
                max_output_tokens=128000,
                price_tier=2,
                # Shut down by OpenAI 2026-07-23 (listed replacement gpt-5.6-sol).
                # Graphs move unasked at boot, so to the current model at its
                # price instead.
                is_enabled=False,
                fallback_model_slug="gpt-6.1-sol",
                cost=CatalogModelCost(
                    run_credits=5,
                    input_credits_per_1m=188.0,
                    output_credits_per_1m=1500.0,
                ),
            ),
            CatalogModel(
                slug="gpt-5-pro",
                display_name="GPT-5 Pro",
                provider="openai",
                creator="openai",
                context_window=400000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=128000,
                price_tier=3,
                # OpenAI shuts it down 2026-12-11; listed replacement gpt-6.1-sol
                # in pro reasoning mode, which no block requests.
                is_enabled=False,
                fallback_model_slug="gpt-6.1-sol",
                shutdown_at=date(2026, 12, 11),
                cost=CatalogModelCost(
                    run_credits=60,
                    input_credits_per_1m=2250.0,
                    output_credits_per_1m=18000.0,
                ),
            ),
            CatalogModel(
                slug="gpt-4.1-nano",
                display_name="GPT-4.1 Nano",
                provider="openai",
                creator="openai",
                context_window=1047576,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=32768,
                price_tier=1,
                # Shut down by OpenAI 2026-10-23 (listed replacement gpt-5.6-luna).
                # Graphs move unasked at boot, so to the current model at its
                # price instead.
                is_enabled=False,
                fallback_model_slug="gpt-6-luna",
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=15.0,
                    output_credits_per_1m=60.0,
                ),
            ),
            CatalogModel(
                slug="o3-2025-04-16",
                display_name="O3",
                provider="openai",
                creator="openai",
                context_window=200000,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=100000,
                price_tier=2,
                # OpenAI shuts it down 2026-12-11; listed replacement gpt-6.1-sol.
                is_enabled=False,
                fallback_model_slug="gpt-6.1-sol",
                shutdown_at=date(2026, 12, 11),
                cost=CatalogModelCost(
                    run_credits=4,
                    input_credits_per_1m=300.0,
                    output_credits_per_1m=1200.0,
                ),
            ),
            CatalogModel(
                slug="o3-mini",
                display_name="O3 Mini",
                provider="openai",
                creator="openai",
                context_window=200000,
                max_output_tokens=100000,
                price_tier=1,
                # Shut down by OpenAI 2026-10-23 (listed replacement gpt-5.6-sol).
                # Graphs move unasked at boot, so to the current model at its
                # price instead.
                is_enabled=False,
                fallback_model_slug="gpt-6.1-terra",
                cost=CatalogModelCost(
                    run_credits=2,
                    input_credits_per_1m=165.0,
                    output_credits_per_1m=660.0,
                ),
            ),
            # ----- Sakana AI -----
            CatalogModel(
                slug="sakana/fugu-ultra-v2",
                display_name="Fugu Ultra v2",
                provider="open_router",
                creator="sakana",
                context_window=1048576,
                supports_image_input=True,
                supports_pdf_input=True,
                max_output_tokens=1048576,
                price_tier=3,
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=750.0,
                    output_credits_per_1m=4500.0,
                    cache_read_credits_per_1m=75.0,
                ),
            ),
            # ----- Inception Labs -----
            CatalogModel(
                slug="inception/mercury-2.5",
                display_name="Mercury 2.5",
                provider="open_router",
                creator="inception",
                context_window=260000,
                max_output_tokens=65536,
                price_tier=1,
                # No OpenRouter endpoint serves it, and no Inception model is left
                # there (checked 2026-12-02). Fallback: a current fast, cheap model.
                is_enabled=False,
                fallback_model_slug="xiaomi/mimo-v2.6-flash",
                supports_tools=True,
                supports_json_output=True,
                supports_reasoning=True,
                supports_parallel_tool_calls=True,
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=6.0,
                    output_credits_per_1m=22.5,
                    cache_read_credits_per_1m=0.6,
                ),
            ),
            # ----- Tencent -----
            CatalogModel(
                slug="tencent/hy4-preview",
                display_name="Hy4 Preview",
                provider="open_router",
                creator="tencent",
                context_window=1048576,
                max_output_tokens=64000,
                price_tier=2,
                supports_tools=True,
                supports_reasoning=True,
                # OpenRouter live pricing (fp8 endpoint): $0.834/$2.501 per
                # Mtok, $0.042/Mtok cached input — credit rates at the
                # standard 1.5x margin (verified live 2026-09-21).
                cost=CatalogModelCost(
                    run_credits=2,
                    input_credits_per_1m=125.1,
                    output_credits_per_1m=375.15,
                    cache_read_credits_per_1m=6.3,
                    provider_input_usd_per_1m=0.834,
                    provider_output_usd_per_1m=2.501,
                ),
            ),
            CatalogModel(
                slug="tencent/hy4",
                display_name="Hy4",
                provider="open_router",
                creator="tencent",
                context_window=1048576,
                supports_image_input=True,
                max_output_tokens=65536,
                price_tier=2,
                supports_tools=True,
                supports_reasoning=True,
                # OpenRouter live pricing (Tencent fp4 endpoint): $0.417/$1.2505
                # per Mtok, $0.021/Mtok cached input, credit rates at the
                # standard 1.5x margin (verified live 2026-11-04).
                cost=CatalogModelCost(
                    run_credits=2,
                    input_credits_per_1m=62.55,
                    output_credits_per_1m=187.575,
                    cache_read_credits_per_1m=3.15,
                    provider_input_usd_per_1m=0.417,
                    provider_output_usd_per_1m=1.2505,
                ),
            ),
            CatalogModel(
                slug="tencent/hy4.1-flash",
                display_name="Hy4.1 Flash",
                provider="open_router",
                creator="tencent",
                context_window=1048576,
                supports_image_input=True,
                max_output_tokens=65536,
                price_tier=1,
                supports_tools=True,
                supports_reasoning=True,
                # OpenRouter list price: $0.07/$0.281 per Mtok, $0.003/Mtok
                # cached input, credit rates at the standard 1.5x margin
                # (verified live 2026-12-24). Tencent's own endpoint runs a
                # 50% launch discount, which this leaves out.
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=10.5,
                    output_credits_per_1m=42.15,
                    cache_read_credits_per_1m=0.45,
                    provider_input_usd_per_1m=0.07,
                    provider_output_usd_per_1m=0.281,
                ),
            ),
            # ----- Unbiased -----
            CatalogModel(
                slug="unbiased/pareto",
                display_name="Pareto",
                provider="open_router",
                creator="unbiased",
                context_window=262144,
                max_output_tokens=131072,
                price_tier=2,
                # No OpenRouter endpoint serves it; only the ~unbiased/pareto-latest
                # router is left, with no endpoints (checked 2026-12-02).
                is_enabled=False,
                fallback_model_slug="google/gemini-4-hydrogen",
                supports_tools=True,
                cost=CatalogModelCost(
                    run_credits=1,
                    input_credits_per_1m=375.0,
                    output_credits_per_1m=1125.0,
                    cache_read_credits_per_1m=37.5,
                ),
            ),
            # ----- v0 by Vercel -----
            CatalogModel(
                slug="v0-1.0-md",
                display_name="v0 1.0 MD",
                provider="v0",
                creator="v0",
                context_window=128000,
                max_output_tokens=64000,
                price_tier=1,
                # Vercel ended the v0 Model API: api.v0.dev/v1/chat/completions
                # returns 404 (checked 2026-12-02). No v0 successor, so the fallback is
                # another provider's model (the retire CLI's default target only).
                is_enabled=False,
                fallback_model_slug="claude-sonnet-5-5",
                cost=CatalogModelCost(run_credits=1),
            ),
            CatalogModel(
                slug="v0-1.5-lg",
                display_name="v0 1.5 LG",
                provider="v0",
                creator="v0",
                context_window=512000,
                max_output_tokens=64000,
                price_tier=1,
                # Vercel ended the v0 Model API: api.v0.dev/v1/chat/completions
                # returns 404 (checked 2026-12-02). No v0 successor, so the fallback is
                # another provider's model (the retire CLI's default target only).
                is_enabled=False,
                fallback_model_slug="claude-opus-5-5",
                cost=CatalogModelCost(run_credits=2),
            ),
            CatalogModel(
                slug="v0-1.5-md",
                display_name="v0 1.5 MD",
                provider="v0",
                creator="v0",
                context_window=128000,
                max_output_tokens=64000,
                price_tier=1,
                # Vercel ended the v0 Model API: api.v0.dev/v1/chat/completions
                # returns 404 (checked 2026-12-02). No v0 successor, so the fallback is
                # another provider's model (the retire CLI's default target only).
                is_enabled=False,
                fallback_model_slug="claude-sonnet-5-5",
                cost=CatalogModelCost(run_credits=1),
            ),
            # ----- Regolo.ai -----
            CatalogModel(
                slug="regolo/apertus-70b",
                display_name="Apertus-70B",
                provider="regolo",
                creator="apertus",
                context_window=60000,
                max_output_tokens=30000,
                price_tier=1,
                cost=CatalogModelCost(run_credits=1),
            ),
            CatalogModel(
                slug="regolo/brick-v1-beta",
                display_name="Brick Router",
                provider="regolo",
                creator="bricks",
                context_window=120000,
                max_output_tokens=15000,
                price_tier=2,
                cost=CatalogModelCost(run_credits=2),
            ),
            CatalogModel(
                slug="regolo/gemma4-31b",
                display_name="Gemma4-31B",
                provider="regolo",
                creator="google",
                context_window=200000,
                max_output_tokens=100000,
                price_tier=2,
                cost=CatalogModelCost(run_credits=2),
            ),
            CatalogModel(
                slug="regolo/gpt-oss-120b",
                display_name="GPT-OSS-120B",
                provider="regolo",
                creator="openai",
                context_window=120000,
                max_output_tokens=90000,
                price_tier=2,
                cost=CatalogModelCost(run_credits=2),
            ),
            CatalogModel(
                slug="regolo/gpt-oss-20b",
                display_name="GPT-OSS-20B",
                provider="regolo",
                creator="openai",
                context_window=120000,
                max_output_tokens=90000,
                price_tier=1,
                cost=CatalogModelCost(run_credits=1),
            ),
            CatalogModel(
                slug="regolo/glm5.2",
                display_name="GLM 5.2",
                provider="regolo",
                creator="glm",
                context_window=200000,
                max_output_tokens=96000,
                price_tier=3,
                cost=CatalogModelCost(run_credits=3),
            ),
            CatalogModel(
                slug="regolo/qwen3.5-122b",
                display_name="Qwen3.5-122B",
                provider="regolo",
                creator="qwen",
                context_window=240000,
                max_output_tokens=120000,
                price_tier=2,
                cost=CatalogModelCost(run_credits=2),
            ),
            CatalogModel(
                slug="regolo/qwen3.5-9b",
                display_name="Qwen3.5-9B",
                provider="regolo",
                creator="qwen",
                context_window=200000,
                max_output_tokens=120000,
                price_tier=1,
                cost=CatalogModelCost(run_credits=1),
            ),
            CatalogModel(
                slug="regolo/qwen3.8-27b",
                display_name="Qwen3.8-27B",
                provider="regolo",
                creator="qwen",
                context_window=240000,
                max_output_tokens=120000,
                price_tier=2,
                cost=CatalogModelCost(run_credits=2),
            ),
        ],
        # Platform-funded Copilot cells deliberately remain env-controlled.
        # Codex routes are pinned here, then validated against the models
        # advertised by each connected account with safe account fallbacks.
        # The onboarding interview has one cell of its own: it always runs on
        # the baseline path with thinking off, so its first token comes fast.
        routing={
            "copilot_onboarding_interview": {
                "fast": {"standard": "anthropic/claude-haiku-5.5"},
            },
            "copilot_codex": {
                "fast": {
                    # gpt-6-luna supersedes gpt-5.6-luna as the fast/standard
                    # default (2026-09). gpt-5.6-luna stays in the catalog
                    # (still selectable, still billed) -- only the default
                    # moved.
                    "standard": "gpt-6-luna",
                    # gpt-6-astra and gpt-6.2-astra stay in the catalog
                    # (selectable, billed); only the advanced default points
                    # at gpt-6.3-astra.
                    "advanced": "gpt-6.3-astra",
                },
                "thinking": {
                    "standard": "gpt-5.6-terra",
                    "advanced": "gpt-6.3-astra",
                },
            },
        },
    )
