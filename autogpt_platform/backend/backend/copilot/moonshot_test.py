"""Unit tests for Moonshot pricing and cache-control helpers."""

from __future__ import annotations

import pytest

from backend.copilot.moonshot import (
    _DEFAULT_MOONSHOT_RATE_USD_PER_MTOK,
    is_moonshot_model,
    moonshot_context_window,
    moonshot_supports_cache_control,
    override_cost_usd,
    rate_card_usd,
)
from backend.data.llm_registry.catalog import get_catalog


class TestIsMoonshotModel:
    """Prefix detection covers every Moonshot SKU without a slug list."""

    @pytest.mark.parametrize(
        "model",
        [
            "moonshotai/kimi-k2.6",
            "moonshotai/kimi-k2-thinking",
            "moonshotai/kimi-k2.5",
            "moonshotai/kimi-k2",
            "moonshotai/kimi-k3",
            "moonshotai/kimi-k4",  # Future SKU must match transparently.
        ],
    )
    def test_moonshot_slugs_match(self, model: str) -> None:
        assert is_moonshot_model(model) is True

    @pytest.mark.parametrize(
        "model",
        [
            "anthropic/claude-sonnet-4.6",
            "anthropic/claude-opus-4.7",
            "openai/gpt-4o",
            "google/gemini-2.5-flash",
            "xai/grok-4",
            "deepseek/deepseek-v3",
            "",  # Empty string — not Moonshot.
        ],
    )
    def test_non_moonshot_slugs_do_not_match(self, model: str) -> None:
        assert is_moonshot_model(model) is False

    @pytest.mark.parametrize("model", [None, 123, ["moonshotai/kimi-k2.6"]])
    def test_non_string_returns_false(self, model) -> None:
        # Type-robust: never raise on unexpected types; callers pass None.
        assert is_moonshot_model(model) is False


def _catalog_provider_rate(slug: str) -> tuple[float | None, float | None]:
    cost = next(m.cost for m in get_catalog().models if m.slug == slug)
    assert cost is not None
    return cost.provider_input_usd_per_1m, cost.provider_output_usd_per_1m


class TestRateCardUsd:
    """Per-slug catalog rates, with a default for uncatalogued slugs."""

    def test_kimi_k2_6_rate_comes_from_catalog(self) -> None:
        # The dearest K2.6 endpoint on OpenRouter, read 2026-12-03.
        assert rate_card_usd("moonshotai/kimi-k2.6") == (1.125, 5.25)
        assert rate_card_usd("moonshotai/kimi-k2.6") == _catalog_provider_rate(
            "moonshotai/kimi-k2.6"
        )

    def test_kimi_k2_5_rate_comes_from_catalog(self) -> None:
        assert rate_card_usd("moonshotai/kimi-k2.5") == (0.60, 3.00)
        assert rate_card_usd("moonshotai/kimi-k2.5") == _catalog_provider_rate(
            "moonshotai/kimi-k2.5"
        )

    def test_default_matches_kimi_k2_6(self) -> None:
        # An uncatalogued moonshotai/ slug is priced at K2.6's rate, the dearest K2.x.
        assert _DEFAULT_MOONSHOT_RATE_USD_PER_MTOK == _catalog_provider_rate(
            "moonshotai/kimi-k2.6"
        )

    def test_kimi_k3_premium_override(self) -> None:
        # K3 is split-priced ($3.00/$15.00 per Mtok) — the override must
        # win over the shared K2.x default.  Sourced from the catalog
        # entry's provider_*_usd_per_1m, which tracks OpenRouter's
        # published price for moonshotai/kimi-k3 (/api/v1/models,
        # re-checked 2026-09-25).  A same-day snapshot had briefly shown
        # $0.8845/$10.5346, but that had already drifted back to the
        # pinned $3.00/$15.00 rate by the time of this check.
        assert rate_card_usd("moonshotai/kimi-k3") == (3.00, 15.00)

    def test_future_moonshot_sku_inherits_default(self) -> None:
        # Verifies the prefix-based fallback — new SKUs don't need a code
        # edit to get a reasonable rate card.
        assert rate_card_usd("moonshotai/kimi-k4") == (1.125, 5.25)

    def test_non_moonshot_returns_none(self) -> None:
        assert rate_card_usd("anthropic/claude-sonnet-4.6") is None
        assert rate_card_usd("openai/gpt-4o") is None


class TestOverrideCostUsd:
    """Rate-card override replaces the CLI's Sonnet-rate estimate for
    Moonshot turns; Anthropic and unknown slugs pass through unchanged."""

    def test_moonshot_recomputes_from_rate_card(self) -> None:
        """A 29.5K-prompt Kimi turn should land at ~$0.034 on the
        Moonshot rate card, not the CLI's $0.09 Sonnet-rate estimate."""
        recomputed = override_cost_usd(
            model="moonshotai/kimi-k2.6",
            sdk_reported_usd=0.089862,  # What the CLI reported (Sonnet price).
            prompt_tokens=29564,
            completion_tokens=78,
            cache_read_tokens=0,
            cache_creation_tokens=0,
        )
        expected = (29564 * 1.125 + 78 * 5.25) / 1_000_000
        assert recomputed == pytest.approx(expected, rel=1e-9)
        assert 0.033 < recomputed < 0.035  # Sanity against K2.6's rate card.

    def test_anthropic_passes_through(self) -> None:
        """Anthropic slugs are priced accurately by the CLI already —
        the override returns the SDK number unchanged."""
        assert (
            override_cost_usd(
                model="anthropic/claude-sonnet-4.6",
                sdk_reported_usd=0.089862,
                prompt_tokens=29564,
                completion_tokens=78,
                cache_read_tokens=0,
                cache_creation_tokens=0,
            )
            == 0.089862
        )

    def test_unknown_non_moonshot_passes_through(self) -> None:
        """A non-Moonshot, non-Anthropic slug falls back to the SDK value
        — best-effort rather than leaking a zero or a wrong rate card."""
        assert (
            override_cost_usd(
                model="deepseek/deepseek-v3",
                sdk_reported_usd=0.05,
                prompt_tokens=10_000,
                completion_tokens=500,
                cache_read_tokens=0,
                cache_creation_tokens=0,
            )
            == 0.05
        )

    def test_none_model_passes_through(self) -> None:
        """Subscription mode sets model=None — return the SDK value."""
        assert (
            override_cost_usd(
                model=None,
                sdk_reported_usd=0.07,
                prompt_tokens=100,
                completion_tokens=10,
                cache_read_tokens=0,
                cache_creation_tokens=0,
            )
            == 0.07
        )

    def test_cache_tokens_priced_at_input_rate(self) -> None:
        """OpenRouter's Moonshot endpoints don't expose a discounted
        cached-input price — cache_read / cache_creation tokens are
        priced at the full input rate.  The reconcile path has the
        authoritative discount for turns where Moonshot's cache engaged."""
        recomputed = override_cost_usd(
            model="moonshotai/kimi-k2.6",
            sdk_reported_usd=0.5,
            prompt_tokens=1000,
            completion_tokens=0,
            cache_read_tokens=5000,
            cache_creation_tokens=2000,
        )
        expected = (1000 + 5000 + 2000) * 1.125 / 1_000_000
        assert recomputed == pytest.approx(expected, rel=1e-9)


class TestSupportsCacheControl:
    """Gate for emitting ``cache_control: {type: ephemeral}`` on message
    blocks.  True for Moonshot (Anthropic-compat endpoint accepts it)
    and False for everything else this module knows about — Anthropic
    callers use their own ``_is_anthropic_model`` check which is
    combined with this one into a wider gate."""

    def test_moonshot_supports_cache_control(self) -> None:
        assert moonshot_supports_cache_control("moonshotai/kimi-k2.6") is True

    def test_future_moonshot_sku_supports_cache_control(self) -> None:
        assert moonshot_supports_cache_control("moonshotai/kimi-k3.0") is True

    @pytest.mark.parametrize(
        "model",
        [
            "openai/gpt-4o",
            "google/gemini-2.5-flash",
            "xai/grok-4",
            "deepseek/deepseek-v3",
            "",
            None,
        ],
    )
    def test_non_moonshot_does_not_support_cache_control(self, model) -> None:
        assert moonshot_supports_cache_control(model) is False


class TestMoonshotContextWindow:
    """The catalog is the only place the real Kimi window is written down."""

    @pytest.mark.parametrize(
        "model, expected",
        [
            ("moonshotai/kimi-k2.5", 262_144),
            ("moonshotai/kimi-k2.6", 262_144),
            ("moonshotai/kimi-k2-thinking", 262_144),
            ("moonshotai/kimi-k3", 1_048_576),
        ],
    )
    def test_reads_the_catalog_window(self, model, expected) -> None:
        assert moonshot_context_window(model) == expected

    @pytest.mark.parametrize(
        "model",
        [
            "moonshotai/kimi-k9-unreleased",
            "anthropic/claude-sonnet-5",
            "",
            None,
        ],
    )
    def test_none_for_unlisted_and_non_moonshot(self, model) -> None:
        assert moonshot_context_window(model) is None
