"""Tests for the OpenRouter display-rate check: which endpoint's price a
catalog rate is compared against."""

from pathlib import Path
from typing import Any

import pytest

from scripts.check_openrouter_prices import compare, reference_endpoint


def _endpoint(tag: str, prompt: float, completion: float, status: int = 0):
    return {
        "tag": tag,
        "provider_name": tag.split("/")[0],
        "status": status,
        "pricing": {"prompt": str(prompt / 1e6), "completion": str(completion / 1e6)},
    }


def _usd(endpoint: dict[str, Any]) -> tuple[float, float]:
    pricing = endpoint["pricing"]
    return (
        round(float(pricing["prompt"]) * 1e6, 6),
        round(float(pricing["completion"]) * 1e6, 6),
    )


def _reference(slug: str, endpoints: list[dict[str, Any]]):
    ref = reference_endpoint(slug, endpoints)
    assert ref is not None
    return ref


def test_first_party_endpoint_wins_over_a_cheaper_outlier():
    endpoints = [
        _endpoint("wafer", 0.192, 16.0),
        _endpoint("relace/fp4", 0.145, 12.29),
        _endpoint("moonshotai", 3.0, 15.0),
        _endpoint("together", 3.0, 15.0),
    ]

    basis, chosen = _reference("moonshotai/kimi-k3", endpoints)

    assert basis == "first-party"
    assert _usd(chosen) == (3.0, 15.0)


def test_first_party_skips_flex_and_priority_tiers():
    endpoints = [
        _endpoint("google-ai-studio/flex", 2.0, 10.0),
        _endpoint("google-vertex/global", 4.0, 20.0),
        _endpoint("google-ai-studio", 4.0, 20.0),
        _endpoint("google-ai-studio/priority", 7.2, 36.0),
    ]

    basis, chosen = _reference("google/gemini-4-argon", endpoints)

    assert basis == "first-party"
    assert _usd(chosen) == (4.0, 20.0)


def test_first_party_skips_the_data_sharing_route():
    endpoints = [
        _endpoint("mistral/contributor", 0.084, 0.24),
        _endpoint("mistral/zdr", 0.21, 0.60),
    ]

    basis, chosen = _reference("mistralai/mistral-5-flash", endpoints)

    assert basis == "first-party"
    assert _usd(chosen) == (0.21, 0.6)


def test_a_tag_equal_to_the_slug_prefix_is_first_party_for_a_mapped_creator():
    endpoints = [
        _endpoint("deepinfra", 0.10, 0.30),
        _endpoint("qwen", 0.40, 1.20),
        _endpoint("together", 0.20, 0.60),
    ]

    basis, chosen = _reference("qwen/qwen-next", endpoints)

    assert basis == "first-party"
    assert _usd(chosen) == (0.4, 1.2)


@pytest.mark.parametrize(
    "slug, own_tag",
    [
        ("x-ai/grok-4.7", "xai"),
        ("qwen/qwen4-max", "alibaba"),
        ("google/gemini-4-neon", "google-vertex/global"),
        ("mistralai/mistral-large-2512", "mistral"),
    ],
)
def test_a_creator_s_own_tag_is_first_party_when_it_differs_from_the_slug(
    slug: str, own_tag: str
):
    endpoints = [
        _endpoint("deepinfra", 0.10, 0.30),
        _endpoint(own_tag, 2.0, 6.0),
        _endpoint("together", 0.20, 0.60),
    ]

    basis, chosen = _reference(slug, endpoints)

    assert basis == "first-party"
    assert _usd(chosen) == (2.0, 6.0)


def test_when_every_endpoint_is_down_they_are_all_still_compared():
    endpoints = [
        _endpoint("groq", 0.17, 0.36, status=-1),
        _endpoint("parasail", 0.03, 0.15, status=-2),
    ]

    basis, chosen = _reference("openai/gpt-oss-20b", endpoints)

    assert basis == "median of 2"
    assert _usd(chosen) == (0.03, 0.15)


def test_without_first_party_the_median_provider_is_used():
    endpoints = [
        _endpoint("groq", 0.17, 0.36),
        _endpoint("darkbloom/fp4", 0.017, 0.085),
        _endpoint("parasail/fp4", 0.03, 0.15),
        _endpoint("siliconflow/fp8", 0.04, 0.18, status=-2),
        _endpoint("amazon-bedrock", 0.07, 0.15),
    ]

    basis, chosen = _reference("openai/gpt-oss-20b", endpoints)

    # The down endpoint is left out; of the four left, the lower middle one.
    assert basis == "median of 4"
    assert _usd(chosen) == (0.03, 0.15)


def test_compare_flags_drift_against_the_reference_not_the_headline(
    tmp_path: Path,
):
    catalog = tmp_path / "catalog.py"
    catalog.write_text(
        "CatalogModel(slug='moonshotai/kimi-k3', provider='open_router',\n"
        "    cost=CatalogModelCost(input_credits_per_1m=450.0,\n"
        "                          output_credits_per_1m=2250.0))\n"
        "CatalogModel(slug='z-ai/glm-5', provider='open_router',\n"
        "    cost=CatalogModelCost(input_credits_per_1m=75.0,\n"
        "                          output_credits_per_1m=300.0))\n"
        "CatalogModel(slug='gpt-6-luna', provider='openai')\n"
    )
    # Both listed, with headline prices that would read the other way round.
    live_models = [
        {"id": "moonshotai/kimi-k3", "pricing": {"prompt": "1.92e-07"}},
        {"id": "z-ai/glm-5", "pricing": {"prompt": "5e-07", "completion": "2e-06"}},
    ]
    endpoints = {
        "moonshotai/kimi-k3": [
            _endpoint("wafer", 0.192, 16.0),
            _endpoint("moonshotai", 3.0, 15.0),
        ],
        "z-ai/glm-5": [_endpoint("z-ai/fp8", 1.0, 3.2)],
    }

    def fetch(slug: str):
        return "OK", {"id": slug, "endpoints": endpoints[slug]}

    rows = {
        row["slug"]: row for row in compare(catalog, live_models, fetch_endpoints=fetch)
    }

    assert set(rows) == {"moonshotai/kimi-k3", "z-ai/glm-5"}
    assert rows["moonshotai/kimi-k3"]["basis"] == "first-party"
    assert rows["moonshotai/kimi-k3"]["status"] == "MATCH"
    assert rows["z-ai/glm-5"]["status"] == "DRIFT"
    assert rows["z-ai/glm-5"]["want_input_credits"] == 150.0
    assert rows["z-ai/glm-5"]["want_output_credits"] == 480.0


def test_offline_compare_uses_the_headline_price(tmp_path: Path):
    catalog = tmp_path / "catalog.py"
    catalog.write_text(
        "CatalogModel(slug='z-ai/glm-5', provider='open_router',\n"
        "    cost=CatalogModelCost(input_credits_per_1m=75.0,\n"
        "                          output_credits_per_1m=300.0))\n"
    )
    live_models = [
        {"id": "z-ai/glm-5", "pricing": {"prompt": "5e-07", "completion": "2e-06"}},
    ]

    (row,) = compare(catalog, live_models, fetch_endpoints=None)

    assert row["basis"] == "headline"
    assert row["status"] == "MATCH"


def test_a_failed_endpoint_fetch_is_reported_not_priced(tmp_path: Path):
    catalog = tmp_path / "catalog.py"
    catalog.write_text(
        "CatalogModel(slug='z-ai/glm-5', provider='open_router',\n"
        "    cost=CatalogModelCost(input_credits_per_1m=150.0,\n"
        "                          output_credits_per_1m=480.0))\n"
    )
    live_models = [
        {"id": "z-ai/glm-5", "pricing": {"prompt": "5e-07", "completion": "2e-06"}},
    ]

    (row,) = compare(
        catalog, live_models, fetch_endpoints=lambda slug: ("PROBE_ERROR", None)
    )

    assert row["status"] == "PROBE_ERROR"
    assert row["want_input_credits"] is None


_GLM_5_CATALOG = (
    "CatalogModel(slug='z-ai/glm-5', provider='open_router',\n"
    "    cost=CatalogModelCost(input_credits_per_1m=150.0,\n"
    "                          output_credits_per_1m=480.0))\n"
)


@pytest.mark.parametrize("probe", ["REMOVED", "NO_ENDPOINTS"])
def test_a_slug_nothing_serves_is_reported_with_its_probe_status(
    tmp_path: Path, probe: str
):
    catalog = tmp_path / "catalog.py"
    catalog.write_text(_GLM_5_CATALOG)

    (row,) = compare(
        catalog,
        [],
        fetch_endpoints=lambda slug: (probe, {"id": slug, "endpoints": []}),
    )

    assert row["status"] == probe
    assert row["want_input_credits"] is None


def test_a_slug_served_only_under_another_id_is_an_alias(tmp_path: Path):
    catalog = tmp_path / "catalog.py"
    catalog.write_text(_GLM_5_CATALOG)

    def fetch(slug: str):
        return "OK", {
            "id": "z-ai/glm-5-0901",
            "endpoints": [_endpoint("z-ai", 1.0, 3.2)],
        }

    (row,) = compare(catalog, [], fetch_endpoints=fetch)

    assert row["status"] == "MATCH-ALIAS"
    assert row["alias_of"] == "z-ai/glm-5-0901"
