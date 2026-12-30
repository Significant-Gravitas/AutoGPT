"""Tests for the operator-registered LLM endpoint registry."""

import json
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from backend.copilot.config import ChatConfig
from backend.copilot.llm_endpoints import (
    LlmEndpoint,
    LlmEndpointChoiceError,
    PublicLlmEndpoint,
    get_llm_endpoint,
    get_llm_endpoint_client,
    list_llm_endpoints,
    resolve_llm_endpoint_choice,
)


def _endpoint(**overrides) -> LlmEndpoint:
    data = {
        "id": "ollama",
        "name": "Ollama",
        "base_url": "http://localhost:11434/v1/",
        "api_key": "secret-key",
        "models": ["llama3.1", "qwen3"],
    }
    data.update(overrides)
    return LlmEndpoint(**data)


@pytest.fixture
def registered():
    endpoints = [
        _endpoint(),
        _endpoint(id="glimmer", name="Glimmer", models=["glimmer-1"]),
    ]
    with patch("backend.copilot.llm_endpoints._registered", return_value=endpoints):
        yield endpoints


def test_base_url_trailing_slash_is_stripped():
    assert _endpoint().base_url == "http://localhost:11434/v1"


@pytest.mark.parametrize("url", ["localhost:11434", "ftp://host/v1", "http://", ""])
def test_base_url_must_be_http(url):
    with pytest.raises(ValidationError):
        _endpoint(base_url=url)


@pytest.mark.parametrize("bad_id", ["", "Upper", "-lead", "has space", "x" * 33])
def test_id_is_restricted(bad_id):
    with pytest.raises(ValidationError):
        _endpoint(id=bad_id)


def test_models_must_be_non_empty_unique_and_non_blank():
    for models in ([], ["a", "a"], ["a", "  "]):
        with pytest.raises(ValidationError):
            _endpoint(models=models)


def test_api_key_defaults_and_is_not_in_repr():
    default = LlmEndpoint(id="x", name="X", base_url="http://h", models=["m"])
    assert default.api_key.get_secret_value() == "local"
    assert "secret-key" not in repr(_endpoint())


def test_public_projection_has_no_key_or_url():
    public = PublicLlmEndpoint.from_endpoint(_endpoint())
    dumped = json.dumps(public.model_dump())
    assert "secret-key" not in dumped
    assert "localhost" not in dumped
    assert public.model_dump() == {
        "id": "ollama",
        "name": "Ollama",
        "models": ["llama3.1", "qwen3"],
    }


def test_config_parses_json_env(monkeypatch):
    monkeypatch.setenv(
        "CHAT_LLM_ENDPOINTS",
        json.dumps(
            [
                {
                    "id": "a",
                    "name": "A",
                    "base_url": "http://a:1/v1",
                    "models": ["m1"],
                }
            ]
        ),
    )
    cfg = ChatConfig()
    assert [e.id for e in cfg.llm_endpoints] == ["a"]
    assert cfg.llm_endpoints[0].models == ("m1",)


def test_config_rejects_duplicate_ids(monkeypatch):
    entry = {"id": "a", "name": "A", "base_url": "http://a:1", "models": ["m"]}
    monkeypatch.setenv("CHAT_LLM_ENDPOINTS", json.dumps([entry, entry]))
    with pytest.raises(ValidationError):
        ChatConfig()


def test_config_defaults_to_no_endpoints(monkeypatch):
    monkeypatch.delenv("CHAT_LLM_ENDPOINTS", raising=False)
    assert ChatConfig().llm_endpoints == []


def test_lookup(registered):
    assert [e.id for e in list_llm_endpoints()] == ["ollama", "glimmer"]
    assert get_llm_endpoint("glimmer") is registered[1]
    assert get_llm_endpoint("nope") is None
    assert get_llm_endpoint(None) is None
    assert get_llm_endpoint("") is None


def test_resolve_defaults_to_first_model(registered):
    endpoint, model = resolve_llm_endpoint_choice("ollama", None)
    assert endpoint.id == "ollama"
    assert model == "llama3.1"


def test_resolve_accepts_listed_model(registered):
    assert resolve_llm_endpoint_choice("ollama", "qwen3")[1] == "qwen3"


def test_resolve_rejects_unknown_endpoint(registered):
    with pytest.raises(LlmEndpointChoiceError, match="llm_endpoint_not_found"):
        resolve_llm_endpoint_choice("nope", None)


def test_resolve_rejects_model_from_other_endpoint(registered):
    with pytest.raises(LlmEndpointChoiceError, match="llm_endpoint_model_not_found"):
        resolve_llm_endpoint_choice("ollama", "glimmer-1")


@pytest.mark.asyncio
async def test_client_uses_endpoint_url_and_key_and_is_cached():
    endpoint = _endpoint()
    client = get_llm_endpoint_client(endpoint)
    assert str(client.base_url).rstrip("/") == "http://localhost:11434/v1"
    assert client.api_key == "secret-key"
    assert get_llm_endpoint_client(endpoint) is client
    other = get_llm_endpoint_client(_endpoint(id="other", base_url="http://other:1"))
    assert other is not client


def test_max_output_tokens_default_and_bounds():
    assert _endpoint().max_output_tokens == 8192
    assert _endpoint(max_output_tokens=None).max_output_tokens is None
    assert _endpoint(max_output_tokens=512).max_output_tokens == 512
    with pytest.raises(ValidationError):
        _endpoint(max_output_tokens=0)


def test_an_endpoint_with_no_prices_is_unmetered():
    assert _endpoint().turn_cost_usd(1000, 500) is None


def test_a_priced_endpoint_costs_its_tokens_at_its_own_rates():
    endpoint = _endpoint(input_usd_per_mtok=2.0, output_usd_per_mtok=10.0)
    assert endpoint.turn_cost_usd(1_000_000, 100_000) == pytest.approx(3.0)


def test_prices_must_be_set_together_and_not_negative():
    with pytest.raises(ValidationError):
        _endpoint(input_usd_per_mtok=1.0)
    with pytest.raises(ValidationError):
        _endpoint(input_usd_per_mtok=-1.0, output_usd_per_mtok=1.0)


@pytest.mark.parametrize(
    "broken",
    [{}, {"models": ["m1"], "input_usd_per_mtok": 1.0}],
    ids=["no-models", "one-price"],
)
def test_a_config_mistake_never_prints_an_endpoints_key(monkeypatch, broken):
    entry = {
        "id": "a",
        "name": "A",
        "base_url": "http://h/v1",
        "api_key": "sk-THISISASECRETKEY1234",
        **broken,
    }
    monkeypatch.setenv("CHAT_LLM_ENDPOINTS", json.dumps([entry]))

    with pytest.raises(ValidationError) as refused:
        ChatConfig()

    assert "llm_endpoints" in str(refused.value)
    assert "1234" not in str(refused.value)
