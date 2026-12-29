"""Tests for get_openai_client prefer_openrouter parameter, the model its
helpers name, and the scheduler client repeating a call lost in transit."""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from backend.copilot.config import _TRANSPORT_PROFILES, ChatConfig
from backend.util.clients import (
    OPENROUTER_BASE_URL,
    _get_local_openai_client,
    get_embedding_client,
    get_openai_client,
    get_scheduler_client,
    helper_model,
    openrouter_helper_cost_provider,
)


@pytest.fixture(autouse=True)
def _clear_client_cache():
    """Clear the cached clients between tests.

    ``_get_local_openai_client`` is cached separately from
    ``get_openai_client``; clearing only the latter leaves a stale local
    ``AsyncOpenAI`` aimed at a previous endpoint after a test monkeypatches
    transport/URL. Clear both.
    """
    get_openai_client.cache_clear()
    _get_local_openai_client.cache_clear()
    get_embedding_client.cache_clear()
    yield
    get_openai_client.cache_clear()
    _get_local_openai_client.cache_clear()
    get_embedding_client.cache_clear()


def _mock_secrets(*, openai_key: str = "", openrouter_key: str = "") -> MagicMock:
    secrets = MagicMock()
    secrets.openai_internal_api_key = openai_key
    secrets.open_router_api_key = openrouter_key
    return secrets


class TestGetOpenaiClientDefault:
    def test_prefers_openai_key(self):
        secrets = _mock_secrets(openai_key="sk-openai", openrouter_key="sk-or")
        with patch("backend.util.clients.settings") as mock_settings:
            mock_settings.secrets = secrets
            client = get_openai_client()
        assert client is not None
        assert client.api_key == "sk-openai"
        assert "openrouter" not in str(client.base_url or "")

    def test_falls_back_to_openrouter(self):
        secrets = _mock_secrets(openrouter_key="sk-or")
        with patch("backend.util.clients.settings") as mock_settings:
            mock_settings.secrets = secrets
            client = get_openai_client()
        assert client is not None
        assert client.api_key == "sk-or"

    def test_returns_none_when_no_keys(self):
        secrets = _mock_secrets()
        with patch("backend.util.clients.settings") as mock_settings:
            mock_settings.secrets = secrets
            assert get_openai_client() is None


class TestGetOpenaiClientPreferOpenrouter:
    def test_returns_openrouter_client(self):
        secrets = _mock_secrets(openai_key="sk-openai", openrouter_key="sk-or")
        with patch("backend.util.clients.settings") as mock_settings:
            mock_settings.secrets = secrets
            client = get_openai_client(prefer_openrouter=True)
        assert client is not None
        assert client.api_key == "sk-or"

    def test_returns_none_without_openrouter_key(self):
        secrets = _mock_secrets(openai_key="sk-openai")
        with patch("backend.util.clients.settings") as mock_settings:
            mock_settings.secrets = secrets
            assert get_openai_client(prefer_openrouter=True) is None

    def test_returns_none_when_no_keys(self):
        secrets = _mock_secrets()
        with patch("backend.util.clients.settings") as mock_settings:
            mock_settings.secrets = secrets
            assert get_openai_client(prefer_openrouter=True) is None


class TestGetEmbeddingClient:
    """Embeddings go to ``STORE_EMBEDDING_BASE_URL`` when set, on any transport;
    unset, they follow ``get_openai_client`` exactly as before."""

    def _settings(self, *, base_url: str, key: str = "", openai_key: str = ""):
        mock_settings = MagicMock()
        mock_settings.config.store_embedding_base_url = base_url
        mock_settings.secrets = _mock_secrets(openai_key=openai_key)
        mock_settings.secrets.store_embedding_api_key = key
        return mock_settings

    def test_unset_falls_through_to_the_openai_client(self):
        with patch(
            "backend.util.clients.settings",
            self._settings(base_url="", openai_key="sk-openai"),
        ):
            client = get_embedding_client()
        assert client is not None
        assert client.api_key == "sk-openai"

    def test_unset_with_no_keys_is_none(self):
        with patch("backend.util.clients.settings", self._settings(base_url="")):
            assert get_embedding_client() is None

    def test_set_uses_its_own_endpoint_and_key(self):
        with patch(
            "backend.util.clients.settings",
            self._settings(base_url="http://embed.local:8099/v1", key="embed-key"),
        ):
            client = get_embedding_client()
        assert client is not None
        assert str(client.base_url).startswith("http://embed.local:8099/v1")
        assert client.api_key == "embed-key"

    def test_set_without_a_key_uses_a_placeholder(self):
        with patch(
            "backend.util.clients.settings",
            self._settings(base_url="http://embed.local:8099/v1"),
        ):
            client = get_embedding_client()
        assert client is not None
        assert client.api_key == "local"

    def test_set_beats_the_local_chat_transport(self, monkeypatch):
        """The case behind the report: under ``CHAT_USE_LOCAL=true`` the chat
        server must not get embedding calls when embeddings have their own."""
        cfg = ChatConfig(api_key=CHAT_KEY, **TRANSPORT_SETTINGS["local"])
        monkeypatch.setattr("backend.copilot.sdk.env.config", cfg)
        with patch(
            "backend.util.clients.settings",
            self._settings(base_url="http://embed.local:8099/v1"),
        ):
            embed = get_embedding_client()
            chat = get_openai_client()
        assert embed is not None and chat is not None
        assert str(embed.base_url).startswith("http://embed.local:8099/v1")
        assert str(chat.base_url) != str(embed.base_url)


class TestOpenrouterHelperCostProvider:
    """``openrouter_helper_cost_provider`` labels the cost row by the endpoint
    ``get_openai_client(prefer_openrouter=True)`` actually routes to, not the
    chat transport identity."""

    def _patch_transport(self, monkeypatch, cfg):
        monkeypatch.setattr("backend.copilot.sdk.env.config", cfg)

    def test_local_transport_is_ollama(self, monkeypatch):
        from backend.copilot.config import ChatConfig

        cfg = ChatConfig(use_local=True, api_key="ollama", base_url="http://h:11434/v1")
        self._patch_transport(monkeypatch, cfg)
        assert openrouter_helper_cost_provider() == "ollama"

    def test_subscription_transport_is_open_router(self, monkeypatch):
        """Regression: subscription routes the helper through OpenRouter when
        OPEN_ROUTER_API_KEY is present — it must not be logged as ``anthropic``
        (the transport's ``cost_log_provider``)."""
        from backend.copilot.config import ChatConfig

        cfg = ChatConfig(
            use_local=False,
            use_claude_code_subscription=True,
            thinking_standard_model="anthropic/claude-sonnet-4-6",
            thinking_advanced_model="anthropic/claude-opus-4-7",
            aux_api_key="or-aux-key",
        )
        self._patch_transport(monkeypatch, cfg)
        assert openrouter_helper_cost_provider() == "open_router"

    def test_direct_anthropic_transport_is_open_router(self, monkeypatch):
        from backend.copilot.config import ChatConfig

        cfg = ChatConfig(
            use_local=False,
            use_openrouter=False,
            direct_anthropic_api_key="anthropic-key",
            api_key=None,
            base_url=None,
            thinking_standard_model="anthropic/claude-sonnet-4-6",
            thinking_advanced_model="anthropic/claude-opus-4-7",
            aux_api_key="or-aux-key",
        )
        self._patch_transport(monkeypatch, cfg)
        assert openrouter_helper_cost_provider() == "open_router"

    def test_openrouter_transport_is_open_router(self, monkeypatch):
        from backend.copilot.config import ChatConfig

        cfg = ChatConfig(
            use_local=False,
            use_openrouter=True,
            api_key="or-key",
            base_url="https://openrouter.ai/api/v1",
        )
        self._patch_transport(monkeypatch, cfg)
        assert openrouter_helper_cost_provider() == "open_router"


# Settings that select each transport. The chat endpoint's key is its own, so a
# helper's client shows whether it is the chat endpoint's or the platform's.
CHAT_KEY = "chat-endpoint-key"
TRANSPORT_SETTINGS: dict[str, dict] = {
    "local": dict(use_local=True, base_url="http://h:11434/v1"),
    "openrouter": dict(use_openrouter=True, base_url=OPENROUTER_BASE_URL),
    "direct_anthropic": dict(
        use_openrouter=False,
        direct_anthropic_api_key="anthropic-key",
        aux_api_key="or-aux-key",
    ),
    "subscription": dict(use_claude_code_subscription=True, aux_api_key="or-aux-key"),
}


class TestHelperModel:
    """A helper's model follows its client: the chat model to the local model
    server, the configured model everywhere else. Under the local transport
    the callers are tested end to end in onboarding_dump/local_transport_test.py."""

    @pytest.mark.parametrize("flipped", [False, True], ids=["as-shipped", "flipped"])
    @pytest.mark.parametrize("transport", sorted(_TRANSPORT_PROFILES))
    def test_the_model_is_swapped_exactly_when_the_client_is_the_local_server(
        self, monkeypatch, transport, flipped
    ):
        """For every transport, and either way its profile sets
        ``inherit_fast_model_for_aux``, which picks copilot's own helper
        models: a new transport row can't split a helper's model from its
        client."""
        if flipped:
            profile = _TRANSPORT_PROFILES[transport]
            monkeypatch.setitem(
                _TRANSPORT_PROFILES,
                transport,
                profile.model_copy(
                    update={
                        "inherit_fast_model_for_aux": not profile.inherit_fast_model_for_aux
                    }
                ),
            )
        cfg = ChatConfig(api_key=CHAT_KEY, **TRANSPORT_SETTINGS[transport])
        monkeypatch.setattr("backend.copilot.sdk.env.config", cfg)
        with patch("backend.util.clients.settings") as mock_settings:
            mock_settings.secrets = _mock_secrets(openrouter_key="platform-key")
            client = get_openai_client(prefer_openrouter=True)
        model = "anthropic/claude-haiku-5.5"

        assert cfg.transport.name == transport
        assert client is not None
        assert (helper_model(model, model) != model) == (client.api_key == CHAT_KEY)


class TestGetSchedulerClientRetry:
    """A pooled connection the scheduler closed just as a call went out fails
    that call with ``httpx.ReadError`` before the scheduler sees it."""

    @pytest.mark.asyncio
    async def test_a_retrying_client_repeats_a_call_lost_in_transit(self):
        post = _lost_then_answered()
        with patch.object(httpx.AsyncClient, "post", post):
            client = get_scheduler_client(should_retry=True)
            assert await client.get_execution_schedules(user_id="user") == []
        assert post.await_count == 2

    @pytest.mark.asyncio
    async def test_the_default_client_does_not_repeat_it(self):
        post = _lost_then_answered()
        with patch.object(httpx.AsyncClient, "post", post):
            with pytest.raises(httpx.ReadError):
                await get_scheduler_client().get_execution_schedules(user_id="user")
        assert post.await_count == 1


def _lost_then_answered() -> AsyncMock:
    request = httpx.Request("POST", "http://scheduler/get_execution_schedules")
    return AsyncMock(
        side_effect=[
            httpx.ReadError("connection closed", request=request),
            httpx.Response(200, json=[], request=request),
        ]
    )
