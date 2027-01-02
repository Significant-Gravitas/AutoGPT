import pytest

from backend.copilot.config import ChatConfig

from .config import GraphitiConfig
from .models import DEFAULT_LLM_MODEL

_ENV_VARS_TO_CLEAR = (
    "GRAPHITI_FALKORDB_HOST",
    "GRAPHITI_FALKORDB_PORT",
    "GRAPHITI_FALKORDB_PASSWORD",
    "CHAT_API_KEY",
    "CHAT_OPENAI_API_KEY",
    "OPEN_ROUTER_API_KEY",
    "OPENAI_API_KEY",
    "CHAT_USE_LOCAL",
    "CHAT_USE_OPENROUTER",
    "CHAT_USE_CLAUDE_CODE_SUBSCRIPTION",
    "CHAT_BASE_URL",
    "GRAPHITI_LLM_MODEL",
    "GRAPHITI_RERANKER_MODEL",
    "GRAPHITI_RERANKER_OPENROUTER_VARIANT",
    "GRAPHITI_EMBEDDER_MODEL",
    "GRAPHITI_LLM_PROVIDER",
    "ANTHROPIC_API_KEY",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _ENV_VARS_TO_CLEAR:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GRAPHITI_LLM_MODEL", DEFAULT_LLM_MODEL)
    monkeypatch.setenv("GRAPHITI_RERANKER_MODEL", DEFAULT_LLM_MODEL)
    monkeypatch.setenv("GRAPHITI_EMBEDDER_MODEL", "text-embedding-3-small")
    # Empty beats a dotenv value; deleting the name does not.
    monkeypatch.setenv("GRAPHITI_LLM_API_KEY", "")
    monkeypatch.setenv("GRAPHITI_EMBEDDER_API_KEY", "")
    monkeypatch.setenv("GRAPHITI_LLM_PROVIDER", "openai_compatible")


def _patch_chat_cfg(monkeypatch: pytest.MonkeyPatch, cfg: ChatConfig) -> None:
    """Replace the ``copilot.sdk.env.config`` singleton for one test.

    GraphitiConfig resolvers lazy-import ``chat_cfg`` inside
    ``_chat_local_fallback``; patching the module attribute is the
    cleanest way to pin a specific transport per test.
    """
    from backend.copilot.sdk import env

    monkeypatch.setattr(env, "config", cfg)


def _local_chat_cfg(
    api_key: str = "ollama-placeholder",
    base_url: str = "http://localhost:11434/v1",
) -> ChatConfig:
    return ChatConfig(use_local=True, api_key=api_key, base_url=base_url)


def test_graphiti_config_reads_backend_env_defaults() -> None:
    cfg = GraphitiConfig()

    assert cfg.falkordb_host == "localhost"
    assert cfg.falkordb_port == 6380


class TestResolveLlmApiKey:
    def test_returns_configured_key_when_set(self) -> None:
        cfg = GraphitiConfig(llm_api_key="my-llm-key")
        assert cfg.resolve_llm_api_key() == "my-llm-key"

    def test_falls_back_to_chat_api_key_first(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CHAT_API_KEY", "autopilot-key")
        monkeypatch.setenv("OPEN_ROUTER_API_KEY", "platform-key")
        cfg = GraphitiConfig(llm_api_key="")
        assert cfg.resolve_llm_api_key() == "autopilot-key"

    def test_falls_back_to_open_router_when_no_chat_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPEN_ROUTER_API_KEY", "fallback-router-key")
        cfg = GraphitiConfig(llm_api_key="")
        assert cfg.resolve_llm_api_key() == "fallback-router-key"

    def test_returns_empty_when_no_fallback(self) -> None:
        cfg = GraphitiConfig(llm_api_key="")
        assert cfg.resolve_llm_api_key() == ""

    def test_inherits_chat_api_key_under_local_transport(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Under ``CHAT_USE_LOCAL=true`` with no graphiti override and
        no cloud key, the resolver falls through to the chat-config
        placeholder so the Ollama backend gets a non-empty bearer."""
        _patch_chat_cfg(monkeypatch, _local_chat_cfg(api_key="ollama-x"))
        cfg = GraphitiConfig(llm_api_key="")
        assert cfg.resolve_llm_api_key() == "ollama-x"

    def test_cloud_key_still_wins_over_local_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``CHAT_API_KEY`` (the Otto-dedicated cloud key)
        beats the local fallback — covers the mixed-mode case where
        an operator switched the chat layer to local but left a
        cloud key around."""
        monkeypatch.setenv("CHAT_API_KEY", "autopilot-cloud-key")
        _patch_chat_cfg(monkeypatch, _local_chat_cfg(api_key="ollama-x"))
        cfg = GraphitiConfig(llm_api_key="")
        assert cfg.resolve_llm_api_key() == "autopilot-cloud-key"


class TestResolveLlmBaseUrl:
    def test_returns_configured_url_when_set(self) -> None:
        cfg = GraphitiConfig(llm_base_url="https://custom.api/v1")
        assert cfg.resolve_llm_base_url() == "https://custom.api/v1"

    def test_falls_back_to_openrouter_base_url(self) -> None:
        cfg = GraphitiConfig(llm_base_url="")
        result = cfg.resolve_llm_base_url()
        assert result == "https://openrouter.ai/api/v1"

    def test_inherits_chat_base_url_under_local_transport(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Under local transport, graphiti's entity extraction must
        hit the same Ollama (or vLLM, …) endpoint as the chat layer
        — not the OpenRouter default. Otherwise the per-turn graphiti
        ingest 401s against a placeholder key."""
        _patch_chat_cfg(
            monkeypatch,
            _local_chat_cfg(base_url="http://ollama.lan:11434/v1"),
        )
        cfg = GraphitiConfig(llm_base_url="")
        assert cfg.resolve_llm_base_url() == "http://ollama.lan:11434/v1"


class TestResolveRerankerModel:
    """Through OpenRouter the reranker asks for the throughput-sorted
    variant, which OpenAI's priority tier may serve; nowhere else does a
    variant suffix mean anything."""

    def test_openrouter_gets_the_nitro_variant_by_default(self) -> None:
        cfg = GraphitiConfig(llm_base_url="")
        assert cfg.resolve_reranker_model() == "gpt-6-luna:nitro"

    def test_another_model_on_openrouter_gets_the_variant_too(self) -> None:
        cfg = GraphitiConfig(llm_base_url="", reranker_model="openai/gpt-5.6-luna")
        assert cfg.resolve_reranker_model() == "openai/gpt-5.6-luna:nitro"

    def test_a_model_naming_its_own_variant_is_sent_as_named(self) -> None:
        cfg = GraphitiConfig(
            llm_base_url="", reranker_model="openai/gpt-5.6-luna:floor"
        )
        assert cfg.resolve_reranker_model() == "openai/gpt-5.6-luna:floor"

    def test_an_empty_variant_sends_the_model_as_named(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GRAPHITI_RERANKER_OPENROUTER_VARIANT", "")
        cfg = GraphitiConfig(llm_base_url="")
        assert cfg.resolve_reranker_model() == "gpt-6-luna"

    def test_a_custom_endpoint_gets_the_model_as_named(self) -> None:
        cfg = GraphitiConfig(llm_base_url="https://api.openai.com/v1")
        assert cfg.resolve_reranker_model() == "gpt-6-luna"

    def test_local_transport_gets_the_local_model_as_named(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_chat_cfg(monkeypatch, _local_chat_cfg())
        cfg = GraphitiConfig(llm_base_url="")
        assert cfg.resolve_reranker_model() == (
            "hf.co/ornith-ai/Ornith-1.5-9B-GGUF:Q4_K_M"
        )


class TestResolveEmbedderApiKey:
    def test_returns_configured_key_when_set(self) -> None:
        cfg = GraphitiConfig(embedder_api_key="my-embedder-key")
        assert cfg.resolve_embedder_api_key() == "my-embedder-key"

    def test_falls_back_to_chat_openai_api_key_first(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CHAT_OPENAI_API_KEY", "autopilot-openai-key")
        monkeypatch.setenv("OPENAI_API_KEY", "platform-openai-key")
        cfg = GraphitiConfig(embedder_api_key="")
        assert cfg.resolve_embedder_api_key() == "autopilot-openai-key"

    def test_falls_back_to_openai_when_no_chat_openai_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "fallback-openai-key")
        cfg = GraphitiConfig(embedder_api_key="")
        assert cfg.resolve_embedder_api_key() == "fallback-openai-key"

    def test_returns_empty_when_no_fallback(self) -> None:
        cfg = GraphitiConfig(embedder_api_key="")
        assert cfg.resolve_embedder_api_key() == ""

    def test_inherits_chat_api_key_under_local_transport(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_chat_cfg(monkeypatch, _local_chat_cfg(api_key="ollama-y"))
        cfg = GraphitiConfig(embedder_api_key="")
        assert cfg.resolve_embedder_api_key() == "ollama-y"


class TestResolveEmbedderBaseUrl:
    def test_returns_configured_url_when_set(self) -> None:
        cfg = GraphitiConfig(embedder_base_url="https://embed.custom/v1")
        assert cfg.resolve_embedder_base_url() == "https://embed.custom/v1"

    def test_returns_none_when_empty(self) -> None:
        cfg = GraphitiConfig(embedder_base_url="")
        assert cfg.resolve_embedder_base_url() is None

    def test_inherits_chat_base_url_under_local_transport(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Local transport directs embeddings to the same self-hosted
        backend. Operators still need to pull an embedding-capable
        model into Ollama (e.g. ``nomic-embed-text``) — covered in
        docs/platform/copilot-local-llm.md."""
        _patch_chat_cfg(
            monkeypatch,
            _local_chat_cfg(base_url="http://ollama.lan:11434/v1"),
        )
        cfg = GraphitiConfig(embedder_base_url="")
        assert cfg.resolve_embedder_base_url() == "http://ollama.lan:11434/v1"


class TestApplyLocalGraphitiModels:
    """``_apply_local_graphiti_models`` rewires cloud model defaults
    to local-friendly slugs under ``CHAT_USE_LOCAL=true`` so a fresh
    install of AutoGPT + Ollama works end-to-end without setting a
    ``GRAPHITI_*_MODEL`` env var per slot. Mirrors dev's
    ``_apply_local_aux_models`` pattern on the chat side."""

    @pytest.mark.parametrize(
        "model_override",
        [None, "gpt-6-luna", "gpt-4.1-mini", "gpt-4o-mini"],
    )
    def test_rewrites_cloud_defaults_under_local(
        self, monkeypatch: pytest.MonkeyPatch, model_override: str | None
    ) -> None:
        _patch_chat_cfg(monkeypatch, _local_chat_cfg())
        if model_override is not None:
            monkeypatch.setenv("GRAPHITI_LLM_MODEL", model_override)
            monkeypatch.setenv("GRAPHITI_RERANKER_MODEL", model_override)
        cfg = GraphitiConfig()
        # llm_model: gpt-6-luna → Ornith-1.5-9B GGUF
        assert cfg.llm_model == "hf.co/ornith-ai/Ornith-1.5-9B-GGUF:Q4_K_M"
        # reranker reuses the same model (simpler prompts, avoids a
        # second Ollama pull).
        assert cfg.reranker_model == "hf.co/ornith-ai/Ornith-1.5-9B-GGUF:Q4_K_M"
        # embedder: text-embedding-3-small → nomic-embed-text
        assert cfg.embedder_model == "nomic-embed-text"

    def test_operator_override_passes_through(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Operators with custom Ollama tags (``qwen3:8b``,
        ``hf.co/...``) keep their override — the validator only
        rewrites *literal* cloud defaults."""
        _patch_chat_cfg(monkeypatch, _local_chat_cfg())
        monkeypatch.setenv("GRAPHITI_LLM_MODEL", "qwen3:8b")
        monkeypatch.setenv("GRAPHITI_RERANKER_MODEL", "custom-reranker:tag")
        monkeypatch.setenv("GRAPHITI_EMBEDDER_MODEL", "all-minilm")
        cfg = GraphitiConfig()
        assert cfg.llm_model == "qwen3:8b"
        assert cfg.reranker_model == "custom-reranker:tag"
        assert cfg.embedder_model == "all-minilm"

    def test_cloud_defaults_preserved_under_cloud_transport(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """OpenRouter / direct-Anthropic transports leave the cloud
        defaults alone — graphiti's ``gpt-6-luna`` stays put for
        anyone who isn't on a self-hosted backend."""
        _patch_chat_cfg(
            monkeypatch,
            ChatConfig(
                use_openrouter=True,
                api_key="or-key",
                base_url="https://openrouter.ai/api/v1",
            ),
        )
        cfg = GraphitiConfig()
        assert cfg.llm_model == "gpt-6-luna"
        assert cfg.reranker_model == "gpt-6-luna"
        assert cfg.embedder_model == "text-embedding-3-small"

    @pytest.mark.parametrize("model", ["gpt-6.1-terra", "gpt-5.6-luna"])
    def test_model_env_overrides_under_cloud_transport(
        self, monkeypatch: pytest.MonkeyPatch, model: str
    ) -> None:
        _patch_chat_cfg(
            monkeypatch,
            ChatConfig(
                use_openrouter=True,
                api_key="or-key",
                base_url="https://openrouter.ai/api/v1",
            ),
        )
        monkeypatch.setenv("GRAPHITI_LLM_MODEL", model)
        monkeypatch.setenv("GRAPHITI_RERANKER_MODEL", model)
        cfg = GraphitiConfig()
        assert cfg.llm_model == model
        assert cfg.reranker_model == model


class TestRetiredGraphitiModels:
    """OpenAI shuts the GPT-4o and GPT-4.1 models down on 2027-01-14, so a
    ``GRAPHITI_*_MODEL`` setting that still names one runs the default."""

    @pytest.mark.parametrize(
        "model",
        [
            "gpt-4.1-mini",
            "gpt-4.1-mini-2025-04-14",
            "gpt-4.1-nano",
            "openai/gpt-4o-mini",
            "gpt-4o",
            "gpt-4o-2024-05-13",
        ],
    )
    def test_a_retired_model_runs_the_default_under_cloud_transport(
        self, monkeypatch: pytest.MonkeyPatch, model: str
    ) -> None:
        _patch_chat_cfg(
            monkeypatch,
            ChatConfig(
                use_openrouter=True,
                api_key="or-key",
                base_url="https://openrouter.ai/api/v1",
            ),
        )
        monkeypatch.setenv("GRAPHITI_LLM_MODEL", model)
        monkeypatch.setenv("GRAPHITI_RERANKER_MODEL", model)
        cfg = GraphitiConfig()
        assert cfg.llm_model == "gpt-6-luna"
        assert cfg.reranker_model == "gpt-6-luna"

    @staticmethod
    def _cloud(monkeypatch: pytest.MonkeyPatch) -> None:
        _patch_chat_cfg(
            monkeypatch,
            ChatConfig(
                use_local=False,
                use_openrouter=True,
                api_key="or-key",
                base_url="https://openrouter.ai/api/v1",
            ),
        )

    def test_a_retired_reranker_keeps_its_openrouter_variant(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        self._cloud(monkeypatch)
        monkeypatch.setenv("GRAPHITI_RERANKER_MODEL", "openai/gpt-4o:floor")
        with caplog.at_level("WARNING"):
            cfg = GraphitiConfig(llm_base_url="")
        assert cfg.reranker_model == "gpt-6-luna"
        assert cfg.resolve_reranker_model() == "gpt-6-luna:floor"
        assert "with the variant floor on OpenRouter calls" in caplog.text

    @pytest.mark.parametrize("setting", ["nitro", ""])
    def test_a_retired_reranker_variant_wins_over_the_variant_setting(
        self, monkeypatch: pytest.MonkeyPatch, setting: str
    ) -> None:
        """As before retirement: a variant in the model name wins."""
        self._cloud(monkeypatch)
        monkeypatch.setenv("GRAPHITI_RERANKER_MODEL", "gpt-4.1-mini:floor")
        monkeypatch.setenv("GRAPHITI_RERANKER_OPENROUTER_VARIANT", setting)
        cfg = GraphitiConfig(llm_base_url="")
        assert cfg.resolve_reranker_model() == "gpt-6-luna:floor"

    @pytest.mark.parametrize("variant", ["extended", "free"])
    def test_a_retired_reranker_drops_a_variant_of_its_own_model(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        variant: str,
    ) -> None:
        self._cloud(monkeypatch)
        monkeypatch.setenv("GRAPHITI_RERANKER_MODEL", f"openai/gpt-4o:{variant}")
        with caplog.at_level("WARNING"):
            cfg = GraphitiConfig(llm_base_url="")
        assert cfg.resolve_reranker_model() == "gpt-6-luna:nitro"
        assert f"running gpt-6-luna without the variant {variant}" in caplog.text

    def test_a_retired_reranker_variant_is_not_sent_to_a_custom_endpoint(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._cloud(monkeypatch)
        monkeypatch.setenv("GRAPHITI_RERANKER_MODEL", "gpt-4.1-mini:floor")
        cfg = GraphitiConfig(llm_base_url="https://api.openai.com/v1")
        assert cfg.resolve_reranker_model() == "gpt-6-luna"

    def test_a_retired_reranker_with_a_variant_runs_local_under_local(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_chat_cfg(monkeypatch, _local_chat_cfg())
        monkeypatch.setenv("GRAPHITI_RERANKER_MODEL", "openai/gpt-4o:floor")
        cfg = GraphitiConfig(llm_base_url="")
        assert cfg.resolve_reranker_model() == (
            "hf.co/ornith-ai/Ornith-1.5-9B-GGUF:Q4_K_M"
        )

    def test_a_retired_extraction_model_logs_its_dropped_variant(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        self._cloud(monkeypatch)
        monkeypatch.setenv("GRAPHITI_LLM_MODEL", "openai/gpt-4o-mini:floor")
        with caplog.at_level("WARNING"):
            cfg = GraphitiConfig()
        assert cfg.llm_model == "gpt-6-luna"
        assert "running gpt-6-luna without the variant floor" in caplog.text


class TestAnthropicProvider:
    """``llm_provider="anthropic"``: Claude models, Anthropic's own key, and
    no OpenRouter variant; the OpenAI-compatible default is untouched."""

    def test_default_provider_is_openai_compatible(self) -> None:
        assert GraphitiConfig().llm_provider == "openai_compatible"

    def test_cloud_default_models_become_claude(self) -> None:
        cfg = GraphitiConfig(llm_provider="anthropic")
        assert cfg.llm_model == "claude-haiku-4-5"
        assert cfg.reranker_model == "claude-haiku-4-5"

    def test_pinned_models_pass_through(self) -> None:
        cfg = GraphitiConfig(
            llm_provider="anthropic",
            llm_model="claude-haiku-4-5-20251001",
            reranker_model="claude-haiku-4-5",
        )
        assert cfg.llm_model == "claude-haiku-4-5-20251001"
        assert cfg.reranker_model == "claude-haiku-4-5"

    @pytest.mark.parametrize("spelling", ["openai/gpt-6-luna", "gpt-6-luna:nitro"])
    def test_openrouter_spellings_of_the_default_become_claude(
        self, spelling: str
    ) -> None:
        cfg = GraphitiConfig(
            llm_provider="anthropic", llm_model=spelling, reranker_model=spelling
        )
        assert cfg.llm_model == "claude-haiku-4-5"
        assert cfg.reranker_model == "claude-haiku-4-5"

    @pytest.mark.parametrize("field", ["llm_model", "reranker_model"])
    def test_a_model_the_catalog_cannot_price_is_rejected(self, field: str) -> None:
        with pytest.raises(ValueError, match="no USD price"):
            GraphitiConfig(
                llm_provider="anthropic", **{field: "claude-haiku-4-5-latest"}
            )

    @pytest.mark.parametrize(
        "spelling, api_id",
        [
            ("anthropic/claude-haiku-4-5", "claude-haiku-4-5"),
            ("claude-haiku-4.5", "claude-haiku-4-5"),
            ("anthropic/claude-haiku-5.5", "claude-haiku-5-5"),
            ("openrouter/anthropic/claude-haiku-4.5:nitro", "claude-haiku-4-5"),
        ],
    )
    def test_a_pinned_model_is_sent_as_its_anthropic_id(
        self, spelling: str, api_id: str
    ) -> None:
        cfg = GraphitiConfig(
            llm_provider="anthropic", llm_model=spelling, reranker_model=spelling
        )
        assert cfg.llm_model == api_id
        assert cfg.reranker_model == api_id

    @pytest.mark.parametrize("field", ["llm_model", "reranker_model"])
    @pytest.mark.parametrize(
        "model", ["claude-sonnet-5-6", "anthropic/claude-opus-5.5"]
    )
    def test_a_model_that_refuses_forced_tool_use_is_rejected(
        self, field: str, model: str
    ) -> None:
        with pytest.raises(ValueError, match="forced tool use"):
            GraphitiConfig(llm_provider="anthropic", **{field: model})

    @pytest.mark.parametrize("field", ["llm_model", "reranker_model"])
    def test_a_priced_model_of_another_provider_is_rejected(self, field: str) -> None:
        with pytest.raises(ValueError, match="not a Claude model"):
            GraphitiConfig(llm_provider="anthropic", **{field: "gpt-6-sol"})

    def test_provider_is_read_from_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GRAPHITI_LLM_PROVIDER", "anthropic")
        assert GraphitiConfig().llm_model == "claude-haiku-4-5"

    def test_unknown_provider_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            GraphitiConfig(llm_provider="bogus")  # type: ignore[arg-type]

    def test_key_is_the_anthropic_key_not_the_chat_or_openrouter_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-direct")
        monkeypatch.setenv("CHAT_API_KEY", "chat-key")
        monkeypatch.setenv("OPEN_ROUTER_API_KEY", "or-key")
        assert GraphitiConfig(llm_provider="anthropic").resolve_llm_api_key() == (
            "sk-ant-direct"
        )

    def test_configured_key_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-direct")
        cfg = GraphitiConfig(llm_provider="anthropic", llm_api_key="mine")
        assert cfg.resolve_llm_api_key() == "mine"

    def test_no_anthropic_key_is_empty_even_with_other_keys(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CHAT_API_KEY", "chat-key")
        monkeypatch.setenv("OPEN_ROUTER_API_KEY", "or-key")
        assert GraphitiConfig(llm_provider="anthropic").resolve_llm_api_key() == ""

    def test_reranker_model_gets_no_openrouter_variant(self) -> None:
        cfg = GraphitiConfig(llm_provider="anthropic", llm_base_url="")
        assert cfg.resolve_reranker_model() == "claude-haiku-4-5"

    def test_local_transport_does_not_swap_the_claude_models(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _patch_chat_cfg(monkeypatch, _local_chat_cfg())
        cfg = GraphitiConfig(llm_provider="anthropic")
        assert cfg.llm_model == "claude-haiku-4-5"
        assert cfg.reranker_model == "claude-haiku-4-5"
        # The embedder still follows local transport.
        assert cfg.embedder_model == "nomic-embed-text"

    def test_embedder_is_not_touched(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "oa-key")
        cfg = GraphitiConfig(
            llm_provider="anthropic",
            embedder_base_url="http://localhost:8099/v1",
            embedder_model="qwen3-embedding-0.6b",
        )
        assert cfg.resolve_embedder_base_url() == "http://localhost:8099/v1"
        assert cfg.embedder_model == "qwen3-embedding-0.6b"
        assert cfg.resolve_embedder_api_key() == "oa-key"
