"""Unit tests for ChatConfig."""

import pytest
from pydantic import ValidationError

from backend.util.clients import OPENROUTER_BASE_URL

from .config import ChatConfig, _host_matches

# Env vars that the ChatConfig validators read — must be cleared so they don't
# override the explicit constructor values we pass in each test.  Includes the
# SDK/baseline model aliases so a leftover ``CHAT_MODEL=...`` in the developer
# or CI environment can't change whether
# ``_validate_sdk_model_vendor_compatibility`` raises.
_ENV_VARS_TO_CLEAR = (
    "CHAT_USE_E2B_SANDBOX",
    "CHAT_E2B_API_KEY",
    "E2B_API_KEY",
    "CHAT_USE_OPENROUTER",
    "CHAT_USE_CLAUDE_AGENT_SDK",
    "CHAT_USE_CLAUDE_CODE_SUBSCRIPTION",
    "CHAT_USE_LOCAL",
    "CHAT_API_KEY",
    "OPEN_ROUTER_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "CHAT_AUX_API_KEY",
    "CHAT_AUX_BASE_URL",
    "CHAT_DIRECT_ANTHROPIC_API_KEY",
    "CHAT_BASE_URL",
    "OPENROUTER_BASE_URL",
    "OPENAI_BASE_URL",
    "CHAT_CLAUDE_AGENT_CLI_PATH",
    "CLAUDE_AGENT_CLI_PATH",
    "CHAT_FAST_STANDARD_MODEL",
    "CHAT_FAST_MODEL",
    "CHAT_FAST_ADVANCED_MODEL",
    "CHAT_THINKING_STANDARD_MODEL",
    "CHAT_THINKING_ADVANCED_MODEL",
    "CHAT_MODEL",
    "CHAT_ADVANCED_MODEL",
    "CHAT_CLAUDE_AGENT_FALLBACK_MODEL",
    "CHAT_TITLE_MODEL",
    "CHAT_SIMULATION_MODEL",
    "CHAT_ONBOARDING_INTERVIEW_MODEL",
    "CHAT_STREAM_REPLAY_COUNT",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _ENV_VARS_TO_CLEAR:
        monkeypatch.delenv(var, raising=False)


def _make_direct_safe_config(**kwargs) -> ChatConfig:
    """Build a ``ChatConfig`` for tests that pass ``use_openrouter=False``
    but aren't exercising the SDK vendor-compatibility validator.

    Pins ``thinking_standard_model``/``thinking_advanced_model`` to anthropic/*
    so the construction passes ``_validate_sdk_model_vendor_compatibility``
    without each test having to repeat the override.  Also sets
    ``aux_api_key`` so the new aux-credentials validator passes by
    default — tests that target that specific check should pass
    ``aux_api_key=None`` (and clear ``api_key``/``base_url``) to opt
    in to its trip.
    """
    defaults: dict = {
        "thinking_standard_model": "anthropic/claude-sonnet-4-6",
        "thinking_advanced_model": "anthropic/claude-opus-4-7",
        "aux_api_key": "or-aux-key",
    }
    defaults.update(kwargs)
    return ChatConfig(**defaults)


class TestOpenrouterActive:
    """Tests for the openrouter_active property."""

    def test_enabled_with_credentials_returns_true(self):
        cfg = ChatConfig(
            use_openrouter=True,
            api_key="or-key",
            base_url="https://openrouter.ai/api/v1",
        )
        assert cfg.openrouter_active is True

    def test_enabled_but_missing_api_key_returns_false(self):
        cfg = ChatConfig(
            use_openrouter=True,
            api_key=None,
            base_url="https://openrouter.ai/api/v1",
        )
        assert cfg.openrouter_active is False

    def test_disabled_returns_false_despite_credentials(self):
        cfg = _make_direct_safe_config(
            use_openrouter=False,
            api_key="or-key",
            base_url="https://openrouter.ai/api/v1",
        )
        assert cfg.openrouter_active is False

    def test_strips_v1_suffix_and_still_valid(self):
        cfg = ChatConfig(
            use_openrouter=True,
            api_key="or-key",
            base_url="https://openrouter.ai/api/v1",
        )
        assert cfg.openrouter_active is True

    def test_invalid_base_url_returns_false(self):
        cfg = ChatConfig(
            use_openrouter=True,
            api_key="or-key",
            base_url="not-a-url",
        )
        assert cfg.openrouter_active is False


class TestE2BActive:
    """Tests for the e2b_active property — single source of truth for E2B usage."""

    def test_both_enabled_and_key_present_returns_true(self):
        """e2b_active is True when use_e2b_sandbox=True and e2b_api_key is set."""
        cfg = ChatConfig(use_e2b_sandbox=True, e2b_api_key="test-key")
        assert cfg.e2b_active is True

    def test_enabled_but_missing_key_returns_false(self):
        """e2b_active is False when use_e2b_sandbox=True but e2b_api_key is absent."""
        cfg = ChatConfig(use_e2b_sandbox=True, e2b_api_key=None)
        assert cfg.e2b_active is False

    def test_disabled_returns_false(self):
        """e2b_active is False when use_e2b_sandbox=False regardless of key."""
        cfg = ChatConfig(use_e2b_sandbox=False, e2b_api_key="test-key")
        assert cfg.e2b_active is False


class TestClaudeAgentCliPathEnvFallback:
    """``claude_agent_cli_path`` accepts both the Pydantic-prefixed
    ``CHAT_CLAUDE_AGENT_CLI_PATH`` env var and the unprefixed
    ``CLAUDE_AGENT_CLI_PATH`` form (mirrors ``api_key`` / ``base_url``).
    """

    def test_prefixed_env_var_is_picked_up(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        fake_cli = tmp_path / "fake-claude"
        fake_cli.write_text("#!/bin/sh\n")
        fake_cli.chmod(0o755)
        monkeypatch.setenv("CHAT_CLAUDE_AGENT_CLI_PATH", str(fake_cli))
        cfg = ChatConfig()
        assert cfg.claude_agent_cli_path == str(fake_cli)

    def test_unprefixed_env_var_is_picked_up(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        fake_cli = tmp_path / "fake-claude"
        fake_cli.write_text("#!/bin/sh\n")
        fake_cli.chmod(0o755)
        monkeypatch.setenv("CLAUDE_AGENT_CLI_PATH", str(fake_cli))
        cfg = ChatConfig()
        assert cfg.claude_agent_cli_path == str(fake_cli)

    def test_prefixed_wins_over_unprefixed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        prefixed_cli = tmp_path / "fake-claude-prefixed"
        prefixed_cli.write_text("#!/bin/sh\n")
        prefixed_cli.chmod(0o755)
        unprefixed_cli = tmp_path / "fake-claude-unprefixed"
        unprefixed_cli.write_text("#!/bin/sh\n")
        unprefixed_cli.chmod(0o755)
        monkeypatch.setenv("CHAT_CLAUDE_AGENT_CLI_PATH", str(prefixed_cli))
        monkeypatch.setenv("CLAUDE_AGENT_CLI_PATH", str(unprefixed_cli))
        cfg = ChatConfig()
        assert cfg.claude_agent_cli_path == str(prefixed_cli)

    def test_no_env_var_defaults_to_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        cfg = ChatConfig()
        assert cfg.claude_agent_cli_path is None

    def test_nonexistent_path_raises_validation_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Non-existent CLI path must be rejected at config time, not at
        runtime when subprocess.run fails with an opaque OS error."""
        monkeypatch.setenv(
            "CLAUDE_AGENT_CLI_PATH", "/opt/nonexistent/claude-cli-binary"
        )
        with pytest.raises(Exception, match="does not exist"):
            ChatConfig()

    def test_non_executable_path_raises_validation_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        """Path that exists but is not executable must be rejected."""
        non_exec = tmp_path / "claude-not-executable"
        non_exec.write_text("#!/bin/sh\n")
        non_exec.chmod(0o644)  # readable but not executable
        monkeypatch.setenv("CLAUDE_AGENT_CLI_PATH", str(non_exec))
        with pytest.raises(Exception, match="not executable"):
            ChatConfig()

    def test_directory_path_raises_validation_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        """Path pointing to a directory must be rejected."""
        monkeypatch.setenv("CLAUDE_AGENT_CLI_PATH", str(tmp_path))
        with pytest.raises(Exception, match="not a regular file"):
            ChatConfig()


class TestSdkModelVendorCompatibility:
    """``model_validator`` that fails fast on SDK model vs routing-mode
    mismatch — see PR #12878 iteration-2 review.  Mirrors the runtime
    guard in ``_normalize_model_name`` so misconfig surfaces at boot
    instead of as a 500 on the first SDK turn."""

    def test_direct_anthropic_with_kimi_override_raises(self):
        """A non-Anthropic SDK model must fail at config load when the
        deployment has no OpenRouter credentials."""
        with pytest.raises(
            Exception, match=r"Direct-Anthropic mode.*anthropic/\* model"
        ):
            ChatConfig(
                use_openrouter=False,
                api_key=None,
                base_url=None,
                use_claude_code_subscription=False,
                thinking_standard_model="moonshotai/kimi-k2.6",
            )

    def test_direct_anthropic_with_anthropic_default_succeeds(self):
        """Direct-Anthropic mode is fine when both SDK slugs are anthropic/*
        — which is the default after the LD-routed model rollout."""
        cfg = ChatConfig(
            use_openrouter=False,
            api_key=None,
            base_url=None,
            use_claude_code_subscription=False,
            # Aux key satisfies the aux-credential validator (this test
            # focuses on the SDK-vendor validator); without it the
            # default ``openai/gpt-4o-mini`` title model trips the new
            # aux check.
            aux_api_key="or-aux-key",
        )
        assert cfg.thinking_standard_model == "anthropic/claude-sonnet-5-5"

    def test_openrouter_with_kimi_override_succeeds(self):
        """Kimi slug round-trips cleanly when OpenRouter is on — exercised
        via the LD-flag override path in production."""
        cfg = ChatConfig(
            use_openrouter=True,
            api_key="or-key",
            base_url="https://openrouter.ai/api/v1",
            use_claude_code_subscription=False,
            thinking_standard_model="moonshotai/kimi-k2.6",
        )
        assert cfg.thinking_standard_model == "moonshotai/kimi-k2.6"

    def test_subscription_mode_skips_check(self):
        """Subscription path resolves the model to None and bypasses
        ``_normalize_model_name``, so the slug check is skipped."""
        # ``direct_anthropic_api_key`` + Anthropic ``title_model`` keep the
        # separate aux-client validator (``_validate_aux_client_for_direct_main``)
        # happy — without those, subscription mode + use_openrouter=False
        # would trip the aux-401 / non-Anthropic-title trap before the SDK
        # check we're targeting here runs.
        cfg = ChatConfig(
            use_openrouter=False,
            api_key=None,
            base_url=None,
            direct_anthropic_api_key="sk-ant-test",
            use_claude_code_subscription=True,
            title_model="anthropic/claude-haiku-4-5",
        )
        assert cfg.use_claude_code_subscription is True

    def test_advanced_tier_also_validated(self):
        """Both standard and advanced SDK slugs are checked."""
        with pytest.raises(Exception, match="thinking_advanced_model"):
            ChatConfig(
                use_openrouter=False,
                api_key=None,
                base_url=None,
                use_claude_code_subscription=False,
                thinking_standard_model="anthropic/claude-sonnet-4-6",
                thinking_advanced_model="moonshotai/kimi-k2.6",
            )

    def test_fallback_model_also_validated(self):
        """``claude_agent_fallback_model`` flows through
        ``_normalize_model_name`` via ``_resolve_fallback_model`` so the
        same direct-Anthropic guard applies."""
        with pytest.raises(Exception, match="claude_agent_fallback_model"):
            ChatConfig(
                use_openrouter=False,
                api_key=None,
                base_url=None,
                use_claude_code_subscription=False,
                thinking_standard_model="anthropic/claude-sonnet-4-6",
                thinking_advanced_model="anthropic/claude-opus-4-7",
                claude_agent_fallback_model="moonshotai/kimi-k2.6",
            )

    def test_credentialless_default_construct_does_not_raise(self):
        """Build environments and OpenAPI-schema export jobs construct
        ``ChatConfig()`` with no API keys in the env; the SDK vendor
        validator must NOT trip on that case. Regression guard against
        the descriptor-refactor where the validator started reading
        ``self.transport.sdk_model_vendor_constraint`` (which falls
        through to ``direct_anthropic`` when openrouter creds are
        missing) instead of the explicit ``use_openrouter`` flag.

        The contract: as long as the operator hasn't *explicitly* set
        ``use_openrouter=False``, the validator skips — no boot-time
        error for "haven't wired up creds yet"."""
        # Simulates a fresh build env: default flags, no creds. No
        # ``thinking_*_model`` overrides so the field defaults
        # (``anthropic/...``) wouldn't trip the check anyway, but the
        # important assertion is that construction succeeds at all.
        cfg = ChatConfig(api_key=None, base_url=None)
        assert cfg.use_openrouter is True
        assert cfg.api_key is None

    def test_credentialless_default_with_non_anthropic_override_does_not_raise(
        self,
    ):
        """Same as above but with an explicit non-anthropic SDK model
        slug. Still must construct cleanly because the operator has not
        opted out of OpenRouter — the runtime guard catches the actual
        mismatch on the first SDK turn."""
        cfg = ChatConfig(
            api_key=None,
            base_url=None,
            thinking_standard_model="moonshotai/kimi-k2.6",
        )
        assert cfg.thinking_standard_model == "moonshotai/kimi-k2.6"

    def test_fast_standard_model_also_validated(self):
        """Baseline (fast) tier slugs flow through the same
        ``normalize_model_for_transport``, so the validator must catch
        non-Anthropic fast-path slugs at boot — otherwise they'd fail
        per-turn at runtime when LD or env serves them."""
        with pytest.raises(Exception, match="fast_standard_model"):
            ChatConfig(
                use_openrouter=False,
                api_key=None,
                base_url=None,
                use_claude_code_subscription=False,
                thinking_standard_model="anthropic/claude-sonnet-4-6",
                thinking_advanced_model="anthropic/claude-opus-4-7",
                fast_standard_model="moonshotai/kimi-k2.6",
            )

    def test_bare_non_claude_slug_rejected(self):
        """Bare slugs without the ``vendor/`` prefix must start with
        ``claude-`` — otherwise the runtime ``normalize_model_for_transport``
        would 500 every request.  Pre-fix, a bare ``gpt-4o-mini`` slug
        slipped through the ``"/" not in value`` short-circuit."""
        with pytest.raises(Exception, match="thinking_standard_model"):
            ChatConfig(
                use_openrouter=False,
                api_key=None,
                base_url=None,
                use_claude_code_subscription=False,
                thinking_standard_model="gpt-4o-mini",
                thinking_advanced_model="anthropic/claude-opus-4-7",
                aux_api_key="or-aux-key",
            )

    def test_bare_claude_slug_accepted(self):
        """Bare ``claude-*`` slugs (the Anthropic Messages API's native
        form, e.g. ``claude-3-5-sonnet-20241022``) must pass."""
        cfg = ChatConfig(
            use_openrouter=False,
            api_key=None,
            base_url=None,
            use_claude_code_subscription=False,
            thinking_standard_model="claude-sonnet-4-6",
            thinking_advanced_model="anthropic/claude-opus-4-7",
            aux_api_key="or-aux-key",
        )
        assert cfg.thinking_standard_model == "claude-sonnet-4-6"

    def test_fast_advanced_model_also_validated(self):
        with pytest.raises(Exception, match="fast_advanced_model"):
            ChatConfig(
                use_openrouter=False,
                api_key=None,
                base_url=None,
                use_claude_code_subscription=False,
                thinking_standard_model="anthropic/claude-sonnet-4-6",
                thinking_advanced_model="anthropic/claude-opus-4-7",
                fast_advanced_model="openai/gpt-5",
            )

    def test_empty_fallback_skipped(self):
        """Empty ``claude_agent_fallback_model`` (no fallback configured)
        must not trip the validator — the fallback-disabled state is
        intentional and shouldn't require a placeholder anthropic/* slug."""
        cfg = ChatConfig(
            use_openrouter=False,
            api_key=None,
            base_url=None,
            use_claude_code_subscription=False,
            thinking_standard_model="anthropic/claude-sonnet-4-6",
            thinking_advanced_model="anthropic/claude-opus-4-7",
            claude_agent_fallback_model="",
            aux_api_key="or-aux-key",
        )
        assert cfg.claude_agent_fallback_model == ""


class TestTransportProfile:
    """The ``transport`` property is the single source of truth for
    per-transport behaviour — every other check (SDK gate, vendor
    constraint, api_key fallback, aux-model derivation) reads it
    instead of branching on ``use_X`` flags directly. These tests
    pin the descriptor table so a hidden change to either the
    profile contents or the ``effective_transport`` selection
    surfaces immediately."""

    def test_local_profile_shape(self):
        cfg = ChatConfig(use_local=True, api_key="ollama", base_url="http://h:11434/v1")
        p = cfg.transport
        assert p.name == "local"
        assert p.supports_sdk is False
        assert p.sdk_model_vendor_constraint is None
        assert p.api_key_fallback_envs == ()
        assert p.inherit_fast_model_for_aux is True
        assert p.cost_log_provider == "ollama"
        assert p.dispatch_provider == "ollama"
        assert p.supports_flex_tier is False

    def test_openrouter_profile_shape(self):
        cfg = ChatConfig(
            use_openrouter=True,
            api_key="or-key",
            base_url="https://openrouter.ai/api/v1",
        )
        p = cfg.transport
        assert p.name == "openrouter"
        assert p.supports_sdk is True
        assert p.sdk_model_vendor_constraint is None
        assert "OPEN_ROUTER_API_KEY" in p.api_key_fallback_envs
        assert "OPENAI_API_KEY" in p.api_key_fallback_envs
        assert p.inherit_fast_model_for_aux is False
        assert p.cost_log_provider == "open_router"
        assert p.dispatch_provider == "open_router"
        assert p.supports_flex_tier is True

    def test_subscription_profile_shape(self):
        cfg = _make_direct_safe_config(use_claude_code_subscription=True)
        p = cfg.transport
        assert p.name == "subscription"
        assert p.supports_sdk is True
        assert p.sdk_model_vendor_constraint is None
        assert p.api_key_fallback_envs == ()
        assert p.inherit_fast_model_for_aux is False
        assert p.cost_log_provider == "anthropic"
        assert p.dispatch_provider == "anthropic"
        assert p.supports_flex_tier is False

    def test_direct_anthropic_profile_shape(self):
        cfg = _make_direct_safe_config(
            use_openrouter=False, api_key=None, base_url=None
        )
        p = cfg.transport
        assert p.name == "direct_anthropic"
        assert p.supports_sdk is True
        assert p.sdk_model_vendor_constraint == "anthropic"
        assert p.cost_log_provider == "anthropic"
        assert p.dispatch_provider == "anthropic"
        assert p.supports_flex_tier is False

    def test_thinking_available_alias_matches_profile(self):
        """``thinking_available`` is a backwards-compat alias used by
        ``executor.processor.resolve_use_sdk`` — must stay in
        sync with ``transport.supports_sdk``."""
        for kwargs in (
            dict(use_local=True, api_key="ollama", base_url="http://h:11434/v1"),
            dict(use_claude_code_subscription=True),
            dict(
                use_openrouter=True,
                api_key="or-key",
                base_url="https://openrouter.ai/api/v1",
            ),
        ):
            cfg = _make_direct_safe_config(**kwargs)
            assert cfg.thinking_available == cfg.transport.supports_sdk


class TestApiKeyFallback:
    """The fallback chain (``OPEN_ROUTER_API_KEY`` → ``OPENAI_API_KEY``)
    fires from a model_validator that reads
    ``self.transport.api_key_fallback_envs`` — so each transport gets
    its own policy without scattered env checks."""

    def test_local_does_not_fall_back_to_openai_key(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """Critical safety check: a stray ``OPENAI_API_KEY`` (set by users
        for graphiti / embedders) must not silently bind to Otto's
        local Ollama endpoint as the bearer token. The fallback chain
        for local is empty by design — and the
        ``_validate_local_transport_requirements`` guard surfaces the
        missing ``CHAT_API_KEY`` as an explicit boot-time error rather
        than letting the leaked OpenAI key be quietly accepted."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-leaked-from-graphiti")
        with pytest.raises(Exception, match=r"CHAT_API_KEY"):
            ChatConfig(use_local=True, base_url="http://h:11434/v1")

    def test_openrouter_falls_back_to_open_router_api_key(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("OPEN_ROUTER_API_KEY", "or-fallback")
        cfg = ChatConfig(use_openrouter=True, base_url="https://openrouter.ai/api/v1")
        assert cfg.api_key == "or-fallback"

    def test_explicit_api_key_wins_over_env_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
        cfg = ChatConfig(
            use_openrouter=True,
            api_key="explicit",
            base_url="https://openrouter.ai/api/v1",
        )
        assert cfg.api_key == "explicit"


class TestLocalAuxModels:
    """``title_model`` / ``simulation_model`` cloud defaults instant-404
    on a local backend; under the local transport they inherit the
    operator's ``fast_standard_model`` so the local install needs only
    one model slug instead of three."""

    def test_local_inherits_fast_model(self):
        cfg = ChatConfig(
            use_local=True,
            api_key="ollama",
            base_url="http://h:11434/v1",
            fast_standard_model="llama3.1:8b-instruct-q4_K_M",
        )
        assert cfg.title_model == "llama3.1:8b-instruct-q4_K_M"
        assert cfg.simulation_model == "llama3.1:8b-instruct-q4_K_M"
        # ``fast_advanced_model`` must inherit too — without it, the
        # "advanced" tier button in the UI sends the cloud opus slug to
        # Ollama and 404s. Boot-time vendor validator is skipped under
        # local transport so the misconfig wouldn't surface until the
        # first advanced-tier turn.
        assert cfg.fast_advanced_model == "llama3.1:8b-instruct-q4_K_M"

    def test_explicit_aux_model_wins(self):
        """Operators who genuinely want a different aux model (e.g.
        a tiny ``qwen3:0.6b`` for titles) must still be able to override."""
        cfg = ChatConfig(
            use_local=True,
            api_key="ollama",
            base_url="http://h:11434/v1",
            fast_standard_model="llama3.1:8b-instruct-q4_K_M",
            title_model="qwen3:0.6b",
            simulation_model="qwen3:4b",
            fast_advanced_model="llama3.1:70b",
        )
        assert cfg.title_model == "qwen3:0.6b"
        assert cfg.simulation_model == "qwen3:4b"
        assert cfg.fast_advanced_model == "llama3.1:70b"

    def test_non_default_cloud_slug_rewritten_under_local(self):
        """Any ``provider/slug`` value is rewritten to ``fast_standard_model``
        under local transport — not just the exact cloud default. Operators
        who pinned a cloud slug (e.g. ``anthropic/claude-opus-4.6``) before
        adding ``CHAT_USE_LOCAL=true`` would otherwise hit a 404 on the
        first advanced-tier turn (``_validate_sdk_model_vendor_compatibility``
        is skipped under local so nothing catches it at boot)."""
        cfg = ChatConfig(
            use_local=True,
            api_key="ollama",
            base_url="http://h:11434/v1",
            fast_standard_model="llama3.1:8b-instruct-q4_K_M",
            title_model="openai/gpt-4o-mini",
            simulation_model="google/gemini-2.5-flash",
            fast_advanced_model="anthropic/claude-opus-4.6",
        )
        assert cfg.title_model == "llama3.1:8b-instruct-q4_K_M"
        assert cfg.simulation_model == "llama3.1:8b-instruct-q4_K_M"
        assert cfg.fast_advanced_model == "llama3.1:8b-instruct-q4_K_M"

    def test_cloud_transport_does_not_inherit(self):
        """Cloud transports leave the per-field cloud defaults alone — an
        operator might genuinely want gpt-4o-mini for titles even though
        their primary model is anthropic/claude-sonnet-5-5."""
        cfg = ChatConfig(
            use_openrouter=True,
            api_key="or-key",
            base_url="https://openrouter.ai/api/v1",
        )
        assert cfg.title_model == "anthropic/claude-haiku-5.5"
        assert cfg.simulation_model == "google/gemini-2.5-flash-lite"
        assert cfg.fast_advanced_model == "anthropic/claude-opus-5-5"


class TestLocalRequirementsValidator:
    """``_validate_local_transport_requirements`` rejects the silent
    misconfig where ``CHAT_USE_LOCAL=true`` was set but the operator
    forgot to provide either an endpoint or an api key. Without it the
    base_url field validator silently fills the OpenRouter default and
    Otto's first turn 401s — much worse UX than a startup error
    pointing at the missing env var."""

    def test_explicit_base_url_and_api_key_succeeds(self):
        cfg = ChatConfig(use_local=True, api_key="ollama", base_url="http://h:11434/v1")
        assert cfg.transport.name == "local"

    def test_missing_base_url_raises(self):
        """No CHAT_BASE_URL → base_url field defaults to OpenRouter — the
        validator should catch it and refuse to boot."""
        with pytest.raises(Exception, match=r"CHAT_BASE_URL"):
            ChatConfig(use_local=True, api_key="ollama")

    def test_explicit_openrouter_base_url_under_local_raises(self):
        """Even if the operator copy-pasted the OpenRouter URL into
        CHAT_BASE_URL by mistake, the validator catches it — local
        transport against the OpenRouter endpoint is never intentional."""
        with pytest.raises(Exception, match=r"CHAT_BASE_URL"):
            ChatConfig(use_local=True, api_key="ollama", base_url=OPENROUTER_BASE_URL)

    def test_missing_api_key_raises(self):
        with pytest.raises(Exception, match=r"CHAT_API_KEY"):
            ChatConfig(use_local=True, base_url="http://h:11434/v1")

    def test_cloud_transport_unaffected(self):
        """Validator must not fire for non-local transports — they have
        their own (existing) credential handling and base_url defaults."""
        cfg = ChatConfig(
            use_openrouter=True,
            api_key="or-key",
            base_url="https://openrouter.ai/api/v1",
        )
        assert cfg.transport.name == "openrouter"


class TestLocalTransport:
    """``use_local=True`` exposes a 4th ``effective_transport`` value
    (``'local'``) for self-hosted OpenAI-compatible endpoints (Ollama et al.).

    Local transport is mutually exclusive with the SDK path because the
    Claude Agent SDK CLI speaks Anthropic's wire protocol and Ollama
    doesn't implement it. ``thinking_available`` reports this so the
    request layer can downgrade gracefully (see
    ``executor.processor.resolve_use_sdk``)."""

    def test_local_transport_overrides_subscription(self):
        """An operator opting into local self-hosting must not have their
        choice silently bypassed by an inherited subscription token."""
        cfg = ChatConfig(
            use_local=True,
            use_claude_code_subscription=True,
            api_key="ollama",
            base_url="http://host.docker.internal:11434/v1",
        )
        assert cfg.effective_transport == "local"

    def test_local_transport_overrides_openrouter(self):
        """Same defense for OpenRouter credentials that happen to be in
        the env (CI inheritance, dev workstation, etc.). Note we use a
        non-OpenRouter ``base_url`` here because ``use_local=True`` with
        the OpenRouter URL is rejected by
        ``_validate_local_transport_requirements`` — that combo is
        almost always a typo, and the validator surfaces it at boot
        rather than silently routing to OpenRouter."""
        cfg = ChatConfig(
            use_local=True,
            use_openrouter=True,
            api_key="or-key",
            base_url="http://h:11434/v1",
        )
        assert cfg.effective_transport == "local"

    def test_thinking_available_false_under_local(self):
        cfg = ChatConfig(
            use_local=True,
            api_key="ollama",
            base_url="http://localhost:11434/v1",
        )
        assert cfg.thinking_available is False

    def test_thinking_available_true_otherwise(self):
        """Every non-local transport can serve SDK turns — the Claude
        Agent CLI works against subscription, OpenRouter, or direct
        Anthropic auth."""
        for kwargs in (
            dict(use_claude_code_subscription=True),
            dict(
                use_openrouter=True,
                api_key="or-key",
                base_url="https://openrouter.ai/api/v1",
            ),
            dict(use_openrouter=False, api_key=None, base_url=None),
        ):
            cfg = _make_direct_safe_config(**kwargs)
            assert cfg.thinking_available is True

    def test_local_skips_sdk_vendor_validator(self):
        """Operators on local transport must not be forced to set
        anthropic/* placeholders for SDK fields they will never use."""
        cfg = ChatConfig(
            use_local=True,
            use_openrouter=False,
            api_key="ollama",
            base_url="http://localhost:11434/v1",
            thinking_standard_model="llama3.2:3b",
            thinking_advanced_model="llama3.1:8b",
            claude_agent_fallback_model="phi3:mini",
        )
        assert cfg.thinking_standard_model == "llama3.2:3b"

    def test_default_use_local_is_false(self):
        """Default deployments stay on the existing transports."""
        cfg = ChatConfig()
        assert cfg.use_local is False
        assert cfg.effective_transport != "local"
        assert cfg.thinking_available is True

    def test_env_var_picked_up(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CHAT_USE_LOCAL", "true")
        monkeypatch.setenv("CHAT_API_KEY", "ollama")
        monkeypatch.setenv("CHAT_BASE_URL", "http://ollama:11434/v1")
        cfg = ChatConfig()
        assert cfg.use_local is True
        assert cfg.effective_transport == "local"


class TestStreamReplayCount:
    """``stream_replay_count`` is the SSE reconnect replay batch size."""

    def test_default_is_200(self):
        cfg = ChatConfig()
        assert cfg.stream_replay_count == 200

    def test_env_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CHAT_STREAM_REPLAY_COUNT", "500")
        cfg = ChatConfig()
        assert cfg.stream_replay_count == 500

    def test_zero_rejected(self):
        """count=0 would make XREAD replay nothing — rejected via ge=1."""
        with pytest.raises(Exception):
            ChatConfig(stream_replay_count=0)


class TestBaselineProvider:
    """``baseline_provider`` keeps the baseline wire format and cost attribution
    aligned with the endpoint ``main_client_credentials`` actually dials."""

    def test_subscription_with_openrouter_creds_resolves_to_openrouter(self):
        """Subscription + OR creds present routes the baseline OpenAI-compat
        client to OpenRouter (the CLI's OAuth can't drive it), so the wire
        format must be OpenRouter too. Regression for keying the dialect on
        ``transport.name == "openrouter"`` — ``"subscription"`` here — which
        sent direct-Anthropic shape to the OR endpoint."""
        cfg = ChatConfig(
            use_claude_code_subscription=True,
            use_openrouter=True,
            api_key="or-key",
            base_url="https://openrouter.ai/api/v1",
        )
        # The endpoint and the dialect must agree.
        assert cfg.effective_transport == "subscription"
        assert cfg.main_client_credentials == (
            "or-key",
            "https://openrouter.ai/api/v1",
        )
        assert cfg.baseline_provider == "openrouter"

    def test_subscription_without_openrouter_resolves_to_anthropic(self):
        cfg = _make_direct_safe_config(use_claude_code_subscription=True)
        assert cfg.baseline_provider == "anthropic"

    def test_local_creds_do_not_leak_to_openrouter(self):
        """A local install whose default ``api_key="ollama"`` satisfies the
        shape-only ``openrouter_active`` must still resolve to ``local`` so OR
        request shape never leaks into local turns."""
        cfg = ChatConfig(
            use_local=True,
            use_openrouter=True,
            api_key="ollama",
            base_url="http://h:11434/v1",
        )
        assert cfg.baseline_provider == "local"

    def test_openrouter_transport_resolves_to_openrouter(self):
        cfg = ChatConfig(
            use_openrouter=True,
            api_key="or-key",
            base_url="https://openrouter.ai/api/v1",
        )
        assert cfg.baseline_provider == "openrouter"

    def test_direct_mode_resolves_to_anthropic(self):
        cfg = _make_direct_safe_config(
            use_openrouter=False,
            direct_anthropic_api_key="anthropic-key",
            api_key=None,
            base_url=None,
        )
        assert cfg.baseline_provider == "anthropic"


class TestMainClientCredentials:
    """``main_client_credentials`` picks the right (api_key, base_url) per transport."""

    def test_openrouter_mode_returns_main_creds(self):
        cfg = ChatConfig(
            use_openrouter=True,
            api_key="or-key",
            base_url="https://openrouter.ai/api/v1",
        )
        assert cfg.main_client_credentials == (
            "or-key",
            "https://openrouter.ai/api/v1",
        )

    def test_direct_mode_returns_anthropic_creds(self):
        cfg = _make_direct_safe_config(
            use_openrouter=False,
            direct_anthropic_api_key="anthropic-key",
            api_key="or-key-leftover",
        )
        api_key, base_url = cfg.main_client_credentials
        assert api_key == "anthropic-key"
        assert base_url == "https://api.anthropic.com/v1/"


class TestAuxClientCredentials:
    """``aux_client_credentials`` keeps aux calls on OpenRouter even in direct mode."""

    def test_default_falls_back_to_main_creds(self):
        cfg = ChatConfig(
            use_openrouter=True,
            api_key="or-key",
            base_url="https://openrouter.ai/api/v1",
            aux_api_key=None,
            aux_base_url=None,
        )
        # Single-key deployment: aux mirrors main.
        assert cfg.aux_client_credentials == (
            "or-key",
            "https://openrouter.ai/api/v1",
        )

    def test_leftover_or_env_does_not_force_aux_to_or_in_direct_mode(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        # Migration scenario: deployment was on OR (env still has
        # ``OPEN_ROUTER_API_KEY``), now flipped to direct-Anthropic
        # without explicit aux split.  The aux key validator must NOT
        # auto-pull the leftover OR env (would 401 vs Anthropic URL);
        # aux must inherit ``main_client_credentials`` (Anthropic).
        monkeypatch.setenv("OPEN_ROUTER_API_KEY", "leftover-or-key")
        cfg = _make_direct_safe_config(
            use_openrouter=False,
            direct_anthropic_api_key="anthropic-key",
            api_key=None,
            base_url=None,
            aux_api_key=None,
            aux_base_url=None,
            title_model="anthropic/claude-haiku-4-5",
        )
        api_key, base_url = cfg.aux_client_credentials
        assert api_key == "anthropic-key"
        assert base_url == "https://api.anthropic.com/v1/"
        assert cfg.aux_provider_label == "anthropic"

    def test_unset_aux_falls_back_to_main_client_creds_in_direct_mode(self):
        # Single-key direct-Anthropic deployment: aux env vars unset
        # → aux must inherit ``main_client_credentials`` (Anthropic),
        # NOT the raw ``api_key`` / ``base_url`` which default to OR
        # with no key.  Otherwise aux silently gets
        # ``(None, https://openrouter.ai/api/v1)`` and 401s on every
        # title call.
        cfg = _make_direct_safe_config(
            use_openrouter=False,
            direct_anthropic_api_key="anthropic-key",
            api_key=None,
            base_url=None,
            aux_api_key=None,
            aux_base_url=None,
            title_model="anthropic/claude-haiku-4-5",
        )
        api_key, base_url = cfg.aux_client_credentials
        assert api_key == "anthropic-key"
        assert base_url == "https://api.anthropic.com/v1/"
        assert cfg.aux_uses_openrouter is False
        assert cfg.aux_provider_label == "anthropic"

    def test_explicit_aux_overrides_main(self):
        cfg = _make_direct_safe_config(
            use_openrouter=False,
            direct_anthropic_api_key="anthropic-key",
            aux_api_key="or-aux-key",
            aux_base_url="https://openrouter.ai/api/v1",
        )
        # Direct main + OR aux: aux client stays on OpenRouter.
        assert cfg.aux_client_credentials == (
            "or-aux-key",
            "https://openrouter.ai/api/v1",
        )

    def test_aux_uses_openrouter_true_for_or_url(self):
        cfg = ChatConfig(
            use_openrouter=True,
            api_key="or-key",
            base_url="https://openrouter.ai/api/v1",
        )
        assert cfg.aux_uses_openrouter is True

    def test_aux_uses_openrouter_false_for_other_url(self):
        # Anthropic-pointed aux + Anthropic title — valid pure-Anthropic
        # deployment.  Title must be Anthropic per the new validator.
        cfg = _make_direct_safe_config(
            use_openrouter=False,
            direct_anthropic_api_key="anthropic-key",
            api_key="anthropic-key",
            base_url="https://api.anthropic.com/v1/",
            aux_base_url="https://api.anthropic.com/v1/",
            aux_api_key="anthropic-key",
            title_model="anthropic/claude-haiku-4-5",
        )
        assert cfg.aux_uses_openrouter is False


class TestAuxProviderLabel:
    """``aux_provider_label`` tracks the aux client's actual transport for cost-log rows."""

    def test_openrouter_url_returns_open_router(self):
        cfg = ChatConfig(
            use_openrouter=True,
            api_key="or-key",
            base_url="https://openrouter.ai/api/v1",
        )
        assert cfg.aux_provider_label == "open_router"

    def test_anthropic_url_returns_anthropic(self):
        # Single-key direct-Anthropic deployment: aux inherits the
        # main creds (Anthropic-pointed).  Cost row must land under
        # "anthropic", not the misleading "openai" fallback.
        cfg = _make_direct_safe_config(
            use_openrouter=False,
            direct_anthropic_api_key="anthropic-key",
            api_key="anthropic-key",
            base_url="https://api.anthropic.com/v1/",
            aux_api_key=None,
            aux_base_url=None,
            title_model="anthropic/claude-haiku-4-5",
        )
        assert cfg.aux_provider_label == "anthropic"

    def test_other_url_returns_openai(self):
        cfg = ChatConfig(
            use_openrouter=True,
            api_key="key",
            base_url="https://api.openai.com/v1",
            aux_api_key=None,
            aux_base_url=None,
        )
        assert cfg.aux_provider_label == "openai"

    def test_local_transport_returns_ollama(self):
        """Under local transport, aux falls back to main creds (the Ollama
        URL). Without the explicit ``transport.name == 'local'`` short-circuit
        the host-match cascade lands on the ``"openai"`` fallback, splitting
        the admin dashboard's per-provider cost rollup between ``"openai"``
        (title rows via this label) and ``"ollama"`` (turn rows via
        ``transport.cost_log_provider``) for the same local-transport
        deployment."""
        cfg = ChatConfig(
            use_local=True,
            api_key="ollama",
            base_url="http://localhost:11434/v1",
            fast_standard_model="llama3.1:8b-instruct-q4_K_M",
        )
        assert cfg.aux_provider_label == "ollama"
        assert cfg.aux_provider_label == cfg.transport.cost_log_provider


class TestAuxClientForDirectMainValidator:
    """``_validate_aux_client_for_direct_main`` fails fast at boot when
    direct-main mode + non-Anthropic aux model would land on a
    credential-less aux client."""

    def test_direct_main_with_non_anthropic_title_and_no_aux_key_raises(self):
        # OpenRouter off, no aux key, no fallback ``api_key`` → aux
        # client would 401 on every title call.  Validator must reject
        # at boot.  Pydantic wraps ValueError in ValidationError, so
        # match against ``Exception`` for parity with the SDK-vendor
        # validator tests above.
        with pytest.raises(Exception, match="title_model=.*is non-Anthropic"):
            _make_direct_safe_config(
                use_openrouter=False,
                direct_anthropic_api_key="anthropic-key",
                api_key=None,
                base_url=None,
                aux_api_key=None,
                aux_base_url=None,
                title_model="openai/gpt-4o-mini",
            )

    def test_direct_main_with_anthropic_title_passes(self):
        # Anthropic title model — aux can fall back to direct creds.
        # ``simulation_model`` is no longer validated here (it has its
        # own client acquisition path) so its default non-Anthropic
        # value doesn't trip the check.
        cfg = _make_direct_safe_config(
            use_openrouter=False,
            direct_anthropic_api_key="anthropic-key",
            api_key=None,
            base_url=None,
            aux_api_key=None,
            aux_base_url=None,
            title_model="anthropic/claude-haiku-4-5",
        )
        assert cfg.title_model == "anthropic/claude-haiku-4-5"

    def test_simulation_model_not_validated(self):
        # Non-Anthropic ``simulation_model`` does NOT trip the
        # validator — the simulator uses its own platform-level OR key
        # (``util.clients.get_openai_client(prefer_openrouter=True)``)
        # which is independent of ChatConfig aux settings.
        cfg = _make_direct_safe_config(
            use_openrouter=False,
            direct_anthropic_api_key="anthropic-key",
            api_key=None,
            base_url=None,
            aux_api_key=None,
            aux_base_url=None,
            title_model="anthropic/claude-haiku-4-5",
            simulation_model="google/gemini-2.5-flash-lite",
        )
        assert cfg.simulation_model == "google/gemini-2.5-flash-lite"

    def test_direct_main_with_explicit_aux_key_passes(self):
        # Non-Anthropic title is fine when aux has its own creds.
        cfg = _make_direct_safe_config(
            use_openrouter=False,
            direct_anthropic_api_key="anthropic-key",
            aux_api_key="or-key",
            title_model="openai/gpt-4o-mini",
        )
        assert cfg.aux_api_key == "or-key"

    def test_openrouter_main_skips_validator(self):
        # OR main mode — aux follows main, no special check needed.
        cfg = ChatConfig(
            use_openrouter=True,
            api_key="or-key",
            base_url="https://openrouter.ai/api/v1",
            aux_api_key=None,
            title_model="openai/gpt-4o-mini",
        )
        assert cfg.title_model == "openai/gpt-4o-mini"

    def test_or_main_with_explicit_anthropic_aux_and_non_anthropic_title_raises(
        self,
    ):
        # Sentry: even when ``use_openrouter=True`` for the main client,
        # an operator can still misconfigure aux to point at Anthropic
        # (e.g. setting CHAT_AUX_BASE_URL=https://api.anthropic.com).
        # In that shape, default ``title_model="openai/gpt-4o-mini"`` is
        # stripped to ``gpt-4o-mini`` and 404s on Anthropic.  Validator
        # must catch this regardless of the main flag.
        with pytest.raises(Exception, match="title_model=.*is non-Anthropic"):
            ChatConfig(
                use_openrouter=True,
                api_key="or-key",
                base_url="https://openrouter.ai/api/v1",
                aux_api_key="sk-ant-aux",
                aux_base_url="https://api.anthropic.com/v1/",
                title_model="openai/gpt-4o-mini",
            )

    def test_subscription_mode_no_aux_no_direct_key_raises(self):
        # Subscription mode (SDK uses OAuth, no api_key needed) but the
        # aux client still runs the baseline OpenAI-compat path for title
        # generation.  When CHAT_AUX_API_KEY and CHAT_DIRECT_ANTHROPIC_API_KEY
        # are both unset, aux_client_credentials returns
        # ``(None, api.anthropic.com)`` and 401s every title call.
        # Validator must reject at boot rather than silently 401 forever.
        with pytest.raises(Exception, match="Subscription mode"):
            ChatConfig(
                use_openrouter=False,
                api_key=None,
                base_url=None,
                aux_api_key=None,
                aux_base_url=None,
                direct_anthropic_api_key=None,
                use_claude_code_subscription=True,
            )

    def test_subscription_mode_with_direct_anthropic_key_passes(self):
        # Subscription + direct_anthropic_api_key set — aux can reach
        # Anthropic with valid creds.  Title must be on Anthropic for
        # the inheritance path to be valid, which is the same constraint
        # as the direct-mode-non-subscription case.
        cfg = ChatConfig(
            use_openrouter=False,
            api_key=None,
            base_url=None,
            aux_api_key=None,
            aux_base_url=None,
            direct_anthropic_api_key="sk-ant-test",
            use_claude_code_subscription=True,
            title_model="anthropic/claude-haiku-4-5",
        )
        assert cfg.use_claude_code_subscription is True

    def test_subscription_mode_with_explicit_aux_key_passes(self):
        # Subscription + explicit aux key — aux routes to its own
        # endpoint (typically OpenRouter for cheap title model).
        cfg = ChatConfig(
            use_openrouter=False,
            api_key=None,
            base_url=None,
            aux_api_key="or-key",
            aux_base_url="https://openrouter.ai/api/v1",
            direct_anthropic_api_key=None,
            use_claude_code_subscription=True,
            title_model="openai/gpt-4o-mini",
        )
        assert cfg.aux_api_key == "or-key"

    def test_direct_main_with_aux_base_url_no_key_raises_even_for_anthropic_title(
        self,
    ):
        # Operator typo: ``CHAT_AUX_BASE_URL`` set but ``CHAT_AUX_API_KEY``
        # forgotten.  Even when ``title_model`` is Anthropic the aux client
        # would still route to the explicit ``aux_base_url`` with no creds
        # and 401 every title call — the Anthropic-title short-circuit
        # only applies when aux falls back to direct Anthropic, which
        # requires ``aux_base_url`` to be unset.
        with pytest.raises(Exception, match="CHAT_AUX_BASE_URL"):
            _make_direct_safe_config(
                use_openrouter=False,
                direct_anthropic_api_key="anthropic-key",
                api_key=None,
                base_url=None,
                aux_api_key=None,
                aux_base_url="https://openrouter.ai/api/v1",
                title_model="anthropic/claude-haiku-4-5",
            )


class TestHostMatches:
    """``_host_matches`` parses the URL and compares the actual host —
    rejects substring tricks that pass the loose ``"x" in url`` check.
    """

    def test_exact_host(self):
        assert _host_matches("https://api.anthropic.com/v1/", "anthropic.com")
        assert _host_matches("https://openrouter.ai/api/v1", "openrouter.ai")

    def test_subdomain_matches_via_dot_suffix(self):
        assert _host_matches("https://api.openrouter.ai/v1", "openrouter.ai")

    def test_substring_in_path_does_not_match(self):
        # The loose ``"anthropic.com" in base_url`` check would say yes
        # to attacker-controlled URLs that embed the suffix in the path.
        assert not _host_matches(
            "https://attacker.example/anthropic.com/v1", "anthropic.com"
        )
        assert not _host_matches("https://evil.test/openrouter.ai/api", "openrouter.ai")

    def test_substring_in_host_without_dot_does_not_match(self):
        # ``api.anthropic.com.attacker.test`` ends with ``.test`` not
        # ``.anthropic.com`` — the dot-suffix check rejects the spoof.
        assert not _host_matches(
            "https://anthropic.com.attacker.test/v1", "anthropic.com"
        )

    def test_empty_url(self):
        assert not _host_matches(None, "anthropic.com")
        assert not _host_matches("", "anthropic.com")

    def test_case_insensitive(self):
        assert _host_matches("https://API.ANTHROPIC.COM/", "anthropic.com")


class TestSystemPromptCacheTTL:
    def test_default_is_five_minutes(self):
        # Read the field default, not an instance: backend/.env can set
        # CHAT_SYSTEM_PROMPT_CACHE_TTL and mask it.
        assert ChatConfig.model_fields["system_prompt_cache_ttl"].default == 300

    def test_a_negative_ttl_is_rejected(self):
        # A negative TTL would make every turn serve the cached copy forever,
        # which is the unbounded staleness this field exists to avoid.
        with pytest.raises(ValidationError, match="system_prompt_cache_ttl"):
            ChatConfig(system_prompt_cache_ttl=-1)

    @pytest.mark.parametrize(
        "env_var", ["CHAT_SYSTEM_PROMPT_CACHE_TTL", "CHAT_LANGFUSE_PROMPT_CACHE_TTL"]
    )
    def test_is_read_from_the_new_and_the_legacy_env_var(
        self, monkeypatch: pytest.MonkeyPatch, env_var: str
    ) -> None:
        monkeypatch.delenv("CHAT_SYSTEM_PROMPT_CACHE_TTL", raising=False)
        monkeypatch.delenv("CHAT_LANGFUSE_PROMPT_CACHE_TTL", raising=False)
        monkeypatch.setenv(env_var, "60")
        assert ChatConfig(_env_file=None).system_prompt_cache_ttl == 60


class TestPosthogBuiltinToolSpans:
    def test_on_by_default(self):
        assert ChatConfig.model_fields["posthog_builtin_tool_spans"].default is True

    def test_env_turns_it_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CHAT_POSTHOG_BUILTIN_TOOL_SPANS", "false")
        assert ChatConfig().posthog_builtin_tool_spans is False


class TestOnboardingInterviewModel:
    """The interview's own floor: a fast model that every transport can
    serve, checked at boot like the copilot's tiers."""

    def test_the_floor_is_haiku_5_5_in_the_transport_spelling(self):
        assert ChatConfig().onboarding_interview_model == "anthropic/claude-haiku-5.5"

    def test_a_local_install_runs_the_interview_on_its_fast_model(self):
        cfg = ChatConfig(
            use_local=True,
            api_key="ollama",
            base_url="http://h:11434/v1",
            fast_standard_model="llama3.1:8b-instruct-q4_K_M",
        )
        assert cfg.onboarding_interview_model == "llama3.1:8b-instruct-q4_K_M"

    def test_a_local_install_keeps_its_own_interview_model(self):
        cfg = ChatConfig(
            use_local=True,
            api_key="ollama",
            base_url="http://h:11434/v1",
            fast_standard_model="llama3.1:8b-instruct-q4_K_M",
            onboarding_interview_model="qwen3:0.6b",
        )
        assert cfg.onboarding_interview_model == "qwen3:0.6b"

    def test_direct_anthropic_refuses_a_non_anthropic_interview_model(self):
        with pytest.raises(Exception, match="onboarding_interview_model"):
            _make_direct_safe_config(
                use_openrouter=False,
                api_key=None,
                base_url=None,
                use_claude_code_subscription=False,
                onboarding_interview_model="google/gemini-2.5-flash-lite",
            )

    def test_direct_anthropic_takes_the_default_floor(self):
        cfg = _make_direct_safe_config(
            use_openrouter=False,
            api_key=None,
            base_url=None,
            use_claude_code_subscription=False,
        )
        assert cfg.onboarding_interview_model == "anthropic/claude-haiku-5.5"
