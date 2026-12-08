"""Tests for build_sdk_env() — the SDK subprocess environment builder."""

from pathlib import Path
from unittest.mock import patch

import pytest

from backend.copilot.config import ChatConfig
from backend.copilot.sdk.cli_flags import hardened_cli_flags
from backend.copilot.sdk.env import build_sdk_env, cli_prompt_text, cli_user_message

# ---------------------------------------------------------------------------
# Helpers — build a ChatConfig with explicit field values so tests don't
# depend on real environment variables.
# ---------------------------------------------------------------------------


def _make_config(**overrides) -> ChatConfig:
    """Create a ChatConfig with safe defaults, applying *overrides*.

    SDK model fields are pinned to anthropic/* so the
    ``_validate_sdk_model_vendor_compatibility`` model_validator allows
    construction with ``use_openrouter=False`` (the default here).
    """
    defaults = {
        "use_claude_code_subscription": False,
        "use_openrouter": False,
        "api_key": None,
        "base_url": None,
        "thinking_standard_model": "anthropic/claude-sonnet-4-6",
        "thinking_advanced_model": "anthropic/claude-opus-4-7",
        # Pinned: both are settable from the environment, and a developer's
        # .env otherwise rewrites what build_sdk_env() is asked to emit.
        "claude_agent_autocompact_pct_override": 50,
        "claude_agent_context_window": 200_000,
        # Aux key satisfies ``_validate_aux_client_for_direct_main`` —
        # these tests target SDK behavior, not the aux check.
        "aux_api_key": "or-aux-key",
    }
    defaults.update(overrides)
    return ChatConfig(**defaults)


# ---------------------------------------------------------------------------
# Mode 1 — Subscription auth
# ---------------------------------------------------------------------------


class TestBuildSdkEnvSubscription:
    """When ``use_claude_code_subscription`` is True, keys are blanked."""

    @pytest.mark.parametrize(
        "source",
        ["constructor", "dotenv", "prefixed", "alias", "both", "empty-prefixed"],
    )
    def test_passes_effective_cli_setting_to_subscription_validation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
    ):
        for name in ("CHAT_CLAUDE_AGENT_CLI_PATH", "CLAUDE_AGENT_CLI_PATH"):
            monkeypatch.delenv(name, raising=False)
        cli = tmp_path / "2.1.284.exe"
        cli.write_bytes(b"stand-in executable")
        cli.chmod(0o755)
        options = {"use_claude_code_subscription": True, "_env_file": None}
        if source == "constructor":
            options["claude_agent_cli_path"] = str(cli)
        elif source == "dotenv":
            dotenv = tmp_path / ".env"
            dotenv.write_text(f"CHAT_CLAUDE_AGENT_CLI_PATH={cli}\n", encoding="utf-8")
            options["_env_file"] = dotenv
        elif source == "prefixed":
            monkeypatch.setenv("CHAT_CLAUDE_AGENT_CLI_PATH", str(cli))
        elif source == "alias":
            monkeypatch.setenv("CLAUDE_AGENT_CLI_PATH", str(cli))
        elif source == "both":
            monkeypatch.setenv("CHAT_CLAUDE_AGENT_CLI_PATH", str(cli))
            monkeypatch.setenv("CLAUDE_AGENT_CLI_PATH", "missing-alias")
        else:
            monkeypatch.setenv("CHAT_CLAUDE_AGENT_CLI_PATH", "")
            monkeypatch.setenv("CLAUDE_AGENT_CLI_PATH", str(cli))
        cfg = _make_config(**options)
        assert cfg.claude_agent_cli_path == str(cli)
        with (
            patch("backend.copilot.sdk.env.config", cfg),
            patch("backend.copilot.sdk.env.validate_subscription") as validate,
        ):
            build_sdk_env()
        validate.assert_called_once_with(str(cli))

    @patch("backend.copilot.sdk.env.validate_subscription")
    def test_returns_blanked_keys(self, mock_validate):
        """Subscription mode clears API_KEY, AUTH_TOKEN, and BASE_URL."""
        cfg = _make_config(use_claude_code_subscription=True)
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env()

        assert result["ANTHROPIC_API_KEY"] == ""
        assert result["ANTHROPIC_AUTH_TOKEN"] == ""
        assert result["ANTHROPIC_BASE_URL"] == ""
        assert result.get("CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS") == "1"
        assert result.get("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE") == "50"
        mock_validate.assert_called_once()

    @patch("backend.copilot.sdk.env.validate_subscription")
    def test_carries_the_login_the_host_holds_in_a_variable(
        self, mock_validate, monkeypatch
    ):
        """The launch keeps nothing else of the backend's environment."""
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat01-host-login")
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_REFRESH_TOKEN", "sk-ant-ort01-host")
        cfg = _make_config(use_claude_code_subscription=True)
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env()

        assert result["CLAUDE_CODE_OAUTH_TOKEN"] == "sk-ant-oat01-host-login"
        assert result["CLAUDE_CODE_OAUTH_REFRESH_TOKEN"] == "sk-ant-ort01-host"

    @patch(
        "backend.copilot.sdk.env.validate_subscription",
        side_effect=RuntimeError("CLI not found"),
    )
    def test_propagates_validation_error(self, mock_validate):
        """If validate_subscription fails, the error bubbles up."""
        cfg = _make_config(use_claude_code_subscription=True)
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            with pytest.raises(RuntimeError, match="CLI not found"):
                build_sdk_env()


# ---------------------------------------------------------------------------
# Mode 2 — Direct Anthropic (no OpenRouter)
# ---------------------------------------------------------------------------


class TestBuildSdkEnvDirectAnthropic:
    """When OpenRouter is inactive, the deployment's Anthropic key, and where
    it is sent, are carried over from the parent environment: the launch
    keeps nothing else of it."""

    @pytest.fixture(autouse=True)
    def _deployment_key(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-deployment-key")
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://anthropic-proxy.example")
        monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)

    def test_carries_the_deployments_key_when_openrouter_inactive(self):
        cfg = _make_config(use_openrouter=False)
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env()

        assert result["ANTHROPIC_API_KEY"] == "sk-ant-deployment-key"
        assert result["ANTHROPIC_BASE_URL"] == "https://anthropic-proxy.example"
        assert "ANTHROPIC_AUTH_TOKEN" not in result
        assert result.get("CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS") == "1"
        assert result.get("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE") == "50"

    def test_carries_an_auth_token_set_beside_the_key(self, monkeypatch):
        """A bearer-authenticated Anthropic proxy keeps working."""
        monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "sk-ant-proxy-bearer")
        cfg = _make_config(use_openrouter=False)
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env()

        assert result["ANTHROPIC_AUTH_TOKEN"] == "sk-ant-proxy-bearer"
        assert result["ANTHROPIC_API_KEY"] == "sk-ant-deployment-key"

    def test_sets_no_key_the_parent_does_not_hold(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY")
        monkeypatch.delenv("ANTHROPIC_BASE_URL")
        cfg = _make_config(use_openrouter=False)
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env()

        assert "ANTHROPIC_API_KEY" not in result
        assert "ANTHROPIC_BASE_URL" not in result

    def test_carries_the_deployments_key_when_openrouter_flag_true_but_no_key(self):
        """OpenRouter flag is True but no api_key => openrouter_active is False."""
        cfg = _make_config(use_openrouter=True, base_url="https://openrouter.ai/api/v1")
        # Force api_key to None after construction (field_validator may pick up env vars)
        object.__setattr__(cfg, "api_key", None)
        assert not cfg.openrouter_active
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env()

        assert result["ANTHROPIC_API_KEY"] == "sk-ant-deployment-key"
        assert result["ANTHROPIC_BASE_URL"] == "https://anthropic-proxy.example"
        assert "ANTHROPIC_AUTH_TOKEN" not in result
        assert result.get("CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS") == "1"
        assert result.get("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE") == "50"


# ---------------------------------------------------------------------------
# Mode 3 — OpenRouter proxy
# ---------------------------------------------------------------------------


class TestBuildSdkEnvOpenRouter:
    """When OpenRouter is active, return proxy env vars."""

    def _openrouter_config(self, **overrides):
        defaults = {
            "use_openrouter": True,
            "api_key": "sk-or-test-key",
            "base_url": "https://openrouter.ai/api/v1",
        }
        defaults.update(overrides)
        return _make_config(**defaults)

    def test_basic_openrouter_env(self):
        cfg = self._openrouter_config()
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env()

        assert result["ANTHROPIC_BASE_URL"] == "https://openrouter.ai/api"
        assert result["ANTHROPIC_AUTH_TOKEN"] == "sk-or-test-key"
        assert result["ANTHROPIC_API_KEY"] == ""
        # SDK 0.1.58: Accept-Encoding: identity is always injected
        assert "ANTHROPIC_CUSTOM_HEADERS" in result
        assert "Accept-Encoding: identity" in result["ANTHROPIC_CUSTOM_HEADERS"]
        # OpenRouter compat: env var must always be present
        assert result.get("CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS") == "1"
        assert result.get("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE") == "50"

    def test_strips_trailing_v1(self):
        """The /v1 suffix is stripped from the base URL."""
        cfg = self._openrouter_config(base_url="https://openrouter.ai/api/v1")
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env()

        assert result["ANTHROPIC_BASE_URL"] == "https://openrouter.ai/api"
        assert result.get("CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS") == "1"

    def test_strips_trailing_v1_and_slash(self):
        """Trailing slash before /v1 strip is handled."""
        cfg = self._openrouter_config(base_url="https://openrouter.ai/api/v1/")
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env()

        # rstrip("/") first, then remove /v1
        assert result["ANTHROPIC_BASE_URL"] == "https://openrouter.ai/api"
        assert result.get("CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS") == "1"

    def test_no_v1_suffix_left_alone(self):
        """A base URL without /v1 is used as-is."""
        cfg = self._openrouter_config(base_url="https://custom-proxy.example.com")
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env()

        assert result["ANTHROPIC_BASE_URL"] == "https://custom-proxy.example.com"
        assert result.get("CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS") == "1"

    def test_session_id_header(self):
        cfg = self._openrouter_config()
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(session_id="sess-123")

        assert "ANTHROPIC_CUSTOM_HEADERS" in result
        assert "x-session-id: sess-123" in result["ANTHROPIC_CUSTOM_HEADERS"]

    def test_user_id_header(self):
        cfg = self._openrouter_config()
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(user_id="user-456")

        assert "x-user-id: user-456" in result["ANTHROPIC_CUSTOM_HEADERS"]

    def test_both_headers(self):
        cfg = self._openrouter_config()
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(session_id="s1", user_id="u2")

        headers = result["ANTHROPIC_CUSTOM_HEADERS"]
        assert "x-session-id: s1" in headers
        assert "x-user-id: u2" in headers
        # They should be newline-separated
        assert "\n" in headers

    def test_header_sanitisation_strips_newlines(self):
        """Newlines/carriage-returns in header values are stripped."""
        cfg = self._openrouter_config()
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(session_id="bad\r\nvalue")

        header_val = result["ANTHROPIC_CUSTOM_HEADERS"]
        # The _safe helper removes \r and \n
        assert "\r" not in header_val.split(": ", 1)[1]
        assert "badvalue" in header_val

    def test_header_value_truncated_to_128_chars(self):
        """Header values are truncated to 128 characters."""
        cfg = self._openrouter_config()
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            long_id = "x" * 200
            result = build_sdk_env(session_id=long_id)

        # SDK 0.1.58 appends Accept-Encoding: identity on a separate line.
        # Parse the x-session-id line specifically and check its value length.
        headers = result["ANTHROPIC_CUSTOM_HEADERS"]
        session_line = next(
            line for line in headers.splitlines() if line.startswith("x-session-id: ")
        )
        value = session_line.split(": ", 1)[1]
        assert len(value) == 128

    @pytest.mark.parametrize(
        ("bad_input", "expected_ascii"),
        [
            ("user\x00id", "userid"),  # null byte
            ("user\x7fid", "userid"),  # DEL
            ("user\x80id", "userid"),  # first C1 control char
            ("user\x9fid", "userid"),  # last C1 control char
            ("user\U0001f600id", "userid"),  # emoji (non-ASCII Unicode)
            ("user\u202eid", "userid"),  # RTL override (security-relevant)
        ],
    )
    def test_header_sanitizer_strips_non_printable_ascii(
        self, bad_input: str, expected_ascii: str
    ):
        """_safe() strips everything outside printable ASCII 0x20–0x7e."""
        cfg = self._openrouter_config()
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(session_id=bad_input)

        value = result["ANTHROPIC_CUSTOM_HEADERS"].split(": ", 1)[1]
        assert expected_ascii in value
        for char in bad_input:
            if ord(char) < 0x20 or ord(char) > 0x7E:
                assert char not in value


# ---------------------------------------------------------------------------
# Mode priority
# ---------------------------------------------------------------------------


class TestBuildSdkEnvModePriority:
    """Subscription mode takes precedence over OpenRouter."""

    @patch("backend.copilot.sdk.env.validate_subscription")
    def test_subscription_overrides_openrouter(self, mock_validate):
        cfg = _make_config(
            use_claude_code_subscription=True,
            use_openrouter=True,
            api_key="sk-or-key",
            base_url="https://openrouter.ai/api/v1",
        )
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env()

        # Should get subscription result (blanked keys), not OpenRouter proxy
        assert result["ANTHROPIC_API_KEY"] == ""
        assert result["ANTHROPIC_AUTH_TOKEN"] == ""
        assert result["ANTHROPIC_BASE_URL"] == ""
        # SDK 0.1.58: Accept-Encoding: identity is always injected — no trace headers
        assert result.get("ANTHROPIC_CUSTOM_HEADERS") == "Accept-Encoding: identity"


# ---------------------------------------------------------------------------
# CLAUDE_CODE_TMPDIR integration
# ---------------------------------------------------------------------------


class TestClaudeCodeTmpdir:
    """Verify build_sdk_env() sets CLAUDE_CODE_TMPDIR from *sdk_cwd*."""

    def test_tmpdir_set_when_sdk_cwd_is_truthy(self):
        """CLAUDE_CODE_TMPDIR is a directory beside sdk_cwd, not inside it."""
        cfg = _make_config(use_openrouter=False)
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(sdk_cwd="/tmp/copilot-workspace")

        assert result["CLAUDE_CODE_TMPDIR"] == "/tmp/copilot-workspace.cli"

    def test_tmpdir_not_set_when_sdk_cwd_is_none(self):
        """CLAUDE_CODE_TMPDIR is NOT in the env when sdk_cwd is None."""
        cfg = _make_config(use_openrouter=False)
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(sdk_cwd=None)

        assert "CLAUDE_CODE_TMPDIR" not in result

    def test_tmpdir_not_set_when_sdk_cwd_is_empty_string(self):
        """CLAUDE_CODE_TMPDIR is NOT in the env when sdk_cwd is empty string."""
        cfg = _make_config(use_openrouter=False)
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(sdk_cwd="")

        assert "CLAUDE_CODE_TMPDIR" not in result

    @patch("backend.copilot.sdk.env.validate_subscription")
    def test_tmpdir_set_in_subscription_mode(self, mock_validate):
        """CLAUDE_CODE_TMPDIR is set even in subscription mode."""
        cfg = _make_config(use_claude_code_subscription=True)
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(sdk_cwd="/tmp/sub-workspace")

        assert result["CLAUDE_CODE_TMPDIR"] == "/tmp/sub-workspace.cli"
        assert result["ANTHROPIC_API_KEY"] == ""


# Every environment build_sdk_env() produces, one per mode.
_EVERY_MODE = [
    pytest.param({"use_openrouter": False}, {}, id="direct"),
    pytest.param(
        {
            "use_openrouter": True,
            "api_key": "sk-or-test-key",
            "base_url": "https://openrouter.ai/api/v1",
        },
        {},
        id="openrouter",
    ),
    pytest.param({"use_claude_code_subscription": True}, {}, id="subscription"),
    pytest.param(
        {"use_openrouter": False},
        {
            "codex_gateway_url": "http://127.0.0.1:43210",
            "codex_gateway_token": "loopback-capability",
        },
        id="codex-gateway",
    ),
    pytest.param(
        {"use_openrouter": False},
        {"stand_in_model_url": "http://scripted-model:4010/api/v1"},
        id="stand-in-model",
    ),
]


# ---------------------------------------------------------------------------
# CLAUDE_CODE_DISABLE_BACKGROUND_TASKS — sub-agents run in the foreground
# ---------------------------------------------------------------------------


class TestBackgroundTasksDisabled:
    """A background sub-agent is killed when the turn closes the CLI, so every
    mode must keep sub-agents in the foreground (subagent_turn_end_test.py)."""

    @pytest.mark.parametrize("overrides, kwargs", _EVERY_MODE)
    @patch("backend.copilot.sdk.env.validate_subscription")
    def test_set_in_every_mode(self, _mock_validate, overrides, kwargs):
        result = _build_in_mode(overrides, kwargs)

        assert result["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"] == "1"


class TestHardenedCliFlags:
    """Every mode starts the CLI with the hardened settings (cli_flags.py);
    only computer use keeps the experimental betas on
    (TestComputerUseBetaEnablement)."""

    @pytest.mark.parametrize("overrides, kwargs", _EVERY_MODE)
    @patch("backend.copilot.sdk.env.validate_subscription")
    def test_set_in_every_mode(self, _mock_validate, overrides, kwargs):
        result = _build_in_mode(overrides, kwargs)

        assert hardened_cli_flags().items() <= result.items()

    @pytest.mark.parametrize(
        "overrides",
        [{"use_openrouter": False}, {"use_claude_code_subscription": True}],
        ids=["direct", "subscription"],
    )
    @patch("backend.copilot.sdk.env.validate_subscription")
    def test_computer_use_keeps_the_always_on_settings(self, _mock_validate, overrides):
        result = _build_in_mode(overrides, {"enable_computer_use_beta": True})

        # The computer-use path ran: its betas stay on.
        assert "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS" not in result
        assert hardened_cli_flags(experimental_betas=True).items() <= result.items()


class TestSubagentsRunOnTheTurnsModel:
    """Every mode pins sub-agents to the turn's model, whatever model the Agent
    call or its agent type names (subagent_turn_end_test.py)."""

    @pytest.mark.parametrize("overrides, kwargs", _EVERY_MODE)
    @patch("backend.copilot.sdk.env.validate_subscription")
    def test_set_in_every_mode(self, _mock_validate, overrides, kwargs):
        result = _build_in_mode(overrides, kwargs)

        assert result["CLAUDE_CODE_SUBAGENT_MODEL"] == "inherit"
        assert result["CLAUDE_CODE_SUBAGENT_MODEL_FORCE"] == "1"


def _build_in_mode(overrides: dict, kwargs: dict) -> dict[str, str]:
    with patch("backend.copilot.sdk.env.config", _make_config(**overrides)):
        return build_sdk_env(**kwargs)


# ---------------------------------------------------------------------------
# CLAUDE_AUTOCOMPACT_PCT_OVERRIDE — Moonshot gate
# ---------------------------------------------------------------------------


class TestAutocompactPctOverrideMoonshotGate:
    """Override is set for Anthropic / unknown models, skipped for Moonshot.

    Moonshot's OpenRouter endpoint silently drops cache writes
    (cache_create=0 in observed traces), so the 50% threshold's
    cache-cost rationale doesn't apply there.  Forcing aggressive
    compaction made the CLI auto-compact 3+ times per turn against
    Kimi's larger effective window — each compaction added a slow
    extra LLM round-trip.
    """

    @pytest.mark.parametrize(
        "model",
        [
            None,
            "anthropic/claude-sonnet-4-6",
            "anthropic/claude-opus-4-7",
            "claude-sonnet-4-6",
        ],
    )
    def test_override_set_for_non_moonshot(self, model):
        cfg = _make_config(use_openrouter=False)
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(model=model)

        assert result.get("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE") == "50"

    @pytest.mark.parametrize(
        "model",
        [
            "moonshotai/kimi-k2.6",
            "moonshotai/kimi-k2.5",
            "moonshotai/kimi-k3.0",
        ],
    )
    def test_override_skipped_for_moonshot(self, model):
        cfg = _make_config(
            use_openrouter=True,
            api_key="sk-or-test",
            base_url="https://openrouter.ai/api/v1",
            thinking_standard_model=model,
        )
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(model=model)

        assert "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE" not in result


class TestAutocompactPctOverrideConfigurable:
    """The override percentage is read from
    ``claude_agent_autocompact_pct_override`` so operators can tune it per
    deployment.  Setting to 0 omits the env var entirely (CLI uses its
    ~93% default), useful when the post-compact floor (system prompt +
    tool defs ≈ 65-110K) sits close to an aggressive trigger and
    cascading recompactions show up.
    """

    @pytest.mark.parametrize("pct", [25, 50, 70, 93])
    def test_config_value_propagates_to_env(self, pct):
        cfg = _make_config(
            use_openrouter=False, claude_agent_autocompact_pct_override=pct
        )
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(model="anthropic/claude-sonnet-4-6")

        assert result.get("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE") == str(pct)

    def test_zero_omits_env_var(self):
        cfg = _make_config(
            use_openrouter=False, claude_agent_autocompact_pct_override=0
        )
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(model="anthropic/claude-sonnet-4-6")

        assert "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE" not in result

    def test_moonshot_still_skipped_regardless_of_config(self):
        cfg = _make_config(
            use_openrouter=True,
            api_key="sk-or-test",
            base_url="https://openrouter.ai/api/v1",
            thinking_standard_model="moonshotai/kimi-k2.6",
            claude_agent_autocompact_pct_override=70,
        )
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(model="moonshotai/kimi-k2.6")

        assert "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE" not in result

    def test_pct_override_rejects_out_of_range(self):
        """Pydantic bounds (ge=0, le=100) prevent invalid percentages so the
        env var never receives garbage."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            _make_config(claude_agent_autocompact_pct_override=101)
        with pytest.raises(ValidationError):
            _make_config(claude_agent_autocompact_pct_override=-1)

    def test_override_set_when_model_is_none(self):
        """When build_sdk_env is called without a resolved model (e.g. very
        early init paths), default to setting the env var — Anthropic-default
        behaviour is the safe choice since most non-Moonshot routes benefit."""
        cfg = _make_config(use_openrouter=False)
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(model=None)

        assert result.get("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE") == "50"


# ---------------------------------------------------------------------------
# enable_computer_use_beta — LocalPC computer-use CLI opt-in
# ---------------------------------------------------------------------------


class TestComputerUseBetaEnablement:
    """``enable_computer_use_beta=True`` opts the CLI into
    ``computer-use-2025-11-24`` via ``ANTHROPIC_BETAS`` and drops the strip
    flag — but ONLY when the transport isn't OpenRouter, which always
    rejects Anthropic beta headers."""

    @patch("backend.copilot.sdk.env.validate_subscription")
    def test_subscription_with_openrouter_settings_still_enables_beta(self, _mock):
        cfg = _make_config(
            use_claude_code_subscription=True,
            use_openrouter=True,
            api_key="sk-or-test-key",
            base_url="https://openrouter.ai/api/v1",
        )
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(enable_computer_use_beta=True)

        assert result["ANTHROPIC_BASE_URL"] == ""
        assert result.get("ANTHROPIC_BETAS") == "computer-use-2025-11-24"
        assert "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS" not in result

    def test_codex_gateway_never_enables_anthropic_computer_beta(self):
        cfg = _make_config(use_openrouter=False)
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(
                enable_computer_use_beta=True,
                codex_gateway_url="http://127.0.0.1:43210",
                codex_gateway_token="loopback-capability",
            )

        assert result["CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS"] == "1"
        assert "ANTHROPIC_BETAS" not in result

    @patch("backend.copilot.sdk.env.validate_subscription")
    def test_stand_in_model_never_enables_anthropic_computer_beta(self, _mock):
        """A load-test turn's scripted model answers in Anthropic's place, so
        it gets the same betas as on dev: none."""
        cfg = _make_config(use_claude_code_subscription=True)
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(
                enable_computer_use_beta=True,
                stand_in_model_url="http://scripted-model:4010/api/v1",
            )

        assert result["ANTHROPIC_BASE_URL"] == "http://scripted-model:4010/api"
        assert result["CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS"] == "1"
        assert "ANTHROPIC_BETAS" not in result

    def test_default_keeps_strip_and_omits_betas(self):
        """No opt-in => the existing OpenRouter-safe behaviour persists."""
        cfg = _make_config(use_openrouter=False)
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env()

        assert result.get("CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS") == "1"
        assert "ANTHROPIC_BETAS" not in result

    def test_anthropic_direct_enables_beta_when_opted_in(self):
        """Direct-Anthropic + opt-in => strip dropped, ANTHROPIC_BETAS set."""
        cfg = _make_config(use_openrouter=False)
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(enable_computer_use_beta=True)

        assert "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS" not in result
        assert result.get("ANTHROPIC_BETAS") == "computer-use-2025-11-24"

    @patch("backend.copilot.sdk.env.validate_subscription")
    def test_subscription_enables_beta_when_opted_in(self, _mock):
        """Subscription auth path still gets the beta via ANTHROPIC_BETAS,
        which the docs confirm works under all auth methods (not just
        ``--betas`` which is API-key-only)."""
        cfg = _make_config(use_claude_code_subscription=True)
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(enable_computer_use_beta=True)

        assert "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS" not in result
        assert result.get("ANTHROPIC_BETAS") == "computer-use-2025-11-24"

    def test_openrouter_strips_betas_even_when_opted_in(self):
        """OpenRouter rejects Anthropic-beta headers — the strip flag must
        win regardless of caller intent, otherwise every OpenRouter request
        4xxs once the platform turns the feature on for a user."""
        cfg = _make_config(
            use_openrouter=True,
            api_key="sk-or-test-key",
            base_url="https://openrouter.ai/api/v1",
        )
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(enable_computer_use_beta=True)

        # Strip stays on — OpenRouter rejects the beta header.
        assert result.get("CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS") == "1"
        # And the beta env var is NOT set on the OpenRouter path.
        assert "ANTHROPIC_BETAS" not in result


# ---------------------------------------------------------------------------
# Defensive guard — local transport must never reach the SDK env builder
# ---------------------------------------------------------------------------


class TestBuildSdkEnvLocalTransportGuard:
    """``use_local=True`` is incompatible with the SDK CLI's Anthropic
    wire protocol, so reaching ``build_sdk_env`` under that transport
    indicates an upstream routing bug (the request layer should have
    downgraded to baseline). The builder fails loudly rather than
    constructing a doomed subprocess env."""

    def test_local_transport_raises(self):
        cfg = _make_config(
            use_local=True,
            api_key="ollama",
            base_url="http://host.docker.internal:11434/v1",
        )
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            with pytest.raises(
                RuntimeError, match=r"transport 'local'.*doesn't support the SDK"
            ):
                build_sdk_env()

    def test_codex_override_runs_sdk_under_local_transport(self):
        cfg = _make_config(
            use_local=True,
            api_key="ollama",
            base_url="http://host.docker.internal:11434/v1",
        )
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(
                codex_gateway_url="http://127.0.0.1:43210/",
                codex_gateway_token="loopback-capability",
            )

        assert result["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:43210"
        assert result["ANTHROPIC_AUTH_TOKEN"] == "loopback-capability"
        assert result["ANTHROPIC_API_KEY"] == ""
        assert result["CLAUDE_CODE_OAUTH_TOKEN"] == ""
        assert result["CLAUDE_CODE_REFRESH_TOKEN"] == ""
        assert {"127.0.0.1", "localhost", "::1"} <= set(result["NO_PROXY"].split(","))
        assert result["no_proxy"] == result["NO_PROXY"]


class TestBuildSdkEnvCodexGateway:
    def test_codex_override_preserves_existing_no_proxy_hosts(self):
        cfg = _make_config(use_openrouter=False)
        with (
            patch("backend.copilot.sdk.env.config", cfg),
            patch.dict(
                "backend.copilot.sdk.env.os.environ",
                {
                    "NO_PROXY": "internal.example,metadata.internal,localhost",
                },
                clear=True,
            ),
        ):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(
                codex_gateway_url="http://localhost:43210",
                codex_gateway_token="loopback-capability",
            )

        assert set(result["NO_PROXY"].split(",")) == {
            "internal.example",
            "metadata.internal",
            "127.0.0.1",
            "localhost",
            "::1",
        }
        assert result["no_proxy"] == result["NO_PROXY"]

    def test_codex_override_requires_url_and_token_together(self):
        cfg = _make_config(use_openrouter=False)
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            with pytest.raises(ValueError, match="must be provided together"):
                build_sdk_env(codex_gateway_url="http://127.0.0.1:43210")

    def test_codex_override_rejects_non_loopback_url(self):
        cfg = _make_config(use_openrouter=False)
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            with pytest.raises(ValueError, match="loopback HTTP URL"):
                build_sdk_env(
                    codex_gateway_url="https://example.com",
                    codex_gateway_token="must-not-leak",
                )


class TestAutocompactPctSonnet5Scaling:
    """Sonnet 5's trigger percentage is scaled by the ~1.3x tokenizer
    inflation so compaction fires at the same text-equivalent point as on
    4.x models (50% -> 65% = 130K tokens of the pinned 200K window
    ~= 100K 4.x-tokens' worth)."""

    @pytest.mark.parametrize("model", ["anthropic/claude-sonnet-5", "claude-sonnet-5"])
    def test_sonnet_5_scaled(self, model):
        cfg = _make_config(
            use_openrouter=False, claude_agent_autocompact_pct_override=50
        )
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(model=model)

        assert result.get("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE") == "65"

    @pytest.mark.parametrize(
        "model",
        [
            "anthropic/claude-sonnet-4-6",
            "anthropic/claude-sonnet-4-5",  # substring near-miss guard
            "anthropic/claude-opus-4-7",
            "anthropic/claude-opus-4-8",
        ],
    )
    def test_non_sonnet_5_not_scaled(self, model):
        cfg = _make_config(
            use_openrouter=False, claude_agent_autocompact_pct_override=50
        )
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(model=model)

        assert result.get("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE") == "50"

    def test_scaled_value_capped_below_cli_ceiling(self):
        cfg = _make_config(
            use_openrouter=False, claude_agent_autocompact_pct_override=80
        )
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(model="anthropic/claude-sonnet-5")

        assert result.get("CLAUDE_AUTOCOMPACT_PCT_OVERRIDE") == "90"


class TestContextWindowPin:
    """The window the CLI compacts against is ours, not the CLI's guess.

    At or below the default, ``CLAUDE_CODE_DISABLE_1M_CONTEXT`` holds the model
    window itself at 200K too, making the default a real cap.  On Moonshot
    routes the pin is capped at the catalog's real window for the SKU.
    """

    @pytest.mark.parametrize(
        "window, expected, kill_switch",
        [
            # At the 200K default and a 50% override the CLI compacts at ~90K
            # (~117K on Sonnet 5, whose override is scaled to 65%).
            (200_000, "200000", True),
            (200_001, "200001", False),
            (1_000_000, "1000000", False),
        ],
    )
    def test_window_pin_and_1m_kill_switch(self, window, expected, kill_switch):
        """Above the default the kill-switch has to come off with the raise:
        it would otherwise clamp the model window back to 200K and swallow it."""
        cfg = _make_config(use_openrouter=False, claude_agent_context_window=window)
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(model="anthropic/claude-sonnet-5")

        assert result.get("CLAUDE_CODE_AUTO_COMPACT_WINDOW") == expected
        assert ("CLAUDE_CODE_DISABLE_1M_CONTEXT" in result) is kill_switch

    @pytest.mark.parametrize(
        "model, window, expected, kill_switch",
        [
            # Kimi K2.x really serves 262,144: a 1M pin would put the trigger
            # at ~967K, past the point the provider rejects the request.
            ("moonshotai/kimi-k2.5", 1_000_000, "262144", False),
            ("moonshotai/kimi-k2-thinking", 500_000, "262144", False),
            # K3 really does serve 1M, so the raise survives there.
            ("moonshotai/kimi-k3", 1_000_000, "1000000", False),
            # A SKU the catalog does not carry falls back to the window the
            # CLI assumes anyway, rather than to an unbounded raise.
            ("moonshotai/kimi-k3.0", 1_000_000, "200000", True),
            # At or below the real window the configured pin is untouched.
            ("moonshotai/kimi-k2.5", 262_144, "262144", False),
            ("moonshotai/kimi-k2.5", 200_000, "200000", True),
        ],
    )
    def test_pin_capped_at_moonshot_real_window(
        self, model, window, expected, kill_switch
    ):
        """The CLI's model table has no Moonshot entry, so the pin is the only
        thing holding the trigger inside Kimi's real window."""
        cfg = _make_config(
            use_openrouter=True,
            api_key="sk-or-test",
            base_url="https://openrouter.ai/api/v1",
            thinking_standard_model=model,
            claude_agent_context_window=window,
        )
        with patch("backend.copilot.sdk.env.config", cfg):
            from backend.copilot.sdk.env import build_sdk_env

            result = build_sdk_env(model=model)

        assert result.get("CLAUDE_CODE_AUTO_COMPACT_WINDOW") == expected
        assert ("CLAUDE_CODE_DISABLE_1M_CONTEXT" in result) is kill_switch

    def test_context_window_rejects_out_of_range(self):
        """Pydantic bounds (ge=100_000, le=1_000_000) are the only guard between
        a typo'd env var and the CLI's own clamps."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            _make_config(claude_agent_context_window=99_999)
        with pytest.raises(ValidationError):
            _make_config(claude_agent_context_window=1_000_001)


class TestCliPromptText:
    """The text the CLI receives must never parse as one of its commands."""

    @pytest.mark.parametrize(
        "text", ["/compact", "/model claude-opus-4-1", "/", "/dataviz chart"]
    )
    def test_leading_slash_gets_a_leading_space(self, text: str):
        assert cli_prompt_text(text) == f" {text}"

    @pytest.mark.parametrize(
        "text", ["hello", "", " /compact", "a/b", "<user_context>x</user_context>"]
    )
    def test_other_text_is_unchanged(self, text: str):
        assert cli_prompt_text(text) == text


class TestCliUserMessage:
    """A user message written straight to the CLI's transport."""

    def test_carries_the_mark_the_sdk_sets_for_verbatim_prompts(self):
        content = [
            {"type": "image", "source": {"type": "base64", "data": "x"}},
            {"type": "text", "text": "hello"},
        ]

        assert cli_user_message(content, "s1") == {
            "type": "user",
            "message": {"role": "user", "content": content},
            "parent_tool_use_id": None,
            "session_id": "s1",
            "client_composed": True,
        }


class TestBuildSdkEnvStandInModel:
    """A load-test account's turn talks to the scripted model, never to the
    deployment's provider with the deployment's key."""

    def test_the_cli_talks_to_the_stand_in_without_the_deployment_key(self):
        cfg = _make_config(
            use_openrouter=True,
            api_key="sk-or-deployment-key",
            base_url="https://openrouter.ai/api/v1",
        )
        with patch("backend.copilot.sdk.env.config", cfg):
            result = build_sdk_env(
                session_id="sess-1",
                user_id="user-1",
                stand_in_model_url=(
                    "http://pr-1-scripted-model.pr-1.svc.cluster.local:4010/api/v1"
                ),
            )

        assert (
            result["ANTHROPIC_BASE_URL"]
            == "http://pr-1-scripted-model.pr-1.svc.cluster.local:4010/api"
        )
        assert result["ANTHROPIC_AUTH_TOKEN"] == "load-test"
        assert result["ANTHROPIC_API_KEY"] == ""
        assert result["CLAUDE_CODE_OAUTH_TOKEN"] == ""
        assert "sk-or-deployment-key" not in result.values()
        # OpenRouter Broadcast's attribution is for OpenRouter only.
        assert "x-user-id" not in result.get("ANTHROPIC_CUSTOM_HEADERS", "")
        assert "pr-1-scripted-model.pr-1.svc.cluster.local" in result["NO_PROXY"].split(
            ","
        )
        assert result["no_proxy"] == result["NO_PROXY"]

    def test_a_turn_has_one_model_endpoint(self):
        with pytest.raises(ValueError, match="one model endpoint"):
            build_sdk_env(
                codex_gateway_url="http://127.0.0.1:43210",
                codex_gateway_token="loopback-capability",
                stand_in_model_url="http://scripted-model:4010/api/v1",
            )

    def test_the_stand_in_must_be_an_http_url(self):
        with pytest.raises(ValueError, match="http"):
            build_sdk_env(stand_in_model_url="scripted-model:4010/api/v1")
