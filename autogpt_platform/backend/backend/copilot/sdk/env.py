"""SDK environment variable builder — importable without circular deps.

Extracted from ``service.py`` so that ``backend.blocks.orchestrator``
can reuse the same subscription / OpenRouter / direct-Anthropic logic
without pulling in the full copilot service module (which would create a
circular import through ``executor`` → ``credit`` → ``block_cost_config``).
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any
from urllib.parse import urlparse, urlsplit, urlunsplit

from backend.copilot.config import ChatConfig
from backend.copilot.host_fs import cli_tmpdir
from backend.copilot.llm_attribution import openrouter_attribution
from backend.copilot.moonshot import is_moonshot_model, moonshot_context_window
from backend.copilot.sdk.subscription import host_login_env, validate_subscription

# ChatConfig is stateless (reads env vars) — a separate instance is fine.
# A singleton would require importing service.py which causes the circular dep
# this module was created to avoid.
config = ChatConfig()
logger = logging.getLogger(__name__)

# Both launch paths check the CLI binary themselves (``cli_version``), from the
# allowlisted environment. The SDK's own check takes no environment, so before
# each launch it would start the CLI with the backend's whole one; an empty
# value would leave it on.
os.environ["CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK"] = "1"

# RFC 7230 §3.2.6 — keep only printable ASCII; strip control chars and non-ASCII.
_HEADER_SAFE_RE = re.compile(r"[^\x20-\x7e]")
_MAX_HEADER_VALUE_LEN = 128
_LOOPBACK_NO_PROXY_HOSTS = ("127.0.0.1", "localhost", "::1")

# A direct-Anthropic launch's credential and where it goes, carried over from
# the backend's environment: what the CLI used to inherit along with the rest.
_DIRECT_ANTHROPIC_NAMES = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
)

# CLI flag for ``ClaudeAgentOptions.extra_args``. Every prompt we send is user
# or graph text, never a CLI slash command.
DISABLE_SLASH_COMMANDS_FLAG = "disable-slash-commands"

# CLI flag for ``ClaudeAgentOptions.extra_args``. Left on, a resumed session
# sends the system prompt and tools it recorded on its first request, not ours.
SYSTEM_PROMPT_SNAPSHOT_FLAG = "system-prompt-snapshot"


def without_url_credentials(url: str) -> str:
    """*url* without a user name and password some deployments embed in it."""
    parts = urlsplit(url)
    if "@" not in parts.netloc:
        return url
    return urlunsplit(parts._replace(netloc=parts.netloc.rpartition("@")[2]))


def cli_prompt_text(text: str) -> str:
    """*text* as the CLI must receive it to send it on to the model.

    Even with the flag above, the CLI answers a prompt that starts with "/"
    itself when it names a built-in command. It only looks at the first
    character, so a leading space keeps the text whole.
    """
    return f" {text}" if text.startswith("/") else text


def cli_user_message(content: list[dict[str, Any]], session_id: str) -> dict[str, Any]:
    """A stream-json user message the CLI hands to the model as written.

    ``ClaudeAgentOptions.verbatim_prompts`` marks every message the SDK writes
    ``client_composed``; a message written straight to the transport must
    carry the mark itself.
    """
    return {
        "type": "user",
        "message": {"role": "user", "content": content},
        "parent_tool_use_id": None,
        "session_id": session_id,
        "client_composed": True,
    }


def _no_proxy_value(*hosts: str) -> str:
    """The backend's NO_PROXY with *hosts* added, for a model endpoint the
    CLI must reach directly rather than through a configured proxy."""
    entries: list[str] = []
    for value in (os.environ.get("NO_PROXY", ""), os.environ.get("no_proxy", "")):
        for entry in value.split(","):
            entry = entry.strip()
            if entry and entry.lower() not in {item.lower() for item in entries}:
                entries.append(entry)
    for host in hosts:
        if host.lower() not in {item.lower() for item in entries}:
            entries.append(host)
    return ",".join(entries)


def build_sdk_env(
    session_id: str | None = None,
    user_id: str | None = None,
    sdk_cwd: str | None = None,
    model: str | None = None,
    codex_gateway_url: str | None = None,
    codex_gateway_token: str | None = None,
    stand_in_model_url: str | None = None,
    *,
    enable_computer_use_beta: bool = False,
    context_window: int | None = None,
) -> dict[str, str]:
    """Build env vars for the SDK CLI subprocess.

    A launch keeps nothing else of the backend's environment but what the OS
    and the network need, proxy settings as configured, credentials included
    (``launch_env.py``), so each mode states every credential it uses.

    Five modes (checked in order):
    1. **Codex gateway** — request-scoped loopback Anthropic compatibility.
       A registered LLM endpoint's gateway (``llm_endpoint_gateway``) is passed
       the same way: both are loopback fronts for a model the CLI cannot reach.
    2. **Stand-in model** — a load-test account's turn
       (``backend/copilot/load_test.py``): the CLI talks to the scripted model
       at *stand_in_model_url*, an OpenAI-style base URL ending in ``/v1``,
       with a placeholder token, so the deployment's key never goes to it.
    3. **Subscription** — clears all keys; CLI uses ``claude login`` auth,
       or the login the host holds in ``CLAUDE_CODE_OAUTH_TOKEN``.
    4. **Direct Anthropic** — carries the deployment's ``ANTHROPIC_API_KEY``,
       and any auth token or base URL set beside it, over from the backend's
       environment.
    5. **OpenRouter** (default) — overrides base URL and auth token to
       route through the proxy, with the headers and body fields OpenRouter
       Broadcast attributes generations by (user, chat session,
       environment). Only this mode reaches Broadcast, so only its
       generations show in PostHog LLM analytics.

    All modes receive workspace isolation (``CLAUDE_CODE_TMPDIR``) and
    security hardening env vars to prevent .claude.md loading, prompt
    history persistence, auto-memory writes, and non-essential traffic.

    *model* is the resolved SDK model slug (e.g. ``"moonshotai/kimi-k2.6"``
    or ``"anthropic/claude-sonnet-4-6"``).  Used to gate model-specific env
    vars (``CLAUDE_AUTOCOMPACT_PCT_OVERRIDE`` is skipped for Moonshot) and
    the provider restriction, which only applies to Claude-only sessions.

    *context_window* replaces the configured window for a model the config
    knows nothing about, such as one served by a registered LLM endpoint.

    *enable_computer_use_beta* opts the CLI into the Anthropic
    ``computer-use-2025-11-24`` beta header via the ``ANTHROPIC_BETAS``
    env var (which works across subscription, direct, and API-key auth).
    This is gated by the caller on (a) the per-user Local PC and
    computer-use flags, (b) a chat whose computer use asks on a card or has
    the pop-up's yes, and (c) the connected shim advertising the
    ``computer_use`` capability.  This function adds the
    final guard: **OpenRouter transport always rejects Anthropic beta
    headers**, so even if the caller asks for it, OpenRouter mode keeps
    the strip flag and skips the beta opt-in.  A Codex gateway or a
    stand-in model answers in Anthropic's place, so neither gets it either.
    """
    if (codex_gateway_url is None) != (codex_gateway_token is None):
        raise ValueError(
            "codex_gateway_url and codex_gateway_token must be provided together"
        )
    if codex_gateway_token is not None and not codex_gateway_token:
        raise ValueError("Codex gateway token must not be empty")
    if codex_gateway_url is not None and stand_in_model_url is not None:
        raise ValueError(
            "A turn has one model endpoint: a Codex gateway or a stand-in model"
        )
    if codex_gateway_url is not None:
        parsed_gateway = urlparse(codex_gateway_url)
        if parsed_gateway.scheme != "http" or parsed_gateway.hostname not in {
            "127.0.0.1",
            "::1",
            "localhost",
        }:
            raise ValueError("Codex gateway must use a loopback HTTP URL")

    # A connected Codex account is a request-scoped auth transport.  It must
    # win over the deployment-wide profile, including ``local``: the loopback
    # gateway speaks the Anthropic wire protocol expected by Claude Code even
    # when the configured baseline provider does not.
    if codex_gateway_url is not None and codex_gateway_token is not None:
        no_proxy = _no_proxy_value(*_LOOPBACK_NO_PROXY_HOSTS)
        env: dict[str, str] = {
            "ANTHROPIC_BASE_URL": codex_gateway_url.rstrip("/"),
            "ANTHROPIC_AUTH_TOKEN": codex_gateway_token,
            "ANTHROPIC_API_KEY": "",
            "CLAUDE_CODE_OAUTH_TOKEN": "",
            "CLAUDE_CODE_REFRESH_TOKEN": "",
            "NO_PROXY": no_proxy,
            "no_proxy": no_proxy,
        }

    elif stand_in_model_url is not None:
        base = stand_in_model_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        parsed_stand_in = urlparse(base)
        if parsed_stand_in.scheme not in {"http", "https"} or not (
            parsed_stand_in.hostname
        ):
            raise ValueError("The stand-in model URL must be an http(s) URL")
        no_proxy = _no_proxy_value(parsed_stand_in.hostname)
        env = {
            "ANTHROPIC_BASE_URL": base,
            # The scripted model accepts any token; the CLI needs one to send.
            "ANTHROPIC_AUTH_TOKEN": "load-test",
            "ANTHROPIC_API_KEY": "",
            "CLAUDE_CODE_OAUTH_TOKEN": "",
            "CLAUDE_CODE_REFRESH_TOKEN": "",
            "NO_PROXY": no_proxy,
            "no_proxy": no_proxy,
        }

    # Transports that don't run the SDK at all (currently: ``local`` —
    # Ollama et al. don't implement Anthropic's wire protocol) must not
    # reach this builder. The processor downgrades extended_thinking →
    # fast for those transports, so an entry here indicates a bug
    # upstream.  Fail loudly rather than constructing a doomed env.
    elif not config.transport.supports_sdk:
        raise RuntimeError(
            f"build_sdk_env() called under transport "
            f"{config.transport.name!r}, which doesn't support the SDK. "
            "The request should have been downgraded to the baseline "
            "path — see executor.processor.resolve_use_sdk."
        )

    # --- Mode 1: Claude Code subscription auth ---
    elif config.use_claude_code_subscription:
        validate_subscription(config.claude_agent_cli_path)
        env = {
            "ANTHROPIC_API_KEY": "",
            "ANTHROPIC_AUTH_TOKEN": "",
            "ANTHROPIC_BASE_URL": "",
            **host_login_env(),
        }

    # --- Mode 2: Direct Anthropic (no proxy hop) ---
    elif not config.openrouter_active:
        # Clear OAuth tokens so CLI uses the deployment's ANTHROPIC_API_KEY
        # rather than subscription auth if the container has those tokens set.
        env = {
            **{
                name: value
                for name in _DIRECT_ANTHROPIC_NAMES
                if (value := os.environ.get(name))
            },
            "CLAUDE_CODE_OAUTH_TOKEN": "",
            "CLAUDE_CODE_REFRESH_TOKEN": "",
        }

    # --- Mode 3: OpenRouter proxy ---
    else:
        base = (config.base_url or "").rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        env = {
            "ANTHROPIC_BASE_URL": base,
            "ANTHROPIC_AUTH_TOKEN": config.api_key or "",
            "ANTHROPIC_API_KEY": "",  # force CLI to use AUTH_TOKEN
            "CLAUDE_CODE_OAUTH_TOKEN": "",  # prevent OAuth override of ANTHROPIC_AUTH_TOKEN
            "CLAUDE_CODE_REFRESH_TOKEN": "",  # prevent token refresh via subscription
        }

        # Inject broadcast headers: OpenRouter Broadcast skips the
        # Anthropic-native ``/messages`` endpoint unless ``x-session-id``
        # is present.
        def _safe(v: str) -> str:
            return _HEADER_SAFE_RE.sub("", v).strip()[:_MAX_HEADER_VALUE_LEN]

        parts = []
        if session_id:
            parts.append(f"x-session-id: {_safe(session_id)}")
        if user_id:
            parts.append(f"x-user-id: {_safe(user_id)}")
        if parts:
            env["ANTHROPIC_CUSTOM_HEADERS"] = "\n".join(parts)
        env["CLAUDE_CODE_EXTRA_BODY"] = _broadcast_extra_body(
            session_id, user_id, model
        )

    # --- Common: workspace isolation + security hardening (all modes) ---
    # A per-session temp dir of the backend's own (fixes /tmp/claude-0/
    # permission errors in E2B); the caller creates it with _make_cli_tmpdir.
    if sdk_cwd:
        env["CLAUDE_CODE_TMPDIR"] = cli_tmpdir(sdk_cwd)

    # Harden multi-tenant deployment: prevent loading untrusted workspace
    # .claude.md files, writing auto-memory, and sending non-essential
    # telemetry traffic.
    env["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] = "1"
    env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    # Run sub-agents in the foreground.  Since Claude Code 2.1.198 the
    # Agent/Task tool launches them in the background by default and returns
    # ``async_launched`` at once; their report only arrives as a new CLI turn
    # after the ``ResultMessage``, by which point the turn has ended and the
    # CLI has been closed, killing the sub-agent and losing its work.  This
    # also stops the CLI from moving long tool calls to the background.
    env["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"] = "1"
    # Run every sub-agent on the turn's model; without _FORCE the Agent tool's
    # ``model`` argument and an agent type's own model both override ``inherit``.
    env["CLAUDE_CODE_SUBAGENT_MODEL"] = "inherit"
    env["CLAUDE_CODE_SUBAGENT_MODEL_FORCE"] = "1"
    # Keep TodoWrite, the checklist the UI renders; the CLI otherwise swaps in
    # its TaskCreate/TaskUpdate tools.
    env["CLAUDE_CODE_ENABLE_TASKS"] = "0"

    # Request-scoped Codex or stand-in model routing overrides the deployment
    # provider profile. Only effective Anthropic transports support its native
    # computer-use beta.
    computer_use_via_cli = (
        enable_computer_use_beta
        and codex_gateway_url is None
        and stand_in_model_url is None
        and config.transport.name in {"subscription", "direct_anthropic"}
    )
    if computer_use_via_cli:
        existing_betas = (env.get("ANTHROPIC_BETAS") or "").strip()
        if "computer-use-2025-11-24" not in existing_betas:
            env["ANTHROPIC_BETAS"] = (
                f"{existing_betas},computer-use-2025-11-24".lstrip(",")
                if existing_betas
                else "computer-use-2025-11-24"
            )
    else:
        # Strip Anthropic-specific beta headers that OpenRouter rejects.
        # NOTE: this disables ALL experimental betas including
        # context-management-2025-06-27.  This is intentional: OpenRouter
        # compatibility takes priority, and Anthropic direct mode ignores this
        # flag harmlessly (those betas are not enabled there either by default).
        env["CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS"] = "1"

    # Pin the CLI's perceived context window explicitly.  This env var is the
    # highest-precedence input to the CLI's window resolution, so it preempts
    # the model table, the 1M capability flags and the server-side experiment
    # branches that newer CLIs consult — without it the compaction trigger is
    # an emergent property of whichever bundled CLI we happen to ship.
    window = context_window or _pinned_context_window(model)
    env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = str(window)

    # The window above is clamped by the model's own window, which this
    # kill-switch holds at 200K; keeping it set past that point would swallow
    # the raise silently.  1M is GA (no beta header) on Sonnet 4.6+/5, so the
    # experimental-betas flag above does not cover it.
    if window <= _CLI_DEFAULT_CONTEXT_WINDOW:
        env["CLAUDE_CODE_DISABLE_1M_CONTEXT"] = "1"

    # Trigger threshold, as a percentage of the window pinned above (CLI
    # default: ~93%).  The override caps Anthropic cache-creation cost;
    # Moonshot routes skip it because their OpenRouter endpoint returns
    # ``cache_create=0`` (no cache writes happen, so there's no cost to cap)
    # and an aggressive trigger cascades into 3+ compactions per turn.
    # Operators can also set the config to 0 to disable globally.
    # An endpoint turn (it passes its own window) skips it too: no Anthropic
    # cache is written, and a small window times the percentage can land under
    # the prompt and tools alone, so the CLI would compact before every call.
    if (
        context_window is None
        and not is_moonshot_model(model)
        and config.claude_agent_autocompact_pct_override > 0
    ):
        env["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"] = str(_autocompact_pct_for_model(model))

    # Disable gzip on API responses to prevent ZlibError decompression
    # failures (see oven-sh/bun#23149, anthropics/claude-code#18302).
    # Appended to any existing ANTHROPIC_CUSTOM_HEADERS (OpenRouter mode
    # already sets trace headers above).
    accept_encoding = "Accept-Encoding: identity"
    existing = env.get("ANTHROPIC_CUSTOM_HEADERS", "")
    env["ANTHROPIC_CUSTOM_HEADERS"] = (
        f"{existing}\n{accept_encoding}" if existing else accept_encoding
    )

    return env


# What the CLI assumes any Claude model's window to be once 1M is gated off.
_CLI_DEFAULT_CONTEXT_WINDOW = 200_000


def _pinned_context_window(model: str | None) -> int:
    """Configured window pin, capped at a Moonshot route's real window.

    A pin above what the provider serves puts the compaction trigger past the
    point the provider rejects the turn, so compaction never fires.  Anthropic
    is deliberately not capped: the catalog holds every Anthropic entry at 200K
    pending the Claude-5 tokenizer soak, which would cancel a legitimate raise.
    An unlisted Kimi SKU falls back to the window the CLI assumes anyway.
    """
    window = config.claude_agent_context_window
    if not is_moonshot_model(model):
        return window
    return min(window, moonshot_context_window(model) or _CLI_DEFAULT_CONTEXT_WINDOW)


# Sonnet 5's tokenizer counts ~30% more tokens than 4.x for the same text,
# so the same 50%-of-200K trigger would compact at ~77% of the *text* budget
# 4.x sessions get.  Scaling the trigger by the inflation factor keeps the
# effective text-equivalent context at parity (50% -> 65% = 130K tokens
# ~= 100K 4.x-tokens' worth), without touching the perceived window.
_SONNET_5_TOKENIZER_INFLATION = 1.3


def _autocompact_pct_for_model(model: str | None) -> int:
    """Auto-compaction trigger percentage for ``model``.

    Base value from config; Sonnet 5 is scaled up by the tokenizer-inflation
    factor (capped at 90, below the CLI's ~93% internal ceiling) so its
    compaction fires at the same text-equivalent point as on 4.x models.
    """
    pct = config.claude_agent_autocompact_pct_override
    if model and "claude-sonnet-5" in model:
        pct = min(round(pct * _SONNET_5_TOKENIZER_INFLATION), 90)
    return pct


def _broadcast_extra_body(
    session_id: str | None, user_id: str | None, model: str | None
) -> str:
    """``CLAUDE_CODE_EXTRA_BODY``: JSON the CLI merges into every request body
    (main turn, sub-agents, compaction), carrying the fields OpenRouter
    Broadcast attributes a generation by, and the providers to route it to.

    ``metadata.user_id`` replaces the CLI's own (a JSON blob of its device and
    session ids) so that every user field on the request names the same
    platform user.
    """
    body = openrouter_attribution(
        user_id=user_id, session_id=session_id, generation_name="copilot-sdk"
    )
    if user_id:
        body["metadata"] = {"user_id": body["user"]}
    claude_only = _is_claude_model(model) and (
        not config.claude_agent_fallback_model
        or _is_claude_model(config.claude_agent_fallback_model)
    )
    if config.openrouter_provider_order and claude_only:
        body["provider"] = {
            "order": list(config.openrouter_provider_order),
            "only": list(config.openrouter_provider_order),
            "allow_fallbacks": False,
        }
    elif config.openrouter_provider_order:
        logger.info(
            "Skipping CHAT_OPENROUTER_PROVIDER_ORDER: requires Claude-only "
            "primary and fallback models (model=%r, fallback=%r)",
            model,
            config.claude_agent_fallback_model,
        )
    return json.dumps(body)


def _is_claude_model(model: str | None) -> bool:
    """Whether *model* is an Anthropic slug, routed (``anthropic/…``) or
    bare (``claude-…``)."""
    return model is not None and model.strip().lower().startswith(
        ("anthropic/", "claude-")
    )
