"""Tool for prompting the user to connect a required integration.

When the copilot encounters an authentication failure (e.g. `gh` CLI returns
"authentication required"), it calls this tool to surface the credentials
setup card in the chat — the same UI that appears when a GitHub block runs
without configured credentials.
"""

import json
from typing import Any, cast

from backend.copilot.context import get_current_sandbox, get_execution_context
from backend.copilot.model import ChatSession
from backend.copilot.providers import SUPPORTED_PROVIDERS, get_provider_auth_types
from backend.copilot.tools.models import (
    ErrorResponse,
    NoResultsResponse,
    ResponseType,
    SetupInfo,
    SetupRequirementsResponse,
    ToolResponseBase,
    UserReadiness,
)
from backend.copilot.tools.utils import build_missing_credentials_from_field_info
from backend.data.model import CredentialsFieldInfo, CredentialsType
from backend.integrations.providers import ProviderName

from .ayrshare_managed import (
    AYRSHARE,
    ensure_profile,
    link_accounts_card,
    link_message,
    with_expert_grants,
)
from .base import BaseTool
from .credential_gaps import annotate_credential_gaps, credentials_for_gaps
from .expert_scope import annotate_expert_grants

CONNECT_INTEGRATION_TOOL = "connect_integration"

# Providers whose account AutoGPT holds: connecting shows the user a button to
# link their own accounts to it, never a key or token field.  Kept out of
# SUPPORTED_PROVIDERS, which also decides what is injected into the sandbox.
MANAGED_PROVIDERS: dict[str, str] = {AYRSHARE: "Ayrshare"}


class _IntegrationSetupResponse(SetupRequirementsResponse):
    # Persist the purpose even when the SDK omits default arguments. A GitHub
    # card without this field is read as a legacy shell request.
    for_shell: bool | None = None


def _supported_providers() -> list[str]:
    return [*SUPPORTED_PROVIDERS, *MANAGED_PROVIDERS]


def _merged_scopes(provider: str, extra: list[str]) -> frozenset[str]:
    entry = SUPPORTED_PROVIDERS.get(provider)
    defaults = entry["default_scopes"] if entry else []
    return frozenset(s for s in (*defaults, *extra) if s)


def requested_scopes(session: ChatSession | None) -> dict[str, frozenset[str]]:
    """The scopes this session's latest connect card asked for, per provider.

    The card counts an account as connected only when it grants every one of
    these, so whatever gets injected into the sandbox has to be chosen by the
    same rule. Read from the transcript, which already survives every turn.
    """
    found: dict[str, frozenset[str]] = {}
    legacy_github: frozenset[str] | None = None
    results: dict[str, str] = {}
    for message in reversed(session.messages if session else []):
        if message.role == "tool" and message.tool_call_id and message.content:
            results[message.tool_call_id] = message.content
        for call in reversed(message.tool_calls or []):
            parsed = _connect_call(call)
            if parsed is None:
                continue
            tool, args = parsed
            provider = str(args.get("provider") or "").strip().lower()
            if not provider or provider in found:
                continue
            if tool == "run_capability" and provider != "github":
                continue
            scopes = args.get("scopes")
            extra = [str(x).strip() for x in scopes] if isinstance(scopes, list) else []
            if provider == "github":
                card = _github_shell_card(tool, args, results.get(str(call.get("id"))))
                if card is None:
                    continue
                if card == "legacy":
                    if legacy_github is None:
                        legacy_github = _merged_scopes(provider, extra)
                    continue
            found[provider] = _merged_scopes(provider, extra)
    if legacy_github is not None:
        found.setdefault("github", legacy_github)
    return found


def _connect_call(call: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """The tool name and ``connect_integration`` arguments of a recorded call,
    or ``None`` for any other call.

    Baseline records the dispatcher (``run_capability`` with
    ``id="tool:connect_integration"``); the SDK records the tool it ran.  Both
    transcript shapes are read: arguments nested under ``"function"``, or flat.
    """
    function = call.get("function") or {}
    name = str(function.get("name") or call.get("name") or "")
    tool = name.rsplit("__", 1)[-1]
    if tool not in (CONNECT_INTEGRATION_TOOL, "run_capability"):
        return None
    raw = function.get("arguments") or call.get("arguments") or "{}"
    try:
        args = raw if isinstance(raw, dict) else json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(args, dict):
        return None
    if tool == "run_capability":
        if str(args.get("id") or "").strip().lower() != (
            f"tool:{CONNECT_INTEGRATION_TOOL}"
        ):
            return None
        args = args.get("input")
        if not isinstance(args, dict):
            return None
    return tool, args


def _github_shell_card(
    tool: str, args: dict[str, Any], raw_result: str | None
) -> str | None:
    """Whether a recorded GitHub connect call sets the shell's scopes.

    ``"shell"``: a setup card shown for a sandbox command (``for_shell``).
    ``"legacy"``: a direct ``connect_integration`` card with no ``for_shell`` on
    either the call or its result, recorded before the field existed; it counts
    only when no explicit shell card does.  ``None``: a preview, a refusal, an
    error or a standalone setup card, which leave the shell's scopes unchanged.

    The legacy reading can be removed once no retained chat transcript can hold
    a GitHub card without ``for_shell``.
    """
    result: Any = {}
    if raw_result is not None:
        try:
            result = json.loads(raw_result)
        except ValueError:
            return None
        if (
            not isinstance(result, dict)
            or result.get("type") != ResponseType.SETUP_REQUIREMENTS
        ):
            return None
    if (
        tool == CONNECT_INTEGRATION_TOOL
        and "for_shell" not in args
        and "for_shell" not in result
    ):
        return "legacy"
    if not result or result.get("for_shell", args.get("for_shell")) is not True:
        return None
    return "shell"


class ConnectIntegrationTool(BaseTool):
    """Surface the credentials setup UI when an integration is not connected."""

    @property
    def name(self) -> str:
        return CONNECT_INTEGRATION_TOOL

    @property
    def description(self) -> str:
        supported = ", ".join(f"'{p}'" for p in _supported_providers())
        return (
            f"Prompt the user to connect a required integration. "
            f"Supported providers: {supported}. "
            "'ayrshare' (post_to_* blocks) returns the card where the user "
            "links their social accounts, whenever they want to link them; "
            "never ask for its API key. "
            "Only use listed providers. Do NOT use for Google, Gmail or Slack. "
            "Use this for an explicit request to connect a supported account. "
            "For sandbox CLI or API authentication, set for_shell=true and "
            "call only when the relevant account is missing. "
            "Do NOT call this for block credentials. `run_agent` prompts for the "
            "correct provider automatically. Match `provider` to the failing "
            "CLI/API and retry it after the user connects via the chat card. "
            "In E2B/cloud sandbox mode the token (GH_TOKEN/GITHUB_TOKEN) is "
            "automatically injected per-command in bash_exec — no manual export needed. "
            "For git or gh in a network-isolated shell, skip sign-in and suggest "
            "a Local PC or E2B instead."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "provider": {
                    "type": "string",
                    "description": (
                        "Integration provider slug, e.g. 'github'. "
                        "Must be one of the supported providers."
                    ),
                    "enum": _supported_providers(),
                },
                "for_shell": {
                    "type": "boolean",
                    "description": (
                        "Set true when connecting for a sandbox command such as "
                        "git or gh. Omit for standalone account setup."
                    ),
                },
                "reason": {
                    "type": "string",
                    "description": (
                        "Brief explanation of why the integration is needed, "
                        "shown to the user in the setup card."
                    ),
                    "maxLength": 500,
                },
                "scopes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "OAuth scopes to request. Omit to use the provider default. "
                        "Add extra scopes when you need more access — e.g. for GitHub: "
                        "'repo' (clone/push/pull), 'read:org' (org membership), "
                        "'workflow' (GitHub Actions). "
                        "Requesting only the scopes you actually need is best practice."
                    ),
                },
            },
            "required": ["provider"],
        }

    @property
    def requires_auth(self) -> bool:
        # Require auth so only authenticated users can trigger the setup card.
        # user_id is read only to explain why an existing credential falls
        # short (missing scopes, refused refresh).
        return True

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        provider: str = "",
        reason: str = "",
        scopes: list[str] | None = None,
        for_shell: bool = False,
        **kwargs: Any,
    ) -> ToolResponseBase:
        """Build and return a :class:`SetupRequirementsResponse` for the requested provider.

        Validates the *provider* slug against the known registry, merges any
        agent-requested OAuth *scopes* with the provider defaults, and constructs
        the credential setup card payload that the frontend renders as an inline
        authentication prompt.

        Returns an :class:`ErrorResponse` if *provider* is unknown.
        """
        session_id = session.session_id if session else None
        provider = (provider or "").strip().lower()
        # Network isolation prevents git and gh from reaching GitHub. It
        # doesn't prevent connecting the account for use outside the shell.
        if (
            for_shell
            and provider == "github"
            and get_current_sandbox() is None
            and get_execution_context()[1] is not None
        ):
            # An expected limit of this shell, not a failed call: informational,
            # so it is not shown as an error.
            return NoResultsResponse(
                message=(
                    "This shell has no network access, so signing in to GitHub "
                    "won't let it reach your repository. Use a Local PC chat with "
                    "GitHub access or ask your administrator to enable a cloud sandbox."
                ),
                suggestions=[
                    "Use a Local PC chat with GitHub access",
                    "Ask your administrator to enable a cloud sandbox",
                ],
                name="shell_without_network",
                session_id=session_id,
            )

        reason = (reason or "").strip()[:500]  # cap LLM-controlled text
        extra_scopes: list[str] = [
            str(s).strip() for s in (scopes or []) if str(s).strip()
        ]

        if provider in MANAGED_PROVIDERS and user_id:
            # Connecting creates the user's real profile; a dry run may not.
            if session.dry_run:
                return ErrorResponse(
                    message=(
                        f"This is a dry-run session, so connecting "
                        f"{MANAGED_PROVIDERS[provider]} was skipped. Nothing was "
                        "created."
                    ),
                    error="dry_run",
                    session_id=session_id,
                )
            return await _connect_managed(
                user_id, provider, reason, session_id, session.expert_id
            )
        entry = SUPPORTED_PROVIDERS.get(provider)
        if not entry:
            supported = ", ".join(f"'{p}'" for p in _supported_providers())
            return ErrorResponse(
                message=(
                    f"Unknown provider '{provider}'. Supported providers: {supported}."
                ),
                error="unknown_provider",
                session_id=session_id,
            )

        display_name: str = entry["name"]
        supported_types: list[str] = get_provider_auth_types(provider)
        # Merge agent-requested scopes with provider defaults (deduplicated, order preserved).
        default_scopes: list[str] = entry["default_scopes"]
        seen: set[str] = set()
        merged_scopes: list[str] = []
        for s in default_scopes + extra_scopes:
            if s not in seen:
                seen.add(s)
                merged_scopes.append(s)
        field_key = f"{provider}_credentials"

        message_parts = [
            f"To continue, please connect your {display_name} account.",
        ]
        if reason:
            message_parts.append(reason)
        if session.expert_id is not None:
            message_parts.append(
                "Note: a credential connected here belongs to the account and "
                "is granted to this expert automatically."
            )

        # Route the single-provider entry through the shared serializer
        # used by run_block / run_agent so the payload shape (sorted scopes,
        # type+types fields, optional discriminator) stays in lockstep across
        # all three credential-surfacing tools. The casts narrow the runtime
        # strings — already validated upstream — to the typed enum/literal
        # the generic constructor expects.
        provider_enum = ProviderName(provider)
        typed_types: frozenset[CredentialsType] = cast(
            frozenset[CredentialsType], frozenset(supported_types)
        )
        field_info = CredentialsFieldInfo[ProviderName, CredentialsType](
            credentials_provider=frozenset([provider_enum]),
            credentials_types=typed_types,
            credentials_scopes=(frozenset(merged_scopes) if merged_scopes else None),
        )
        missing_credentials: dict[str, Any] = build_missing_credentials_from_field_info(
            credential_fields={field_key: field_info},
            matched_keys=set(),
        )
        # Preserve the registry's display name (e.g. "GitHub Credentials")
        # rather than the title-cased slug ("Github Credentials") that the
        # generic serializer produces from `field_key`.
        missing_credentials[field_key]["title"] = f"{display_name} Credentials"
        missing_credentials[field_key]["provider_name"] = display_name
        if user_id:
            # An account that is connected but short of a scope, or whose
            # refresh the provider refused, is not "not connected": say which,
            # and make the reconnect ask for everything it needs.
            missing_credentials, gap_messages = annotate_credential_gaps(
                await credentials_for_gaps(user_id, session.expert_id),
                {field_key: field_info},
                missing_credentials,
            )
            if gap_messages:
                message_parts[0] = " ".join(gap_messages)
            missing_credentials = await annotate_expert_grants(
                user_id, session.expert_id, missing_credentials
            )

        return _IntegrationSetupResponse(
            type=ResponseType.SETUP_REQUIREMENTS,
            for_shell=for_shell if provider == "github" else None,
            message=" ".join(message_parts),
            session_id=session_id,
            setup_info=SetupInfo(
                agent_id=f"connect_{provider}",
                agent_name=display_name,
                user_readiness=UserReadiness(
                    has_all_credentials=False,
                    missing_credentials=missing_credentials,
                    ready_to_run=False,
                ),
                requirements={
                    "credentials": [missing_credentials[field_key]],
                    "inputs": [],
                    "execution_modes": [],
                },
            ),
        )


async def _connect_managed(
    user_id: str,
    provider: str,
    reason: str,
    session_id: str | None,
    expert_id: str | None,
) -> ToolResponseBase:
    """The card for a provider AutoGPT holds the account for.

    Provisions the user's profile when it does not exist yet, through the
    same path as the builder's connect button, and hands back the card with
    that button.
    """
    error = await ensure_profile(user_id)
    if error is not None:
        error.session_id = session_id
        return error
    display_name = MANAGED_PROVIDERS[provider]
    field_key = f"{provider}_credentials"
    field_info = CredentialsFieldInfo[ProviderName, CredentialsType](
        credentials_provider=frozenset([ProviderName(provider)]),
        credentials_types=frozenset(["api_key"]),
        credentials_scopes=None,
    )
    missing = build_missing_credentials_from_field_info(
        credential_fields={field_key: field_info}, matched_keys=set()
    )
    missing[field_key]["title"] = f"{display_name} Credentials"
    missing[field_key]["provider_name"] = display_name
    missing, needs_grant = await with_expert_grants(user_id, expert_id, missing)
    lead = "To post to social networks, the user links their accounts once."
    return link_accounts_card(
        agent_id=f"connect_{provider}",
        agent_name=display_name,
        missing_credentials=missing,
        message=link_message(f"{lead} {reason}".strip(), needs_grant=needs_grant),
        session_id=session_id,
        execution_modes=(),
    )
