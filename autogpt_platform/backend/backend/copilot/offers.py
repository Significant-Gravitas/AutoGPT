"""Server-owned description of the AI connections a user can chat over.

``transports`` answers "which routes exist and which is default". That is
enough to route a turn, but not enough to render one: the client has been
deciding what a connection is called, what backs it, and which provider it
belongs to. Those are product and billing statements, and a client that
computes them drifts from the server that enforces them.

This module states them once, on the side that knows. It is additive —
``GET /transports`` keeps its shape, so nothing has to migrate at once.
"""

import asyncio
import logging

from pydantic import BaseModel

from backend.copilot.config import ChatConfig, CopilotLlmAuthProvider, CopilotLLMModel
from backend.copilot.model_router import ModelMode
from backend.copilot.provider_tiers import (
    TIER_LABELS,
    codex_tier_models,
    platform_tier_models,
    resolve_engine_mode,
)
from backend.copilot.transports import (
    ChatTransportResponse,
    get_chat_transports,
    is_deployment_chat_available,
    settings,
)
from backend.copilot.xai import XAI_CHAT_MODELS
from backend.data.entitlement import org_whose_plan_decides
from backend.integrations.codex.access import CODEX_MINIMUM_PLAN_ERROR, has_codex_access
from backend.util.entitlements import (
    Entitlement,
    EntitlementVerdict,
    entitlement_verdict,
)
from backend.util.feature_flag import Flag, get_flag_variant
from backend.util.settings import BehaveAs

logger = logging.getLogger(__name__)

# The arm of the chat-connection-upsell experiment that sees the locked
# ChatGPT connection; control, or no enrolment, keeps today's list.
UPSELL_ARM = "upsell"


class ConnectionTier(BaseModel):
    """One quality level on a connection.

    ``display_model`` is the model this tier resolves to, run through the
    same router the turn will use — feature-flag cell, then registry, then
    config — so it cannot drift from what actually answers.

    On a ChatGPT connection it is the model the catalog pins for that cell,
    read straight from the registry -- no lease, no call to the account.
    What a lease would add is confirmation that this particular account still
    advertises it; the router checks that when the turn runs and falls back
    if not, so the name here is the routed model rather than a guarantee.
    ``None`` only when the catalog pins nothing for the cell.
    """

    tier: CopilotLLMModel
    label: str
    selectable: bool
    display_model: str | None = None
    # Why this tier cannot be picked, when it cannot. Advanced is a paid
    # tier on hosted, so the row stays visible and says what unlocks it --
    # hiding it would remove the upgrade reason it exists to create.
    lock_reason: str | None = None


class AIConnectionOffer(BaseModel):
    offer_id: str
    auth_provider: CopilotLlmAuthProvider
    provider_family: str
    display_name: str
    auth_method: str
    credential_id: str | None
    backed_by_label: str
    description: str
    state: str
    selectable: bool
    is_default: bool
    tiers: list[ConnectionTier]
    limitations: list[str]
    lock_reason: str | None = None
    unlock_href: str | None = None


class AIConnectionOffersResponse(BaseModel):
    offers: list[AIConnectionOffer]


async def get_connection_offers(
    user_id: str, org_id: str | None
) -> list[AIConnectionOffer]:
    """Describe every connection for chats in *org_id*, naming the models where
    they are knowable.

    The engine is resolved once for the user rather than per offer: it is a
    property of the deployment, not of which connection the user picks.
    """
    config = ChatConfig()
    (mode, models), advanced_lock, transports = await asyncio.gather(
        _platform_models(user_id, config),
        advanced_tier_lock(user_id, org_id, "platform"),
        get_chat_transports(user_id),
    )
    codex_models = codex_tier_models(mode)
    # Each connection of the user's own has its own wording for the lock.
    locks: dict[CopilotLlmAuthProvider, str | None] = {"platform": advanced_lock}
    for route in OWN_CONNECTION_ADVANCED_TIER_LOCK_REASONS:
        if any(transport.auth_provider == route for transport in transports):
            locks[route] = await advanced_tier_lock(user_id, org_id, route)
    offers = [
        _offer(
            transport,
            models,
            codex_models,
            locks.get(transport.auth_provider, advanced_lock),
        )
        for transport in transports
    ]
    locked = await _locked_codex_offer(user_id, offers, codex_models)
    return offers + ([locked] if locked else [])


async def _platform_models(
    user_id: str, config: ChatConfig
) -> tuple[ModelMode, dict[CopilotLLMModel, str | None]]:
    """The engine, and what each platform tier resolves to on it."""
    mode = resolve_engine_mode(config)
    return mode, await platform_tier_models(mode, user_id, config)


async def _locked_codex_offer(
    user_id: str,
    offers: list[AIConnectionOffer],
    codex_models: dict[CopilotLLMModel, str | None],
) -> AIConnectionOffer | None:
    """The ChatGPT connection a plan does not include, shown rather than hidden.

    ``get_chat_transports`` answers what may run, and it is right to omit a
    transport the entitlement forbids -- anything that routes a turn reads
    that list, and an unroutable entry there would be a bug waiting to
    happen. What it cannot say is *why* the connection is missing, so a user
    below the plan sees no ChatGPT at all and no way to learn one exists.

    This offer says so, in the one place that exists to describe rather than
    route. It is never selectable and carries no credential, so nothing can
    accidentally send a turn down it.
    """
    if any(offer.provider_family == "openai" for offer in offers):
        return None
    if not _is_hosted():
        # Self-host grants the entitlement outright; there is nothing to sell.
        return None
    try:
        entitled = await has_codex_access(user_id)
    except Exception:
        # A missing upsell is harmless; falsely telling an already-entitled
        # user to buy a plan during an entitlement outage is not.
        logger.warning(
            "Unable to resolve Codex entitlement for user %s; hiding upsell",
            user_id,
            exc_info=True,
        )
        return None
    if entitled:
        # Entitled but unconnected: the settings page owns that invitation.
        return None
    # Read last: the read is the experiment's exposure, so only someone the
    # upsell could reach is counted. An override forcing the flag on reads
    # True, and shows it too.
    arm = await get_flag_variant(Flag.CHAT_CONNECTION_UPSELL, user_id, None)
    if arm is not True and arm != UPSELL_ARM:
        return None

    return AIConnectionOffer(
        offer_id="codex:locked",
        auth_provider="codex",
        provider_family="openai",
        display_name="ChatGPT",
        auth_method="chatgpt_oauth",
        credential_id=None,
        backed_by_label="Your ChatGPT plan",
        description=(
            "Run chats on a ChatGPT plan you already pay for, spending no "
            "AutoGPT credits."
        ),
        state="locked",
        selectable=False,
        is_default=False,
        # Named even though nothing here can be picked: "what you get" is the
        # whole argument for connecting, and a surface that cannot say which
        # models is asking the user to take it on faith. Not selectable, so
        # naming them cannot be mistaken for offering them.
        tiers=[
            ConnectionTier(
                tier=tier,
                label=label,
                selectable=False,
                display_model=codex_models.get(tier),
            )
            for tier, label in TIER_LABELS.items()
        ],
        limitations=[],
        lock_reason=CODEX_MINIMUM_PLAN_ERROR,
        unlock_href="/settings/billing",
    )


def offer_id_for(transport: ChatTransportResponse) -> str:
    """Stable across requests, and unique per account.

    The platform route carries no credential, and a user may hold several
    ChatGPT accounts, so neither half identifies an offer on its own.
    """
    return f"{transport.auth_provider}:{transport.credential_id or 'deployment'}"


ADVANCED_TIER_LOCK_REASON = "A Max plan or higher is required for Advanced."
TEAM_ADVANCED_TIER_LOCK_REASON = (
    "This organization's plan doesn't include Advanced. Ask its owner about "
    "adding it."
)
NO_ORG_ACCESS_LOCK_REASON = "You can no longer work in this organization."
OWN_CONNECTION_ADVANCED_TIER_LOCK_REASON = (
    "Advanced on your own ChatGPT connection needs a personal Max plan or higher."
)
OWN_CONNECTION_ADVANCED_TIER_LOCK_REASONS: dict[CopilotLlmAuthProvider, str] = {
    "codex": OWN_CONNECTION_ADVANCED_TIER_LOCK_REASON,
    "xai": "Advanced on your own xAI key needs a personal Max plan or higher.",
}


class EntitlementUnavailable(Exception):
    """The entitlement service could not answer.

    Raised only on the enforcement path, where "we do not know" has to be
    refused rather than guessed at.
    """


async def advanced_tier_entitled(
    user_id: str, org_id: str | None, route: CopilotLlmAuthProvider
) -> bool:
    """Whether :func:`advanced_tier_verdict` grants it."""
    return (await advanced_tier_verdict(user_id, org_id, route)).granted


async def advanced_tier_verdict(
    user_id: str, org_id: str | None, route: CopilotLlmAuthProvider
) -> EntitlementVerdict:
    """Whether this user holds the Advanced entitlement for a chat in *org_id*
    on *route*, both of which callers read from the chat itself. On AutoGPT's
    own connection a team organization's plan decides there. Anywhere else, and
    on a connection of the user's own, which costs the team nothing, the user's
    own plan does.

    This is the enforcement answer, so it never invents one: a lookup that
    fails raises rather than returning a verdict. The presentation answer
    lives in ``advanced_tier_lock`` and is deliberately more forgiving --
    the two must not be the same function, because a billing hiccup that
    should merely leave a control enabled must not also authorize spend.
    """
    try:
        return await entitlement_verdict(
            user_id,
            Entitlement.ADVANCED_MODEL_TIER,
            org_id if route == "platform" else None,
        )
    except Exception as exc:
        raise EntitlementUnavailable(str(exc)) from exc


async def advanced_tier_lock(
    user_id: str, org_id: str | None, route: CopilotLlmAuthProvider
) -> str | None:
    """Why the picker locks the Advanced tier in *org_id* on *route*, or None to
    offer it.

    Presentation only. A failure to resolve the entitlement leaves the tier
    on offer rather than locked: a billing hiccup should not make someone's
    model quietly disappear from the menu. The turn itself is still checked
    by ``advanced_tier_entitled``, which refuses when it cannot tell -- so
    being generous here costs nothing.
    """
    try:
        verdict = await advanced_tier_verdict(user_id, org_id, route)
        if verdict.granted:
            return None
        if verdict.no_access:
            return NO_ORG_ACCESS_LOCK_REASON
        if verdict.by_org_plan:
            return TEAM_ADVANCED_TIER_LOCK_REASON
        # In a team, say that it is this connection that goes by their own plan.
        in_a_team = (
            route != "platform" and await org_whose_plan_decides(org_id) is not None
        )
    except Exception:
        logger.warning(
            "Could not resolve the Advanced tier entitlement; leaving it on "
            "offer. The turn is still enforced separately.",
            exc_info=True,
        )
        return None
    if in_a_team:
        return OWN_CONNECTION_ADVANCED_TIER_LOCK_REASONS.get(
            route, OWN_CONNECTION_ADVANCED_TIER_LOCK_REASON
        )
    return ADVANCED_TIER_LOCK_REASON


def _offer(
    transport: ChatTransportResponse,
    platform_models: dict[CopilotLLMModel, str | None],
    codex_models: dict[CopilotLLMModel, str | None],
    advanced_lock: str | None,
) -> AIConnectionOffer:
    return AIConnectionOffer(
        offer_id=offer_id_for(transport),
        auth_provider=transport.auth_provider,
        provider_family=_provider_family(transport.auth_provider),
        display_name=transport.label,
        auth_method=_auth_method(transport.auth_provider),
        credential_id=transport.credential_id,
        backed_by_label=_backed_by_label(transport),
        description=_description(transport),
        state="ready" if transport.available else "unavailable",
        selectable=transport.available,
        is_default=transport.default,
        tiers=_tiers_for(
            transport,
            platform_models,
            codex_models,
            advanced_lock,
        ),
        limitations=_limitations(transport),
    )


def _tiers_for(
    transport: ChatTransportResponse,
    platform_models: dict[CopilotLLMModel, str | None],
    codex_models: dict[CopilotLLMModel, str | None],
    advanced_lock: str | None,
) -> list[ConnectionTier]:
    if transport.auth_provider == "microsoft_365_copilot":
        return []
    models: dict[CopilotLLMModel, str | None] = {
        "platform": platform_models,
        "codex": codex_models,
        "xai": {**XAI_CHAT_MODELS},
    }[transport.auth_provider]
    return [
        ConnectionTier(
            tier=tier,
            label=label,
            selectable=(
                transport.available and (advanced_lock is None or tier != "advanced")
            ),
            display_model=models.get(tier),
            lock_reason=advanced_lock if tier == "advanced" else None,
        )
        for tier, label in TIER_LABELS.items()
    ]


def _provider_family(auth_provider: CopilotLlmAuthProvider) -> str:
    # Presentation grouping, not the credential discriminator: ChatGPT OAuth
    # and an OpenAI API key are one family and two very different credentials.
    if auth_provider == "codex":
        return "openai"
    if auth_provider == "microsoft_365_copilot":
        return "microsoft"
    if auth_provider == "xai":
        return "xai"
    return "autogpt"


def _auth_method(auth_provider: CopilotLlmAuthProvider) -> str:
    if auth_provider == "codex":
        return "chatgpt_oauth"
    if auth_provider == "microsoft_365_copilot":
        return "device_code"
    if auth_provider == "xai":
        return "api_key"
    return "deployment"


def _is_hosted() -> bool:
    return settings.config.behave_as == BehaveAs.CLOUD


def _backed_by_label(transport: ChatTransportResponse) -> str:
    if transport.auth_provider == "codex":
        return "Your ChatGPT plan"
    if transport.auth_provider == "microsoft_365_copilot":
        return "Your Microsoft 365 Copilot plan"
    if transport.auth_provider == "xai":
        return "Your xAI API key"
    return "Your AutoGPT plan" if _is_hosted() else "This server's chat provider"


def _description(transport: ChatTransportResponse) -> str:
    """What backs a run, in the user's terms.

    The credits contrast only means something where credits exist, so the
    self-hosted line says what it actually has instead of denying something
    that was never there.
    """
    if transport.auth_provider == "codex":
        return (
            "New chats are backed by your ChatGPT plan, and spend no AutoGPT credits."
        )
    if transport.auth_provider == "microsoft_365_copilot":
        return (
            "New chats are backed by your work or school Microsoft 365 "
            "Copilot plan, and spend no AutoGPT credits."
        )
    if transport.auth_provider == "xai":
        return (
            "New chats run on Grok with your own xAI API key. xAI bills that "
            "usage to you, and the replies spend no AutoGPT credits."
        )
    if _is_hosted():
        return "New chats are backed by your AutoGPT plan, and spend AutoGPT credits."
    return "New chats are backed by the chat provider configured on this server."


def _limitations(transport: ChatTransportResponse) -> list[str]:
    limitations: list[str] = []
    if transport.auth_provider in {"codex", "microsoft_365_copilot", "xai"}:
        # Stated because it is a real edge a user can hit, not a policy note:
        # the builder panel accepts only the platform route.
        limitations.append("The workflow builder's chat panel always runs on AutoGPT.")
    if transport.auth_provider == "microsoft_365_copilot":
        limitations.extend(
            [
                "Microsoft 365 Copilot returns text and does not run AutoGPT tools.",
                "Local files are unsupported; use OneDrive or SharePoint links.",
            ]
        )
    if transport.auth_provider == "xai":
        limitations.append("Chats on your Local PC are unsupported.")
    if transport.auth_provider == "platform" and not is_deployment_chat_available():
        limitations.append("No chat provider is configured on this server yet.")
    return limitations
