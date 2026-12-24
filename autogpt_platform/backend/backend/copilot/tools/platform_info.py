"""Platform info tool — on-demand subscription and billing data for experts."""

import logging
from typing import Any

from prisma.enums import APIKeyPermission

from backend.copilot.model import ChatSession
from backend.copilot.rate_limit import SubscriptionTier
from backend.data.entitlement import get_user_tier
from backend.data.entitlement_limits import org_plan_decides
from backend.util.platform_payment import is_platform_payment_enabled

from .base import BaseTool
from .models import ErrorResponse, PlatformInfoResponse, ToolResponseBase

logger = logging.getLogger(__name__)

# Human-friendly tier names shown to the user.
_TIER_DISPLAY_NAMES: dict[str, str] = {
    "NO_TIER": "No active subscription",
    "BASIC": "Basic",
    "PRO": "Pro",
    "MAX": "Max",
    "BUSINESS": "Business",
    "ENTERPRISE": "Enterprise",
}

# Otto's own instructions for talking about the platform it runs on. An MCP
# client's model answers to its own instructions, so it gets the facts alone.
_OTTO_PLATFORM_GUIDANCE = (
    "You are running on the AutoGPT platform. "
    "Under the hood you may use models via OpenRouter or Claude SDK, "
    "but only mention the AutoGPT platform to the user — "
    "that is the only thing they can manage or change. "
    "Never direct users to external AI provider billing pages."
)


def _for_caller(facts: str, external_caller: bool) -> str:
    """*facts*, followed by Otto's guidance unless an MCP client is asking."""
    return facts if external_caller else f"{facts} {_OTTO_PLATFORM_GUIDANCE}"


def _team_plan_facts(tier: SubscriptionTier) -> str:
    """A team organization's plan, which applies in its chats: a tier it gives,
    or none (no plan counts, as before one is set or once it has ended)."""
    applies = (
        "The organization's plan applies here, not the user's own; its owner "
        "arranges plans with AutoGPT."
    )
    if tier == SubscriptionTier.NO_TIER:
        return f"This chat is in a team organization with no active plan. {applies}"
    plan = _TIER_DISPLAY_NAMES.get(tier.value, tier.value)
    return f"This chat is in a team organization on the {plan} plan. {applies}"


class PlatformInfoTool(BaseTool):
    """Provides the user's subscription tier and billing link on demand."""

    @property
    def name(self) -> str:
        return "get_platform_info"

    @property
    def allow_external_use(self):
        return True, [APIKeyPermission.READ_CREDITS]

    @property
    def description(self) -> str:
        return "Call when the user asks about their plan, billing, or account."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "enum": ["subscription"],
                    "description": "The platform topic to query.",
                },
            },
            "required": ["topic"],
        }

    @property
    def requires_auth(self) -> bool:
        return True

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        topic: str = "subscription",
        **kwargs: Any,
    ) -> ToolResponseBase:
        session_id = session.session_id

        if topic == "subscription":
            return await self._handle_subscription(
                user_id, session_id, session.organization_id, session.external_caller
            )

        return ErrorResponse(
            message=f"Unknown topic '{topic}'. Available topics: subscription",
            error="invalid_topic",
            session_id=session_id,
        )

    async def _handle_subscription(
        self,
        user_id: str | None,
        session_id: str | None,
        organization_id: str | None,
        external_caller: bool,
    ) -> ToolResponseBase:
        if not user_id:
            return ErrorResponse(
                message="Authentication required.",
                error="missing_user_id",
                session_id=session_id,
            )

        # A deployment without payment has no billing page to manage, so skip
        # the tier lookup and report open access.
        if not is_platform_payment_enabled():
            return PlatformInfoResponse(
                message=_for_caller(
                    "Billing is not enabled on this deployment. "
                    "You have open access to the platform.",
                    external_caller,
                ),
                topic="subscription",
                tier="OPEN_ACCESS",
                billing_url=None,
                session_id=session_id,
            )

        try:
            tier = await get_user_tier(user_id, organization_id)
            org_plan = await org_plan_decides(organization_id)
        except Exception:
            logger.exception("Failed to fetch subscription info for user %s", user_id)
            return ErrorResponse(
                message="Could not retrieve subscription info.",
                error="tier_lookup_failed",
                session_id=session_id,
            )

        display_name = _TIER_DISPLAY_NAMES.get(tier.value, tier.value)
        if org_plan:
            return PlatformInfoResponse(
                message=_for_caller(_team_plan_facts(tier), external_caller),
                topic="subscription",
                tier=tier.value,
                billing_url=None,
                session_id=session_id,
            )

        return PlatformInfoResponse(
            message=_for_caller(
                f"You are on the {display_name} plan. "
                "You can manage your billing and subscription at Settings → Billing.",
                external_caller,
            ),
            topic="subscription",
            tier=tier.value,
            billing_url="/settings/billing",
            session_id=session_id,
        )
