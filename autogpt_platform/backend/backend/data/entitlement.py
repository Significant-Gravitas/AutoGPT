"""Whether someone may use paid features, and at which tier: the one check.

Every route, background job and Otto tool asks here, passing the
organization the work runs in:

- **A personal organization, or no organization known**: the user's own plan
  (``subscriptionTier``, trials included), exactly as
  ``backend.copilot.rate_limit`` decides it. With the installation setting
  ``ENABLE_PLATFORM_PAYMENT`` off, nobody is paywalled.
- **A team organization**: the organization's plan (``backend.data.org_plan``)
  and an active membership. The person's own plan doesn't count there, so an
  owner with personal Pro is paywalled in their team organization until it has
  a plan, and the refusal asks for the organization's plan, never for a
  personal upgrade. With payments off, members aren't paywalled either.
- **A team organization whose plan has ended** (past its end date and grace
  days) is read-only: the refusal says so (``org_plan_ended``), and work that
  needs no plan of its own, such as a chat on the person's own AI connection,
  asks :func:`org_plan_has_ended` instead. Nothing is removed, and everything
  works again once an admin extends or replaces the plan.

Otto's usage limits and workspace storage follow the tier decided here, per
person: each seat gets the whole tier's limits (``entitlement_limits.py``).
Lookup errors propagate: HTTP gates answer 503 with ``Retry-After`` and
background work retries. ``entitlement_architecture_test.py`` refuses calls to
the per-user checks from anywhere else.
"""

import logging
from typing import Literal

import fastapi
from autogpt_libs.auth.dependencies import (
    NOT_AN_ACTIVE_MEMBER_DETAIL,
    ORGANIZATION_DELETED_DETAIL,
    get_request_context,
)
from autogpt_libs.auth.models import RequestContext
from pydantic import BaseModel

from backend.copilot import rate_limit
from backend.copilot.rate_limit import SubscriptionTier
from backend.data.db_accessors import org_plan_db
from backend.data.org_plan import OrgPlanSnapshot, get_org_plan_snapshot
from backend.util.exceptions import OrgAccessRefusedError, UserPaywalledError
from backend.util.platform_payment import is_platform_payment_enabled

logger = logging.getLogger(__name__)

PaywallReason = Literal[
    "no_plan",
    "org_plan_required",
    "org_plan_ended",
    "not_member",
    "org_inactive",
    "org_archived",
]

_REFUSALS: dict[PaywallReason, str] = {
    "no_plan": "A subscription is required to {action}. Upgrade to continue.",
    "org_plan_required": (
        "This organization needs an active plan to {action}. Ask its owner to "
        "contact AutoGPT about a team plan."
    ),
    "org_plan_ended": (
        "This organization's plan has ended, so you can't {action} until it's "
        "renewed. Its workflows and chats stay open to read. {renewal}"
    ),
    # The request context's own words, so the web app opens the person's
    # personal organization, as it does when the request context refuses.
    "not_member": NOT_AN_ACTIVE_MEMBER_DETAIL,
    "org_inactive": ORGANIZATION_DELETED_DETAIL,
    # An archived organization stays open to read, and the web app shows these
    # exact words (`lost-organization.ts`) rather than leaving it.
    "org_archived": "This organization is archived, so nothing new can start in it.",
}
# The refusals for work in an organization other than the one on screen, as a
# route acting on something found by id gives them: "this organization" would
# point at the open one, so they name the one checked.
_REFUSALS_ELSEWHERE: dict[PaywallReason, str] = {
    "no_plan": (
        "This is in your personal organization, where a subscription is required "
        "to {action}. Upgrade to continue."
    ),
    "org_plan_required": (
        "{org} needs an active plan to {action}. Ask its owner to contact AutoGPT "
        "about a team plan."
    ),
    "org_plan_ended": (
        "{org}'s plan has ended, so you can't {action} until it's renewed. Its "
        "workflows and chats stay open to read. {renewal}"
    ),
    # In the request context's words, these two tell the web app it has lost
    # the organization it has open, which it then leaves; about another one
    # they have words of their own, so it stays where it is.
    "not_member": (
        "This is in {org}, where you're not an active member, so you can't {action}."
    ),
    "org_inactive": "This is in {org}, which has been deleted, so you can't {action}.",
}
# What those say for an organization whose name can't be read. Never the
# usual words, whose "this organization" points at the one open.
_ANOTHER_ORGANIZATION = "another organization"
# Whom an ended plan's refusal sends its reader to. Those who can renew it
# (its owners, admins and billing managers, whom the banner offers Renew)
# contact AutoGPT. Everyone else asks its owner, who is named, by display
# name only, just to an active member reading it in the app, as the banner
# names them; anyone else, and every other surface, reads "its owner". A
# reader whose role can't be read gets words that fit both.
_RENEW_IT_YOURSELF = "Contact AutoGPT to renew it."
_ASK_ITS_OWNER = "Ask its owner to renew it."
_RENEWER_UNKNOWN = "Contact AutoGPT, or ask its owner, to renew it."


class Entitlement(BaseModel):
    user_id: str
    org_id: str | None
    # Whose plan decides: the user's own, or the team organization's.
    scope: Literal["personal", "organization"]
    tier: SubscriptionTier
    paywall: PaywallReason | None = None

    @property
    def paywalled(self) -> bool:
        return self.paywall is not None


def paywall_message(
    reason: PaywallReason,
    action: str = "use this feature",
    *,
    renewal: str = _RENEWER_UNKNOWN,
) -> str:
    """What a refused person reads, in the 402 or the background refusal.
    *renewal* ends an ended plan's refusal by whom to ask, which
    :func:`refusal_message` works out for the reader."""
    return _REFUSALS[reason].format(action=action, renewal=renewal)


async def refusal_message(
    user_id: str,
    org_id: str | None,
    reason: PaywallReason,
    action: str = "use this feature",
    *,
    name_the_owner: bool = False,
    on_screen: str | None = None,
) -> str:
    """What *user_id* reads when refused for work in *org_id*: an ended plan's
    refusal sends them to AutoGPT or to the organization's owner, by whether
    they can renew it themselves.

    *name_the_owner* marks a surface of the app's own, a chat or a route
    behind its paywall, where an active member who can't renew the plan is
    told the owner's display name. Everywhere else, the External API, MCP
    tools and background work, the refusal names nobody.

    *on_screen* is the organization the request names, the workspace the
    person has open. When the work is in another one, the refusal says which
    (:data:`_REFUSALS_ELSEWHERE`); unknown, or the same, it reads as ever."""
    renewal = _RENEWER_UNKNOWN
    if reason == "org_plan_ended" and org_id:
        renewal = await _whom_to_ask(user_id, org_id, name_the_owner=name_the_owner)
    elsewhere = await _refusal_elsewhere(org_id, reason, on_screen)
    if elsewhere is not None:
        template, org_name = elsewhere
        return template.format(org=org_name, action=action, renewal=renewal)
    return paywall_message(reason, action, renewal=renewal)


async def _refusal_elsewhere(
    org_id: str | None, reason: PaywallReason, on_screen: str | None
) -> tuple[str, str] | None:
    """The refusal's words, and the organization's name they carry, for work
    in *org_id* while *on_screen* is open; None, keeping the usual words, when
    that is the same place (either's personal organization counts as the
    person's own), when what is open isn't known, or for an archived
    organization's refusal, which the web app shows as it is. An organization
    whose name can't be read is "another organization": the usual words would
    point at the one open, and a not-a-member or deleted refusal in them would
    make the web app leave it."""
    if on_screen is None or org_id == on_screen or reason not in _REFUSALS_ELSEWHERE:
        return None
    template = _REFUSALS_ELSEWHERE[reason]
    if reason == "no_plan":
        # A personal organization's refusal, out of place only on a team
        # organization's screen. Its words name no organization, so the name
        # it carries is empty.
        try:
            on_a_team = await team_org_snapshot(on_screen) is not None
        except Exception as exc:
            logger.warning(f"Could not read whether org {on_screen} is a team's: {exc}")
            return None
        return (template, "") if on_a_team else None
    name: str | None = None
    if org_id is not None:
        try:
            name = await org_plan_db().query_org_name(org_id)
        except Exception as exc:
            logger.warning(f"Could not read the name of org {org_id}: {exc}")
    if name:
        return template, name
    if template.startswith("{org}"):
        return template, _ANOTHER_ORGANIZATION.capitalize()
    return template, _ANOTHER_ORGANIZATION


async def _whom_to_ask(user_id: str, org_id: str, *, name_the_owner: bool) -> str:
    """The ended plan's last words for *user_id*. The refusal stands whatever
    these reads find: a role that can't be read gets words that fit both, and
    an owner that can't be read is "its owner"."""
    try:
        members = org_plan_db()
        role = await members.query_renewal_role(org_id, user_id)
    except Exception as exc:
        logger.warning(f"Could not read who may renew the plan of org {org_id}: {exc}")
        return _RENEWER_UNKNOWN
    if role == "renewer":
        return _RENEW_IT_YOURSELF
    if role != "member" or not name_the_owner:
        return _ASK_ITS_OWNER
    try:
        owner_name = await members.query_owner_display_name(org_id)
    except Exception as exc:
        logger.warning(f"Could not read the owner of org {org_id}: {exc}")
        return _ASK_ITS_OWNER
    if not owner_name:
        return _ASK_ITS_OWNER
    return f"Ask {owner_name} to renew it."


async def get_entitlement(user_id: str, org_id: str | None = None) -> Entitlement:
    """Who decides, whether *user_id* is refused, and the tier they get."""
    team = await team_org_snapshot(org_id)
    if team is None:
        return Entitlement(
            user_id=user_id,
            org_id=org_id,
            scope="personal",
            paywall="no_plan" if await rate_limit.is_user_paywalled(user_id) else None,
            tier=await rate_limit.get_user_tier(user_id),
        )
    reason = await _org_paywall_reason(user_id, team)
    return Entitlement(
        user_id=user_id,
        org_id=org_id,
        scope="organization",
        tier=_plan_tier(team) if reason is None else SubscriptionTier.NO_TIER,
        paywall=reason,
    )


async def paywall_reason(
    user_id: str, org_id: str | None = None
) -> PaywallReason | None:
    """Why *user_id* is refused paid features in *org_id*, or None."""
    team = await team_org_snapshot(org_id)
    if team is None:
        return "no_plan" if await rate_limit.is_user_paywalled(user_id) else None
    return await _org_paywall_reason(user_id, team)


async def is_user_paywalled(user_id: str, org_id: str | None = None) -> bool:
    """Whether *user_id* is refused paid features for work in *org_id*."""
    return await paywall_reason(user_id, org_id) is not None


async def get_user_tier(user_id: str, org_id: str | None = None) -> SubscriptionTier:
    """The tier *user_id* works under in *org_id*: their own plan's in a
    personal organization, the plan's in a team organization."""
    team = await team_org_snapshot(org_id)
    if team is None:
        return await rate_limit.get_user_tier(user_id)
    if await _org_paywall_reason(user_id, team) is not None:
        return SubscriptionTier.NO_TIER
    return _plan_tier(team)


async def covering_org_to_open(user_id: str, personal_org_id: str) -> str | None:
    """Where a device with no workspace saved opens *user_id* instead of their
    personal organization: the organization whose plan covers them
    (:func:`covering_org_id`), when the personal one would refuse them, as it
    does someone with no plan of their own while payments are on. Someone
    their own plan lets in there opens there, as before."""
    if await paywall_reason(user_id, personal_org_id) is None:
        return None
    return await covering_org_id(user_id)


async def covering_org_id(user_id: str) -> str | None:
    """The team organization whose plan covers *user_id*, or None. Cover is
    an active membership of a live team organization whose plan counts, so
    they may work there without a plan of their own. Payments being off
    doesn't count as cover, and cover changes nothing elsewhere: their
    personal organization still goes by their own plan. Of several, the one
    they joined most recently: the company they work in now."""
    for org_id in await org_plan_db().query_member_org_ids(user_id):
        team = await team_org_snapshot(org_id)
        if team is None or team.counting_plan() is None:
            continue
        if await _org_paywall_reason(user_id, team) is None:
            return org_id
    return None


async def require_entitlement(
    user_id: str, org_id: str | None = None, *, action: str = "use this feature"
) -> None:
    """Background gate: raise ``UserPaywalledError`` when refused. Lookup
    errors propagate, so the caller's retry decides. Its refusal can reach
    any surface that starts work, so it names nobody."""
    reason = await paywall_reason(user_id, org_id)
    if reason is not None:
        raise _refusal(
            await refusal_message(user_id, org_id, reason, action), reason, org_id
        )


async def enforce_entitlement(
    user_id: str,
    org_id: str | None = None,
    *,
    action: str = "use this feature",
    name_the_owner: bool = False,
    on_screen: str | None = None,
    only_reads: bool = False,
    only_for_an_organization: bool = False,
) -> None:
    """HTTP gate: 402 when refused, 503 with ``Retry-After`` when the plan
    can't be read. *name_the_owner* and *on_screen* as in
    :func:`refusal_message`: a route acting on something it found by id
    checks the organization that is in (the one the work is handed), and
    passes the request's as *on_screen*. *only_reads*: a member of an
    organization its ended plan made read-only is let through.
    *only_for_an_organization*: someone without a plan of their own is let
    through where that one would decide."""
    try:
        reason = await paywall_reason(user_id, org_id)
    except Exception as exc:
        logger.warning(
            f"Entitlement lookup failed for user {user_id[:8]} in org {org_id}: {exc}"
        )
        raise fastapi.HTTPException(
            status_code=503,
            detail="Subscription state temporarily unavailable, retry shortly.",
            headers={"Retry-After": "30"},
        ) from exc
    if only_reads and reason == "org_plan_ended":
        return
    if only_for_an_organization and reason == "no_plan":
        return
    if reason is not None:
        raise _refusal(
            await refusal_message(
                user_id,
                org_id,
                reason,
                action,
                name_the_owner=name_the_owner,
                on_screen=on_screen,
            ),
            reason,
            org_id,
        )


def _refusal(
    message: str, reason: PaywallReason, org_id: str | None
) -> UserPaywalledError:
    """The refusal for *reason*: one that says the person may not act in the
    organization at all (not a member, or it is deleted or archived) is an
    :class:`OrgAccessRefusedError`, which routes answer 403; a plan refusal is
    answered 402."""
    if reason in ("not_member", "org_inactive", "org_archived"):
        return OrgAccessRefusedError(message, reason=reason, org_id=org_id)
    return UserPaywalledError(message, reason=reason, org_id=org_id)


async def org_plan_has_ended(org_id: str | None) -> bool:
    """Whether *org_id* is a team organization made read-only by the end of
    its plan (:meth:`OrgPlanSnapshot.ended_plan`), with payments on.

    Unlike :func:`paywall_reason` it never reads a person's own plan, so work
    that needs no plan of its own but still runs in the organization (a chat
    on the person's own AI connection, a schedule firing) can ask it. With
    payments off it reads nothing, as the scheduler and the turn queue ask
    it for every run. Lookup errors propagate.
    """
    if not org_id or not is_platform_payment_enabled():
        return False
    snapshot = await get_org_plan_snapshot(org_id)
    return snapshot.ended_plan() is not None


async def refuse_if_org_plan_ended(
    user_id: str,
    org_id: str | None,
    *,
    action: str = "use this feature",
    name_the_owner: bool = False,
    on_screen: str | None = None,
) -> None:
    """HTTP gate for work that needs no plan of its own: refused with the
    plan-ended message while the organization is read-only. Unlike
    :func:`enforce_entitlement`, which answers 503, a lookup that fails lets
    the work through: it needs no plan, and an outage must not lock an
    organization out of it. *name_the_owner* and *on_screen* as in
    :func:`refusal_message`, which names the owner only to an active member of
    the organization."""
    try:
        ended = await org_plan_has_ended(org_id)
    except Exception as exc:
        logger.warning(f"Could not read whether the plan of org {org_id} ended: {exc}")
        return
    if ended:
        raise UserPaywalledError(
            await refusal_message(
                user_id,
                org_id,
                "org_plan_ended",
                action,
                name_the_owner=name_the_owner,
                on_screen=on_screen,
            ),
            reason="org_plan_ended",
            org_id=org_id,
        )


async def enforce_payment_paywall(
    ctx: RequestContext = fastapi.Security(get_request_context),
) -> None:
    """Route dependency: ``dependencies=[Depends(enforce_payment_paywall)]``.

    Reads the verified request context, so the organization the request acts
    in decides: right for a route that makes something there. Routes
    authenticated another way (API keys, the chat routes whose model route
    decides) call :func:`enforce_entitlement` with the organization they act
    in, and so does a route that acts on a chat, expert, schedule or webhook
    it found by id, with that one's organization once it has found it
    (``entitlement_architecture_test.py`` holds them to it). These are the
    app's own routes, so an ended plan's refusal may name the owner
    (:func:`refusal_message`).
    """
    await enforce_entitlement(ctx.user_id, ctx.org_id, name_the_owner=True)


async def enforce_payment_paywall_to_read(
    ctx: RequestContext = fastapi.Security(get_request_context),
) -> None:
    """As :func:`enforce_payment_paywall`, for a route that takes work on our
    side but only shows what is there already: it stays open in an organization
    that its ended plan made read-only."""
    await enforce_entitlement(
        ctx.user_id, ctx.org_id, name_the_owner=True, only_reads=True
    )


async def enforce_organization_paywall(
    ctx: RequestContext = fastapi.Security(get_request_context),
) -> None:
    """As :func:`enforce_payment_paywall`, for a route that someone without a
    plan of their own may use in their personal organization: only a team
    organization's plan, missing or ended, refuses it."""
    await enforce_entitlement(
        ctx.user_id, ctx.org_id, name_the_owner=True, only_for_an_organization=True
    )


async def team_org_snapshot(org_id: str | None) -> OrgPlanSnapshot | None:
    """The organization's snapshot when its plan decides, else None (no
    organization, or a personal one)."""
    if not org_id:
        return None
    snapshot = await get_org_plan_snapshot(org_id)
    if snapshot.exists and snapshot.is_personal:
        return None
    return snapshot


async def org_whose_plan_decides(org_id: str | None) -> OrgPlanSnapshot | None:
    """The team organization whose plan decides a feature for work in *org_id*,
    else None: the person's own plan does. That is so in a personal
    organization, and, with payments off, in a live team organization no plan
    counts for: nobody sells it one there."""
    team = await team_org_snapshot(org_id)
    if team is None:
        return None
    if team.is_live and team.counting_plan() is None:
        return team if is_platform_payment_enabled() else None
    return team


async def works_in_org(user_id: str, org_id: str) -> bool:
    """Whether *user_id* may work in *org_id*: a live organization, their
    personal one or a team one, they are an active member of."""
    snapshot = await get_org_plan_snapshot(org_id)
    if not snapshot.exists or not snapshot.is_live:
        return False
    return await org_plan_db().query_active_membership(org_id, user_id)


async def team_org_snapshot_for(
    user_id: str, org_id: str | None
) -> OrgPlanSnapshot | None:
    """*org_id*'s snapshot when *user_id* works there under its plan: a live
    team organization they are an active member of. None otherwise: no
    organization, a personal one, or one they can't work in (an unknown id,
    one deleted or archived, or one they aren't an active member of)."""
    team = await team_org_snapshot(org_id)
    if team is None or not team.is_live:
        return None
    if not await org_plan_db().query_active_membership(team.org_id, user_id):
        return None
    return team


async def _org_paywall_reason(
    user_id: str, team: OrgPlanSnapshot
) -> PaywallReason | None:
    # An organization with no row reads as deleted: its refusal, the same
    # words, sends the web app to the person's own organization.
    if not team.exists or team.is_deleted:
        return "org_inactive"
    if not team.is_live:
        return "org_archived"
    if not await org_plan_db().query_active_membership(team.org_id, user_id):
        return "not_member"
    if team.counting_plan() is not None:
        return None
    if not is_platform_payment_enabled():
        return None
    if team.ended_plan() is not None:
        return "org_plan_ended"
    return "org_plan_required"


def _plan_tier(team: OrgPlanSnapshot) -> SubscriptionTier:
    """The plan's tier, or NO_TIER (BASIC limits with payments off)."""
    plan = team.counting_plan()
    return plan.tier if plan is not None else SubscriptionTier.NO_TIER
