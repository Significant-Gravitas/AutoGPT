"""A customer's waiting setup as they create an organization, or convert their
personal one: whether it is for the one they create, and putting it there in
the same transaction."""

from prisma import Prisma
from prisma.models import OrgCustomerSetup

from backend.data.org_customer_setup import (
    apply_setup,
    claim_setup,
    claimed_setup,
    is_held_back,
    lock_setup,
    same_name,
)
from backend.data.org_plan_admin import lock_org_plan
from backend.util.exceptions import CodedError, ConflictError

from .customer_setup_destination import Destination, owned_team_orgs, place_of
from .model import TeamPlanRefusalCode, WaitingPlanTerms

TEAM_PLAN_CHANGED = (
    "The terms of your team plan changed since you opened this page, so nothing was "
    "created. Reload the page to see them."
)


class TeamPlanConflictError(CodedError, ConflictError):
    def __init__(self, message: str, code: TeamPlanRefusalCode) -> None:
        super().__init__(message, code)


async def fill_new_org(
    tx: Prisma,
    org_id: str,
    user_id: str,
    *,
    keeps_its_text: bool = False,
    shown_version: str | None = None,
) -> bool:
    """Put the setup waiting for *user_id* on the team organization *tx* just
    made for them, when that is where it goes. It is decided as if *org_id*
    weren't there yet: False when none waits, when it goes on another, or when
    an admin has to say where. A personal organization can't be given a plan,
    but one that has one all the same is left as it is. With *keeps_its_text*,
    its creator was asked what the company does and that stands, also when they
    left it empty. With *shown_version*, of the terms they were shown
    (`WaitingPlanTerms`), it only starts on those.

    Raises:
        TeamPlanConflictError: Its terms are others by now.
    """
    setup = await lock_setup(tx, user_id)
    if setup is None or is_held_back(setup):
        return False
    await lock_org_plan(tx, org_id)
    owned = {org.id: org for org in await owned_team_orgs(user_id, client=tx)}
    created = owned.pop(org_id, None)
    if created is None or not created.takes_a_setup:
        return False
    place = place_of(list(owned.values()), Destination.of(setup))
    if place.kind == "on_a_new_one":
        if not same_name(created.name, setup.organizationName or ""):
            return False
    elif place.kind != "on_the_one_they_create":
        return False
    if shown_version not in (None, WaitingPlanTerms.of(setup).version):
        raise TeamPlanConflictError(TEAM_PLAN_CHANGED, "team_plan_changed")
    await claim_setup(tx, setup, user_id)
    await apply_setup(
        tx, setup, org_id, user_id, created=True, with_about=not keeps_its_text
    )
    return True


async def setup_awaiting_creation(user_id: str) -> OrgCustomerSetup | None:
    """The setup *user_id* claimed that starts with the organization they create
    next, of the name it gives, if any (:func:`fill_new_org`)."""
    setup = await claimed_setup(user_id)
    if setup is None or is_held_back(setup):
        return None
    place = place_of(await owned_team_orgs(user_id), Destination.of(setup))
    creates = place.kind in ("on_a_new_one", "on_the_one_they_create")
    return setup if creates else None
