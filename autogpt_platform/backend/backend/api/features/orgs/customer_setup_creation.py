"""A customer's waiting setup as they create an organization, or convert their
personal one: whether it is for the one they create, and putting it there in
the same transaction."""

from prisma import Prisma
from prisma.models import Organization, OrgCustomerSetup

from backend.data.org_customer_setup import (
    apply_setup,
    claim_setup,
    claimed_setup,
    is_held_back,
    lock_setup,
    same_name,
)

from .customer_setup_destination import Destination, owned_team_orgs, place_of


async def fill_new_org(tx: Prisma, org_id: str, user_id: str) -> bool:
    """Put the setup waiting for *user_id* on the team organization *tx* just
    made for them, when that is where it goes. It is decided as if *org_id*
    weren't there yet: False when none waits, when it goes on another, or when
    an admin has to say where."""
    setup = await lock_setup(tx, user_id)
    if setup is None or is_held_back(setup):
        return False
    owned = await owned_team_orgs(user_id, client=tx)
    others = [org for org in owned if org.id != org_id]
    place = place_of(others, Destination.of(setup))
    if place.kind == "on_a_new_one":
        org = await Organization.prisma(tx).find_unique_or_raise(where={"id": org_id})
        if not same_name(org.name, setup.organizationName or ""):
            return False
    elif place.kind != "on_the_one_they_create":
        return False
    await claim_setup(tx, setup, user_id)
    await apply_setup(tx, setup, org_id, user_id, created=True)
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
