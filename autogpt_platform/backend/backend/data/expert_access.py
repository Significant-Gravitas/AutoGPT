"""Who may reach a hired expert: the one rule, in the forms its callers need.

`expert_access` answers for a row already read, and `owner_access_where` is the
same answer as a filter, for a query that must not read or write a row its
caller can't reach. `backend/util/architecture_expert_access_test.py` fails on a
query elsewhere that names an expert's owner.

Whether the expert is archived is its state, not access, so each query says
that for itself. So is whether the person still belongs to the organization it
works in (`tenancy.has_live_resource_access`), which takes reads of its own.
"""

from enum import Enum

from prisma.enums import ResourceVisibility
from prisma.models import Expert
from prisma.types import ExpertWhereInput


class ExpertAccess(str, Enum):
    """What a person is to a hired expert. Only OWNER is given today: no team
    owns an expert yet."""

    OWNER = "owner"
    TEAM_ADMIN = "team_admin"
    TEAM_MEMBER = "team_member"
    VIEW = "view"


def expert_access(user_id: str, expert: Expert) -> ExpertAccess | None:
    """What *user_id* is to *expert*, or None when they may not reach it: it is
    someone else's, a roster template, or shared in a way nothing here allows
    yet."""
    if (
        expert.ownerUserId == user_id
        and not expert.isTemplate
        and expert.visibility == ResourceVisibility.PRIVATE
    ):
        return ExpertAccess.OWNER
    return None


def owner_access_where(user_id: str) -> ExpertWhereInput:
    """The experts `expert_access` answers OWNER for. A query for anyone wider
    needs a filter of its own, so widening one never widens the rest."""
    return {**owned_rows_where(user_id), **_PRIVATE_HIRES}


def owned_rows_where(user_id: str) -> ExpertWhereInput:
    """Every row with *user_id* as its owner, whatever its visibility.

    Not access: for the queries that also have to find a row its owner can't
    reach at the moment (whether it still exists, how many they hold, what is
    left to clean up), and for those that have never asked its visibility."""
    return {"ownerUserId": user_id}


OWNED_ROWS_SQL = '"ownerUserId" = $1'
"""`owned_rows_where` in raw SQL, the person being the query's first parameter."""

_PRIVATE_HIRES: ExpertWhereInput = {
    "isTemplate": False,
    "visibility": ResourceVisibility.PRIVATE,
}
