"""Who may read a run.

Placement (``tenancy.visibility_filter``) decides who sees a workflow or a
library entry: the members of its team, or everyone in the organization when it
sits at the organization's home. A run is narrower: it is private to whoever
started it. A ``PRIVATE`` run (the default) is read only by its own user,
however widely the workflow it ran is shared. A run marked ``TEAM`` or ``ORG``
is read by everyone its placement lets see it.

The organization's owners and admins get no exception. Admin views and spend
totals keep their own reads.
"""

from prisma.enums import ResourceVisibility
from prisma.types import AgentGraphExecutionWhereInput

# Both mean shared. Who a shared run reaches comes from its placement, not from
# which of the two it carries: a run in a team reaches that team's members even
# marked ORG, and one at the organization's home reaches every member even
# marked TEAM. Code that shares a run sets its teamId and visibility together.
SHARED_RUN_VISIBILITIES = [ResourceVisibility.TEAM, ResourceVisibility.ORG]


def run_access_filters(
    user_id: str, placement: AgentGraphExecutionWhereInput
) -> list[AgentGraphExecutionWhereInput]:
    """The clauses to AND for the runs *user_id* may read, of those
    *placement* (``tenancy.visibility_filter``) shows them: their own and the
    shared ones (``run_reader_filter``), but of an expert's runs only their own.

    Expert runs stay owner-only even when shared. Future shared expert
    visibility must add an explicit access policy here before it is exposed.
    """
    return [
        placement,
        run_reader_filter(user_id),
        {"OR": [{"expertId": None}, {"userId": user_id}]},
    ]


def run_reader_filter(user_id: str) -> AgentGraphExecutionWhereInput:
    """Of the runs placement shows *user_id*, the ones they may read: their
    own, and those shared with their team or organization."""
    return {
        "OR": [
            {"userId": user_id},
            *({"visibility": shared} for shared in SHARED_RUN_VISIBILITIES),
        ]
    }
