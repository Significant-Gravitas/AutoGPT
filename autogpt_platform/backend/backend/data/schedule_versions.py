"""Which version of its workflow a schedule runs.

A schedule keeps the version it was made on. Where its maker may run the workflow
only because it was shared with the schedule's team, the share decides instead: the
schedule runs what the team has now. That is asked each time it starts and each time it
is shown, and never written to the schedule, so nobody who changes a share changes
somebody else's schedule, and a share put back as it was brings the schedule back with
it.
"""

import asyncio

from prisma.enums import GrantCapability
from prisma.models import AgentGraphGrant
from pydantic import BaseModel, ConfigDict

from backend.data.grants import resolve_graph_grants, versions_opened
from backend.data.graph import rights_without_a_share

# How long a start, an edit or a list waits for the answer before it goes on with the
# version the schedule holds. An answer takes a few milliseconds.
ASK_TIMEOUT_SECONDS = 5.0
# Schedules of one list looked at together, each with several queries: a long list
# mustn't take every connection there is.
_AT_A_TIME = 4


class ScheduledWorkflow(BaseModel):
    """What a schedule names, and whose it is."""

    model_config = ConfigDict(frozen=True)

    user_id: str
    graph_id: str
    graph_version: int
    organization_id: str | None = None
    team_id: str | None = None


async def versions_to_run(workflows: list[ScheduledWorkflow]) -> list[int]:
    """For each of *workflows*, in order, the version its schedule runs now: its own,
    unless a share with its team is all that lets its maker run it. Also its own where
    no share opens it any more; the run's own check refuses that one."""
    shared = await _shared_to_run(workflows)
    asked = [each for each in dict.fromkeys(workflows) if _place(each) in shared]
    slots = asyncio.Semaphore(_AT_A_TIME)

    async def in_turn(workflow: ScheduledWorkflow) -> int:
        async with slots:
            return await _version_shared(workflow)

    found = dict(zip(asked, await asyncio.gather(*map(in_turn, asked))))
    return [found.get(each, each.graph_version) for each in workflows]


def _place(workflow: ScheduledWorkflow) -> tuple[str, str | None]:
    return workflow.graph_id, workflow.organization_id


async def _shared_to_run(
    workflows: list[ScheduledWorkflow],
) -> set[tuple[str, str | None]]:
    """The workflows among them that any team may run by a share, each with its
    organization. One query for all: most schedules have none."""
    if not workflows:
        return set()
    grants = await AgentGraphGrant.prisma().find_many(
        where={
            "agentGraphId": {"in": sorted({each.graph_id for each in workflows})},
            "capability": GrantCapability.EXECUTE,
        }
    )
    return {(grant.agentGraphId, grant.organizationId) for grant in grants}


async def _version_shared(workflow: ScheduledWorkflow) -> int:
    kept = workflow.graph_version
    rights = await rights_without_a_share(
        workflow.user_id,
        workflow.graph_id,
        kept,
        organization_id=workflow.organization_id,
        team_id_restriction=workflow.team_id,
    )
    if rights.may_run:
        return kept
    grants = await resolve_graph_grants(
        workflow.user_id,
        workflow.graph_id,
        capability=GrantCapability.EXECUTE,
        organization_id=workflow.organization_id,
        team_id_restriction=workflow.team_id,
    )
    by_grant = await versions_opened(grants)
    opened = [by_grant[grant.id].version for grant in grants if grant.id in by_grant]
    # Without a team, the schedule may run by any of its maker's teams' shares: then
    # the one that gets every change comes first, and after it the newest version.
    return kept if kept in opened or not opened else opened[0]
