"""The workflows installed on an expert a team owns.

Each names a library entry the team owns, never a member's own, so it stays
when whoever added it leaves. Running and scheduling them as the team comes
later: until then an install only records what the expert has.
"""

import prisma.models

from backend.api.features.experts.team_expert_writes import (
    TeamExpertChange,
    changing_team_experts,
)
from backend.api.features.library import shared_entries
from backend.api.features.library._add_to_library import (
    resolve_store_version_for_library,
)
from backend.data.tenancy import lock_agent_graph_shared
from backend.util.exceptions import NotFoundError


async def add_marketplace_workflow(
    user_id: str,
    organization_id: str,
    team_id: str,
    expert_id: str,
    store_listing_version_id: str,
    *,
    schedule_cron: str | None = None,
) -> None:
    """Install a marketplace workflow on the team's expert, with the roster's
    cadence for it, if any, kept but not scheduled. One it already has stays
    as it is.

    Raises:
        NotFoundError: no such team, expert or installable listing.
        NotAuthorizedError: *user_id* may not manage the team's experts.
    """
    async with changing_team_experts(user_id, organization_id, team_id) as change:
        await change.lock_team()
        await change.expert(expert_id)
        listing = await resolve_store_version_for_library(
            store_listing_version_id, admin=False, tx=change.tx
        )
        await lock_agent_graph_shared(change.tx, listing.agentGraphId)
        entry = await shared_entries.keep_listing_for_team(
            change.tx, listing, organization_id=organization_id, team_id=team_id
        )
        await _install(
            change,
            expert_id,
            entry,
            store_listing_version_id=store_listing_version_id,
            schedule_cron=schedule_cron,
        )


async def add_team_workflow(
    user_id: str,
    organization_id: str,
    team_id: str,
    expert_id: str,
    library_agent_id: str,
) -> None:
    """Install one of the team's own workflows on its expert, by its library
    entry. A member's own workflow is not found: it would go with them.

    Raises:
        NotFoundError: no such team or expert, or no such workflow the team
            owns.
        NotAuthorizedError: *user_id* may not manage the team's experts.
    """
    async with changing_team_experts(user_id, organization_id, team_id) as change:
        await change.lock_team()
        await change.expert(expert_id)
        entry = await shared_entries.team_entry(
            change.tx, library_agent_id, organization_id, team_id
        )
        if entry is None:
            raise NotFoundError(
                "Workflow not found. Only a workflow the team owns can be added."
            )
        await lock_agent_graph_shared(change.tx, entry.agentGraphId)
        await _install(change, expert_id, entry)


async def remove_workflow(
    user_id: str,
    organization_id: str,
    team_id: str,
    expert_id: str,
    workflow_id: str,
) -> None:
    """Take a workflow off the team's expert. The team keeps its library
    entry, which another of its experts may have too.

    Raises:
        NotFoundError: no such team, expert or workflow on it.
        NotAuthorizedError: *user_id* may not manage the team's experts.
    """
    async with changing_team_experts(user_id, organization_id, team_id) as change:
        await change.expert(expert_id)
        removed = await change.tx.expertworkflow.delete_many(
            where={"id": workflow_id, "expertId": expert_id}
        )
        if removed == 0:
            raise NotFoundError("Workflow not found on this expert")
        await change.record(
            "TEAM_EXPERT_WORKFLOW_REMOVED", expert_id, workflowId=workflow_id
        )


async def _install(
    change: TeamExpertChange,
    expert_id: str,
    entry: prisma.models.LibraryAgent,
    *,
    store_listing_version_id: str | None = None,
    schedule_cron: str | None = None,
) -> None:
    """Record *entry* on the expert, once. The caller holds the team's expert
    lock."""
    held = await change.tx.expertworkflow.find_first(
        where={"expertId": expert_id, "libraryAgentId": entry.id}
    )
    if held is not None:
        return
    if store_listing_version_id is not None:
        # An install of this listing whose entry is gone names no workflow,
        # and its key would refuse the new one.
        await change.tx.expertworkflow.delete_many(
            where={
                "expertId": expert_id,
                "storeListingVersionId": store_listing_version_id,
            }
        )
    installed = await change.tx.expertworkflow.create(
        data={
            "expertId": expert_id,
            "libraryAgentId": entry.id,
            "storeListingVersionId": store_listing_version_id,
            "scheduleCron": schedule_cron,
        }
    )
    await change.record(
        "TEAM_EXPERT_WORKFLOW_ADDED", expert_id, workflowId=installed.id
    )
