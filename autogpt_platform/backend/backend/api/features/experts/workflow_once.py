"""A workflow stands once on an expert, in one version.

An expert's row names a library entry, and the entry says which version it is. The
entry's own update moves it, and with it every expert that has it. So another version of
a workflow that the expert has isn't a second workflow: what is there stays, and who asked
is told. Every write of such a row asks here first, while it holds the expert's workflows,
so two at once can't both find none.
"""

import prisma.models
import prisma.types
from prisma import Prisma
from pydantic import BaseModel, ConfigDict

from backend.api.features.experts.models import AlreadyThere
from backend.api.features.library import db as library_db
from backend.data.db import transaction
from backend.data.tenancy import (
    agent_graph_attachment_barrier,
    lock_agent_graph_rows,
)
from backend.util.exceptions import NotFoundError


class Attached(BaseModel):
    """What an install found or made."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    row: prisma.models.ExpertWorkflow
    # None for one that is new on the expert.
    already_there: AlreadyThere | None = None
    graph_id: str
    graph_version: int


async def attach_marketplace_workflow(
    user_id: str,
    expert_id: str,
    store_listing_version_id: str,
    *,
    organization_id: str,
    team_id: str | None,
    schedule_cron: str | None = None,
) -> Attached:
    """Put the listing's workflow on an expert of *user_id*'s, with an entry of its own in
    their library; or return the one that is there, also when its listing was withdrawn.

    Raises:
        NotFoundError: no such listing, or the expert doesn't have the workflow and it
            can't be installed any more.
    """
    listing = await prisma.models.StoreListingVersion.prisma().find_unique(
        where={"id": store_listing_version_id}
    )
    if listing is None:
        raise NotFoundError(
            f"Store listing version {store_listing_version_id} not found"
        )
    graph_id, version = listing.agentGraphId, listing.agentGraphVersion
    async with agent_graph_attachment_barrier(graph_id):
        async with transaction() as tx:
            await hold_workflows(tx, expert_id)
            if there := await find_workflow(tx, expert_id, graph_id, version):
                return there
            # Before the entry is written, which takes a weaker lock on the same rows:
            # two installs of it on two experts would wait for each other at the row.
            await lock_agent_graph_rows(tx, graph_id)
            # Refuses a listing that can't be installed.
            entry = await library_db.add_store_agent_to_library_in_transaction(
                store_listing_version_id,
                user_id,
                tx,
                organization_id=organization_id,
                team_id=team_id,
            )
            row = await tx.expertworkflow.create(
                data={
                    "expertId": expert_id,
                    "storeListingVersionId": store_listing_version_id,
                    "libraryAgentId": entry.id,
                    "scheduleCron": schedule_cron,
                }
            )
    return Attached(row=row, graph_id=graph_id, graph_version=version)


async def attach_library_workflow(
    expert_id: str, entry: prisma.models.LibraryAgent
) -> Attached:
    """Put the workflow of *entry* on the expert; or return the one that is there. The
    caller has checked that they may."""
    graph_id, version = entry.agentGraphId, entry.agentGraphVersion
    async with agent_graph_attachment_barrier(graph_id):
        async with transaction() as tx:
            await hold_workflows(tx, expert_id)
            if there := await find_workflow(tx, expert_id, graph_id, version):
                return there
            row = await tx.expertworkflow.create(
                data={"expertId": expert_id, "libraryAgentId": entry.id}
            )
    return Attached(row=row, graph_id=graph_id, graph_version=version)


async def hold_workflows(tx: Prisma, expert_id: str) -> None:
    """One workflow is put on this expert at a time, until *tx* ends."""
    await tx.execute_raw(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
        f"expert-workflows:{expert_id}",
    )


async def find_workflow(
    client: Prisma, expert_id: str, graph_id: str, version: int
) -> Attached | None:
    """The expert's workflow *graph_id*, in whichever version. One whose library entry
    was deleted isn't there any more.

    Who writes a row by what this finds holds the expert's workflows in *client*'s
    transaction: by `hold_workflows`, or for a team's expert by the team's expert lock
    (`TeamExpertChange.lock_team`)."""
    row = await client.expertworkflow.find_first(
        where={
            "expertId": expert_id,
            "LibraryAgent": {"is": {"agentGraphId": graph_id, "isDeleted": False}},
        },
        include={"LibraryAgent": True},
        order=[{"createdAt": "asc"}, {"id": "asc"}],
    )
    if row is None or row.LibraryAgent is None:
        return None
    has = row.LibraryAgent.agentGraphVersion
    return Attached(
        row=row,
        already_there=_against(has, version),
        graph_id=graph_id,
        graph_version=has,
    )


def _against(has: int, asked: int) -> AlreadyThere:
    if has == asked:
        return "this_version"
    return "older_version" if has < asked else "newer_version"
