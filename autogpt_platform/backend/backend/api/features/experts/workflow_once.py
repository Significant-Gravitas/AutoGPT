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
from prisma.enums import SubmissionStatus
from prisma.models import LibraryAgent
from pydantic import BaseModel, ConfigDict

from backend.api.features.experts.models import AlreadyThere
from backend.api.features.library import db as library_db
from backend.api.features.library._add_to_library import (
    resolve_store_version_for_library,
)
from backend.data import graph as graph_db
from backend.data.db import prisma as db
from backend.data.db import transaction
from backend.data.tenancy import lock_agent_graph_shared
from backend.util.exceptions import ConflictError, NotFoundError

CHANGED_MEANWHILE = (
    "This workflow changed in the library at the same moment, so it wasn't added. Try "
    "again."
)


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
        ConflictError: the library changed in between, twice. The expert has nothing of
            it, and asking again does it.
    """
    listing = await prisma.models.StoreListingVersion.prisma().find_unique(
        where={"id": store_listing_version_id}
    )
    if listing is None:
        raise NotFoundError(
            f"Store listing version {store_listing_version_id} not found"
        )
    if there := await there_already(db, expert_id, listing):
        return there
    # Once more if the entry is gone by the time the expert would get it.
    for _ in range(2):
        # In the library first, and that is committed before the expert's row is
        # written. Each write takes the entry's row and then the workflow's, as every
        # other one does; in one transaction, two installs on two experts would each
        # hold what the other waits for. Nor is anything held meanwhile, which would
        # keep one connection while this waits for another. Refuses a listing that
        # can't be installed.
        entry = await library_db.add_store_agent_to_library(
            store_listing_version_id,
            user_id,
            organization_id=organization_id,
            team_id=team_id,
            track_listing_added=False,
        )
        async with transaction() as tx:
            await _hold(tx, expert_id, listing.agentGraphId)
            # Another install may have been faster, with this version or another.
            if there := await there_already(tx, expert_id, listing):
                return there
            current = await entry_to_attach(tx, entry.id)
            if current is None:
                continue
            row = await tx.expertworkflow.create(
                data={
                    "expertId": expert_id,
                    "storeListingVersionId": store_listing_version_id,
                    "libraryAgentId": current.id,
                    "scheduleCron": schedule_cron,
                }
            )
            return Attached(
                row=row,
                graph_id=current.agentGraphId,
                graph_version=current.agentGraphVersion,
            )
    raise ConflictError(CHANGED_MEANWHILE)


async def attach_library_workflow(
    expert_id: str, entry: prisma.models.LibraryAgent
) -> Attached:
    """Put the workflow of *entry* on the expert; or return the one that is there. The
    caller has checked that they may.

    Raises:
        NotFoundError: the entry was deleted meanwhile.
    """
    async with transaction() as tx:
        await _hold(tx, expert_id, entry.agentGraphId)
        current = await entry_to_attach(tx, entry.id)
        if current is None:
            raise NotFoundError(f"Library agent #{entry.id} not found")
        graph_id, version = current.agentGraphId, current.agentGraphVersion
        if there := await find_workflow(tx, expert_id, graph_id, version):
            return there
        row = await tx.expertworkflow.create(
            data={"expertId": expert_id, "libraryAgentId": entry.id}
        )
    return Attached(row=row, graph_id=graph_id, graph_version=version)


async def there_already(
    client: Prisma, expert_id: str, listing: prisma.models.StoreListingVersion
) -> Attached | None:
    """What an install of *listing* finds on the expert (`find_workflow`), also when the
    listing was withdrawn since.

    Raises:
        NotFoundError: the listing was never approved; or it was withdrawn and the expert
            has an older version, for which there is nothing to update to.
    """
    there = await find_workflow(
        client, expert_id, listing.agentGraphId, listing.agentGraphVersion
    )
    if there is not None and (
        there.already_there == "older_version"
        or listing.submissionStatus != SubmissionStatus.APPROVED
    ):
        await resolve_store_version_for_library(listing.id, admin=False, tx=client)
    return there


async def entry_to_attach(tx: Prisma, entry_id: str) -> LibraryAgent | None:
    """The library entry, held until *tx* ends, so that the expert's row names one that
    is there. None once it was deleted, or an update put another one in its place."""
    entries = await graph_db.lock_library_entries(
        tx, {"id": entry_id, "isDeleted": False}
    )
    return entries[0] if entries else None


async def _hold(tx: Prisma, expert_id: str, graph_id: str) -> None:
    """Until *tx* ends, the workflow can be attached, and one workflow is put on this
    expert at a time. All in *tx*, so that an install takes one connection."""
    await lock_agent_graph_shared(tx, graph_id)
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
    transaction: by `_hold`, or for a team's expert by the team's expert lock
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
