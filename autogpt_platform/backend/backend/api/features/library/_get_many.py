import asyncio
import logging

import prisma.models
import prisma.types
from prisma.enums import OwnerType
from pydantic import BaseModel

import backend.api.features.library.model as library_model
import backend.data.graph as graph_db
from backend.data import ownership
from backend.data.includes import library_agent_include
from backend.data.tenancy import places_open_to
from backend.integrations.picked_files import usable_sign_ins
from backend.util.exceptions import SubGraphsTooLargeError

from ._schedule_info import _fetch_schedule_info
from .db import (
    _fetch_execution_counts,
    _fetch_store_listing,
    _library_agent_scope_key,
    settings_if_archived,
)
from .shared_entries import deletable_entries

logger = logging.getLogger(__name__)

MAX_LIBRARY_AGENTS_PER_BATCH = 50
# Each agent's details cost a marketplace lookup plus a sub-graph traversal;
# a full batch must not take every database connection at once.
_DETAIL_LOAD_CONCURRENCY = 10


async def get_library_agents_by_ids(
    ids: list[str],
    user_id: str,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
) -> list[library_model.LibraryAgent]:
    """What ``get_library_agent`` returns, for several entries in one read: those
    the user added to their own library, and those a team or organization owns
    where the user is a member. With ``organization_id``, only those in that
    organization, at its home or in a team the user is in there; with
    ``team_id_restriction`` too, only those in that team. Never an entry a
    colleague added for themselves.

    Workflow card grids need the full view (credentials and trigger info for
    the run button). Fetching it card by card multiplied every scheduler read
    by the number of cards: one AutoPilot page load sent 205 at once. Here the
    schedule info and run counts are read once for the whole batch.

    Unlike the single getter, ``execution_count`` is the agent's full run
    count rather than the length of its few included executions.

    Results keep the order of ``ids``. Unknown, deleted, foreign or unparseable
    agents, and those where the user has no access any more, are left out rather
    than failing the batch, so one bad card can't blank the grid.
    """
    unique_ids = list(dict.fromkeys(ids))
    if not unique_ids:
        return []
    where: prisma.types.LibraryAgentWhereInput = {
        "id": {"in": unique_ids},
        "OR": [
            {"userId": user_id},
            {"ownerType": {"in": [OwnerType.TEAM, OwnerType.ORG]}},
        ],
        "isDeleted": False,
    }
    if organization_id is not None:
        where["organizationId"] = organization_id
        if team_id_restriction is not None:
            where["teamId"] = team_id_restriction
    limit = asyncio.Semaphore(_DETAIL_LOAD_CONCURRENCY)
    rows = await _read_with_own_runs(where, user_id, limit)
    schedule_info, execution_counts, details, deletable = await asyncio.gather(
        _fetch_schedule_info(user_id, exact_scope=True),
        # The include loads only the latest few executions; cards show the
        # total, counted per graph version and tenant scope.
        _fetch_execution_counts(user_id, rows),
        asyncio.gather(*(_load_details(row, user_id, limit) for row in rows)),
        deletable_entries(rows, user_id),
    )

    by_id: dict[str, library_model.LibraryAgent] = {}
    # A sub-graph several cards share is converted once for all of them, and once
    # more for the shared entries, whose owner is no person: those show a picked file
    # only to whoever may use its sign-in.
    converted_sub_graphs: dict[
        tuple[str | None, str | None],
        dict[tuple[str, int, str | None], graph_db.GraphModel],
    ] = {}
    for detail in details:
        if detail is None:
            continue
        if not detail.row.AgentGraph:
            # Reported here because the guard replaced the read that used to
            # raise, and a card whose workflow row is gone needs saying.
            logger.error(f"Error loading LibraryAgent #{detail.row.id}: no AgentGraph")
            continue
        viewer = None if ownership.is_shared(detail.row.ownerType) else user_id
        # By place, where a sign-in given to a team there may be used.
        converted = converted_sub_graphs.setdefault(
            (viewer, detail.row.organizationId), {}
        )
        try:
            shown = library_model.LibraryAgent.from_db(
                detail.row,
                graph=graph_db.graph_model_reusing_sub_graph_models(
                    detail.row.AgentGraph,
                    detail.sub_graphs,
                    converted,
                    viewer,
                    keep_ids=detail.usable_sign_ins,
                ),
                store_listing=detail.store_listing,
                schedule_info=schedule_info,
                execution_count_override=execution_counts.get(
                    _library_agent_scope_key(detail.row)
                ),
                can_delete=deletable.get(detail.row.id),
            )
            by_id[detail.row.id] = shown.model_copy(update=detail.settings)
        except Exception as e:
            logger.error(f"Error parsing LibraryAgent #{detail.row.id}: {e}")
    return [by_id[agent_id] for agent_id in unique_ids if agent_id in by_id]


async def _read_with_own_runs(
    where: prisma.types.LibraryAgentWhereInput,
    user_id: str,
    limit: asyncio.Semaphore,
) -> list[prisma.models.LibraryAgent]:
    """The entries where the user still has access, each with the latest runs
    they made in its organization and team, as `get_library_agent` includes
    them: a card draws its status and results from those. One read for each
    place the entries are in.

    Whoever may view a place may view what it owns there
    (`shared_entries.may_use_entry`), so one check of the places covers both
    kinds of entry."""
    # First only where each entry is; then each place's, still under *where*,
    # whose ids alone are narrowed.
    found = await prisma.models.LibraryAgent.prisma().find_many(where=where)
    ids_by_place: dict[tuple[str | None, str | None], list[str]] = {}
    for entry in found:
        place = (entry.organizationId, entry.teamId)
        ids_by_place.setdefault(place, []).append(entry.id)
    open_places = await places_open_to(user_id, ids_by_place, "view")

    async def read(
        place: tuple[str | None, str | None], ids: list[str]
    ) -> list[prisma.models.LibraryAgent]:
        organization_id, team_id = place
        async with limit:
            return await prisma.models.LibraryAgent.prisma().find_many(
                where={
                    **where,
                    "id": {"in": ids},
                    "organizationId": organization_id,
                    "teamId": team_id,
                },
                include=library_agent_include(user_id, execution_scope=place),
            )

    reads = [
        read(place, ids) for place, ids in ids_by_place.items() if place in open_places
    ]
    return [row for rows in await asyncio.gather(*reads) for row in rows]


class _AgentDetails(BaseModel):
    row: prisma.models.LibraryAgent
    store_listing: prisma.models.StoreListing | None
    sub_graphs: list[prisma.models.AgentGraph]
    settings: dict[str, graph_db.GraphSettings]
    usable_sign_ins: frozenset[str]


async def _load_details(
    row: prisma.models.LibraryAgent, user_id: str, limit: asyncio.Semaphore
) -> _AgentDetails | None:
    if not row.AgentGraph:
        return None
    try:
        async with limit:
            store_listing, sub_graphs, settings = await asyncio.gather(
                _fetch_store_listing(row.AgentGraph.id),
                graph_db.get_sub_graphs(row.AgentGraph),
                settings_if_archived(row, user_id),
            )
    except SubGraphsTooLargeError:
        # Already reported where the bound was hit, with the measurement.
        return None
    except Exception as e:
        logger.error(f"Error loading LibraryAgent #{row.id}: {e}")
        return None
    return _AgentDetails(
        row=row,
        store_listing=store_listing,
        sub_graphs=sub_graphs,
        settings=settings,
        usable_sign_ins=await usable_sign_ins(
            user_id,
            row.organizationId,
            graph_db.picked_sign_ins([row.AgentGraph, *sub_graphs], row.userId),
        ),
    )
