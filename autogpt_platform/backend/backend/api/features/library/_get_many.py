import asyncio
import logging

import prisma.models
from pydantic import BaseModel

import backend.api.features.library.model as library_model
import backend.data.graph as graph_db
from backend.data.includes import library_agent_include
from backend.data.tenancy import places_open_to
from backend.util.exceptions import SubGraphsTooLargeError

from ._schedule_info import _fetch_schedule_info
from .db import (
    _fetch_execution_counts,
    _fetch_store_listing,
    _library_agent_scope_key,
    attach_latest_runs,
    settings_if_archived,
)
from .shared_entries import deletable_entries

logger = logging.getLogger(__name__)

MAX_LIBRARY_AGENTS_PER_BATCH = 50
# Each agent's details cost a marketplace lookup plus a sub-graph traversal;
# a full batch must not take every database connection at once.
_DETAIL_LOAD_CONCURRENCY = 10


async def get_library_agents_by_ids(
    ids: list[str], user_id: str
) -> list[library_model.LibraryAgent]:
    """What ``get_library_agent`` returns, for several agents in one read.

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
    rows = await prisma.models.LibraryAgent.prisma().find_many(
        where={"id": {"in": unique_ids}, "userId": user_id, "isDeleted": False},
        include=library_agent_include(),
    )
    places = {(row.organizationId, row.teamId) for row in rows}
    open_places = await places_open_to(user_id, places, "view")
    rows = [row for row in rows if (row.organizationId, row.teamId) in open_places]
    limit = asyncio.Semaphore(_DETAIL_LOAD_CONCURRENCY)
    schedule_info, execution_counts, details, deletable, _ = await asyncio.gather(
        _fetch_schedule_info(user_id, exact_scope=True),
        # Only the latest few runs are attached; cards show the total, counted
        # per graph version and tenant scope.
        _fetch_execution_counts(user_id, rows),
        asyncio.gather(*(_load_details(row, user_id, limit) for row in rows)),
        deletable_entries(rows, user_id),
        attach_latest_runs(user_id, rows),
    )

    by_id: dict[str, library_model.LibraryAgent] = {}
    # A sub-graph several cards share is converted once for all of them.
    converted_sub_graphs: dict[tuple[str, int, str | None], graph_db.GraphModel] = {}
    for detail in details:
        if detail is None:
            continue
        if not detail.row.AgentGraph:
            # Reported here because the guard replaced the read that used to
            # raise, and a card whose workflow row is gone needs saying.
            logger.error(f"Error loading LibraryAgent #{detail.row.id}: no AgentGraph")
            continue
        try:
            shown = library_model.LibraryAgent.from_db(
                detail.row,
                graph=graph_db.graph_model_reusing_sub_graph_models(
                    detail.row.AgentGraph,
                    detail.sub_graphs,
                    converted_sub_graphs,
                    user_id,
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


class _AgentDetails(BaseModel):
    row: prisma.models.LibraryAgent
    store_listing: prisma.models.StoreListing | None
    sub_graphs: list[prisma.models.AgentGraph]
    settings: dict[str, graph_db.GraphSettings]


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
    )
