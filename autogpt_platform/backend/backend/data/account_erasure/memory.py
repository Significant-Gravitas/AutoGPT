"""AutoPilot's long-term memory of the account: one FalkorDB graph for Otto's
memory of the user and one per expert they own (`copilot/graphiti/client.py`),
and in each organization one per person and per expert there, which the
memory scope registry names (`data/memory_scope.py`).
"""

from backend.copilot.graphiti.client import derive_memory_group_id, evict_client
from backend.copilot.graphiti.config import graphiti_config
from backend.copilot.graphiti.falkordb_connect import (
    build_off_loop,
    new_falkordb_client,
)
from backend.data.account_erasure.models import StepReport, StepStatus, Subject


async def delete_memory(subject: Subject, *, dry_run: bool) -> StepReport:
    """Delete the account's memory graphs that exist. A graph is only ever
    created for an account the memory flag was on for, so most have none.

    Skipped only on a stack with no FalkorDB host configured. A configured
    one that cannot be reached fails the step, so the deletion stops before
    the account's rows go rather than leave its memory behind unnoticed."""
    if not _falkordb_configured():
        return StepReport(
            name="memory",
            status=StepStatus.SKIPPED,
            note="no FalkorDB on this stack (GRAPHITI_FALKORDB_HOST is empty)",
        )
    present = await _delete_graphs(memory_graph_names(subject), dry_run=dry_run)
    return StepReport(
        name="memory",
        status=StepStatus.WOULD_DO if dry_run else StepStatus.DONE,
        counts={"memory_graphs": present},
    )


async def delete_memory_graphs(names: set[str]) -> int:
    """Delete these memory graphs where they exist; how many there were.
    Nothing to do on a stack with no FalkorDB; one that can't be reached
    raises, as for an account."""
    if not names or not _falkordb_configured():
        return 0
    return await _delete_graphs(names, dry_run=False)


def memory_graph_names(subject: Subject) -> set[str]:
    return {
        derive_memory_group_id(subject.user_id, expert_id)
        for expert_id in [None, *subject.expert_ids]
    } | {scope.group_id for scope in subject.memory_scopes}


def _falkordb_configured() -> bool:
    return bool(graphiti_config.falkordb_host.strip())


async def _delete_graphs(names: set[str], *, dry_run: bool) -> int:
    # The client's constructor talks to FalkorDB synchronously; built off
    # the event loop, with the transport deadlines, an unreachable server
    # fails in seconds instead of stalling the database manager.
    db = await build_off_loop(new_falkordb_client)
    try:
        present = [name for name in await db.list_graphs() if name in names]
        if not dry_run:
            for name in present:
                await db.select_graph(name).delete()
                await evict_client(name)
    finally:
        await db.aclose()
    return len(present)
