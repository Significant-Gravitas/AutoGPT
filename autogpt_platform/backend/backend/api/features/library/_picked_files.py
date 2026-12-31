"""Which files picked in their workflows a reader sees in library entries."""

from collections.abc import Iterable, Sequence

from prisma.models import AgentGraph, LibraryAgent

from backend.data import graph as graph_db
from backend.data import ownership
from backend.integrations.picked_files import listed_sign_ins


def seen_as(entry: LibraryAgent, reader_id: str) -> str | None:
    """Whose workflow it counts as for *reader_id*, who sees every file of their own: a
    team's or organization's entry is nobody's."""
    return None if ownership.is_shared(entry.ownerType) else reader_id


async def usable_by_place(
    reader_id: str, entries: Iterable[tuple[LibraryAgent, Sequence[AgentGraph]]]
) -> dict[str | None, frozenset[str]]:
    """For each organization of the *entries*, given with their sub-graphs, the sign-ins
    of their files that *reader_id* may use there: one check for each."""
    wanted: dict[str | None, set[str]] = {}
    for entry, sub_graphs in entries:
        graphs = [entry.AgentGraph, *sub_graphs] if entry.AgentGraph else []
        wanted.setdefault(entry.organizationId, set()).update(
            graph_db.picked_sign_ins(graphs, seen_as(entry, reader_id))
        )
    return {
        organization_id: await listed_sign_ins(reader_id, organization_id, sign_ins)
        for organization_id, sign_ins in wanted.items()
    }
