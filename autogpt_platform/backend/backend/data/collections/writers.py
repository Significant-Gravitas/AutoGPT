"""Writers named the way the owner knows them: a workflow by its name, an
expert by theirs."""

from prisma.models import AgentGraph, Expert

from .model import OTTO, OWNER, CollectionRowRecord, Writer


async def name_held(user_id: str, rows: list[CollectionRowRecord]) -> None:
    """Fill each held value's `writer_name` in place."""
    held = [where for row in rows for where in row.pending_from.values()]
    if not held:
        return
    names = await writer_names(user_id, [where.writer for where in held])
    for where in held:
        where.writer_name = names[where.writer]


async def writer_names(user_id: str, writers: list[Writer]) -> dict[Writer, str]:
    named: dict[Writer, str] = {OWNER: "You", OTTO: "Otto"}
    experts = [w.removeprefix("expert:") for w in writers if w.startswith("expert:")]
    graphs = [w.removeprefix("workflow:") for w in writers if w.startswith("workflow:")]
    if experts:
        for expert in await Expert.prisma().find_many(
            where={"id": {"in": experts}, "ownerUserId": user_id}
        ):
            named[f"expert:{expert.id}"] = expert.name
    if graphs:
        for graph in await AgentGraph.prisma().find_many(
            where={"id": {"in": graphs}}, order={"version": "desc"}, distinct=["id"]
        ):
            named[f"workflow:{graph.id}"] = graph.name or "A workflow"
    return {
        w: named.get(w) or ("Your expert" if w.startswith("expert:") else "A workflow")
        for w in writers
    }
