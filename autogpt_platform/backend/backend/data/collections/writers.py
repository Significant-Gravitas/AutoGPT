"""Writers named the way the owner knows them: a workflow by its name, an
expert by theirs, and the library entry a run opens under."""

from prisma.models import (
    AgentGraph,
    AgentGraphExecution,
    CollectionRule,
    Expert,
    LibraryAgent,
)

from .model import IMPORTED, OTTO, OWNER, CollectionRowRecord, Writer


async def name_held(user_id: str, rows: list[CollectionRowRecord]) -> None:
    """Fill each held value's `writer_name` and `library_agent_id` in place."""
    held = [where for row in rows for where in row.pending_from.values()]
    if not held:
        return
    names = await writer_names(user_id, [where.writer for where in held])
    entries = await library_entries(user_id, [w.run_id for w in held if w.run_id])
    for where in held:
        where.writer_name = names[where.writer]
        where.library_agent_id = entries.get(where.run_id or "")


async def library_entries(user_id: str, runs: list[str]) -> dict[str, str]:
    """Each of the user's *runs* by the library entry of the graph that ran, which
    for a block in a sub-workflow is not the graph that wrote."""
    if not runs:
        return {}
    executions = await AgentGraphExecution.prisma().find_many(
        where={"id": {"in": sorted(set(runs))}, "userId": user_id}
    )
    graphs = {e.id: e.agentGraphId for e in executions}
    agents = await LibraryAgent.prisma().find_many(
        where={
            "userId": user_id,
            "agentGraphId": {"in": sorted(set(graphs.values()))},
            "isDeleted": False,
        }
    )
    entry = {a.agentGraphId: a.id for a in agents}
    return {run: entry[graph] for run, graph in graphs.items() if graph in entry}


async def writer_names(user_id: str, writers: list[Writer]) -> dict[Writer, str]:
    named: dict[Writer, str] = {OWNER: "You", IMPORTED: "Your import", OTTO: "Otto"}
    experts = [w.removeprefix("expert:") for w in writers if w.startswith("expert:")]
    rules = [w.removeprefix("rule:") for w in writers if w.startswith("rule:")]
    graphs = [w.removeprefix("workflow:") for w in writers if w.startswith("workflow:")]
    if experts:
        for expert in await Expert.prisma().find_many(
            where={"id": {"in": experts}, "ownerUserId": user_id}
        ):
            named[f"expert:{expert.id}"] = expert.name
    if rules:
        for rule in await CollectionRule.prisma().find_many(
            where={"id": {"in": rules}, "userId": user_id}
        ):
            named[f"rule:{rule.id}"] = f"The rule \u201c{rule.name}\u201d"
    if graphs:
        for graph in await AgentGraph.prisma().find_many(
            where={"id": {"in": graphs}}, order={"version": "desc"}, distinct=["id"]
        ):
            named[f"workflow:{graph.id}"] = graph.name or "A workflow"
    return {w: named.get(w) or _unnamed(w) for w in writers}


def _unnamed(writer: Writer) -> str:
    if writer.startswith("expert:"):
        return "Your expert"
    if writer.startswith("rule:"):
        return "A rule"
    return "A workflow"
