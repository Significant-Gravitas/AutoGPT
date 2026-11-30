"""A collection's whole history, newest first: every change and deletion, who
made it, and whether it can still be put back or restored."""

from typing import Any

from prisma.models import (
    AgentGraph,
    Collection,
    CollectionDeletedRow,
    CollectionRow,
    CollectionRowChange,
    CollectionRule,
    Expert,
)

from backend.data.db import query_raw_with_schema

from . import history, paging
from .fields import FieldSet, stored_fields
from .model import IMPORTED, OTTO, OWNER, RowChange, Writer, graph_of
from .undo import still_held
from .undo_model import MAX_HISTORY_PAGE, HistoryPage, WriterName

WRITER_KINDS = ("user", "import", "otto", "expert", "workflow", "rule")
# Writers named in the filter are read from this many newest changes.
WRITERS_SCANNED = 5_000


async def page(
    user_id: str,
    collection: Collection,
    *,
    writer: str | None,
    cursor: str | None,
    limit: int = MAX_HISTORY_PAGE,
) -> HistoryPage:
    where: dict[str, Any] = {"userId": user_id, "collectionId": collection.id}
    if writer:
        where["writer"] = _writer_filter(writer)
    if cursor:
        mark = paging.decode_time(cursor)
        where["OR"] = [{"at": {"lt": mark.at}}, {"at": mark.at, "id": {"lt": mark.id}}]
    found = await CollectionRowChange.prisma().find_many(
        where=where, order=[{"at": "desc"}, {"id": "desc"}], take=limit + 1
    )
    shown = found[:limit]
    changes = await annotate(user_id, collection, [history.as_change(c) for c in shown])
    return HistoryPage(
        changes=await history.with_runs(user_id, changes),
        writers=await writers(user_id, collection.id),
        next_cursor=(
            paging.encode_time(shown[-1].at, shown[-1].id)
            if len(found) > limit
            else None
        ),
    )


async def annotate(
    user_id: str, collection: Collection, changes: list[RowChange]
) -> list[RowChange]:
    """Each change with the fields it can still put back and whether its row
    is gone, and each deletion with whether its row is still kept."""
    ids = sorted({c.row_id for c in changes if c.row_id})
    if not ids:
        return [c.model_copy(update={"row_gone": True}) for c in changes]
    rows = await CollectionRow.prisma().find_many(
        where={"id": {"in": ids}, "userId": user_id}
    )
    kept = await CollectionDeletedRow.prisma().find_many(
        where={"id": {"in": ids}, "userId": user_id, "top": True}
    )
    data = {r.id: r.data if isinstance(r.data, dict) else {} for r in rows}
    restorable = {r.id for r in kept}
    fields = FieldSet(stored_fields(collection.fields))
    return [
        c.model_copy(
            update={
                "can_put_back": (
                    still_held(fields, data[c.row_id], c) if c.row_id in data else []
                ),
                "restorable": c.kind == "deleted" and c.row_id in restorable,
                "row_gone": c.row_id not in data,
            }
        )
        for c in changes
    ]


async def writers(user_id: str, collection_id: str) -> list[WriterName]:
    """Who wrote to the collection lately, named as the owner knows them."""
    found = await query_raw_with_schema(
        'SELECT DISTINCT "writer" FROM (SELECT "writer" FROM '
        '{schema_prefix}"CollectionRowChange" WHERE "userId" = $1 AND '
        f'"collectionId" = $2 ORDER BY "at" DESC LIMIT {WRITERS_SCANNED}) recent',
        user_id,
        collection_id,
    )
    present = [str(r["writer"]) for r in found]
    names = await _names(user_id, present)
    return sorted(
        (WriterName(writer=w, label=names[w]) for w in present),
        key=lambda w: (_rank(w.writer), w.label.casefold()),
    )


async def _names(user_id: str, writers: list[Writer]) -> dict[Writer, str]:
    named: dict[Writer, str] = {OWNER: "You", IMPORTED: "Your import", OTTO: "Otto"}
    experts = [w.removeprefix("expert:") for w in writers if w.startswith("expert:")]
    rules = [w.removeprefix("rule:") for w in writers if w.startswith("rule:")]
    graphs = [g for w in writers if (g := graph_of(w))]
    for expert in await Expert.prisma().find_many(
        where={"id": {"in": experts}, "ownerUserId": user_id}
    ):
        named[f"expert:{expert.id}"] = expert.name
    for rule in await CollectionRule.prisma().find_many(
        where={"id": {"in": rules}, "userId": user_id}
    ):
        named[f"rule:{rule.id}"] = f"The rule “{rule.name}”"
    for graph in await AgentGraph.prisma().find_many(
        where={"id": {"in": graphs}}, order={"version": "desc"}, distinct=["id"]
    ):
        named[f"workflow:{graph.id}"] = graph.name or "A workflow"
    return {
        w: named.get(w) or ("Your expert" if w.startswith("expert:") else "A workflow")
        for w in writers
    }


def _writer_filter(writer: str) -> Any:
    if writer in (OWNER, IMPORTED, OTTO):
        return writer
    if writer in WRITER_KINDS:
        return {"startswith": f"{writer}:"}
    return writer


def _rank(writer: Writer) -> int:
    kind = writer.split(":", 1)[0]
    return WRITER_KINDS.index(kind) if kind in WRITER_KINDS else len(WRITER_KINDS)
