"""Notes on a row: plain text from the owner, Otto, an expert or a workflow,
never edited. A row keeps its newest ``MAX_NOTES_PER_ROW``."""

from typing import Any

from prisma.models import CollectionRow, CollectionRowNote

from backend.data.db import execute_raw_with_schema

from .model import MAX_NOTE_CHARS, MAX_NOTES_PER_ROW, CollectionError, RowNote, Writer


async def add(tx: Any, row: CollectionRow, body: str, author: Writer) -> RowNote:
    text = body.strip()
    if not text:
        raise CollectionError("A note needs some text")
    if len(text) > MAX_NOTE_CHARS:
        raise CollectionError(f"A note is at most {MAX_NOTE_CHARS:,} characters")
    # Postgres refuses NUL in text; refused here it is the writer's error, not a 500.
    if "\x00" in text:
        raise CollectionError("A note can't contain NUL characters")
    note = await CollectionRowNote.prisma(tx).create(
        data={
            "rowId": row.id,
            "collectionId": row.collectionId,
            "userId": row.userId,
            "author": author,
            "body": text,
        }
    )
    await execute_raw_with_schema(
        'DELETE FROM {schema_prefix}"CollectionRowNote" WHERE "rowId" = $1 AND "id" '
        'NOT IN (SELECT "id" FROM {schema_prefix}"CollectionRowNote" WHERE "rowId" = $1 '
        f'ORDER BY "createdAt" DESC, "id" DESC LIMIT {MAX_NOTES_PER_ROW})',
        row.id,
        client=tx,
    )
    return _note(note)


async def of_row(
    user_id: str, row_id: str, limit: int = MAX_NOTES_PER_ROW
) -> list[RowNote]:
    """Newest first."""
    found = await CollectionRowNote.prisma().find_many(
        where={"userId": user_id, "rowId": row_id},
        order=[{"createdAt": "desc"}, {"id": "desc"}],
        take=limit,
    )
    return [_note(n) for n in found]


async def delete(user_id: str, row_id: str, note_id: str) -> bool:
    deleted = await CollectionRowNote.prisma().delete_many(
        where={"id": note_id, "rowId": row_id, "userId": user_id}
    )
    return deleted > 0


def _note(note: CollectionRowNote) -> RowNote:
    return RowNote(
        id=note.id,
        row_id=note.rowId,
        author=note.author,
        body=note.body,
        created_at=note.createdAt,
    )
