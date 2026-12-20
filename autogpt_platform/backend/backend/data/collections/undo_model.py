"""What taking back a write returns: a page of a collection's history, its
deleted rows, a restore, a put-back, and one run's rows and their undo."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from .model import CollectionRowRecord, RowChange, Writer

MAX_HISTORY_PAGE = 50


class WriterName(BaseModel):
    writer: Writer
    label: str


class HistoryPage(BaseModel):
    changes: list[RowChange]
    # Who wrote to the collection lately, for a filter.
    writers: list[WriterName] = Field(default_factory=list)
    next_cursor: str | None = None


class DeletedRow(BaseModel):
    id: str
    title: str
    deleted_at: datetime
    deleted_by: Writer
    values: dict[str, Any] = Field(default_factory=dict)
    # Rows that belonged to it and went with it.
    with_rows: int = 0
    expires_at: datetime


class TrashPage(BaseModel):
    rows: list[DeletedRow]
    total: int
    next_cursor: str | None = None


class RestoreResult(BaseModel):
    row_id: str
    title: str
    restored: int
    # Cells of rows that stayed which link to it again.
    relinked: int = 0


class PutBackResult(BaseModel):
    row: CollectionRowRecord
    put_back: list[str]
    # Fields changed since, left as they are.
    skipped: list[str] = Field(default_factory=list)


class RunWrite(BaseModel):
    collection_id: str
    collection_name: str
    row_id: str
    row_title: str
    did: Literal["added", "changed", "deleted"]
    fields: list[str] = Field(default_factory=list)
    undoable: bool
    changed_since: bool = False
    # The row is no longer in the collection.
    row_gone: bool = False


class RunWrites(BaseModel):
    rows: list[RunWrite]
    total: int
    undoable: int


class UndoResult(BaseModel):
    deleted: int = 0
    put_back: int = 0
    restored: int = 0
    # Rows changed since the run, or no longer there, left as they are.
    skipped: int = 0
