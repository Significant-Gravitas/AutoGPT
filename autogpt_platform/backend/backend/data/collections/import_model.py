"""What a CSV import previews and returns, and what keeping a table takes."""

from typing import Annotated, Any

from pydantic import BaseModel, Field

from .model import (
    MAX_FIELD_NAME_CHARS,
    MAX_FIELDS,
    MAX_NAME_CHARS,
    CollectionInfo,
    FieldType,
)

MAX_IMPORT_BYTES = 5 * 1024 * 1024
MAX_IMPORT_ROWS = 5_000
PREVIEW_ROWS = 20
MAX_KEPT_ROWS = 200
# Rows a write takes in one transaction; a stop keeps the batches before it.
IMPORT_BATCH = 500
# The types a column can be given on the way in; links and files need more than a cell.
IMPORTABLE = (
    FieldType.TEXT,
    FieldType.NUMBER,
    FieldType.DATE,
    FieldType.SELECT,
    FieldType.CHECKBOX,
    FieldType.URL,
    FieldType.EMAIL,
    FieldType.PHONE,
)


class ImportColumn(BaseModel):
    name: str
    type: FieldType
    options: list[str] = Field(default_factory=list)
    unit: str | None = None
    # The existing field this column writes to, when it names one.
    field: str | None = None


class ImportPreview(BaseModel):
    columns: list[ImportColumn]
    rows: list[dict[str, str]]
    total: int
    # Columns with a value in every row and no value twice: a key can be one.
    key_candidates: list[str] = Field(default_factory=list)
    # The types a key can have; a candidate is offered while its column has one.
    key_types: list[FieldType]
    # The existing collection's key, which matching rows are updated by.
    key_field: str | None = None


class ImportColumnChoice(BaseModel):
    name: str = Field(min_length=1, max_length=MAX_FIELD_NAME_CHARS)
    type: FieldType


class ImportSettings(BaseModel):
    # A new collection's name; absent when importing into an existing one.
    name: str | None = Field(default=None, max_length=MAX_NAME_CHARS)
    collection_id: str | None = None
    columns: list[ImportColumnChoice] = Field(
        default_factory=list, max_length=MAX_FIELDS
    )
    key: str | None = Field(default=None, max_length=MAX_FIELD_NAME_CHARS)


class SkippedRow(BaseModel):
    line: int
    reason: str


class ImportResult(BaseModel):
    collection: CollectionInfo
    added: int = 0
    updated: int = 0
    # Rows whose matching row holds an edit of the owner's, kept for review.
    held: int = 0
    skipped: int = 0
    # The first few skipped rows, by their line in the file.
    skipped_rows: list[SkippedRow] = Field(default_factory=list)
    # Why writing stopped part way, the rows before it kept; None when it ran through.
    stopped: str | None = None


class KeepTable(BaseModel):
    name: str = Field(min_length=1, max_length=MAX_NAME_CHARS)
    columns: list[str] = Field(min_length=1, max_length=MAX_FIELDS)
    rows: list[Annotated[list[Any], Field(max_length=MAX_FIELDS)]] = Field(
        min_length=1, max_length=MAX_KEPT_ROWS
    )
