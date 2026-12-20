"""The owner's view of their collections: read, edit, add, delete and reshape."""

import csv
import io
from collections.abc import AsyncIterator
from typing import Annotated, Any, Literal
from urllib.parse import quote

import autogpt_libs.auth as autogpt_auth_lib
from autogpt_libs.auth.models import RequestContext
from fastapi import APIRouter, Depends, Path, Query, Response, Security, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, ValidationError

from backend.api.features.pages.resolve import owner_today
from backend.api.features.workspace.service import store_workspace_upload
from backend.copilot.rate_limit import enforce_payment_paywall
from backend.data.collections import db, files
from backend.data.collections.importing import FORMULA_STARTS
from backend.data.collections.model import (
    MAX_COLLECTIONS_PER_USER,
    MAX_CURSOR_CHARS,
    MAX_FIELD_NAME_CHARS,
    MAX_FIELDS,
    MAX_HOPS,
    MAX_NOTE_CHARS,
    MAX_QUERY_LIMIT,
    MAX_ROW_BYTES,
    MAX_ROWS,
    OWNER,
    CollectionInfo,
    CollectionRowRecord,
    Condition,
    FileRef,
    LinkRef,
    OwnedRowsError,
    RowChange,
    RowDetail,
    RowNote,
    RowPage,
    RowQuery,
    Sort,
    StaleRowError,
)
from backend.data.collections.schema import SchemaChange
from backend.data.collections.zones import owner_zone
from backend.util.exceptions import NotFoundError
from backend.util.feature_flag import Flag, is_feature_enabled

from .access import ReadContext, WriteContext

router = APIRouter(
    prefix="/collections",
    tags=["collections"],
    dependencies=[Security(autogpt_auth_lib.requires_user)],
)

CollectionID = Annotated[str, Path(max_length=64)]
RowID = Annotated[str, Path(max_length=64)]
FieldName = Annotated[str, Field(min_length=1, max_length=MAX_FIELD_NAME_CHARS)]


class CollectionLimits(BaseModel):
    collections: int
    rows: int
    fields: int
    row_bytes: int


def _limits() -> CollectionLimits:
    return CollectionLimits(
        collections=MAX_COLLECTIONS_PER_USER,
        rows=MAX_ROWS,
        fields=MAX_FIELDS,
        row_bytes=MAX_ROW_BYTES,
    )


class CollectionListResponse(BaseModel):
    collections: list[CollectionInfo]
    limits: CollectionLimits = Field(default_factory=_limits)


class CollectionResponse(BaseModel):
    collection: CollectionInfo
    # The owner's time zone, which their times are read, shown and edited in.
    zone: str
    limits: CollectionLimits = Field(default_factory=_limits)


class RowFilterRequest(BaseModel):
    conditions: list[Condition] = Field(default_factory=list, max_length=3)
    chips: dict[FieldName, list[Annotated[str, Field(max_length=100)]]] = Field(
        default_factory=dict, max_length=3
    )


class RowAddRequest(BaseModel):
    values: dict[FieldName, Any] = Field(max_length=MAX_FIELDS)


class RowEditRequest(BaseModel):
    values: dict[FieldName, Any] = Field(min_length=1, max_length=MAX_FIELDS)
    based_on: int = Field(description="The row's revision the edit was made on.")


class AcceptPendingRequest(BaseModel):
    fields: list[FieldName] = Field(min_length=1, max_length=MAX_FIELDS)
    based_on: int


class CollectionUpdateRequest(SchemaChange):
    pass


class StaleRow(BaseModel):
    detail: str
    row: CollectionRowRecord | None = None


class NoteRequest(BaseModel):
    body: str = Field(min_length=1, max_length=MAX_NOTE_CHARS)


class CollectionFileUpload(FileRef):
    unfiled: str | None = Field(
        default=None,
        description="Why the file is at the top of the owner's files rather than in "
        "its collection's folder.",
    )


class OwnedRows(BaseModel):
    detail: str
    children: int = Field(description="Rows that belong to this one and go with it.")


@router.get("", operation_id="list_collections")
async def list_collections(
    ctx: ReadContext,
) -> CollectionListResponse:
    await _require_flag(ctx.user_id)
    return CollectionListResponse(
        collections=await db.list_collections(ctx.user_id, organization_id=ctx.org_id)
    )


@router.get("/{collection_id}", operation_id="get_collection")
async def get_collection(
    collection_id: CollectionID,
    ctx: ReadContext,
) -> CollectionResponse:
    await _require_flag(ctx.user_id)
    return CollectionResponse(
        collection=await _owned(ctx, collection_id),
        zone=await owner_zone(ctx.user_id),
    )


@router.get("/{collection_id}/rows", operation_id="list_collection_rows")
async def list_rows(
    ctx: ReadContext,
    collection_id: CollectionID,
    search: Annotated[str | None, Query(max_length=200)] = None,
    sort: Annotated[str | None, Query(max_length=MAX_FIELD_NAME_CHARS)] = None,
    direction: Literal["asc", "desc"] = "asc",
    where: Annotated[
        str | None,
        Query(max_length=4_000, description="A RowFilterRequest as JSON."),
    ] = None,
    offset: Annotated[int, Query(ge=0, le=MAX_ROWS)] = 0,
    cursor: Annotated[
        str | None,
        Query(
            max_length=MAX_CURSOR_CHARS,
            description="The previous page's next_cursor.",
        ),
    ] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    links_to: Annotated[
        str | None,
        Query(max_length=64, description="Only rows that link to this row id."),
    ] = None,
    waiting: Annotated[
        bool, Query(description="Only rows with a newer value waiting.")
    ] = False,
    hops: Annotated[
        list[str],
        Query(
            max_length=MAX_HOPS,
            description="Fields one link away to fill in, as link_field.field.",
        ),
    ] = [],
) -> RowPage:
    await _require_flag(ctx.user_id)
    owned = await _owned(ctx, collection_id)
    try:
        parsed = RowFilterRequest.model_validate_json(where) if where else None
    except ValidationError:
        raise ValueError("The filter is not a valid row filter") from None
    query = RowQuery(
        conditions=parsed.conditions if parsed else [],
        chips=parsed.chips if parsed else {},
        search=search,
        sort=Sort(field=sort, direction=direction) if sort else None,
        waiting_only=waiting,
        offset=offset,
        cursor=cursor,
        limit=limit,
        links_to=links_to,
        hops=hops,
        # The page that sent this filter read "today" in the owner's zone.
        today=await owner_today(ctx.user_id),
    )
    return await db.query_rows(ctx.user_id, owned.id, query, organization_id=ctx.org_id)


@router.get("/{collection_id}/titles", operation_id="search_collection_titles")
async def search_titles(
    ctx: ReadContext,
    collection_id: CollectionID,
    search: Annotated[str, Query(max_length=200)] = "",
) -> list[LinkRef]:
    """Rows to link to, by title: what a link cell's picker lists."""
    await _require_flag(ctx.user_id)
    owned = await _owned(ctx, collection_id)
    return await db.search_titles(
        ctx.user_id, owned.id, search, organization_id=ctx.org_id
    )


@router.get(
    "/{collection_id}/export",
    operation_id="export_collection",
    response_class=Response,
    responses={200: {"content": {"text/csv": {}}}},
)
async def export_collection(
    collection_id: CollectionID,
    ctx: ReadContext,
) -> Response:
    """Every row as CSV, one column per field, in the collection's order,
    streamed a page at a time."""
    await _require_flag(ctx.user_id)
    owned = await _owned(ctx, collection_id)
    return StreamingResponse(
        csv_pages(ctx.user_id, owned, ctx.org_id),
        media_type="text/csv",
        headers={"Content-Disposition": _disposition(owned.name)},
    )


@router.post(
    "/{collection_id}/files",
    operation_id="upload_collection_file",
    dependencies=[Depends(enforce_payment_paywall)],
)
async def upload_file(
    collection_id: CollectionID,
    file: UploadFile,
    ctx: WriteContext,
) -> CollectionFileUpload:
    """A file for a row's file field, stored in the owner's files in the
    collection's folder; the row holds a reference to it."""
    await _require_flag(ctx.user_id)
    owned = await _owned(ctx, collection_id)
    # Named by the folder it goes in, so its free name is picked among that folder's.
    folder, unfiled = await files.upload_folder(ctx.user_id, owned.id)
    stored = await store_workspace_upload(
        ctx.user_id,
        file,
        folder=f"/Collections/{_file_name(folder.name if folder else owned.name)}",
    )
    if folder is not None:
        unfiled = await files.file_upload(folder, stored.id)
    return CollectionFileUpload(
        file_id=stored.id,
        name=stored.name,
        mime=stored.mime_type,
        size=stored.size_bytes,
        unfiled=unfiled,
    )


@router.post(
    "/{collection_id}/rows",
    operation_id="add_collection_row",
    dependencies=[Depends(enforce_payment_paywall)],
)
async def add_row(
    collection_id: CollectionID,
    body: RowAddRequest,
    ctx: WriteContext,
) -> CollectionRowRecord:
    await _require_flag(ctx.user_id)
    owned = await _owned(ctx, collection_id)
    return await db.add_row(
        ctx.user_id, owned.id, body.values, organization_id=ctx.org_id
    )


@router.patch(
    "/{collection_id}/rows/{row_id}",
    operation_id="edit_collection_row",
    response_model=CollectionRowRecord,
    responses={409: {"model": StaleRow}},
)
async def edit_row(
    collection_id: CollectionID,
    row_id: RowID,
    body: RowEditRequest,
    ctx: WriteContext,
) -> Any:
    await _require_flag(ctx.user_id)
    owned = await _owned(ctx, collection_id)
    try:
        return await db.edit_row(
            ctx.user_id,
            owned.id,
            row_id,
            body.values,
            based_on=body.based_on,
            organization_id=ctx.org_id,
        )
    except StaleRowError as e:
        return _stale(e)


@router.post(
    "/{collection_id}/rows/{row_id}/accept",
    operation_id="accept_collection_row_values",
    response_model=CollectionRowRecord,
    responses={409: {"model": StaleRow}},
)
async def accept_pending(
    collection_id: CollectionID,
    row_id: RowID,
    body: AcceptPendingRequest,
    ctx: WriteContext,
) -> Any:
    await _require_flag(ctx.user_id)
    owned = await _owned(ctx, collection_id)
    try:
        return await db.accept_pending_values(
            ctx.user_id,
            owned.id,
            row_id,
            body.fields,
            based_on=body.based_on,
            organization_id=ctx.org_id,
        )
    except StaleRowError as e:
        return _stale(e)


@router.post(
    "/{collection_id}/rows/{row_id}/keep",
    operation_id="keep_collection_row_values",
    response_model=CollectionRowRecord,
    responses={409: {"model": StaleRow}},
)
async def keep_mine(
    collection_id: CollectionID,
    row_id: RowID,
    body: AcceptPendingRequest,
    ctx: WriteContext,
) -> Any:
    await _require_flag(ctx.user_id)
    owned = await _owned(ctx, collection_id)
    try:
        return await db.keep_pending_values(
            ctx.user_id,
            owned.id,
            row_id,
            body.fields,
            based_on=body.based_on,
            organization_id=ctx.org_id,
        )
    except StaleRowError as e:
        return _stale(e)


@router.delete(
    "/{collection_id}/rows/{row_id}",
    operation_id="delete_collection_row",
    status_code=204,
    responses={409: {"model": OwnedRows}},
)
async def delete_row(
    ctx: WriteContext,
    collection_id: CollectionID,
    row_id: RowID,
    with_children: Annotated[
        bool, Query(description="Also delete the rows that belong to this one.")
    ] = False,
) -> Response:
    await _require_flag(ctx.user_id)
    owned = await _owned(ctx, collection_id)
    try:
        deleted = await db.delete_rows(
            ctx.user_id,
            owned.id,
            row_ids=[row_id],
            with_children=with_children,
            writer=OWNER,
            organization_id=ctx.org_id,
        )
    except OwnedRowsError as e:
        body = OwnedRows(detail=str(e), children=e.children)
        return JSONResponse(status_code=409, content=body.model_dump(mode="json"))
    if not deleted:
        raise NotFoundError(f"Row #{row_id} not found")
    return Response(status_code=204)


@router.get("/{collection_id}/rows/{row_id}", operation_id="get_collection_row")
async def get_row(
    collection_id: CollectionID,
    row_id: RowID,
    ctx: ReadContext,
    hops: Annotated[
        list[str],
        Query(
            max_length=MAX_HOPS,
            description="Fields one link away to fill in, as link_field.field.",
        ),
    ] = [],
) -> RowDetail:
    """One row with what links to it, its notes and its newest changes."""
    await _require_flag(ctx.user_id)
    owned = await _owned(ctx, collection_id)
    detail = await db.row_detail(
        ctx.user_id, owned.id, row_id=row_id, hops=hops, organization_id=ctx.org_id
    )
    if detail is None:
        raise NotFoundError(f"Row #{row_id} not found")
    return detail


@router.get(
    "/{collection_id}/rows/{row_id}/related",
    operation_id="list_collection_row_related",
)
async def list_related(
    ctx: ReadContext,
    collection_id: CollectionID,
    row_id: RowID,
    linking: Annotated[
        str, Query(max_length=64, description="The collection whose rows link here.")
    ],
    field: Annotated[str, Query(max_length=MAX_FIELD_NAME_CHARS)],
) -> RowPage:
    await _require_flag(ctx.user_id)
    owned = await _owned(ctx, collection_id)
    linked = await _owned(ctx, linking)
    return await db.related_rows(
        ctx.user_id,
        owned.id,
        row_id,
        linking=linked.id,
        field=field,
        organization_id=ctx.org_id,
    )


@router.get(
    "/{collection_id}/rows/{row_id}/notes", operation_id="list_collection_row_notes"
)
async def list_notes(
    collection_id: CollectionID,
    row_id: RowID,
    ctx: ReadContext,
) -> list[RowNote]:
    await _require_flag(ctx.user_id)
    owned = await _owned(ctx, collection_id)
    return await db.row_notes(ctx.user_id, owned.id, row_id, organization_id=ctx.org_id)


@router.post(
    "/{collection_id}/rows/{row_id}/notes", operation_id="add_collection_row_note"
)
async def add_note(
    collection_id: CollectionID,
    row_id: RowID,
    body: NoteRequest,
    ctx: WriteContext,
) -> RowNote:
    await _require_flag(ctx.user_id)
    owned = await _owned(ctx, collection_id)
    return await db.add_note(
        ctx.user_id,
        owned.id,
        body.body,
        author=OWNER,
        row_id=row_id,
        organization_id=ctx.org_id,
    )


@router.delete(
    "/{collection_id}/rows/{row_id}/notes/{note_id}",
    operation_id="delete_collection_row_note",
    status_code=204,
)
async def delete_note(
    ctx: WriteContext,
    collection_id: CollectionID,
    row_id: RowID,
    note_id: Annotated[str, Path(max_length=64)],
) -> Response:
    await _require_flag(ctx.user_id)
    owned = await _owned(ctx, collection_id)
    if not await db.delete_note(
        ctx.user_id, owned.id, row_id, note_id, organization_id=ctx.org_id
    ):
        raise NotFoundError(f"Note #{note_id} not found")
    return Response(status_code=204)


@router.get(
    "/{collection_id}/rows/{row_id}/history",
    operation_id="list_collection_row_history",
)
async def list_history(
    collection_id: CollectionID,
    row_id: RowID,
    ctx: ReadContext,
) -> list[RowChange]:
    await _require_flag(ctx.user_id)
    owned = await _owned(ctx, collection_id)
    return await db.row_history(
        ctx.user_id, owned.id, row_id, organization_id=ctx.org_id
    )


@router.get("/{collection_id}/activity", operation_id="list_collection_activity")
async def list_activity(
    ctx: ReadContext,
    collection_id: CollectionID,
    limit: Annotated[int, Query(ge=1, le=30)] = 30,
) -> list[RowChange]:
    """The collection's newest changes, including rows deleted in the last 30 days."""
    await _require_flag(ctx.user_id)
    owned = await _owned(ctx, collection_id)
    return await db.collection_activity(
        ctx.user_id, owned.id, limit, organization_id=ctx.org_id
    )


@router.patch("/{collection_id}", operation_id="update_collection")
async def update_collection(
    collection_id: CollectionID,
    body: CollectionUpdateRequest,
    ctx: WriteContext,
) -> CollectionResponse:
    await _require_flag(ctx.user_id)
    owned = await _owned(ctx, collection_id)
    change = SchemaChange.model_validate(body.model_dump())
    return CollectionResponse(
        collection=await db.change_schema(
            ctx.user_id, owned.id, change, writer=OWNER, organization_id=ctx.org_id
        ),
        zone=await owner_zone(ctx.user_id),
    )


@router.delete("/{collection_id}", operation_id="delete_collection", status_code=204)
async def delete_collection(
    collection_id: CollectionID,
    ctx: WriteContext,
) -> Response:
    await _require_flag(ctx.user_id)
    owned = await _owned(ctx, collection_id)
    await db.delete_collection(ctx.user_id, owned.id, organization_id=ctx.org_id)
    return Response(status_code=204)


def _stale(error: StaleRowError) -> JSONResponse:
    """409 with the row as it is now, so the page shows the new values."""
    body = StaleRow(detail=str(error), row=error.current)
    return JSONResponse(status_code=409, content=body.model_dump(mode="json"))


async def csv_pages(
    user_id: str, collection: CollectionInfo, organization_id: str
) -> AsyncIterator[str]:
    names = [field.name for field in collection.fields]
    yield _csv_lines([[_csv_cell(name) for name in names]])
    cursor: str | None = None
    while True:
        page = await db.query_rows(
            user_id,
            collection.id,
            RowQuery(limit=MAX_QUERY_LIMIT, cursor=cursor),
            organization_id=organization_id,
        )
        yield _csv_lines(
            [[_csv_cell(row.values.get(name)) for name in names] for row in page.rows]
        )
        cursor = page.next_cursor
        if cursor is None:
            return


def _csv_lines(lines: list[list[str]]) -> str:
    out = io.StringIO()
    csv.writer(out).writerows(lines)
    return out.getvalue()


def _csv_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        # A file cell exports its files' names: a CSV can't hold a file.
        text = ", ".join(
            str(v.get("name", "")) if isinstance(v, dict) else str(v) for v in value
        )
    else:
        text = str(value)
    # A spreadsheet runs a cell that starts like a formula; this one is data.
    return f"'{text}" if text[:1] in FORMULA_STARTS else text


def _disposition(name: str) -> str:
    file_name = f"{_file_name(name)}.csv"
    if file_name.isascii():
        return f'attachment; filename="{file_name}"'
    # Starlette sends headers as Latin-1; RFC 5987 carries any other name.
    return f"attachment; filename*=UTF-8''{quote(file_name, safe='')}"


def _file_name(name: str) -> str:
    safe = "".join(c if c.isalnum() or c in " -_" else "_" for c in name).strip()
    return safe or "collection"


async def _owned(ctx: RequestContext, collection_id: str) -> CollectionInfo:
    """The caller's collection by id in the request's organization; a name,
    another user's id or another organization's answers 404."""
    found = await db.get_collection(
        ctx.user_id, collection_id, organization_id=ctx.org_id
    )
    if found is None or found.id != collection_id:
        raise NotFoundError(f"Collection #{collection_id} not found")
    return found


async def _require_flag(user_id: str) -> None:
    if not await is_feature_enabled(Flag.COLLECTIONS, user_id, default=False):
        raise NotFoundError("Not found")
