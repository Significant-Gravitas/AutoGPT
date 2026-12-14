"""Taking back what was written to a collection: its history, its deleted rows,
and what one workflow run wrote."""

from typing import Annotated

import autogpt_libs.auth as autogpt_auth_lib
from autogpt_libs.auth.models import RequestContext
from fastapi import APIRouter, Path, Query, Response, Security

from backend.data.collections import db
from backend.data.collections.undo_model import (
    MAX_HISTORY_PAGE,
    HistoryPage,
    PutBackResult,
    RestoreResult,
    RunWrites,
    TrashPage,
    UndoResult,
)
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
RunID = Annotated[str, Path(max_length=64)]
ChangeID = Annotated[str, Path(max_length=64)]
Cursor = Annotated[str | None, Query(max_length=1024)]


@router.get("/runs/{run_id}/rows", operation_id="list_collection_run_rows")
async def list_run_rows(run_id: RunID, ctx: ReadContext) -> RunWrites:
    """The rows one workflow run wrote, and which of them it can still take back."""
    await _flag(ctx.user_id)
    return await db.run_writes(ctx.user_id, run_id)


@router.post(
    "/runs/{run_id}/undo",
    operation_id="undo_collection_run",
)
async def undo_run(run_id: RunID, ctx: WriteContext) -> UndoResult:
    """Deletes the rows the run added, puts back the values it changed and
    restores the rows it deleted, for each row nothing else changed since."""
    await _flag(ctx.user_id)
    return await db.undo_run(ctx.user_id, run_id, organization_id=ctx.org_id)


@router.get("/{collection_id}/history", operation_id="list_collection_history")
async def list_history(
    collection_id: CollectionID,
    ctx: ReadContext,
    writer: Annotated[
        str | None,
        Query(
            max_length=120,
            description="One writer, or a kind: user, import, otto, expert, workflow or rule.",
        ),
    ] = None,
    cursor: Cursor = None,
    limit: Annotated[int, Query(ge=1, le=MAX_HISTORY_PAGE)] = MAX_HISTORY_PAGE,
) -> HistoryPage:
    """Every change and deletion in the collection, newest first."""
    await _owned(ctx, collection_id)
    return await db.collection_history(
        ctx.user_id,
        collection_id,
        writer=writer,
        cursor=cursor,
        limit=limit,
        organization_id=ctx.org_id,
    )


@router.post(
    "/{collection_id}/history/{change_id}/put-back",
    operation_id="put_back_collection_change",
)
async def put_back(
    collection_id: CollectionID,
    change_id: ChangeID,
    ctx: WriteContext,
) -> PutBackResult:
    """The values a change replaced, back in each cell that still holds what it wrote."""
    await _owned(ctx, collection_id)
    return await db.put_back_change(
        ctx.user_id, collection_id, change_id, organization_id=ctx.org_id
    )


@router.get("/{collection_id}/trash", operation_id="list_collection_trash")
async def list_trash(
    ctx: ReadContext,
    collection_id: CollectionID,
    cursor: Cursor = None,
) -> TrashPage:
    """The rows deleted in the last 30 days, newest first."""
    await _owned(ctx, collection_id)
    return await db.deleted_rows(
        ctx.user_id, collection_id, cursor=cursor, organization_id=ctx.org_id
    )


@router.post(
    "/{collection_id}/trash/{row_id}/restore",
    operation_id="restore_collection_row",
)
async def restore(
    collection_id: CollectionID,
    row_id: RowID,
    ctx: WriteContext,
) -> RestoreResult:
    """The row back in place, with the rows that went with it."""
    await _owned(ctx, collection_id)
    return await db.restore_deleted(
        ctx.user_id, collection_id, row_id, organization_id=ctx.org_id
    )


@router.delete(
    "/{collection_id}/trash/{row_id}",
    operation_id="forget_collection_row",
    status_code=204,
)
async def forget(
    collection_id: CollectionID,
    row_id: RowID,
    ctx: WriteContext,
) -> Response:
    """Deletes a deleted row for good, with the rows that went with it."""
    await _owned(ctx, collection_id)
    if not await db.forget_deleted(
        ctx.user_id, collection_id, row_id, organization_id=ctx.org_id
    ):
        raise NotFoundError(f"Deleted row #{row_id} not found")
    return Response(status_code=204)


async def _owned(ctx: RequestContext, collection_id: str) -> None:
    """A name, another user's id or another organization's answers 404, as on
    the collection routes."""
    await _flag(ctx.user_id)
    found = await db.get_collection(
        ctx.user_id, collection_id, organization_id=ctx.org_id
    )
    if found is None or found.id != collection_id:
        raise NotFoundError(f"Collection #{collection_id} not found")


async def _flag(user_id: str) -> None:
    if not await is_feature_enabled(Flag.COLLECTIONS, user_id, default=False):
        raise NotFoundError("Not found")
