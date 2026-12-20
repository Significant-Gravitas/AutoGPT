from typing import Annotated

import autogpt_libs.auth as autogpt_auth_lib
from fastapi import APIRouter, Depends, Path, Query, Response, Security
from pydantic import BaseModel, Field

from backend.api.features.collections.access import ReadContext, WriteContext
from backend.copilot.rate_limit import enforce_payment_paywall
from backend.data.collections.import_model import ImportResult
from backend.util.exceptions import NotFoundError
from backend.util.feature_flag import Flag, is_feature_enabled

from . import db, keep, service
from .resolved import ResolvedPage
from .service import PageListItem

router = APIRouter(
    prefix="/pages",
    tags=["pages"],
    dependencies=[Security(autogpt_auth_lib.requires_user)],
)

PageID = Annotated[str, Path(max_length=64)]
RunIDs = Annotated[
    list[str], Query(max_length=6, description="Runs started from the page, to follow.")
]


class PageListResponse(BaseModel):
    pages: list[PageListItem]


class PageEdit(BaseModel):
    title: str | None = Field(None, min_length=1, max_length=120)
    order: list[int] | None = Field(
        None, max_length=12, description="Section indices, new order."
    )
    pin_to: str | None = Field(
        None, max_length=64, description="A library workflow id."
    )
    unpin: bool = False
    based_on: int | None = Field(
        None, description="The revision the order was read from, refused once stale."
    )


@router.get("", operation_id="list_pages")
async def list_pages(
    ctx: ReadContext,
) -> PageListResponse:
    await _require_flag(ctx.user_id)
    return PageListResponse(
        pages=await service.list_pages(ctx.user_id, organization_id=ctx.org_id)
    )


@router.get("/pinned/{library_agent_id}", operation_id="get_pinned_page")
async def get_pinned_page(
    ctx: ReadContext,
    library_agent_id: PageID,
    run_id: RunIDs = [],
) -> ResolvedPage:
    await _require_flag(ctx.user_id)
    return await service.read_pinned_page(
        ctx.user_id, library_agent_id, run_ids=run_id, organization_id=ctx.org_id
    )


@router.get("/{page_id}", operation_id="get_page")
async def get_page(
    ctx: ReadContext,
    page_id: PageID,
    run_id: RunIDs = [],
) -> ResolvedPage:
    await _require_flag(ctx.user_id)
    return await service.read_page(
        ctx.user_id, page_id, run_ids=run_id, organization_id=ctx.org_id
    )


@router.patch("/{page_id}", operation_id="edit_page")
async def edit_page(
    page_id: PageID,
    edit: PageEdit,
    ctx: WriteContext,
) -> ResolvedPage:
    await _require_flag(ctx.user_id)
    if edit.pin_to or edit.unpin:
        await db.set_page_pin(
            ctx.user_id,
            page_id,
            None if edit.unpin else edit.pin_to,
            organization_id=ctx.org_id,
        )
    if edit.title is not None or edit.order is not None:
        return await service.edit_page(
            ctx.user_id,
            page_id,
            title=edit.title,
            order=edit.order,
            based_on=edit.based_on,
            organization_id=ctx.org_id,
        )
    return await service.read_page(ctx.user_id, page_id, organization_id=ctx.org_id)


@router.delete("/{page_id}/sections/{index}", operation_id="remove_page_section")
async def remove_page_section(
    ctx: WriteContext,
    page_id: PageID,
    index: int = Path(ge=0, le=20),
    based_on: int | None = Query(
        None, description="The revision the index was read from, refused once stale."
    ),
) -> ResolvedPage:
    await _require_flag(ctx.user_id)
    return await service.remove_section(
        ctx.user_id, page_id, index, based_on=based_on, organization_id=ctx.org_id
    )


@router.post(
    "/{page_id}/sections/{index}/keep",
    operation_id="keep_page_result_table",
    dependencies=[Depends(enforce_payment_paywall)],
)
async def keep_page_result_table(
    ctx: WriteContext,
    body: keep.KeepResultTable,
    page_id: PageID,
    index: int = Path(ge=0, le=20),
) -> ImportResult:
    """Every row of a table the section's latest result shows, kept as a new
    collection."""
    await _require_flag(ctx.user_id)
    if not await is_feature_enabled(Flag.COLLECTIONS, ctx.user_id, default=False):
        raise NotFoundError("Not found")
    return await keep.keep_result_table(
        ctx.user_id,
        page_id,
        index,
        body,
        organization_id=ctx.org_id,
        team_id=ctx.team_id,
    )


@router.post("/{page_id}/restore", operation_id="restore_page")
async def restore_page(
    page_id: PageID,
    ctx: WriteContext,
) -> ResolvedPage:
    await _require_flag(ctx.user_id)
    record = await db.restore_previous(ctx.user_id, page_id, organization_id=ctx.org_id)
    return await service.resolve_record(ctx.user_id, record)


@router.delete("/{page_id}", operation_id="delete_page", status_code=204)
async def delete_page(
    page_id: PageID,
    ctx: WriteContext,
) -> Response:
    await _require_flag(ctx.user_id)
    if not await db.delete_page(ctx.user_id, page_id, organization_id=ctx.org_id):
        raise NotFoundError(f"Page #{page_id} not found")
    return Response(status_code=204)


async def _require_flag(user_id: str) -> None:
    if not await is_feature_enabled(Flag.PAGES, user_id, default=False):
        raise NotFoundError("Not found")
