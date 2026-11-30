"""Saved views of a collection, the rows a person selects, and a view put on a page.

Apart from routes.py because a view is drawn through the page's own sections."""

from datetime import date
from typing import Annotated, Any

import autogpt_libs.auth as autogpt_auth_lib
from fastapi import APIRouter, Depends, Path, Response, Security
from pydantic import BaseModel, Field

from backend.api.features.pages import service as pages
from backend.api.features.pages.collection_resolve import resolve_collection
from backend.api.features.pages.resolved import PageSection, ResolvedPage
from backend.api.features.pages.row_sources import CollectionRowSource
from backend.api.features.pages.sources import PageSources
from backend.copilot.rate_limit import enforce_payment_paywall
from backend.data.collections import db, views
from backend.data.collections.fields import FieldSet
from backend.data.collections.model import (
    MAX_FIELD_NAME_CHARS,
    MAX_QUERY_LIMIT,
    OWNER,
    CollectionInfo,
)
from backend.data.collections.views import CollectionView, ViewSpec
from backend.util.exceptions import NotFoundError
from backend.util.feature_flag import Flag, is_feature_enabled

from . import filter_text
from .view_sections import view_section

router = APIRouter(
    prefix="/collections",
    tags=["collections"],
    dependencies=[Security(autogpt_auth_lib.requires_user)],
)

CollectionID = Annotated[str, Path(max_length=64)]
ViewID = Annotated[str, Path(max_length=64)]
RowIDs = list[Annotated[str, Field(max_length=64)]]


class ResolveViewRequest(BaseModel):
    view: ViewSpec
    today: date | None = Field(default=None, description="The reader's date.")


class AddViewToPageRequest(BaseModel):
    view: ViewSpec
    page_id: str | None = Field(
        default=None, max_length=64, description="Unset makes a new page."
    )


class FilterFromTextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=filter_text.MAX_TEXT_CHARS)
    today: date | None = Field(default=None, description="The reader's date.")


class DeleteRowsRequest(BaseModel):
    row_ids: RowIDs = Field(min_length=1, max_length=MAX_QUERY_LIMIT)


class DeleteRowsResponse(BaseModel):
    deleted: int = Field(description="Rows deleted, the rows they own included.")


class SetFieldRequest(BaseModel):
    row_ids: RowIDs = Field(min_length=1, max_length=MAX_QUERY_LIMIT)
    field: str = Field(min_length=1, max_length=MAX_FIELD_NAME_CHARS)
    value: Any = None


class SetFieldResponse(BaseModel):
    changed: int


@router.get("/{collection_id}/views", operation_id="list_collection_views")
async def list_views(
    collection_id: CollectionID,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
) -> list[CollectionView]:
    await _owned(user_id, collection_id)
    return await db.list_views(user_id, collection_id)


@router.post("/{collection_id}/views", operation_id="save_collection_view")
async def save_view(
    collection_id: CollectionID,
    body: ViewSpec,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
) -> CollectionView:
    await _owned(user_id, collection_id)
    return await db.save_view(user_id, collection_id, body)


@router.put("/{collection_id}/views/{view_id}", operation_id="update_collection_view")
async def update_view(
    collection_id: CollectionID,
    view_id: ViewID,
    body: ViewSpec,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
) -> CollectionView:
    await _owned(user_id, collection_id)
    return await db.save_view(user_id, collection_id, body, view_id)


@router.delete(
    "/{collection_id}/views/{view_id}",
    operation_id="delete_collection_view",
    status_code=204,
)
async def delete_view(
    collection_id: CollectionID,
    view_id: ViewID,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
) -> Response:
    await _owned(user_id, collection_id)
    if not await db.delete_view(user_id, collection_id, view_id):
        raise NotFoundError(f"View #{view_id} not found")
    return Response(status_code=204)


@router.post("/{collection_id}/views/resolve", operation_id="resolve_collection_view")
async def resolve_view(
    collection_id: CollectionID,
    body: ResolveViewRequest,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
) -> PageSection:
    """The rows a board, cards or chart view shows, drawn as on a page."""
    info = await _owned(user_id, collection_id)
    section = view_section(views.check_view(body.view, FieldSet(info.fields)), info)
    return await resolve_collection(
        0,
        section,
        CollectionRowSource(info),
        PageSources(collections={info.id: info}),
        user_id,
        body.today or date.today(),
    )


@router.post(
    "/{collection_id}/views/add-to-page", operation_id="add_collection_view_to_page"
)
async def add_view_to_page(
    collection_id: CollectionID,
    body: AddViewToPageRequest,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
) -> ResolvedPage:
    """The view as a section at the end of one of your pages, or a new page."""
    info = await _owned(user_id, collection_id)
    if not await is_feature_enabled(Flag.PAGES, user_id, default=False):
        raise NotFoundError("Not found")
    section = view_section(views.check_view(body.view, FieldSet(info.fields)), info)
    return await pages.add_section(user_id, body.page_id, body.view.name, section)


@router.post("/{collection_id}/rows/delete", operation_id="delete_collection_rows")
async def delete_rows(
    collection_id: CollectionID,
    body: DeleteRowsRequest,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
) -> DeleteRowsResponse:
    """The rows chosen, and the rows they own, moved to Deleted rows."""
    await _owned(user_id, collection_id)
    deleted = await db.delete_rows(
        user_id, collection_id, row_ids=body.row_ids, writer=OWNER
    )
    return DeleteRowsResponse(deleted=deleted)


@router.post("/{collection_id}/rows/set", operation_id="set_collection_rows_field")
async def set_field(
    collection_id: CollectionID,
    body: SetFieldRequest,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
) -> SetFieldResponse:
    """One field set on every row chosen, as the owner's own edit."""
    await _owned(user_id, collection_id)
    changed = await db.edit_rows(
        user_id, collection_id, body.row_ids, body.field, body.value
    )
    return SetFieldResponse(changed=changed)


@router.post(
    "/{collection_id}/filter-from-text",
    operation_id="filter_collection_from_text",
    dependencies=[Depends(enforce_payment_paywall)],
)
async def filter_from_text(
    collection_id: CollectionID,
    body: FilterFromTextRequest,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
) -> filter_text.FilterFromText:
    """Otto's reading of a sentence as filter conditions, for the person to edit."""
    info = await _owned(user_id, collection_id)
    await filter_text.limiter.check(user_id)
    return await filter_text.filter_from_text(
        user_id, info, body.text, body.today or date.today()
    )


async def _owned(user_id: str, collection_id: str) -> CollectionInfo:
    """A name or another user's id answers 404, as on the collection routes."""
    if not await is_feature_enabled(Flag.COLLECTIONS, user_id, default=False):
        raise NotFoundError("Not found")
    found = await db.get_collection(user_id, collection_id)
    if found is None or found.id != collection_id:
        raise NotFoundError(f"Collection #{collection_id} not found")
    return found
