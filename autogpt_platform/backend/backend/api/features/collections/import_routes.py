"""Getting rows into collections: a CSV file's preview and import, and a table
Otto showed kept as a collection."""

from typing import Annotated

import autogpt_libs.auth as autogpt_auth_lib
from fastapi import APIRouter, Depends, File, Form, Security, UploadFile
from pydantic import ValidationError

from backend.api.features.workspace.service import read_within_size_limit
from backend.api.middleware.body_limit import MULTIPART_OVERHEAD, request_body_limit
from backend.copilot.rate_limit import enforce_payment_paywall
from backend.data.collections import importing
from backend.data.collections.import_model import (
    MAX_IMPORT_BYTES,
    ImportPreview,
    ImportResult,
    ImportSettings,
    KeepTable,
)
from backend.data.collections.model import CollectionError
from backend.util.exceptions import NotFoundError
from backend.util.feature_flag import Flag, is_feature_enabled

from .access import WriteContext

router = APIRouter(
    prefix="/collections",
    tags=["collections"],
    dependencies=[Security(autogpt_auth_lib.requires_user)],
)

_IMPORT_MB = MAX_IMPORT_BYTES // (1024 * 1024)
_IMPORT_BODY_BYTES = MAX_IMPORT_BYTES + MULTIPART_OVERHEAD


@router.post(
    "/import/preview",
    operation_id="preview_collection_import",
    dependencies=[Depends(enforce_payment_paywall)],
)
@request_body_limit(_IMPORT_BODY_BYTES)
async def preview_import(
    ctx: WriteContext,
    file: Annotated[UploadFile, File()],
    collection_id: Annotated[str | None, Form(max_length=64)] = None,
) -> ImportPreview:
    """The file's columns with a guessed type each, and its first rows."""
    await _flag(ctx.user_id)
    raw = await read_within_size_limit(file, _IMPORT_MB)
    return await importing.preview(
        ctx.user_id, raw, collection_id, organization_id=ctx.org_id
    )


@router.post(
    "/import",
    operation_id="import_collection_csv",
    dependencies=[Depends(enforce_payment_paywall)],
)
@request_body_limit(_IMPORT_BODY_BYTES)
async def import_csv(
    ctx: WriteContext,
    file: Annotated[UploadFile, File()],
    settings: Annotated[str, Form(max_length=20_000)],
) -> ImportResult:
    """The file's rows written into a new collection or an existing one."""
    await _flag(ctx.user_id)
    try:
        chosen = ImportSettings.model_validate_json(settings)
    except ValidationError:
        raise CollectionError(
            "Those import settings aren't ones the preview gave"
        ) from None
    raw = await read_within_size_limit(file, _IMPORT_MB)
    return await importing.import_csv(
        ctx.user_id, raw, chosen, organization_id=ctx.org_id, team_id=ctx.team_id
    )


@router.post(
    "/keep",
    operation_id="keep_table_as_collection",
    dependencies=[Depends(enforce_payment_paywall)],
)
async def keep_table(body: KeepTable, ctx: WriteContext) -> ImportResult:
    """A table Otto showed, kept as a new collection."""
    await _flag(ctx.user_id)
    return await importing.keep_table(
        ctx.user_id,
        body.name,
        body.columns,
        body.rows,
        organization_id=ctx.org_id,
        team_id=ctx.team_id,
    )


async def _flag(user_id: str) -> None:
    if not await is_feature_enabled(Flag.COLLECTIONS, user_id, default=False):
        raise NotFoundError("Not found")
