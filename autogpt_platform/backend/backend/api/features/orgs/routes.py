"""Organization management API routes."""

import asyncio
import logging
import mimetypes
import os
from collections.abc import AsyncIterator, Iterator
from datetime import datetime
from typing import IO, Annotated

from autogpt_libs.auth import get_user_id, requires_org_permission, requires_user
from autogpt_libs.auth.models import RequestContext
from autogpt_libs.auth.permissions import OrgAction, check_org_permission
from fastapi import APIRouter, Depends, HTTPException, Query, Security, UploadFile
from fastapi.responses import StreamingResponse
from prisma.models import OrgCustomerSetup

from backend.api.features.store import exceptions as store_exceptions
from backend.api.features.store import media as store_media
from backend.api.features.store import submission_media
from backend.api.live_auth import (
    require_live_org_role,
    requires_live_org_permission,
    requires_live_spend_view,
)
from backend.api.org_rollout import org_rollout_cleanup
from backend.data import org_spend
from backend.data.entitlement import covering_org_to_open, is_user_paywalled
from backend.data.spend_view import SpendView
from backend.data.tenancy import live_org_context_barrier, live_org_permission_barrier
from backend.util.settings import Settings

from . import db as org_db
from . import member_removal
from .customer_setup_creation import setup_awaiting_creation
from .model import (
    CreateAliasRequest,
    CreateOrgRequest,
    DefaultOrgResponse,
    OrgAliasResponse,
    OrgMemberResponse,
    OrgResponse,
    TeamPlanRefusal,
    TransferOwnershipRequest,
    UpdateMemberRequest,
    UpdateOrgData,
    UpdateOrgRequest,
    WaitingPlanTerms,
)
from .rollout import (
    org_collaboration_enabled,
    org_creation_enabled,
    require_org_collaboration,
    require_org_creation,
)

logger = logging.getLogger(__name__)

router = APIRouter()


def _stream_open_file(file: IO[bytes]) -> Iterator[bytes]:
    try:
        while chunk := file.read(64 * 1024):
            yield chunk
    finally:
        file.close()


def _verify_org_path(ctx: RequestContext, org_id: str) -> None:
    """Ensure the authenticated user's active org matches the path parameter.

    Prevents authorization bypass where a user sends X-Org-Id for org A
    but targets org B in the URL path.
    """
    if ctx.org_id != org_id:
        raise HTTPException(403, detail="Not a member of this organization")


@router.post(
    "",
    summary="Create organization",
    tags=["orgs"],
    responses={409: {"model": TeamPlanRefusal, "description": "Nothing was created"}},
    dependencies=[Security(requires_user)],
)
async def create_org(
    request: CreateOrgRequest,
    user_id: Annotated[str, Security(get_user_id)],
) -> OrgResponse:
    """Create a team organization owned by the caller. Needs organizations
    turned on for the caller's own account, not only inherited access."""
    needs_grant = await require_org_creation(user_id)
    return await org_db.create_org(
        name=request.name,
        slug=request.slug,
        user_id=user_id,
        description=request.description,
        needs_grant=needs_grant,
        for_team_plan=request.for_team_plan,
        team_plan_version=request.team_plan_version,
    )


@router.get(
    "",
    summary="List user organizations",
    tags=["orgs"],
    dependencies=[Security(requires_user)],
)
async def list_orgs(
    user_id: Annotated[str, Security(get_user_id)],
) -> list[OrgResponse]:
    orgs = await org_db.list_user_orgs(user_id)
    # A personal-only list is returned without asking the gate, so the common
    # case reads nothing more.
    if all(org.is_personal for org in orgs):
        return orgs
    if await org_collaboration_enabled(user_id):
        return orgs
    return [org for org in orgs if org.is_personal]


@router.get(
    "/default",
    summary="Get personal organization context",
    tags=["orgs"],
    dependencies=[Security(requires_user)],
)
async def get_default_org(
    user_id: Annotated[str, Security(get_user_id)],
) -> DefaultOrgResponse:
    """The caller's personal organization with its default team
    (``default_team``), whether the caller may create or convert
    organizations (``can_create_organization``), and the organization whose
    plan covers them (``covering_org_id``), where a device with no workspace
    saved opens them instead of a personal one that would ask for a plan."""
    personal = await org_db.get_personal_org_context(user_id)
    if personal is None:
        raise HTTPException(503, detail="Personal workspace is temporarily unavailable")
    org, default_team = personal
    can_create, covering = await asyncio.gather(
        org_creation_enabled(user_id), _covering_org_id(user_id, org.id)
    )
    # One read by an indexed column for an account that may create, and none for
    # anyone else: this answers every page load.
    is_ready, setup = await _team_plan_ready(user_id) if can_create else (False, None)
    is_waiting: bool | None = False
    if covering is None:
        is_waiting = await _meets_the_paywall(user_id, org.id) if is_ready else is_ready
    return DefaultOrgResponse(
        **org.model_dump(),
        default_team=default_team,
        can_create_organization=can_create,
        covering_org_id=covering,
        team_plan_ready=is_ready,
        team_plan_waiting=is_waiting,
        team_plan_organization_name=setup.organizationName if setup else None,
        team_plan_about=setup.about if setup else None,
        team_plan_terms=WaitingPlanTerms.of(setup) if setup else None,
    )


async def _team_plan_ready(user_id: str) -> tuple[bool | None, OrgCustomerSetup | None]:
    """Whether a team plan starts with the organization *user_id* creates next,
    and which; None when it can't be read."""
    try:
        setup = await setup_awaiting_creation(user_id)
        return setup is not None, setup
    except Exception:
        logger.warning(
            f"Could not read whether a plan waits for user {user_id[:8]}",
            exc_info=True,
        )
        return None, None


async def _meets_the_paywall(user_id: str, personal_org_id: str) -> bool | None:
    """Whether *user_id*'s personal organization would ask them for a plan;
    None when it can't be read."""
    try:
        return await is_user_paywalled(user_id, personal_org_id)
    except Exception:
        logger.warning(
            f"Could not read whether user {user_id[:8]} meets the paywall",
            exc_info=True,
        )
        return None


async def _covering_org_id(user_id: str, personal_org_id: str) -> str | None:
    """The covering organization to open, or None: with organizations off,
    where the API refuses any organization but the caller's own (and a
    personal account asks nothing more of the database), or when it can't be
    read. The device then opens the personal workspace, as with no cover."""
    try:
        if not await org_collaboration_enabled(user_id):
            return None
        return await covering_org_to_open(user_id, personal_org_id)
    except Exception:
        logger.warning(
            f"Could not read which organization covers user {user_id[:8]}",
            exc_info=True,
        )
        return None


@router.get(
    "/{org_id}",
    summary="Get organization details",
    tags=["orgs"],
)
async def get_org(
    org_id: str,
    ctx: Annotated[
        RequestContext,
        requires_live_org_permission(OrgAction.VIEW_ORG),
    ],
) -> OrgResponse:
    await require_org_collaboration(ctx.user_id)
    if ctx.org_id != org_id:
        raise HTTPException(403, detail="Not a member of this organization")
    return await org_db.get_org(org_id)


@router.patch(
    "/{org_id}",
    summary="Update organization",
    tags=["orgs"],
)
async def update_org(
    org_id: str,
    request: UpdateOrgRequest,
    ctx: Annotated[
        RequestContext,
        Security(requires_org_permission(OrgAction.RENAME_ORG)),
    ],
) -> OrgResponse:
    await require_org_collaboration(ctx.user_id)
    _verify_org_path(ctx, org_id)
    return await org_db.update_org(
        org_id,
        UpdateOrgData(
            name=request.name,
            slug=request.slug,
            description=request.description,
            memory_hold_buffer=request.memory_hold_buffer,
            members_computers_allowed=request.members_computers_allowed,
            members_screens_allowed=request.members_screens_allowed,
        ),
        actor_user_id=ctx.user_id,
    )


_AVATAR_ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
# As for a person's or an expert's picture (`store_media.upload_media`).
_AVATAR_MAX_BYTES = 5 * 1024 * 1024
_AVATAR_EXTENSIONS_BY_CONTENT_TYPE = {
    "image/jpeg": {".jpg", ".jpeg"},
    "image/png": {".png"},
    "image/gif": {".gif"},
    "image/webp": {".webp"},
}


async def _require_org_avatar_access(
    org_id: str,
    user_id: Annotated[str, Security(get_user_id)],
) -> AsyncIterator[None]:
    await require_org_collaboration(user_id)
    async with live_org_permission_barrier(
        user_id, org_id, OrgAction.VIEW_ORG
    ) as allowed:
        if not allowed:
            raise HTTPException(403, detail="Not a member of this organization")
        yield


@router.post(
    "/{org_id}/avatar",
    summary="Upload organization avatar",
    tags=["orgs"],
)
async def upload_org_avatar(
    org_id: str,
    file: UploadFile,
    ctx: Annotated[
        RequestContext,
        Security(requires_org_permission(OrgAction.RENAME_ORG)),
    ],
) -> OrgResponse:
    """Upload an avatar image for the organization and persist its URL.

    The storage path is derived server-side from the verified org id; the
    client-supplied filename is only used for extension validation.
    """
    await require_org_collaboration(ctx.user_id)
    _verify_org_path(ctx, org_id)
    async with live_org_context_barrier(ctx.user_id, org_id) as live_ctx:
        require_live_org_role(live_ctx, OrgAction.RENAME_ORG)
        if file.content_type not in store_media.ALLOWED_IMAGE_TYPES:
            raise HTTPException(
                400,
                detail=(
                    "Avatar must be an image; allowed content types: "
                    f"{', '.join(sorted(store_media.ALLOWED_IMAGE_TYPES))}"
                ),
            )
        extension = os.path.splitext(file.filename or "")[1].lower()
        if extension not in _AVATAR_ALLOWED_EXTENSIONS:
            raise HTTPException(
                400,
                detail=(
                    "Avatar file extension must be one of: "
                    f"{', '.join(sorted(_AVATAR_ALLOWED_EXTENSIONS))}"
                ),
            )
        if extension not in _AVATAR_EXTENSIONS_BY_CONTENT_TYPE[file.content_type]:
            raise HTTPException(
                400,
                detail="Avatar file extension does not match its content type",
            )
        if file.size is not None and file.size > _AVATAR_MAX_BYTES:
            raise HTTPException(413, detail="An avatar must be 5 MB or smaller.")

        try:
            avatar_url = await store_media.upload_media(
                user_id=ctx.user_id, file=file, organization_id=org_id
            )
        except store_exceptions.MediaUploadError as e:
            raise HTTPException(400, detail=str(e)) from e

    return await org_db.update_org(
        org_id,
        UpdateOrgData(avatar_url=avatar_url),
        actor_user_id=ctx.user_id,
    )


@router.get(
    "/{org_id}/avatar/{filename}",
    summary="Get organization avatar",
    tags=["orgs"],
    response_class=StreamingResponse,
    dependencies=[Depends(_require_org_avatar_access)],
)
async def get_org_avatar(
    org_id: str,
    filename: str,
) -> StreamingResponse:
    normalized_org_id = org_id.replace("\\", "/")
    safe_org_id = os.path.basename(normalized_org_id)
    normalized_filename = filename.replace("\\", "/")
    safe_filename = os.path.basename(normalized_filename)
    if (
        not safe_org_id
        or safe_org_id != normalized_org_id
        or not safe_filename
        or safe_filename != normalized_filename
    ):
        raise HTTPException(404, detail="Avatar not found")
    extension = os.path.splitext(safe_filename)[1].lower()
    if extension not in _AVATAR_ALLOWED_EXTENSIONS:
        raise HTTPException(404, detail="Avatar not found")
    body: AsyncIterator[bytes] | Iterator[bytes]
    bucket_name = store_media.org_avatar_bucket(Settings().config)
    if bucket_name is not None:
        storage_path = f"orgs/{safe_org_id}/images/{safe_filename}"
        size = await _stored_avatar_size(bucket_name, storage_path)
        body = submission_media.stream_object(bucket_name, storage_path)
    else:
        media_root = store_media.get_local_media_root()
        path = os.path.realpath(
            os.path.join(media_root, "orgs", safe_org_id, "images", safe_filename)
        )
        if not path.startswith(os.path.join(media_root, "")):
            raise HTTPException(404, detail="Avatar not found")
        if not os.path.isfile(path):
            raise HTTPException(404, detail="Avatar not found")
        try:
            file = open(path, "rb")
        except OSError as error:
            raise HTTPException(404, detail="Avatar not found") from error
        size = os.fstat(file.fileno()).st_size
        body = _stream_open_file(file)
    return StreamingResponse(
        body,
        media_type=mimetypes.guess_type(safe_filename)[0],
        headers={
            "Cache-Control": "private, no-store",
            "Content-Length": str(size),
        },
    )


async def _stored_avatar_size(bucket_name: str, storage_path: str) -> int:
    """The size of an avatar kept in a bucket (`store_media.org_avatar_bucket`);
    404 when it is not there."""
    try:
        metadata = await submission_media.object_metadata(bucket_name, storage_path)
        return int(str(metadata["size"]))
    except (FileNotFoundError, KeyError, ValueError) as error:
        raise HTTPException(404, detail="Avatar not found") from error


@router.delete(
    "/{org_id}",
    summary="Delete organization",
    tags=["orgs"],
    status_code=204,
)
@org_rollout_cleanup
async def delete_org(
    org_id: str,
    ctx: Annotated[
        RequestContext,
        Security(requires_org_permission(OrgAction.DELETE_ORG)),
    ],
) -> None:
    _verify_org_path(ctx, org_id)
    await org_db.delete_org(org_id, actor_user_id=ctx.user_id)


# --- Members ---

# A member joins only by accepting an invitation (invitation_routes.py).


@router.get(
    "/{org_id}/members",
    summary="List organization members",
    tags=["orgs"],
)
async def list_members(
    org_id: str,
    ctx: Annotated[
        RequestContext,
        requires_live_org_permission(OrgAction.VIEW_ORG),
    ],
) -> list[OrgMemberResponse]:
    await require_org_collaboration(ctx.user_id)
    if ctx.org_id != org_id:
        raise HTTPException(403, detail="Not a member of this organization")
    return await org_db.list_org_members(org_id, ctx.user_id)


@router.patch(
    "/{org_id}/members/{uid}",
    summary="Update member role",
    tags=["orgs"],
)
async def update_member(
    org_id: str,
    uid: str,
    request: UpdateMemberRequest,
    ctx: Annotated[
        RequestContext,
        Security(requires_org_permission(OrgAction.MANAGE_MEMBERS)),
    ],
) -> OrgMemberResponse:
    await require_org_collaboration(ctx.user_id)
    _verify_org_path(ctx, org_id)
    if request.is_billing_manager is not None and not check_org_permission(
        ctx, OrgAction.MANAGE_BILLING
    ):
        raise HTTPException(
            403, detail=f"Missing org permission: {OrgAction.MANAGE_BILLING.value}"
        )
    if uid == ctx.user_id:
        raise HTTPException(400, detail="You cannot change your own organization role")
    return await org_db.update_org_member(
        org_id=org_id,
        user_id=uid,
        is_admin=request.is_admin,
        is_billing_manager=request.is_billing_manager,
        requesting_user_id=ctx.user_id,
    )


@router.delete(
    "/{org_id}/members/{uid}",
    summary="Remove member from organization",
    tags=["orgs"],
    status_code=204,
)
@org_rollout_cleanup
async def remove_member(
    org_id: str,
    uid: str,
    ctx: Annotated[
        RequestContext,
        Security(requires_org_permission(OrgAction.MANAGE_MEMBERS)),
    ],
) -> None:
    if uid == ctx.user_id:
        raise HTTPException(
            400, detail="You cannot remove yourself from the organization"
        )
    _verify_org_path(ctx, org_id)
    await member_removal.remove_org_member(org_id, uid, requesting_user_id=ctx.user_id)


@router.post(
    "/{org_id}/transfer-ownership",
    summary="Transfer organization ownership",
    tags=["orgs"],
)
async def transfer_ownership(
    org_id: str,
    request: TransferOwnershipRequest,
    ctx: Annotated[
        RequestContext,
        Security(requires_org_permission(OrgAction.DELETE_ORG)),
    ],
) -> None:
    await require_org_collaboration(ctx.user_id)
    _verify_org_path(ctx, org_id)
    await org_db.transfer_ownership(org_id, ctx.user_id, request.new_owner_id)


# --- Spend ---


@router.get(
    "/{org_id}/spend",
    summary="Spend by team and person",
    tags=["orgs"],
)
async def get_org_spend(
    org_id: str,
    view: Annotated[SpendView, requires_live_spend_view()],
    from_time: Annotated[datetime | None, Query(alias="from")] = None,
    to_time: Annotated[datetime | None, Query(alias="to")] = None,
) -> org_spend.OrgSpend:
    """Credits spent in the org, by the team each charge was in and the person
    it was for, counting the charges the caller's role covers: every charge
    for the owner, admins and billing managers, their team's and their own for
    a team's admin, their own for anyone else. Charges with no team (work at
    the org's home, legacy personal-org migrations) form the bucket whose
    ``team_id`` is null.
    """
    await require_org_collaboration(view.user_id)
    if view.organization_id != org_id:
        raise HTTPException(403, detail="Not a member of this organization")
    return await org_spend.get_org_spend(view, start_time=from_time, end_time=to_time)


# --- Aliases ---


@router.get(
    "/{org_id}/aliases",
    summary="List organization aliases",
    tags=["orgs"],
)
async def list_aliases(
    org_id: str,
    ctx: Annotated[
        RequestContext,
        requires_live_org_permission(OrgAction.VIEW_ORG),
    ],
) -> list[OrgAliasResponse]:
    await require_org_collaboration(ctx.user_id)
    if ctx.org_id != org_id:
        raise HTTPException(403, detail="Not a member of this organization")
    return await org_db.list_org_aliases(org_id)


@router.post(
    "/{org_id}/aliases",
    summary="Create organization alias",
    tags=["orgs"],
)
async def create_alias(
    org_id: str,
    request: CreateAliasRequest,
    ctx: Annotated[
        RequestContext,
        Security(requires_org_permission(OrgAction.RENAME_ORG)),
    ],
) -> OrgAliasResponse:
    await require_org_collaboration(ctx.user_id)
    _verify_org_path(ctx, org_id)
    return await org_db.create_org_alias(org_id, request.alias_slug, ctx.user_id)
