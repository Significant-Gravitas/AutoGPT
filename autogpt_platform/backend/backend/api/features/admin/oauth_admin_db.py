"""Database access for the admin OAuth application routes.

Admin-wide by design: nothing here filters by user, because every function is
reached only through the admin-gated router in ``oauth_admin_routes``.
"""

import asyncio
import logging
import secrets
import uuid
from datetime import datetime, timezone

from autogpt_libs.api_key.keysmith import APIKeySmith
from prisma.enums import APIKeyPermission
from prisma.errors import UniqueViolationError
from prisma.models import (
    OAuthAccessToken,
    OAuthApplication,
    OAuthAuthorizationCode,
    OAuthRefreshToken,
)
from prisma.types import OAuthApplicationUpdateInput, OAuthApplicationWhereInput

from backend.api.features.admin.oauth_admin_models import (
    AdminOAuthApp,
    AdminOAuthAppList,
    CreateOAuthAppRequest,
    RegisteredOAuthApp,
    UpdateOAuthAppRequest,
)
from backend.api.features.oauth import _delete_app_current_logo_file
from backend.data.auth.oauth import OAuthApplicationInfo
from backend.util.exceptions import ConflictError, NotFoundError
from backend.util.models import Pagination

logger = logging.getLogger(__name__)

# A new app may use the authorization code flow and refresh its tokens.
GRANT_TYPES = ["authorization_code", "refresh_token"]

_keysmith = APIKeySmith()


async def list_oauth_apps(
    page: int, page_size: int, search: str | None
) -> AdminOAuthAppList:
    """Every app, newest first, optionally narrowed by name, client ID or
    description."""
    where = _search_where(search)
    rows = await OAuthApplication.prisma().find_many(
        where=where,
        include={"Owner": True},
        order=[{"createdAt": "desc"}, {"id": "asc"}],
        skip=(page - 1) * page_size,
        take=page_size,
    )
    total = await OAuthApplication.prisma().count(where=where)
    return AdminOAuthAppList(
        apps=[to_admin_oauth_app(row) for row in rows],
        pagination=Pagination(
            total_items=total,
            total_pages=-(-total // page_size),
            current_page=page,
            page_size=page_size,
        ),
    )


async def create_oauth_app(
    request: CreateOAuthAppRequest, owner_id: str
) -> RegisteredOAuthApp:
    """Register an app owned by ``owner_id``. A confidential app's secret is
    returned here and never again; a public app stores a random placeholder
    (the columns can't be empty) and returns none. 409 for a taken client ID."""
    client_id = request.client_id or f"agpt_client_{secrets.token_urlsafe(16)}"
    secret = f"agpt_secret_{secrets.token_urlsafe(32)}"
    # Scrypt takes tens of milliseconds; keep it off the event loop.
    secret_hash, secret_salt = await asyncio.to_thread(_keysmith.hash_key, secret)
    try:
        row = await OAuthApplication.prisma().create(
            data={
                "id": str(uuid.uuid4()),
                "name": request.name,
                "description": request.description,
                "clientId": client_id,
                "clientSecret": secret_hash,
                "clientSecretSalt": secret_salt,
                "redirectUris": request.redirect_uris,
                "grantTypes": GRANT_TYPES,
                "scopes": request.scopes,
                "ownerId": owner_id,
                "isActive": True,
                "isPublic": request.is_public,
            },
            include={"Owner": True},
        )
    except UniqueViolationError:
        raise ConflictError(f"The client ID {client_id!r} is already taken.") from None
    return RegisteredOAuthApp(
        **to_admin_oauth_app(row).model_dump(),
        client_secret=None if request.is_public else secret,
    )


async def update_oauth_app(
    app_id: str, request: UpdateOAuthAppRequest
) -> AdminOAuthApp:
    """Change only the fields the request sent. Taking a scope away also ends
    every grant that carries it, and taking a redirect URI away drops the
    codes waiting to be exchanged there. Both clean-ups go by what the app
    allows and run after every change, so any later save finishes one that
    was cut short."""
    sent = request.model_fields_set
    data: OAuthApplicationUpdateInput = {}
    if "name" in sent and request.name is not None:
        data["name"] = request.name
    if "description" in sent:
        data["description"] = request.description
    if "redirect_uris" in sent and request.redirect_uris is not None:
        data["redirectUris"] = {"set": request.redirect_uris}
    if "is_active" in sent and request.is_active is not None:
        data["isActive"] = request.is_active
    if "scopes" in sent and request.scopes is not None:
        data["scopes"] = {"set": request.scopes}
        # Before the app changes, so an update that fails part-way leaves no
        # grant holding more than the app it was made for.
        await _end_grants_beyond(app_id, request.scopes)
    row = await OAuthApplication.prisma().update(
        where={"id": app_id}, data=data, include={"Owner": True}
    )
    if row is None:
        raise NotFoundError(f"OAuth app {app_id} not found")
    # Again, for a sign-in that finished while the app still allowed more.
    await _end_grants_beyond(app_id, row.scopes)
    # A code waiting to be exchanged at an address the app no longer lists.
    await OAuthAuthorizationCode.prisma().delete_many(
        where={
            "applicationId": app_id,
            "usedAt": None,
            "redirectUri": {"not_in": row.redirectUris},
        }
    )
    return to_admin_oauth_app(row)


async def _end_grants_beyond(app_id: str, allowed: list[APIKeyPermission]) -> None:
    """End every grant of the app that carries a scope outside ``allowed``.

    A token is checked against its own scopes and a refresh renews them, so
    without this a grant made before a scope was taken away would keep it.

    Refresh tokens are ended by family, the way reuse is: a refresh that has
    already claimed its token mints the replacements and then asks whether its
    family was revoked, so the mark reaches a pair minted a moment later. That
    is also why this is not one transaction: its marks would stay hidden from
    such a refresh until the commit. Each statement stands alone instead, and
    the whole of it goes by what the app allows, so running it again finishes
    a run that was cut short."""
    not_allowed = [scope for scope in APIKeyPermission if scope not in allowed]
    if not not_allowed:
        return
    now = datetime.now(timezone.utc)
    carried = await OAuthRefreshToken.prisma().find_many(
        where={
            "applicationId": app_id,
            "familyRevokedAt": None,
            "scopes": {"has_some": not_allowed},
        }
    )
    families = sorted({token.familyId for token in carried})
    refresh = await OAuthRefreshToken.prisma().update_many(
        where={"familyId": {"in": families}},
        data={"revokedAt": now, "familyRevokedAt": now},
    )
    access = await OAuthAccessToken.prisma().update_many(
        where={
            "applicationId": app_id,
            "revokedAt": None,
            "OR": [
                {"scopes": {"has_some": not_allowed}},
                {"refreshFamilyId": {"in": families}},
            ],
        },
        data={"revokedAt": now},
    )
    # Spent ones too: an exchange under way has already marked its code.
    codes = await OAuthAuthorizationCode.prisma().delete_many(
        where={"applicationId": app_id, "scopes": {"has_some": not_allowed}}
    )
    if access or refresh or codes:
        logger.info(
            f"App {app_id}: its scopes were narrowed; revoked {access} access and "
            f"{refresh} refresh tokens and dropped {codes} authorization codes"
        )


async def delete_oauth_app(app_id: str) -> AdminOAuthApp:
    """Delete an app with its codes, tokens and logo file; returns the app as
    it was."""
    row = await OAuthApplication.prisma().delete(
        where={"id": app_id}, include={"Owner": True}
    )
    if row is None:
        raise NotFoundError(f"OAuth app {app_id} not found")
    # The cascade can't reach the logo in the media bucket, and with the row
    # gone nothing else knows where it is.
    await _delete_app_current_logo_file(OAuthApplicationInfo.from_db(row))
    return to_admin_oauth_app(row)


def to_admin_oauth_app(row: OAuthApplication) -> AdminOAuthApp:
    """An app as the admin page shows it, without the secret hash or salt."""
    return AdminOAuthApp(
        id=row.id,
        name=row.name,
        description=row.description,
        client_id=row.clientId,
        redirect_uris=row.redirectUris,
        grant_types=row.grantTypes,
        scopes=row.scopes,
        is_active=row.isActive,
        is_public=row.isPublic,
        created_at=row.createdAt,
        updated_at=row.updatedAt,
        owner_id=row.ownerId,
        owner_email=row.Owner.email if row.Owner else None,
    )


def _search_where(search: str | None) -> OAuthApplicationWhereInput:
    term = (search or "").strip()
    if not term:
        return {}
    return {
        "OR": [
            {"name": {"contains": term, "mode": "insensitive"}},
            {"clientId": {"contains": term, "mode": "insensitive"}},
            {"description": {"contains": term, "mode": "insensitive"}},
        ]
    }
