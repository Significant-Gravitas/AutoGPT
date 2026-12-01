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
    every grant that carries it."""
    sent = request.model_fields_set
    data: OAuthApplicationUpdateInput = {}
    if "name" in sent and request.name is not None:
        data["name"] = request.name
    if "description" in sent:
        data["description"] = request.description
    if "redirect_uris" in sent and request.redirect_uris is not None:
        data["redirectUris"] = {"set": request.redirect_uris}
    if "scopes" in sent and request.scopes is not None:
        data["scopes"] = {"set": request.scopes}
    if "is_active" in sent and request.is_active is not None:
        data["isActive"] = request.is_active
    row = await OAuthApplication.prisma().update(
        where={"id": app_id}, data=data, include={"Owner": True}
    )
    if row is None:
        raise NotFoundError(f"OAuth app {app_id} not found")
    if "scopes" in sent:
        await _end_grants_beyond_the_apps_scopes(row)
    return to_admin_oauth_app(row)


async def _end_grants_beyond_the_apps_scopes(app: OAuthApplication) -> None:
    """Revoke the tokens, and drop the unspent codes, that carry a scope the
    app may no longer request. A token is checked against its own scopes and a
    refresh renews them, so without this a grant made before the scope was
    taken away would keep it. Goes by what the app allows now, not by what
    this edit removed, so running it again finishes one that was cut short."""
    not_allowed = [scope for scope in APIKeyPermission if scope not in app.scopes]
    if not not_allowed:
        return
    now = datetime.now(timezone.utc)
    access = await OAuthAccessToken.prisma().update_many(
        where={
            "applicationId": app.id,
            "revokedAt": None,
            "scopes": {"has_some": not_allowed},
        },
        data={"revokedAt": now},
    )
    refresh = await OAuthRefreshToken.prisma().update_many(
        where={
            "applicationId": app.id,
            "revokedAt": None,
            "scopes": {"has_some": not_allowed},
        },
        data={"revokedAt": now},
    )
    codes = await OAuthAuthorizationCode.prisma().delete_many(
        where={
            "applicationId": app.id,
            "usedAt": None,
            "scopes": {"has_some": not_allowed},
        }
    )
    if access or refresh or codes:
        logger.info(
            f"App {app.id}: its scopes were narrowed; revoked {access} access and "
            f"{refresh} refresh tokens and dropped {codes} unspent codes"
        )


async def delete_oauth_app(app_id: str) -> AdminOAuthApp:
    """Delete an app with its codes and tokens; returns the app as it was."""
    row = await OAuthApplication.prisma().delete(
        where={"id": app_id}, include={"Owner": True}
    )
    if row is None:
        raise NotFoundError(f"OAuth app {app_id} not found")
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
