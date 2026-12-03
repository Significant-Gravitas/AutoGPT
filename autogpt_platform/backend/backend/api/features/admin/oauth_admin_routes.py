"""Admin endpoints for the applications that sign in through AutoGPT's own
OAuth provider, and for the Local PC executor's app in particular.

An app an admin registers is owned by that admin's own account: the owner
comes from ``requires_admin_user``, never from ``get_user_id``, which follows
the impersonation header to the account the admin is acting as.
"""

import logging

from autogpt_libs.auth import requires_admin_user
from autogpt_libs.auth.models import User as AuthUser
from fastapi import APIRouter, Query, Request, Security

from backend.api.features.admin.oauth_admin_db import (
    create_oauth_app,
    delete_oauth_app,
    list_oauth_apps,
    update_oauth_app,
)
from backend.api.features.admin.oauth_admin_mcp import (
    MCPSignInCheck,
    check_mcp_sign_in,
    publishes_sign_in_endpoints,
)
from backend.api.features.admin.oauth_admin_models import (
    AdminOAuthApp,
    AdminOAuthAppList,
    CreateOAuthAppRequest,
    LocalExecutorRegistration,
    RegisteredOAuthApp,
    UpdateOAuthAppRequest,
)
from backend.api.features.local_executor.oauth_app import (
    RegistrationCheck,
    check_local_executor_oauth_app,
    ensure_local_executor_oauth_app,
)
from backend.util.models import MAX_PAGE

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/admin",
    tags=["oauth", "admin"],
    dependencies=[Security(requires_admin_user)],
)


@router.get("/apps", summary="List OAuth apps")
async def get_oauth_apps(
    page: int = Query(1, ge=1, le=MAX_PAGE),
    page_size: int = Query(20, ge=1, le=100),
    search: str | None = Query(
        None,
        max_length=200,
        description="Matches name, client ID or description.",
    ),
) -> AdminOAuthAppList:
    """Every OAuth app, newest first. Admin-only."""
    return await list_oauth_apps(page=page, page_size=page_size, search=search)


@router.post(
    "/apps",
    summary="Register OAuth app",
    status_code=201,
    responses={409: {"description": "The client ID is already taken"}},
)
async def post_oauth_app(
    request: CreateOAuthAppRequest,
    admin: AuthUser = Security(requires_admin_user),
) -> RegisteredOAuthApp:
    """Register an app owned by the calling admin. The response is the only
    place a confidential app's secret appears. 409 for a taken client ID.
    Admin-only."""
    app = await create_oauth_app(request, owner_id=admin.user_id)
    logger.info(
        f"Admin {admin.user_id} registered OAuth app {app.id} "
        f"(client {app.client_id}, public={app.is_public})"
    )
    return app


@router.patch(
    "/apps/{app_id}",
    summary="Update OAuth app",
    responses={404: {"description": "No app with this ID"}},
)
async def patch_oauth_app(
    app_id: str,
    request: UpdateOAuthAppRequest,
    admin: AuthUser = Security(requires_admin_user),
) -> AdminOAuthApp:
    """Change an app's name, description, redirect URIs, scopes or whether it
    is on. Admin-only."""
    app = await update_oauth_app(app_id, request)
    logger.info(
        f"Admin {admin.user_id} updated OAuth app {app.id} "
        f"(client {app.client_id}): {', '.join(sorted(request.model_fields_set))}"
    )
    return app


@router.delete(
    "/apps/{app_id}",
    summary="Delete OAuth app",
    status_code=204,
    responses={404: {"description": "No app with this ID"}},
)
async def remove_oauth_app(
    app_id: str,
    admin: AuthUser = Security(requires_admin_user),
) -> None:
    """Delete an app, with every code and token issued to it. Admin-only."""
    app = await delete_oauth_app(app_id)
    logger.info(
        f"Admin {admin.user_id} deleted OAuth app {app.id} (client {app.client_id})"
    )


@router.get("/local-executor", summary="Check Local PC executor OAuth app")
async def get_local_executor_oauth_app() -> RegistrationCheck:
    """Whether this deployment can sign a computer in, and if not, why.
    Changes nothing. Admin-only."""
    return await check_local_executor_oauth_app()


@router.post("/local-executor", summary="Register Local PC executor OAuth app")
async def post_local_executor_oauth_app(
    admin: AuthUser = Security(requires_admin_user),
) -> LocalExecutorRegistration:
    """Register the executor's app, owned by the calling admin, unless it is
    already there; an existing row is never changed. Admin-only."""
    outcome = await ensure_local_executor_oauth_app(admin.user_id)
    check = await check_local_executor_oauth_app()
    if outcome == "created":
        logger.info(
            f"Admin {admin.user_id} registered the Local PC executor's OAuth app "
            f"(client {check.client_id})"
        )
    return LocalExecutorRegistration(**check.model_dump(), outcome=outcome)


@router.get("/mcp", summary="Check MCP sign-in")
async def get_mcp_sign_in(request: Request) -> MCPSignInCheck:
    """Whether an MCP client can sign in to this deployment's MCP server with
    OAuth, and through which apps. Changes nothing. Admin-only."""
    return await check_mcp_sign_in(
        endpoints_published=publishes_sign_in_endpoints(request.app)
    )
