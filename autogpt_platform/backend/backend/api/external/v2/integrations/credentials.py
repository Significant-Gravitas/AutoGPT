"""
V2 External API - Credential CRUD Endpoints

Provides endpoints for managing integration credentials.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Optional
from uuid import uuid4

from autogpt_libs.auth.permissions import OrgAction, TeamAction
from fastapi import APIRouter, Body, Depends, HTTPException, Query, Security
from prisma.enums import APIKeyPermission
from pydantic import SecretStr
from starlette import status

from backend.api.features.integrations.router import delete_and_revoke_credentials
from backend.data.model import (
    APIKeyCredentials,
    HostScopedCredentials,
    UserPasswordCredentials,
    is_sdk_default,
)
from backend.data.tenancy import (
    live_resource_access_barrier,
    live_resource_permission_barrier,
)
from backend.integrations.credential_input import (
    InvalidCredentialInputError,
    normalize_user_supplied_credentials,
)
from backend.integrations.credential_scope import credential_scope
from backend.integrations.credentials_store import is_system_credential
from backend.integrations.providers import ProviderName
from backend.util.exceptions import InvalidInputError, NeedConfirmation
from backend.util.product_analytics import track_integration_connected

from ..models import CredentialCreateRequest, CredentialInfo
from ..pagination import Page, PageRequest, page_request
from ..tenancy import TenantContext, require_paid_permission, require_permission
from .helpers import creds_manager

logger = logging.getLogger(__name__)

credentials_router = APIRouter()


@asynccontextmanager
async def _credential_view(auth: TenantContext) -> AsyncIterator[None]:
    """A read of the connections the credential's owner keeps in the
    organization it acts in (`credential_scope`), as v1 reads them."""
    async with live_resource_access_barrier(
        auth.user_id, auth.organization_id, auth.team_id_restriction, "view"
    ) as allowed:
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Credential metadata access was revoked",
            )
        with credential_scope(auth.organization_id):
            yield


@asynccontextmanager
async def _credential_action(auth: TenantContext) -> AsyncIterator[None]:
    """A change to those connections with a key or a connected app, by a role that
    manages them there (`MANAGE_CREDENTIALS`). In the app a person needs no role
    to disconnect their own."""
    async with live_resource_permission_barrier(
        auth.user_id,
        auth.organization_id,
        auth.team_id_restriction,
        OrgAction.MANAGE_CREDENTIALS,
        TeamAction.MANAGE_CREDENTIALS,
    ) as allowed:
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Credential management access was revoked",
            )
        with credential_scope(auth.organization_id):
            yield


@credentials_router.get(
    path="/credentials",
    summary="List integration credentials",
    operation_id="listIntegrationCredentials",
)
async def list_credentials(
    provider: Optional[str] = Query(
        default=None,
        description="Filter by provider name (e.g., 'github', 'google')",
    ),
    page: PageRequest = Depends(page_request),
    auth: TenantContext = Security(
        require_permission(APIKeyPermission.READ_INTEGRATIONS)
    ),
) -> Page[CredentialInfo]:
    """List integration credentials for the authenticated user."""
    async with _credential_view(auth):
        credentials = await creds_manager.store.get_all_creds(auth.user_id)

    if provider:
        credentials = [c for c in credentials if c.provider.lower() == provider.lower()]

    return page.slice([CredentialInfo.from_internal(c) for c in credentials])


@credentials_router.post(
    path="/credentials",
    summary="Create integration credential",
    operation_id="createIntegrationCredential",
    status_code=status.HTTP_201_CREATED,
)
async def create_credential(
    request: Annotated[CredentialCreateRequest, Body(discriminator="type")],
    auth: TenantContext = Security(
        require_paid_permission(APIKeyPermission.MANAGE_INTEGRATIONS)
    ),
) -> CredentialInfo:
    """
    Create a new integration credential.

    Supports `api_key`, `user_password`, and `host_scoped` credential types.
    OAuth credentials must be set up through the web UI.
    """
    cred_id = str(uuid4())

    if request.type == "api_key":
        credentials = APIKeyCredentials(
            id=cred_id,
            provider=request.provider,
            title=request.title,
            api_key=SecretStr(request.api_key),
            expires_at=(
                int(request.expires_at.timestamp()) if request.expires_at else None
            ),
        )
    elif request.type == "user_password":
        credentials = UserPasswordCredentials(
            id=cred_id,
            provider=request.provider,
            title=request.title,
            username=SecretStr(request.username),
            password=SecretStr(request.password),
            scope=request.scope,
        )
    else:
        credentials = HostScopedCredentials(
            id=cred_id,
            provider=request.provider,
            title=request.title,
            host=request.host,
            headers={k: SecretStr(v) for k, v in request.headers.items()},
        )

    try:
        normalize_user_supplied_credentials(credentials)
    except InvalidCredentialInputError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(e)
        )

    async with _credential_action(auth):
        try:
            await creds_manager.create(auth.user_id, credentials)
        except InvalidInputError as e:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
        except Exception:
            logger.exception("Failed to store credentials")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to store credentials",
            )
    track_integration_connected(
        user_id=auth.user_id,
        provider=credentials.provider,
        credential_type=credentials.type,
        method="manual",
        surface="api",
    )
    return CredentialInfo.from_internal(credentials)


@credentials_router.delete(
    path="/credentials/{credential_id}",
    summary="Delete integration credential",
    operation_id="deleteIntegrationCredential",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_credential(
    credential_id: str,
    force: Annotated[
        bool,
        Query(
            description=(
                "Delete even if a trigger registered with this credential is "
                "still used by an agent; the trigger stops firing"
            ),
        ),
    ] = False,
    auth: TenantContext = Security(
        require_permission(APIKeyPermission.DELETE_INTEGRATIONS)
    ),
) -> None:
    """
    Delete an integration credential.

    Webhooks registered with it are removed, and OAuth tokens are revoked at
    the provider. While an agent still uses one of those webhooks the request
    is refused with 409 unless `force=true`. A key limited to a team gets a 403
    while a trigger outside that team uses the credential.

    Platform-provided credentials cannot be deleted. Any agents using this
    credential will fail on their next run.
    """
    # A refused SDK default is not usable by anyone, so it is not there to find.
    # The platform's own keys (system credentials, including runnable SDK
    # defaults) and AutoGPT-managed ones are, and refusing says so.
    if is_system_credential(credential_id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Platform-managed credentials cannot be deleted",
        )
    if is_sdk_default(credential_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Credential #{credential_id} not found",
        )

    async with _credential_action(auth):
        existing = await creds_manager.store.get_creds_by_id(
            user_id=auth.user_id, credentials_id=credential_id
        )
        if not existing:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Credential #{credential_id} not found",
            )
        if is_system_credential(credential_id) or existing.is_managed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Platform-managed credentials cannot be deleted",
            )

        try:
            await delete_and_revoke_credentials(
                auth.user_id,
                existing,
                ProviderName(existing.provider),
                force=force,
                only_team=auth.team_id_restriction,
            )
        except NeedConfirmation as e:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"{e}. Pass force=true to delete it anyway.",
            )
