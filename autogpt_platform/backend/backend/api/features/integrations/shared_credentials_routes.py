"""Routes for the connections a team or an organization owns.

A member lists and reads the connections they may use. A team's admins add
and remove the team's, as do the organization's owner and admins who are in the
team, and those two the organization's; each gives one of their own connections
where they may add one. The organization's owner and admins may also remove a
team's connection without joining the team, but not use it. Who may do what, and what these
rows are, is in `backend.data.shared_credential_access`.
"""

import logging
from typing import Annotated, Literal

from autogpt_libs.auth import RequestContext, get_request_context
from fastapi import APIRouter, Depends, HTTPException, Path, Query, Security, status
from prisma.enums import CredentialOwnerType
from pydantic import BaseModel, Field

from backend.api.features.integrations.router import (
    CredentialsDeletionResponse,
    CredentialsMetaResponse,
    check_new_credentials,
    creds_manager,
    revoke_provider_tokens,
    to_meta_response,
)
from backend.api.features.integrations.sign_in_scopes import (
    SignInScopes,
    shared_sign_in_scopes,
)
from backend.api.org_rollout import org_rollout_cleanup
from backend.data import shared_credential_access as access
from backend.data.entitlement import enforce_payment_paywall
from backend.data.model import (
    APIKeyCredentials,
    Credentials,
    HostScopedCredentials,
    UserPasswordCredentials,
    is_sdk_default,
)
from backend.data.shared_credentials import SharedCredential
from backend.integrations.credentials_store import (
    canonical_provider,
    check_storable_size,
    is_system_credential,
    provider_matches,
)
from backend.integrations.creds_manager import notify_credentials_changed
from backend.integrations.providers import ProviderName
from backend.util.exceptions import NeedConfirmation

logger = logging.getLogger(__name__)

router = APIRouter()

CONNECTION_NOT_FOUND = access.NOT_FOUND
# Team ids are UUIDs; anything longer names no team.
TEAM_ID_MAX_LENGTH = 128


class SharedCredentialMeta(CredentialsMetaResponse):
    owner_type: Literal["TEAM", "ORG"] = Field(
        description="Who owns the connection: a team, or the whole organization"
    )
    team_id: str | None = Field(
        description="The team that owns it; null for the organization's own"
    )


class AddSharedCredentialRequest(BaseModel):
    team_id: str | None = Field(
        default=None,
        max_length=TEAM_ID_MAX_LENGTH,
        description="The team the connection is for; null for the organization",
    )
    credentials: Annotated[
        APIKeyCredentials | UserPasswordCredentials | HostScopedCredentials,
        Field(discriminator="type"),
    ]


class GiveCredentialRequest(BaseModel):
    team_id: str | None = Field(
        default=None,
        max_length=TEAM_ID_MAX_LENGTH,
        description="The team to give it to; null for the organization",
    )
    confirm_sign_in: bool = Field(
        default=False,
        description="Give a sign-in, which acts as you at its provider",
    )


class CredentialGivenResponse(BaseModel):
    given: Literal[True] = True
    credential: SharedCredentialMeta


class CredentialGiveNeedsConfirmationResponse(BaseModel):
    given: Literal[False] = False
    need_confirmation: Literal[True] = True
    message: str


@router.get("/shared-credentials", summary="List Shared Credentials")
async def list_shared_credentials(
    ctx: Annotated[RequestContext, Security(get_request_context)],
    team_id: Annotated[
        str | None,
        Query(
            max_length=TEAM_ID_MAX_LENGTH,
            description="The team whose connections to list with the org's",
        ),
    ] = None,
    provider: Annotated[
        ProviderName | None, Query(description="Only this provider's")
    ] = None,
) -> list[SharedCredentialMeta]:
    found = await access.list_usable_shared_credentials(
        ctx.user_id, ctx.org_id, team_id or ctx.team_id
    )
    return [
        to_shared_meta(shared)
        for shared in found
        if provider is None or provider_matches(shared.credentials.provider, provider)
    ]


# Registered before /shared-credentials/{cred_id}, so that it isn't read as an id.
@router.get(
    "/shared-credentials/sign-in-scopes",
    summary="List Shared Sign In Scopes",
    # The sign-in that this prepares is behind the plan too.
    dependencies=[Depends(enforce_payment_paywall)],
)
async def list_shared_sign_in_scopes(
    ctx: Annotated[RequestContext, Security(get_request_context)],
    team_id: Annotated[
        str | None,
        Query(
            max_length=TEAM_ID_MAX_LENGTH,
            description="The team the sign-in is for; left out for the organization",
        ),
    ] = None,
) -> list[SignInScopes]:
    """What a sign-in made for a team, or for the organization, should ask each
    service for. Only for people who may add connections there."""
    return await shared_sign_in_scopes(ctx.user_id, ctx.org_id, team_id)


@router.get("/shared-credentials/{cred_id}", summary="Get Shared Credential")
async def get_shared_credential(
    ctx: Annotated[RequestContext, Security(get_request_context)],
    cred_id: Annotated[str, Path(title="The ID of the connection")],
) -> SharedCredentialMeta:
    shared = await access.get_usable_shared_credential(ctx.user_id, ctx.org_id, cred_id)
    if shared is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=CONNECTION_NOT_FOUND)
    return to_shared_meta(shared)


@router.post(
    "/{provider}/shared-credentials",
    status_code=201,
    summary="Add Shared Credential",
    dependencies=[Depends(enforce_payment_paywall)],
)
async def add_shared_credential(
    ctx: Annotated[RequestContext, Security(get_request_context)],
    provider: Annotated[ProviderName, Path(title="The connection's provider")],
    request: AddSharedCredentialRequest,
) -> SharedCredentialMeta:
    credentials = request.credentials
    check_new_credentials(provider, credentials)
    check_storable_size(credentials)
    shared = await access.add_shared_credential(
        credentials,
        user_id=ctx.user_id,
        organization_id=ctx.org_id,
        team_id=request.team_id,
    )
    return to_shared_meta(shared)


@router.delete("/shared-credentials/{cred_id}", summary="Remove Shared Credential")
# An org whose collaboration access was switched off can still clean up.
@org_rollout_cleanup
async def remove_shared_credential(
    ctx: Annotated[RequestContext, Security(get_request_context)],
    cred_id: Annotated[str, Path(title="The ID of the connection")],
) -> CredentialsDeletionResponse:
    # Who may remove it is settled before taking its lease, so someone who
    # can't never holds up its refresh.
    shared = await access.get_manageable_shared_credential(
        ctx.user_id, ctx.org_id, cred_id
    )
    # Hold it as a token refresh does, so a refresh in flight finishes first
    # and the token revoked below is the one stored last.
    try:
        lease = await creds_manager.shared(ctx.org_id).acquire_lease(
            shared.owner_key, cred_id, refresh=False
        )
    except ValueError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=CONNECTION_NOT_FOUND)
    try:
        await access.remove_shared_credential(
            cred_id, user_id=ctx.user_id, organization_id=ctx.org_id
        )
        tokens_revoked = await _revoke_at_provider(lease.credentials)
    finally:
        await lease.release()
    return CredentialsDeletionResponse(revoked=tokens_revoked)


@router.post("/credentials/{cred_id}/give", summary="Give Credential To Team")
async def give_credential(
    ctx: Annotated[RequestContext, Security(get_request_context)],
    cred_id: Annotated[str, Path(title="The ID of your connection")],
    request: GiveCredentialRequest,
) -> CredentialGivenResponse | CredentialGiveNeedsConfirmationResponse:
    if is_system_credential(cred_id) or is_sdk_default(cred_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=CONNECTION_NOT_FOUND)
    # Hold the connection like a run or a delete does, so its own refresh in
    # flight can't write it back to the person once it's the team's; then the
    # person's list, so a write of another of their connections doesn't
    # rewrite the list it read before the give.
    manager = creds_manager.scoped(ctx.org_id)
    try:
        lease = await manager.acquire_lease(ctx.user_id, cred_id, refresh=False)
    except ValueError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=CONNECTION_NOT_FOUND)
    try:
        async with await manager.store.locked_user_integrations(ctx.user_id):
            shared = await access.give_credential(
                cred_id,
                user_id=ctx.user_id,
                organization_id=ctx.org_id,
                team_id=request.team_id,
                confirm_sign_in=request.confirm_sign_in,
            )
    except NeedConfirmation as confirmation:
        return CredentialGiveNeedsConfirmationResponse(message=str(confirmation))
    finally:
        await lease.release()
    await notify_credentials_changed(ctx.user_id, shared.credentials.provider)
    return CredentialGivenResponse(credential=to_shared_meta(shared))


async def _revoke_at_provider(credentials: Credentials) -> bool | None:
    """Revoke a removed sign-in's tokens at its provider; the connection is
    already gone, so a failure here is logged, not raised. False when the
    revoke failed, so the grant may still be live; None when there was
    nothing to revoke."""
    try:
        # A row stored on Python 3.13 can spell its provider "ProviderName.X".
        return await revoke_provider_tokens(
            ProviderName(canonical_provider(credentials.provider)), credentials
        )
    except Exception as error:
        logger.warning(
            f"Revoking connection #{credentials.id}'s tokens at its provider "
            f"failed ({type(error).__name__})"
        )
        return False


def to_shared_meta(shared: SharedCredential) -> SharedCredentialMeta:
    meta = to_meta_response(shared.credentials)
    return SharedCredentialMeta(
        **meta.model_dump(),
        owner_type="TEAM" if shared.owner_type == CredentialOwnerType.TEAM else "ORG",
        team_id=shared.team_id,
    )
