"""The GitHub App installations a stored connection can reach, so the connect
card can offer "Choose repositories" instead of leaving a new user with a
token that sees nothing."""

import logging
from typing import Annotated

import aiohttp
from fastapi import APIRouter, Depends, HTTPException, Path, Security, status
from pydantic import BaseModel

from backend.api.credential_scope import credential_user_id
from backend.data.entitlement import enforce_payment_paywall
from backend.data.model import Credentials, OAuth2Credentials, is_sdk_default
from backend.integrations.credentials_store import provider_matches
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.oauth.github import (
    GITHUB_CLIENT_ID_KEY,
    is_github_app_token,
)
from backend.integrations.oauth.refresh_failure import OAuthTokenRequestError
from backend.util.request import HTTPClientError, HTTPServerError, Requests
from backend.util.settings import Settings

logger = logging.getLogger(__name__)

router = APIRouter()
creds_manager = IntegrationCredentialsManager()

_INSTALLATIONS_URL = "https://api.github.com/user/installations"
_UNREACHABLE = (HTTPServerError, aiohttp.ClientError, TimeoutError)
_PAGE_SIZE = 100
# A user is never installed on this many accounts; the cap only stops a loop
# if GitHub keeps answering with full pages.
_MAX_PAGES = 10
_RECONNECT = "GitHub didn't accept this connection. Reconnect GitHub and try again."
_THROTTLED = "GitHub is limiting requests right now. Try again in a minute."
_OTHER_APP = "Connect GitHub again to choose this connection's repositories."


def _throttled(response) -> bool:
    """GitHub signals a primary or secondary rate limit with a 429, or a 403
    that carries a retry delay or no requests remaining. A plain 403 is a
    refused credential."""
    if response.status == 429:
        return True
    return response.status == 403 and (
        response.headers.get("retry-after") is not None
        or response.headers.get("x-ratelimit-remaining") == "0"
    )


class GithubInstallation(BaseModel):
    id: int
    # The user or organisation the app is installed on.
    account: str
    # "all" for every repo the account owns, "selected" for a chosen few.
    repository_selection: str


class GithubInstallationsResponse(BaseModel):
    # Where the user installs the app, or changes the repos it can reach;
    # None when this server isn't set up with a GitHub App.
    install_url: str | None
    # False for a personal token or an OAuth App, which have no installs, and on
    # a server without a GitHub App.
    is_app_connection: bool
    installations: list[GithubInstallation]


def install_url(slug: str) -> str | None:
    slug = slug.strip().strip("/")
    return f"https://github.com/apps/{slug}/installations/new" if slug else None


@router.get(
    "/credentials/{cred_id}/installations",
    summary="List the GitHub App installations a connection can reach",
    operation_id="getV1ListGithubInstallations",
    # It calls GitHub, so an account without a plan is stopped here too.
    dependencies=[Depends(enforce_payment_paywall)],
)
async def list_github_installations(
    cred_id: Annotated[str, Path(title="The GitHub credential to list with")],
    user_id: Annotated[str, Security(credential_user_id)],
) -> GithubInstallationsResponse:
    url = install_url(Settings().secrets.github_app_slug)
    if url is None:
        return GithubInstallationsResponse(
            install_url=None, is_app_connection=False, installations=[]
        )
    credential = await _github_credential(user_id, cred_id)
    if not is_github_app_token(credential):
        return GithubInstallationsResponse(
            install_url=url, is_app_connection=False, installations=[]
        )
    assert isinstance(credential, OAuth2Credentials)
    # The install page is the configured app's; installing it would change
    # nothing that a token from another app can reach.
    issuer = credential.metadata.get(GITHUB_CLIENT_ID_KEY)
    if issuer != Settings().secrets.github_client_id:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=_OTHER_APP)
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {credential.access_token.get_secret_value()}",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    items: list[dict] = []
    for page in range(1, _MAX_PAGES + 1):
        try:
            response = await Requests(raise_for_status=False).get(
                _INSTALLATIONS_URL,
                headers=headers,
                params={"per_page": str(_PAGE_SIZE), "page": str(page)},
            )
        except _UNREACHABLE as e:
            logger.warning(f"GitHub is unreachable: {type(e).__name__}")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="GitHub isn't answering right now. Try again in a minute.",
            )
        if _throttled(response):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=_THROTTLED
            )
        if response.status in (401, 403):
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=_RECONNECT)
        if not response.ok:
            logger.warning(f"GitHub refused to list installations ({response.status})")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Couldn't load your GitHub installations. Try again.",
            )
        body = response.json()
        batch = body.get("installations", [])
        items.extend(batch)
        total = body.get("total_count")
        if len(batch) < _PAGE_SIZE or (isinstance(total, int) and len(items) >= total):
            break
    return GithubInstallationsResponse(
        install_url=url,
        is_app_connection=True,
        installations=[
            GithubInstallation(
                id=int(item["id"]),
                account=str((item.get("account") or {}).get("login") or "unknown"),
                repository_selection=str(item.get("repository_selection") or "all"),
            )
            for item in items
            if item.get("id") is not None
        ],
    )


async def _github_credential(user_id: str, cred_id: str) -> Credentials:
    try:
        credential = (
            None
            if is_sdk_default(cred_id)
            else await creds_manager.get(user_id, cred_id)
        )
    except HTTPClientError as e:
        if e.status_code in (403, 429):
            # Throttled, not refused: reconnecting would not help.
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=_THROTTLED
            )
        # Refreshing the token failed: GitHub no longer accepts this sign-in.
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=_RECONNECT)
    except OAuthTokenRequestError:
        # GitHub reports refresh failures in a 200 body, not as HTTPClientError.
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=_RECONNECT)
    except _UNREACHABLE:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="GitHub isn't answering right now. Try again in a minute.",
        )
    if credential is None or not provider_matches(credential.provider, "github"):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Connection not found"
        )
    return credential
