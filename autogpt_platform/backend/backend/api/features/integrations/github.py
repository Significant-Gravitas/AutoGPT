"""The GitHub App installations a stored connection can reach, so the connect
card can offer "Choose repositories" instead of leaving a new user with a
token that sees nothing."""

import logging
from typing import Annotated

import aiohttp
from autogpt_libs.auth import get_user_id
from fastapi import APIRouter, Depends, HTTPException, Path, Security, status
from pydantic import BaseModel

from backend.copilot.rate_limit import enforce_payment_paywall
from backend.data.model import Credentials, OAuth2Credentials, is_sdk_default
from backend.integrations.credentials_store import provider_matches
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.util.request import HTTPClientError, HTTPServerError, Requests
from backend.util.settings import Settings

logger = logging.getLogger(__name__)

router = APIRouter()
creds_manager = IntegrationCredentialsManager()

_INSTALLATIONS_URL = "https://api.github.com/user/installations"
# GitHub App user tokens start with this; OAuth App and personal tokens do not.
_APP_TOKEN_PREFIX = "ghu_"
_UNREACHABLE = (HTTPServerError, aiohttp.ClientError, TimeoutError)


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
    # False for a personal token or an OAuth App, which have no installs.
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
    user_id: Annotated[str, Security(get_user_id)],
) -> GithubInstallationsResponse:
    url = install_url(Settings().secrets.github_app_slug)
    credential = await _github_credential(user_id, cred_id)
    if not _is_app_token(credential):
        return GithubInstallationsResponse(
            install_url=url, is_app_connection=False, installations=[]
        )
    assert isinstance(credential, OAuth2Credentials)
    try:
        response = await Requests(raise_for_status=False).get(
            _INSTALLATIONS_URL,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {credential.access_token.get_secret_value()}",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            params={"per_page": "100"},
        )
    except _UNREACHABLE as e:
        logger.warning(f"GitHub is unreachable: {type(e).__name__}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="GitHub isn't answering right now. Try again in a minute.",
        )
    if response.status in (401, 403):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="GitHub didn't accept this connection. Reconnect GitHub and "
            "try again.",
        )
    if not response.ok:
        logger.warning(f"GitHub refused to list installations ({response.status})")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Couldn't load your GitHub installations. Try again.",
        )
    return GithubInstallationsResponse(
        install_url=url,
        is_app_connection=True,
        installations=[
            GithubInstallation(
                id=int(item["id"]),
                account=str((item.get("account") or {}).get("login") or "unknown"),
                repository_selection=str(item.get("repository_selection") or "all"),
            )
            for item in response.json().get("installations", [])
            if item.get("id") is not None
        ],
    )


def _is_app_token(credential: Credentials) -> bool:
    return isinstance(credential, OAuth2Credentials) and (
        credential.access_token.get_secret_value().startswith(_APP_TOKEN_PREFIX)
    )


async def _github_credential(user_id: str, cred_id: str) -> Credentials:
    try:
        credential = (
            None
            if is_sdk_default(cred_id)
            else await creds_manager.get(user_id, cred_id)
        )
    except HTTPClientError:
        # Refreshing the token failed: GitHub no longer accepts this sign-in.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="GitHub didn't accept this connection. Reconnect GitHub and "
            "try again.",
        )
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
