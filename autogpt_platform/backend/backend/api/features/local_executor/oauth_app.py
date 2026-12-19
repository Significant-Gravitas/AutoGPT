"""The Local PC executor's OAuth app: what a deployment has to hold for
`autogpt-shim auth` to sign a computer in.

The executor is the public OAuth client named by
``ChatConfig.local_pc_executor_oauth_client_id``. Each deployment registers
it in its own database: the installer through ``register-local-executor-app``
on a self-hosted install, an admin through
``POST /api/internal/oauth/admin/local-executor``, and the preview seed
(``seed-preview-marketplace``) on a preview. All of them write the row defined
here, and ``GET /api/internal/oauth/admin/local-executor`` holds a deployment's row to it.
"""

import asyncio
import functools
import os
import secrets
import uuid
from typing import Literal
from urllib.parse import urlsplit

from autogpt_libs.api_key.keysmith import APIKeySmith
from prisma.enums import APIKeyPermission
from prisma.errors import UniqueViolationError
from prisma.models import OAuthApplication
from pydantic import BaseModel, Field

from backend.copilot.config import ChatConfig
from backend.data.auth.oauth import is_registered_redirect_uri

# What a person is shown for the app: in the list of apps that can use their
# account, and wherever the app is named to them. The product's words, not
# the code's.
APP_NAME = "AutoGPT Local PC Connection"
APP_DESCRIPTION = (
    "AutoGPT on a computer you connect, so Otto can work in the folders you "
    "choose there."
)
# `autogpt-shim auth` listens on the first free port of these.
CALLBACK_PORTS = range(41899, 41911)
REDIRECT_URIS = [f"http://localhost:{port}/callback" for port in CALLBACK_PORTS]
GRANT_TYPES = ["authorization_code", "refresh_token"]
SCOPES = [APIKeyPermission.CONNECT_LOCAL_EXECUTOR]
# Where a browser on the computer signing in reaches that computer.
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class RegistrationCheck(BaseModel):
    """How a deployment's row for the executor's app compares with the one
    defined here."""

    client_id: str
    registered: bool = Field(description="Whether the deployment holds a row at all.")
    problems: list[str] = Field(
        default_factory=list,
        description="What stops `autogpt-shim auth`; empty when it can sign in.",
    )
    must_reregister: bool = Field(
        default=False,
        description="A problem no edit can correct: delete the app, register it again.",
    )
    notes: list[str] = Field(
        default_factory=list,
        description="What differs from the definition without stopping sign-in.",
    )


def is_local_pc_app(client_id: str) -> bool:
    """Whether `client_id` is this deployment's own app for connecting a
    computer. The consent page asks about the computer for it, where any
    other app gets the page that names the app and lists what it asks for,
    and the OAuth routes don't take its row for a self-registered app when it
    has no owner."""
    return client_id == _local_pc_client_id(
        os.environ.get("CHAT_LOCAL_PC_EXECUTOR_OAUTH_CLIENT_ID")
    )


# Building ChatConfig reads the environment and the .env file (about 75 ms),
# and the OAuth routes ask is_local_pc_app about every app with no owner
# they look up, more than once a request. So the ID is read once for each
# value its variable takes, and a test that sets the variable reads its own.
@functools.lru_cache(maxsize=8)
def _local_pc_client_id(variable: str | None) -> str:
    return ChatConfig().local_pc_executor_oauth_client_id


async def ensure_local_executor_oauth_app(
    owner_id: str | None,
) -> Literal["created", "existing"]:
    """Register the executor's public OAuth app unless one with its client
    id exists: "created", or "existing" for one left as it is.

    `owner_id` is None for the registration an install makes before any
    account exists. The OAuth routes take that row for this deployment's own
    app, not one that registered itself (``is_self_registered``), and the
    idle-client cleanup spares it. That holds only for a client ID that is not
    a metadata document's address: under one, the routes take a row with no
    owner for the document's client, so the installer's command registers
    none there.
    """
    client_id = ChatConfig().local_pc_executor_oauth_client_id
    if await OAuthApplication.prisma().find_unique(where={"clientId": client_id}):
        return "existing"
    # A public client never presents a secret; the columns hold a random
    # placeholder, as oauth-tool writes for one. Scrypt takes tens of
    # milliseconds, so it runs off the event loop.
    secret_hash, secret_salt = await asyncio.to_thread(
        APIKeySmith().hash_key, f"agpt_secret_{secrets.token_urlsafe(32)}"
    )
    try:
        await OAuthApplication.prisma().create(
            data={
                "id": str(uuid.uuid4()),
                "name": APP_NAME,
                "description": APP_DESCRIPTION,
                "clientId": client_id,
                "clientSecret": secret_hash,
                "clientSecretSalt": secret_salt,
                "redirectUris": REDIRECT_URIS,
                "grantTypes": GRANT_TYPES,
                "scopes": SCOPES,
                "ownerId": owner_id,
                "isActive": True,
                "isPublic": True,
            }
        )
    except UniqueViolationError:
        # Another request registered it between the look above and here.
        return "existing"
    return "created"


async def check_local_executor_oauth_app() -> RegistrationCheck:
    """Read this deployment's row for the executor's app and say what in it
    stops a computer signing in. Changes nothing."""
    client_id = ChatConfig().local_pc_executor_oauth_client_id
    app = await OAuthApplication.prisma().find_unique(where={"clientId": client_id})
    return compare_registration(client_id, app)


def compare_registration(
    client_id: str, app: OAuthApplication | None
) -> RegistrationCheck:
    if app is None:
        return RegistrationCheck(
            client_id=client_id, registered=False, problems=["it is not registered"]
        )
    check = RegistrationCheck(client_id=client_id, registered=True)
    if not app.isActive:
        check.problems.append("it is turned off")
    # Whether a client is public, and its grant types, are fixed when it is
    # registered: the admin routes change neither.
    if not app.isPublic:
        check.must_reregister = True
        check.problems.append(
            "it is registered as a confidential client, and the executor has "
            "no secret to send"
        )
    missing_scopes = [s.value for s in SCOPES if s not in app.scopes]
    if missing_scopes:
        check.problems.append(f"it may not request {', '.join(missing_scopes)}")
    missing_grants = [g for g in GRANT_TYPES if g not in app.grantTypes]
    if missing_grants:
        check.must_reregister = True
        check.problems.append(f"it lacks the grant type {', '.join(missing_grants)}")
    # The server takes a callback on any port of one the app lists on this
    # computer, so one such URI covers them all.
    missing_ports = [
        str(port)
        for port, uri in zip(CALLBACK_PORTS, REDIRECT_URIS)
        if not is_registered_redirect_uri(app.redirectUris, uri)
    ]
    if missing_ports:
        check.problems.append(
            "it does not accept the executor's callback on port "
            f"{', '.join(missing_ports)} (http://localhost:<port>/callback)"
        )
    # The client has no secret, so any program on a computer can present its
    # id: what it may be granted should stay at what the executor needs.
    # A row read from the database carries its scopes as plain strings, which
    # have no `.value`; str() gives the scope's name for those and for members.
    extra_scopes = [str(s) for s in app.scopes if s not in SCOPES]
    if extra_scopes:
        check.notes.append(
            "it may also request "
            f"{', '.join(extra_scopes)}, which the executor never asks for"
        )
    # A row keeps the name it was registered with, and people are shown it.
    if app.name != APP_NAME:
        check.notes.append(
            f'it is named "{app.name}", and the app is now called "{APP_NAME}"'
        )
    # The executor only ever listens on the computer it runs on, so a callback
    # anywhere else hands a sign-in for this client to another machine.
    elsewhere = [uri for uri in app.redirectUris if not _is_loopback(uri)]
    if elsewhere:
        check.notes.append(
            "it also sends a sign-in to "
            f"{', '.join(elsewhere)}, which is not on the computer signing in"
        )
    return check


def _is_loopback(redirect_uri: str) -> bool:
    try:
        return urlsplit(redirect_uri).hostname in LOOPBACK_HOSTS
    except ValueError:
        return False
