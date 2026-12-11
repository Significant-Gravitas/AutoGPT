"""Whether an MCP client can sign in to this deployment's MCP server with
OAuth, as ``GET /api/internal/oauth/admin/mcp`` reports it.

A client reads where to sign in from the deployment itself and asks for every
permission the server's tools can need. It signs in through a registered app
whose client ID its user gave it, or, where the deployment allows that, as a
client it registered itself or one its metadata document identifies. The check holds the deployment and its apps to
that. It is admin-wide by design: the route is admin-gated, and nothing here
filters by user.
"""

from prisma.enums import APIKeyPermission
from prisma.models import OAuthApplication
from prisma.types import OAuthApplicationWhereInput
from pydantic import BaseModel, Field

from backend.api.external.v2.mcp_host import mcp_host_url
from backend.api.external.v2.mcp_scopes import mcp_scopes
from backend.api.external.v2.mcp_server import protected_resource_metadata
from backend.api.features.oauth_client_metadata import metadata_documents_enabled
from backend.api.features.oauth_registration import registration_enabled
from backend.util.settings import Settings

# A client signs in with the first and stays signed in with the second.
GRANT_TYPES = ["authorization_code", "refresh_token"]
# An app with no owner is one client's own registration: nobody hands its
# client ID to another client, and it stops working with the setting.
REGISTERED_BY_SOMEONE: OAuthApplicationWhereInput = {"ownerId": {"not": None}}
MAX_APPS_LISTED = 20
MAX_APPS_COMPARED = 100


class MCPSignInApp(BaseModel):
    """A registered app an MCP client can sign in through."""

    id: str
    name: str
    client_id: str


class MCPSignInCheck(BaseModel):
    server_url: str = Field(
        description="Where this deployment tells MCP clients its server is."
    )
    scopes: list[APIKeyPermission] = Field(
        description="What a client asks for: every permission a tool can need."
    )
    self_registration: bool = Field(
        description="Whether a client may register itself and sign in with no "
        "client ID (OAUTH_DYNAMIC_CLIENT_REGISTRATION)."
    )
    metadata_documents: bool = Field(
        description="Whether a client may sign in with a Client ID Metadata "
        "Document, as Claude, ChatGPT and Claude Code do "
        "(OAUTH_CLIENT_ID_METADATA_DOCUMENTS)."
    )
    apps: list[MCPSignInApp] = Field(
        default_factory=list,
        description="Apps a client can sign in through, newest first.",
    )
    problems: list[str] = Field(
        default_factory=list,
        description="What stops an MCP client signing in; empty when it can.",
    )
    notes: list[str] = Field(
        default_factory=list,
        description="The app nearest to usable, and what stops it, when none is.",
    )


async def check_mcp_sign_in() -> MCPSignInCheck:
    """Read what this deployment tells an MCP client and which of its apps a
    client can sign in through. Changes nothing."""
    scopes = [APIKeyPermission(scope) for scope in mcp_scopes()]
    usable = await OAuthApplication.prisma().find_many(
        where={
            **REGISTERED_BY_SOMEONE,
            "isActive": True,
            "scopes": {"has_every": scopes},
            "grantTypes": {"has_every": GRANT_TYPES},
        },
        order=[{"createdAt": "desc"}, {"id": "asc"}],
        take=MAX_APPS_LISTED,
    )
    near = (
        []
        if usable
        else await OAuthApplication.prisma().find_many(
            where={**REGISTERED_BY_SOMEONE, "scopes": {"has_some": scopes}},
            order=[{"createdAt": "desc"}, {"id": "asc"}],
            take=MAX_APPS_COMPARED,
        )
    )
    return compare_mcp_sign_in(
        server_url=mcp_host_url() or f"{protected_resource_metadata().resource}/",
        base_url_is_set=bool(Settings().config.platform_base_url),
        self_registration=registration_enabled(),
        metadata_documents=metadata_documents_enabled(),
        scopes=scopes,
        usable=usable,
        near=near,
    )


def compare_mcp_sign_in(
    *,
    server_url: str,
    base_url_is_set: bool,
    self_registration: bool,
    metadata_documents: bool,
    scopes: list[APIKeyPermission],
    usable: list[OAuthApplication],
    near: list[OAuthApplication],
) -> MCPSignInCheck:
    """``usable`` are the apps a client can sign in through; ``near`` are apps
    holding some of ``scopes``, read only when there is no usable one. A
    client that may register itself, or sign in with a metadata document,
    needs neither."""
    check = MCPSignInCheck(
        server_url=server_url,
        scopes=scopes,
        self_registration=self_registration,
        metadata_documents=metadata_documents,
        apps=[
            MCPSignInApp(id=app.id, name=app.name, client_id=app.clientId)
            for app in usable
        ],
    )
    if not base_url_is_set:
        check.problems.append(
            "PLATFORM_BASE_URL is not set, so this deployment tells clients "
            f"its MCP server is at {server_url}"
        )
    if usable:
        return check
    if not self_registration and not metadata_documents:
        check.problems.append(
            "no registered app that is turned on may ask for every permission "
            "the MCP server's tools need, clients may not register "
            "themselves (OAUTH_DYNAMIC_CLIENT_REGISTRATION is off), and they "
            "may not sign in with a metadata document "
            "(OAUTH_CLIENT_ID_METADATA_DOCUMENTS is off)"
        )
    nearest = _nearest(near, scopes)
    if nearest:
        check.notes.append(
            f"{nearest.name} ({nearest.clientId}) "
            f"{' and '.join(_what_stops(nearest, scopes))}"
        )
    return check


def _nearest(
    apps: list[OAuthApplication], scopes: list[APIKeyPermission]
) -> OAuthApplication | None:
    """The app lacking the fewest of ``scopes``, the first of ``apps`` among
    equals. One that lacks half of them or more was registered for something
    else, and naming it would only mislead."""
    lacking = {app.id: len(_lacking(app, scopes)) for app in apps}
    close = [app for app in apps if lacking[app.id] * 2 < len(scopes)]
    return min(close, key=lambda app: lacking[app.id], default=None)


def _what_stops(app: OAuthApplication, scopes: list[APIKeyPermission]) -> list[str]:
    stops: list[str] = []
    if not app.isActive:
        stops.append("is turned off")
    lacking = _lacking(app, scopes)
    if lacking:
        stops.append(f"may not ask for {', '.join(lacking)}")
    grants = [grant for grant in GRANT_TYPES if grant not in app.grantTypes]
    if grants:
        stops.append(f"lacks the grant type {', '.join(grants)}")
    return stops


def _lacking(app: OAuthApplication, scopes: list[APIKeyPermission]) -> list[str]:
    return [scope.value for scope in scopes if scope not in app.scopes]
