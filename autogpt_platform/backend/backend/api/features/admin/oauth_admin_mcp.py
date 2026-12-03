"""Whether an MCP client can sign in to this deployment's MCP server with
OAuth, as ``GET /api/oauth/admin/mcp`` reports it.

A client reads where to sign in from the deployment itself, asks for every
permission the server's tools can need, and signs in through a registered app
whose client ID its user gave it. The check holds the deployment and its apps
to that. It is admin-wide by design: the route is admin-gated, and nothing
here filters by user.
"""

from prisma.enums import APIKeyPermission
from prisma.models import OAuthApplication
from pydantic import BaseModel, Field
from starlette.applications import Starlette
from starlette.routing import Match

from backend.api.external.v2.mcp_scopes import mcp_scopes
from backend.api.external.v2.mcp_server import protected_resource_metadata
from backend.util.settings import Settings

# RFC 8414: the document a client reads the sign-in page and the token
# endpoint from.
AUTHORIZATION_SERVER_METADATA_PATH = "/.well-known/oauth-authorization-server"
# A client signs in with the first and stays signed in with the second.
GRANT_TYPES = ["authorization_code", "refresh_token"]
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


async def check_mcp_sign_in(endpoints_published: bool) -> MCPSignInCheck:
    """Read what this deployment tells an MCP client and which of its apps a
    client can sign in through. Changes nothing."""
    scopes = [APIKeyPermission(scope) for scope in mcp_scopes()]
    usable = await OAuthApplication.prisma().find_many(
        where={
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
            where={"scopes": {"has_some": scopes}},
            order=[{"createdAt": "desc"}, {"id": "asc"}],
            take=MAX_APPS_COMPARED,
        )
    )
    return compare_mcp_sign_in(
        server_url=f"{protected_resource_metadata().resource}/",
        base_url_is_set=bool(Settings().config.platform_base_url),
        endpoints_published=endpoints_published,
        scopes=scopes,
        usable=usable,
        near=near,
    )


def publishes_sign_in_endpoints(app: Starlette) -> bool:
    """Whether the app answers RFC 8414 discovery. A client that finds no such
    document has nowhere to send its user, whatever is registered."""
    request = {
        "type": "http",
        "method": "GET",
        "path": AUTHORIZATION_SERVER_METADATA_PATH,
    }
    return any(route.matches(request)[0] is Match.FULL for route in app.routes)


def compare_mcp_sign_in(
    *,
    server_url: str,
    base_url_is_set: bool,
    endpoints_published: bool,
    scopes: list[APIKeyPermission],
    usable: list[OAuthApplication],
    near: list[OAuthApplication],
) -> MCPSignInCheck:
    """``usable`` are the apps a client can sign in through; ``near`` are apps
    holding some of ``scopes``, read only when there is no usable one."""
    check = MCPSignInCheck(
        server_url=server_url,
        scopes=scopes,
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
    if not endpoints_published:
        check.problems.append(
            "this version of AutoGPT does not publish where its sign-in page "
            f"and token endpoint are ({AUTHORIZATION_SERVER_METADATA_PATH}), "
            "which a client reads before it starts a sign-in; no setting on "
            "this deployment changes that"
        )
    if usable:
        return check
    check.problems.append(
        "no registered app that is turned on may ask for every permission the "
        "MCP server's tools need"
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
