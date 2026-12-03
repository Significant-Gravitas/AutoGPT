"""What the MCP sign-in check reports for a deployment and its apps, with the
rows handed in. ``oauth_admin_db_test.py`` reads them from a real Postgres."""

from datetime import UTC, datetime

import fastapi
import pytest
from prisma.enums import APIKeyPermission
from prisma.models import OAuthApplication

from .oauth_admin_mcp import (
    AUTHORIZATION_SERVER_METADATA_PATH,
    GRANT_TYPES,
    MCPSignInApp,
    MCPSignInCheck,
    compare_mcp_sign_in,
    publishes_sign_in_endpoints,
)

SERVER_URL = "https://backend.example.com/api/v2/mcp/"
SCOPES = [
    APIKeyPermission.READ_LIBRARY,
    APIKeyPermission.READ_RUN,
    APIKeyPermission.RUN_AGENT,
    APIKeyPermission.WRITE_LIBRARY,
]
NO_APP = (
    "no registered app that is turned on may ask for every permission the "
    "MCP server's tools need"
)
NOT_PUBLISHED = (
    "this version of AutoGPT does not publish where its sign-in page and "
    "token endpoint are (/.well-known/oauth-authorization-server), which a "
    "client reads before it starts a sign-in; no setting on this deployment "
    "changes that"
)


def _row(**changes) -> OAuthApplication:
    fields = {
        "id": "app-1",
        "createdAt": datetime(2026, 12, 3, tzinfo=UTC),
        "updatedAt": datetime(2026, 12, 3, tzinfo=UTC),
        "name": "Claude Code",
        "description": None,
        "logoUrl": None,
        "clientId": "claude-code",
        "clientSecret": "hash",
        "clientSecretSalt": "salt",
        "redirectUris": ["http://localhost:8765/callback"],
        "grantTypes": list(GRANT_TYPES),
        "scopes": list(SCOPES),
        "ownerId": "admin-1",
        "isActive": True,
        "isPublic": False,
    }
    return OAuthApplication.model_validate(fields | changes)


def _check(**changes) -> MCPSignInCheck:
    told = {
        "server_url": SERVER_URL,
        "base_url_is_set": True,
        "endpoints_published": True,
        "scopes": SCOPES,
        "usable": [],
        "near": [],
    }
    return compare_mcp_sign_in(**(told | changes))


def test_a_usable_app_on_a_deployment_that_publishes_its_endpoints_is_ready():
    assert _check(usable=[_row()]) == MCPSignInCheck(
        server_url=SERVER_URL,
        scopes=SCOPES,
        apps=[MCPSignInApp(id="app-1", name="Claude Code", client_id="claude-code")],
    )


def test_no_app_at_all_is_a_problem_with_nothing_to_name():
    check = _check()

    assert check.problems == [NO_APP]
    assert check.notes == []
    assert check.apps == []


@pytest.mark.parametrize(
    "changes, stops",
    [
        ({"isActive": False}, "is turned off"),
        ({"scopes": SCOPES[:3]}, "may not ask for WRITE_LIBRARY"),
        (
            {"grantTypes": ["authorization_code"]},
            "lacks the grant type refresh_token",
        ),
        (
            {"isActive": False, "scopes": SCOPES[1:]},
            "is turned off and may not ask for READ_LIBRARY",
        ),
    ],
)
def test_the_nearest_app_is_named_with_what_stops_it(changes: dict, stops: str):
    check = _check(near=[_row(**changes)])

    assert check.problems == [NO_APP]
    assert check.notes == [f"Claude Code (claude-code) {stops}"]


def test_the_nearest_app_lacks_the_fewest_permissions_and_the_first_wins_a_tie():
    lacks_one = _row(id="a", name="Lacks one", scopes=SCOPES[:3])
    off = _row(id="b", name="Turned off", isActive=False)
    also_off = _row(id="c", name="Also turned off", isActive=False)

    check = _check(near=[lacks_one, off, also_off])

    assert check.notes == ["Turned off (claude-code) is turned off"]


def test_an_app_lacking_half_the_permissions_is_not_named():
    registered_for_something_else = _row(scopes=SCOPES[:2])

    check = _check(near=[registered_for_something_else])

    assert check.problems == [NO_APP]
    assert check.notes == []


def test_an_unset_base_url_is_a_problem_naming_the_address_clients_are_told():
    told = "https://platform.agpt.co/api/v2/mcp/"

    check = _check(server_url=told, base_url_is_set=False, usable=[_row()])

    assert check.problems == [
        "PLATFORM_BASE_URL is not set, so this deployment tells clients its "
        f"MCP server is at {told}"
    ]


def test_unpublished_endpoints_stop_a_client_even_with_a_usable_app():
    check = _check(endpoints_published=False, usable=[_row()])

    assert check.problems == [NOT_PUBLISHED]
    assert [app.client_id for app in check.apps] == ["claude-code"]


def test_every_problem_is_reported_together():
    check = _check(base_url_is_set=False, endpoints_published=False)

    assert check.problems == [
        f"PLATFORM_BASE_URL is not set, so this deployment tells clients its "
        f"MCP server is at {SERVER_URL}",
        NOT_PUBLISHED,
        NO_APP,
    ]


@pytest.mark.parametrize(
    "path, method, published",
    [
        (AUTHORIZATION_SERVER_METADATA_PATH, "GET", True),
        (AUTHORIZATION_SERVER_METADATA_PATH, "POST", False),
        (f"/api{AUTHORIZATION_SERVER_METADATA_PATH}", "GET", False),
        ("/.well-known/oauth-protected-resource/api/v2/mcp", "GET", False),
    ],
)
def test_endpoints_are_published_only_by_a_get_route_at_the_discovery_path(
    path: str, method: str, published: bool
):
    app = fastapi.FastAPI()
    app.add_api_route(path, lambda: {}, methods=[method])

    assert publishes_sign_in_endpoints(app) is published
