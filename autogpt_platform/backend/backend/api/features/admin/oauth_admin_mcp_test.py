"""What the MCP sign-in check reports for a deployment and its apps, with the
rows handed in. ``oauth_admin_db_test.py`` reads them from a real Postgres."""

from datetime import UTC, datetime

import pytest
from prisma.enums import APIKeyPermission
from prisma.models import OAuthApplication

from .oauth_admin_mcp import (
    GRANT_TYPES,
    MCPSignInApp,
    MCPSignInCheck,
    compare_mcp_sign_in,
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
    "MCP server's tools need, clients may not register themselves "
    "(OAUTH_DYNAMIC_CLIENT_REGISTRATION is off), and they may not sign in "
    "with a metadata document (OAUTH_CLIENT_ID_METADATA_DOCUMENTS is off)"
)


def _row(**changes) -> OAuthApplication:
    fields = {
        "id": "app-1",
        "createdAt": datetime(2026, 12, 3, tzinfo=UTC),
        "updatedAt": datetime(2026, 12, 3, tzinfo=UTC),
        "lastUsedAt": datetime(2026, 12, 3, tzinfo=UTC),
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
        "self_registration": False,
        "metadata_documents": False,
        "scopes": SCOPES,
        "usable": [],
        "near": [],
    }
    return compare_mcp_sign_in(**(told | changes))


def test_a_usable_app_is_all_a_client_needs():
    assert _check(usable=[_row()]) == MCPSignInCheck(
        server_url=SERVER_URL,
        scopes=SCOPES,
        self_registration=False,
        metadata_documents=False,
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


def test_every_problem_is_reported_together():
    check = _check(base_url_is_set=False)

    assert check.problems == [
        f"PLATFORM_BASE_URL is not set, so this deployment tells clients its "
        f"MCP server is at {SERVER_URL}",
        NO_APP,
    ]


def test_clients_that_may_register_themselves_need_no_app():
    lacks_one = _row(scopes=SCOPES[:3])

    check = _check(self_registration=True, near=[lacks_one])

    assert check.self_registration
    assert check.problems == []
    assert check.apps == []
    # Still named: a client that can't register itself needs an app.
    assert check.notes == ["Claude Code (claude-code) may not ask for WRITE_LIBRARY"]


def test_clients_that_sign_in_with_a_metadata_document_need_no_app():
    """Claude, ChatGPT and Claude Code sign in this way, with registration
    off."""
    check = _check(metadata_documents=True)

    assert check.metadata_documents
    assert check.problems == []
    assert check.apps == []


def test_registering_themselves_does_not_make_up_for_an_unset_base_url():
    check = _check(self_registration=True, base_url_is_set=False)

    assert check.problems == [
        "PLATFORM_BASE_URL is not set, so this deployment tells clients its "
        f"MCP server is at {SERVER_URL}"
    ]
