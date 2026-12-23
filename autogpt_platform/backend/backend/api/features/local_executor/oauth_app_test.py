"""How a deployment's row for the executor's OAuth app is held to the one
definition in ``oauth_app``."""

import uuid
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_mock
from prisma.enums import APIKeyPermission
from prisma.errors import UniqueViolationError
from prisma.models import OAuthApplication

from . import oauth_app
from .oauth_app import (
    APP_DESCRIPTION,
    APP_NAME,
    CALLBACK_PORTS,
    GRANT_TYPES,
    REDIRECT_URIS,
    SCOPES,
    RegistrationCheck,
    compare_registration,
    ensure_local_executor_oauth_app,
    is_local_pc_app,
)

CLIENT_ID = "autogpt-local-executor"


def _row(**changes) -> OAuthApplication:
    fields = {
        "id": "app-1",
        "createdAt": datetime(2026, 12, 1, tzinfo=UTC),
        "updatedAt": datetime(2026, 12, 1, tzinfo=UTC),
        "lastUsedAt": datetime(2026, 12, 1, tzinfo=UTC),
        "name": APP_NAME,
        "description": None,
        "logoUrl": None,
        "clientId": CLIENT_ID,
        "clientSecret": "hash",
        "clientSecretSalt": "salt",
        "redirectUris": list(REDIRECT_URIS),
        "grantTypes": list(GRANT_TYPES),
        "scopes": list(SCOPES),
        "ownerId": "admin-1",
        "isActive": True,
        "isPublic": True,
    }
    return OAuthApplication.model_validate(fields | changes)


def test_no_row_is_not_registered():
    assert compare_registration(CLIENT_ID, None) == RegistrationCheck(
        client_id=CLIENT_ID, registered=False, problems=["it is not registered"]
    )


def test_the_defined_row_has_no_problems_or_notes():
    assert compare_registration(CLIENT_ID, _row()) == RegistrationCheck(
        client_id=CLIENT_ID, registered=True
    )


@pytest.mark.parametrize(
    "extra",
    [
        "http://localhost:50000/callback",
        "http://127.0.0.1:50000/callback",
        "http://[::1]:50000/callback",
    ],
)
def test_an_operators_extra_port_on_the_computer_is_neither_problem_nor_note(
    extra: str,
):
    row = _row(redirectUris=[*REDIRECT_URIS, extra])
    assert compare_registration(CLIENT_ID, row) == RegistrationCheck(
        client_id=CLIENT_ID, registered=True
    )


def test_a_callback_on_another_machine_is_a_note_not_a_problem():
    row = _row(redirectUris=[*REDIRECT_URIS, "https://example.com/callback"])

    check = compare_registration(CLIENT_ID, row)

    assert check.problems == []
    assert check.notes == [
        "it also sends a sign-in to https://example.com/callback, which is "
        "not on the computer signing in"
    ]


@pytest.mark.parametrize(
    "changes, problem",
    [
        ({"isActive": False}, "it is turned off"),
        (
            {"isPublic": False},
            "it is registered as a confidential client, and the executor has "
            "no secret to send",
        ),
        (
            {"scopes": [APIKeyPermission.READ_GRAPH]},
            "it may not request CONNECT_LOCAL_EXECUTOR",
        ),
        (
            {"grantTypes": ["authorization_code"]},
            "it lacks the grant type refresh_token",
        ),
        (
            # 127.0.0.1 is another host to the server, so no port is covered.
            {"redirectUris": ["http://127.0.0.1:41899/callback"]},
            "it does not accept the executor's callback on port "
            f"{', '.join(map(str, CALLBACK_PORTS))} (http://localhost:<port>/callback)",
        ),
    ],
)
def test_each_problem_that_stops_sign_in_is_named(changes: dict, problem: str):
    check = compare_registration(CLIENT_ID, _row(**changes))

    assert check.registered
    assert check.problems == [problem]


@pytest.mark.parametrize(
    "registered", [["http://localhost/callback"], ["http://localhost:41899/callback"]]
)
def test_one_callback_on_this_computer_takes_every_port(registered: list[str]):
    """The server takes a loopback callback on any port of one the app lists,
    as a native app listens wherever it can (RFC 8252)."""
    check = compare_registration(CLIENT_ID, _row(redirectUris=registered))

    assert check.problems == []


@pytest.mark.parametrize(
    "changes, must_reregister",
    [
        # What the admin routes can change.
        ({"isActive": False}, False),
        ({"scopes": [APIKeyPermission.READ_GRAPH]}, False),
        ({"redirectUris": ["http://127.0.0.1:41899/callback"]}, False),
        # What is fixed when the app is registered.
        ({"isPublic": False}, True),
        ({"grantTypes": ["authorization_code"]}, True),
        ({"isActive": False, "isPublic": False}, True),
    ],
)
def test_a_problem_no_edit_can_correct_asks_for_registering_again(
    changes: dict, must_reregister: bool
):
    check = compare_registration(CLIENT_ID, _row(**changes))

    assert check.problems
    assert check.must_reregister is must_reregister


def test_an_extra_scope_is_a_note_not_a_problem():
    row = _row(scopes=[*SCOPES, APIKeyPermission.EXECUTE_GRAPH])

    check = compare_registration(CLIENT_ID, row)

    assert check.problems == []
    assert check.notes == [
        "it may also request EXECUTE_GRAPH, which the executor never asks for"
    ]


def test_a_row_registered_under_an_earlier_name_is_a_note_not_a_problem():
    """A row keeps the name it was registered with, and people are shown it:
    in the list of apps that can use their account."""
    check = compare_registration(CLIENT_ID, _row(name="AutoGPT Local Executor"))

    assert check.problems == []
    assert check.notes == [
        'it is named "AutoGPT Local Executor", and the app is now called '
        '"AutoGPT Local PC Connection"'
    ]


@pytest.mark.parametrize("text", [APP_NAME, APP_DESCRIPTION])
def test_what_a_person_is_shown_for_the_app_is_in_the_products_words(text: str):
    assert not any(
        word in text.lower() for word in ("executor", "shim", "companion", "daemon")
    )


def test_the_app_for_connecting_a_computer_is_known_by_its_client_id():
    assert is_local_pc_app(CLIENT_ID)
    assert not is_local_pc_app("another-app")
    assert not is_local_pc_app(CLIENT_ID.upper())
    assert not is_local_pc_app("")


def test_the_client_id_is_read_once_for_each_value_of_its_variable(
    monkeypatch: pytest.MonkeyPatch, mocker: pytest_mock.MockerFixture
):
    """The OAuth routes ask about every app with no owner, more than once a
    request, and building ChatConfig reads the environment and the .env
    file; a new value of the variable is still read."""
    first, second = f"app-{uuid.uuid4()}", f"app-{uuid.uuid4()}"
    built = mocker.spy(oauth_app, "ChatConfig")
    monkeypatch.setenv("CHAT_LOCAL_PC_EXECUTOR_OAUTH_CLIENT_ID", first)

    assert is_local_pc_app(first)
    assert is_local_pc_app(first)
    assert not is_local_pc_app(second)
    monkeypatch.setenv("CHAT_LOCAL_PC_EXECUTOR_OAUTH_CLIENT_ID", second)
    assert is_local_pc_app(second)
    assert not is_local_pc_app(first)

    assert built.call_count == 2


def _table(mocker: pytest_mock.MockerFixture, existing: OAuthApplication | None):
    table = MagicMock()
    table.find_unique = AsyncMock(return_value=existing)
    table.create = AsyncMock()
    mocker.patch.object(OAuthApplication, "prisma", return_value=table)
    return table


@pytest.mark.asyncio
async def test_an_app_already_there_is_left_alone(mocker: pytest_mock.MockerFixture):
    table = _table(mocker, existing=_row(isActive=False))

    assert await ensure_local_executor_oauth_app("admin-1") == "existing"
    table.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_missing_app_is_registered_for_its_owner(
    mocker: pytest_mock.MockerFixture,
):
    table = _table(mocker, existing=None)

    assert await ensure_local_executor_oauth_app("admin-1") == "created"
    data = table.create.await_args.kwargs["data"]
    assert (data["ownerId"], data["isPublic"], data["isActive"]) == (
        "admin-1",
        True,
        True,
    )
    assert data["redirectUris"] == REDIRECT_URIS
    assert data["scopes"] == SCOPES


@pytest.mark.asyncio
async def test_an_install_registers_the_app_before_any_account_exists(
    mocker: pytest_mock.MockerFixture,
):
    table = _table(mocker, existing=None)

    assert await ensure_local_executor_oauth_app(None) == "created"
    data = table.create.await_args.kwargs["data"]
    assert (data["ownerId"], data["isPublic"], data["isActive"]) == (None, True, True)


@pytest.mark.asyncio
async def test_losing_the_race_to_register_counts_as_existing(
    mocker: pytest_mock.MockerFixture,
):
    """Two admins pressing Register at once both see no app; the slower
    create hits the unique client ID, which must not surface as an error."""
    table = _table(mocker, existing=None)
    table.create.side_effect = UniqueViolationError({})

    assert await ensure_local_executor_oauth_app("admin-1") == "existing"
