"""Asana client and blocks against a mocked HTTP layer (no real API calls)."""

from datetime import date
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, urlparse

import pytest
from pydantic import ValidationError

from backend.blocks.asana._api import TASK_FIELDS, AsanaClient, AsanaError, AsanaRef
from backend.blocks.asana._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.blocks.asana._oauth import AsanaOAuthHandler
from backend.blocks.asana.task_lists import (
    AsanaListTasksBlock,
    AsanaSearchTasksBlock,
    search_filters,
)
from backend.blocks.asana.tasks import (
    AsanaCreateTaskBlock,
    AsanaGetTaskBlock,
    AsanaUpdateTaskBlock,
    create_task_fields,
    update_task_fields,
)
from backend.copilot.tools.utils import credential_rejection_status
from backend.data.execution import ExecutionContext
from backend.integrations.oauth.refresh_failure import describe_refresh_failure
from backend.sdk import OAuth2Credentials, SecretStr
from backend.util import json
from backend.util.exceptions import BlockExecutionError, BlockUnknownError
from backend.util.request import HTTPClientError, HTTPServerError

API = "https://app.asana.com/api/1.0"


def _response(status: int, body: object) -> Mock:
    content = json.dumps(body).encode()
    response = Mock(ok=200 <= status < 300, status=status, content=content)
    response.json.return_value = body
    response.text.return_value = content.decode()
    return response


def _raw(status: int, content: bytes) -> Mock:
    return Mock(ok=200 <= status < 300, status=status, content=content)


def _client(*responses: Mock) -> tuple[AsanaClient, AsyncMock]:
    client = AsanaClient(TEST_CREDENTIALS)
    request = AsyncMock(side_effect=list(responses))
    client._requests.request = request
    client._once.request = request
    return client, request


async def test_a_write_wraps_its_fields_in_data_and_sends_the_token():
    task = {"gid": "1", "name": "Chase the quote"}
    client, request = _client(_response(201, {"data": task}))

    created = await client.create_task({"name": "Chase the quote", "projects": ["9"]})

    assert created.gid == "1"
    call = request.await_args
    assert call.args == ("POST", f"{API}/tasks")
    assert call.kwargs["json"] == {
        "data": {"name": "Chase the quote", "projects": ["9"]}
    }
    assert call.kwargs["headers"]["Authorization"] == "Bearer mock-asana-token"


async def test_an_oauth_connection_sends_its_access_token():
    oauth = OAuth2Credentials(
        provider="asana",
        access_token=SecretStr("oauth-access"),
        refresh_token=SecretStr("oauth-refresh"),
        scopes=[],
    )
    client = AsanaClient(oauth)
    client._requests.request = AsyncMock(return_value=_response(200, {"data": []}))

    await client.list_workspaces(10)

    headers = client._requests.request.await_args.kwargs["headers"]
    assert headers["Authorization"] == "Bearer oauth-access"


async def test_only_reads_and_repeatable_writes_are_retried():
    """A 5xx after Asana already created a task or comment must not create a
    second one; an update or a section move can safely go again."""
    client = AsanaClient(TEST_CREDENTIALS)
    assert client._requests.retry_max_attempts == 3
    assert client._once.retry_max_attempts == 1
    task = {"data": {"gid": "1"}}
    client._requests.request = AsyncMock(
        side_effect=[_response(200, task), _response(200, task), _response(200, {})]
    )
    client._once.request = AsyncMock(
        side_effect=[
            _response(201, task),
            _response(201, task),
            _response(201, {"data": {"gid": "c1"}}),
        ]
    )

    await client.get_task("1")
    await client.update_task("1", {"completed": True})
    await client.add_task_to_section("301", "1")
    await client.create_task({"name": "x", "workspace": "w"})
    await client.create_subtask("1", {"name": "y"})
    await client.add_comment("1", "done")

    retried = [c.args[0] for c in client._requests.request.await_args_list]
    once = [c.args[1] for c in client._once.request.await_args_list]
    assert retried == ["GET", "PUT", "POST"]
    assert once == [f"{API}/tasks", f"{API}/tasks/1/subtasks", f"{API}/tasks/1/stories"]


@pytest.mark.parametrize(
    "second_page, listed",
    [
        ({"data": [{"gid": str(i)} for i in range(100, 150)], "next_page": None}, 120),
        ({"data": [], "next_page": {"offset": "o1"}}, 100),
    ],
    ids=["enough", "empty-page-with-a-next-page"],
)
async def test_a_list_follows_next_page_until_it_has_enough(second_page, listed):
    client, request = _client(
        _response(
            200,
            {
                "data": [{"gid": str(i)} for i in range(100)],
                "next_page": {"offset": "o1"},
            },
        ),
        _response(200, second_page),
    )

    projects = await client.list_projects("401", include_archived=False, limit=120)

    assert len(projects) == listed
    first, second = (call.kwargs["params"] for call in request.await_args_list)
    assert first["limit"] == "100" and "offset" not in first
    assert second["limit"] == "20" and second["offset"] == "o1"
    assert first["archived"] == "false"


async def test_listing_users_sends_no_page_size():
    """The workspace-users endpoint documents no ``limit``."""
    client, request = _client(_response(200, {"data": [{"gid": "u1", "name": "R"}]}))

    await client.list_users("401", 50)

    assert "limit" not in request.await_args.kwargs["params"]


@pytest.mark.parametrize(
    "where, path, extra",
    [
        ({"section_id": "301", "project_id": "201"}, "/sections/301/tasks", {}),
        ({"project_id": "201"}, "/projects/201/tasks", {}),
        (
            {"assignee": "me", "workspace_id": "401"},
            "/tasks",
            {"assignee": "me", "workspace": "401"},
        ),
    ],
    ids=["section", "project", "assignee"],
)
async def test_list_tasks_reads_the_narrowest_place_given(where, path, extra):
    client, request = _client(_response(200, {"data": []}))

    await client.list_tasks(**where, include_completed=False, limit=10)

    call = request.await_args
    assert call.args == ("GET", f"{API}{path}")
    params = call.kwargs["params"]
    assert "completed_since" in params
    assert extra.items() <= params.items()


async def test_list_tasks_includes_completed_ones_only_when_asked():
    client, request = _client(_response(200, {"data": []}))

    await client.list_tasks(project_id="201", include_completed=True, limit=10)

    assert "completed_since" not in request.await_args.kwargs["params"]


@pytest.mark.parametrize(
    "fields, says",
    [
        ({"assignee": "me"}, "needs a workspace ID too"),
        ({"workspace_id": "401"}, "Give a project ID"),
    ],
    ids=["person-without-workspace", "workspace-alone"],
)
async def test_list_tasks_says_what_is_missing(fields, says):
    data = AsanaListTasksBlock.Input(credentials=TEST_CREDENTIALS_INPUT, **fields)

    with pytest.raises(ValueError, match=says):
        async for _ in AsanaListTasksBlock().run(data, credentials=TEST_CREDENTIALS):
            pass


@pytest.mark.parametrize(
    "call, says",
    [
        (lambda c: c.get_task("../users/me"), "digits only"),
        (lambda c: c.add_comment("12 34", "Done"), "digits only"),
        (lambda c: c.list_sections("201?limit=1", 10), "digits only"),
        (
            lambda c: c.list_tasks(
                project_id="201",
                assignee="me",
                workspace_id="401",
                include_completed=False,
                limit=10,
            ),
            "Search Tasks",
        ),
        (
            lambda c: c.list_tasks(
                section_id="301",
                assignee="me",
                workspace_id="401",
                include_completed=False,
                limit=10,
            ),
            "Search Tasks",
        ),
        (lambda c: _create(c, project_id="201", section_id="Backlog"), "digits only"),
    ],
    ids=[
        "traversal",
        "space",
        "query",
        "project-and-person",
        "section-and-person",
        "create-with-section-name",
    ],
)
async def test_input_asana_cannot_take_is_refused_before_any_request(call, says):
    client, request = _client()

    with pytest.raises(ValueError, match=says):
        await call(client)

    request.assert_not_awaited()


@pytest.mark.parametrize(
    "call",
    [
        lambda c: c.get_task("1"),
        lambda c: c.list_sections("201", 10),
        lambda c: c.search_tasks("401", {}, 10),
    ],
    ids=["one", "page", "search"],
)
async def test_a_malformed_success_body_is_a_validation_error(call):
    client, _ = _client(_response(200, {"unexpected": True}))

    with pytest.raises(ValidationError):
        await call(client)


async def test_a_null_in_a_text_field_reads_as_empty():
    """Asana's schema marks these fields non-nullable; one null must not fail
    a whole listing."""
    client, _ = _client(
        _response(
            200,
            {
                "data": [
                    {"gid": "u1", "name": "Robin", "email": None},
                    {"gid": "u2", "name": None, "email": "sam@example.com"},
                ]
            },
        ),
        _response(
            200,
            {
                "data": {
                    "gid": "1",
                    "name": None,
                    "notes": None,
                    "permalink_url": None,
                    "assignee": {"gid": "u1", "name": None},
                }
            },
        ),
    )

    users = await client.list_users("401", 10)
    task = await client.get_task("1")

    assert [(u.name, u.email) for u in users] == [
        ("Robin", ""),
        ("", "sam@example.com"),
    ]
    assert (task.name, task.notes, task.permalink_url) == ("", "", "")
    assert task.assignee == AsanaRef(gid="u1", name="")


async def test_a_rejected_token_reaches_the_reconnect_path():
    client, _ = _client(_response(401, {"errors": [{"message": "Not Authorized"}]}))

    with pytest.raises(AsanaError, match="app.asana.com/0/my-apps") as caught:
        await client.get_task("1")

    assert credential_rejection_status(caught.value) == 401


async def test_search_on_a_free_plan_says_it_needs_a_paid_one():
    client, _ = _client(
        _response(402, {"errors": [{"message": "Search is a premium feature"}]})
    )

    with pytest.raises(AsanaError, match="paid Asana plan"):
        await client.search_tasks("401", {"text": "venue"}, 20)


async def test_search_asks_for_the_limit_and_the_task_fields():
    client, request = _client(_response(200, {"data": []}))

    await client.search_tasks("401", {"text": "venue"}, 20)

    assert request.await_args.kwargs["params"] == {
        "text": "venue",
        "opt_fields": TASK_FIELDS,
        "limit": "20",
    }


async def test_a_bad_request_keeps_asanas_reason():
    client, _ = _client(
        _response(400, {"errors": [{"message": "workspace: Missing input"}]})
    )

    with pytest.raises(AsanaError, match="workspace: Missing input"):
        await client.create_task({"name": "x"})


async def test_an_asana_error_never_quotes_the_token_or_a_raw_body():
    token = TEST_CREDENTIALS.api_key.get_secret_value()
    client, _ = _client(
        _response(
            400,
            {"errors": [{"message": f"Bad {token} at https://x.test/a?key=k-123"}]},
        ),
        _raw(404, f"<html>proxy page {token}</html>".encode()),
    )

    with pytest.raises(AsanaError) as quoted:
        await client.get_task("1")
    with pytest.raises(AsanaError) as raw:
        await client.get_task("1")

    assert "Bad" in str(quoted.value)
    assert token not in str(quoted.value) and "k-123" not in str(quoted.value)
    assert "proxy page" not in str(raw.value) and token not in str(raw.value)


@pytest.mark.parametrize("status", [401, 402, 404])
async def test_an_asana_refusal_is_the_users_to_fix(status):
    """A 4xx is a BlockExecutionError, not a platform fault, and a rejected
    token still reaches the reconnect path through it."""
    client, _ = _client(_response(status, {"errors": [{"message": "No"}]}))

    with pytest.raises(BlockExecutionError) as caught:
        await _get_task(client)

    assert credential_rejection_status(caught.value) == (401 if status == 401 else None)


async def test_an_asana_outage_stays_a_platform_fault():
    client, _ = _client(_response(503, {"errors": [{"message": "Down"}]}))

    with pytest.raises(BlockUnknownError):
        await _get_task(client)


async def _get_task(client: AsanaClient) -> None:
    block = AsanaGetTaskBlock()
    with patch("backend.blocks.asana.tasks.AsanaClient", return_value=client):
        run = block.execute(
            {"credentials": TEST_CREDENTIALS_INPUT, "task_id": "1"},
            credentials=TEST_CREDENTIALS,
            execution_context=ExecutionContext(),
        )
        async for _ in run:
            pass


async def test_an_asana_outage_is_a_server_error_not_a_client_one():
    client, _ = _client(_response(503, {"errors": [{"message": "Down"}]}))

    with pytest.raises(HTTPServerError):
        await client.get_task("1")


def _create_input(**fields) -> AsanaCreateTaskBlock.Input:
    return AsanaCreateTaskBlock.Input(
        credentials=TEST_CREDENTIALS_INPUT, name="Chase the quote", **fields
    )


def test_a_new_task_goes_into_its_project_or_else_its_workspace():
    in_project = create_task_fields(
        _create_input(project_id="201", due_on=date(2026, 12, 4), assignee="me")
    )
    in_workspace = create_task_fields(_create_input(workspace_id="401"))

    assert in_project == {
        "name": "Chase the quote",
        "projects": ["201"],
        "assignee": "me",
        "due_on": "2026-12-04",
    }
    assert in_workspace == {"name": "Chase the quote", "workspace": "401"}


@pytest.mark.parametrize(
    "fields, reason",
    [
        ({}, "project ID or a workspace ID"),
        ({"workspace_id": "401", "section_id": "301"}, "belongs to a project"),
    ],
    ids=["nowhere", "section-without-project"],
)
def test_a_task_with_nowhere_to_go_is_refused(fields, reason):
    with pytest.raises(ValueError, match=reason):
        create_task_fields(_create_input(**fields))


async def test_a_new_task_goes_into_its_section_in_the_create_itself():
    """One request: Asana refuses a section of another project there, where a
    move afterwards would add the task to that project too."""
    client, request = _client(
        _response(201, {"data": {"gid": "t1", "name": "Chase the quote"}})
    )

    outputs = await _create(client, project_id="201", section_id="301")

    assert outputs == {
        "task_id": "t1",
        "task": outputs["task"],
        "url": outputs["url"],
    }
    (call,) = request.await_args_list
    assert call.args == ("POST", f"{API}/tasks")
    assert call.kwargs["json"]["data"]["projects"] == ["201"]
    assert call.kwargs["json"]["data"]["memberships"] == [
        {"project": "201", "section": "301"}
    ]


async def test_a_section_of_another_project_fails_with_asanas_reason():
    client, request = _client(
        _response(400, {"errors": [{"message": "Section must be in project"}]})
    )

    with pytest.raises(AsanaError, match="Section must be in project"):
        await _create(client, project_id="201", section_id="999")

    request.assert_awaited_once()


async def _create(client: AsanaClient, **fields) -> dict:
    block = AsanaCreateTaskBlock()
    with patch("backend.blocks.asana.tasks.AsanaClient", return_value=client):
        run = block.run(_create_input(**fields), credentials=TEST_CREDENTIALS)
        return dict([output async for output in run])


def _update_input(**fields) -> AsanaUpdateTaskBlock.Input:
    return AsanaUpdateTaskBlock.Input(
        credentials=TEST_CREDENTIALS_INPUT, task_id="t1", **fields
    )


def test_an_update_sends_only_what_changes_and_clears_on_request():
    assert update_task_fields(_update_input(notes="New notes")) == {
        "notes": "New notes"
    }
    assert update_task_fields(_update_input(unassign=True, clear_due_date=True)) == {
        "assignee": None,
        "due_on": None,
    }


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"assignee": "me", "unassign": True},
        {"due_on": date(2026, 1, 1), "clear_due_date": True},
    ],
    ids=["nothing", "assign-and-unassign", "date-and-clear"],
)
def test_an_update_that_says_nothing_or_contradicts_itself_is_refused(fields):
    with pytest.raises(ValueError):
        update_task_fields(_update_input(**fields))


@pytest.mark.parametrize(
    "fields, scope",
    [
        ({}, {}),
        ({"project_id": "201"}, {"projects.any": "201"}),
        ({"project_id": "201", "section_id": "301"}, {"sections.any": "301"}),
    ],
    ids=["workspace", "project", "section-without-its-project"],
)
def test_search_sends_only_the_filters_given(fields, scope):
    data = AsanaSearchTasksBlock.Input(
        credentials=TEST_CREDENTIALS_INPUT,
        workspace_id="401",
        text="venue",
        assignee="me",
        **fields,
    )

    assert search_filters(data) == {
        "text": "venue",
        "assignee.any": "me",
        "sort_by": "modified_at",
        "completed": "false",
        **scope,
    }


def _oauth_handler() -> AsanaOAuthHandler:
    return AsanaOAuthHandler("client-1", "secret-1", "https://example.com/callback")


def test_sign_in_asks_for_every_scope_with_pkce():
    url = _oauth_handler().get_login_url(["tasks:read"], "state-1", "challenge-1")

    query = parse_qs(urlparse(url).query)
    assert url.startswith("https://app.asana.com/-/oauth_authorize?")
    assert query["scope"] == [" ".join(sorted(AsanaOAuthHandler.DEFAULT_SCOPES))]
    assert query["code_challenge"] == ["challenge-1"]
    assert query["code_challenge_method"] == ["S256"]


async def test_sign_in_stores_the_refresh_token_and_the_users_email():
    tokens = {
        "access_token": "a1",
        "refresh_token": "r1",
        "expires_in": 3600,
        "token_type": "bearer",
        "data": {"gid": "u1", "name": "Robin", "email": "robin@example.com"},
    }
    transport = Mock(post=AsyncMock(return_value=_response(200, tokens)))
    with patch("backend.blocks.asana._oauth.Requests", return_value=transport):
        credentials = await _oauth_handler().exchange_code_for_tokens(
            "code-1", [], "verifier-1"
        )

    sent = transport.post.await_args.kwargs
    assert sent["data"]["grant_type"] == "authorization_code"
    assert sent["data"]["code_verifier"] == "verifier-1"
    assert sent["allow_redirects"] is False
    assert credentials.refresh_token is not None
    assert credentials.refresh_token.get_secret_value() == "r1"
    assert credentials.username == "robin@example.com"
    # Asana's reply names no scope, so the stored ones are those asked for.
    assert credentials.scopes == sorted(AsanaOAuthHandler.DEFAULT_SCOPES)


async def test_sign_in_stores_the_scopes_asana_says_it_granted():
    tokens = {
        "access_token": "a1",
        "refresh_token": "r1",
        "expires_in": 3600,
        "scope": "tasks:read projects:read",
        "data": {"gid": "u1", "email": "robin@example.com"},
    }
    transport = Mock(post=AsyncMock(return_value=_response(200, tokens)))
    with patch("backend.blocks.asana._oauth.Requests", return_value=transport):
        credentials = await _oauth_handler().exchange_code_for_tokens(
            "code-1", [], "verifier-1"
        )

    assert credentials.scopes == ["tasks:read", "projects:read"]


@pytest.mark.parametrize(
    "user, username",
    [
        (
            {"gid": "u1", "name": "Robin", "email": "robin@example.com"},
            "robin@example.com",
        ),
        ({"gid": "u1", "name": "Robin", "email": None}, "Robin (u1)"),
        ({"gid": "u2", "name": "Robin"}, "Robin (u2)"),
        ({"gid": "u3"}, "u3"),
    ],
    ids=["email", "null-email", "no-email", "gid-only"],
)
async def test_the_username_names_one_asana_user(user, username):
    """The platform matches a returning sign-in to its connection by username,
    so two people with one display name must not share it."""
    tokens = {"access_token": "a", "refresh_token": "r", "expires_in": 1, "data": user}
    transport = Mock(post=AsyncMock(return_value=_response(200, tokens)))
    with patch("backend.blocks.asana._oauth.Requests", return_value=transport):
        credentials = await _oauth_handler().exchange_code_for_tokens("c", [], "v")

    assert credentials.username == username


async def test_a_refused_token_request_quotes_only_the_error_code():
    reply = _response(
        400,
        {"error": "invalid_grant", "error_description": "Token r0 was revoked"},
    )
    transport = Mock(post=AsyncMock(return_value=reply))
    with patch("backend.blocks.asana._oauth.Requests", return_value=transport):
        with pytest.raises(HTTPClientError) as caught:
            await _oauth_handler().refresh_tokens(_signed_in())

    assert str(caught.value) == "Asana sign-in failed (400): invalid_grant"
    assert describe_refresh_failure(caught.value, "asana").definitive


async def test_a_token_request_answered_in_html_quotes_nothing_of_it():
    transport = Mock(post=AsyncMock(return_value=_raw(502, b"<html>r0 a0</html>")))
    with patch("backend.blocks.asana._oauth.Requests", return_value=transport):
        with pytest.raises(HTTPServerError) as caught:
            await _oauth_handler().refresh_tokens(_signed_in())

    assert str(caught.value) == "Asana sign-in failed (502)"


async def test_a_malformed_sign_in_reply_never_quotes_the_tokens():
    reply = _response(200, {"access_token": "secret-a1", "refresh_token": "secret-r1"})
    transport = Mock(post=AsyncMock(return_value=reply))
    with patch("backend.blocks.asana._oauth.Requests", return_value=transport):
        with pytest.raises(ValueError) as caught:
            await _oauth_handler().exchange_code_for_tokens("c", [], "v")

    assert "secret" not in str(caught.value)
    assert caught.value.__cause__ is None
    assert "secret" not in str(caught.value.__context__)


async def test_revoking_sends_the_refresh_token_and_follows_no_redirect():
    transport = Mock(post=AsyncMock(return_value=_response(200, {})))
    with patch("backend.blocks.asana._oauth.Requests", return_value=transport):
        revoked = await _oauth_handler().revoke_tokens(_signed_in())

    sent = transport.post.await_args.kwargs
    assert revoked
    assert sent["data"]["token"] == "r0"
    assert sent["allow_redirects"] is False


async def test_a_refresh_without_a_new_refresh_token_keeps_the_old_one():
    old = _signed_in()
    tokens = {"access_token": "a1", "expires_in": 3600, "token_type": "bearer"}
    transport = Mock(post=AsyncMock(return_value=_response(200, tokens)))
    with patch("backend.blocks.asana._oauth.Requests", return_value=transport):
        refreshed = await _oauth_handler().refresh_tokens(old)

    assert refreshed.id == old.id
    assert refreshed.access_token.get_secret_value() == "a1"
    assert refreshed.refresh_token is not None
    assert refreshed.refresh_token.get_secret_value() == "r0"
    assert refreshed.username == "robin@example.com"
    assert refreshed.scopes == old.scopes
    assert transport.post.await_args.kwargs["allow_redirects"] is False


@pytest.mark.parametrize(
    "status, error",
    [(400, HTTPClientError), (503, HTTPServerError)],
    ids=["refused", "outage"],
)
async def test_a_failed_refresh_keeps_its_status_and_kind(status, error):
    reply = _response(status, {"error": "invalid_grant"})
    transport = Mock(post=AsyncMock(return_value=reply))
    with patch("backend.blocks.asana._oauth.Requests", return_value=transport):
        with pytest.raises((HTTPClientError, HTTPServerError)) as caught:
            await _oauth_handler().refresh_tokens(_signed_in())

    assert type(caught.value) is error
    assert caught.value.status_code == status


def test_refreshes_take_the_credential_lock():
    # Asana reuses its refresh token, but a lock-free refresh saves its copy
    # without re-reading storage and would overwrite a reconnect made meanwhile.
    assert AsanaOAuthHandler.ROTATES_REFRESH_TOKEN is True


def _signed_in() -> OAuth2Credentials:
    return OAuth2Credentials(
        provider="asana",
        access_token=SecretStr("a0"),
        refresh_token=SecretStr("r0"),
        access_token_expires_at=0,
        scopes=["tasks:read"],
        username="robin@example.com",
    )
