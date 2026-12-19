"""Zendesk client and blocks against a mocked HTTP layer (no real API calls)."""

import base64
from unittest.mock import AsyncMock, Mock, patch

import pytest
from pydantic import ValidationError

from backend.blocks.zendesk._api import (
    ZendeskClient,
    ZendeskError,
    ZendeskTicket,
    account_host,
)
from backend.blocks.zendesk._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.blocks.zendesk.comments import (
    ZendeskAddInternalNoteBlock,
    ZendeskReplyToTicketBlock,
)
from backend.blocks.zendesk.tickets import (
    ZendeskCreateTicketBlock,
    ZendeskGetTicketBlock,
    ZendeskUpdateTicketBlock,
    new_ticket_body,
)
from backend.copilot.tools.utils import credential_rejection_status
from backend.data.execution import ExecutionContext
from backend.sdk import BlockEffect, SecretStr
from backend.util import json
from backend.util.exceptions import BlockExecutionError
from backend.util.request import HTTPServerError

_TICKET = {"id": 7, "subject": "Double charge", "status": "open"}


def _response(status: int, body: object) -> Mock:
    content = json.dumps(body).encode()
    response = Mock(ok=200 <= status < 300, status=status, content=content)
    response.json.return_value = body
    return response


def _client(*responses: Mock, credentials=TEST_CREDENTIALS):
    client = ZendeskClient(credentials)
    request = AsyncMock(side_effect=list(responses))
    client._requests.request = request
    client._once.request = request
    return client, request


async def test_requests_go_to_the_logins_account_with_a_token_login():
    client, request = _client(_response(200, {"ticket": _TICKET}))

    await client.get_ticket(7)

    call = request.await_args
    assert call.args == ("GET", "https://acme.zendesk.com/api/v2/tickets/7")
    sent = call.kwargs["headers"]["Authorization"].removeprefix("Basic ")
    assert base64.b64decode(sent).decode() == (
        "agent@example.com/token:mock-zendesk-token"
    )


async def test_a_login_already_in_token_form_is_not_suffixed_twice():
    credentials = TEST_CREDENTIALS.model_copy(
        update={"username": SecretStr("agent@example.com/token")}
    )
    client, request = _client(
        _response(200, {"ticket": _TICKET}), credentials=credentials
    )

    await client.get_ticket(7)

    sent = request.await_args.kwargs["headers"]["Authorization"].removeprefix("Basic ")
    assert base64.b64decode(sent).decode().startswith("agent@example.com/token:")


@pytest.mark.parametrize(
    "scope, host",
    [
        ("https://acme.zendesk.com", "acme.zendesk.com"),
        ("https://ACME.zendesk.com:443", "acme.zendesk.com"),
        ("https://acme", "acme.zendesk.com"),
    ],
)
def test_the_account_server_comes_from_the_logins_scope(scope: str, host: str):
    assert account_host(scope) == host


@pytest.mark.parametrize(
    "scope",
    [
        None,
        "",
        "https://zendesk.example.com",
        "https://acme.zendesk.com.example.com",
        "https://acme.zendesk.com:8443",
        "https://a.b.zendesk.com",
        "smtp://acme.zendesk.com",
    ],
)
def test_a_login_is_never_sent_to_a_server_that_is_not_a_zendesk_account(
    scope: str | None,
):
    with pytest.raises(ValueError, match="yourcompany.zendesk.com"):
        account_host(scope)


async def test_search_is_limited_to_tickets():
    client, request = _client(_response(200, {"results": [_TICKET], "count": 41}))

    tickets, total = await client.search_tickets(
        "status:open ticket_type:incident", 25, "updated_at", "desc"
    )

    assert [t.id for t in tickets] == [7] and total == 41
    query = request.await_args.kwargs["params"]["query"]
    assert query == "type:ticket status:open ticket_type:incident"
    with pytest.raises(ValueError, match="type: term"):
        await client.search_tickets("refund Type:user", 25, "updated_at", "desc")
    assert request.await_count == 1


async def test_comments_are_the_newest_page_returned_oldest_first():
    newest_first = [{"id": 3, "body": "c"}, {"id": 2, "body": "b"}, {"id": 1}]
    client, request = _client(_response(200, {"comments": newest_first}))

    comments = await client.list_comments(7)

    assert [c.id for c in comments] == [1, 2, 3]
    assert request.await_args.kwargs["params"]["sort_order"] == "desc"


async def test_only_a_comment_is_sent_once():
    """A 5xx after Zendesk saved a comment must not post it twice; a new ticket
    is retried because its idempotency key makes a repeat return the first."""
    client = ZendeskClient(TEST_CREDENTIALS)
    assert client._requests.retry_max_attempts == 3
    assert client._once.retry_max_attempts == 1
    client._requests.request = AsyncMock(
        return_value=_response(200, {"ticket": _TICKET})
    )
    client._once.request = AsyncMock(return_value=_response(201, {"ticket": _TICKET}))

    await client.get_ticket(7)
    await client.update_ticket(7, {"status": "pending"})
    await client.create_ticket({"subject": "s", "comment": {"body": "b"}}, "key-1")
    await client.add_comment(7, "Thanks", public=True)

    retried = client._requests.request.await_args_list
    assert [c.args[0] for c in retried] == ["GET", "PUT", "POST"]
    assert retried[2].kwargs["headers"]["Idempotency-Key"] == "key-1"
    assert "Idempotency-Key" not in retried[1].kwargs["headers"]
    assert [c.args[0] for c in client._once.request.await_args_list] == ["PUT"]


@pytest.mark.parametrize(
    "node_exec_id, key",
    [("node-exec-7", "autogpt-node-exec-7"), (None, None)],
    ids=["executor-run", "no-run-id"],
)
async def test_a_new_ticket_is_keyed_to_its_block_run(node_exec_id, key):
    block = ZendeskCreateTicketBlock()
    create = AsyncMock(return_value=ZendeskTicket(id=7))
    block.create = create
    context = ExecutionContext(node_exec_id=node_exec_id)

    for _ in range(2):
        async for _ in block.run(
            _create_input(),
            credentials=TEST_CREDENTIALS,
            execution_context=context,
        ):
            pass

    first, second = (call.args[2] for call in create.await_args_list)
    if key:
        assert first == second == key
    else:
        # Without a run id each run gets its own key, never a shared one.
        assert first != second and first.startswith("autogpt-")


@pytest.mark.parametrize(
    "block, public",
    [(ZendeskReplyToTicketBlock, True), (ZendeskAddInternalNoteBlock, False)],
)
async def test_a_reply_is_public_and_a_note_is_not(
    block, public: bool, monkeypatch: pytest.MonkeyPatch
):
    """The two blocks' effects rest on this flag: a note must never reach the requester."""
    client, request = _client(_response(200, {"ticket": _TICKET}))
    monkeypatch.setattr(
        "backend.blocks.zendesk.comments.ZendeskClient", lambda credentials: client
    )

    async for _ in block().run(
        block.Input(credentials=TEST_CREDENTIALS_INPUT, ticket_id=7, body="Hi"),
        credentials=TEST_CREDENTIALS,
    ):
        pass

    assert request.await_args.kwargs["json"] == {
        "ticket": {"comment": {"body": "Hi", "public": public}}
    }


def _create_input(**fields) -> ZendeskCreateTicketBlock.Input:
    return ZendeskCreateTicketBlock.Input(
        credentials=TEST_CREDENTIALS_INPUT, subject="Double charge", body="Hi", **fields
    )


@pytest.mark.parametrize(
    "fields, requester",
    [
        ({}, None),
        (
            {"requester_email": " jo.smith@example.com "},
            {"name": "jo.smith", "email": "jo.smith@example.com"},
        ),
        (
            {"requester_email": "jo@example.com", "requester_name": "Jo"},
            {"name": "Jo", "email": "jo@example.com"},
        ),
        (
            {"requester_email": "jo@example.com", "requester_name": "  "},
            {"name": "jo", "email": "jo@example.com"},
        ),
    ],
    ids=["none", "email-only", "email-and-name", "blank-name"],
)
def test_a_new_ticket_names_its_requester_only_when_given(fields, requester):
    body = new_ticket_body(_create_input(**fields))

    assert body.get("requester") == requester
    assert body["comment"] == {"body": "Hi"}
    assert "priority" not in body and "tags" not in body


async def test_an_update_sends_only_the_fields_set_and_refuses_none():
    block = ZendeskUpdateTicketBlock()
    update = AsyncMock(return_value=Mock())
    block.update = update

    async for _ in block.run(
        block.Input(credentials=TEST_CREDENTIALS_INPUT, ticket_id=7, status="solved"),
        credentials=TEST_CREDENTIALS,
    ):
        pass
    assert update.await_args.args[2] == {"status": "solved"}

    with pytest.raises(ValueError, match="status, priority or assignee"):
        async for _ in block.run(
            block.Input(credentials=TEST_CREDENTIALS_INPUT, ticket_id=7),
            credentials=TEST_CREDENTIALS,
        ):
            pass


@pytest.mark.parametrize(
    "status, says, rejected",
    [(401, "Admin Center", 401), (404, "no such record", None)],
    ids=["rejected-login", "missing-ticket"],
)
async def test_a_refusal_is_the_users_to_fix_and_a_rejected_login_reaches_reconnect(
    status: int, says: str, rejected: int | None
):
    client, _ = _client(_response(status, {"error": "Couldn't authenticate you"}))

    with (
        patch("backend.blocks.zendesk.tickets.ZendeskClient", return_value=client),
        pytest.raises(BlockExecutionError, match=says) as caught,
    ):
        async for _ in ZendeskGetTicketBlock().execute(
            {"credentials": TEST_CREDENTIALS_INPUT, "ticket_id": 7},
            execution_context=ExecutionContext(),
            credentials=TEST_CREDENTIALS,
        ):
            pass

    assert credential_rejection_status(caught.value) == rejected


@pytest.mark.parametrize(
    "body, says",
    [
        (
            {
                "error": "RecordInvalid",
                "description": "Record validation errors",
                "details": {
                    "requester": [{"description": "Requester: Email is invalid"}]
                },
            },
            "Record validation errors requester",
        ),
        ({"error": "InvalidEndpoint"}, "Zendesk error 422: InvalidEndpoint"),
        (
            {"error": {"title": "Invalid", "message": "Subject is too long"}},
            "422: Subject is too long",
        ),
    ],
    ids=["description-and-details", "code-only", "title-and-message"],
)
async def test_a_validation_error_keeps_zendesks_reasons(body: dict, says: str):
    client, _ = _client(_response(422, body))

    with pytest.raises(ZendeskError, match=says):
        await client.create_ticket({}, "key-1")


@pytest.mark.parametrize(
    "block",
    [ZendeskCreateTicketBlock, ZendeskReplyToTicketBlock],
    ids=["create-ticket", "reply"],
)
def test_a_block_that_writes_to_the_requester_asks_first(block):
    """In chat, an EXTERNAL call waits for the user's OK; a workflow step no
    longer pauses on its own (a Human In The Loop block does that)."""
    assert block().effect is BlockEffect.EXTERNAL


async def test_a_zendesk_outage_is_a_server_error():
    client, _ = _client(_response(503, {"error": "unavailable"}))

    with pytest.raises(HTTPServerError):
        await client.get_ticket(7)


@pytest.mark.parametrize(
    "call",
    [
        lambda c: c.get_ticket(7),
        lambda c: c.search_tickets("", 25, "updated_at", "desc"),
        lambda c: c.list_view_tickets(360001234, 25),
        lambda c: c.list_comments(7),
        lambda c: c.get_user(9),
    ],
    ids=["ticket", "search", "view", "comments", "user"],
)
async def test_a_malformed_success_body_is_a_validation_error(call):
    client, _ = _client(_response(200, {"unexpected": True}))

    with pytest.raises(ValidationError):
        await call(client)
