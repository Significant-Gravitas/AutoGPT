"""The Graph client: what it sends, what it retries, and what it says when
Microsoft refuses."""

import logging

import aiohttp
import pytest

from backend.blocks.outlook._api import GraphAPI, item_path
from backend.blocks.outlook._auth import TEST_CREDENTIALS
from backend.blocks.outlook._errors import OutlookError, OutlookUnavailableError
from backend.copilot.tools.utils import credential_rejection_status
from backend.util.request import HTTPServerError, ResponseTooLargeError

from .conftest import FakeGraph, refusal, reply

INBOX = "/me/mailFolders/inbox"


def api(service="mail", **changes) -> GraphAPI:
    return GraphAPI(TEST_CREDENTIALS.model_copy(update=changes), service)


async def test_every_call_asks_for_ids_that_survive_a_move(graph: FakeGraph):
    graph.on("GET", INBOX, reply({"id": "f1"}))
    await api().get("me/mailFolders/inbox", prefer='outlook.timezone="UTC"')
    (call,) = graph.calls
    assert call.headers == {
        "Authorization": "Bearer mock-microsoft-access-token",
        "Prefer": 'IdType="ImmutableId", outlook.timezone="UTC"',
    }


async def test_a_limited_read_waits_as_long_as_microsoft_asks(graph: FakeGraph):
    graph.on(
        "GET",
        INBOX,
        reply(status=429, headers={"Retry-After": "7"}),
        reply(status=503),
        reply({"id": "f1"}),
    )
    assert await api().get("me/mailFolders/inbox") == {"id": "f1"}
    assert graph.waits == [7, 2]


async def test_a_long_wait_is_reported_instead_of_sat_out(graph: FakeGraph):
    graph.on("GET", INBOX, reply(status=429, headers={"Retry-After": "300"}))
    with pytest.raises(OutlookError, match="Wait about 300 seconds") as caught:
        await api().get("me/mailFolders/inbox")
    assert caught.value.status_code == 429
    assert graph.waits == [] and len(graph.calls) == 1


async def test_a_read_that_keeps_failing_stops_after_three_tries(graph: FakeGraph):
    graph.on("GET", INBOX, aiohttp.ClientConnectionError(), reply(status=502))
    with pytest.raises(HTTPServerError, match="Try again in a few minutes"):
        await api().get("me/mailFolders/inbox")
    assert len(graph.calls) == 3


@pytest.mark.parametrize("answer", [reply(status=429), reply(status=503)])
async def test_a_write_goes_out_once(graph: FakeGraph, answer):
    graph.on("POST", "/me/messages", answer)
    with pytest.raises((OutlookError, HTTPServerError)):
        await api().post("me/messages", {})
    assert len(graph.calls) == 1 and graph.waits == []


async def test_a_write_without_an_answer_says_to_check_first(graph: FakeGraph):
    graph.on("PATCH", "/me/messages/m1", TimeoutError())
    with pytest.raises(OutlookUnavailableError, match="Check Outlook"):
        await api().patch("me/messages/m1", {"isRead": True})
    assert len(graph.calls) == 1


async def test_a_write_microsoft_timed_out_on_says_to_check_first(graph: FakeGraph):
    graph.on("PATCH", "/me/messages/m1", reply(status=408))
    with pytest.raises(OutlookUnavailableError, match="Check Outlook"):
        await api().patch("me/messages/m1", {"isRead": True})


async def test_a_write_answered_with_nonsense_says_to_check_first(graph: FakeGraph):
    broken = reply({})
    broken.content = b"<html>"
    graph.on("PATCH", "/me/messages/m1", broken)
    with pytest.raises(HTTPServerError, match="Check Outlook"):
        await api().patch("me/messages/m1", {"isRead": True})


async def test_a_write_with_too_long_an_answer_says_to_check_first(graph: FakeGraph):
    graph.on("POST", "/me/messages", ResponseTooLargeError("too long"))
    with pytest.raises(HTTPServerError, match="Check Outlook"):
        await api().post("me/messages", {})


async def test_a_revoked_connection_asks_for_a_new_sign_in(graph: FakeGraph):
    # Graph can answer a dead token with no body at all.
    graph.on("GET", INBOX, reply(status=401))
    with pytest.raises(OutlookError, match="sign in to this account again") as caught:
        await api().get("me/mailFolders/inbox")
    assert credential_rejection_status(caught.value) == 401


async def test_a_missing_permission_names_what_to_approve(graph: FakeGraph):
    graph.on("GET", INBOX, refusal(403, "ErrorAccessDenied"))
    with pytest.raises(OutlookError, match="Connect Microsoft again and approve mail"):
        await api(scopes=["Calendars.ReadWrite"]).get("me/mailFolders/inbox")


async def test_a_refusal_despite_permission_points_to_the_administrator(
    graph: FakeGraph,
):
    graph.on("GET", INBOX, refusal(403, "ErrorAccessDenied"))
    with pytest.raises(OutlookError, match="Ask your Microsoft administrator"):
        await api().get("me/mailFolders/inbox")


async def test_an_unapproved_app_uses_the_connections_own_wording(graph: FakeGraph):
    graph.on("GET", INBOX, refusal(403, "Forbidden", "AADSTS90094: needs approval"))
    with pytest.raises(OutlookError, match="administrator needs to approve access"):
        await api().get("me/mailFolders/inbox")


async def test_a_personal_account_is_not_sent_to_an_administrator(graph: FakeGraph):
    graph.on("GET", INBOX, refusal(403, "ErrorAccessDenied"))
    personal = {
        "microsoft_identity": {
            "tenant_id": "t",
            "account_id": "a",
            "account_type": "personal",
        }
    }
    with pytest.raises(OutlookError, match="Sign in to Outlook on the web") as caught:
        await api(metadata=personal).get("me/mailFolders/inbox")
    assert "administrator" not in str(caught.value)


@pytest.mark.parametrize(
    "answer, said",
    [
        (refusal(404, "ErrorItemNotFound"), "could not find that item"),
        (refusal(404, "MailboxNotEnabledForRESTAPI"), "no Outlook mailbox"),
        (refusal(400, "ErrorInvalidRecipients"), "refused one of the email addresses"),
        (reply(status=413), "larger than the mailbox allows"),
        (refusal(400, "ErrorSomethingNew"), r"\(ErrorSomethingNew\)"),
        (refusal(400, "odd <b>code</b>"), r"\(HTTP 400\)"),
        (reply(status=302), r"\(HTTP 302\)"),
    ],
)
async def test_refusals_are_worded_for_the_mailbox_owner(
    graph: FakeGraph, answer, said, caplog
):
    graph.on("GET", INBOX, answer)
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(OutlookError, match=said) as caught:
            await api().get("me/mailFolders/inbox")
    for leaked in ("Secret detail", "mock-microsoft-access-token", "<b>"):
        assert leaked not in str(caught.value) + caplog.text


@pytest.mark.parametrize(
    "token",
    [
        "https://evil.example/v1.0/me/messages",
        "https://graph.microsoft.com@evil.example/v1.0/me/messages",
        "http://graph.microsoft.com/v1.0/me/messages",
        "https://graph.microsoft.com:444/v1.0/me/messages",
        "https://graph.microsoft.com/v1.0/me/contacts",
        "https://graph.microsoft.com/v1.0/me/chats/c1/messages",
        "https://graph.microsoft.com/v1.0/users/u1/messages",
        "https://graph.microsoft.com/v1.0/me/messages/../chats/c1/messages",
        "https://graph.microsoft.com/v1.0/me/messages/%2e%2e/chats/c1/messages",
        "https://graph.microsoft.com/v1.0/me/messages/%252e%252e/chats/messages",
        "https://graph.microsoft.com/v1.0/me/messages\\..\\chats/c1/messages",
        "https://graph.microsoft.com/v1.0/me/messages%5C..%5Cchats/c1/messages",
        "https://graph.microsoft.com/v1.0/me/messages/.\t./chats/c1/messages",
        "https://graph.microsoft.com/v1.0/me/messages/ /messages",
        "https://graph.microsoft.com/beta/me/messages",
        "https://[bad/me/messages",
        "2",
    ],
)
async def test_a_page_token_can_only_lead_back_to_the_same_list(
    graph: FakeGraph, token
):
    with pytest.raises(ValueError, match="page token is not from this block"):
        await api().get_page(token, "messages")
    assert graph.calls == []


@pytest.mark.parametrize(
    "path",
    [
        "me/messages",
        "me/mailFolders/inbox/messages",
        "me/mailFolders('AA%2Fb%3D')/messages",
    ],
)
async def test_a_next_link_in_any_of_graphs_forms_is_followed(graph: FakeGraph, path):
    graph.on("GET", ".*", reply({"value": []}))
    link = f"https://graph.microsoft.com/v1.0/{path}?$skip=10"
    assert await api().get_page(link, "messages") == {"value": []}


@pytest.mark.parametrize("item_id", ["", "../users", "a/../b", "id?$select=x", "a b"])
def test_an_id_that_could_change_the_request_is_refused(item_id):
    with pytest.raises(ValueError, match="not an Outlook ID"):
        item_path("me/messages", item_id)


def test_an_id_with_slashes_stays_one_part_of_the_path():
    assert item_path("me/messages", " AA/b+c= ") == "me/messages/AA%2Fb%2Bc%3D"
