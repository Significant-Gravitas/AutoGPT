"""The fake Postmark: what it keeps, whose inbox it shows, and what it refuses.

Most of these call ``FakePostmark.handle`` directly. The last one sends
through the running server with postmarker, the client the platform's
``EmailSender`` uses, making the calls it makes: a journey can only read an
email the real client managed to send. Like the fake, these import nothing from
the backend, which needs a generated Prisma client.
"""

import json
import urllib.parse
import urllib.request
from http import HTTPStatus
from typing import Any

import pytest
from postmarker.core import PostmarkClient
from postmarker.exceptions import ClientError
from scripted_model.fake_postmark import FakePostmark, serves

TOKEN = "fake-postmark-accepts-any-token"  # pragma: allowlist secret
SERVER = {"x-postmark-server-token": TOKEN}


def send(fake: FakePostmark, **fields: Any) -> tuple[HTTPStatus, Any]:
    message = {
        "From": "AutoGPT <notify@agpt.co>",
        "To": "sam@example.com",
        "Subject": "Hello",
        "TextBody": "Hi",
        **fields,
    }
    return fake.handle("POST", "/email", "", json.dumps(message).encode(), SERVER)


def inbox(fake: FakePostmark, address: str | None = None) -> list[dict[str, Any]]:
    query = urllib.parse.urlencode({"to": address}) if address else ""
    status, payload = fake.handle("GET", "/__postmark__/messages", query, b"", {})
    assert status == HTTPStatus.OK
    return payload["messages"]


def forget(fake: FakePostmark, address: str | None) -> tuple[HTTPStatus, Any]:
    query = urllib.parse.urlencode({"to": address}) if address else ""
    return fake.handle("DELETE", "/__postmark__/messages", query, b"", {})


def test_a_send_is_kept_and_answered_as_postmark_answers():
    fake = FakePostmark()

    status, answer = send(
        fake,
        HtmlBody="<p>Hi</p>",
        Tag="verdict",
        ReplyTo="hello@agpt.co",
        Headers=[{"Name": "List-Unsubscribe", "Value": "<https://x/unsubscribe>"}],
        Attachments=[{"Name": "a.png", "Content": "aGk=", "ContentType": "image/png"}],
        TrackOpens=False,
        TrackLinks="None",
    )

    assert status == HTTPStatus.OK
    [kept] = inbox(fake, "sam@example.com")
    assert answer == {
        "To": "sam@example.com",
        "SubmittedAt": kept["submitted_at"],
        "MessageID": kept["id"],
        "ErrorCode": 0,
        "Message": "OK",
    }
    assert kept | {"id": "-", "submitted_at": "-"} == {
        "id": "-",
        "submitted_at": "-",
        "stream": "outbound",
        "from": "AutoGPT <notify@agpt.co>",
        "to": ["sam@example.com"],
        "cc": [],
        "bcc": [],
        "reply_to": "hello@agpt.co",
        "subject": "Hello",
        "tag": "verdict",
        "html_body": "<p>Hi</p>",
        "text_body": "Hi",
        "headers": {"List-Unsubscribe": "<https://x/unsubscribe>"},
        "track_opens": False,
        "track_links": "None",
        "metadata": None,
        "attachments": [{"name": "a.png", "content_type": "image/png"}],
    }


def test_each_address_reads_and_clears_only_its_own_inbox():
    fake = FakePostmark()
    send(fake, To="ana@example.com", Subject="For Ana")
    send(fake, To="ben@example.com", Subject="For Ben")

    assert [m["subject"] for m in inbox(fake)] == ["For Ana", "For Ben"]
    assert [m["subject"] for m in inbox(fake, "ana@example.com")] == ["For Ana"]

    assert forget(fake, "ana@example.com") == (HTTPStatus.OK, {"deleted": 1})
    assert inbox(fake, "ana@example.com") == []
    assert [m["subject"] for m in inbox(fake, "ben@example.com")] == ["For Ben"]


def test_forgetting_needs_an_address_so_other_journeys_keep_their_mail():
    fake = FakePostmark()
    send(fake)

    status, _ = forget(fake, None)

    assert status == HTTPStatus.BAD_REQUEST
    assert len(inbox(fake)) == 1


@pytest.mark.parametrize(
    "address",
    ["sam@example.com", "SAM@EXAMPLE.COM", "cc@example.com", "hidden@example.com"],
)
def test_an_address_finds_its_email_in_any_case_and_in_cc_or_bcc(address: str):
    fake = FakePostmark()
    send(
        fake,
        To="Sam <Sam@Example.com>",
        Cc="cc@example.com",
        Bcc="Hidden <hidden@example.com>",
    )

    assert [m["subject"] for m in inbox(fake, address)] == ["Hello"]
    assert inbox(fake, "someone-else@example.com") == []


@pytest.mark.parametrize(
    "headers, body, status, code",
    [
        pytest.param(
            {"x-postmark-account-token": "account"},
            {"From": "a@agpt.co", "To": "sam@example.com", "TextBody": "Hi"},
            HTTPStatus.UNAUTHORIZED,
            10,
            id="account-token-only",
        ),
        pytest.param(
            SERVER, b"{not json", HTTPStatus.UNPROCESSABLE_ENTITY, 402, id="not-json"
        ),
        pytest.param(
            SERVER, [], HTTPStatus.UNPROCESSABLE_ENTITY, 402, id="not-an-object"
        ),
        pytest.param(
            SERVER,
            {"To": "sam@example.com", "TextBody": "Hi"},
            HTTPStatus.UNPROCESSABLE_ENTITY,
            300,
            id="no-sender",
        ),
        pytest.param(
            SERVER,
            {"From": "a@agpt.co", "To": "", "TextBody": "Hi"},
            HTTPStatus.UNPROCESSABLE_ENTITY,
            300,
            id="no-recipient",
        ),
        pytest.param(
            SERVER,
            {"From": "a@agpt.co", "To": "sam@example.com"},
            HTTPStatus.UNPROCESSABLE_ENTITY,
            300,
            id="no-body",
        ),
    ],
)
def test_a_send_postmark_would_refuse_is_refused_and_not_kept(
    headers: dict[str, str], body: Any, status: HTTPStatus, code: int
):
    fake = FakePostmark()
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()

    answer = fake.handle("POST", "/email", "", raw, headers)

    assert answer[0] == status
    assert answer[1]["ErrorCode"] == code
    assert inbox(fake) == []


def test_a_call_the_fake_doesnt_model_gets_a_404_naming_it():
    status, answer = FakePostmark().handle("POST", "/email/batch", "", b"[]", SERVER)

    assert status == HTTPStatus.NOT_FOUND
    assert answer["ErrorCode"] == 404
    assert "POST /email/batch" in answer["Message"]


def test_no_address_is_suppressed():
    answer = FakePostmark().handle(
        "GET",
        "/message-streams/outbound/suppressions/dump",
        "EmailAddress=sam%40example.com",
        b"",
        SERVER,
    )

    assert answer == (HTTPStatus.OK, {"Suppressions": []})


@pytest.mark.parametrize(
    "path, headers, fakes",
    [
        pytest.param("/email", SERVER, True, id="server-token"),
        pytest.param(
            "/email", {"x-postmark-account-token": "a"}, True, id="account-token"
        ),
        pytest.param("/__postmark__/messages", {}, True, id="inbox"),
        pytest.param("/email", {}, False, id="no-token"),
        pytest.param("/api/v1/messages", {}, False, id="the-model"),
    ],
)
def test_only_requests_for_postmark_reach_the_fake(
    path: str, headers: dict[str, str], fakes: bool
):
    assert serves(path, headers) is fakes


def test_the_platforms_client_sends_through_the_fake(scripted_model):
    client = PostmarkClient(server_token=TOKEN, root_api_url=f"{scripted_model.url}/")

    # What EmailSender.send_email_or_raise sends for an auth email.
    client.emails.send(
        From="invalid@invalid.com",
        To="sam@example.com",
        Subject="Reset your password",
        HtmlBody="<p>Reset</p>",
        TextBody="Reset",
        MessageStream="outbound",
        Tag="auth",
        TrackOpens=False,
        TrackLinks="None",
    )

    # EmailSender.is_suppressed's lookup.
    assert client.call(
        "GET",
        "message-streams/outbound/suppressions/dump",
        EmailAddress="sam@example.com",
    ) == {"Suppressions": []}
    query = urllib.parse.urlencode({"to": "sam@example.com"})
    with urllib.request.urlopen(
        f"{scripted_model.url}/__postmark__/messages?{query}", timeout=10
    ) as response:
        [kept] = json.loads(response.read())["messages"]
    assert kept["subject"] == "Reset your password"
    assert kept["tag"] == "auth"
    assert (kept["track_opens"], kept["track_links"]) == (False, "None")
    with pytest.raises(ClientError) as refused:
        client.emails.send_batch(
            {"From": "a@agpt.co", "To": "sam@example.com", "TextBody": "Hi"}
        )
    assert refused.value.error_code == 404
