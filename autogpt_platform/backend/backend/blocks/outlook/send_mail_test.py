"""Sending, drafting, replying and forwarding, and what is left behind when a
step fails."""

import base64
from pathlib import Path
from unittest.mock import patch

import pytest

from backend.blocks.outlook._compose import UPLOAD_SESSION_BYTES
from backend.blocks.outlook.answer_mail import OutlookDraftReplyBlock, OutlookReplyBlock
from backend.blocks.outlook.forward_mail import OutlookForwardBlock
from backend.blocks.outlook.write_mail import (
    OutlookCreateDraftBlock,
    OutlookSendEmailBlock,
)
from backend.util.exceptions import (
    BlockExecutionError,
    BlockInputError,
    BlockUnknownError,
)

from .conftest import FakeGraph, listing, refusal, reply, run_block

UPLOAD_URL = "https://outlook.office.com/api/v2.0/Sessions('s1')?authtoken=abc"
EMAIL = {
    "to": ["sam@example.com"],
    "subject": "Quote",
    "body": "Tuesday works.",
}


def person(address: str) -> dict:
    return {"emailAddress": {"address": address}}


def draft(**fields) -> dict:
    return {
        "id": "d1",
        "conversationId": "c1",
        "isDraft": True,
        "webLink": "https://outlook.office365.com/d1",
        "toRecipients": [person("sam@example.com")],
        "body": {
            "contentType": "html",
            "content": '<html><body lang="EN"><hr>From: Sam</body></html>',
        },
        **fields,
    }


@pytest.fixture
def files(tmp_path: Path):
    """Files named in `attachments` are read from tmp_path."""

    async def store(file, execution_context, return_format):
        assert return_format == "for_local_processing"
        return file

    with (
        patch("backend.blocks.outlook._compose.store_media_file", store),
        patch(
            "backend.blocks.outlook._compose.get_exec_file_path",
            lambda run, path: str(tmp_path / path),
        ),
    ):
        yield tmp_path


def sending(graph: FakeGraph) -> None:
    graph.on("POST", "/me/messages", reply(draft(), 201))
    graph.on("POST", "/me/messages/d1/send", reply(status=202))
    graph.on("GET", "/me/messages/d1", reply(draft()))
    graph.on("DELETE", "/me/messages/d1", reply(status=204))


async def test_sending_returns_ids_that_microsofts_own_send_would_not(
    graph: FakeGraph,
):
    sending(graph)
    outputs = await run_block(
        OutlookSendEmailBlock(), **EMAIL, bcc=["Boss@example.com", "boss@example.com"]
    )
    assert graph.only("POST", "/me/messages").body == {
        "subject": "Quote",
        "body": {"contentType": "Text", "content": "Tuesday works."},
        "toRecipients": [person("sam@example.com")],
        "ccRecipients": [],
        "bccRecipients": [person("Boss@example.com")],
    }
    assert graph.sent("POST") == ["/me/messages", "/me/messages/d1/send"]
    assert outputs == {
        "message_id": "d1",
        "conversation_id": "c1",
        "status": "accepted",
    }


@pytest.mark.parametrize(
    "body, content_type, sent_as",
    [
        ("<p>Hi</p>", "auto", "HTML"),
        ("Hi", "auto", "Text"),
        ("Ask Sam <sam@example.com> if a < b", "auto", "Text"),
        ("Dear <name>", "auto", "Text"),
        ("<del>Old quote</del>", "auto", "HTML"),
        ("x" * 600 + "<br>Hi", "auto", "HTML"),
        ("Is 3 < 5 > 2?", "plain", "Text"),
        ("Hi", "html", "HTML"),
    ],
)
async def test_a_body_is_sent_as_text_or_html(
    graph: FakeGraph, body, content_type, sent_as
):
    sending(graph)
    await run_block(
        OutlookSendEmailBlock(), **{**EMAIL, "body": body}, content_type=content_type
    )
    assert graph.calls[0].body["body"] == {"contentType": sent_as, "content": body}


async def test_bad_addresses_are_all_named_before_anything_is_written(
    graph: FakeGraph,
):
    with pytest.raises(BlockExecutionError, match="'sam' in to, 'x@y' in cc"):
        await run_block(
            OutlookSendEmailBlock(), **{**EMAIL, "to": ["sam"], "cc": ["x@y"]}
        )
    assert graph.calls == []


async def test_a_refused_send_leaves_no_draft_behind(graph: FakeGraph):
    graph.on("POST", "/me/messages", reply(draft(), 201))
    graph.on("POST", "/me/messages/d1/send", refusal(400, "ErrorInvalidRecipients"))
    graph.on("GET", "/me/messages/d1", reply(draft()))
    graph.on("DELETE", "/me/messages/d1", reply(status=204))
    with pytest.raises(BlockExecutionError, match="one of the email addresses"):
        await run_block(OutlookSendEmailBlock(), **EMAIL)
    assert graph.sent("DELETE") == ["/me/messages/d1"]


@pytest.mark.parametrize(
    "answer, raised",
    [
        (TimeoutError(), BlockExecutionError),
        (reply(status=504), BlockUnknownError),
    ],
)
async def test_a_send_that_may_have_worked_is_neither_repeated_nor_deleted(
    graph: FakeGraph, answer, raised
):
    graph.on("POST", "/me/messages", reply(draft(), 201))
    graph.on("POST", "/me/messages/d1/send", answer)
    with pytest.raises(raised, match="Check Sent Items and Drafts"):
        await run_block(OutlookSendEmailBlock(), **EMAIL)
    assert graph.sent("DELETE") == []
    assert graph.sent("POST").count("/me/messages/d1/send") == 1


async def test_small_files_go_in_one_call_before_sending(graph: FakeGraph, files):
    sending(graph)
    graph.on("POST", "/me/messages/d1/attachments", reply({"id": "a1"}, 201))
    (files / "quote.pdf").write_bytes(b"pdf")
    await run_block(OutlookSendEmailBlock(), **EMAIL, attachments=["quote.pdf"])
    assert graph.sent("POST") == [
        "/me/messages",
        "/me/messages/d1/attachments",
        "/me/messages/d1/send",
    ]
    assert graph.calls[1].body == {
        "@odata.type": "#microsoft.graph.fileAttachment",
        "name": "quote.pdf",
        "contentType": "application/pdf",
        "contentBytes": base64.b64encode(b"pdf").decode(),
    }


async def test_a_file_of_3_mb_is_uploaded_in_ranges_without_the_users_token(
    graph: FakeGraph, files
):
    sending(graph)
    session = "/me/messages/d1/attachments/createUploadSession"
    graph.on("POST", session, reply({"uploadUrl": UPLOAD_URL}, 201))
    graph.on("PUT", r"/api/v2.0/Sessions\('s1'\)", reply({}), reply(status=201))
    content = bytes(UPLOAD_SESSION_BYTES) + b"end"
    (files / "plan.pdf").write_bytes(content)

    await run_block(OutlookSendEmailBlock(), **EMAIL, attachments=["plan.pdf"])

    size = len(content)
    assert graph.only("POST", session).body == {
        "AttachmentItem": {
            "attachmentType": "file",
            "name": "plan.pdf",
            "contentType": "application/pdf",
            "size": size,
        }
    }
    puts = [call for call in graph.calls if call.method == "PUT"]
    assert b"".join(call.data or b"" for call in puts) == content
    assert [call.url for call in puts] == [UPLOAD_URL] * 2
    assert [call.headers for call in puts] == [
        {
            "Content-Type": "application/octet-stream",
            "Content-Range": f"bytes {span}/{size}",
        }
        for span in (f"0-{size - 4}", f"{size - 3}-{size - 1}")
    ]


async def test_an_upload_that_fails_partway_sends_nothing(graph: FakeGraph, files):
    session = "/me/messages/d1/attachments/createUploadSession"
    sending(graph)
    graph.on("POST", session, reply({"uploadUrl": UPLOAD_URL}))
    graph.on("PUT", ".*", reply(status=202), reply(status=500))
    (files / "plan.pdf").write_bytes(bytes(UPLOAD_SESSION_BYTES) + b"end")
    with pytest.raises(Exception, match="Nothing was sent"):
        await run_block(OutlookSendEmailBlock(), **EMAIL, attachments=["plan.pdf"])
    assert "/me/messages/d1/send" not in graph.sent("POST")
    assert graph.sent("DELETE") == ["/me/messages/d1"]


async def test_a_file_outlook_cannot_take_is_refused_before_a_draft(
    graph: FakeGraph, files
):
    with (files / "film.mov").open("wb") as film:
        film.truncate(150 * 1024 * 1024 + 1)
    with pytest.raises(BlockExecutionError, match='"film.mov" is over 150 MB'):
        await run_block(OutlookSendEmailBlock(), **EMAIL, attachments=["film.mov"])
    assert graph.calls == []


async def test_a_failed_attachment_sends_nothing_and_clears_the_draft(
    graph: FakeGraph, files
):
    sending(graph)
    graph.on("POST", "/me/messages/d1/attachments", TimeoutError())
    (files / "quote.pdf").write_bytes(b"pdf")
    with pytest.raises(BlockExecutionError, match="Nothing was sent"):
        await run_block(OutlookSendEmailBlock(), **EMAIL, attachments=["quote.pdf"])
    assert "/me/messages/d1/send" not in graph.sent("POST")
    assert graph.sent("DELETE") == ["/me/messages/d1"]


async def test_a_file_that_cannot_be_read_clears_the_draft(graph: FakeGraph, files):
    sending(graph)
    (files / "quote.pdf").write_bytes(b"pdf")
    with patch("pathlib.Path.read_bytes", side_effect=OSError("gone")):
        with pytest.raises(Exception, match="gone"):
            await run_block(OutlookSendEmailBlock(), **EMAIL, attachments=["quote.pdf"])
    assert graph.sent("DELETE") == ["/me/messages/d1"]


async def test_a_missing_file_still_mentions_a_draft_left_behind(
    graph: FakeGraph, files
):
    graph.on("DELETE", "/me/messages/d1", reply(status=503))
    sending(graph)
    (files / "quote.pdf").write_bytes(b"pdf")
    missing = FileNotFoundError(2, "No such file", "quote.pdf")
    with patch("pathlib.Path.read_bytes", side_effect=missing):
        with pytest.raises(Exception, match="No such file.* left in your Drafts"):
            await run_block(OutlookSendEmailBlock(), **EMAIL, attachments=["quote.pdf"])


async def test_a_draft_its_owner_sent_meanwhile_is_left_alone(graph: FakeGraph, files):
    graph.on("GET", "/me/messages/d1", reply(draft(isDraft=False)))
    sending(graph)
    graph.on("POST", "/me/messages/d1/attachments", reply(status=400))
    (files / "quote.pdf").write_bytes(b"pdf")
    with pytest.raises(BlockExecutionError):
        await run_block(OutlookSendEmailBlock(), **EMAIL, attachments=["quote.pdf"])
    assert graph.sent("DELETE") == []


async def test_a_draft_that_cannot_be_cleared_is_mentioned(graph: FakeGraph, files):
    graph.on("POST", "/me/messages", reply(draft(), 201))
    graph.on("POST", "/me/messages/d1/attachments", reply(status=413))
    graph.on("GET", "/me/messages/d1", reply(draft()))
    graph.on("DELETE", "/me/messages/d1", TimeoutError())
    (files / "quote.pdf").write_bytes(b"pdf")
    with pytest.raises(BlockExecutionError, match="was left in your Drafts folder"):
        await run_block(OutlookSendEmailBlock(), **EMAIL, attachments=["quote.pdf"])


async def test_a_draft_is_saved_and_never_sent(graph: FakeGraph):
    graph.on("POST", "/me/messages", reply(draft(), 201))
    outputs = await run_block(OutlookCreateDraftBlock(), **EMAIL)
    assert graph.sent("POST") == ["/me/messages"]
    assert outputs == {
        "draft_id": "d1",
        "conversation_id": "c1",
        "draft_link": "https://outlook.office365.com/d1",
    }


@pytest.mark.parametrize("missing", [{"to": []}, {"subject": ""}, {"body": "  "}])
async def test_an_email_missing_a_part_is_refused(graph: FakeGraph, missing):
    with pytest.raises((BlockInputError, BlockExecutionError)):
        await run_block(OutlookSendEmailBlock(), **{**EMAIL, **missing})
    assert graph.calls == []


def replying(graph: FakeGraph, action: str = "createReply", **original) -> None:
    received = {"id": "m1", "from": person("sam@example.com"), **original}
    graph.on("GET", "/me/messages/m1", reply(received))
    graph.on("POST", f"/me/messages/m1/{action}", reply(draft(), 201))
    graph.on("PATCH", "/me/messages/d1", reply(draft()))
    graph.on("POST", "/me/messages/d1/send", reply(status=202))
    graph.on("GET", "/me/messages/d1", reply(draft()))
    graph.on("DELETE", "/me/messages/d1", reply(status=204))


async def test_a_reply_goes_above_the_quoted_original(graph: FakeGraph):
    replying(graph)
    outputs = await run_block(
        OutlookReplyBlock(), message_id="m1", body="Yes <3\nSee you"
    )
    assert graph.only("PATCH", "/me/messages/d1").body == {
        "body": {
            "contentType": "HTML",
            "content": (
                '<html><body lang="EN"><div>Yes &lt;3<br>See you</div><br>'
                "<hr>From: Sam</body></html>"
            ),
        }
    }
    assert graph.calls[-1].path == "/me/messages/d1/send"
    assert outputs["to"] == ["sam@example.com"]


async def test_the_quoted_original_shows_the_users_own_time(graph: FakeGraph):
    replying(graph)
    await run_block(
        OutlookReplyBlock(), zone="America/Toronto", message_id="m1", body="Yes"
    )
    prefer = graph.only("POST", "/me/messages/m1/createReply").headers["Prefer"]
    assert prefer == 'IdType="ImmutableId", outlook.timezone="America/New_York"'


async def test_a_plain_reply_to_a_plain_message_stays_plain(graph: FakeGraph):
    replying(graph)
    quoted = draft(body={"contentType": "text", "content": "From: Sam"})
    graph._routes.insert(
        0, ("POST", "/me/messages/m1/createReply", [reply(quoted, 201)])
    )
    await run_block(OutlookReplyBlock(), message_id="m1", body="Yes")
    assert graph.only("PATCH", "/me/messages/d1").body["body"] == {
        "contentType": "Text",
        "content": "Yes\n\nFrom: Sam",
    }


async def test_a_reply_goes_to_the_address_the_sender_asked_for(graph: FakeGraph):
    replying(graph, replyTo=[person("bookings@example.com")])
    await run_block(OutlookReplyBlock(), message_id="m1", body="Yes")
    assert graph.only("PATCH", "/me/messages/d1").body["toRecipients"] == [
        person("bookings@example.com")
    ]


async def test_reply_all_keeps_everyone_and_adds_a_copy(graph: FakeGraph):
    everyone = draft(
        toRecipients=[person("Sam@example.com"), person("jo@example.com")],
        ccRecipients=[person("al@example.com")],
    )
    replying(graph, "createReplyAll", replyTo=[person("bookings@example.com")])
    graph._routes.insert(
        0, ("POST", "/me/messages/m1/createReplyAll", [reply(everyone, 201)])
    )
    await run_block(
        OutlookReplyBlock(),
        message_id="m1",
        body="Yes",
        reply_all=True,
        cc=["boss@example.com", "AL@example.com"],
    )
    changes = graph.only("PATCH", "/me/messages/d1").body
    assert changes["toRecipients"] == [
        person("bookings@example.com"),
        person("jo@example.com"),
    ]
    assert changes["ccRecipients"] == [
        person("al@example.com"),
        person("boss@example.com"),
    ]


async def test_a_reply_can_be_pointed_at_someone_else(graph: FakeGraph):
    replying(graph, replyTo=[person("bookings@example.com")])
    await run_block(
        OutlookReplyBlock(),
        message_id="m1",
        body="Yes",
        to=["jo@example.com"],
        bcc=["boss@example.com"],
        subject="New subject",
    )
    changes = graph.only("PATCH", "/me/messages/d1").body
    assert changes["toRecipients"] == [person("jo@example.com")]
    assert changes["bccRecipients"] == [person("boss@example.com")]
    assert changes["subject"] == "New subject"


async def test_a_reply_with_nobody_to_send_to_is_refused_and_cleared(
    graph: FakeGraph,
):
    replying(graph)
    graph._routes.insert(
        0, ("PATCH", "/me/messages/d1", [reply(draft(toRecipients=[]))])
    )
    with pytest.raises(BlockExecutionError, match="no sender to reply to"):
        await run_block(OutlookReplyBlock(), message_id="m1", body="Yes")
    assert "/me/messages/d1/send" not in graph.sent("POST")
    assert graph.sent("DELETE") == ["/me/messages/d1"]


async def test_an_unsent_draft_cannot_be_replied_to(graph: FakeGraph):
    replying(graph, isDraft=True)
    with pytest.raises(BlockExecutionError, match="never sent"):
        await run_block(OutlookReplyBlock(), message_id="m1", body="Yes")
    assert graph.sent("POST") == []


async def test_a_drafted_reply_is_never_sent(graph: FakeGraph):
    replying(graph)
    outputs = await run_block(OutlookDraftReplyBlock(), message_id="m1", body="Yes")
    assert graph.sent("POST") == ["/me/messages/m1/createReply"]
    assert outputs["draft_id"] == "d1"
    assert outputs["draft_link"] == "https://outlook.office365.com/d1"


def forwarding(graph: FakeGraph) -> None:
    graph.on("POST", "/me/messages/m1/createForward", reply(draft(), 201))
    graph.on("PATCH", "/me/messages/d1", reply(draft()))
    graph.on("POST", "/me/messages/d1/send", reply(status=202))


async def test_a_forward_without_a_note_is_sent_as_outlook_wrote_it(graph: FakeGraph):
    forwarding(graph)
    await run_block(OutlookForwardBlock(), message_id="m1", to=["crew@example.com"])
    assert [call.body for call in graph.calls] == [
        {"toRecipients": [person("crew@example.com")]},
        None,
    ]


async def test_a_forward_carries_its_note_copies_and_subject(graph: FakeGraph):
    forwarding(graph)
    await run_block(
        OutlookForwardBlock(),
        message_id="m1",
        to=["crew@example.com"],
        cc=["jo@example.com"],
        bcc=["boss@example.com"],
        subject="Yours",
        body="Take this one?",
    )
    changes = graph.only("PATCH", "/me/messages/d1").body
    assert "<div>Take this one?</div>" in changes.pop("body")["content"]
    assert changes == {
        "ccRecipients": [person("jo@example.com")],
        "bccRecipients": [person("boss@example.com")],
        "subject": "Yours",
    }


async def test_a_forward_with_files_it_cannot_all_see_is_not_sent(graph: FakeGraph):
    graph.on("POST", "/me/messages/m1/createForward", reply(draft(), 201))
    graph.on(
        "GET",
        "/me/messages/d1/attachments",
        reply({"value": [{"id": "a1"}, {"id": "a2"}]}),
    )
    graph.on("GET", "/me/messages/d1", reply(draft()))
    graph.on("DELETE", "/me/messages/d1", reply(status=204))
    with patch("backend.blocks.outlook._messages.MAX_ATTACHMENTS", 1):
        with pytest.raises(BlockExecutionError, match="too many attached files"):
            await run_block(
                OutlookForwardBlock(),
                message_id="m1",
                to=["jo@example.com"],
                include_original_files=False,
            )
    assert "/me/messages/d1/send" not in graph.sent("POST")
    assert graph.sent("DELETE") == ["/me/messages/d1"]


async def test_a_forward_can_leave_the_original_files_out(graph: FakeGraph):
    forwarding(graph)
    graph.on(
        "GET",
        "/me/messages/d1/attachments",
        listing({"id": "a1"}, {"id": "logo", "isInline": True}),
    )
    graph.on("DELETE", "/me/messages/d1/attachments/a1", reply(status=204))
    await run_block(
        OutlookForwardBlock(),
        message_id="m1",
        to=["crew@example.com"],
        include_original_files=False,
    )
    assert graph.sent("DELETE") == ["/me/messages/d1/attachments/a1"]
    assert graph.calls[-1].path == "/me/messages/d1/send"
