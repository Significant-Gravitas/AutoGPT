"""Finding emails, reading conversations and keeping folders in order."""

from unittest.mock import patch

import pytest

from backend.blocks.outlook.organize_mail import (
    OutlookListFoldersBlock,
    OutlookMarkReadBlock,
    OutlookMoveEmailBlock,
)
from backend.blocks.outlook.read_mail import (
    OutlookFindEmailsBlock,
    OutlookGetConversationBlock,
)
from backend.util.exceptions import BlockExecutionError, BlockInputError

from .conftest import FakeGraph, listing, refusal, reply, run_block

INBOX = "/me/mailFolders/inbox/messages"
NEXT = "https://graph.microsoft.com/v1.0/me/mailFolders('inbox')/messages?$skip=10"
FOLDER_ID = "AQMkAG" + "a" * 60


def message(message_id: str = "m1", **fields) -> dict:
    return {
        "id": message_id,
        "conversationId": "c1",
        "subject": "Quote",
        "bodyPreview": "Hello",
        "from": {"emailAddress": {"name": "Sam", "address": "sam@example.com"}},
        "toRecipients": [{"emailAddress": {"address": "owner@example.com"}}],
        "receivedDateTime": "2026-10-05T13:00:00Z",
        "isRead": False,
        "hasAttachments": False,
        "body": {"contentType": "text", "content": "Hello"},
        **fields,
    }


async def test_without_words_the_filter_names_the_date_it_sorts_by(graph: FakeGraph):
    graph.on("GET", INBOX, listing(message()))
    await run_block(OutlookFindEmailsBlock(), unread_only=True)
    (call,) = graph.calls
    assert call.query["$filter"] == (
        "receivedDateTime ge 1900-01-01T00:00:00Z and isRead eq false"
    )
    assert call.query["$orderby"] == "receivedDateTime desc"
    assert "$search" not in call.query


async def test_dates_without_an_offset_are_in_the_users_zone(graph: FakeGraph):
    graph.on("GET", INBOX, listing())
    await run_block(
        OutlookFindEmailsBlock(),
        received_after="2026-10-05T00:00:00",
        received_before="2026-10-06T00:00:00+00:00",
    )
    assert graph.calls[0].query["$filter"] == (
        "receivedDateTime ge 2026-10-05T04:00:00Z and "
        "receivedDateTime lt 2026-10-06T00:00:00Z"
    )


async def test_words_are_searched_without_a_filter_or_sort(graph: FakeGraph):
    graph.on("GET", INBOX, listing(message()))
    await run_block(
        OutlookFindEmailsBlock(),
        search='subject:"garden wall"',
        received_after="2026-10-05T00:00:00+00:00",
        received_before="2026-10-07T00:00:00+00:00",
    )
    query = graph.calls[0].query
    assert query["$search"] == (
        '"(subject:\\"garden wall\\") AND received>=2026-10-04 '
        'AND received<=2026-10-08"'
    )
    assert "$filter" not in query and "$orderby" not in query


async def test_a_search_still_honors_unread_and_the_exact_dates(graph: FakeGraph):
    graph.on(
        "GET",
        INBOX,
        listing(
            message("read", isRead=True),
            message("early", receivedDateTime="2026-10-05T11:59:59Z"),
            message("late", receivedDateTime="2026-10-05T14:00:00Z"),
            message("right"),
        ),
    )
    outputs = await run_block(
        OutlookFindEmailsBlock(),
        search="quote",
        unread_only=True,
        received_after="2026-10-05T12:00:00+00:00",
        received_before="2026-10-05T14:00:00+00:00",
    )
    assert [email.id for email in outputs["emails"]] == ["right"]


async def test_pages_with_nothing_to_show_are_read_past(graph: FakeGraph):
    graph.on("GET", INBOX, listing(message("read", isRead=True), next_link=NEXT))
    graph.on(
        "GET",
        r"/me/mailFolders\('inbox'\)/messages",
        listing(message("unread"), next_link=NEXT),
    )
    outputs = await run_block(OutlookFindEmailsBlock(), search="x", unread_only=True)
    assert [email.id for email in outputs["emails"]] == ["unread"]
    assert outputs["next_page_token"] == NEXT


async def test_a_page_token_is_followed_as_it_is(graph: FakeGraph):
    graph.on("GET", r"/me/mailFolders\('inbox'\)/messages", listing(message()))
    outputs = await run_block(OutlookFindEmailsBlock(), page_token=NEXT)
    assert [call.url for call in graph.calls] == [NEXT]
    assert "next_page_token" not in outputs


async def test_an_html_message_reads_as_text_with_its_links(graph: FakeGraph):
    content = (
        "<html><head><style>p{color:red}</style></head><body><p>Hi <b>there</b></p>"
        '<img src="cid:logo"><a href="https://example.com/q">the quote</a></body></html>'
    )
    graph.on(
        "GET", INBOX, listing(message(body={"contentType": "html", "content": content}))
    )
    (email,) = (await run_block(OutlookFindEmailsBlock()))["emails"]
    assert email.body == "Hi **there**\n\n[the quote](https://example.com/q)"


async def test_attached_files_are_listed_without_pictures_in_the_text(
    graph: FakeGraph,
):
    graph.on("GET", INBOX, listing(message("m1", hasAttachments=True), message("m2")))
    file = {"id": "a1", "name": "quote.pdf", "contentType": "application/pdf"}
    graph.on(
        "GET",
        "/me/messages/m1/attachments",
        listing({**file, "size": 9}, {"id": "a2", "name": "logo", "isInline": True}),
    )
    first, second = (await run_block(OutlookFindEmailsBlock()))["emails"]
    assert [a.model_dump() for a in first.attachments] == [
        {
            "filename": "quote.pdf",
            "content_type": "application/pdf",
            "size": 9,
            "attachment_id": "a1",
        }
    ]
    assert second.attachments == []
    # Without $select the list would carry every file's content.
    assert "contentBytes" not in graph.calls[1].query["$select"]


async def test_a_draft_with_missing_fields_can_be_read(graph: FakeGraph):
    graph.on(
        "GET",
        "/me/messages",
        listing({"id": "d1", "subject": None, "from": None, "isDraft": True}),
    )
    (email,) = (await run_block(OutlookFindEmailsBlock(), folder=""))["emails"]
    assert (email.subject, email.from_email, email.received_at) == ("", "", "")


async def test_a_backwards_date_range_is_refused_before_a_call(graph: FakeGraph):
    with pytest.raises(BlockExecutionError, match="must be earlier"):
        await run_block(
            OutlookFindEmailsBlock(),
            received_after="2026-10-06T00:00:00",
            received_before="2026-10-05T00:00:00",
        )
    assert graph.calls == []


async def test_a_conversation_reads_oldest_first_with_the_latest_sent_one(
    graph: FakeGraph,
):
    graph.on(
        "GET",
        "/me/messages",
        listing(message("draft", isDraft=True), message("second"), message("first")),
    )
    outputs = await run_block(OutlookGetConversationBlock(), conversation_id="it's")
    assert [email.id for email in outputs["emails"]] == ["first", "second", "draft"]
    assert outputs["latest_email"].id == "second"
    assert outputs["complete"] is True
    assert graph.calls[0].query["$filter"] == (
        "receivedDateTime ge 1900-01-01T00:00:00Z and conversationId eq 'it''s'"
    )


async def test_a_very_long_conversation_keeps_the_newest_and_says_so(graph: FakeGraph):
    next_link = "https://graph.microsoft.com/v1.0/me/messages?$skip=50"
    pages = [
        listing(*[message(f"m{n}") for n in range(s, s + 50)], next_link=next_link)
        for s in (0, 50)
    ]
    graph.on("GET", "/me/messages", *pages)
    outputs = await run_block(OutlookGetConversationBlock(), conversation_id="c1")
    assert outputs["complete"] is False
    assert len(outputs["emails"]) == 100 and outputs["latest_email"].id == "m0"


async def test_an_unknown_conversation_is_an_error(graph: FakeGraph):
    graph.on("GET", "/me/messages", listing())
    with pytest.raises(BlockExecutionError, match="no conversation with that ID"):
        await run_block(OutlookGetConversationBlock(), conversation_id="gone")


async def test_a_message_can_be_marked_unread(graph: FakeGraph):
    graph.on("PATCH", "/me/messages/m1", reply(message(isRead=False)))
    outputs = await run_block(OutlookMarkReadBlock(), message_id="m1", read=False)
    assert graph.calls[0].body == {"isRead": False}
    assert outputs == {"message_id": "m1", "is_read": False}


def folders(graph: FakeGraph) -> None:
    graph.on(
        "GET",
        "/me/mailFolders",
        listing(
            {"id": "f1", "displayName": "Inbox", "childFolderCount": 1},
            {"id": "f2", "displayName": "Clients", "childFolderCount": 1},
        ),
    )
    graph.on(
        "GET",
        "/me/mailFolders/f1/childFolders",
        listing({"id": "f3", "displayName": "Clients", "unreadItemCount": 2}),
    )
    graph.on(
        "GET",
        "/me/mailFolders/f2/childFolders",
        listing({"id": "f4", "displayName": "Smith"}),
    )


async def test_folders_are_listed_with_their_paths(graph: FakeGraph):
    folders(graph)
    outputs = await run_block(OutlookListFoldersBlock())
    assert [(f.id, f.path) for f in outputs["folders"]] == [
        ("f2", "Clients"),
        ("f4", "Clients/Smith"),
        ("f1", "Inbox"),
        ("f3", "Inbox/Clients"),
    ]
    assert outputs["complete"] is True


async def test_top_folders_alone_take_one_call(graph: FakeGraph):
    folders(graph)
    outputs = await run_block(OutlookListFoldersBlock(), include_subfolders=False)
    assert [f.path for f in outputs["folders"]] == ["Clients", "Inbox"]
    assert len(graph.calls) == 1


@pytest.mark.parametrize(
    "folder, destination, looked_up",
    [
        ("Deleted Items", "deleteditems", False),
        ("archive", "archive", False),
        (FOLDER_ID, FOLDER_ID, False),
        ("smith", "f4", True),
        ("Clients", "f2", True),
        ("inbox/clients", "f3", True),
    ],
)
async def test_a_message_moves_to_a_folder_by_name_path_or_id(
    graph: FakeGraph, folder, destination, looked_up
):
    folders(graph)
    graph.on("POST", "/me/messages/m1/move", reply(message(parentFolderId="new"), 201))
    outputs = await run_block(OutlookMoveEmailBlock(), message_id="m1", folder=folder)
    assert graph.calls[-1].body == {"destinationId": destination}
    assert bool(graph.sent("GET")) is looked_up
    assert outputs == {"message_id": "m1", "folder_id": "new"}


async def test_a_folder_name_used_twice_asks_which(graph: FakeGraph):
    graph.on(
        "GET",
        "/me/mailFolders",
        listing(
            {"id": "f1", "displayName": "A", "childFolderCount": 1},
            {"id": "f2", "displayName": "B", "childFolderCount": 1},
        ),
    )
    graph.on(
        "GET",
        "/me/mailFolders/f./childFolders",
        listing({"id": "f3", "displayName": "Jobs"}),
    )
    with pytest.raises(BlockExecutionError, match="A/Jobs, B/Jobs"):
        await run_block(OutlookMoveEmailBlock(), message_id="m1", folder="Jobs")
    assert graph.sent("POST") == []


async def test_a_long_path_is_looked_up_not_taken_for_an_id(graph: FakeGraph):
    folders(graph)
    path = "Clients/" + "/".join(["Smith"] * 12)
    with pytest.raises(BlockExecutionError, match="no folder called"):
        await run_block(OutlookMoveEmailBlock(), message_id="m1", folder=path)
    assert graph.sent("POST") == []


async def test_a_name_is_not_enough_when_some_folders_were_not_read(graph: FakeGraph):
    folders(graph)
    graph.on("POST", "/me/messages/m1/move", reply(message(parentFolderId="new"), 201))
    with patch("backend.blocks.outlook._folders.MAX_FOLDERS", 3):
        with pytest.raises(BlockExecutionError, match="full path, e.g. Clients/Smith"):
            await run_block(OutlookMoveEmailBlock(), message_id="m1", folder="Smith")
        assert graph.sent("POST") == []
        await run_block(
            OutlookMoveEmailBlock(), message_id="m1", folder="Clients/Smith"
        )
    assert graph.calls[-1].body == {"destinationId": "f4"}


async def test_an_unknown_folder_moves_nothing(graph: FakeGraph):
    folders(graph)
    with pytest.raises(BlockExecutionError, match='no folder called "Nope"'):
        await run_block(OutlookMoveEmailBlock(), message_id="m1", folder="Nope")
    assert graph.sent("POST") == []


async def test_a_deleted_message_is_explained(graph: FakeGraph):
    graph.on("PATCH", "/me/messages/m1", refusal(404, "ErrorItemNotFound"))
    with pytest.raises(BlockExecutionError, match="may have been deleted"):
        await run_block(OutlookMarkReadBlock(), message_id="m1")


async def test_a_page_size_microsoft_would_choke_on_is_refused(graph: FakeGraph):
    with pytest.raises(BlockInputError):
        await run_block(OutlookFindEmailsBlock(), max_results=500)
