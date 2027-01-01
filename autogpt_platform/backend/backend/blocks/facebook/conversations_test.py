"""Get New Messenger Conversations: which come back, and what they say."""

from typing import Any

import pytest

from backend.blocks.facebook._api import MAX_LIST_PAGES
from backend.blocks.facebook._fake_facebook_test import (
    NOON,
    PAGE,
    FakeFacebook,
    fake_facebook,
    moment,
    run,
)
from backend.blocks.facebook.conversations import FacebookGetNewConversationsBlock
from backend.util.exceptions import BlockExecutionError

CONVERSATIONS = "GET /101/conversations"
US = {"id": PAGE["id"], "name": PAGE["name"]}


def person(person_id: str) -> dict[str, str]:
    return {"id": person_id, "name": f"Person {person_id}"}


def message(message_id: str, at: int, sender: Any, text: str = "Hi") -> dict[str, Any]:
    row = {"id": message_id, "created_time": moment(at), "message": text}
    return {**row, "from": sender} if sender else row


def conversation(person_id: str, *messages: dict[str, Any], **more: Any) -> Any:
    """Messages are given oldest first, and Meta lists them newest first."""
    newest_first = [*reversed(messages)]
    return {
        "id": f"t_{person_id}",
        "updated_time": newest_first[0]["created_time"],
        "participants": {"data": [person(person_id), US]},
        "messages": {"data": newest_first, **more},
    }


async def check(checkpoint: str = "", **inputs: Any) -> tuple[list[Any], str, bool]:
    found = await run(
        FacebookGetNewConversationsBlock(), checkpoint=checkpoint, **inputs
    )
    [records], [after] = found["conversations"], found["checkpoint"]
    [more] = found["has_more"]
    return records, after, more


def serve(facebook: FakeFacebook, rows: list[Any], size: int = 100) -> None:
    facebook.serve_list(CONVERSATIONS, rows, size)


async def test_a_new_conversation_comes_once_until_the_person_writes_again():
    rows = [conversation("7", message("m1", NOON - 60, person("7")))]
    with fake_facebook() as facebook:
        serve(facebook, rows)
        [first], checkpoint, _ = await check()
        assert (first["person_id"], first["person_name"]) == ("7", "Person 7")
        assert [m["is_new"] for m in first["messages"]] == [True]
        assert (await check(checkpoint))[0] == []

        rows[0] = conversation(
            "7",
            message("m1", NOON - 60, person("7")),
            message("m2", NOON - 30, US),
            message("m3", NOON - 30, person("7"), "And on Sunday?"),
        )
        [again], checkpoint, _ = await check(checkpoint)
    assert [(m["id"], m["is_new"]) for m in again["messages"]] == [
        ("m1", False),
        ("m2", False),
        ("m3", True),
    ]
    assert again["message_id"] == "m3"


async def test_only_what_the_person_wrote_makes_a_conversation_new():
    rows = [
        conversation(
            "7",
            message("m1", NOON - 40 * 3600, person("7")),
            message("m2", NOON - 60, US),
        )
    ]
    with fake_facebook() as facebook:
        serve(facebook, rows)
        assert (await check())[0] == []


async def test_a_message_whose_sender_meta_leaves_out_still_counts():
    with fake_facebook() as facebook:
        serve(facebook, [conversation("7", message("m1", NOON - 60, None))])
        [found], _, _ = await check()
    assert found["messages"][0]["is_new"]


@pytest.mark.parametrize("answered", [True, False])
async def test_a_conversation_says_whether_the_page_answered(answered: bool):
    messages = [message("m1", NOON - 60, person("7"))]
    messages += [message("m2", NOON - 60, US)] if answered else []
    with fake_facebook() as facebook:
        serve(facebook, [conversation("7", *messages)])
        [found], _, _ = await check()
    assert found["answered"] is answered
    assert found["message_id"] == "m1"
    assert found["reply_by"] == "2026-12-21T11:59:00Z"


async def test_a_limit_leaves_the_others_for_the_next_check():
    """Whoever wrote first goes first, so that no earlier message of a conversation
    left over is taken for an old one when its turn comes."""
    rows = [
        conversation("9", message("c", NOON - 10, person("9"))),
        conversation(
            "8",
            message("b1", NOON - 3000, person("8")),
            message("b2", NOON - 20, person("8")),
        ),
        conversation("7", message("a", NOON - 100, person("7"))),
    ]
    with fake_facebook() as facebook:
        serve(facebook, rows)
        seen, checkpoint, more = [], "", True
        while more:
            found, checkpoint, more = await check(checkpoint, limit=1)
            seen += [
                (one["person_id"], [m["is_new"] for m in one["messages"]])
                for one in found
            ]
        assert (await check(checkpoint))[0] == []
    assert seen == [("8", [True, True]), ("7", [True]), ("9", [True])]


async def test_a_handled_message_is_left_out():
    with fake_facebook() as facebook:
        serve(facebook, [conversation("7", message("m1", NOON - 60, person("7")))])
        found, checkpoint, _ = await check(handled_ids=["m1"])
        assert found == (await check(checkpoint))[0] == []


async def test_reading_stops_once_conversations_are_older_than_the_last_check():
    rows = [
        conversation(str(n), message(f"m{n}", NOON - n * 3600, person(str(n))))
        for n in range(1, 200)
    ]
    with fake_facebook() as facebook:
        serve(facebook, rows, size=10)
        found, _, more = await check(limit=100)
    assert ([one["person_id"] for one in found], more) == (
        [str(n) for n in range(24, 0, -1)],
        False,
    )
    assert len(facebook.sent(CONVERSATIONS)) == 3


@pytest.mark.parametrize("order", ["oldest first", "none"])
async def test_a_list_not_sorted_newest_first_is_read_to_the_end(order: str):
    old = [
        conversation(str(n), message(f"m{n}", NOON - 90000 + n, person(str(n))))
        for n in range(1, 60)
    ]
    if order == "none":
        # The first request's answer still starts newer than it ends.
        old[0], old[24] = old[24], old[0]
    rows = [*old, conversation("99", message("new", NOON - 60, person("99")))]
    with fake_facebook() as facebook:
        serve(facebook, rows, size=25)
        [found], _, _ = await check()
    assert found["person_id"] == "99"


async def test_too_many_conversations_to_read_is_an_error_and_not_a_gap():
    rows = [
        conversation(str(n), message(f"m{n}", NOON - 60, person(str(n))))
        for n in range(1, MAX_LIST_PAGES + 2)
    ]
    with fake_facebook() as facebook:
        serve(facebook, rows, size=1)
        with pytest.raises(BlockExecutionError, match="more than one check can read"):
            await check()


async def test_messages_meta_does_not_show_are_not_passed_over_in_silence():
    messages = [message(f"m{n}", NOON - 60 + n, person("7")) for n in range(20)]
    more = {"paging": {"cursors": {"after": "x"}, "next": "https://x/"}}
    with fake_facebook() as facebook:
        serve(facebook, [conversation("7", *messages, **more)])
        [found], checkpoint, _ = await check()
        assert found["older_messages_missing"]

        serve(facebook, [conversation("7", *messages)])
        [found], _, _ = await check()
        assert not found["older_messages_missing"]


async def test_a_long_conversation_with_one_new_message_misses_none():
    messages = [message(f"m{n}", NOON - 90000 + n, person("7")) for n in range(19)]
    more = {"paging": {"cursors": {"after": "x"}, "next": "https://x/"}}
    rows = [
        conversation("7", *messages, message("new", NOON - 60, person("7")), **more)
    ]
    with fake_facebook() as facebook:
        serve(facebook, rows)
        [found], _, _ = await check()
    assert not found["older_messages_missing"]


async def test_a_message_added_to_a_full_conversation_misses_none():
    messages = [message(f"m{n}", NOON - 60 + n, person("7")) for n in range(21)]
    more = {"paging": {"cursors": {"after": "x"}, "next": "https://x/"}}
    with fake_facebook() as facebook:
        serve(facebook, [conversation("7", *messages[:20])])
        _, checkpoint, _ = await check()
        serve(facebook, [conversation("7", *messages[1:], **more)])
        [found], _, _ = await check(checkpoint)
    assert [m["id"] for m in found["messages"] if m["is_new"]] == ["m20"]
    assert not found["older_messages_missing"]


async def test_a_photo_without_words_says_there_is_an_attachment():
    row = message("m1", NOON - 60, person("7"), "")
    row["attachments"] = {"data": [{"id": "1", "name": "pipe.jpg"}]}
    with fake_facebook() as facebook:
        serve(facebook, [conversation("7", row)])
        [found], _, _ = await check()
    assert (found["messages"][0]["text"], found["messages"][0]["has_attachment"]) == (
        "",
        True,
    )


async def test_it_asks_for_messenger_as_the_page():
    with fake_facebook() as facebook:
        serve(facebook, [])
        await check()
    [request] = facebook.sent(CONVERSATIONS)
    assert request["headers"]["Authorization"] == "Bearer mock-page-token"
    assert request["params"]["platform"] == "messenger"
