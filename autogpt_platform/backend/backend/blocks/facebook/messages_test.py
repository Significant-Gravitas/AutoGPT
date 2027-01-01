"""Send a Messenger message, and a private reply to a comment."""

from typing import Any

import pytest

from backend.blocks.facebook._fake_facebook_test import (
    BOTH_PAGES,
    CAFE,
    PAGE,
    PAGES,
    fake_facebook,
    refusal,
    run,
)
from backend.blocks.facebook.messages import (
    FacebookSendMessageBlock,
    FacebookSendPrivateReplyBlock,
)
from backend.util.exceptions import BlockExecutionError

SEND = "POST /101/messages"
SENT = {"recipient_id": "7", "message_id": "m_1"}


async def test_a_message_answers_the_person():
    with fake_facebook() as facebook:
        facebook.on(SEND, SENT)
        found = await run(FacebookSendMessageBlock(), person_id="7", text="Yes, we do!")
    assert found == {"message_id": ["m_1"], "person_id": ["7"]}
    [request] = facebook.sent(SEND)
    assert request["json"] == {
        "recipient": {"id": "7"},
        "messaging_type": "RESPONSE",
        "message": {"text": "Yes, we do!"},
    }
    assert request["headers"]["Authorization"] == "Bearer mock-page-token"


async def test_a_private_reply_goes_to_who_wrote_the_comment():
    with fake_facebook() as facebook:
        facebook.on(SEND, SENT)
        found = await run(
            FacebookSendPrivateReplyBlock(), comment_id="1_2", text="Here you go"
        )
    assert found == {"message_id": ["m_1"], "person_id": ["7"], "comment_id": ["1_2"]}
    assert facebook.sent(SEND)[0]["json"] == {
        "recipient": {"comment_id": "1_2"},
        "message": {"text": "Here you go"},
    }


SENDERS = [
    (FacebookSendMessageBlock, {"person_id": "7"}),
    (FacebookSendPrivateReplyBlock, {"comment_id": "1_2"}),
]


@pytest.mark.parametrize("block, to", SENDERS)
async def test_length_is_counted_in_characters(block: Any, to: dict[str, str]):
    with fake_facebook() as facebook:
        facebook.on(SEND, SENT)
        await run(block(), text="é" * 2000, **to)
        with pytest.raises(BlockExecutionError, match="2,000 characters") as caught:
            await run(block(), text="é" * 2001, **to)
    assert "é" not in str(caught.value)
    assert len(facebook.sent(SEND)) == 1


@pytest.mark.parametrize("block, to", SENDERS)
async def test_an_empty_message_is_not_sent(block: Any, to: dict[str, str]):
    with fake_facebook() as facebook:
        with pytest.raises(BlockExecutionError, match="blank"):
            await run(block(), text=" \n", **to)
    assert not facebook.calls


@pytest.mark.parametrize(
    "error, says",
    [
        (refusal(10, 2018278), "24 hours"),
        (refusal(10, 2534022), "24 hours"),
        (refusal(551, 1545041), "can't deliver"),
        (refusal(100, 2018001), "can't deliver"),
        (refusal(10, 2018300), "Another app"),
        (refusal(10, 1893063), "restricting"),
        (refusal(200, 2018028), "role on"),
        (refusal(10900), "one private reply"),
        (refusal(100, 2534025), "one private reply"),
    ],
)
async def test_a_refusal_says_why_and_what_to_do(error: Any, says: str):
    with fake_facebook() as facebook:
        facebook.on(SEND, error)
        with pytest.raises(BlockExecutionError, match=says):
            await run(FacebookSendMessageBlock(), person_id="7", text="Hi")
    assert len(facebook.sent(SEND)) == 1


@pytest.mark.parametrize("block, to", SENDERS)
async def test_the_page_is_never_guessed(block: Any, to: dict[str, str]):
    with fake_facebook() as facebook:
        facebook.serve(PAGES, lambda request: {"data": [PAGE, CAFE]})
        with pytest.raises(BlockExecutionError, match="Maple Florist.*Maple Cafe"):
            await run(block(), BOTH_PAGES, text="Hi", **to)
        assert [name for name, _ in facebook.calls] == [PAGES]

        facebook.on("POST /102/messages", SENT)
        await run(block(), BOTH_PAGES, text="Hi", page="maple cafe", **to)
    [request] = facebook.sent("POST /102/messages")
    assert request["headers"]["Authorization"] == "Bearer mock-cafe-token"
