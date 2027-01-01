"""How the client treats lost answers, odd replies and refusals, for every block."""

from typing import Any

import pytest
from aiohttp import ClientError

from backend.blocks._base import Block
from backend.blocks.facebook._api import READ_ATTEMPTS
from backend.blocks.facebook._config import TEST_CREDENTIALS
from backend.blocks.facebook._errors import FacebookError, FacebookUnavailableError
from backend.blocks.facebook._fake_facebook_test import (
    BOTH_PAGES,
    CAFE,
    NOON,
    PAGE,
    PAGES,
    fake_facebook,
    moment,
    refusal,
    reply,
    run,
)
from backend.blocks.facebook.comment_actions import (
    FacebookHideCommentBlock,
    FacebookReplyToCommentBlock,
)
from backend.blocks.facebook.comments import FacebookGetNewCommentsBlock
from backend.blocks.facebook.conversations import FacebookGetNewConversationsBlock
from backend.blocks.facebook.leads import FacebookGetNewLeadsBlock
from backend.blocks.facebook.messages import (
    FacebookSendMessageBlock,
    FacebookSendPrivateReplyBlock,
)
from backend.util.exceptions import BlockExecutionError
from backend.util.request import (
    HTTPClientError,
    HTTPServerError,
    UnresolvableHostError,
)

NAME = "Priya Nakamura"
WRITES: list[Any] = [
    (FacebookSendMessageBlock, "/101/messages", {"person_id": "7", "text": NAME}),
    (FacebookSendPrivateReplyBlock, "/101/messages", {"comment_id": "1", "text": NAME}),
    (FacebookReplyToCommentBlock, "/1/comments", {"comment_id": "1", "text": NAME}),
    (FacebookHideCommentBlock, "/1", {"comment_id": "1"}),
]
READS: list[Any] = [
    (FacebookGetNewLeadsBlock, "/101/leadgen_forms"),
    (FacebookGetNewConversationsBlock, "/101/conversations"),
    (FacebookGetNewCommentsBlock, "/101/published_posts"),
]
UNCLEAR = [
    ClientError(NAME),
    TimeoutError(NAME),
    ConnectionResetError(NAME),
    UnresolvableHostError(NAME),
    refusal(1, message=NAME),
    refusal(2, status=500, message=NAME),
    reply(NAME.encode(), 503),
    reply(b"", 302),
    reply(f'{{"unexpected": "{NAME}"}}'.encode()),
]


async def _failure(block: Block, **inputs: Any) -> BaseException:
    """What the block raised. Only a ValueError stays out of error reports, which
    hold the variables around the error."""
    with pytest.raises(BlockExecutionError) as caught:
        await run(block, **inputs)
    assert isinstance(caught.value, ValueError)
    assert NAME not in str(caught.value)
    assert caught.value.__cause__ is not None
    return caught.value.__cause__


@pytest.mark.parametrize("answer", UNCLEAR)
@pytest.mark.parametrize("block, path, inputs", WRITES)
async def test_a_write_with_an_unclear_answer_is_never_sent_again(
    block: type[Block], path: str, inputs: dict[str, str], answer: object
):
    with fake_facebook() as facebook:
        facebook.on(f"POST {path}", answer)
        error = await _failure(block(), **inputs)
        assert len(facebook.sent(f"POST {path}")) == 1
        # The client itself is told not to repeat it either.
        assert facebook.client.call_args.kwargs["retry_max_attempts"] == 1
    assert isinstance(error, FacebookUnavailableError)
    assert "check Facebook before trying again" in str(error)


@pytest.mark.parametrize("answer", UNCLEAR)
@pytest.mark.parametrize("block, path", READS)
async def test_a_failed_read_can_be_tried_again(
    block: type[Block], path: str, answer: object
):
    with fake_facebook() as facebook:
        facebook.on(f"GET {path}", answer)
        error = await _failure(block())
        assert facebook.client.call_args.kwargs["retry_max_attempts"] == READ_ATTEMPTS
    assert isinstance(error, FacebookUnavailableError)
    assert "Try again in a few minutes" in str(error)


def test_errors_keep_the_shared_http_contract():
    assert issubclass(FacebookError, HTTPClientError)
    assert issubclass(FacebookUnavailableError, HTTPServerError)


@pytest.mark.parametrize(
    "answer, status, says",
    [
        (refusal(190, 463, message=NAME), 401, "Connect Facebook again"),
        (refusal(190, status=401), 401, "Connect Facebook again"),
        (refusal(80006), 429, "limiting"),
        (refusal(4), 429, "limiting"),
        (reply(b"slow down", 429), 429, "limiting"),
        (refusal(200, message=NAME), 403, "every permission switched on"),
        (refusal(10), 403, "every permission switched on"),
        (refusal(368, message=NAME), 403, "restricting"),
        (refusal(100, 33), 404, "nothing with that ID"),
        (refusal(100, 2018320, message=NAME), 400, "error 100, 2018320"),
    ],
)
async def test_a_refusal_is_worded_for_the_user(answer: Any, status: int, says: str):
    with fake_facebook() as facebook:
        facebook.on("GET /101/conversations", answer)
        error = await _failure(FacebookGetNewConversationsBlock())
    assert isinstance(error, FacebookError)
    assert error.status_code == status
    assert says in str(error)


async def test_no_request_follows_a_redirect_or_waits_forever():
    with fake_facebook() as facebook:
        facebook.on("POST /1", {"success": True})
        await run(FacebookHideCommentBlock(), comment_id="1")
    assert len(facebook.calls) == 2
    for _, request in facebook.calls:
        assert request["allow_redirects"] is False
        assert request["timeout"].total


async def test_the_pages_own_token_is_used_and_not_the_connections():
    with fake_facebook() as facebook:
        facebook.on("POST /1", {"success": True})
        await run(FacebookHideCommentBlock(), comment_id="1")
    [pages], [hide] = facebook.sent(PAGES), facebook.sent("POST /1")
    mine = TEST_CREDENTIALS.access_token.get_secret_value()
    assert pages["headers"] == {"Authorization": f"Bearer {mine}"}
    assert hide["headers"] == {"Authorization": "Bearer mock-page-token"}


async def test_a_page_on_the_second_page_of_pages_is_found():
    with fake_facebook() as facebook:
        facebook.serve_list(PAGES, [PAGE, CAFE], size=1)
        facebook.on("POST /1", {"success": True})
        await run(FacebookHideCommentBlock(), BOTH_PAGES, comment_id="1", page="102")
    assert facebook.sent("POST /1")[0]["headers"]["Authorization"] == (
        "Bearer mock-cafe-token"
    )


async def test_no_page_is_picked_from_a_list_that_never_ends():
    more = {"cursors": {"after": "x"}, "next": "https://x"}
    with fake_facebook() as facebook:
        facebook.serve(PAGES, lambda request: {"data": [PAGE], "paging": more})
        with pytest.raises(BlockExecutionError, match="more Pages than can be read"):
            await run(FacebookSendMessageBlock(), person_id="7", text="Hi")
    assert {name for name, _ in facebook.calls} == {PAGES}


@pytest.mark.parametrize(
    "pages, wanted, says",
    [
        ([], "", "no longer covers the"),
        ([PAGE], "Maple Cafe", "does not cover Maple Cafe"),
        ([PAGE, {**CAFE, "name": PAGE["name"]}], PAGE["name"], "more than one"),
        ([{"id": "101", "name": "Maple Florist"}], "", "full control"),
    ],
)
async def test_a_page_that_is_not_there_is_never_replaced(
    pages: list[Any], wanted: str, says: str
):
    with fake_facebook() as facebook:
        facebook.on(PAGES, {"data": pages})
        with pytest.raises(BlockExecutionError, match=says):
            await run(
                FacebookHideCommentBlock(), BOTH_PAGES, comment_id="1", page=wanted
            )


async def test_a_page_that_another_sign_in_shared_is_not_used():
    """Meta answers every sign-in of a business with the Pages of the last one."""
    with fake_facebook() as facebook:
        facebook.on("POST /1", {"success": True})
        facebook.serve(PAGES, lambda request: {"data": [CAFE, PAGE]})
        await run(FacebookHideCommentBlock(), comment_id="1")
        [request] = facebook.sent("POST /1")
        assert request["headers"]["Authorization"] == "Bearer mock-page-token"
        with pytest.raises(BlockExecutionError, match="does not cover Maple Cafe"):
            await run(FacebookHideCommentBlock(), comment_id="1", page="Maple Cafe")

        facebook.serve(PAGES, lambda request: {"data": [CAFE]})
        with pytest.raises(BlockExecutionError, match="Connect Facebook again"):
            await run(FacebookHideCommentBlock(), comment_id="1")
    assert len(facebook.sent("POST /1")) == 1


async def test_a_reply_with_a_person_in_it_is_not_quoted_when_it_is_odd():
    row = {"id": "1", "created_time": "soon", "message": NAME}
    posts = [{"id": "101_1", "comments": {"data": [row]}}]
    with fake_facebook() as facebook:
        facebook.on("GET /101/published_posts", {"data": posts})
        error = await _failure(FacebookGetNewCommentsBlock())
    assert "could not be read" in str(error)


async def test_meta_may_leave_out_or_blank_whatever_is_optional():
    row = {"id": "1_1", "created_time": moment(NOON - 5)}
    row |= {"message": None, "from": None, "parent": None}
    posts = [{"id": "101_1", "message": None, "comments": {"data": [row]}}]
    with fake_facebook() as facebook:
        facebook.on("GET /101/published_posts", {"data": posts})
        found = await run(FacebookGetNewCommentsBlock())
    [comment] = found["comment"]
    assert (comment["text"], comment["person_id"], comment["post_text"]) == ("", "", "")
