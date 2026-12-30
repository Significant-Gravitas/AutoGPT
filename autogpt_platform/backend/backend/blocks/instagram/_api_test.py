"""The Instagram blocks against a stand-in for Meta's API."""

from typing import Any

import pytest
from aiohttp import ClientError

from backend.blocks.instagram._api import MAX_SCAN_PAGES
from backend.blocks.instagram._errors import InstagramError, raise_for_error
from backend.blocks.instagram._fake_instagram_test import (
    ACCOUNT_ID,
    fake_instagram,
    refusal,
    reply,
    run,
)
from backend.blocks.instagram.comments import (
    InstagramGetMediaCommentsBlock,
    InstagramReplyToCommentBlock,
    keyword_pattern,
)
from backend.blocks.instagram.media import InstagramListMediaBlock
from backend.blocks.instagram.messages import (
    InstagramSendDirectMessageBlock,
    InstagramSendPrivateReplyBlock,
)
from backend.util.exceptions import BlockExecutionError, BlockUnknownError
from backend.util.request import HTTPServerError

MEDIA_ID = "17895695668004550"
COMMENT_ID = "17870913679156914"
PERSON_ID = "1784140000000777"
MEDIA = f"GET /{ACCOUNT_ID}/media"
COMMENTS = f"GET /{MEDIA_ID}/comments"
MESSAGES = f"POST /{ACCOUNT_ID}/messages"
REPLIES = f"POST /{COMMENT_ID}/replies"
SENT = {"recipient_id": PERSON_ID, "message_id": "mid-1"}


def _comment(id: str, text: str, **fields: Any) -> dict[str, Any]:
    return {
        "id": id,
        "text": text,
        "username": "jordan.example",
        "from": {"id": PERSON_ID, "username": "jordan.example"},
        "timestamp": "2026-12-20T10:05:00+0000",
        "like_count": 0,
        **fields,
    }


def _page(*records: dict[str, Any], after: str | None = None) -> dict[str, Any]:
    if after is None:
        return {"data": list(records), "paging": {"cursors": {"after": "end"}}}
    paging = {
        "cursors": {"after": after},
        "next": f"https://graph.facebook.com/next?access_token=secret&after={after}",
    }
    return {"data": list(records), "paging": paging}


def _ids(outputs: list[tuple[str, Any]], name: str = "comment_id") -> list[str]:
    return [value for output, value in outputs if output == name]


async def test_listing_media_reads_what_instagram_leaves_out():
    reel = {
        "id": "1",
        "caption": "Comment LEADS",
        "media_type": "VIDEO",
        "media_product_type": "REELS",
        "permalink": "https://www.instagram.com/reel/x/",
        "timestamp": "2026-12-20T09:30:00+0000",
        "comments_count": 4,
        "like_count": 9,
    }
    with fake_instagram() as instagram:
        instagram.on(MEDIA, _page(reel, {"id": "2", "media_type": "IMAGE"}))
        outputs = await run(InstagramListMediaBlock())

    media = dict(outputs)["media"]
    assert media[0] == {**reel, "timestamp": "2026-12-20T09:30:00Z"}
    assert (media[1]["caption"], media[1]["like_count"]) == ("", None)
    assert _ids(outputs, "media_id") == ["1", "2"]
    [call] = instagram.sent(MEDIA)
    assert call["headers"]["Authorization"] == "Bearer mock-instagram-access-token"
    assert call["allow_redirects"] is False


@pytest.mark.parametrize(
    "kind, expected", [("all", ["1", "2"]), ("reels", ["1"]), ("posts", ["2"])]
)
async def test_listing_media_by_kind(kind: str, expected: list[str]):
    media = [
        {"id": "1", "media_product_type": "REELS"},
        {"id": "2", "media_product_type": "FEED"},
    ]
    with fake_instagram() as instagram:
        instagram.on(MEDIA, _page(*media))
        outputs = await run(InstagramListMediaBlock(), kind=kind)
    assert _ids(outputs, "media_id") == expected


async def test_comments_are_read_page_by_page():
    with fake_instagram() as instagram:
        instagram.on(
            COMMENTS, _page(_comment("3", "c"), after="p2"), _page(_comment("2", "b"))
        )
        outputs = await run(InstagramGetMediaCommentsBlock(), media_id=MEDIA_ID)

    assert _ids(outputs) == ["3", "2"]
    assert ("has_more", False) in outputs
    first, second = instagram.sent(COMMENTS)
    assert "after" not in first["params"]
    assert second["params"]["after"] == "p2"
    comment = dict(outputs)["comments"][0]
    assert (comment["username"], comment["author_id"]) == ("jordan.example", PERSON_ID)


async def test_the_limit_stops_reading_and_says_there_is_more():
    page = _page(_comment("3", "c"), _comment("2", "b"), after="p2")
    with fake_instagram() as instagram:
        instagram.on(COMMENTS, page)
        outputs = await run(
            InstagramGetMediaCommentsBlock(), media_id=MEDIA_ID, limit=1
        )
    assert _ids(outputs) == ["3"]
    assert ("has_more", True) in outputs


async def test_a_search_gives_up_after_the_newest_pages_and_says_so():
    page = _page(_comment("1", "nice"), after="again")
    with fake_instagram() as instagram:
        instagram.on(COMMENTS, *[page] * (MAX_SCAN_PAGES + 1))
        outputs = await run(
            InstagramGetMediaCommentsBlock(), media_id=MEDIA_ID, keywords=["leads"]
        )
    assert len(instagram.sent(COMMENTS)) == MAX_SCAN_PAGES
    assert outputs == [("comments", []), ("has_more", True)]


@pytest.mark.parametrize(
    "text, found",
    [
        ("LEADS", True),
        ("leads please!", True),
        ("Send me the Leads🙏", True),
        ("#LEADS", True),
        ("inbox me", True),
        ("this misleads people", False),
        ("leadsheet", False),
        ("nice post", False),
        ("", False),
        ("préleads", False),
        ("leadsé", False),
        ("pre\u0301leads", False),
        ("лидыleads", False),
        ("x\u0334leads", False),
        ("LEADS\U00020bb7", True),
        ("𝐋𝐄𝐀𝐃𝐒 please", True),
        ("ＬＥＡＤＳ", True),
        ("LEADS요", True),
        ("ぜひ資料くださいお願いします", True),
    ],
)
async def test_keywords_match_whole_words_in_any_case(text: str, found: bool):
    with fake_instagram() as instagram:
        instagram.on(COMMENTS, _page(_comment("1", text)))
        outputs = await run(
            InstagramGetMediaCommentsBlock(),
            media_id=MEDIA_ID,
            keywords=["Leads", " INBOX ", "資料ください"],
        )
    assert _ids(outputs) == (["1"] if found else [])


@pytest.mark.parametrize("keywords", [[], [""], ["  "]])
def test_blank_keywords_filter_nothing(keywords: list[str]):
    assert keyword_pattern(keywords) is None


def test_a_keyword_is_text_and_not_a_pattern():
    pattern = keyword_pattern(["c++ (beta)"])
    assert pattern and pattern.search("i want c++ (beta) now")
    assert not pattern.search("ccc beta")


@pytest.mark.parametrize("include, expected", [(False, ["2"]), (True, ["3", "2"])])
async def test_the_accounts_own_comments_are_left_out_unless_asked_for(
    include: bool, expected: list[str]
):
    own = _comment(
        "3",
        "Comment LEADS below",
        username="mapleflorist",
        **{"from": {"id": ACCOUNT_ID, "username": "mapleflorist"}},
    )
    with fake_instagram() as instagram:
        instagram.on(COMMENTS, _page(own, _comment("2", "LEADS")))
        outputs = await run(
            InstagramGetMediaCommentsBlock(),
            media_id=MEDIA_ID,
            keywords=["leads"],
            include_own_comments=include,
        )
    assert _ids(outputs) == expected


@pytest.mark.parametrize(
    "author, own",
    [
        ({"id": ACCOUNT_ID, "username": "newhandle"}, True),
        ({"id": PERSON_ID, "username": "mapleflorist"}, False),
        (None, True),
    ],
    ids=["renamed", "old handle, somebody else", "no ID given"],
)
async def test_the_accounts_id_decides_and_its_handle_only_without_one(
    author: dict[str, str] | None, own: bool
):
    comment = _comment("1", "LEADS", username="mapleflorist", **{"from": author})
    if author is None:
        del comment["from"]
    with fake_instagram() as instagram:
        instagram.on(COMMENTS, _page(comment))
        outputs = await run(InstagramGetMediaCommentsBlock(), media_id=MEDIA_ID)
    assert _ids(outputs) == ([] if own else ["1"])


@pytest.mark.parametrize(
    "posted_after",
    ["2026-12-20T10:05:00", "2026-12-20T10:05:00Z", "2026-12-20T05:05:00-05:00"],
)
async def test_only_comments_after_the_last_check(posted_after: str):
    """And no page is read once a whole one is older."""
    with fake_instagram() as instagram:
        instagram.on(
            COMMENTS,
            _page(
                _comment("4", "new", timestamp="2026-12-20T10:05:01+0000"),
                _comment("3", "same second"),
                after="p2",
            ),
            _page(_comment("2", "old"), after="p3"),
        )
        outputs = await run(
            InstagramGetMediaCommentsBlock(),
            media_id=MEDIA_ID,
            posted_after=posted_after,
        )
    assert _ids(outputs) == ["4"]
    assert ("has_more", False) in outputs


async def test_a_private_reply_is_addressed_to_the_comment():
    with fake_instagram() as instagram:
        instagram.on(MESSAGES, SENT)
        outputs = await run(
            InstagramSendPrivateReplyBlock(), comment_id=COMMENT_ID, text="The guide"
        )
    assert outputs == [
        ("message_id", "mid-1"),
        ("recipient_id", PERSON_ID),
        ("comment_id", COMMENT_ID),
    ]
    assert instagram.sent(MESSAGES)[0]["json"] == {
        "recipient": {"comment_id": COMMENT_ID},
        "message": {"text": "The guide"},
    }


async def test_a_direct_message_is_addressed_to_the_person():
    with fake_instagram() as instagram:
        instagram.on(MESSAGES, SENT)
        outputs = await run(
            InstagramSendDirectMessageBlock(), recipient_id=PERSON_ID, text="Hello"
        )
    assert outputs == [("message_id", "mid-1"), ("recipient_id", PERSON_ID)]
    assert instagram.sent(MESSAGES)[0]["json"] == {
        "recipient": {"id": PERSON_ID},
        "message": {"text": "Hello"},
    }


async def test_a_public_reply_goes_under_the_comment():
    with fake_instagram() as instagram:
        instagram.on(REPLIES, {"id": "17873440459141021"})
        outputs = await run(
            InstagramReplyToCommentBlock(),
            comment_id=COMMENT_ID,
            text="Sent! Check your DMs",
        )
    assert outputs == [("reply_id", "17873440459141021"), ("comment_id", COMMENT_ID)]
    assert instagram.sent(REPLIES)[0]["json"] == {"message": "Sent! Check your DMs"}


async def test_comment_to_dm_from_keyword_to_public_reply():
    """The whole flow: only the matching commenter gets a message, then a reply."""
    with fake_instagram() as instagram:
        instagram.on(
            COMMENTS, _page(_comment("9", "so pretty"), _comment(COMMENT_ID, "leads"))
        )
        instagram.on(MESSAGES, SENT)
        instagram.on(REPLIES, {"id": "5"})
        found = await run(
            InstagramGetMediaCommentsBlock(), media_id=MEDIA_ID, keywords=["LEADS"]
        )
        for comment_id in _ids(found):
            sent = await run(
                InstagramSendPrivateReplyBlock(), comment_id=comment_id, text="Guide"
            )
            await run(
                InstagramReplyToCommentBlock(),
                comment_id=dict(sent)["comment_id"],
                text="Sent!",
            )
    assert [route for route, _ in instagram.calls] == [COMMENTS, MESSAGES, REPLIES]


@pytest.mark.parametrize(
    "answer, status, words",
    [
        (refusal(190, 463), 401, "Connect Instagram again"),
        (reply(b"", 401), 401, "Connect Instagram again"),
        (refusal(100, 2534025), 400, "within 7 days"),
        (refusal(-1, 2534023), 400, "may already have had one"),
        (refusal(10, 2534022), 400, "within 24 hours"),
        (refusal(100, 2534014), 400, "not a username"),
        (refusal(200, 2534041), 400, "allow access to messages"),
        (
            refusal(
                200,
                message="(#200) The account owner has disabled access to Instagram "
                "Direct Messaging Outside of Instagram App.",
            ),
            400,
            "allow access to messages",
        ),
        (
            refusal(
                10,
                message="(#10) Access is denied because the instagram account type is "
                "not business or creator.",
            ),
            400,
            "switch this one to a professional account",
        ),
        (refusal(100, 33), 404, "no post or comment with that ID"),
        (refusal(10, status=403), 403, "missing a permission"),
        (refusal(200, status=403), 403, "missing a permission"),
        (refusal(4, status=403), 429, "limiting requests"),
        (refusal(613, 2534040), 429, "limiting requests"),
        (refusal(80002), 429, "limiting requests"),
        (reply(b"<html>", 429), 429, "limiting requests"),
        (refusal(100, message="(#100) Param text is bad"), 400, "Param text is bad"),
        (reply(b"<html>", 418), 418, "HTTP 418"),
    ],
)
def test_a_refusal_says_what_to_do(answer: Any, status: int, words: str):
    with pytest.raises(InstagramError, match=words) as caught:
        raise_for_error(answer)
    assert caught.value.status_code == status


@pytest.mark.parametrize(
    "answer", [refusal(2, status=500), refusal(1), reply(b"", 503)]
)
def test_an_outage_is_not_blamed_on_the_user(answer: Any):
    with pytest.raises(HTTPServerError, match="Try again in a few minutes"):
        raise_for_error(answer)


async def test_an_expired_comment_fails_the_block_as_the_users_to_fix():
    with fake_instagram() as instagram:
        instagram.on(MESSAGES, refusal(100, 2534025))
        with pytest.raises(BlockExecutionError, match="within 7 days"):
            await run(
                InstagramSendPrivateReplyBlock(), comment_id=COMMENT_ID, text="Hi"
            )


@pytest.mark.parametrize(
    "lost",
    [ClientError("https://x?access_token=secret"), TimeoutError(), reply(b"", 502)],
)
async def test_a_message_is_never_sent_twice(lost: Any):
    with fake_instagram() as instagram:
        instagram.on(MESSAGES, lost, SENT)
        with pytest.raises(BlockUnknownError, match="check Instagram before") as caught:
            await run(
                InstagramSendPrivateReplyBlock(), comment_id=COMMENT_ID, text="Hi"
            )
    assert "secret" not in str(caught.value)
    assert len(instagram.sent(MESSAGES)) == 1
    assert instagram.client.call_args.kwargs["retry_max_attempts"] == 1


async def test_reading_is_tried_again():
    with fake_instagram() as instagram:
        instagram.on(COMMENTS, _page())
        await run(InstagramGetMediaCommentsBlock(), media_id=MEDIA_ID)
    assert instagram.client.call_args.kwargs["retry_max_attempts"] == 3


@pytest.mark.parametrize(
    "bad_id", ["https://www.instagram.com/p/abc/", "1/../me", "@jordan", "１２", ""]
)
async def test_only_an_instagram_id_reaches_the_url(bad_id: str):
    with fake_instagram() as instagram:
        with pytest.raises(BlockExecutionError, match="the number Instagram uses"):
            await run(InstagramReplyToCommentBlock(), comment_id=bad_id, text="Hi")
    assert not instagram.calls


async def test_a_message_is_measured_in_bytes():
    fits, too_long = "é" * 500, "é" * 501
    with fake_instagram() as instagram:
        instagram.on(MESSAGES, SENT)
        block = InstagramSendDirectMessageBlock()
        await run(block, recipient_id=PERSON_ID, text=fits)
        with pytest.raises(BlockExecutionError, match="at most 1000 bytes"):
            await run(block, recipient_id=PERSON_ID, text=too_long)
    assert len(instagram.calls) == 1
