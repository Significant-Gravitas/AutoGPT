"""Reading a location's reviews, and replying to one."""

import pytest

from backend.blocks.google._business_profile_api import V4_API
from backend.blocks.google.business_profile_reviews import (
    GoogleBusinessProfileListReviewsBlock,
    GoogleBusinessProfileReplyToReviewBlock,
)
from backend.blocks.google.conftest import FakeGoogle
from backend.util.exceptions import BlockInputError

_LOCATION = "accounts/1/locations/7"
_REVIEWS = f"{V4_API}/{_LOCATION}/reviews"


def _review(review_id: str, stars: str, replied: bool = False) -> dict:
    review = {
        "name": f"{_LOCATION}/reviews/{review_id}",
        "reviewer": {"displayName": f"Reviewer {review_id}"},
        "starRating": stars,
        "comment": f"Review {review_id}",
    }
    if replied:
        review["reviewReply"] = {
            "comment": "Thanks!",
            "updateTime": "2026-12-03T10:00:00Z",
        }
    return review


async def test_reads_on_until_it_has_enough_unanswered_reviews(
    fake_google: FakeGoogle, run
):
    fake_google.routes[("GET", _REVIEWS)] = [
        {
            "reviews": [_review("a", "ONE", replied=True), _review("b", "TWO")],
            "averageRating": 3.9,
            "totalReviewCount": 41,
            "nextPageToken": "p2",
        },
        {
            "reviews": [_review("c", "TWO"), _review("d", "THREE")],
            "averageRating": 3.9,
            "totalReviewCount": 41,
            "nextPageToken": "p3",
        },
    ]
    outputs = await run(
        GoogleBusinessProfileListReviewsBlock(),
        location=_LOCATION,
        max_reviews=2,
        sort_by="lowest",
        unanswered_only=True,
    )
    reviews = outputs["reviews"][0]
    assert [(r.review.rsplit("/", 1)[1], r.rating, r.reply) for r in reviews] == [
        ("b", 2, ""),
        ("c", 2, ""),
    ]
    assert outputs["average_rating"] == [3.9]
    assert outputs["total_reviews"] == [41]
    # The run stopped after the first review on page 2: read on from there.
    assert outputs["next_page_token"] == ["p2~c"]
    pages = fake_google.sent("GET", _REVIEWS)
    assert [p["params"] for p in pages] == [
        {"pageSize": 50, "orderBy": "rating"},
        {"pageSize": 50, "orderBy": "rating", "pageToken": "p2"},
    ]


async def test_a_page_with_fewer_reviews_than_wanted_ends_the_list(
    fake_google: FakeGoogle, run
):
    fake_google.routes[("GET", _REVIEWS)] = {
        "reviews": [_review("a", "FIVE", replied=True)],
        "averageRating": 5,
        "totalReviewCount": 1,
    }
    outputs = await run(
        GoogleBusinessProfileListReviewsBlock(), location=_LOCATION, max_reviews=3
    )
    [review] = outputs["reviews"][0]
    assert (review.rating, review.reply, review.replied_at) == (
        5,
        "Thanks!",
        "2026-12-03T10:00:00Z",
    )
    assert "next_page_token" not in outputs
    [page] = fake_google.sent("GET", _REVIEWS)
    # Newest first is Google's own order, so no orderBy is sent.
    assert page["params"] == {"pageSize": 50}


async def test_reading_on_with_the_token_misses_no_unanswered_review(
    fake_google: FakeGoogle, run
):
    pages = {
        "": {
            "reviews": [
                _review("a", "ONE", replied=True),
                _review("b", "TWO"),
                _review("c", "TWO"),
                _review("d", "THREE", replied=True),
            ],
            "nextPageToken": "p2",
        },
        "p2": {
            "reviews": [
                _review("e", "ONE"),
                _review("f", "FOUR", replied=True),
                _review("g", "FIVE"),
            ]
        },
    }
    fake_google.routes[("GET", _REVIEWS)] = lambda params: pages[
        params.get("pageToken", "")
    ]
    read, tokens, token = [], [], ""
    for _ in range(6):
        outputs = await run(
            GoogleBusinessProfileListReviewsBlock(),
            location=_LOCATION,
            max_reviews=1,
            unanswered_only=True,
            page_token=token,
        )
        read += [r.review.rsplit("/", 1)[1] for r in outputs["reviews"][0]]
        if not outputs.get("next_page_token"):
            break
        token = outputs["next_page_token"][0]
        tokens.append(token)
    assert read == ["b", "c", "e", "g"]
    assert tokens == ["~b", "~c", "p2~e"]


@pytest.mark.parametrize(
    "pages_now, expected",
    [
        # A new review arrived at the top: carry on after a, wherever it is now.
        ({"": ["new", "a", "b", "c"]}, "b"),
        # Enough arrived to push a onto the next page: find it there.
        ({"": ["n1", "n2", "n3"], "p2": ["a", "b", "c"]}, "b"),
    ],
)
async def test_reading_on_after_new_reviews_arrive(
    fake_google: FakeGoogle, run, pages_now: dict[str, list[str]], expected: str
):
    # The pages Google serves, by page token; they change between the runs.
    pages = {"": ["a", "b", "c"]}
    fake_google.routes[("GET", _REVIEWS)] = lambda params: _page(
        pages, params.get("pageToken", "")
    )
    first = await run(
        GoogleBusinessProfileListReviewsBlock(), location=_LOCATION, max_reviews=1
    )
    assert first["next_page_token"] == ["~a"]
    pages.clear()
    pages.update(pages_now)
    second = await run(
        GoogleBusinessProfileListReviewsBlock(),
        location=_LOCATION,
        max_reviews=1,
        page_token="~a",
    )
    assert [r.review.rsplit("/", 1)[1] for r in second["reviews"][0]] == [expected]


async def test_says_so_when_the_review_it_carries_on_from_is_gone(
    fake_google: FakeGoogle, run
):
    pages = {"": ["b", "c"], "p2": ["d"]}
    fake_google.routes[("GET", _REVIEWS)] = lambda params: _page(
        pages, params.get("pageToken", "")
    )
    with pytest.raises(BlockInputError, match="isn't in the list any more"):
        await run(
            GoogleBusinessProfileListReviewsBlock(),
            location=_LOCATION,
            max_reviews=1,
            page_token="~a",
        )
    # It looked on every page before giving up, and returned nothing it guessed.
    assert len(fake_google.sent("GET", _REVIEWS)) == 2


def _page(pages: dict[str, list[str]], token: str) -> dict:
    """One page of five-star reviews with these IDs, and the next page's token."""
    tokens = list(pages)
    after = (
        tokens[tokens.index(token) + 1] if tokens.index(token) + 1 < len(tokens) else ""
    )
    return {
        "reviews": [_review(i, "FIVE") for i in pages[token]],
        **({"nextPageToken": after} if after else {}),
    }


async def test_refuses_a_token_it_did_not_make(fake_google: FakeGoogle, run):
    with pytest.raises(BlockInputError, match="isn't a page token"):
        await run(
            GoogleBusinessProfileListReviewsBlock(),
            location=_LOCATION,
            page_token="p2~not a token",
        )
    assert fake_google.calls == []


async def test_replies_to_a_review_given_by_its_id(fake_google: FakeGoogle, run):
    reply_url = f"{_REVIEWS}/abc/reply"
    fake_google.routes[("PUT", reply_url)] = {
        "comment": "Sorry about the wait.",
        "updateTime": "2026-12-04T09:00:00Z",
    }
    outputs = await run(
        GoogleBusinessProfileReplyToReviewBlock(),
        review="abc",
        location=_LOCATION,
        reply=" Sorry about the wait. ",
    )
    assert fake_google.sent("PUT", reply_url)[0]["body"] == {
        "comment": "Sorry about the wait."
    }
    assert outputs == {
        "review": [f"{_LOCATION}/reviews/abc"],
        "reply": ["Sorry about the wait."],
        "replied_at": ["2026-12-04T09:00:00Z"],
    }


@pytest.mark.parametrize(
    "fields, message",
    [
        (
            {"review": f"{_LOCATION}/reviews/abc", "reply": "x" * 4097},
            "up to 4096 bytes",
        ),
        ({"review": f"{_LOCATION}/reviews/abc", "reply": "   "}, "Write the reply"),
        ({"review": "reviews/abc def", "reply": "Thanks"}, "isn't a review"),
    ],
)
async def test_refuses_replies_google_would_not_take(
    fake_google: FakeGoogle, run, fields: dict, message: str
):
    with pytest.raises(BlockInputError, match=message):
        await run(GoogleBusinessProfileReplyToReviewBlock(), **fields)
    assert fake_google.calls == []
