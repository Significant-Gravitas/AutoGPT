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
    assert outputs["next_page_token"] == ["p3"]
    pages = fake_google.sent("GET", _REVIEWS)
    assert [p["params"] for p in pages] == [
        {"pageSize": 50, "orderBy": "rating"},
        {"pageSize": 50, "orderBy": "rating", "pageToken": "p2"},
    ]


async def test_asks_for_no_more_reviews_than_wanted(fake_google: FakeGoogle, run):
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
    assert page["params"] == {"pageSize": 3, "orderBy": "update_time desc"}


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
