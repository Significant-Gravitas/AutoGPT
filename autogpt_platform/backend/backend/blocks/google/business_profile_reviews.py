import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.blocks._base import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.data.model import SchemaField

from ._auth import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    GoogleCredentials,
    GoogleCredentialsField,
    GoogleCredentialsInput,
)
from ._business_profile_api import (
    BUSINESS_SCOPE,
    GOOGLE_BUSINESS_PROFILE_DISABLED,
    V4_API,
    BusinessProfileInputError,
    as_dict,
    call_business_profile,
    json_objects,
    resolve_location,
)
from ._business_profile_models import translate_errors
from .business_profile_locations import LOCATION_INPUT_DESCRIPTION, TEST_ACCOUNT

_STARS = {"ONE": 1, "TWO": 2, "THREE": 3, "FOUR": 4, "FIVE": 5}
# Google lists the newest first unless asked otherwise.
_ORDER = {"highest": "rating desc", "lowest": "rating"}
_PAGE_SIZE = 50
_MAX_PAGES = 10
_MAX_REPLY_BYTES = 4096
_REVIEW_NAME = re.compile(r"^accounts/\d+/locations/\d+/reviews/[^/\s]+$")
_REVIEW_ID = re.compile(r"^[A-Za-z0-9_-]+$")
# This block's own page token: Google's, then where in that page to carry on.
_CURSOR = re.compile(r"^(?P<token>.*)~(?P<last>[A-Za-z0-9_-]+)$")
_TEST_REVIEW_NAME = f"{TEST_ACCOUNT}/locations/9876543210/reviews/AbFvOqm"
_TEST_REVIEW_RAW = {
    "name": _TEST_REVIEW_NAME,
    "reviewId": "AbFvOqm",
    "reviewer": {"displayName": "Sam P."},
    "starRating": "FOUR",
    "comment": "Great sourdough, but the queue was long.",
    "createTime": "2026-12-01T09:30:00Z",
    "updateTime": "2026-12-01T09:30:00Z",
}


class BusinessReview(BaseModel):
    """A customer's review of a location, with the business's reply if any."""

    review: str = Field(
        description="The review's name, for Reply to Google Business Profile Review"
    )
    reviewer: str = Field(default="", description="The reviewer's name on Google")
    rating: int = Field(
        default=0, description="Stars, 1 to 5; 0 when Google gives none"
    )
    comment: str = Field(default="", description="What the reviewer wrote")
    created_at: str = Field(default="", description="When it was written (RFC 3339)")
    updated_at: str = Field(default="", description="When it last changed (RFC 3339)")
    reply: str = Field(default="", description="The business's public reply, if any")
    replied_at: str = Field(default="", description="When the reply last changed")


def to_review(raw: dict[str, Any]) -> BusinessReview:
    """Map a v4 ``Review`` to what the blocks output."""
    reply = as_dict(raw.get("reviewReply"))
    return BusinessReview(
        review=str(raw.get("name") or ""),
        reviewer=str(as_dict(raw.get("reviewer")).get("displayName") or ""),
        rating=_STARS.get(str(raw.get("starRating")), 0),
        comment=str(raw.get("comment") or ""),
        created_at=str(raw.get("createTime") or ""),
        updated_at=str(raw.get("updateTime") or ""),
        reply=str(reply.get("comment") or ""),
        replied_at=str(reply.get("updateTime") or ""),
    )


_TEST_REVIEW = to_review(_TEST_REVIEW_RAW)


class GoogleBusinessProfileListReviewsBlock(Block):
    """List a location's Google reviews, with ratings and replies."""

    class Input(BlockSchemaInput):
        credentials: GoogleCredentialsInput = GoogleCredentialsField([BUSINESS_SCOPE])
        location: str = SchemaField(description=LOCATION_INPUT_DESCRIPTION, default="")
        max_reviews: int = SchemaField(
            description="Most reviews to return", default=50, ge=1, le=500
        )
        sort_by: Literal["newest", "highest", "lowest"] = SchemaField(
            description="Newest first, or by star rating", default="newest"
        )
        unanswered_only: bool = SchemaField(
            description="Only reviews the business hasn't replied to", default=False
        )
        page_token: str = SchemaField(
            description="Token from a previous run, to read on from there",
            default="",
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        reviews: list[BusinessReview] = SchemaField(description="The reviews")
        review: BusinessReview = SchemaField(description="Each review")
        average_rating: float = SchemaField(
            description="The location's average rating across all its reviews"
        )
        total_reviews: int = SchemaField(description="How many reviews it has in all")
        next_page_token: str = SchemaField(
            description="Token for the reviews after these; only sent when there are more"
        )

    def __init__(self):
        super().__init__(
            id="910223e5-ce76-4319-a86f-1b105fe27a58",
            display_name="List Google Business Profile Reviews",
            description=(
                "Lists the Google reviews of a business on Search and Maps: each "
                "reviewer, star rating, comment and the business's reply, plus the "
                "average rating and review count. Can list only unanswered reviews."
            ),
            categories={BlockCategory.MARKETING, BlockCategory.DATA},
            input_schema=GoogleBusinessProfileListReviewsBlock.Input,
            output_schema=GoogleBusinessProfileListReviewsBlock.Output,
            disabled=GOOGLE_BUSINESS_PROFILE_DISABLED,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "max_reviews": 10},
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("review", _TEST_REVIEW),
                ("reviews", [_TEST_REVIEW]),
                ("average_rating", 4.6),
                ("total_reviews", 128),
                ("next_page_token", "next-page"),
            ],
            test_mock={
                "_fetch": lambda *args, **kwargs: {
                    "reviews": [_TEST_REVIEW_RAW],
                    "averageRating": 4.6,
                    "totalReviewCount": 128,
                    "nextPageToken": "next-page",
                }
            },
            effect=BlockEffect.READ,
        )

    async def run(
        self, input_data: Input, *, credentials: GoogleCredentials, **kwargs
    ) -> BlockOutput:
        reply = await translate_errors(
            self._fetch(credentials, input_data), self.name, self.id
        )
        reviews = [to_review(raw) for raw in json_objects(reply.get("reviews"))]
        for review in reviews:
            yield "review", review
        yield "reviews", reviews
        yield "average_rating", float(reply.get("averageRating") or 0)
        yield "total_reviews", int(reply.get("totalReviewCount") or 0)
        if reply.get("nextPageToken"):
            yield "next_page_token", str(reply["nextPageToken"])

    @staticmethod
    async def _fetch(credentials: GoogleCredentials, query: Input) -> dict[str, Any]:
        """Read pages until there are enough reviews.

        A run can stop part-way through a page. Its token then names the page
        and the last review it returned (``<Google's token>~<review ID>``), and
        the next run carries on after that review. Reviews that arrived since
        can push it onto a later page, so the next run looks for it there too.
        """
        ref = await resolve_location(credentials, query.location, need_account=True)
        url = f"{V4_API}/{ref.full_name}/reviews"
        token, after = split_page_token(query.page_token)
        found: list[dict[str, Any]] = []
        reply: dict[str, Any] = {}
        for _ in range(_MAX_PAGES):
            reply = await _reviews_page(url, credentials, query.sort_by, token)
            page = json_objects(reply.get("reviews"))
            next_page = str(reply.get("nextPageToken") or "")
            start, after = _start_after(page, after)
            for index in range(start, len(page)):
                if not (query.unanswered_only and page[index].get("reviewReply")):
                    found.append(page[index])
                if len(found) == query.max_reviews:
                    rest = _token_after(token, page, index)
                    return {
                        **reply,
                        "reviews": found,
                        "nextPageToken": rest or next_page,
                    }
            token = next_page
            if not token:
                break
        if after:
            raise BusinessProfileInputError(
                "The review this page token carries on from isn't in the list any "
                "more, or not within the pages this block reads. List the reviews "
                "again without a page token."
            )
        return {**reply, "reviews": found, "nextPageToken": token}


async def _reviews_page(
    url: str, credentials: GoogleCredentials, sort_by: str, token: str
) -> dict[str, Any]:
    params: dict[str, Any] = {"pageSize": _PAGE_SIZE}
    if order := _ORDER.get(sort_by):
        params["orderBy"] = order
    if token:
        params["pageToken"] = token
    return await call_business_profile("GET", url, credentials, params=params)


def split_page_token(value: str) -> tuple[str, str]:
    """A token from an earlier run: Google's page token, and the ID of the last
    review the run returned when it stopped part-way through that page."""
    value = value.strip()
    if "~" not in value:
        return value, ""
    match = _CURSOR.match(value)
    if match is None:
        raise BusinessProfileInputError(
            f"{value!r} isn't a page token from List Google Business Profile Reviews."
        )
    return match["token"], match["last"]


def _start_after(page: list[dict[str, Any]], after: str) -> tuple[int, str]:
    """Where to start reading ``page``, and the review still to find.

    Until the review a token carries on from turns up, every page before it
    is skipped: its reviews arrived since and come ahead of it in the list.
    """
    if not after:
        return 0, ""
    ids = [_review_id(review) for review in page]
    if after in ids:
        return ids.index(after) + 1, ""
    return len(page), after


def _token_after(token: str, page: list[dict[str, Any]], index: int) -> str:
    """The token to carry on after ``page[index]``; empty at the page's end."""
    if index + 1 >= len(page):
        return ""
    return f"{token}~{_review_id(page[index])}"


def _review_id(review: dict[str, Any]) -> str:
    return str(
        review.get("reviewId") or str(review.get("name") or "").rpartition("/")[2]
    )


class GoogleBusinessProfileReplyToReviewBlock(Block):
    """Post the business's public reply to a Google review, or change it."""

    class Input(BlockSchemaInput):
        credentials: GoogleCredentialsInput = GoogleCredentialsField([BUSINESS_SCOPE])
        review: str = SchemaField(
            description="The review's name from List Google Business Profile Reviews"
        )
        reply: str = SchemaField(
            description="The public reply; it replaces any reply already there"
        )
        location: str = SchemaField(
            description="The location, only needed when review is a bare review ID",
            default="",
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        review: str = SchemaField(description="The review's name")
        reply: str = SchemaField(description="The reply as Google saved it")
        replied_at: str = SchemaField(description="When the reply was saved (RFC 3339)")

    def __init__(self):
        super().__init__(
            id="8aa94954-5847-4c98-81cd-2a2dd75e9641",
            display_name="Reply to Google Business Profile Review",
            description=(
                "Posts the business's public reply to a Google review, or replaces "
                "the reply already there. Everyone who reads the review sees it, "
                "and the reviewer is told."
            ),
            categories={BlockCategory.MARKETING, BlockCategory.COMMUNICATION},
            input_schema=GoogleBusinessProfileReplyToReviewBlock.Input,
            output_schema=GoogleBusinessProfileReplyToReviewBlock.Output,
            disabled=GOOGLE_BUSINESS_PROFILE_DISABLED,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "review": _TEST_REVIEW_NAME,
                "reply": "Thanks, Sam! We've added a second till for the morning rush.",
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("review", _TEST_REVIEW_NAME),
                (
                    "reply",
                    "Thanks, Sam! We've added a second till for the morning rush.",
                ),
                ("replied_at", "2026-12-02T08:00:00Z"),
            ],
            test_mock={
                "_reply": lambda *args, **kwargs: {
                    "comment": "Thanks, Sam! We've added a second till for the morning rush.",
                    "updateTime": "2026-12-02T08:00:00Z",
                }
            },
            effect=BlockEffect.EXTERNAL,
            is_irreversible_action=True,
        )

    async def run(
        self, input_data: Input, *, credentials: GoogleCredentials, **kwargs
    ) -> BlockOutput:
        review = await translate_errors(
            self._review_name(credentials, input_data), self.name, self.id
        )
        saved = await translate_errors(
            self._reply(credentials, review, input_data.reply), self.name, self.id
        )
        yield "review", review
        yield "reply", str(saved.get("comment") or "")
        yield "replied_at", str(saved.get("updateTime") or "")

    @staticmethod
    async def _review_name(credentials: GoogleCredentials, query: Input) -> str:
        review = query.review.strip()
        if _REVIEW_NAME.match(review):
            return review
        if not _REVIEW_ID.match(review):
            raise BusinessProfileInputError(
                f"{review!r} isn't a review. Use a review's name from List Google "
                "Business Profile Reviews."
            )
        ref = await resolve_location(credentials, query.location, need_account=True)
        return f"{ref.full_name}/reviews/{review}"

    @staticmethod
    async def _reply(
        credentials: GoogleCredentials, review: str, text: str
    ) -> dict[str, Any]:
        text = text.strip()
        if not text:
            raise BusinessProfileInputError("Write the reply to post.")
        if len(text.encode()) > _MAX_REPLY_BYTES:
            raise BusinessProfileInputError(
                f"Google takes replies of up to {_MAX_REPLY_BYTES} bytes; shorten it."
            )
        return await call_business_profile(
            "PUT", f"{V4_API}/{review}/reply", credentials, body={"comment": text}
        )
