from datetime import date, datetime, time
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
    call_business_profile,
    resolve_location,
)
from ._business_profile_models import translate_errors
from .business_profile_locations import LOCATION_INPUT_DESCRIPTION, TEST_ACCOUNT

_TOPICS = {"update": "STANDARD", "event": "EVENT", "offer": "OFFER"}
TEST_LOCATION = f"{TEST_ACCOUNT}/locations/9876543210"


class BusinessPost(BaseModel):
    """A post on a location's Business Profile."""

    post: str = Field(description="The post's name on Google")
    state: str = Field(default="", description="LIVE, PROCESSING or REJECTED")
    url: str = Field(default="", description="Link to the post on Google Search")
    text: str = Field(default="", description="The post's text")
    created_at: str = Field(default="", description="When it was posted (RFC 3339)")


def to_post(raw: dict[str, Any]) -> BusinessPost:
    return BusinessPost(
        post=str(raw.get("name") or ""),
        state=str(raw.get("state") or ""),
        url=str(raw.get("searchUrl") or ""),
        text=str(raw.get("summary") or ""),
        created_at=str(raw.get("createTime") or ""),
    )


_TEST_POST_RAW = {
    "name": f"{TEST_LOCATION}/localPosts/123",
    "state": "LIVE",
    "searchUrl": "https://local.google.com/place?id=1&use=posts&lpsid=123",
    "summary": "Hot cross buns are back this Friday.",
    "createTime": "2026-12-14T08:00:00Z",
}


class GoogleBusinessProfileCreatePostBlock(Block):
    """Publish an update, event or offer on a location's Business Profile."""

    class Input(BlockSchemaInput):
        credentials: GoogleCredentialsInput = GoogleCredentialsField([BUSINESS_SCOPE])
        location: str = SchemaField(description=LOCATION_INPUT_DESCRIPTION, default="")
        text: str = SchemaField(description="What the post says", max_length=1500)
        post_type: Literal["update", "event", "offer"] = SchemaField(
            description="A news update, an event or an offer", default="update"
        )
        button: Literal[
            "none", "book", "order", "shop", "learn_more", "sign_up", "call"
        ] = SchemaField(description="The post's button, if any", default="none")
        button_url: str = SchemaField(
            description="Where the button goes; not needed for call", default=""
        )
        image_url: str = SchemaField(
            description="A public link to a JPG or PNG photo for the post", default=""
        )
        title: str = SchemaField(description="The event's or offer's title", default="")
        starts_at: str = SchemaField(
            description="When the event or offer starts: YYYY-MM-DD or YYYY-MM-DDTHH:MM",
            default="",
        )
        ends_at: str = SchemaField(
            description="When it ends: YYYY-MM-DD or YYYY-MM-DDTHH:MM", default=""
        )
        coupon_code: str = SchemaField(
            description="An offer's coupon code", default="", advanced=True
        )
        redeem_url: str = SchemaField(
            description="Where to redeem an offer online", default="", advanced=True
        )
        terms: str = SchemaField(
            description="An offer's terms and conditions", default="", advanced=True
        )

    class Output(BlockSchemaOutput):
        post: BusinessPost = SchemaField(description="The published post")

    def __init__(self):
        super().__init__(
            id="734f1a66-4f1e-440f-8b22-3dba657d1654",
            display_name="Create Google Business Profile Post",
            description=(
                "Publishes a post on a business's Google profile, shown on Search "
                "and Maps: a news update, an event or an offer, with an optional "
                "photo and button such as Book or Order."
            ),
            categories={BlockCategory.MARKETING, BlockCategory.SOCIAL},
            input_schema=GoogleBusinessProfileCreatePostBlock.Input,
            output_schema=GoogleBusinessProfileCreatePostBlock.Output,
            disabled=GOOGLE_BUSINESS_PROFILE_DISABLED,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "location": TEST_LOCATION,
                "text": "Hot cross buns are back this Friday.",
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[("post", to_post(_TEST_POST_RAW))],
            test_mock={"_publish": lambda *args, **kwargs: _TEST_POST_RAW},
            effect=BlockEffect.EXTERNAL,
            is_irreversible_action=True,
        )

    async def run(
        self, input_data: Input, *, credentials: GoogleCredentials, **kwargs
    ) -> BlockOutput:
        raw = await translate_errors(
            self._publish(credentials, input_data), self.name, self.id
        )
        yield "post", to_post(raw)

    @staticmethod
    async def _publish(credentials: GoogleCredentials, post: Input) -> dict[str, Any]:
        body = post_body(post)
        ref = await resolve_location(credentials, post.location, need_account=True)
        return await call_business_profile(
            "POST", f"{V4_API}/{ref.full_name}/localPosts", credentials, body=body
        )


def post_body(post: GoogleBusinessProfileCreatePostBlock.Input) -> dict[str, Any]:
    """A v4 ``LocalPost`` from the block's inputs."""
    body: dict[str, Any] = {"summary": post.text, "topicType": _TOPICS[post.post_type]}
    if post.button != "none" and post.post_type != "offer":
        body["callToAction"] = _button(post.button, post.button_url.strip())
    if image := post.image_url.strip():
        if not image.startswith(("https://", "http://")):
            raise BusinessProfileInputError(
                "A post's photo must be a public link. To add a photo from a file, "
                "use Add Google Business Profile Photo."
            )
        body["media"] = [{"mediaFormat": "PHOTO", "sourceUrl": image}]
    if post.post_type != "update":
        if not (post.title.strip() and post.starts_at.strip() and post.ends_at.strip()):
            raise BusinessProfileInputError(
                "An event or offer needs a title, a start and an end."
            )
        body["event"] = {
            "title": post.title.strip(),
            "schedule": schedule(post.starts_at, post.ends_at),
        }
    offer = {
        "couponCode": post.coupon_code.strip(),
        "redeemOnlineUrl": post.redeem_url.strip(),
        "termsConditions": post.terms.strip(),
    }
    if post.post_type == "offer" and any(offer.values()):
        body["offer"] = {key: value for key, value in offer.items() if value}
    return body


def _button(button: str, url: str) -> dict[str, str]:
    if button == "call":
        return {"actionType": "CALL"}
    if not url:
        raise BusinessProfileInputError(f"Give the link the {button} button opens.")
    return {"actionType": button.upper(), "url": url}


def schedule(starts_at: str, ends_at: str) -> dict[str, Any]:
    """A v4 ``TimeInterval``, which needs every field. Times are the business's own."""
    start, end = _moment(starts_at, end=False), _moment(ends_at, end=True)
    if end <= start:
        raise BusinessProfileInputError("The end must come after the start.")
    return {
        "startDate": {"year": start.year, "month": start.month, "day": start.day},
        "startTime": {"hours": start.hour, "minutes": start.minute},
        "endDate": {"year": end.year, "month": end.month, "day": end.day},
        "endTime": {"hours": end.hour, "minutes": end.minute},
    }


def _moment(value: str, *, end: bool) -> datetime:
    value = value.strip()
    try:
        if len(value) == 10:
            return datetime.combine(
                date.fromisoformat(value), time(23, 59) if end else time()
            )
        # Google takes hours and minutes; seconds would compare unseen.
        moment = datetime.fromisoformat(value)
        return moment.replace(tzinfo=None, second=0, microsecond=0)
    except ValueError:
        raise BusinessProfileInputError(
            f"{value!r} isn't a date or time. Write it as YYYY-MM-DD or YYYY-MM-DDTHH:MM."
        ) from None
