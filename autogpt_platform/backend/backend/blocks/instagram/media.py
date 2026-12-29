"""List what an Instagram account has published."""

from datetime import datetime, timezone
from typing import Literal

from backend.blocks._person import PersonUse
from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)

from ._api import (
    MAX_SCAN_PAGES,
    MEDIA_PAGE_SIZE,
    InstagramClient,
    InstagramMedia,
    Listing,
)
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    InstagramCredentials,
    InstagramCredentialsInput,
    instagram_account_field,
    instagram_credentials_field,
)

# The most one run looks through.
MAX_MEDIA = MEDIA_PAGE_SIZE * MAX_SCAN_PAGES

MediaKind = Literal["all", "posts", "reels"]

_TEST_MEDIA = InstagramMedia(
    id="17895695668004550",
    caption="Comment LEADS and we'll send you the guide",
    media_type="VIDEO",
    media_product_type="REELS",
    permalink="https://www.instagram.com/reel/Cexample/",
    timestamp=datetime(2026, 12, 20, 9, 30, tzinfo=timezone.utc),
    comments_count=42,
    like_count=310,
)


class InstagramListMediaBlock(Block):
    """List an account's recent posts and reels."""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: InstagramCredentialsInput = instagram_credentials_field()
        kind: MediaKind = SchemaField(
            description="posts: photos, videos and carousels in the feed; reels: "
            "reels only; all: both",
            default="all",
        )
        limit: int = SchemaField(
            description="Most posts and reels to return", default=25, ge=1, le=500
        )
        account: str = instagram_account_field()

    class Output(BlockSchemaOutput):
        media: list[InstagramMedia] = SchemaField(
            description="The account's posts and reels, newest first"
        )
        media_id: str = SchemaField(
            description="The ID of each one in turn, for Get Instagram Comments"
        )
        has_more: bool = SchemaField(
            description="True when there may be older ones. Raise limit, up to 500; "
            f"anything older than the {MAX_MEDIA:,} newest can't be reached"
        )

    def __init__(self):
        super().__init__(
            id="098e47b6-b473-46f6-8c1f-1cc4ea3c278c",
            description=(
                "List the recent posts and reels of your Instagram business or "
                "creator account, with each one's ID, caption, link, time and "
                "comment count."
            ),
            categories={BlockCategory.SOCIAL},
            input_schema=InstagramListMediaBlock.Input,
            output_schema=InstagramListMediaBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "kind": "reels"},
            test_output=[
                ("media", [_TEST_MEDIA]),
                ("media_id", _TEST_MEDIA.id),
                ("has_more", False),
            ],
            test_mock={
                "list_media": lambda credentials, data: Listing(
                    records=[_TEST_MEDIA], has_more=False
                )
            },
            effect=BlockEffect.READ,
            display_name="List Instagram Posts and Reels",
        )

    @staticmethod
    async def list_media(
        credentials: InstagramCredentials, data: Input
    ) -> Listing[InstagramMedia]:
        return await InstagramClient(credentials).list_media(
            data.account, data.limit, lambda media: _is_kind(media, data.kind)
        )

    async def run(
        self, input_data: Input, *, credentials: InstagramCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.list_media(credentials, input_data)
        yield "media", found.records
        for media in found.records:
            yield "media_id", media.id
        yield "has_more", found.has_more


def _is_kind(media: InstagramMedia, kind: MediaKind) -> bool:
    if kind == "all":
        return True
    return (media.media_product_type == "REELS") == (kind == "reels")
