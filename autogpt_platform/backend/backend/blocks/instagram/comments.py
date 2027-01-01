"""Read the comments on an Instagram post or reel, and answer them in public."""

import re
import unicodedata
from datetime import datetime, timezone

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
    COMMENT_PAGE_SIZE,
    MAX_SCAN_PAGES,
    InstagramClient,
    InstagramComment,
    Listing,
)
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    InstagramCredentials,
    InstagramCredentialsInput,
    instagram_credentials_field,
)
from ._oauth import InstagramScope

# The most one run looks through.
MAX_COMMENTS = COMMENT_PAGE_SIZE * MAX_SCAN_PAGES

# Thai, Lao, Burmese, Khmer, Japanese and Chinese put no spaces between words, and
# Korean adds endings to them: a letter of theirs next to a keyword ends it.
_UNSPACED = (
    r"\u0e00-\u0eff\u1000-\u109f\u1100-\u11ff\u1780-\u17ff"
    r"\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\U00020000-\U0003ffff"
)
# \u0300 to \u036f are accents that have no letter of their own to join.
_SAME_WORD = rf"(?:(?![{_UNSPACED}])[\w\u0300-\u036f])"

_TEST_COMMENT = InstagramComment.model_validate(
    {
        "id": "17870913679156914",
        "text": "LEADS please!",
        "username": "jordan.example",
        "author_id": "1784140000000777",
        "timestamp": datetime(2026, 12, 20, 10, 5, tzinfo=timezone.utc),
        "like_count": 0,
    }
)


class InstagramGetMediaCommentsBlock(Block):
    """List the comments on a post or reel, or only those with a keyword."""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: InstagramCredentialsInput = instagram_credentials_field(
            InstagramScope.MANAGE_COMMENTS
        )
        media_id: str = SchemaField(
            description="ID of the post or reel, from List Instagram Posts and Reels",
            placeholder="17895695668004550",
        )
        keywords: list[str] = SchemaField(
            description="Only comments with at least one of these words or phrases, "
            "in capitals or not, e.g. LEADS. Empty returns every comment",
            default_factory=list,
        )
        posted_after: datetime | None = SchemaField(
            description="Only comments posted after this time, such as the last "
            "check; UTC unless it names a time zone",
            default=None,
        )
        include_own_comments: bool = SchemaField(
            description="Also return your account's own comments, such as a pinned "
            "'Comment LEADS below'",
            default=False,
            advanced=True,
        )
        limit: int = SchemaField(
            description="Most comments to return", default=50, ge=1, le=MAX_COMMENTS
        )

    class Output(BlockSchemaOutput):
        comments: list[InstagramComment] = SchemaField(
            description="Matching comments, newest first; replies under a comment "
            "are not included"
        )
        comment: InstagramComment = SchemaField(
            description="Each matching comment in turn"
        )
        comment_id: str = SchemaField(
            description="The ID of each one in turn, for Send Instagram Private Reply"
        )
        has_more: bool = SchemaField(
            description="True when older comments may match too. A higher limit gives "
            "these same comments again with the older ones, so don't act on them "
            f"twice. The {MAX_COMMENTS:,} newest can be reached"
        )

    def __init__(self):
        super().__init__(
            id="cd43dd5d-7f0f-4ced-9341-3d2b935049a3",
            description=(
                "Get the comments on one of your Instagram posts or reels, with who "
                "wrote each one and when. Can return only comments containing a "
                "keyword, such as LEADS or INBOX."
            ),
            categories={BlockCategory.SOCIAL},
            input_schema=InstagramGetMediaCommentsBlock.Input,
            output_schema=InstagramGetMediaCommentsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "media_id": "17895695668004550",
                "keywords": ["leads"],
            },
            test_output=[
                ("comments", [_TEST_COMMENT]),
                ("comment", _TEST_COMMENT),
                ("comment_id", _TEST_COMMENT.id),
                ("has_more", False),
            ],
            test_mock={
                "list_comments": lambda credentials, data: Listing(
                    records=[_TEST_COMMENT], has_more=False
                )
            },
            effect=BlockEffect.READ,
            display_name="Get Instagram Comments",
        )

    @staticmethod
    async def list_comments(
        credentials: InstagramCredentials, data: Input
    ) -> Listing[InstagramComment]:
        client = InstagramClient(credentials)
        matches = keyword_pattern(data.keywords)

        def keep(comment: InstagramComment) -> bool:
            if not data.include_own_comments and client.wrote(comment):
                return False
            return matches is None or bool(matches.search(folded(comment.text)))

        return await client.list_comments(
            data.media_id, data.limit, keep, _as_utc(data.posted_after)
        )

    async def run(
        self, input_data: Input, *, credentials: InstagramCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.list_comments(credentials, input_data)
        yield "comments", found.records
        for comment in found.records:
            yield "comment", comment
            yield "comment_id", comment.id
        yield "has_more", found.has_more


class InstagramReplyToCommentBlock(Block):
    """Post a public reply under a comment."""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: InstagramCredentialsInput = instagram_credentials_field(
            InstagramScope.MANAGE_COMMENTS
        )
        comment_id: str = SchemaField(
            description="ID of the comment, from Get Instagram Comments",
            placeholder="17870913679156914",
        )
        text: str = SchemaField(
            description="The reply, which everybody can read",
            placeholder="Sent! Check your DMs",
            min_length=1,
        )

    class Output(BlockSchemaOutput):
        reply_id: str = SchemaField(description="ID of the new reply")
        comment_id: str = SchemaField(description="ID of the comment it answers")

    def __init__(self):
        super().__init__(
            id="70425182-5c39-4bbd-a928-e7733bd4afd3",
            description=(
                "Post a public reply under a comment on one of your Instagram posts "
                "or reels, such as 'Sent! Check your DMs'. Hidden comments can't be "
                "replied to."
            ),
            categories={BlockCategory.SOCIAL},
            input_schema=InstagramReplyToCommentBlock.Input,
            output_schema=InstagramReplyToCommentBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "comment_id": _TEST_COMMENT.id,
                "text": "Sent! Check your DMs",
            },
            test_output=[
                ("reply_id", "17873440459141021"),
                ("comment_id", _TEST_COMMENT.id),
            ],
            test_mock={
                "reply": lambda credentials, comment_id, text: "17873440459141021"
            },
            effect=BlockEffect.EXTERNAL,
            display_name="Reply to Instagram Comment",
        )

    @staticmethod
    async def reply(
        credentials: InstagramCredentials, comment_id: str, text: str
    ) -> str:
        return await InstagramClient(credentials).reply_to_comment(comment_id, text)

    async def run(
        self, input_data: Input, *, credentials: InstagramCredentials, **kwargs
    ) -> BlockOutput:
        yield "reply_id", await self.reply(
            credentials, input_data.comment_id, input_data.text
        )
        yield "comment_id", input_data.comment_id


def keyword_pattern(keywords: list[str]) -> re.Pattern[str] | None:
    """Finds any keyword as a word of its own in `folded` text, so LEADS isn't
    found in "misleads"."""
    words = [word for keyword in keywords if (word := folded(keyword).strip())]
    if not words:
        return None
    alternatives = "|".join(map(re.escape, words))
    return re.compile(rf"(?<!{_SAME_WORD})(?:{alternatives})(?!{_SAME_WORD})")


def folded(text: str) -> str:
    """Text without case or styling: comments on Instagram often use
    letters such as 𝐋 or Ｌ, which are an L to whoever reads them."""
    return unicodedata.normalize("NFKC", text).casefold()


def _as_utc(moment: datetime | None) -> datetime | None:
    if moment is None or moment.tzinfo is not None:
        return moment
    return moment.replace(tzinfo=timezone.utc)
