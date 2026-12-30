"""Read the comments on a Page's posts.

https://developers.facebook.com/documentation/pages-api/comments-mentions
"""

from collections.abc import AsyncIterator
from datetime import datetime

from pydantic import Field

from backend.blocks._person import PersonUse
from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    SchemaField,
)

from ._api import (
    MAX_LIST_PAGES,
    PAGE_SIZE,
    ApiModel,
    Listing,
    PageClient,
    graph_id,
    open_page,
)
from ._checkpoint import Batch, NewItem, next_batch, read_checkpoint
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    FacebookCredentials,
    FacebookCredentialsInput,
    NewItemsInput,
    NewItemsOutput,
    facebook_credentials_field,
    handled_ids_field,
)
from ._oauth import FacebookScope
from ._scan import NewestFirst

POSTS_PER_REQUEST = 25
# How many comments come along with each post. Only a post with more new ones than
# that takes requests of its own.
COMMENTS_WITH_A_POST = 25

_COMMENT_FIELDS = "id,created_time,from,message,parent{id},can_reply_privately"
_POST_FIELDS = (
    "id,message,permalink_url,"
    "comments.filter(stream).order(reverse_chronological)"
    f".limit({COMMENTS_WITH_A_POST}){{{_COMMENT_FIELDS}}}"
)


class FacebookComment(ApiModel):
    id: str
    text: str = Field(default="", description="Empty for only a photo or sticker")
    created_at: datetime
    person_id: str = Field(
        default="",
        description="Empty when Facebook doesn't say who it was. To write to them, "
        "use Send Facebook Private Reply, which takes the comment's ID",
    )
    person_name: str = ""
    parent_id: str = Field(
        default="", description="The comment it answers, when it is a reply"
    )
    can_reply_privately: bool | None = Field(
        default=None, description="Whether Facebook allows a private reply to it"
    )
    post_id: str = ""
    post_text: str = ""
    post_url: str = ""


class _Person(ApiModel):
    id: str = ""
    name: str = ""


class _Parent(ApiModel):
    id: str


class _CommentRow(ApiModel):
    id: str
    created_time: datetime
    message: str | None = None
    author: _Person | None = Field(default=None, alias="from")
    parent: _Parent | None = None
    can_reply_privately: bool | None = None

    @property
    def at(self) -> int:
        return int(self.created_time.timestamp())


class _PostRow(ApiModel):
    id: str
    message: str | None = None
    permalink_url: str | None = None
    comments: Listing[_CommentRow] | None = None

    def new_item(self, row: _CommentRow) -> NewItem[FacebookComment]:
        author = row.author or _Person()
        return NewItem(
            id=row.id,
            at=row.at,
            covers={row.id: row.at},
            record=FacebookComment(
                id=row.id,
                text=row.message or "",
                created_at=row.created_time,
                person_id=author.id,
                person_name=author.name,
                parent_id=row.parent.id if row.parent else "",
                can_reply_privately=row.can_reply_privately,
                post_id=self.id,
                post_text=self.message or "",
                post_url=self.permalink_url or "",
            ),
        )


_TEST_COMMENT = FacebookComment(
    id="122100000000000001_455000000000001",
    text="Do you deliver on Sundays?",
    created_at=datetime.fromisoformat("2026-12-20T10:05:00+00:00"),
    person_id="7700000000000001",
    person_name="Jordan Example",
    can_reply_privately=True,
    post_id="101000000000001_122100000000000001",
    post_text="Spring bouquets are here",
    post_url="https://www.facebook.com/example/posts/122100000000000001",
)


class FacebookGetNewCommentsBlock(Block):
    """The comments people wrote since the last check."""

    person_use = PersonUse.CANT_TELL

    class Input(NewItemsInput):
        credentials: FacebookCredentialsInput = facebook_credentials_field(
            FacebookScope.READ_COMMENTS
        )
        post_id: str = SchemaField(
            description="ID of one post, such as an ad's. Empty covers the Page's "
            "newest posts",
            default="",
            advanced=False,
        )
        posts_to_check: int = SchemaField(
            description="How many of the Page's newest posts to look at. A new "
            "comment on an older post is not found",
            default=50,
            ge=1,
            le=500,
        )
        handled_ids: list[str] = handled_ids_field("comment_id")

    class Output(NewItemsOutput):
        comments: list[FacebookComment] = SchemaField(
            description="New comments and replies, oldest first, without your Page's "
            "own"
        )
        comment: FacebookComment = SchemaField(description="Each comment in turn")
        comment_id: str = SchemaField(
            description="The ID of each one in turn, to reply to it or hide it"
        )

    def __init__(self):
        super().__init__(
            id="1f9112c3-96fd-462d-9e7e-3dff20b68d70",
            description=(
                "Get the comments people wrote on your Facebook Page's posts since "
                "the last check, with who wrote each one and on which post."
            ),
            categories={BlockCategory.SOCIAL},
            input_schema=FacebookGetNewCommentsBlock.Input,
            output_schema=FacebookGetNewCommentsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "posts_to_check": 25},
            test_output=[
                ("comments", [_TEST_COMMENT]),
                ("comment", _TEST_COMMENT),
                ("comment_id", _TEST_COMMENT.id),
                ("checkpoint", "checkpoint-1"),
                ("has_more", False),
            ],
            test_mock={
                "get_comments": lambda credentials, data: Batch(
                    records=[_TEST_COMMENT], checkpoint="checkpoint-1", has_more=False
                )
            },
            effect=BlockEffect.READ,
            display_name="Get New Facebook Comments",
        )

    @staticmethod
    async def get_comments(
        credentials: FacebookCredentials, data: Input
    ) -> Batch[FacebookComment]:
        post_id = graph_id(data.post_id, "post_id") if data.post_id.strip() else ""
        page = await open_page(credentials.access_token, data.page)
        checkpoint = read_checkpoint(
            data.checkpoint,
            f"comments:{page.id}:{post_id or 'all'}",
            data.first_check_hours,
        )
        items: dict[str, NewItem[FacebookComment]] = {}
        async for post in _posts(page, post_id, data.posts_to_check):
            async for row in _comments(page, post, checkpoint.since):
                ours = row.author is not None and row.author.id == page.id
                if not ours and checkpoint.is_new(row.id, row.at):
                    items[row.id] = post.new_item(row)
        return next_batch(checkpoint, [*items.values()], data.handled_ids, data.limit)

    async def run(
        self, input_data: Input, *, credentials: FacebookCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.get_comments(credentials, input_data)
        yield "comments", found.records
        for comment in found.records:
            yield "comment", comment
            yield "comment_id", comment.id
        yield "checkpoint", found.checkpoint
        yield "has_more", found.has_more


async def _posts(page: PageClient, post_id: str, count: int) -> AsyncIterator[_PostRow]:
    if post_id:
        yield await page.get(_PostRow, post_id, {"fields": _POST_FIELDS})
        return
    after = None
    for _ in range(MAX_LIST_PAGES):
        params = {"fields": _POST_FIELDS, "limit": str(min(count, POSTS_PER_REQUEST))}
        listing = await page.get(
            Listing[_PostRow],
            f"{page.id}/published_posts",
            {**params, "after": after} if after else params,
        )
        for post in listing.data:
            yield post
        # A page can hold fewer than it was asked for, or none, and not be the last.
        count -= len(listing.data)
        after = listing.next_cursor
        if after is None or count <= 0:
            return
    raise ValueError(
        "Facebook lists this Page's posts in more pieces than one check can read, so "
        "nothing was returned. Try again, or lower `posts_to_check`."
    )


async def _comments(
    page: PageClient, post: _PostRow, since: int
) -> AsyncIterator[_CommentRow]:
    """The post's comments and the replies to them, at least down to `since`."""
    shown = post.comments
    if shown is None:
        return
    order = NewestFirst(since)
    for row in shown.data:
        yield row
    after = shown.next_cursor
    if after is None or order.is_past([row.at for row in shown.data]):
        return
    params = {
        "fields": _COMMENT_FIELDS,
        "filter": "stream",
        "order": "reverse_chronological",
        "limit": str(PAGE_SIZE),
    }
    async for listing in page.pages(
        _CommentRow, f"{post.id}/comments", params, after=after
    ):
        for row in listing.data:
            yield row
        if order.is_past([row.at for row in listing.data]):
            return
