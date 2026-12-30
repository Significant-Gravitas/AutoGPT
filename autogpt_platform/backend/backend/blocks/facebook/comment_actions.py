"""Answer a comment in public, and hide one.

https://developers.facebook.com/docs/graph-api/reference/comment
"""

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

from ._api import ApiModel, PageClient, graph_id, open_page, outgoing_text
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    FacebookCredentials,
    FacebookCredentialsInput,
    facebook_credentials_field,
    facebook_page_field,
)
from ._errors import FacebookError, FacebookUnavailableError
from ._oauth import FacebookScope

_TEST_COMMENT_ID = "122100000000000001_455000000000001"


class _Created(ApiModel):
    id: str


class _Done(ApiModel):
    success: bool


class _Hideable(ApiModel):
    can_hide: bool = True


class FacebookReplyToCommentBlock(Block):
    """Post a public reply under a comment."""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: FacebookCredentialsInput = facebook_credentials_field(
            FacebookScope.MANAGE_COMMENTS
        )
        comment_id: str = SchemaField(
            description="ID of the comment, from Get New Facebook Comments",
            placeholder=_TEST_COMMENT_ID,
        )
        text: str = SchemaField(
            description="The reply, which everybody can read",
            placeholder="We do! We've sent you a message with the times.",
        )
        page: str = facebook_page_field()

    class Output(BlockSchemaOutput):
        reply_id: str = SchemaField(description="ID of the new reply")
        comment_id: str = SchemaField(description="ID of the comment it answers")

    def __init__(self):
        super().__init__(
            id="f31b19dd-8a97-4af4-8b15-6a87226a1943",
            description=(
                "Post a public reply, as your Facebook Page, under a comment on one "
                "of its posts. Everybody who sees the post can read it."
            ),
            categories={BlockCategory.SOCIAL},
            input_schema=FacebookReplyToCommentBlock.Input,
            output_schema=FacebookReplyToCommentBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "comment_id": _TEST_COMMENT_ID,
                "text": "We do! We've sent you a message with the times.",
            },
            test_output=[
                ("reply_id", "122100000000000001_455000000000002"),
                ("comment_id", _TEST_COMMENT_ID),
            ],
            test_mock={
                "reply": lambda credentials, data: "122100000000000001_455000000000002"
            },
            effect=BlockEffect.EXTERNAL,
            display_name="Reply to Facebook Comment",
        )

    @staticmethod
    async def reply(credentials: FacebookCredentials, data: Input) -> str:
        path = f"{graph_id(data.comment_id, 'comment_id')}/comments"
        body = {"message": outgoing_text(data.text)}
        page = await open_page(credentials.access_token, data.page)
        return (await page.post(_Created, path, body)).id

    async def run(
        self, input_data: Input, *, credentials: FacebookCredentials, **kwargs
    ) -> BlockOutput:
        yield "reply_id", await self.reply(credentials, input_data)
        yield "comment_id", input_data.comment_id


class FacebookHideCommentBlock(Block):
    """Hide a comment from the public, or show it again."""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: FacebookCredentialsInput = facebook_credentials_field(
            FacebookScope.MANAGE_COMMENTS
        )
        comment_id: str = SchemaField(
            description="ID of the comment, from Get New Facebook Comments",
            placeholder=_TEST_COMMENT_ID,
        )
        hide: bool = SchemaField(
            description="Turn off to show a hidden comment again", default=True
        )
        page: str = facebook_page_field()

    class Output(BlockSchemaOutput):
        comment_id: str = SchemaField(description="ID of the comment")
        hidden: bool = SchemaField(description="Whether it is hidden now")

    def __init__(self):
        super().__init__(
            id="c32e65a0-92a7-487a-a5cf-1e58334dcc00",
            description=(
                "Hide a comment on one of your Facebook Page's posts, or show it "
                "again. The person who wrote it is not told. It is not deleted."
            ),
            categories={BlockCategory.SOCIAL},
            input_schema=FacebookHideCommentBlock.Input,
            output_schema=FacebookHideCommentBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "comment_id": _TEST_COMMENT_ID,
            },
            test_output=[("comment_id", _TEST_COMMENT_ID), ("hidden", True)],
            test_mock={"set_hidden": lambda credentials, data: None},
            effect=BlockEffect.EXTERNAL,
            display_name="Hide Facebook Comment",
        )

    @staticmethod
    async def set_hidden(credentials: FacebookCredentials, data: Input) -> None:
        path = graph_id(data.comment_id, "comment_id")
        page = await open_page(credentials.access_token, data.page)
        try:
            answer = await page.post(_Done, path, {"is_hidden": data.hide})
        except FacebookError as error:
            if error.status_code == 403 and not await _can_hide(page, path):
                raise FacebookError(
                    "Facebook does not let your Page hide this comment. A Page can't "
                    "hide what it wrote itself.",
                    400,
                ) from None
            raise
        if not answer.success:
            done = "hide" if data.hide else "show"
            raise ValueError(f"Facebook did not {done} this comment.")

    async def run(
        self, input_data: Input, *, credentials: FacebookCredentials, **kwargs
    ) -> BlockOutput:
        await self.set_hidden(credentials, input_data)
        yield "comment_id", input_data.comment_id
        yield "hidden", input_data.hide


async def _can_hide(page: PageClient, comment_id: str) -> bool:
    """Meta refuses a comment that can't be hidden with the same error code as a
    missing permission. When it doesn't say, the permission is the better guess."""
    try:
        return (await page.get(_Hideable, comment_id, {"fields": "can_hide"})).can_hide
    except (FacebookError, FacebookUnavailableError):
        return True
