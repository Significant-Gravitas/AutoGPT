from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)

from ._api import AsanaClient, AsanaComment
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    AsanaCredentials,
    AsanaCredentialsInput,
    asana,
)
from ._oauth import AsanaScope

_TEST_COMMENT = AsanaComment(
    gid="1205000000000300",
    text="The venue sent the Friday rate.",
    created_at="2026-11-28T16:00:00.000Z",
)


class AsanaAddCommentBlock(Block):
    """Comment on an Asana task."""

    class Input(BlockSchemaInput):
        credentials: AsanaCredentialsInput = asana.credentials_field(
            description="Your Asana connection",
            required_scopes={AsanaScope.STORIES_WRITE},
        )
        task_id: str = SchemaField(description="The task to comment on")
        text: str = SchemaField(description="The comment, as plain text")

    class Output(BlockSchemaOutput):
        comment_id: str = SchemaField(description="The new comment's ID")
        comment: AsanaComment = SchemaField(description="The comment")

    def __init__(self):
        super().__init__(
            id="b89edc03-a0b3-4b2b-9057-c7c6e1e67bd9",
            description=(
                "Add a comment to an Asana task. The task's followers are notified."
            ),
            categories={BlockCategory.PRODUCTIVITY},
            input_schema=AsanaAddCommentBlock.Input,
            output_schema=AsanaAddCommentBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "task_id": "1205000000000001",
                "text": _TEST_COMMENT.text,
            },
            test_output=[
                ("comment_id", _TEST_COMMENT.gid),
                ("comment", _TEST_COMMENT),
            ],
            test_mock={"comment": lambda credentials, task_id, text: _TEST_COMMENT},
            effect=BlockEffect.EXTERNAL_JUDGED,
        )

    @staticmethod
    async def comment(
        credentials: AsanaCredentials, task_id: str, text: str
    ) -> AsanaComment:
        return await AsanaClient(credentials).add_comment(task_id, text)

    async def run(
        self, input_data: Input, *, credentials: AsanaCredentials, **kwargs
    ) -> BlockOutput:
        if not input_data.text.strip():
            raise ValueError("The comment is empty.")
        comment = await self.comment(credentials, input_data.task_id, input_data.text)
        yield "comment_id", comment.gid
        yield "comment", comment
