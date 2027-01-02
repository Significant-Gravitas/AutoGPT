"""Blocks that read Famulor assistants."""

from backend.sdk import (
    APIKeyCredentials,
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    CredentialsMetaInput,
    SchemaField,
)

from ._api import FamulorClient
from ._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT, famulor
from ._testdata import TEST_ASSISTANT
from ._types import FamulorAssistant


class FamulorListAssistantsBlock(Block):
    """List the voice assistants in the Famulor workspace behind the API key."""

    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = famulor.credentials_field(
            description="Famulor workspace API key (fam_...)."
        )
        limit: int = SchemaField(
            description="Maximum number of assistants to return (1-200).",
            default=50,
            ge=1,
            le=200,
            advanced=True,
        )
        offset: int = SchemaField(
            description="Number of assistants to skip, for paging.",
            default=0,
            ge=0,
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        assistants: list[FamulorAssistant] = SchemaField(
            description="Assistants on this page"
        )
        assistant: FamulorAssistant = SchemaField(
            description="Each assistant, one at a time"
        )
        total: int = SchemaField(description="Total number of assistants")
        error: str = SchemaField(description="Error message if the request failed")

    def __init__(self):
        super().__init__(
            id="7577bdf7-e2f8-4e4a-9080-2f5d91d52574",
            description=(
                "Lists the AI voice assistants in your Famulor workspace, "
                "so a workflow can pick one to start calls with"
            ),
            categories={BlockCategory.COMMUNICATION},
            input_schema=FamulorListAssistantsBlock.Input,
            output_schema=FamulorListAssistantsBlock.Output,
            test_input={"credentials": TEST_CREDENTIALS_INPUT},
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("assistants", [TEST_ASSISTANT]),
                ("assistant", TEST_ASSISTANT),
                ("total", 1),
            ],
            test_mock={
                "list_assistants": lambda *args, **kwargs: ([TEST_ASSISTANT], 1)
            },
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def list_assistants(
        credentials: APIKeyCredentials, limit: int, offset: int
    ) -> tuple[list[FamulorAssistant], int]:
        return await FamulorClient(credentials).list_assistants(
            limit=limit, offset=offset
        )

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        assistants, total = await self.list_assistants(
            credentials, input_data.limit, input_data.offset
        )
        yield "assistants", assistants
        for assistant in assistants:
            yield "assistant", assistant
        yield "total", total
