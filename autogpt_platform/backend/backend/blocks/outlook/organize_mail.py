"""Keep an Outlook mailbox in order: read status and folders."""

from backend.blocks._base import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.data.model import SchemaField

from ._api import GraphAPI, item_path, parse
from ._auth import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    MicrosoftCredentials,
    MicrosoftCredentialsInput,
    microsoft_credentials_field,
)
from ._errors import CHECK_OUTLOOK
from ._folders import MAX_FOLDERS, OutlookFolder, folder_id, list_folders
from ._messages import GraphMessage

_TEST_MESSAGE = GraphMessage(
    id="AAkALgAAAAAAHYQDEapmEc2byACqAC-EWg0A",
    is_read=True,
    parent_folder_id="AQMkAGFolder",
)
_TEST_FOLDER = OutlookFolder(
    id="AQMkAGFolder",
    name="Clients",
    path="Inbox/Clients",
    unread_count=2,
    total_count=40,
)


class OutlookMarkReadBlock(Block):
    """Mark an email as read or unread."""

    class Input(BlockSchemaInput):
        credentials: MicrosoftCredentialsInput = microsoft_credentials_field("mail")
        message_id: str = SchemaField(
            description="ID of the message, from Find Outlook Emails", min_length=1
        )
        read: bool = SchemaField(
            advanced=False,
            default=True,
            description="On marks it as read, off as unread",
        )

    class Output(BlockSchemaOutput):
        message_id: str = SchemaField(description="ID of the message")
        is_read: bool = SchemaField(description="Whether it is now marked as read")

    def __init__(self):
        super().__init__(
            id="d5dd937b-5870-4892-b616-8994c4fd86aa",
            description=(
                "Mark an Outlook email as read or unread. A workflow that looks for "
                "unread messages can use it to handle each one once."
            ),
            categories={BlockCategory.COMMUNICATION},
            input_schema=OutlookMarkReadBlock.Input,
            output_schema=OutlookMarkReadBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "message_id": _TEST_MESSAGE.id,
            },
            test_output=[("message_id", _TEST_MESSAGE.id), ("is_read", True)],
            test_mock={"mark": lambda credentials, message_id, read: _TEST_MESSAGE},
            effect=BlockEffect.EXTERNAL_JUDGED,
            display_name="Mark Outlook Email Read or Unread",
        )

    @staticmethod
    async def mark(
        credentials: MicrosoftCredentials, message_id: str, read: bool
    ) -> GraphMessage:
        reply = await GraphAPI(credentials, "mail").patch(
            item_path("me/messages", message_id), {"isRead": read}
        )
        return parse(GraphMessage, reply, unknown=CHECK_OUTLOOK)

    async def run(
        self, input_data: Input, *, credentials: MicrosoftCredentials, **kwargs
    ) -> BlockOutput:
        message = await self.mark(credentials, input_data.message_id, input_data.read)
        yield "message_id", message.id
        yield "is_read", message.is_read


class OutlookMoveEmailBlock(Block):
    """Move an email to another folder."""

    class Input(BlockSchemaInput):
        credentials: MicrosoftCredentialsInput = microsoft_credentials_field("mail")
        message_id: str = SchemaField(
            description="ID of the message, from Find Outlook Emails", min_length=1
        )
        folder: str = SchemaField(
            description=(
                "Folder to move it to, by name, path or ID, e.g. Archive, Deleted "
                "Items or Clients/Smith"
            ),
            min_length=1,
        )

    class Output(BlockSchemaOutput):
        message_id: str = SchemaField(
            description="ID of the message, which moving does not change"
        )
        folder_id: str = SchemaField(description="ID of the folder it is now in")

    def __init__(self):
        super().__init__(
            id="4663ba0d-05b2-4eac-9b82-1ed9f6ef52f0",
            description=(
                "Move an Outlook email to another folder, such as Archive or one of "
                "your own. The folder has to exist. Moving it to Deleted Items is "
                "the same as deleting it."
            ),
            categories={BlockCategory.COMMUNICATION},
            input_schema=OutlookMoveEmailBlock.Input,
            output_schema=OutlookMoveEmailBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "message_id": _TEST_MESSAGE.id,
                "folder": "Clients",
            },
            test_output=[
                ("message_id", _TEST_MESSAGE.id),
                ("folder_id", _TEST_MESSAGE.parent_folder_id),
            ],
            test_mock={"move": lambda credentials, message_id, folder: _TEST_MESSAGE},
            effect=BlockEffect.EXTERNAL_JUDGED,
            display_name="Move Outlook Email",
        )

    @staticmethod
    async def move(
        credentials: MicrosoftCredentials, message_id: str, folder: str
    ) -> GraphMessage:
        api = GraphAPI(credentials, "mail")
        message = item_path("me/messages", message_id)
        destination = await folder_id(api, folder)
        reply = await api.post(f"{message}/move", {"destinationId": destination})
        return parse(GraphMessage, reply, unknown=CHECK_OUTLOOK)

    async def run(
        self, input_data: Input, *, credentials: MicrosoftCredentials, **kwargs
    ) -> BlockOutput:
        message = await self.move(credentials, input_data.message_id, input_data.folder)
        yield "message_id", message.id
        yield "folder_id", message.parent_folder_id


class OutlookListFoldersBlock(Block):
    """List mail folders."""

    class Input(BlockSchemaInput):
        credentials: MicrosoftCredentialsInput = microsoft_credentials_field("mail")
        include_subfolders: bool = SchemaField(
            advanced=False,
            default=True,
            description="Include folders inside other folders",
        )

    class Output(BlockSchemaOutput):
        folders: list[OutlookFolder] = SchemaField(
            description="The folders, with their paths and message counts"
        )
        complete: bool = SchemaField(
            description=(
                f"False when the mailbox has more than {MAX_FOLDERS} folders and "
                "some were left out"
            )
        )

    def __init__(self):
        super().__init__(
            id="60dbd843-8bc1-4ce2-a743-715a3406ba06",
            description=(
                "List the folders in your Outlook mailbox, with how many messages "
                "and unread messages each one holds."
            ),
            categories={BlockCategory.COMMUNICATION},
            input_schema=OutlookListFoldersBlock.Input,
            output_schema=OutlookListFoldersBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT},
            test_output=[("folders", [_TEST_FOLDER]), ("complete", True)],
            test_mock={
                "read_folders": lambda credentials, include_subfolders: (
                    [_TEST_FOLDER],
                    True,
                )
            },
            effect=BlockEffect.READ,
            display_name="List Outlook Folders",
        )

    @staticmethod
    async def read_folders(
        credentials: MicrosoftCredentials, include_subfolders: bool
    ) -> tuple[list[OutlookFolder], bool]:
        return await list_folders(GraphAPI(credentials, "mail"), include_subfolders)

    async def run(
        self, input_data: Input, *, credentials: MicrosoftCredentials, **kwargs
    ) -> BlockOutput:
        folders, complete = await self.read_folders(
            credentials, input_data.include_subfolders
        )
        yield "folders", folders
        yield "complete", complete
