"""What every Outlook block declares: its connection, effect and name."""

import pytest

from backend.blocks._base import Block, BlockEffect
from backend.blocks._utils import is_block_auth_configured
from backend.blocks.outlook import (
    answer_mail,
    change_calendar,
    create_event,
    forward_mail,
    free_times,
    organize_mail,
    read_calendar,
    read_mail,
    write_mail,
)
from backend.blocks.outlook._auth import TEST_CREDENTIALS
from backend.copilot.tools.credential_gaps import find_credential_gap
from backend.copilot.tools.utils import find_matching_credential

MAIL = (answer_mail, forward_mail, organize_mail, read_mail, write_mail)
CALENDAR = (change_calendar, create_event, free_times, read_calendar)


def blocks_in(*modules) -> list[type[Block]]:
    return [
        cls
        for module in modules
        for cls in vars(module).values()
        if isinstance(cls, type)
        and issubclass(cls, Block)
        and cls.__module__ == module.__name__
    ]


BLOCKS = blocks_in(*MAIL, *CALENDAR)


def credentials_info(block: type[Block]):
    return block().input_schema.get_credentials_fields_info()["credentials"]


def test_each_block_declares_what_running_it_does():
    assert {cls().display_name: cls().effect for cls in BLOCKS} == {
        # Reaches other people, and can't be taken back.
        "Send Outlook Email": BlockEffect.EXTERNAL,
        "Reply to Outlook Email": BlockEffect.EXTERNAL,
        "Forward Outlook Email": BlockEffect.EXTERNAL,
        "Create Outlook Event": BlockEffect.EXTERNAL,
        "Update Outlook Event": BlockEffect.EXTERNAL,
        "Cancel Outlook Event": BlockEffect.EXTERNAL,
        # Changes only the user's own mailbox, and is easily undone.
        "Create Outlook Draft": BlockEffect.EXTERNAL_JUDGED,
        "Draft Outlook Reply": BlockEffect.EXTERNAL_JUDGED,
        "Mark Outlook Email Read or Unread": BlockEffect.EXTERNAL_JUDGED,
        "Move Outlook Email": BlockEffect.EXTERNAL_JUDGED,
        "Find Outlook Emails": BlockEffect.READ,
        "Get Outlook Conversation": BlockEffect.READ,
        "List Outlook Folders": BlockEffect.READ,
        "Read Outlook Calendar Events": BlockEffect.READ,
        "Find Outlook Free Times": BlockEffect.READ,
    }


@pytest.mark.parametrize("block", BLOCKS, ids=lambda cls: cls.__name__)
def test_every_block_is_offered_wherever_microsoft_can_be_connected(block):
    assert is_block_auth_configured(block)


@pytest.mark.parametrize("block", BLOCKS, ids=lambda cls: cls.__name__)
def test_a_block_takes_the_shared_microsoft_connection(block):
    assert find_matching_credential([TEST_CREDENTIALS], credentials_info(block))


@pytest.mark.parametrize(
    "block, has, missing",
    [
        (cls, ["Calendars.ReadWrite"], ["Mail.ReadWrite", "Mail.Send"])
        for cls in blocks_in(*MAIL)
    ]
    + [
        (cls, ["Mail.ReadWrite", "Mail.Send"], ["Calendars.ReadWrite"])
        for cls in blocks_in(*CALENDAR)
    ],
)
def test_a_connection_short_of_a_permission_is_told_apart(block, has, missing):
    short = TEST_CREDENTIALS.model_copy(update={"scopes": has})
    gap = find_credential_gap([short], credentials_info(block))
    assert gap and (gap.kind, gap.missing_scopes) == ("missing_scopes", missing)
