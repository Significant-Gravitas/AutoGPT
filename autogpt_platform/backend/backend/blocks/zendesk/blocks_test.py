"""Each Zendesk block's own test, whatever the deployment's OAuth settings.

load_all_blocks() leaves the Zendesk blocks out when ZENDESK_CLIENT_ID and
ZENDESK_CLIENT_SECRET are unset, as they are in CI, so test_block.py never
reaches them there. This runs their test_input, test_mock and test_output the
same way test_block.py does.
"""

import os

import pytest

from backend.blocks._utils import is_block_auth_configured
from backend.blocks.zendesk.comments import (
    ZendeskAddInternalNoteBlock,
    ZendeskReplyToTicketBlock,
)
from backend.blocks.zendesk.tickets import (
    ZendeskCreateTicketBlock,
    ZendeskGetTicketBlock,
    ZendeskListViewTicketsBlock,
    ZendeskSearchTicketsBlock,
    ZendeskUpdateTicketBlock,
)
from backend.blocks.zendesk.users import ZendeskGetUserBlock
from backend.util.test import execute_block_test

ZENDESK_BLOCKS = [
    ZendeskSearchTicketsBlock,
    ZendeskListViewTicketsBlock,
    ZendeskGetTicketBlock,
    ZendeskCreateTicketBlock,
    ZendeskUpdateTicketBlock,
    ZendeskReplyToTicketBlock,
    ZendeskAddInternalNoteBlock,
    ZendeskGetUserBlock,
]


@pytest.mark.parametrize("block", ZENDESK_BLOCKS, ids=lambda b: b.__name__)
async def test_the_blocks_own_test_passes(block):
    await execute_block_test(block())


@pytest.mark.skipif(
    bool(os.getenv("ZENDESK_CLIENT_ID") and os.getenv("ZENDESK_CLIENT_SECRET")),
    reason="this deployment has a Zendesk OAuth client",
)
@pytest.mark.parametrize("block", ZENDESK_BLOCKS, ids=lambda b: b.__name__)
def test_without_an_oauth_client_the_block_is_left_out(block):
    assert not is_block_auth_configured(block)
