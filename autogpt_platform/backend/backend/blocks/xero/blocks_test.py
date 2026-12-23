"""Every Xero block's own test inputs and mocks, run here because
`test_block.py` skips a block whose OAuth app is not configured, as in CI."""

import pytest

from backend.blocks._base import Block, BlockEffect
from backend.blocks.xero import bills, invoices, lookups, payments
from backend.util.test import execute_block_test

BLOCKS = [
    cls
    for module in (invoices, bills, lookups, payments)
    for cls in vars(module).values()
    if isinstance(cls, type)
    and issubclass(cls, Block)
    and cls.__module__ == module.__name__
]


def test_every_block_module_is_covered():
    assert len(BLOCKS) == 11


@pytest.mark.parametrize("block", BLOCKS, ids=lambda cls: cls.__name__)
async def test_block_runs_its_own_test(block: type[Block]):
    await execute_block_test(block())


def test_every_block_is_named_as_people_read_it():
    assert sorted(cls().display_name for cls in BLOCKS) == [
        "Create Xero Invoice",
        "Find Xero Accounts",
        "Find Xero Bills",
        "Find Xero Contacts",
        "Find Xero Invoices",
        "Find Xero Payments",
        "Find Xero Products and Services",
        "Find Xero Tax Rates",
        "Get Xero Bill",
        "Get Xero Invoice",
        "Send Xero Invoice",
    ]


def test_only_creating_and_sending_are_writes():
    writes = {
        "XeroCreateInvoiceBlock": BlockEffect.EXTERNAL_JUDGED,
        "XeroSendInvoiceBlock": BlockEffect.EXTERNAL,
    }
    assert {cls.__name__: cls().effect for cls in BLOCKS} == {
        cls.__name__: writes.get(cls.__name__, BlockEffect.READ) for cls in BLOCKS
    }


def test_every_block_id_is_unique():
    assert len({cls().id for cls in BLOCKS}) == len(BLOCKS)
