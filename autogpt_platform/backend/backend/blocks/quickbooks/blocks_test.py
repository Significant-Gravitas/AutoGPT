"""Every QuickBooks block's own test inputs and mocks, run here because
`test_block.py` skips a block whose OAuth app is not configured, as in CI."""

import pytest

from backend.blocks._base import Block, BlockEffect
from backend.blocks.quickbooks import bills, invoices, lookups, payments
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
    assert len(BLOCKS) == 10


@pytest.mark.parametrize("block", BLOCKS, ids=lambda cls: cls.__name__)
async def test_block_runs_its_own_test(block: type[Block]):
    await execute_block_test(block())


def test_only_creating_and_sending_are_writes():
    writes = {
        "QuickBooksCreateInvoiceBlock": BlockEffect.EXTERNAL_JUDGED,
        "QuickBooksSendInvoiceBlock": BlockEffect.EXTERNAL,
    }
    assert {cls.__name__: cls().effect for cls in BLOCKS} == {
        cls.__name__: writes.get(cls.__name__, BlockEffect.READ) for cls in BLOCKS
    }


def test_only_sending_is_irreversible():
    assert {cls.__name__ for cls in BLOCKS if cls().is_irreversible_action} == {
        "QuickBooksSendInvoiceBlock"
    }
