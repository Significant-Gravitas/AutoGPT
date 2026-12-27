"""Every Clover block's own test inputs and mocks, run here because
load_all_blocks() leaves the blocks out when CLOVER_CLIENT_ID and
CLOVER_CLIENT_SECRET are unset, as in CI, so test_block.py never reaches them."""

import os

import pytest

from backend.blocks._base import Block, BlockEffect
from backend.blocks._person import PersonUse
from backend.blocks._utils import is_block_auth_configured
from backend.blocks.clover import business, customers, items, orders, sales
from backend.util.test import execute_block_test

BLOCKS = [
    cls
    for module in (business, customers, items, orders, sales)
    for cls in vars(module).values()
    if isinstance(cls, type)
    and issubclass(cls, Block)
    and cls.__module__ == module.__name__
]


@pytest.mark.parametrize("block", BLOCKS, ids=lambda cls: cls.__name__)
async def test_block_runs_its_own_test(block: type[Block]):
    await execute_block_test(block())


def test_every_block_is_named_as_people_read_it():
    assert sorted(cls().display_name for cls in BLOCKS) == [
        "Clover Sales Summary",
        "Create Clover Customer",
        "Find Clover Customers",
        "Find Clover Items",
        "Find Clover Orders",
        "Get Clover Business",
        "Set Clover Item Stock",
    ]


def test_only_adding_a_customer_and_setting_stock_change_anything():
    changes = {
        "CloverCreateCustomerBlock": BlockEffect.EXTERNAL_JUDGED,
        "CloverSetItemStockBlock": BlockEffect.EXTERNAL_JUDGED,
    }
    assert {cls.__name__: cls().effect for cls in BLOCKS} == {
        cls.__name__: changes.get(cls.__name__, BlockEffect.READ) for cls in BLOCKS
    }


def test_a_teams_expert_can_use_every_block():
    assert {cls.person_use for cls in BLOCKS} == {PersonUse.CANT_TELL}


def test_block_ids_are_unique():
    assert len({cls().id for cls in BLOCKS}) == len(BLOCKS)


@pytest.mark.skipif(
    bool(os.getenv("CLOVER_CLIENT_ID") and os.getenv("CLOVER_CLIENT_SECRET")),
    reason="this deployment has a Clover OAuth app",
)
@pytest.mark.parametrize("block", BLOCKS, ids=lambda cls: cls.__name__)
def test_without_an_oauth_app_the_block_is_left_out(block: type[Block]):
    assert not is_block_auth_configured(block)
