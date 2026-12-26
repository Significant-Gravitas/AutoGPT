"""Every Jobber block's own test inputs and mocks, run here because
load_all_blocks() leaves the blocks out when JOBBER_CLIENT_ID and
JOBBER_CLIENT_SECRET are unset, as in CI, so test_block.py never reaches them."""

import os

import pytest

from backend.blocks._base import Block, BlockEffect
from backend.blocks._utils import is_block_auth_configured
from backend.blocks.jobber import clients, work
from backend.util.test import execute_block_test

BLOCKS = [
    cls
    for module in (clients, work)
    for cls in vars(module).values()
    if isinstance(cls, type)
    and issubclass(cls, Block)
    and cls.__module__ == module.__name__
]


def test_every_block_module_is_covered():
    assert len(BLOCKS) == 7


@pytest.mark.parametrize("block", BLOCKS, ids=lambda cls: cls.__name__)
async def test_block_runs_its_own_test(block: type[Block]):
    await execute_block_test(block())


def test_every_block_is_named_as_people_read_it():
    assert sorted(cls().display_name for cls in BLOCKS) == [
        "Add Jobber Property",
        "Create Jobber Client",
        "Create Jobber Request",
        "Find Jobber Clients",
        "List Jobber Client Invoices",
        "List Jobber Client Jobs",
        "List Jobber Client Properties",
    ]


def test_only_adding_records_writes():
    writes = {
        "JobberCreateClientBlock",
        "JobberCreatePropertyBlock",
        "JobberCreateRequestBlock",
    }
    assert {cls.__name__: cls().effect for cls in BLOCKS} == {
        cls.__name__: (
            BlockEffect.EXTERNAL_JUDGED if cls.__name__ in writes else BlockEffect.READ
        )
        for cls in BLOCKS
    }


def test_block_ids_are_unique():
    assert len({cls().id for cls in BLOCKS}) == len(BLOCKS)


@pytest.mark.skipif(
    bool(os.getenv("JOBBER_CLIENT_ID") and os.getenv("JOBBER_CLIENT_SECRET")),
    reason="this deployment has a Jobber OAuth app",
)
@pytest.mark.parametrize("block", BLOCKS, ids=lambda cls: cls.__name__)
def test_without_an_oauth_app_the_block_is_left_out(block: type[Block]):
    assert not is_block_auth_configured(block)
