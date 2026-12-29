"""Every Deputy block's own test inputs and mocks, run here because
load_all_blocks() leaves the blocks out when DEPUTY_CLIENT_ID and
DEPUTY_CLIENT_SECRET are unset, as in CI, so test_block.py never reaches them."""

import os

import pytest

from backend.blocks._base import Block, BlockEffect
from backend.blocks._utils import is_block_auth_configured
from backend.blocks.deputy import (
    create_shift,
    employees,
    leave,
    locations,
    publish_shifts,
    shifts,
    timesheets,
)
from backend.util.test import execute_block_test

BLOCKS = [
    cls
    for module in (
        create_shift,
        employees,
        leave,
        locations,
        publish_shifts,
        shifts,
        timesheets,
    )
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
        "Create Deputy Shift",
        "List Deputy Employees",
        "List Deputy Leave Requests",
        "List Deputy Locations",
        "List Deputy Shifts",
        "List Deputy Timesheets",
        "Publish Deputy Shifts",
    ]


def test_publishing_reaches_staff_and_creating_only_adds_a_draft():
    effects = {
        "DeputyCreateShiftBlock": BlockEffect.EXTERNAL_JUDGED,
        "DeputyPublishShiftsBlock": BlockEffect.EXTERNAL,
    }
    assert {cls.__name__: cls().effect for cls in BLOCKS} == {
        cls.__name__: effects.get(cls.__name__, BlockEffect.READ) for cls in BLOCKS
    }


def test_block_ids_are_unique():
    assert len({cls().id for cls in BLOCKS}) == len(BLOCKS)


@pytest.mark.skipif(
    bool(os.getenv("DEPUTY_CLIENT_ID") and os.getenv("DEPUTY_CLIENT_SECRET")),
    reason="this deployment has a Deputy OAuth app",
)
@pytest.mark.parametrize("block", BLOCKS, ids=lambda cls: cls.__name__)
def test_without_an_oauth_app_the_block_is_left_out(block: type[Block]):
    assert not is_block_auth_configured(block)
