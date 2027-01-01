"""What holds for every CallRail block."""

import pytest

from backend.blocks._base import Block, BlockEffect
from backend.blocks.callrail import (
    call_summary,
    call_updates,
    calls,
    companies,
    forms,
)
from backend.util.test import execute_block_test

BLOCKS = [
    cls
    for module in (call_summary, call_updates, calls, companies, forms)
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
        "CallRail Call Summary",
        "Find CallRail Calls",
        "Find CallRail Companies",
        "Find CallRail Form Submissions",
        "Find CallRail Trackers",
        "Get CallRail Call",
        "Mark CallRail Call as Spam",
        "Update CallRail Call",
    ]


def test_spam_reaches_the_caller_and_an_update_only_changes_records():
    effects = {
        "CallRailUpdateCallBlock": BlockEffect.EXTERNAL_JUDGED,
        "CallRailMarkCallAsSpamBlock": BlockEffect.EXTERNAL,
    }
    assert {cls.__name__: cls().effect for cls in BLOCKS} == {
        cls.__name__: effects.get(cls.__name__, BlockEffect.READ) for cls in BLOCKS
    }


def test_what_a_block_is_for_is_not_hidden_among_the_advanced_inputs():
    shown = {
        "CallRailUpdateCallBlock": {"note", "tags", "lead_status", "value"},
        "CallRailFindCallsBlock": {"period", "answer_status"},
    }
    for cls in BLOCKS:
        fields = cls().input_schema.jsonschema()["properties"]
        for name in shown.get(cls.__name__, ()):
            assert fields[name]["advanced"] is False, (cls.__name__, name)
