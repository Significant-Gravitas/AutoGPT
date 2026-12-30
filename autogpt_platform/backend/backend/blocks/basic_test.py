"""Behaviour tests for StoreValueBlock."""

from __future__ import annotations

from typing import Any

import pytest

from backend.blocks.basic import StoreValueBlock


async def _run(data: Any, trigger: Any = "trigger") -> Any:
    block = StoreValueBlock()
    outputs = [
        value
        async for name, value in block.run(
            StoreValueBlock.Input(input=trigger, data=data)
        )
        if name == "output"
    ]
    assert len(outputs) == 1
    return outputs[0]


@pytest.mark.parametrize("data", [0, False, "", [], {}])
async def test_falsy_stored_data_is_returned_as_stored(data: Any):
    # The trigger input is only used when `data` is None, so an explicitly
    # stored falsy value must not be replaced by the trigger.
    output = await _run(data)

    assert type(output) is type(data)
    assert output == data


async def test_trigger_input_is_used_when_data_is_none():
    assert await _run(None) == "trigger"


@pytest.mark.parametrize("data", ["Existing Data", 5, True])
async def test_truthy_stored_data_is_returned_as_stored(data: Any):
    assert await _run(data) == data
