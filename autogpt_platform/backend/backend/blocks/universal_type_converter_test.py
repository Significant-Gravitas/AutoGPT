from typing import Any

import pytest

from backend.blocks.basic import TypeOptions, UniversalTypeConverterBlock


@pytest.fixture(scope="session", autouse=True)
def graph_cleanup():
    """These pure block tests do not create persisted graphs or need services."""
    yield


async def _run(value: Any) -> dict[str, Any]:
    block = UniversalTypeConverterBlock()
    return dict(
        [
            output
            async for output in block.run(
                UniversalTypeConverterBlock.Input(value=value, type=TypeOptions.NUMBER)
            )
        ]
    )


@pytest.mark.parametrize("value", ["abc", "12x", ""])
async def test_a_malformed_number_fires_the_error_pin(value: str):
    outputs = await _run(value)

    assert "value" not in outputs
    assert "Failed to convert value" in outputs["error"]


@pytest.mark.parametrize(("value", "expected"), [("5.5", 5.5), ("1e3", 1000.0)])
async def test_a_valid_number_still_converts(value: str, expected: float):
    assert await _run(value) == {"value": expected}
