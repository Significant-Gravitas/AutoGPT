import json

import pytest

from backend.blocks.json_blocks import JSONDecoderBlock

_RANGE = f"between {-(2**63)} and {2**64 - 1}"


async def _decode(json_str: str):
    block = JSONDecoderBlock()
    return [
        output async for output in block.run(JSONDecoderBlock.Input(json_str=json_str))
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("json_str", "location"),
    [
        ('{"order_id":123456789012345678901234}', "order_id"),
        ('{"ledger_seq":18446744073709551616}', "ledger_seq"),
        ('{"debt":-9223372036854775809}', "debt"),
        ('{"tx":{"value_wei":1234567890123456789012}}', "tx.value_wei"),
        ('{"items":[1,{"v":18446744073709551616}]}', "items[1].v"),
        ('[0,"x",99999999999999999999999]', "[2]"),
    ],
)
async def test_a_whole_number_past_64_bits_fails_instead_of_rounding(
    json_str: str, location: str
):
    with pytest.raises(ValueError) as refused:
        await _decode(json_str)

    message = str(refused.value)
    assert f"at {location} " in message
    assert _RANGE in message
    assert "quotes" in message


@pytest.mark.asyncio
async def test_a_bare_number_past_64_bits_fails_without_a_location():
    with pytest.raises(ValueError) as refused:
        await _decode("123456789012345678901234")

    message = str(refused.value)
    assert " at " not in message
    assert _RANGE in message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "json_str",
    [
        '{"max":18446744073709551615,"min":-9223372036854775808}',
        '{"id":"123456789012345678901234"}',
        '{"x":0.1234567890123456789012345}',
        '{"x":123456789012345678901234.5,"y":1e30}',
        '{"n":12345,"ok":true,"none":null}',
    ],
)
async def test_values_that_fit_decode_as_before(json_str: str):
    assert await _decode(json_str) == [("data", json.loads(json_str))]
