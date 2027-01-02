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
        # The decimal makes the scan run, so it meets both bounds itself.
        '{"max":18446744073709551615,"min":-9223372036854775808,"x":0.5}',
        '{"id":"123456789012345678901234"}',
        '{"x":0.1234567890123456789012345}',
        '{"x":123456789012345678901234.5,"y":1e30}',
        '{"n":12345,"ok":true,"none":null}',
    ],
)
async def test_values_that_fit_decode_as_before(json_str: str):
    assert await _decode(json_str) == [("data", json.loads(json_str))]


@pytest.mark.asyncio
async def test_nesting_orjson_accepts_still_decodes_next_to_a_long_decimal():
    # 1,000 nested arrays sit past the stdlib parser's recursion limit but
    # inside orjson's, so the check must not need the stdlib parser.
    json_str = (
        '{"deep":' + "[" * 1000 + "0" + "]" * 1000 + ',"x":0.1234567890123456789}'
    )

    [(name, data)] = await _decode(json_str)

    assert name == "data"
    assert data["x"] == 0.1234567890123456789


@pytest.mark.asyncio
async def test_a_big_number_overwritten_by_a_later_duplicate_key_is_not_refused():
    json_str = '{"id":123456789012345678901234,"id":7,"x":0.5}'

    assert await _decode(json_str) == [("data", {"id": 7, "x": 0.5})]


@pytest.mark.asyncio
async def test_a_big_number_after_a_duplicate_key_is_still_refused():
    json_str = '{"id":7,"id":123456789012345678901234}'

    with pytest.raises(ValueError) as refused:
        await _decode(json_str)

    assert "at id " in str(refused.value)


@pytest.mark.asyncio
async def test_a_path_through_escaped_keys_and_nested_lists_is_reported():
    json_str = '{"a\\"b":[[0,{"c":[1,2,-99999999999999999999]}]],"x":1.5}'

    with pytest.raises(ValueError) as refused:
        await _decode(json_str)

    assert 'at ["a\\"b"][0][1].c[2] ' in str(refused.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "json_str",
    [
        '{"keep":[{},"x",0],"amount":0.1234567890123456789}',
        '{"keep":[[],{"a":{}},"x"],"amount":0.1234567890123456789}',
        '{"id":18446744073709551616,"id":1.5}',
        '{"a":{"id":18446744073709551616},"a":{"id":1.5}}',
        '{"\\u0069d":18446744073709551616,"id":1.5}',
    ],
)
async def test_valid_json_around_empty_containers_and_replaced_keys_decodes(
    json_str: str,
):
    assert await _decode(json_str) == [("data", json.loads(json_str))]


@pytest.mark.asyncio
async def test_a_big_number_in_a_kept_sibling_is_refused_after_a_replaced_one():
    json_str = '{"a":{"id":18446744073709551616},"a":{"n":[0,18446744073709551617]}}'

    with pytest.raises(ValueError) as refused:
        await _decode(json_str)

    assert "at a.n[1] " in str(refused.value)
