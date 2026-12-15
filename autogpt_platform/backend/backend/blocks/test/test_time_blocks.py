from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from backend.blocks.time_blocks import (
    MAX_REPEATED_MESSAGE_BYTES,
    CountdownTimerBlock,
    DateStrftimeFormat,
    GetCurrentDateAndTimeBlock,
    GetCurrentDateBlock,
    GetCurrentTimeBlock,
    TimeStrftimeFormat,
)
from backend.data.execution import ExecutionContext
from backend.util.exceptions import BlockInputError


async def _collect_single_output(output_stream):
    results = [output async for output in output_stream]

    assert len(results) == 1
    return results[0]


def _assert_time_close_to_now(value: str, timezone: str, max_delta_seconds: int = 60):
    now = datetime.now(tz=ZoneInfo(timezone))
    parsed_time = datetime.strptime(value, "%H:%M:%S").time()
    parsed_datetime = datetime.combine(now.date(), parsed_time, tzinfo=now.tzinfo)
    candidates = (
        parsed_datetime - timedelta(days=1),
        parsed_datetime,
        parsed_datetime + timedelta(days=1),
    )

    assert min(abs(now - candidate) for candidate in candidates) <= timedelta(
        seconds=max_delta_seconds
    )


# Issue #12648: direct-block-execute paths used to crash GetCurrentDateBlock
# because execution_context wasn't plumbed through. The fix is at the API
# boundary (a real ExecutionContext is constructed there), and Block.execute()
# now requires execution_context explicitly. These tests cover the block's
# behavior across the contexts it can actually receive.


@pytest.mark.asyncio
async def test_get_current_date_falls_back_to_default_timezone_when_user_tz_unset():
    block = GetCurrentDateBlock()
    input_data = block.Input(trigger="Hello", offset="0")

    key, value = await _collect_single_output(
        block.run(input_data=input_data, execution_context=ExecutionContext())
    )

    assert key == "date"
    parsed = datetime.strptime(value, "%Y-%m-%d").date()
    assert abs((datetime.now(tz=ZoneInfo("UTC")).date() - parsed).days) <= 1


@pytest.mark.asyncio
async def test_get_current_date_uses_user_timezone_from_execution_context():
    block = GetCurrentDateBlock()
    input_data = block.Input(
        trigger="Hello",
        offset="0",
        format_type=DateStrftimeFormat(
            discriminator="strftime",
            format="%Y-%m-%d",
            timezone="UTC",
            use_user_timezone=True,
        ),
    )
    execution_context = ExecutionContext(user_timezone="America/New_York")

    before = datetime.now(tz=ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    key, value = await _collect_single_output(
        block.run(input_data=input_data, execution_context=execution_context)
    )
    after = datetime.now(tz=ZoneInfo("America/New_York")).strftime("%Y-%m-%d")

    assert key == "date"
    # Window allows for midnight rollover between capture points.
    assert value in {before, after}


@pytest.mark.asyncio
async def test_get_current_time_runs_with_minimal_execution_context():
    block = GetCurrentTimeBlock()
    input_data = block.Input(
        trigger="Hello",
        format_type=TimeStrftimeFormat(
            discriminator="strftime",
            format="%H:%M:%S",
            timezone="UTC",
        ),
    )

    key, value = await _collect_single_output(
        block.run(input_data=input_data, execution_context=ExecutionContext())
    )

    assert key == "time"
    _assert_time_close_to_now(value, "UTC")


@pytest.mark.asyncio
async def test_get_current_date_and_time_runs_with_minimal_execution_context():
    block = GetCurrentDateAndTimeBlock()
    input_data = block.Input(trigger="Hello")

    key, value = await _collect_single_output(
        block.run(input_data=input_data, execution_context=ExecutionContext())
    )

    assert key == "date_time"
    parsed = datetime.strptime(value, "%Y-%m-%d %H:%M:%S").replace(
        tzinfo=ZoneInfo("UTC")
    )
    assert abs(datetime.now(tz=ZoneInfo("UTC")) - parsed) <= timedelta(seconds=10)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message_length, repeat, allowed",
    [
        (4_000, 1000, True),
        (5_000, 1000, False),
        (5 * 1024 * 1024, 1, True),
        # The quotes JSON adds put these either side of the cap: 2 x 2_097_152
        # bytes is exactly it, and one character more is two bytes over.
        (2_097_150, 2, True),
        (2_097_151, 2, False),
    ],
)
async def test_a_repeated_countdown_message_is_bounded_in_total(
    message_length, repeat, allowed
):
    block = CountdownTimerBlock()
    input_data = block.input_schema(
        input_message="x" * message_length, seconds=0, repeat=repeat
    )
    outputs = block.run(input_data=input_data)
    if not allowed:
        with pytest.raises(BlockInputError, match="more than the limit"):
            await outputs.__anext__()
        return
    messages = [value async for _, value in outputs]
    assert len(messages) == repeat
    if repeat > 1:
        assert sum(len(m) for m in messages) <= MAX_REPEATED_MESSAGE_BYTES


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        pytest.param({"text": "x" * 5_000}, id="structured"),
        pytest.param("\u65e5" * 2_000, id="multibyte"),
    ],
)
async def test_a_repeated_message_is_measured_as_json_not_by_length(message):
    # Both messages are under the cap by character or item count and over it as
    # JSON, so a count that is not the JSON size lets them through.
    block = CountdownTimerBlock()
    input_data = block.input_schema(input_message=message, seconds=0, repeat=1_000)
    with pytest.raises(BlockInputError, match="more than the limit"):
        await block.run(input_data=input_data).__anext__()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "block_cls", [GetCurrentTimeBlock, GetCurrentDateBlock, GetCurrentDateAndTimeBlock]
)
@pytest.mark.parametrize("repeats, allowed", [(500, True), (501, False)])
async def test_a_custom_format_is_bounded_in_length(block_cls, repeats, allowed):
    block = block_cls()
    input_data = block.input_schema(
        trigger="Hello",
        format_type={"discriminator": "strftime", "format": "%d" * repeats},
    )
    run = _collect_single_output(
        block.run(input_data=input_data, execution_context=ExecutionContext())
    )
    if not allowed:
        with pytest.raises(BlockInputError, match="at most 1000"):
            await run
        return
    _, value = await run
    assert value
