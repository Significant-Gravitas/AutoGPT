from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from backend.blocks.basic import StoreValueBlock
from backend.blocks.time_blocks import (
    CountdownTimerBlock,
    GetCurrentDateAndTimeBlock,
    GetCurrentDateBlock,
    GetCurrentTimeBlock,
    _get_timezone,
)
from backend.data.execution import ExecutionContext
from backend.data.graph import GraphModel, Link, Node
from backend.data.model import USER_TIMEZONE_NOT_SET


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "offset", [9007199254740993, "12345678901234567890", 1000000, -3000000]
)
async def test_get_current_date_rejects_out_of_range_offset(offset):
    block = GetCurrentDateBlock()
    inputs = block.Input(trigger="test", offset=offset)
    with pytest.raises(ValueError, match="Days Offset is out of range"):
        async for _ in block.run(inputs, execution_context=ExecutionContext()):
            pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("offset", "expected"), [(7, "2026-11-24"), ("abc", "2026-12-01")]
)
async def test_get_current_date_applies_offset(offset, expected, mocker):
    mocker.patch("backend.blocks.time_blocks.datetime").now.return_value = datetime(
        2026, 12, 1, tzinfo=timezone.utc
    )
    block = GetCurrentDateBlock()
    inputs = block.Input(trigger="test", offset=offset)
    outputs = [
        output
        async for output in block.run(inputs, execution_context=ExecutionContext())
    ]
    assert outputs == [("date", expected)]


async def _run(block: CountdownTimerBlock, **input_kwargs):
    outputs = []
    async for name, value in block.run(block.input_schema(**input_kwargs)):
        outputs.append((name, value))
    return outputs


@pytest.mark.asyncio
async def test_countdown_timer_rejects_excessive_duration():
    block = CountdownTimerBlock()
    with pytest.raises(ValueError, match="exceeds max"):
        await _run(block, days=365, repeat=1)


@pytest.mark.asyncio
async def test_countdown_timer_rejects_cumulative_duration_over_cap():
    block = CountdownTimerBlock()
    with pytest.raises(ValueError, match="exceeds max"):
        await _run(block, days=1, repeat=10)


@pytest.mark.asyncio
async def test_countdown_timer_rejects_negative_duration():
    block = CountdownTimerBlock()
    with pytest.raises(ValueError, match="non-negative"):
        await _run(block, seconds="-1")


def test_countdown_timer_rejects_repeat_zero_at_schema():
    block = CountdownTimerBlock()
    with pytest.raises(ValidationError):
        block.input_schema(seconds=1, repeat=0)


def test_countdown_timer_rejects_repeat_over_max_at_schema():
    block = CountdownTimerBlock()
    with pytest.raises(ValidationError):
        block.input_schema(seconds=1, repeat=1001)


@pytest.mark.asyncio
async def test_countdown_timer_run_rejects_repeat_zero_defense_in_depth():
    block = CountdownTimerBlock()
    bypassed = block.input_schema.model_construct(seconds=1, repeat=0)
    with pytest.raises(ValueError, match="Repeat must be between"):
        async for _ in block.run(bypassed):
            pass


@pytest.mark.asyncio
async def test_countdown_timer_run_rejects_repeat_over_max_defense_in_depth():
    block = CountdownTimerBlock()
    bypassed = block.input_schema.model_construct(seconds=1, repeat=1001)
    with pytest.raises(ValueError, match="Repeat must be between"):
        async for _ in block.run(bypassed):
            pass


@pytest.mark.asyncio
async def test_countdown_timer_allows_duration_at_cap(mocker):
    sleep_mock = mocker.patch(
        "backend.blocks.time_blocks.sleep", new_callable=AsyncMock
    )
    block = CountdownTimerBlock()
    outputs = await _run(block, days=7, repeat=1)
    assert outputs == [("output_message", "timer finished")]
    sleep_mock.assert_awaited_once_with(7 * 86400)


def test_countdown_timer_execution_timeout_covers_max_duration():
    block = CountdownTimerBlock()
    assert block.execution_timeout_seconds is not None
    assert block.execution_timeout_seconds >= block.MAX_TOTAL_SECONDS


def test_countdown_timer_get_field_errors_reports_per_field_bound_violations():
    block = CountdownTimerBlock()
    errors = block.input_schema.get_field_errors({"repeat": 1200})
    assert "repeat" in errors
    assert "1200" in errors["repeat"]
    assert "1000" in errors["repeat"]


def test_countdown_timer_get_field_errors_clean_when_within_bounds():
    block = CountdownTimerBlock()
    assert block.input_schema.get_field_errors({"repeat": 5}) == {}


@pytest.mark.asyncio
async def test_countdown_timer_rejects_non_numeric_string_duration():
    block = CountdownTimerBlock()
    with pytest.raises(ValueError, match="seconds must be a valid integer"):
        await _run(block, seconds="abc")


@pytest.mark.asyncio
async def test_countdown_timer_emits_one_message_per_repeat(mocker):
    sleep_mock = mocker.patch(
        "backend.blocks.time_blocks.sleep", new_callable=AsyncMock
    )
    block = CountdownTimerBlock()
    outputs = await _run(block, seconds=1, repeat=3)
    assert outputs == [("output_message", "timer finished")] * 3
    assert sleep_mock.await_count == 3


def _countdown_node(node_id: str, **input_default) -> Node:
    return Node(
        id=node_id,
        block_id=CountdownTimerBlock().id,
        input_default=input_default,
    )


def _graph(nodes: list[Node], links: list[Link] | None = None) -> GraphModel:
    # Bypass GraphModel field validators by constructing the structural fields
    # directly — these tests only exercise the per-field jsonschema bound check
    # in ``_validate_graph_get_errors`` and don't need DB-side metadata.
    return GraphModel.model_construct(
        id="g",
        version=1,
        name="t",
        description="t",
        nodes=nodes,
        links=links or [],
        sub_graphs=[],
    )


def test_validate_graph_surfaces_bound_violation_inline_on_field():
    node = _countdown_node("n1", repeat=1200)
    graph = _graph([node])

    node_errors = graph.validate_graph_get_errors(for_run=True)

    assert "n1" in node_errors
    assert "repeat" in node_errors["n1"]
    assert "1000" in node_errors["n1"]["repeat"]


def test_validate_graph_skips_bound_check_when_field_is_linked():
    # ``repeat`` is linked from an upstream block — the runtime value isn't
    # known at validation time, so the saved ``input_default`` placeholder
    # (here, an out-of-range value) should NOT raise a spurious field error.
    source = Node(id="src", block_id=StoreValueBlock().id, input_default={"input": 5})
    countdown = _countdown_node("n1", repeat=1200)
    link = Link(
        source_id="src",
        sink_id="n1",
        source_name="output",
        sink_name="repeat",
    )
    graph = _graph([source, countdown], [link])

    node_errors = graph.validate_graph_get_errors(for_run=True)

    assert "repeat" not in node_errors.get("n1", {})


def test_get_timezone_falls_back_to_block_timezone_when_profile_not_set():
    """A profile that never set a timezone carries the "not-set" sentinel: the
    block's own timezone is used (#16725)."""
    format_type = SimpleNamespace(timezone="Asia/Tokyo", use_user_timezone=True)

    tz = _get_timezone(format_type, USER_TIMEZONE_NOT_SET)

    assert str(tz) == "Asia/Tokyo"


def test_get_timezone_prefers_user_timezone_when_set():
    """The sentinel guard must not disable the user's actual timezone."""
    format_type = SimpleNamespace(timezone="Asia/Tokyo", use_user_timezone=True)

    assert str(_get_timezone(format_type, "Europe/Paris")) == "Europe/Paris"


def test_get_timezone_falls_back_when_user_timezone_missing():
    format_type = SimpleNamespace(timezone="Asia/Tokyo", use_user_timezone=True)

    assert str(_get_timezone(format_type, None)) == "Asia/Tokyo"


@pytest.mark.parametrize(
    "stored", ["Mars/Olympus Base", "../etc", "America", "x" * 300]
)
def test_get_timezone_keeps_utc_fallback_for_unknown_stored_timezone(stored: str):
    """A stored profile value that is not a valid IANA zone reads as UTC."""
    format_type = SimpleNamespace(timezone="Asia/Tokyo", use_user_timezone=True)

    assert str(_get_timezone(format_type, stored)) == "UTC"


def test_get_timezone_ignores_the_profile_unless_the_block_asks_for_it():
    format_type = SimpleNamespace(timezone="Asia/Tokyo", use_user_timezone=False)

    assert str(_get_timezone(format_type, "Europe/Paris")) == "Asia/Tokyo"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "user_timezone, offset", [("not-set", "+0900"), ("Asia/Kathmandu", "+0545")]
)
@pytest.mark.parametrize(
    "block, output",
    [
        (GetCurrentTimeBlock(), "time"),
        (GetCurrentDateBlock(), "date"),
        (GetCurrentDateAndTimeBlock(), "date_time"),
    ],
)
async def test_each_time_block_uses_its_own_timezone_until_the_profile_has_one(
    block, output: str, user_timezone: str, offset: str
):
    outputs = [
        item
        async for item in block.execute(
            {
                "trigger": "go",
                "format_type": {
                    "discriminator": "strftime",
                    "format": "%z",
                    "timezone": "Asia/Tokyo",
                    "use_user_timezone": True,
                },
            },
            execution_context=ExecutionContext(user_timezone=user_timezone),
        )
    ]

    assert outputs == [(output, offset)]
