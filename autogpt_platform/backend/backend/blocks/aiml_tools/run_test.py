"""The run block against a local stand-in for AI/ML API: what it sends, and how
it follows a run to its end."""

import pytest

from backend.blocks.aiml_tools.conftest import (
    CEILING,
    RESULT,
    TOOL,
    FakeAiml,
    fail_tool,
    queued,
    recorded_cost,
    run_reply,
    run_tool,
)
from backend.blocks.aiml_tools.run import AimlToolsRunBlock
from backend.util.exceptions import BlockError


@pytest.mark.asyncio
async def test_a_finished_run_returns_its_result_and_records_what_it_cost(
    aiml: FakeAiml,
):
    aiml.will(run_reply())
    block = AimlToolsRunBlock()

    outputs = await run_tool(block)

    # AI/ML API's own "credits" are no part of it: they'd read as AutoGPT's.
    assert outputs == [
        ("output", RESULT),
        ("status", "completed"),
        ("cost_usd", 0.0195),
    ]
    assert recorded_cost(block) == 0.0195
    [request] = aiml.received
    assert (request.method, request.path) == ("POST", "/v1/tools/run")
    assert request.authorization == "Bearer mock-aiml-api-key"
    assert request.body is not None
    assert request.body.pop("idempotency_key")
    assert request.body == {
        "tool": TOOL,
        "input": {"product_id": "42"},
        "max_cost_usd": CEILING,
        "wait_ms": 30000,
    }


@pytest.mark.asyncio
async def test_each_run_has_an_idempotency_key_of_its_own(aiml: FakeAiml):
    aiml.will(run_reply())
    block = AimlToolsRunBlock()
    await run_tool(block)
    await run_tool(block)
    assert len({r.body["idempotency_key"] for r in aiml.received if r.body}) == 2


@pytest.mark.asyncio
async def test_a_queued_run_is_started_once_and_polled_until_it_ends(aiml: FakeAiml):
    aiml.will(queued(700), status=202)
    aiml.will(queued(1200))
    aiml.will(run_reply())
    block = AimlToolsRunBlock()

    outputs = await run_tool(block)

    assert outputs[0] == ("output", RESULT)
    assert aiml.calls == [
        ("POST", "/v1/tools/run"),
        ("GET", "/v1/tools/runs/run_1"),
        ("GET", "/v1/tools/runs/run_1"),
    ]
    assert aiml.waits == [0.7, 1.2]
    assert recorded_cost(block) == 0.0195


@pytest.mark.asyncio
async def test_a_lost_reply_is_asked_for_again_with_the_same_idempotency_key(
    aiml: FakeAiml,
):
    aiml.will_drop_the_connection()
    aiml.will(run_reply())
    block = AimlToolsRunBlock()

    outputs = await run_tool(block)

    assert outputs[0] == ("output", RESULT)
    first, second = aiml.received
    assert first.body and first.body["idempotency_key"]
    assert first == second
    assert recorded_cost(block) == 0.0195


@pytest.mark.asyncio
async def test_an_unavailable_source_is_tried_twice_then_fails_at_no_cost(
    aiml: FakeAiml,
):
    said = "The source is not available for this tool right now."
    aiml.will_refuse(503, "source_unavailable", said)
    block = AimlToolsRunBlock()

    error = await fail_tool(block)

    assert said in str(error) and "source_unavailable" in str(error)
    assert "may still have run" not in str(error)
    assert len(aiml.received) == 2
    assert recorded_cost(block) == 0


@pytest.mark.asyncio
async def test_a_rate_limit_is_waited_out_for_as_long_as_it_says(aiml: FakeAiml):
    aiml.will_refuse(429, "rate_limited", "Slow down.", {"Retry-After": "7"})
    aiml.will(run_reply())
    block = AimlToolsRunBlock()

    assert (await run_tool(block))[0] == ("output", RESULT)
    assert aiml.waits == [7]
    assert len({r.body["idempotency_key"] for r in aiml.received if r.body}) == 1
    assert recorded_cost(block) == 0.0195


@pytest.mark.asyncio
async def test_a_long_rate_limit_is_reported_instead_of_waited_out(aiml: FakeAiml):
    aiml.will_refuse(429, "rate_limited", "Slow down.", {"Retry-After": "3600"})
    block = AimlToolsRunBlock()

    assert "Try again in 3600 seconds" in str(await fail_tool(block))
    assert (len(aiml.received), aiml.waits) == (1, [])
    assert recorded_cost(block) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, code",
    [
        (400, "invalid_input"),
        (400, "max_cost_exceeded"),
        (403, "insufficient_funds"),
        (403, "sandbox_key_not_allowed"),
        (404, "tool_not_found"),
        (410, "tool_unavailable"),
    ],
)
async def test_a_refusal_is_final_and_free(aiml: FakeAiml, status: int, code: str):
    aiml.will_refuse(status, code, "Because.")
    block = AimlToolsRunBlock()

    assert f"({code}): Because." in str(await fail_tool(block))
    assert len(aiml.received) == 1
    assert recorded_cost(block) == 0


@pytest.mark.asyncio
async def test_a_rejected_key_carries_the_status_that_offers_a_reconnect(
    aiml: FakeAiml,
):
    aiml.will_refuse(401, "unauthorized", "Bad key.")
    error = await fail_tool(AimlToolsRunBlock())
    assert getattr(error.__cause__, "status_code", None) == 401


@pytest.mark.asyncio
@pytest.mark.parametrize("actual", [0, 0.003])
async def test_a_run_that_failed_reports_why_and_records_its_charge(
    aiml: FakeAiml, actual: float
):
    aiml.will(
        run_reply(is_error=True, actual=actual, error={"message": "No such product."})
    )
    block = AimlToolsRunBlock()

    assert str(await fail_tool(block)).endswith(f"{TOOL} failed: No such product.")
    assert len(aiml.received) == 1
    assert recorded_cost(block) == actual


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["failed", "stopped", "timed_out"])
async def test_a_run_that_did_not_complete_is_an_error(aiml: FakeAiml, status: str):
    aiml.will(queued(), status=202)
    aiml.will(run_reply(status, actual=0))
    block = AimlToolsRunBlock()

    assert status in str(await fail_tool(block))
    assert recorded_cost(block) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("max_cost_usd", [-1, 25.01])
async def test_a_spending_limit_out_of_range_is_refused_before_any_request(
    aiml: FakeAiml, max_cost_usd: float
):
    aiml.will(run_reply())
    with pytest.raises(BlockError):
        await run_tool(AimlToolsRunBlock(), max_cost_usd=max_cost_usd)
    assert aiml.received == []


@pytest.mark.asyncio
async def test_the_spending_limit_is_sent_when_it_is_left_at_its_default(
    aiml: FakeAiml,
):
    aiml.will(run_reply())
    await run_tool(AimlToolsRunBlock(), max_cost_usd=None)
    [request] = aiml.received
    assert request.body and request.body["max_cost_usd"] == 0.25
