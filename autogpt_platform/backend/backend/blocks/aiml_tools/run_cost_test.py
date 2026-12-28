"""The cost the run block records when AI/ML API never says what a run cost."""

import asyncio

import pytest

from backend.blocks.aiml_tools import _api, _tool_run
from backend.blocks.aiml_tools.conftest import (
    CEILING,
    FakeAiml,
    fail_tool,
    queued,
    recorded_cost,
    run_reply,
    run_tool,
)
from backend.blocks.aiml_tools.run import AimlToolsRunBlock
from backend.util.exceptions import BlockExecutionError

_HANG_SECONDS = 30


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cost, recorded",
    [
        ({"quoted_usd": 0.02, "actual_usd": 0.01}, 0.01),
        ({"quoted_usd": 0.02, "actual_usd": None}, 0.02),
        ({}, CEILING),
        (None, CEILING),
    ],
    ids=["actual", "quote", "ceiling", "no-cost-at-all"],
)
async def test_the_cost_recorded_is_the_best_one_known(
    aiml: FakeAiml, cost: dict | None, recorded: float
):
    aiml.will(run_reply(cost=cost))
    block = AimlToolsRunBlock()

    outputs = dict(await run_tool(block))

    assert recorded_cost(block) == recorded
    # The output is AI/ML API's own figure or nothing, never our stand-in for it.
    assert outputs.get("cost_usd") == (cost or {}).get("actual_usd")


@pytest.mark.asyncio
@pytest.mark.parametrize("then", ["nothing", "server_error", "refusal"])
async def test_a_run_whose_reply_never_came_records_the_ceiling(
    aiml: FakeAiml, then: str
):
    aiml.will_drop_the_connection()
    if then == "server_error":
        aiml.will({"error": {"message": "Oops."}}, status=502)
    if then == "refusal":
        # It refuses the second request; the first may have run all the same.
        aiml.will_refuse(404, "tool_not_found", "Gone.")
    block = AimlToolsRunBlock()

    assert "may still have run" in str(await fail_tool(block))
    assert len(aiml.received) == (2 if then == "refusal" else 3)
    assert recorded_cost(block) == CEILING


@pytest.mark.asyncio
async def test_a_run_that_was_never_sent_costs_nothing(
    aiml: FakeAiml, monkeypatch: pytest.MonkeyPatch, unused_tcp_port: int
):
    monkeypatch.setattr(
        _api.settings.config,
        "aiml_tools_base_url",
        f"http://127.0.0.1:{unused_tcp_port}",
    )
    block = AimlToolsRunBlock()

    assert "Could not reach AI/ML API" in str(await fail_tool(block))
    assert len(aiml.waits) == 2
    assert recorded_cost(block) == 0


@pytest.mark.asyncio
async def test_a_queued_run_that_can_no_longer_be_followed_records_its_quote(
    aiml: FakeAiml,
):
    aiml.will(queued(), status=202)
    aiml.will_refuse(404, "run_not_found", "No such run.")
    block = AimlToolsRunBlock()

    assert "may still have run" in str(await fail_tool(block))
    assert recorded_cost(block) == 0.02


@pytest.mark.asyncio
@pytest.mark.parametrize("ended_by", ["own_limit", "cancel"])
async def test_a_run_cut_off_while_queued_records_its_quote(
    aiml: FakeAiml, monkeypatch: pytest.MonkeyPatch, ended_by: str
):
    aiml.will(queued(), status=202)
    waiting = asyncio.Event()

    async def wait_for_ever(_: float) -> None:
        waiting.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(_tool_run, "sleep", wait_for_ever)
    if ended_by == "own_limit":
        monkeypatch.setattr(_tool_run, "RUN_LIMIT_SECONDS", 3)
    block = AimlToolsRunBlock()
    running = asyncio.create_task(run_tool(block))
    await asyncio.wait_for(waiting.wait(), _HANG_SECONDS)

    if ended_by == "cancel":
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
    else:
        with pytest.raises(BlockExecutionError, match="did not finish within"):
            await asyncio.wait_for(running, _HANG_SECONDS)

    # The queued reply said actual_usd 0: nothing yet, not a free run.
    assert recorded_cost(block) == 0.02
