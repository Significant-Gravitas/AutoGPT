"""An Orchestrator run can cross its model's shutdown while a tool is working."""

from datetime import date, timedelta
from unittest.mock import AsyncMock, Mock

import anthropic
import httpx
import openai
import pytest

from backend.blocks import llm
from backend.blocks.orchestrator import OrchestratorBlock, ToolInfo
from backend.data.execution import ExecutionContext
from backend.data.llm_registry import llm_models
from backend.data.llm_registry.llm_models import LLMModel
from backend.data.model import NodeExecutionStats
from backend.util.exceptions import BlockExecutionError
from backend.util.llm.conversions import ToolCall, ToolContentBlock

MODEL = LLMModel.GPT5_MINI
SHUTDOWN = date(2026, 12, 11)
BEFORE_SHUTDOWN = SHUTDOWN - timedelta(days=1)


@pytest.mark.parametrize(
    ("model", "shutdown", "fallback", "rejection"),
    [
        (MODEL, SHUTDOWN, LLMModel.GPT6_1_TERRA, "Resource unavailable"),
        (
            LLMModel.CLAUDE_4_5_SONNET,
            date(2026, 11, 30),
            LLMModel.CLAUDE_5_5_SONNET,
            f"model: {LLMModel.CLAUDE_4_5_SONNET.value}",
        ),
    ],
    ids=["openai-code", "anthropic-not-found"],
)
async def test_retirement_after_a_tool_call_explains_why_the_step_stopped(
    monkeypatch, model, shutdown, fallback, rejection
):
    failure = (
        _provider_error(404, "model_not_found", rejection)
        if model == MODEL
        else anthropic.NotFoundError(
            rejection,
            response=_http_response(404),
            body={"type": "not_found_error", "message": rejection},
        )
    )
    outputs, stats, error = await _run_across_tool(
        monkeypatch,
        model=model,
        start_day=shutdown - timedelta(days=1),
        second_day=shutdown,
        second_reply=failure,
    )

    assert error is not None
    assert "finished" not in outputs
    assert stats.llm_call_count == 1
    assert (stats.input_token_count, stats.output_token_count) == (20, 5)
    assert stats.resolved_model == model.value
    assert model.value in error
    assert "retir" in error.lower()
    assert fallback.value in error
    assert "completed tool calls" in error.lower()


@pytest.mark.parametrize(
    ("day", "status", "code", "message"),
    [
        (BEFORE_SHUTDOWN, 404, "model_not_found", "Model is unavailable to this key"),
        (SHUTDOWN, 404, "resource_not_found", "Conversation was not found"),
        (SHUTDOWN, 503, "model_not_found", "Service temporarily unavailable"),
    ],
    ids=["still-before-shutdown", "different-resource", "provider-outage"],
)
async def test_an_unrelated_provider_error_keeps_its_reason(
    monkeypatch, day, status, code, message
):
    outputs, _, error = await _run_across_tool(
        monkeypatch, second_day=day, second_reply=_provider_error(status, code, message)
    )

    assert error is not None
    assert message in error
    assert "finished" not in outputs


@pytest.mark.parametrize(
    ("start_day", "expected_model"),
    [(BEFORE_SHUTDOWN, MODEL), (SHUTDOWN, LLMModel.GPT6_1_TERRA)],
    ids=["in-flight-model-still-served", "fresh-run-on-fallback"],
)
async def test_a_successful_run_finishes_on_the_model_it_started_on(
    monkeypatch, start_day, expected_model
):
    final = llm.LLMResponse(
        raw_response="Ticket saved",
        prompt=[],
        response="Ticket saved",
        tool_calls=None,
        prompt_tokens=15,
        completion_tokens=3,
    )
    outputs, stats, error = await _run_across_tool(
        monkeypatch, start_day=start_day, second_day=SHUTDOWN, second_reply=final
    )

    assert error is None
    assert outputs["finished"] == "Ticket saved"
    assert stats.resolved_model == expected_model.value
    assert stats.llm_call_count == 2
    assert (stats.input_token_count, stats.output_token_count) == (35, 8)


async def _run_across_tool(
    monkeypatch: pytest.MonkeyPatch,
    *,
    second_day: date,
    second_reply: llm.LLMResponse | openai.APIStatusError | anthropic.NotFoundError,
    model: LLMModel = MODEL,
    start_day: date = BEFORE_SHUTDOWN,
) -> tuple[dict, NodeExecutionStats, str | None]:
    """Run the block with a tool that saves one ticket and advances the clock."""
    today = start_day
    monkeypatch.setattr(llm_models, "_today", lambda: today)
    block = OrchestratorBlock()
    provider = AsyncMock(side_effect=[_ask_for_ticket(model), second_reply])
    monkeypatch.setattr(llm, "_llm_call", provider)
    signature = {
        "type": "function",
        "function": {
            "name": "create_ticket",
            "parameters": {"properties": {"title": {"type": "string"}}},
        },
    }
    monkeypatch.setattr(
        block, "_create_tool_node_signatures", AsyncMock(return_value=[signature])
    )

    tickets = []

    async def create_ticket(info: ToolInfo, *args, **kwargs):
        nonlocal today
        tickets.append(info.input_data["title"])
        today = second_day
        return {"output": "ticket-1", "_is_error": False}

    monkeypatch.setattr(block, "_execute_single_tool_with_manager", create_ticket)
    outputs, error = await _execute_node(block, model)

    assert tickets == ["Example"]
    first, second = provider.await_args_list
    assert (
        first.kwargs["llm_model"]
        == second.kwargs["llm_model"]
        == block.execution_stats.resolved_model
    )
    second_prompt = second.kwargs["prompt"]
    if model.metadata.provider == "anthropic":
        assert any(
            isinstance(message.get("content"), list)
            and {
                "type": "tool_result",
                "tool_use_id": "toolu_ticket",
                "content": "ticket-1",
            }
            in message["content"]
            for message in second_prompt
        )
    else:
        assert {
            "type": "function_call_output",
            "call_id": "call_ticket",
            "output": "ticket-1",
        } in second_prompt
    return outputs, block.execution_stats, error


async def _execute_node(
    block: OrchestratorBlock, model: LLMModel
) -> tuple[dict, str | None]:
    outputs = {}
    error = None
    try:
        async for name, value in block.execute(
            {
                "prompt": "Save an example ticket.",
                "credentials": {
                    **llm.TEST_CREDENTIALS_INPUT,
                    "provider": model.metadata.provider,
                },
                "model": model.value,
                "agent_mode_max_iterations": 3,
            },
            credentials=llm.TEST_CREDENTIALS.model_copy(
                update={"provider": model.metadata.provider}
            ),
            execution_context=ExecutionContext(
                graph_exec_id="run", node_exec_id="step"
            ),
            graph_exec_id="run",
            node_exec_id="step",
            graph_id="workflow",
            graph_version=1,
            node_id="orchestrator",
            user_id="user",
            execution_processor=Mock(),
        ):
            outputs[name] = value
    except BlockExecutionError as exc:
        error = str(exc)

    return outputs, error


def _ask_for_ticket(model: LLMModel) -> llm.LLMResponse:
    tool = ToolContentBlock(
        id="toolu_ticket" if model.metadata.provider == "anthropic" else "call_ticket",
        type="function",
        function=ToolCall(name="create_ticket", arguments='{"title":"Example"}'),
    )
    if model.metadata.provider == "anthropic":
        raw_response = {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": tool.id,
                    "name": tool.function.name,
                    "input": {"title": "Example"},
                }
            ],
        }
    else:
        raw_response = {
            "type": "function_call",
            "call_id": tool.id,
            "name": tool.function.name,
            "arguments": tool.function.arguments,
        }
    return llm.LLMResponse(
        raw_response=raw_response,
        prompt=[],
        response="",
        tool_calls=[tool],
        prompt_tokens=20,
        completion_tokens=5,
    )


def _provider_error(status: int, code: str, message: str) -> openai.APIStatusError:
    return openai.APIStatusError(
        message,
        response=_http_response(status),
        body={"code": code, "message": message},
    )


def _http_response(status: int) -> httpx.Response:
    return httpx.Response(
        status, request=httpx.Request("POST", "https://provider.invalid/responses")
    )
