from pathlib import Path

import pytest
from autogpt.agents.agent import Agent
from tests.unit.test_prompt_strategies import call, script_replies, tool_calls

from direct_benchmark.models import MODEL_PRESETS, BenchmarkConfig, Challenge
from direct_benchmark.runner import AgentRunner


def challenge(path: Path) -> Challenge:
    return Challenge(
        name="ReadFile",
        task="Read the file",
        category=[],
        difficulty="basic",
        cutoff=60,
        ground_truth={},
        artifacts_dir=path,
        source_path=path,
    )


@pytest.mark.parametrize("finish_first", [False, True])
async def test_commands_called_at_once_are_recorded_one_by_one(
    agent: Agent, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, finish_first: bool
) -> None:
    last_calls = [
        call("write_file", filename="b.txt", contents="Hello"),
        call("finish", reason="The answer is 42"),
    ]
    if finish_first:
        last_calls.reverse()
    await agent.file_manager.workspace.write_file("a.txt", "Hello World!")
    script_replies(
        agent,
        monkeypatch,
        tool_calls(
            call("read_file", filename="a.txt"),
            call("read_file", filename="missing.txt"),
        ),
        tool_calls(*last_calls),
    )
    config = BenchmarkConfig(strategy="one_shot", model=MODEL_PRESETS["openai"])

    result = await AgentRunner(config, tmp_path)._run_agent_loop(
        agent, challenge(tmp_path), steps=[], timeout=None
    )

    assert [(s.step_num, s.tool_name, s.is_error) for s in result.steps] == [
        (1, "read_file", False),
        (1, "read_file", True),
        *((2, last_call.name, False) for last_call in last_calls),
    ]
    assert result.steps[0].result == "Hello World!"
    assert "No such file or directory" in result.steps[1].result
    assert result.finish_reason == "The answer is 42"
    assert result.n_steps == 2
    assert not result.timed_out


async def test_there_is_no_answer_if_another_command_failed(
    agent: Agent, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    script_replies(
        agent,
        monkeypatch,
        tool_calls(
            call("finish", reason="The answer is 42"),
            call("read_file", filename="missing.txt"),
        ),
    )
    model = MODEL_PRESETS["openai"]
    config = BenchmarkConfig(strategy="one_shot", model=model, max_steps=1)

    result = await AgentRunner(config, tmp_path)._run_agent_loop(
        agent, challenge(tmp_path), steps=[], timeout=None
    )

    assert result.finish_reason == ""
    assert result.timed_out
