from pathlib import Path

import pytest
from autogpt.agents.agent import Agent
from tests.unit.test_prompt_strategies import call, script_replies, tool_calls

from direct_benchmark.models import MODEL_PRESETS, BenchmarkConfig, Challenge
from direct_benchmark.runner import AgentRunner


async def test_commands_called_at_once_are_recorded_one_by_one(
    agent: Agent, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    await agent.file_manager.workspace.write_file("a.txt", "Hello World!")
    script_replies(
        agent,
        monkeypatch,
        tool_calls(
            call("read_file", filename="a.txt"),
            call("read_file", filename="missing.txt"),
        ),
        tool_calls(
            call("write_file", filename="b.txt", contents="Hello"),
            call("finish", reason="The answer is 42"),
        ),
    )
    config = BenchmarkConfig(strategy="one_shot", model=MODEL_PRESETS["openai"])
    challenge = Challenge(
        name="ReadFile",
        task="Read the file",
        category=[],
        difficulty="basic",
        cutoff=60,
        ground_truth={},
        artifacts_dir=tmp_path,
        source_path=tmp_path,
    )

    result = await AgentRunner(config, tmp_path)._run_agent_loop(
        agent, challenge, steps=[], timeout=None
    )

    assert [(s.step_num, s.tool_name, s.is_error) for s in result.steps] == [
        (1, "read_file", False),
        (1, "read_file", True),
        (2, "write_file", False),
        (2, "finish", False),
    ]
    assert result.steps[0].result == "Hello World!"
    assert "No such file or directory" in result.steps[1].result
    # Some benchmarks take the answer from the last step
    assert result.steps[-1].tool_args == {"reason": "The answer is 42"}
    assert result.n_steps == 2
    assert not result.timed_out
