"""A resumed turn sends the model the system prompt and tools built for it.

Two turns through ``stream_chat_completion_sdk`` with the bundled CLI, the
second restored from the first turn's uploaded session file on a fresh disk.
The prompt and a tool's schema differ between the turns, as when a chat enters
building mode; the fake provider records what the CLI sent.
"""

from typing import Any

import pytest
from claude_agent_sdk import create_sdk_mcp_server, tool

from .env import SYSTEM_PROMPT_SNAPSHOT_FLAG
from .turn_cost_e2e_test import _turns_on_fresh_pods

# The same tool with a wider action list, as `workflow` gains its build actions.
_TURNS = (
    ("You are the first turn's prompt.", ["find"]),
    ("You are the second turn's prompt.", ["find", "create"]),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("recorded_before", [False, True])
async def test_a_resumed_turn_sends_its_own_prompt_and_tools(
    tmp_path, monkeypatch, recorded_before
):
    """``recorded_before``: the first turn ran without the flag, so the session
    file holds the CLI's recorded prompt, as in a chat started before it."""
    bodies: list[dict[str, Any]] = []
    turn_starts: dict[int, int] = {}

    def _configure(options, turn):
        turn_starts.setdefault(turn, len(bodies))
        prompt, actions = _TURNS[turn]
        options.system_prompt = prompt
        options.mcp_servers = {"probe": _server_with(actions)}
        if recorded_before and turn == 0:
            options.extra_args = {
                k: v
                for k, v in options.extra_args.items()
                if k != SYSTEM_PROMPT_SNAPSHOT_FLAG
            }

    _, stored = await _turns_on_fresh_pods(
        tmp_path, monkeypatch, ("hello", "again"), _configure, bodies=bodies
    )

    first, second = bodies[: turn_starts[1]], bodies[turn_starts[1] :]
    assert first and second, "each turn reached the model"
    (session_file,) = stored.values()
    assert (b'"prompt_snapshot"' in session_file.content) is recorded_before
    for body in first:
        assert _TURNS[0][0] in _system_text(body)
        assert _offered_actions(body) == _TURNS[0][1]
    for body in second:
        assert _TURNS[1][0] in _system_text(body)
        assert _TURNS[0][0] not in _system_text(body)
        assert _offered_actions(body) == _TURNS[1][1]
        assert len(body["messages"]) > 1, "the second turn resumed the first"


def _server_with(actions: list[str]):
    schema = {
        "type": "object",
        "properties": {"action": {"type": "string", "enum": actions}},
        "required": ["action"],
    }

    @tool("workflow", "Works on workflows.", schema)
    async def workflow(_args: dict[str, Any]) -> dict[str, Any]:
        return {"content": [{"type": "text", "text": "ok"}]}

    return create_sdk_mcp_server("probe", tools=[workflow])


def _system_text(body: dict[str, Any]) -> str:
    system = body.get("system") or []
    if isinstance(system, str):
        return system
    return "".join(block.get("text", "") for block in system)


def _offered_actions(body: dict[str, Any]) -> list[str]:
    (workflow,) = [
        t for t in body.get("tools") or [] if t["name"] == "mcp__probe__workflow"
    ]
    return workflow["input_schema"]["properties"]["action"]["enum"]
