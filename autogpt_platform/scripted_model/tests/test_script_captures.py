"""Tool call arguments a script reads from the conversation: a URL from what
the user said, and an id from an earlier turn's result once the user has
answered, in both dialects the platform speaks."""

import json
from pathlib import Path
from typing import Any

import pytest
from scripted_model import chat_completions, messages
from scripted_model.planner import plan
from scripted_model.scripts import ScriptError, parse_script

USAGE = {"input_tokens": 1, "output_tokens": 1}
SERVER_URL = {"$from_user_text": {"pattern": r"(https://\S+/mcp/\w+/[\w-]+)"}}
REVIEW_ID = {
    "$from_tool_result": {
        "tool": "run_capability",
        "pattern": r"review_id\W+(copilot-mcp-[\w.-]+:[0-9a-f]+)",
        "any_turn": True,
    }
}
REVIEW = '{"type": "review_required", "review_id": "copilot-mcp-mcp.example:0a1b2c3d"}'


def write_script(scripts_dir: Path, turns: list[dict]) -> None:
    (scripts_dir / "reads.json").write_text(json.dumps({"turns": turns}))


def first_call_input(scripts_dir: Path, conversation) -> dict[str, Any]:
    reply = plan(conversation, scripts_dir).reply
    return reply.tool_calls[0][1]


def anthropic_body(turns: list[dict]) -> dict:
    return {
        "model": "claude",
        "stream": True,
        "tools": [{"name": "mcp__copilot__run_capability"}],
        "messages": turns,
    }


def test_a_url_is_read_from_what_the_user_said(tmp_path: Path):
    write_script(
        tmp_path,
        [
            {
                "tool_calls": [{"name": "run_capability", "input": {"id": SERVER_URL}}],
                "usage": USAGE,
            }
        ],
    )
    said = (
        "<memory_context>Earlier: https://old.example/mcp/modern/stale</memory_context>"
        "Use https://mcp.example/mcp/legacy/first, no, "
        "https://mcp.example/mcp/modern/k-42 please [[script:reads#n]]"
    )

    body = anthropic_body([{"role": "user", "content": said}])

    assert first_call_input(tmp_path, messages.conversation(body)) == {
        "id": "https://mcp.example/mcp/modern/k-42"
    }


def test_nothing_the_user_said_matching_fails_the_turn(tmp_path: Path):
    write_script(
        tmp_path,
        [
            {
                "tool_calls": [{"name": "run_capability", "input": {"id": SERVER_URL}}],
                "usage": USAGE,
            }
        ],
    )
    body = anthropic_body(
        [
            {
                "role": "user",
                "content": "<memory_context>https://old.example/mcp/modern/stale"
                "</memory_context>No URL here [[script:reads#n]]",
            }
        ]
    )

    with pytest.raises(ScriptError, match="nothing they said matches"):
        plan(messages.conversation(body), tmp_path)


def approval_turns() -> list[dict]:
    return [
        {
            "tool_calls": [{"name": "run_capability", "input": {"id": "x"}}],
            "usage": USAGE,
        },
        {"text": "Approve it, please.", "usage": USAGE},
        {
            "tool_calls": [
                {"name": "run_capability", "input": {"review_id": REVIEW_ID}}
            ],
            "usage": USAGE,
        },
    ]


def test_an_id_is_read_from_an_earlier_turn_once_the_user_answers(tmp_path: Path):
    write_script(tmp_path, approval_turns())
    anthropic = anthropic_body(
        [
            {"role": "user", "content": "Add them [[script:reads#n]]"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "mcp__copilot__run_capability",
                        "input": {},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": REVIEW}
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Approve it, please."}],
            },
            {"role": "user", "content": "All pending reviews have been processed."},
        ]
    )
    openai = {
        "model": "claude",
        "stream": True,
        "tools": [{"type": "function", "function": {"name": "run_capability"}}],
        "messages": [
            {"role": "user", "content": "Add them [[script:reads#n]]"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "run_capability", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": REVIEW},
            {"role": "assistant", "content": "Approve it, please."},
            {"role": "user", "content": "All pending reviews have been processed."},
        ],
    }

    for conversation in (
        messages.conversation(anthropic),
        chat_completions.conversation(openai),
    ):
        assert first_call_input(tmp_path, conversation) == {
            "review_id": "copilot-mcp-mcp.example:0a1b2c3d"
        }


def test_without_any_turn_an_earlier_turns_result_is_still_never_read(
    tmp_path: Path,
):
    turns = approval_turns()
    turns[2]["tool_calls"][0]["input"]["review_id"] = {
        "$from_tool_result": {
            key: value
            for key, value in REVIEW_ID["$from_tool_result"].items()
            if key != "any_turn"
        }
    }
    write_script(tmp_path, turns)
    body = anthropic_body(
        [
            {"role": "user", "content": "Add them [[script:reads#n]]"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "mcp__copilot__run_capability",
                        "input": {},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": REVIEW}
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "Approve it."}]},
            {"role": "user", "content": "Done."},
        ]
    )

    with pytest.raises(ScriptError, match="none in this request matches"):
        plan(messages.conversation(body), tmp_path)


@pytest.mark.parametrize(
    "value, reason",
    [
        (
            {"$from_tool_result": {"tool": "x", "pattern": "(a)", "any_turn": "yes"}},
            "'any_turn' must be true or false",
        ),
        ({"$from_user_text": {}}, "missing \\['pattern'\\]"),
        ({"$from_user_text": {"pattern": "no group"}}, "needs a group"),
        ({"$from_user_text": {"pattern": "(", "extra": 1}}, "unknown keys"),
    ],
)
def test_a_malformed_read_is_refused_when_the_script_loads(value, reason: str):
    turn = {"tool_calls": [{"name": "x", "input": {"id": value}}], "usage": USAGE}

    with pytest.raises(ScriptError, match=reason):
        parse_script("bad", {"turns": [turn]})
