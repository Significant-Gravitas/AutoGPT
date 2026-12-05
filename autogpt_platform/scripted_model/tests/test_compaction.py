"""The agent's request to compact a conversation, answered mid-run.

The Claude Agent SDK's command-line agent compacts once a reply reports
more context than its limit allows. Its compaction request offers the same
tools as a turn and appends the summary instruction to the last user
message; it keeps the summary in place of the conversation, so the summary
must carry the run's marker for the next request to find its script.
"""

import json
import re
from pathlib import Path

import anthropic
import pytest
from scripted_model import messages
from scripted_model.planner import COMPACTION_USAGE, plan
from scripted_model.scripts import ScriptError, parse_script

SONNET = "anthropic/claude-sonnet-5-5"
TOOLS = [
    {
        "name": "mcp__copilot__find_library_agent",
        "description": "Search the user's library.",
        "input_schema": {"type": "object"},
    }
]
SUMMARY = "Steps: Read the list (done), Draft the reply (in progress), Send it."
SCRIPT = {
    "compaction_summary": SUMMARY,
    "turns": [
        {
            "tool_calls": [{"name": "find_library_agent", "input": {"query": "x"}}],
            "usage": {
                "input_tokens": 2400,
                "output_tokens": 50,
                "cache_read_input_tokens": 150000,
            },
        },
        {
            "text": "Carrying on with the draft.",
            "usage": {"input_tokens": 2400, "output_tokens": 9},
        },
    ],
}
# What the agent appends to the last user message, shortened.
INSTRUCTION = (
    "CRITICAL: Respond with TEXT ONLY. Do NOT call any tools.\n\n"
    "Your task is to create a detailed summary of the conversation so far, "
    "paying close attention to the user's explicit requests and your previous "
    "actions.\n\nREMINDER: Do NOT call any tools."
)


def test_a_compaction_mid_run_keeps_the_run_on_its_script(scripted_model):
    scripted_model.add_script("drafting", SCRIPT)
    client = _anthropic(scripted_model)
    asked = {"role": "user", "content": "Draft the reply [[script:drafting#c1]]"}

    first = _stream(client, [asked])
    call = first.content[0]
    result = {
        "type": "tool_result",
        "tool_use_id": call.id,
        "content": "No agents found.",
    }
    tool_round = {
        "role": "assistant",
        "content": [b.model_dump() for b in first.content],
    }

    # The reply reported a full context: the agent compacts before going on.
    compaction = _stream(
        client,
        [
            asked,
            tool_round,
            {
                "role": "user",
                "content": [result, {"type": "text", "text": INSTRUCTION}],
            },
        ],
    )

    assert [b.type for b in compaction.content] == ["text"]
    assert compaction.content[0].text == (
        "<analysis>Compacted for the journey.</analysis>\n"
        f"<summary>{SUMMARY}\n[[script:drafting#c1]]</summary>"
    )
    assert compaction.stop_reason == "end_turn"

    # The agent keeps the summary's words in place of the conversation.
    summary = (
        "This session is being continued from a previous conversation.\n\n"
        f"Summary:\n{SUMMARY}\n[[script:drafting#c1]]\n\n"
        "Continue the conversation from where it left off."
    )
    after = _stream(
        client,
        [
            {"role": "user", "content": summary},
            tool_round,
            {"role": "user", "content": [result]},
        ],
    )
    assert [b.text for b in after.content] == ["Carrying on with the draft."]

    entries = scripted_model.journal(nonce="c1")
    assert [(e["kind"], e["turn"]) for e in entries] == [
        ("turn", 1),
        ("compaction", None),
        ("turn", 2),
    ]
    compacted = entries[1]
    assert compacted["usage"] == {
        "input_tokens": 3000,
        "output_tokens": 80,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    }
    assert compacted["cost_usd"] == pytest.approx((3000 * 2 + 80 * 10) / 1_000_000)
    assert compacted["completed"] is True


def test_a_script_without_a_summary_gets_a_default_one(tmp_path: Path):
    (tmp_path / "plain.json").write_text(json.dumps({"turns": SCRIPT["turns"]}))
    body = _body(
        [
            {"role": "user", "content": "Go [[script:plain]]"},
            {"role": "assistant", "content": "On it."},
            {"role": "user", "content": INSTRUCTION},
        ]
    )

    planned = plan(messages.conversation(body), tmp_path)

    assert planned.kind == "compaction"
    assert planned.reply.tool_calls == ()
    assert planned.reply.usage == COMPACTION_USAGE
    summary = re.fullmatch(
        r"<analysis>.+</analysis>\n<summary>(.+)\n\[\[script:plain\]\]</summary>",
        planned.reply.text,
        re.DOTALL,
    )
    assert summary is not None and summary.group(1).strip()


def test_a_compaction_with_no_marker_fails_with_the_reason(tmp_path: Path):
    body = _body([{"role": "user", "content": f"Hello.\n{INSTRUCTION}"}])

    with pytest.raises(ScriptError, match="compact"):
        plan(messages.conversation(body), tmp_path)


@pytest.mark.parametrize("summary", ["", "   ", 3, ["a"]])
def test_a_compaction_summary_must_be_text(summary):
    with pytest.raises(ScriptError, match="compaction_summary"):
        parse_script("bad", {**SCRIPT, "compaction_summary": summary})


def _body(turns: list[dict]) -> dict:
    return {"model": SONNET, "stream": True, "tools": TOOLS, "messages": turns}


def _anthropic(server) -> anthropic.Anthropic:
    return anthropic.Anthropic(
        base_url=f"{server.url}/api", api_key="any", max_retries=0
    )


def _stream(client: anthropic.Anthropic, conversation: list[dict]):
    with client.messages.stream(
        model=SONNET, max_tokens=1024, messages=conversation, tools=TOOLS
    ) as stream:
        return stream.get_final_message()
