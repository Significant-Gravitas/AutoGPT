"""What a turn checks about the request it answers: the tools offered, the
system prompt and what the user said. A check is logged in the journal, and a
journey fails on any that is not ok."""

import json
from pathlib import Path

import pytest
from scripted_model import chat_completions, messages
from scripted_model.planner import plan
from scripted_model.scripts import ScriptError, parse_script

USAGE = {"input_tokens": 1, "output_tokens": 1}
CHECKS = {
    "expect_tools_offered": ["offer_next_step", "TodoWrite"],
    "expect_tools_not_offered": ["list_team_tasks"],
    "expect_system_text": "### Tasks",
    "expect_system_text_absent": "Never offer a next step.",
    "expect_user_text_absent": "<expert_task>",
}


@pytest.fixture
def scripts_dir(tmp_path: Path) -> Path:
    turn = {"text": "Noted.", "usage": USAGE, **CHECKS}
    (tmp_path / "checked.json").write_text(json.dumps({"turns": [turn]}))
    return tmp_path


def test_a_request_that_matches_passes_every_check(scripts_dir: Path):
    body = _anthropic_body(
        tools=["mcp__copilot__offer_next_step", "TodoWrite"],
        system="You are AutoPilot.\n### Tasks\nKeep the record.",
        said="Plan my week [[script:checked]]",
    )

    planned = plan(messages.conversation(body), scripts_dir)

    assert [(c.what, c.ok, c.detail) for c in planned.checks] == [
        ("tools offered", True, "all offered"),
        ("tools not offered", True, "none offered"),
        ("system prompt", True, "matched"),
        ("system prompt without", True, "absent"),
        ("user message without", True, "absent"),
    ]


def test_each_check_that_fails_says_what_the_request_held(scripts_dir: Path):
    body = _anthropic_body(
        tools=["mcp__copilot__offer_next_step", "mcp__copilot__list_team_tasks"],
        system="You are AutoPilot. Never offer a next step.",
        said="<expert_task>Plan the week</expert_task>\nGo on [[script:checked]]",
    )

    checks = {c.what: c for c in plan(messages.conversation(body), scripts_dir).checks}

    assert not any(c.ok for c in checks.values())
    assert checks["tools offered"].detail == (
        "not offered: ['TodoWrite']; offered: ['list_team_tasks', 'offer_next_step']"
    )
    assert checks["tools not offered"].detail == "offered: ['list_team_tasks']"
    assert checks["system prompt"].detail == "no '### Tasks' in the system prompt"
    assert "Never offer a next step." in checks["system prompt without"].detail
    assert "<expert_task>Plan the week" in checks["user message without"].detail


def test_the_checks_read_the_chat_completions_dialect_too(scripts_dir: Path):
    body = {
        "model": "claude",
        "stream": True,
        "tools": [
            {"type": "function", "function": {"name": name}}
            for name in ("offer_next_step", "TodoWrite")
        ],
        "messages": [
            {"role": "system", "content": "### Tasks"},
            {"role": "user", "content": "Plan my week [[script:checked]]"},
        ],
    }

    planned = plan(chat_completions.conversation(body), scripts_dir)

    assert all(c.ok for c in planned.checks), planned.checks


def test_a_turn_with_no_checks_logs_none(tmp_path: Path):
    turn = {"text": "Noted.", "usage": USAGE}
    (tmp_path / "plain.json").write_text(json.dumps({"turns": [turn]}))
    body = _anthropic_body(tools=["TodoWrite"], system="", said="[[script:plain]]")

    assert plan(messages.conversation(body), tmp_path).checks == ()


@pytest.mark.parametrize(
    "key, value",
    [
        ("expect_tools_offered", "offer_next_step"),
        ("expect_tools_offered", []),
        ("expect_tools_not_offered", ["list_team_tasks", ""]),
        ("expect_system_text", ""),
        ("expect_system_text_absent", 3),
        ("expect_user_text_absent", ["<expert_task>"]),
    ],
)
def test_a_malformed_check_is_refused_when_the_script_loads(key, value):
    turn = {"text": "Noted.", "usage": USAGE, key: value}

    with pytest.raises(ScriptError, match=key):
        parse_script("bad", {"turns": [turn]})


def _anthropic_body(tools: list[str], system: str, said: str) -> dict:
    return {
        "model": "claude",
        "stream": True,
        "system": system,
        "tools": [{"name": name} for name in tools],
        "messages": [{"role": "user", "content": said}],
    }
