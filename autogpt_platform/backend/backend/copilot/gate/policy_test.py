"""The effect table and the per-mode decision — the part no model decides."""

import hashlib
import json
from typing import get_args

import pytest

from backend.copilot.autopilot_mode import AutopilotMode
from backend.copilot.gate import action_shadow, repeat
from backend.copilot.gate.policy import (
    LOCAL_PC,
    LOCAL_PC_SHELL,
    MCP_COMPUTER_READ_TOOLS,
    MCP_FILE_READ_TOOLS,
    MCP_FILE_WRITE_TOOLS,
    POLICY_VERSION,
    Effect,
    Verdict,
    classified_tools,
    effect_for,
    is_computer_use,
    is_shell,
    strictest_mode,
    verdict_for,
    verdict_for_effect,
)
from backend.copilot.tools import TOOL_REGISTRY

# The mode table each policy version decided with. Shadow decisions are counted
# by version, so a new table is a new policy: raise POLICY_VERSION and add it.
# Version 2 kept the table: it finds the script in commands version 1 asked about.
# So did version 3, which reads more of the files a command runs, version 4, where a
# rejection in the shell holds that command and not every later one, version 5, where
# AI/ML API's searches count as reads, and version 6, where a rule on commands holds in the
# sandbox or on the person's own computer, not in both.
_TABLE_OF_POLICY_VERSION = {
    1: "4aebe009aea2",
    2: "4aebe009aea2",
    3: "4aebe009aea2",
    4: "4aebe009aea2",
    5: "4aebe009aea2",
    6: "4aebe009aea2",
}
# The words each compared a command by with those the user rejected (``repeat``). They were
# measured, so others are a new policy as well.
_WORDS_OF_POLICY_VERSION = {4: "e8d5b3da883b", 5: "e8d5b3da883b", 6: "e8d5b3da883b"}


def test_every_registry_tool_has_an_effect():
    assert set(TOOL_REGISTRY) - classified_tools() == set()


def test_the_table_names_no_tool_that_does_not_exist():
    stale = classified_tools() - set(TOOL_REGISTRY)
    assert stale == MCP_FILE_READ_TOOLS | MCP_FILE_WRITE_TOOLS | MCP_COMPUTER_READ_TOOLS


def test_reading_the_local_pc_tool_list_is_a_read():
    from backend.copilot.sdk.computer_use_policy import LOCAL_PC_COMPUTER_TOOLS_TOOL

    assert effect_for(LOCAL_PC_COMPUTER_TOOLS_TOOL) is Effect.READ


# One tool per effect, each mode's column. Swapping any cell must go red.
@pytest.mark.parametrize(
    "tool, ask_first, auto, unsupervised",
    [
        ("web_search", Verdict.RUN, Verdict.RUN, Verdict.RUN),
        ("write_workspace_file", Verdict.RUN, Verdict.RUN, Verdict.RUN),
        ("Write", Verdict.RUN, Verdict.RUN, Verdict.RUN),
        ("bash_exec", Verdict.JUDGE, Verdict.JUDGE, Verdict.RUN),
        ("delete_folder", Verdict.ASK, Verdict.JUDGE, Verdict.RUN),
        ("delegate_to_expert", Verdict.ASK, Verdict.RUN, Verdict.RUN),
        ("handoff_to_expert", Verdict.ASK, Verdict.RUN, Verdict.RUN),
        ("post_to_chat_platform", Verdict.ASK, Verdict.JUDGE, Verdict.RUN),
        ("browser_act", Verdict.ASK, Verdict.ASK, Verdict.RUN),
    ],
)
def test_each_modes_column(tool, ask_first, auto, unsupervised):
    assert verdict_for("ask_first", tool) is ask_first
    assert verdict_for("auto", tool) is auto
    assert verdict_for("unsupervised", tool) is unsupervised


def test_a_change_to_the_mode_table_comes_with_a_new_policy_version():
    table = {
        mode: {
            effect.value: verdict_for_effect(mode, effect).value for effect in Effect
        }
        for mode in get_args(AutopilotMode)
    }
    fingerprint = hashlib.sha256(
        json.dumps(table, sort_keys=True).encode()
    ).hexdigest()[:12]

    assert _TABLE_OF_POLICY_VERSION.get(POLICY_VERSION) == fingerprint, (
        f"The mode table is now {fingerprint}: raise POLICY_VERSION and map the "
        "new version to it, so shadow verdicts from each table stay apart."
    )


def test_other_words_to_compare_by_come_with_a_new_policy_version():
    question = repeat._question(1).instructions
    words = "\0".join([repeat.JEV_RUBRIC, repeat.LLM_RUBRIC, question])
    fingerprint = hashlib.sha256(words.encode()).hexdigest()[:12]
    assert _WORDS_OF_POLICY_VERSION.get(POLICY_VERSION) == fingerprint, (
        f"The words are now {fingerprint}: measure them, raise POLICY_VERSION and map "
        "the new version to them."
    )


def test_the_supervisors_rubric_is_as_it_was_measured():
    """The comparison is a question of its own, so as not to change this one."""
    assert action_shadow.RUBRIC_VERSION == "57e043a1c5cd"


def test_only_a_rule_on_the_shell_is_one_on_every_command():
    assert [tool for tool in classified_tools() if is_shell(tool)] == ["bash_exec"]
    assert is_shell(f"{LOCAL_PC_SHELL}@sams-mac@")
    assert not is_shell("some_new_tool")
    assert not is_computer_use(f"{LOCAL_PC_SHELL}@sams-mac@")
    assert is_computer_use(f"{LOCAL_PC}:use@sams-mac@")
    assert not any(map(is_computer_use, classified_tools()))


def test_an_unclassified_tool_is_a_platform_edit():
    assert effect_for("some_new_tool") is Effect.PLATFORM
    assert verdict_for("ask_first", "some_new_tool") is Verdict.ASK
    assert verdict_for("auto", "some_new_tool") is Verdict.JUDGE


@pytest.mark.parametrize(
    "tool",
    ["connect_integration", "request_credential_grant", "resume_capability"],
)
def test_questions_to_the_user_and_completions_are_never_gated(tool):
    assert effect_for(tool) is Effect.UNGATED


@pytest.mark.parametrize("tool", ["run_capability", "run_agent"])
def test_a_run_without_a_subject_is_unreadable(tool):
    """Their subject decides; if resolving it is ever skipped, they ask."""
    assert effect_for(tool) is Effect.EXTERNAL


def test_retired_tool_names_are_gone():
    retired = {"run_block", "run_mcp_tool", "find_block", "get_mcp_guide"}
    assert retired & classified_tools() == set()


def test_reading_a_truncated_tool_result_is_a_read():
    from backend.copilot.sdk.tool_adapter import _READ_TOOL_NAME

    assert effect_for(_READ_TOOL_NAME) is Effect.READ


def test_the_strictest_mode_is_the_one_that_asks_most():
    assert strictest_mode("auto", "ask_first") == "ask_first"
    assert strictest_mode("unsupervised", "auto") == "auto"
    assert strictest_mode("unsupervised") == "unsupervised"
