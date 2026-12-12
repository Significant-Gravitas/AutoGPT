"""Both engines hand the Expert the ``<expert_task>`` block on every turn,
beside ``<budget_status>``, and never write it into what the chat keeps."""

import ast
import inspect
import textwrap
from unittest.mock import AsyncMock

import pytest

from backend.copilot.baseline.service_unit_test import (
    _BASELINE,
    _baseline_session,
    _refresh_nothing,
    _run_baseline_turn,
)

BLOCK = '<expert_task>\nTask: "Send the March invoices"\n</expert_task>\n\n'


def _stream_sources() -> dict[str, str]:
    from backend.copilot.baseline.service import stream_chat_completion_baseline
    from backend.copilot.sdk.service import (
        _apply_building_mode_restart,
        stream_chat_completion_sdk,
    )

    return {
        "baseline": inspect.getsource(stream_chat_completion_baseline),
        "sdk": inspect.getsource(stream_chat_completion_sdk),
        "sdk restart": inspect.getsource(_apply_building_mode_restart),
    }


@pytest.mark.parametrize("engine", ["baseline", "sdk", "sdk restart"])
def test_every_identity_the_engines_build_knows_whether_tasks_are_on(
    engine: str,
) -> None:
    """With tasks on, the Expert's standing work offers a finished task's
    repeat through ``offer_next_step``; a prompt built without the flag would
    give it the older way too."""
    tree = ast.parse(textwrap.dedent(_stream_sources()[engine]))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "build_expert_identity_suffix"
    ]
    assert calls
    for call in calls:
        assert [ast.unparse(k.value) for k in call.keywords if k.arg == "tasks_on"] == [
            "tasks_on"
        ]


@pytest.mark.parametrize("engine", ["baseline", "sdk"])
def test_both_engines_add_the_block_to_the_turns_budget_line(engine: str) -> None:
    """Riding ``budget_status`` puts it on every turn, retries included, and
    out of the variable the transcript records (``budget_signal_test``)."""
    tree = ast.parse(textwrap.dedent(_stream_sources()[engine]))
    added = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AugAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "budget_status"
        and "build_task_block(" in ast.unparse(node.value)
    ]
    assert len(added) == 1


@pytest.mark.parametrize("engine", ["baseline", "sdk"])
def test_no_turn_kind_skips_the_block(engine: str) -> None:
    """Scheduled turns, wakes and "Keep going" are not user messages; the
    block must not sit under a branch that asks."""
    tree = ast.parse(textwrap.dedent(_stream_sources()[engine]))
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        if "is_user_message" not in ast.unparse(node.test):
            continue
        body = "".join(ast.unparse(child) for child in node.body + node.orelse)
        assert "build_task_block(" not in body


@pytest.mark.asyncio
async def test_a_turn_no_person_started_still_reads_the_task():
    session = _baseline_session("Send the invoices", "On it.", "carry on")

    turn = await _run_baseline_turn(
        session,
        first_block=None,
        refresh=_refresh_nothing,
        is_user_message=False,
        extra=[
            (f"{_BASELINE}.build_task_block", dict(new=AsyncMock(return_value=BLOCK)))
        ],
    )

    last_user = next(m for m in reversed(turn.sent[0]) if m["role"] == "user")
    assert str(last_user["content"]).startswith(BLOCK)
    assert turn.model_input().count("<expert_task>") == 1
    assert all("<expert_task>" not in content for content in turn.stored())
    assert b"<expert_task>" not in turn.uploaded()


@pytest.mark.asyncio
async def test_with_tasks_off_the_model_reads_no_task():
    session = _baseline_session("Send the invoices")

    turn = await _run_baseline_turn(session, first_block=None, refresh=_refresh_nothing)

    assert "<expert_task>" not in turn.model_input()
