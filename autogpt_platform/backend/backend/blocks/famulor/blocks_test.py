"""Block-level ``run()`` tests for paths the standard harness doesn't reach."""

from typing import Any
from unittest.mock import AsyncMock

import pytest

from backend.blocks.famulor._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.blocks.famulor._testdata import (
    TEST_ASSISTANT_ID,
    TEST_CALL,
    TEST_CALL_ID,
)
from backend.blocks.famulor._types import FamulorCallStarted
from backend.blocks.famulor.calls import (
    FamulorGetCallBlock,
    FamulorListCallsBlock,
    FamulorMakeCallBlock,
)


async def _run(block, **inputs) -> dict[str, list[Any]]:
    collected: dict[str, list[Any]] = {}
    async for name, value in block.run(
        block.input_schema(credentials=TEST_CREDENTIALS_INPUT, **inputs),
        credentials=TEST_CREDENTIALS,
    ):
        collected.setdefault(name, []).append(value)
    return collected


def test_make_call_is_marked_irreversible_and_external():
    block = FamulorMakeCallBlock()
    assert block.is_irreversible_action is True
    assert block.refuses_platform_credentials is True
    assert block.effect.value == "external"


def test_read_blocks_are_read_only():
    for block in (FamulorGetCallBlock(), FamulorListCallsBlock()):
        assert block.effect.value == "read"
        assert block.is_irreversible_action is False


async def test_make_call_reports_a_queued_call(monkeypatch: pytest.MonkeyPatch):
    block = FamulorMakeCallBlock()
    monkeypatch.setattr(
        block,
        "create_call",
        AsyncMock(
            return_value=FamulorCallStarted(queued=True, scheduled_callback_id="cb-1")
        ),
    )
    out = await _run(block, assistant_id=TEST_ASSISTANT_ID, to_number="+4930654321")
    assert out["queued"] == [True]
    assert out["call_id"] == [""]
    assert out["scheduled_callback_id"] == ["cb-1"]


async def test_get_call_in_progress_has_empty_summary(monkeypatch: pytest.MonkeyPatch):
    block = FamulorGetCallBlock()
    running = TEST_CALL.model_copy(
        update={"status": "in_progress", "summary": None, "duration_sec": None}
    )
    monkeypatch.setattr(block, "get_call", AsyncMock(return_value=(running, "")))
    out = await _run(block, call_id=TEST_CALL_ID)
    assert out["status"] == ["in_progress"]
    assert out["summary"] == [""]
    assert out["transcript"] == [""]
    assert out["duration_sec"] == [0]


async def test_list_calls_yields_each_call(monkeypatch: pytest.MonkeyPatch):
    block = FamulorListCallsBlock()
    second = TEST_CALL.model_copy(update={"id": "second"})
    monkeypatch.setattr(
        block, "list_calls", AsyncMock(return_value=([TEST_CALL, second], 12))
    )
    out = await _run(block)
    assert [c.id for c in out["call"]] == [TEST_CALL_ID, "second"]
    assert out["total"] == [12]
