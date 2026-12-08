"""``context_after_compaction`` hands the SessionStart hook its parts and
logs what it had to cut."""

import logging
import re
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.copilot.context_blocks import ContextBlock, render_context_blocks

from . import first_turn_context
from .after_compaction import (
    AFTER_COMPACTION_MAX_PARTS,
    AFTER_COMPACTION_PART_BUDGET,
    utf16_len,
)
from .after_compaction_test import _block, _skills_block
from .first_turn_context import AFTER_COMPACTION_LEAD, context_after_compaction


class TestContextAfterCompaction:
    """``context_after_compaction`` hands the hook parts and says when it cut."""

    async def _parts(
        self,
        blocks: list[ContextBlock],
        hidden_tools: frozenset[str] = frozenset(),
    ) -> list[str]:
        with patch(
            "backend.copilot.sdk.first_turn_context.rebuild_first_turn_context",
            AsyncMock(return_value=blocks),
        ):
            return await context_after_compaction(
                MagicMock(),
                "u1",
                env_ctx="working_dir: /tmp/copilot-x",
                hidden_tools=hidden_tools,
                log_prefix="[test]",
            )

    @pytest.mark.asyncio
    async def test_fitting_context_goes_out_whole(self, caplog):
        blocks = [_skills_block(3), _block("user_context", 400)]

        with caplog.at_level(logging.INFO, logger=first_turn_context.__name__):
            parts = await self._parts(blocks)

        assert parts == [AFTER_COMPACTION_LEAD + render_context_blocks(blocks)]
        (record,) = [r for r in caplog.records if r.name == first_turn_context.__name__]
        assert record.levelno == logging.INFO
        assert re.search(r"rebuild_ms=\d+", record.getMessage())

    @pytest.mark.asyncio
    async def test_a_cut_is_logged_with_its_sizes(self, caplog):
        blocks = [
            _skills_block(150),
            *(_block("team_context", 9_000) for _ in range(4)),
            _block("user_context", 300),
        ]

        with caplog.at_level(logging.WARNING):
            parts = await self._parts(blocks)

        assert 1 <= len(parts) <= AFTER_COMPACTION_MAX_PARTS
        assert all(utf16_len(p) <= AFTER_COMPACTION_PART_BUDGET for p in parts)
        assert parts[0].startswith(AFTER_COMPACTION_LEAD)
        (record,) = caplog.records
        assert record.levelno == logging.WARNING
        message = record.getMessage()
        delivered = sum(utf16_len(p) for p in parts)
        rebuilt = utf16_len(AFTER_COMPACTION_LEAD + render_context_blocks(blocks))
        assert f"{delivered} of {rebuilt} chars in {len(parts)} parts" in message
        assert "dropped=['team_context'" in message
        assert "shortened=['available_skills']" in message
        assert re.search(r"rebuild_ms=\d+", message)

    @pytest.mark.asyncio
    async def test_a_hidden_listing_tool_is_not_pointed_at(self, caplog):
        user = _block("user_context", 300)

        with caplog.at_level(logging.WARNING):
            parts = await self._parts(
                [_skills_block(150), user], frozenset({"list_skills"})
            )

        assert parts == [AFTER_COMPACTION_LEAD + user.text]
        (record,) = caplog.records
        assert "dropped=['available_skills']" in record.getMessage()

    @pytest.mark.asyncio
    async def test_nothing_rebuilt_sends_nothing(self):
        assert await self._parts([]) == []

    @pytest.mark.asyncio
    async def test_a_failed_rebuild_sends_nothing_and_says_so(self, caplog):
        with (
            patch(
                "backend.copilot.sdk.first_turn_context.rebuild_first_turn_context",
                AsyncMock(side_effect=RuntimeError("db down")),
            ),
            caplog.at_level(logging.ERROR),
        ):
            parts = await context_after_compaction(
                MagicMock(),
                "u1",
                env_ctx="",
                hidden_tools=frozenset(),
                log_prefix="[test]",
            )

        assert parts == []
        (record,) = caplog.records
        assert "Could not rebuild the first-turn context" in record.getMessage()
        assert re.search(r"rebuild_ms=\d+", record.getMessage())
