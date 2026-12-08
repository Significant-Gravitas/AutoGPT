"""The real renderers' blocks fit the re-send after a compaction: they lose
whole entries, keep their closing lines, and a block whose entries no tool
lists again is left out whole."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.api.features.experts.models import (
    PROTECTED_SOUL_RULES,
    Expert,
    ExpertRoutine,
    ExpertWorkflowRef,
)
from backend.copilot.context_blocks import ContextBlock
from backend.copilot.expert_context import (
    OWNED_BLOCK_TAGS,
    _routines_block,
    render_expert_workflows_block,
    render_team_context,
)
from backend.copilot.tools import TOOL_REGISTRY

from .after_compaction import (
    _ITEM_LISTS,
    _PRIORITY,
    AFTER_COMPACTION_PART_BUDGET,
    fit_after_compaction,
    shorten_block,
    utf16_len,
)
from .after_compaction_test import _LEAD, _block


def _expert(index: int, *, workflows: int = 1) -> Expert:
    return Expert(
        id=f"exp-{index}",
        name=f"Expert {index}",
        avatar_url=None,
        role="Specialist",
        tagline=None,
        bio=None,
        skills=[],
        identity="You are a specialist.",
        voice_preferences="Direct.",
        boundaries="Ask first.",
        protected_soul_rules=list(PROTECTED_SOUL_RULES),
        is_template=False,
        source_template_id=None,
        is_archived=False,
        workflows=[
            ExpertWorkflowRef(
                id=f"wf-{index}-{w}",
                store_listing_version_id="slv-1",
                library_agent_id=f"la-{w}",
                graph_id=f"graph-{w}",
                name=f"Workflow {w}",
                description=f"First line of {w}\nsecond line of {w}",
            )
            for w in range(workflows)
        ],
    )


def _routine(index: int, source: str) -> ExpertRoutine:
    return ExpertRoutine(
        id=f"routine-{index}",
        expert_id=None,
        title=f"Routine {index}\nwith a second line",
        prompt="Read the week ahead.",
        crons=["0 8 * * 1"],
        source=source,
        enabled=False,
    )


async def _routines(source: str) -> ContextBlock | None:
    db = MagicMock()
    db.list_routines = AsyncMock(return_value=[_routine(i, source) for i in range(40)])
    with patch("backend.copilot.expert_context.experts_db", return_value=db):
        return await _routines_block("user-1", None)


def test_the_hiring_roster_is_not_shortened():
    # Its items are templates to hire, which `list_team` does not list.
    hiring = render_team_context(
        [],
        hiring_roster=[_expert(i) for i in range(400)],
    )
    assert hiring is not None
    assert utf16_len(hiring.text) > AFTER_COMPACTION_PART_BUDGET
    session = _block("session_context", 200)

    fitted = fit_after_compaction(_LEAD, [hiring, session])

    assert fitted.dropped == ["team_context"]
    assert fitted.shortened == []
    assert fitted.parts == [_LEAD + session.text]


class TestRenderedBlocksShorten:
    """The real renderers' blocks lose whole items and keep their last line,
    even when an item's text runs over several lines."""

    @staticmethod
    def _shorten(block: ContextBlock) -> list[str]:
        short = shorten_block(block, utf16_len(block.text) // 2)
        assert short is not None
        return short.text.split("\n")

    @pytest.mark.parametrize("exclude_expert_id", [None, "exp-0"])
    def test_team_roster(self, exclude_expert_id):
        experts = [_expert(i) for i in range(40)]
        rendered = render_team_context(
            experts,
            exclude_expert_id=exclude_expert_id,
        )
        assert rendered is not None

        lines = self._shorten(rendered)

        assert rendered.text.split("\n")[-4] == lines[-4]
        assert lines[-5].endswith("call `tool:list_team` for the full roster.")
        assert lines[-6].startswith("- Expert ")

    def test_expert_workflows(self):
        rendered = render_expert_workflows_block(_expert(0, workflows=40))

        lines = self._shorten(rendered)

        assert lines[-4].startswith("If the user skips or declines")
        assert rendered.text.split("\n")[-4] == lines[-4]
        assert lines[-5].endswith("call `tool:list_expert_workflows` for all of them.")
        # The last kept workflow is whole: both lines of its description.
        assert lines[-6].startswith("second line of ")
        assert lines[-7].startswith("- Workflow ")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("source", ["TEMPLATE", "OWNER"])
    async def test_routines(self, source):
        rendered = await _routines(source)
        assert rendered is not None

        lines = self._shorten(rendered)

        closing = next(
            i for i, line in enumerate(lines) if line.endswith("for all of them.")
        )
        assert lines[closing].endswith("call `tool:list_routines` for all of them.")
        assert lines[closing - 1].startswith("with a second line (id: routine-")
        if source == "TEMPLATE":
            assert "Routines marked (proposal) are offers" in "\n".join(lines)


def test_the_fitter_names_real_block_tags_and_listing_tools():
    """A renamed block would drop to the lowest priority, and a renamed listing
    tool would leave the model a pointer to a tool that does not exist."""
    # ``<expert_identity>`` is in the system prompt, not the first message.
    message_tags = set(OWNED_BLOCK_TAGS) - {"expert_identity"}

    assert message_tags <= set(_PRIORITY)
    assert set(_ITEM_LISTS) <= set(_PRIORITY)
    assert {item.tool for item in _ITEM_LISTS.values()} <= set(TOOL_REGISTRY)
