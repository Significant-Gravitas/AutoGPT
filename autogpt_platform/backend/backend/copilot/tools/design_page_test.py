from unittest.mock import AsyncMock, patch

import pytest

from backend.api.features.pages.resolved import PageLatestResult, ResolvedPage, RowRun
from backend.api.features.pages.sources import PageSources
from backend.copilot.gate.policy import Effect, effect_for
from backend.copilot.gate.subject import NO_OP
from backend.copilot.model import ChatSession
from backend.copilot.tools.render_ui_models import TableBlock

from . import flag_disabled_tools, get_available_tools
from .design_page import (
    DESIGN_PAGE_TOOL,
    DesignPageTool,
    PageResponse,
    pages_disabled_tools,
)

_FLAG = "backend.copilot.tools.design_page.is_feature_enabled"


def _session(**metadata: object) -> ChatSession:
    session = ChatSession.new(user_id="user-1", dry_run=False)
    return session.model_copy(
        update={"metadata": session.metadata.model_copy(update=metadata)}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "flag_on,metadata,hidden",
    [
        (False, {}, True),
        (True, {}, False),
        (True, {"source_platform": "discord"}, True),
        (True, {"text_only_result": True}, True),
    ],
    ids=["flag off", "flag on", "chat platform", "text-only caller"],
)
async def test_the_tool_is_offered_only_where_its_card_is_seen(
    flag_on: bool, metadata: dict[str, object], hidden: bool
) -> None:
    with patch(_FLAG, AsyncMock(return_value=flag_on)):
        disabled = await pages_disabled_tools(_session(**metadata))

    assert (DESIGN_PAGE_TOOL in disabled) is hidden


@pytest.mark.asyncio
async def test_a_preview_asks_nothing_and_a_save_is_a_platform_edit() -> None:
    tool = DesignPageTool()
    session = _session()

    preview = await tool.gate_subject("user-1", session, {"page": {}})
    save = await tool.gate_subject("user-1", session, {"page": {}, "save": True})

    assert preview == NO_OP
    assert save is None
    assert effect_for(DESIGN_PAGE_TOOL) is Effect.PLATFORM


@pytest.mark.asyncio
async def test_with_the_flag_off_a_turn_declares_exactly_what_dev_declares() -> None:
    """The page tool costs a flag-off turn nothing: its tool list is the one
    the registry gives without the tool."""
    session = _session()
    with patch(_FLAG, AsyncMock(return_value=False)):
        hidden = await flag_disabled_tools(session)
    without_the_tool = get_available_tools(disabled_tools=hidden | {DESIGN_PAGE_TOOL})

    assert get_available_tools(disabled_tools=hidden) == without_the_tool
    with patch(_FLAG, AsyncMock(return_value=True)):
        hidden_flag_on = await flag_disabled_tools(session)
    names = {
        t["function"]["name"]
        for t in get_available_tools(disabled_tools=hidden_flag_on)
    }
    assert DESIGN_PAGE_TOOL in names


@pytest.mark.asyncio
async def test_long_tables_are_cut_so_the_card_still_gets_its_page() -> None:
    page = ResolvedPage(
        title="Research", sections=[_long_result(0), _long_result(1, unshown=30)]
    )
    # Each section's shortest size is held back for those after it, so eight fit too.
    crowded = page.model_copy(update={"sections": [_long_result(i) for i in range(8)]})
    request = {"title": "Research", "sections": [{"kind": "text", "body": "Hi"}]}
    design = "backend.copilot.tools.design_page"

    with (
        patch(_FLAG, AsyncMock(return_value=True)),
        patch(f"{design}.check", AsyncMock(return_value=(PageSources(), []))),
        patch(f"{design}.resolve_page", AsyncMock(side_effect=[page, crowded])),
        patch(
            "backend.copilot.tools.base._persist_and_summarize",
            AsyncMock(return_value="stored"),
        ) as stored,
    ):
        result = await DesignPageTool().execute("user-1", _session(), "1", page=request)
        eight = await DesignPageTool().execute("user-1", _session(), "2", page=request)

    stored.assert_not_awaited()
    assert isinstance(eight.output, str)
    eight_page = PageResponse.model_validate_json(eight.output).page
    assert eight_page is not None and len(eight_page.sections) == 8
    assert isinstance(result.output, str)
    response = PageResponse.model_validate_json(result.output)
    assert response.clipped and "shortened" in response.message
    assert response.page is not None
    shown, logged = [], []
    for section in response.page.sections:
        assert isinstance(section, PageLatestResult)
        (table,), (row_run,) = section.blocks, section.row_runs
        assert isinstance(table, TableBlock)
        assert row_run.values == [f"v{r}" for r in range(len(table.rows))]
        shown.append(len(table.rows))
        logged.append(len(section.other_outputs["log"]))
    # The budget is charged in page order, so the later section gives up rows.
    assert shown[0] == 20 and 1 <= shown[1] < 20
    assert logged[0] == 0 and 0 < logged[1] < 30


def _long_result(index: int, unshown: int = 0) -> PageLatestResult:
    """A table of 20 rows of six 200-character cells, with a row button, and
    *unshown* 2,000-character values of an output no card shows."""
    rows = [[f"{r:02d}" + "x" * 198] * 6 for r in range(20)]
    return PageLatestResult(
        kind="latest_result",
        index=index,
        library_agent_id="lib-1",
        workflow_name="Research",
        blocks=[TableBlock(type="table", columns=["a"] * 6, rows=rows)],
        row_runs=[
            RowRun(
                block_index=0,
                label="Open",
                library_agent_id="lib-1",
                graph_id="g1",
                graph_version=1,
                input="id",
                values=[f"v{r}" for r in range(20)],
            )
        ],
        other_outputs={"log": ["y" * 2_000] * unshown},
    )
