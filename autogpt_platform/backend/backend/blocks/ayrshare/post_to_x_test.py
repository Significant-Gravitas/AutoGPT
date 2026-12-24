"""Posting to X through Ayrshare is switched off; the native X block covers X.

A saved workflow that has the block still opens in the builder, and running it
stops with a message that names the block to use instead.
"""

from unittest.mock import MagicMock

import pytest

from backend.api.features.builder.db import get_block_by_id
from backend.blocks.ayrshare.post_to_x import PostToXBlock
from backend.copilot.capabilities.sources.blocks import block_entries
from backend.copilot.tools.helpers import prepare_block_for_execution
from backend.copilot.tools.models import ErrorResponse
from backend.data.graph import BaseGraph, GraphModel, Node
from backend.util.exceptions import BlockDisabledError

X_BLOCK_ID = PostToXBlock().id
REPLACEMENT = '"Twitter Post Tweet"'


def test_the_block_is_switched_off() -> None:
    assert PostToXBlock().disabled is True


def test_a_saved_workflow_with_it_still_loads_in_the_builder() -> None:
    # The builder reads a saved workflow's blocks by ID (/blocks/batch).
    info = get_block_by_id(X_BLOCK_ID)

    assert info is not None and info.id == X_BLOCK_ID


@pytest.mark.parametrize("for_run", [True, False])
def test_running_or_saving_a_workflow_with_it_names_the_replacement(
    for_run: bool,
) -> None:
    graph = BaseGraph(
        name="Post the news",
        description="",
        nodes=[Node(id="post", block_id=X_BLOCK_ID)],
    )

    with pytest.raises(BlockDisabledError) as raised:
        GraphModel._validate_graph_get_errors(graph, for_run=for_run)

    assert raised.value.block_id == X_BLOCK_ID
    assert str(raised.value).startswith('The "Post To X" step is switched off')
    assert REPLACEMENT in str(raised.value)


def test_otto_search_does_not_offer_it() -> None:
    # The same catalogue with switched-off blocks kept, so the check can fail.
    assert f"block:{X_BLOCK_ID}" in {
        entry.id for entry in block_entries(include_disabled=True)
    }
    assert f"block:{X_BLOCK_ID}" not in {entry.id for entry in block_entries()}


@pytest.mark.asyncio
async def test_otto_running_it_by_id_is_refused_with_the_replacement() -> None:
    result = await prepare_block_for_execution(
        block_id=X_BLOCK_ID,
        input_data={"post": "hello"},
        user_id="user-1",
        session=MagicMock(),
        session_id="session-1",
        dry_run=False,
    )

    assert isinstance(result, ErrorResponse)
    assert REPLACEMENT in result.message
