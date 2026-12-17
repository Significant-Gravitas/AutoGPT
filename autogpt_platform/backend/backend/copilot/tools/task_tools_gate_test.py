"""The task tools are declared only while tasks are on, ``list_team_tasks``
only in Otto's chats, and never in the catalog every session searches."""

import pytest

from backend.copilot.capabilities.registry import get_registry
from backend.copilot.tools import (
    TOOL_REGISTRY,
    expert_tool_disabled_groups,
    get_available_tools,
    reachable_tool_names,
)

TASK_TOOLS = {"offer_next_step", "list_team_tasks"}


def _declared(*, expert_id: str | None, tasks_enabled: bool) -> set[str]:
    groups = expert_tool_disabled_groups(
        experts_enabled=True, expert_id=expert_id, tasks_enabled=tasks_enabled
    )
    return {
        tool["function"]["name"] for tool in get_available_tools(disabled_groups=groups)
    } | set(reachable_tool_names(disabled_groups=groups))


@pytest.mark.parametrize("expert_id", [None, "expert-a"])
def test_with_tasks_off_no_session_has_a_task_tool(expert_id):
    assert not TASK_TOOLS & _declared(expert_id=expert_id, tasks_enabled=False)


def test_with_tasks_on_otto_has_both():
    assert TASK_TOOLS <= _declared(expert_id=None, tasks_enabled=True)


def test_with_tasks_on_an_expert_offers_next_steps_but_never_reads_the_team():
    declared = _declared(expert_id="expert-a", tasks_enabled=True)

    assert "offer_next_step" in declared
    assert "list_team_tasks" not in declared


def test_the_catalog_never_lists_a_task_tool():
    assert not {f"tool:{name}" for name in TASK_TOOLS} & {
        entry.id for entry in get_registry().entries
    }


def test_the_catalog_files_the_handoff_tool_under_its_old_group():
    """Turns hide ``handoff_to_expert`` by its own group, but the catalog
    every session searches still files it with the expert tools, so its
    search tags and ranking read as they did before tasks."""
    entry = get_registry().get("tool:handoff_to_expert")

    assert entry is not None
    assert entry.tags == [
        "expert",
        "handoff",
        "experts",
        *TOOL_REGISTRY["handoff_to_expert"].search_keywords,
    ]
