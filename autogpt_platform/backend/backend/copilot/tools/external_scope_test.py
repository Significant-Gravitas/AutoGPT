"""Copilot tools called through the External API stay inside its organization.

The MCP server checks the ids a call names (`api/external/v2/mcp_tenancy.py`);
these pin what the tools find, list and create on their own.
"""

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from prisma.enums import APIKeyPermission

from backend.api.features.library.model import LibraryFolder
from backend.copilot.model import ChatSession
from backend.copilot.tools import TOOL_REGISTRY
from backend.copilot.tools.agent_generator.pipeline import fix_validate_and_save
from backend.copilot.tools.agent_output import AgentOutputTool, _run_visible
from backend.copilot.tools.agent_search import (
    _get_library_agent_by_id,
    _load_and_format_matched_agents,
    search_agents,
)
from backend.copilot.tools.create_agent import CreateAgentTool
from backend.copilot.tools.external_scope import (
    external_tenancy,
    external_tenant,
    graph_in_reach,
    in_tenant,
)
from backend.copilot.tools.helpers import require_guide_read, require_library_check
from backend.copilot.tools.list_agent_triggers import ListAgentTriggersTool
from backend.copilot.tools.manage_folders import CreateFolderTool, ListFoldersTool
from backend.copilot.tools.manage_presets import ListPresetsTool
from backend.copilot.tools.manage_schedules import _is_in_session_scope
from backend.copilot.tools.models import ErrorResponse
from backend.util.exceptions import NotAuthorizedError

USER = "user-1"


def _external(organization_id: str = "org-1") -> ChatSession:
    session = ChatSession.new(
        USER,
        dry_run=False,
        origin="automation",
        organization_id=organization_id,
        team_id="team-1",
    )
    session.external_caller = True
    return session


def _chat(organization_id: str = "org-1") -> ChatSession:
    return ChatSession.new(USER, dry_run=False, organization_id=organization_id)


def test_only_an_external_call_is_confined():
    assert external_tenant(_external()) == "org-1"
    assert external_tenancy(_external()) == ("org-1", "team-1")
    # A chat keeps every behaviour it had: the web app owns its org context.
    assert external_tenant(_chat()) is None
    assert external_tenancy(_chat()) == (None, None)


@pytest.mark.parametrize(
    "organization_id, tenant, visible",
    [
        ("org-1", "org-1", True),
        ("org-2", "org-1", False),
        # Untagged rows predate tagging and stay visible to their owner.
        (None, "org-1", True),
        ("org-2", None, True),
    ],
)
def test_in_tenant(organization_id: str | None, tenant: str | None, visible: bool):
    assert in_tenant(organization_id, tenant) is visible


@pytest.mark.parametrize(
    "session, tenant",
    [(_external(), "org-1"), (_chat(), None)],
    ids=["mcp call", "chat"],
)
@pytest.mark.parametrize("entry_id, in_reach", [("lib-1", True), (None, False)])
async def test_a_graph_filter_reads_only_the_callers_entry_id(
    session: ChatSession,
    tenant: str | None,
    entry_id: str | None,
    in_reach: bool,
):
    """An MCP call looks only in its organization; a chat anywhere. The lookup
    reads the id alone, archived entries included (see the library's
    `graph_lookup_db_test.py`), not the entry with its schedules."""
    lookup = AsyncMock(return_value=entry_id)
    with patch(
        "backend.copilot.tools.external_scope.library_db",
        return_value=MagicMock(get_library_agent_id_in_tenant=lookup),
    ):
        assert await graph_in_reach(USER, "graph-1", session) is in_reach

    lookup.assert_awaited_once_with(
        USER, "graph-1", organization_id=tenant, team_id_restriction=None
    )


async def test_a_graph_filter_of_a_credential_restricted_to_a_team_looks_there_alone():
    """Its call reaches that team's entries alone (`tenancy.reaches`)."""
    session = _external()
    session.external_team_id_restriction = "team-1"
    lookup = AsyncMock(return_value="lib-1")
    with patch(
        "backend.copilot.tools.external_scope.library_db",
        return_value=MagicMock(get_library_agent_id_in_tenant=lookup),
    ):
        assert await graph_in_reach(USER, "graph-1", session)

    lookup.assert_awaited_once_with(
        USER, "graph-1", organization_id="org-1", team_id_restriction="team-1"
    )


def test_an_external_call_needs_no_earlier_call_in_its_session():
    """Each MCP call gets a fresh session, so a history check could never pass."""
    assert require_guide_read(_external(), "create_agent") is None
    assert require_library_check(_external(), "create_agent") is None

    # The flag is what lets it through: the same fresh session in a chat asks.
    assert isinstance(require_guide_read(_chat(), "create_agent"), ErrorResponse)
    assert isinstance(require_library_check(_chat(), "create_agent"), ErrorResponse)


@pytest.mark.parametrize(
    "tool_name, args, needed",
    [
        ("create_agent", {"agent_json": {"nodes": [{"id": "n1"}]}}, []),
        (
            "create_agent",
            {"agent_json_ref": "workspace:///agent.json"},
            [APIKeyPermission.READ_FILES],
        ),
        # A string that isn't inline JSON is read as a file reference too.
        (
            "create_agent",
            {"agent_json": "@@agptfile:workspace:///agent.json"},
            [APIKeyPermission.READ_FILES],
        ),
        (
            "customize_agent",
            {"agent_json": {"nodes": [{"id": "n1"}]}, "library_agent_ids": ["a"]},
            [APIKeyPermission.READ_LIBRARY],
        ),
        (
            "edit_agent",
            {"agent_json_ref": "agent.json", "library_agent_ids": ["a"]},
            [APIKeyPermission.READ_FILES, APIKeyPermission.READ_LIBRARY],
        ),
        (
            "validate_agent_graph",
            {"agent_json_ref": "agent.json"},
            [APIKeyPermission.READ_FILES],
        ),
        (
            "find_library_agent",
            {"agent_id": "a", "write_graph_to": "graph.json"},
            [APIKeyPermission.WRITE_FILES],
        ),
        ("run_agent", {"library_agent_id": "a"}, []),
        (
            "run_agent",
            {"library_agent_id": "a", "cron": "0 9 * * *"},
            [APIKeyPermission.WRITE_SCHEDULE],
        ),
        (
            "run_agent",
            {"username_agent_slug": "someone/agent"},
            [APIKeyPermission.WRITE_LIBRARY],
        ),
    ],
)
def test_arguments_add_the_permission_for_what_they_make_the_tool_do(
    tool_name: str, args: dict[str, Any], needed: list[APIKeyPermission]
):
    assert TOOL_REGISTRY[tool_name].external_permissions(args) == needed


async def test_a_library_search_lists_only_the_organizations_agents():
    lib = MagicMock()
    lib.list_library_agents = AsyncMock(return_value=SimpleNamespace(agents=[]))

    with patch("backend.copilot.tools.agent_search.library_db", return_value=lib):
        # As find_library_agent passes them for an External API call: the
        # key's organization and team, and the tenant on top.
        await search_agents(
            query="emails",
            source="library",
            session_id="s",
            user_id=USER,
            organization_id="org-1",
            team_id="team-1",
            tenant="org-1",
        )

    kwargs = lib.list_library_agents.await_args.kwargs
    assert (kwargs["organization_id"], kwargs["team_id_restriction"]) == (
        "org-1",
        "team-1",
    )


@pytest.mark.parametrize(
    "lookup", ["get_library_agent_by_graph_id", "get_library_agent"]
)
async def test_an_agent_in_another_organization_is_not_found_by_id(lookup: str):
    lib = MagicMock()
    lib.get_library_agent_by_graph_id = AsyncMock(return_value=None)
    lib.get_library_agent = AsyncMock(return_value=None)
    setattr(
        lib, lookup, AsyncMock(return_value=SimpleNamespace(organization_id="org-2"))
    )

    with patch("backend.copilot.tools.agent_search.library_db", return_value=lib):
        assert await _get_library_agent_by_id(USER, "agent-1", "org-1") is None


async def test_a_similarity_match_in_another_organization_is_skipped():
    lib = MagicMock()
    lib.get_library_agent = AsyncMock(
        return_value=SimpleNamespace(organization_id="org-2")
    )

    with patch("backend.copilot.tools.agent_search.library_db", return_value=lib):
        found = await _load_and_format_matched_agents(
            [{"content_id": "agent-1", "combined_score": 0.9}], USER, "org-1"
        )

    assert found == []


@pytest.mark.parametrize(
    "organization_id, visible", [("org-1", True), ("org-2", False), (None, True)]
)
def test_a_run_is_visible_only_in_its_organization(
    organization_id: str | None, visible: bool
):
    run = MagicMock(expert_id=None, organization_id=organization_id)
    assert _run_visible(run, None, "org-1") is visible


async def test_run_outputs_of_an_agent_in_another_organization_are_not_found():
    lib = MagicMock()
    lib.get_library_agent = AsyncMock(
        return_value=SimpleNamespace(organization_id="org-2")
    )

    with patch("backend.copilot.tools.agent_output.library_db", return_value=lib):
        agent, miss = await AgentOutputTool()._resolve_agent(
            user_id=USER,
            agent_name=None,
            library_agent_id="agent-1",
            store_slug=None,
            tenant="org-1",
        )

    assert agent is None
    assert miss is not None
    assert miss.message == "Library workflow 'agent-1' not found"
    assert miss.error == "agent_not_found"


@pytest.mark.parametrize("external_caller", [True, False])
async def test_a_failed_agent_name_search_tells_an_external_caller_no_internals(
    external_caller: bool,
):
    lib = MagicMock()
    lib.list_library_agents = AsyncMock(
        side_effect=RuntimeError('relation "LibraryAgent" does not exist')
    )

    with patch("backend.copilot.tools.agent_output.library_db", return_value=lib):
        agent, miss = await AgentOutputTool()._resolve_agent(
            user_id=USER,
            agent_name="Mailer",
            library_agent_id=None,
            store_slug=None,
            tenant="org-1" if external_caller else None,
            external_caller=external_caller,
        )

    assert agent is None
    assert miss is not None
    assert ("LibraryAgent" in miss.message) is not external_caller


@pytest.mark.parametrize(
    "session, organization_id, in_scope",
    [
        (_external(), "org-1", True),
        (_external(), "org-2", False),
        # Graph schedules persisted before tagging carry "": they stay
        # personal, so an organization's caller does not see them.
        (_external(), "", False),
        # A chat is held to its own organization too.
        (_chat(), "org-2", False),
    ],
)
def test_schedule_tools_see_only_the_organizations_schedules(
    session: ChatSession, organization_id: str, in_scope: bool
):
    job = MagicMock(
        expert_id=None, organization_id=organization_id, team_id=session.team_id
    )
    assert _is_in_session_scope(job, session) is in_scope


async def test_listing_folders_lists_only_the_organizations():
    lib = MagicMock()
    lib.get_folder_tree = AsyncMock(return_value=[])
    lib.get_folder_agents_map = AsyncMock(return_value={})
    lib.get_root_agent_summaries = AsyncMock(return_value=[])

    with patch("backend.copilot.tools.manage_folders.library_db", return_value=lib):
        await ListFoldersTool()._execute(USER, _external(), include_agents=True)

    lib.get_folder_tree.assert_awaited_once_with(
        user_id=USER, organization_id="org-1", team_id_restriction="team-1"
    )
    lib.get_folder_agents_map.assert_awaited_once_with(USER, [], "org-1", "team-1")
    lib.get_root_agent_summaries.assert_awaited_once_with(USER, "org-1", "team-1")


async def test_an_agent_created_over_the_external_api_lands_in_its_organization():
    save = AsyncMock(return_value=ErrorResponse(message="stub", session_id=None))

    with (
        patch("backend.copilot.tools.create_agent.fix_validate_and_save", save),
        patch(
            "backend.copilot.tools.create_agent.fetch_library_agents",
            AsyncMock(return_value=None),
        ),
        patch(
            "backend.copilot.tools.create_agent.install_saved_agent",
            AsyncMock(side_effect=lambda _user, _session, saved: saved),
        ),
    ):
        await CreateAgentTool()._execute(
            USER, _external(), agent_json={"nodes": [{"id": "n1"}], "links": []}
        )

    assert save.await_args.kwargs["organization_id"] == "org-1"
    assert save.await_args.kwargs["team_id"] == "team-1"


@pytest.mark.parametrize(
    "error, external_caller, shown",
    [
        (
            RuntimeError('insert on "AgentGraph" violates a key'),
            True,
            "an internal error",
        ),
        (RuntimeError('insert on "AgentGraph" violates a key'), False, "violates"),
        (
            NotAuthorizedError("Graph #g has versions by another user"),
            True,
            "another user",
        ),
    ],
    ids=["internal-external", "internal-chat", "written-for-the-caller"],
)
async def test_a_failed_save_tells_an_external_caller_only_what_was_written_for_it(
    error: Exception, external_caller: bool, shown: str
):
    """A database error's text names tables and constraints; AutoPilot's model
    reads it to recover, an External API client gets none of it."""
    validator = MagicMock(errors=[])
    validator.validate.return_value = (True, None)
    with (
        patch(
            "backend.copilot.tools.agent_generator.pipeline.save_agent_to_library",
            AsyncMock(side_effect=error),
        ),
        patch(
            "backend.copilot.tools.agent_generator.pipeline.get_blocks_as_dicts",
            return_value=[],
        ),
        patch(
            "backend.copilot.tools.agent_generator.pipeline.AgentValidator",
            return_value=validator,
        ),
    ):
        result = await fix_validate_and_save(
            {"name": "Mailer", "nodes": [], "links": []},
            user_id=USER,
            session_id="session-1",
            external_caller=external_caller,
        )

    assert isinstance(result, ErrorResponse)
    assert shown in result.message
    assert shown in str(result.details)
    if external_caller and shown == "an internal error":
        assert "AgentGraph" not in result.model_dump_json()


async def test_a_folder_created_over_the_external_api_lands_in_its_organization():
    now = datetime.now(UTC)
    lib = MagicMock()
    lib.create_folder = AsyncMock(
        return_value=LibraryFolder(
            id="folder-1", user_id=USER, name="Reports", created_at=now, updated_at=now
        )
    )

    with patch("backend.copilot.tools.manage_folders.library_db", return_value=lib):
        await CreateFolderTool()._execute(USER, _external(), name="Reports")

    kwargs = lib.create_folder.await_args.kwargs
    assert (kwargs["organization_id"], kwargs["team_id"]) == ("org-1", "team-1")


async def test_an_external_caller_gets_no_internal_error_detail():
    """AutoPilot's model reads the detail to recover; a client gets none."""
    failing = AsyncMock(side_effect=RuntimeError("query engine is not connected"))

    with patch.object(ListFoldersTool, "_execute", failing):
        external = await ListFoldersTool().execute(USER, _external(), tool_call_id="t")
        chat = await ListFoldersTool().execute(USER, _chat(), tool_call_id="t")

    assert "query engine" not in str(external.output)
    assert "query engine" in str(chat.output)


# A chat lists its own organization's presets as well (its saved scope).
@pytest.mark.parametrize(
    "session, tenant", [(_external(), "org-1"), (_chat(), "org-1")]
)
async def test_presets_are_listed_in_the_external_call_s_organization(
    session: ChatSession, tenant: str | None
):
    library = MagicMock()
    library.list_presets = AsyncMock(
        return_value=SimpleNamespace(
            presets=[], pagination=SimpleNamespace(total_items=0)
        )
    )

    with patch("backend.copilot.tools.manage_presets.library_db", return_value=library):
        await ListPresetsTool()._execute(user_id=USER, session=session)

    assert library.list_presets.await_args.kwargs["organization_id"] == tenant


async def test_an_external_call_lists_only_its_organization_s_triggers():
    library = MagicMock()
    library.get_library_agent = AsyncMock(
        return_value=SimpleNamespace(
            graph_id="g", organization_id="org-1", team_id="team-1"
        )
    )
    library.list_trigger_agents = AsyncMock(
        return_value=[_trigger_agent("mine", "org-1"), _trigger_agent("other", "org-2")]
    )
    library.list_presets = AsyncMock(return_value=SimpleNamespace(presets=[]))

    with patch(
        "backend.copilot.tools.list_agent_triggers.library_db", return_value=library
    ):
        result = await ListAgentTriggersTool()._execute(
            user_id=USER, session=_external(), library_agent_id="lib-1"
        )

    assert [t.id for t in result.triggers] == ["mine"]
    assert library.list_presets.await_args.kwargs["organization_id"] == "org-1"


def _trigger_agent(agent_id: str, organization_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=agent_id,
        name=agent_id,
        description="",
        graph_id="g-" + agent_id,
        is_scheduled=False,
        next_scheduled_run=None,
        organization_id=organization_id,
    )
