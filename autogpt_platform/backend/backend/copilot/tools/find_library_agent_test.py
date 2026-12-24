"""Tests for FindLibraryAgentTool, especially the create-time similarity mode."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.copilot.model import ChatSession
from backend.copilot.tools.expert_scope import ExpertWorkflowScope
from backend.copilot.tools.find_library_agent import FindLibraryAgentTool
from backend.copilot.tools.models import (
    AgentInfo,
    AgentsFoundResponse,
    ErrorResponse,
    NoResultsResponse,
)
from backend.util.exceptions import DatabaseError

from ._test_data import make_session

_TEST_USER_ID = "test-user-find-library-agent"


@pytest.fixture
def tool():
    return FindLibraryAgentTool()


@pytest.fixture
def session():
    return make_session(_TEST_USER_ID)


def _mock_library_agent(library_id: str, name: str, description: str = ""):
    """Build a mock LibraryAgent with the fields _library_agent_to_info reads."""
    agent = MagicMock()
    agent.id = library_id
    agent.name = name
    agent.description = description
    agent.creator_name = "test-creator"
    status = MagicMock()
    status.value = "ready"
    agent.status = status
    agent.can_access_graph = True
    agent.has_external_trigger = False
    agent.new_output = False
    agent.graph_id = f"graph-{library_id}"
    agent.graph_version = 1
    agent.organization_id = None
    agent.team_id = None
    agent.input_schema = {}
    agent.output_schema = {}
    agent.trigger_setup_info = None
    return agent


@pytest.mark.asyncio
async def test_for_creation_returns_hybrid_ranked_results(tool, session):
    """for_creation=true delegates to hybrid_search_library_agents and
    sets match_score on each returned AgentInfo (no description mutation)."""
    match_a = {"content_id": "lib-a", "combined_score": 0.91, "relevance": 0.91}
    match_b = {"content_id": "lib-b", "combined_score": 0.72, "relevance": 0.72}

    lib_db = MagicMock()
    lib_db.get_library_agent = AsyncMock(
        side_effect=[
            _mock_library_agent("lib-a", "Email Summariser", "summarises emails"),
            _mock_library_agent("lib-b", "Inbox Triage", "triages inbox"),
        ]
    )

    with (
        patch(
            "backend.copilot.tools.agent_search.hybrid_search_library_agents",
            new=AsyncMock(return_value=[match_a, match_b]),
        ),
        patch(
            "backend.copilot.tools.agent_search.library_db",
            return_value=lib_db,
        ),
    ):
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            for_creation=True,
            goal_summary="summarise my emails",
        )

    assert isinstance(result, AgentsFoundResponse)
    assert result.count == 2
    assert result.agents[0].match_score == 0.91
    assert result.agents[1].match_score == 0.72
    # Description must NOT be mutated with a "[N% match]" prefix anymore.
    assert "match]" not in result.agents[0].description
    assert "match]" not in result.agents[1].description
    # Message should steer the LLM and reference the new field name.
    assert "library_check_ack" in result.message
    assert "match_score" in result.message


@pytest.mark.asyncio
async def test_for_creation_no_matches_returns_no_results(tool, session):
    """When the hybrid search returns nothing, the tool tells the LLM it
    may proceed with create_agent + library_check_ack=true."""
    with patch(
        "backend.copilot.tools.agent_search.hybrid_search_library_agents",
        new=AsyncMock(return_value=[]),
    ):
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            for_creation=True,
            goal_summary="some niche thing",
        )

    assert isinstance(result, NoResultsResponse)
    assert "library_check_ack" in result.message


@pytest.mark.asyncio
async def test_for_creation_without_goal_summary_soft_fails(tool, session):
    """for_creation=true with no goal_summary returns a NoResultsResponse
    (not an ErrorResponse) so the chat UI doesn't render "Error finding
    agents" — the gate is still satisfied because the tool was called."""
    result = await tool._execute(
        user_id=_TEST_USER_ID,
        session=session,
        for_creation=True,
    )
    assert isinstance(result, NoResultsResponse)
    assert "goal_summary" in result.message
    assert "library_check_ack" in result.message


@pytest.mark.asyncio
async def test_for_creation_does_not_fall_back_to_query(tool, session):
    """``query`` must NOT substitute for a missing ``goal_summary`` when
    ``for_creation=true``. Falling back would let the search succeed
    while the create_agent gate validator (which only accepts a non-empty
    ``goal_summary``) rejects, forcing the LLM into a retry loop. Sentry
    flagged this MEDIUM-severity misalignment on find_library_agent.py:83.
    """
    with patch(
        "backend.copilot.tools.agent_search.hybrid_search_library_agents",
        new=AsyncMock(return_value=[]),
    ) as mock_search:
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            for_creation=True,
            query="summarise my emails",
        )

    mock_search.assert_not_awaited()
    assert isinstance(result, NoResultsResponse)
    assert "goal_summary" in result.message


@pytest.mark.asyncio
async def test_for_creation_db_error_soft_fails(tool, session):
    """A DatabaseError from the hybrid search degrades to NoResults so the
    UI stays clean and the LLM can proceed."""
    with patch(
        "backend.copilot.tools.agent_search.hybrid_search_library_agents",
        new=AsyncMock(side_effect=DatabaseError("connection refused")),
    ):
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            for_creation=True,
            goal_summary="email summary agent",
        )
    assert isinstance(result, NoResultsResponse)
    assert "library_check_ack" in result.message


@pytest.mark.asyncio
async def test_for_creation_unexpected_error_soft_fails(tool, session):
    """Any other exception from hybrid search also degrades to NoResults."""
    with patch(
        "backend.copilot.tools.agent_search.hybrid_search_library_agents",
        new=AsyncMock(side_effect=RuntimeError("embedding API down")),
    ):
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            for_creation=True,
            goal_summary="email summary agent",
        )
    assert isinstance(result, NoResultsResponse)
    assert "library_check_ack" in result.message


@pytest.mark.asyncio
async def test_default_mode_still_uses_substring_search(tool, session):
    """Without for_creation, the tool falls back to the existing
    substring-search path via search_agents."""
    with patch(
        "backend.copilot.tools.find_library_agent.search_agents",
        new=AsyncMock(return_value=NoResultsResponse(message="ok")),
    ) as mock_search:
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            query="email",
        )

    assert isinstance(result, NoResultsResponse)
    mock_search.assert_awaited_once()
    assert mock_search.call_args.kwargs["source"] == "library"
    assert mock_search.call_args.kwargs["query"] == "email"


@pytest.mark.asyncio
async def test_agent_id_resolves_by_direct_lookup(tool, session):
    """agent_id resolves to a single agent via direct by-id lookup."""
    lib_db = MagicMock()
    lib_db.get_library_agent_by_graph_id = AsyncMock(return_value=None)
    lib_db.get_library_agent = AsyncMock(
        return_value=_mock_library_agent("lib-1", "Weather Bot")
    )

    with patch(
        "backend.copilot.tools.agent_search.library_db",
        return_value=lib_db,
    ):
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_id="lib-1",
        )

    assert isinstance(result, AgentsFoundResponse)
    assert result.count == 1
    assert result.agents[0].id == "lib-1"
    assert result.agents[0].name == "Weather Bot"


@pytest.mark.asyncio
async def test_agent_id_missing_is_an_error(tool, session):
    """An agent_id that resolves to nothing is an error, as an unknown id is in
    every tool — never a fuzzy name-search fallback."""
    lib_db = MagicMock()
    lib_db.get_library_agent_by_graph_id = AsyncMock(return_value=None)
    lib_db.get_library_agent = AsyncMock(return_value=None)

    with patch(
        "backend.copilot.tools.agent_search.library_db",
        return_value=lib_db,
    ):
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_id="does-not-exist",
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "agent_not_found"


@pytest.mark.asyncio
async def test_agent_id_does_not_fall_back_to_query_search(tool, session):
    """When agent_id is provided, the substring search path is never taken —
    a missing id must not silently degrade into a fuzzy name search."""
    lib_db = MagicMock()
    lib_db.get_library_agent_by_graph_id = AsyncMock(return_value=None)
    lib_db.get_library_agent = AsyncMock(return_value=None)
    list_all = AsyncMock()

    with (
        patch(
            "backend.copilot.tools.agent_search.library_db",
            return_value=lib_db,
        ),
    ):
        lib_db.list_library_agents = list_all
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_id="does-not-exist",
            query="weather",
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "agent_not_found"
    list_all.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_user_returns_error(tool, session):
    """An unauthenticated by-id lookup is an error, not a search."""
    result = await tool._execute(
        user_id=None,
        session=session,
        agent_id="lib-1",
    )

    assert isinstance(result, ErrorResponse)


def _write_graph_patches(lib_db, graph_json):
    """Patches for the agent_id + write_graph_to flow."""
    mock_record = MagicMock()
    mock_record.path = "/agent.json"
    mock_manager = MagicMock()
    mock_manager.write_file = AsyncMock(return_value=mock_record)
    return (
        mock_manager,
        patch("backend.copilot.tools.agent_search.library_db", return_value=lib_db),
        patch(
            "backend.copilot.tools.find_library_agent.get_agent_as_json",
            new=AsyncMock(return_value=graph_json),
        ),
        patch(
            "backend.copilot.tools.agent_json_input.get_workspace_manager",
            new=AsyncMock(return_value=mock_manager),
        ),
    )


def _lookup_lib_db() -> MagicMock:
    lib_db = MagicMock()
    lib_db.get_library_agent_by_graph_id = AsyncMock(return_value=None)
    lib_db.get_library_agent = AsyncMock(
        return_value=_mock_library_agent("lib-1", "Weather Bot")
    )
    return lib_db


@pytest.mark.asyncio
async def test_write_graph_to_returns_file_ref_not_inline_graph(tool, session):
    """write_graph_to writes the graph to a workspace file and puts an
    @@agptfile ref in the message instead of inlining the graph."""
    graph = {"nodes": [{"id": "n1"}], "links": []}
    manager, p1, p2, p3 = _write_graph_patches(_lookup_lib_db(), graph)

    with p1, p2, p3:
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_id="lib-1",
            write_graph_to="agent.json",
        )

    assert isinstance(result, AgentsFoundResponse)
    assert "@@agptfile:workspace:///agent.json" in result.message
    assert result.agents[0].graph is None

    written = manager.write_file.call_args.kwargs
    assert written["filename"] == "agent.json"
    assert written["overwrite"] is True
    assert b'\n  "nodes"' in written["content"]  # pretty-printed


@pytest.mark.asyncio
async def test_write_graph_to_suppresses_include_graph(tool, session):
    """include_graph is ignored when the graph goes to a file — the point is
    to keep the graph out of context."""
    graph = {"nodes": [{"id": "n1"}], "links": []}
    manager, p1, p2, p3 = _write_graph_patches(_lookup_lib_db(), graph)

    with (
        p1,
        p2,
        p3,
        patch(
            "backend.copilot.tools.agent_search._enrich_agents_with_graph",
            new=AsyncMock(return_value=None),
        ) as enrich,
    ):
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_id="lib-1",
            include_graph=True,
            write_graph_to="agent.json",
        )

    assert isinstance(result, AgentsFoundResponse)
    enrich.assert_not_awaited()
    manager.write_file.assert_awaited_once()


@pytest.mark.asyncio
async def test_write_graph_to_unloadable_graph_notes_fallback(tool, session):
    """When the graph can't be loaded for writing, the response still carries
    the agent info plus a note steering to include_graph=true."""
    manager, p1, p2, p3 = _write_graph_patches(_lookup_lib_db(), None)

    with p1, p2, p3:
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_id="lib-1",
            write_graph_to="agent.json",
        )

    assert isinstance(result, AgentsFoundResponse)
    assert "could not load" in result.message
    assert "include_graph=true" in result.message
    manager.write_file.assert_not_awaited()


@pytest.mark.asyncio
async def test_write_graph_to_without_agent_id_is_rejected(tool, session):
    """write_graph_to must not be silently discarded on the search path."""
    with patch(
        "backend.copilot.tools.find_library_agent.search_agents",
        new=AsyncMock(),
    ) as mock_search:
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            query="weather",
            write_graph_to="agent.json",
        )

    assert isinstance(result, ErrorResponse)
    assert "agent_id" in result.message
    mock_search.assert_not_awaited()


@pytest.mark.asyncio
async def test_write_graph_to_loader_exception_notes_fallback(tool, session):
    """An exception while loading the graph degrades to the fallback note —
    the successful lookup result must not be replaced by a generic error."""
    manager, p1, p2, p3 = _write_graph_patches(_lookup_lib_db(), None)

    with (
        p1,
        p3,
        patch(
            "backend.copilot.tools.find_library_agent.get_agent_as_json",
            new=AsyncMock(side_effect=RuntimeError("db hiccup")),
        ),
    ):
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_id="lib-1",
            write_graph_to="agent.json",
        )

    assert isinstance(result, AgentsFoundResponse)
    assert "could not load" in result.message
    manager.write_file.assert_not_awaited()


@pytest.mark.asyncio
async def test_write_graph_to_write_failure_notes_fallback(tool, session):
    """A workspace write failure degrades to a note, not an error response."""
    graph = {"nodes": [{"id": "n1"}], "links": []}
    manager, p1, p2, p3 = _write_graph_patches(_lookup_lib_db(), graph)
    manager.write_file = AsyncMock(side_effect=RuntimeError("disk full"))

    with p1, p2, p3:
        result = await tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_id="lib-1",
            write_graph_to="agent.json",
        )

    assert isinstance(result, AgentsFoundResponse)
    assert "could not write" in result.message
    assert "include_graph=true" in result.message


@pytest.mark.asyncio
async def test_expert_cannot_export_an_uninstalled_agent_by_id(tool):
    from backend.copilot.model import ChatSession
    from backend.copilot.tools.expert_scope import ExpertWorkflowScope

    session = ChatSession.new("user-1", dry_run=False, expert_id="expert-a")
    scope = ExpertWorkflowScope(expert_id="expert-a", graph_ids=["graph-in"])
    with (
        patch(
            "backend.copilot.tools.expert_scope.session_workflow_scope",
            new=AsyncMock(return_value=scope),
        ),
        patch.object(FindLibraryAgentTool, "_search", new=AsyncMock()) as search,
    ):
        result = await tool._execute(
            "user-1", session, agent_id="graph-out", write_graph_to="graph.json"
        )
    assert isinstance(result, ErrorResponse)
    assert result.error == "workflow_not_installed"
    search.assert_not_awaited()


@pytest.mark.asyncio
async def test_expert_similarity_check_sees_the_whole_library(tool):
    from backend.copilot.model import ChatSession
    from backend.copilot.tools.expert_scope import ExpertWorkflowScope
    from backend.copilot.tools.models import AgentInfo

    session = ChatSession.new("user-1", dry_run=False, expert_id="expert-a")
    scope = ExpertWorkflowScope(expert_id="expert-a", graph_ids=["graph-in"])
    found = AgentsFoundResponse(
        message="Similar agents",
        agents=[
            AgentInfo(
                id="lib-out",
                name="x",
                description="",
                source="library",
                graph_id="graph-out",
            )
        ],
        count=1,
    )
    with (
        patch(
            "backend.copilot.tools.find_library_agent.session_workflow_scope",
            new=AsyncMock(return_value=scope),
        ),
        patch.object(
            FindLibraryAgentTool, "_search", new=AsyncMock(return_value=found)
        ),
    ):
        result = await tool._execute(
            "user-1", session, for_creation=True, goal_summary="do x"
        )
    assert isinstance(result, AgentsFoundResponse)
    assert result.count == 1
    assert "install_expert_workflow" in result.message


@pytest.mark.asyncio
async def test_expert_search_counts_only_installed_workflows(tool):
    scope = ExpertWorkflowScope(expert_id="expert-a", graph_ids=["graph-0", "graph-1"])
    found = AgentsFoundResponse(
        title="Found 3 agents in your library",
        message="Found 3 agents in your library",
        agents=[
            AgentInfo(
                id=f"lib-{i}",
                graph_id=f"graph-{i}",
                name=f"Agent {i}",
                description="",
                source="library",
            )
            for i in range(3)
        ],
        count=3,
    )
    with (
        patch(
            "backend.copilot.tools.find_library_agent.session_workflow_scope",
            AsyncMock(return_value=scope),
        ),
        patch.object(FindLibraryAgentTool, "_search", AsyncMock(return_value=found)),
    ):
        result = await tool._execute(
            "owner", ChatSession.new("owner", dry_run=False, expert_id="expert-a")
        )
    assert isinstance(result, AgentsFoundResponse)
    assert len(result.agents) == result.count == 2
    assert result.title == "Found 2 installed workflows"
    assert "3 agents" not in result.message


@pytest.mark.asyncio
async def test_expert_search_names_the_library_agents_it_could_install(tool):
    """The posted ownership rules let an expert "install a workflow from the
    owner's library or the marketplace", so the library has to be findable.
    The uninstalled matches stay out of `agents`, which consumers read as the
    runnable set, and are named with the id install_expert_workflow takes."""
    scope = ExpertWorkflowScope(expert_id="expert-a", graph_ids=["graph-0"])
    found = AgentsFoundResponse(
        title="Found 12 agents in your library",
        message="Found 12 agents in your library",
        agents=[
            AgentInfo(
                id=f"lib-{i}",
                graph_id=f"graph-{i}",
                name=f"Agent {i}",
                description="",
                source="library",
            )
            for i in range(12)
        ],
        count=12,
    )
    with (
        patch(
            "backend.copilot.tools.find_library_agent.session_workflow_scope",
            AsyncMock(return_value=scope),
        ),
        patch.object(FindLibraryAgentTool, "_search", AsyncMock(return_value=found)),
    ):
        result = await tool._execute(
            "owner", ChatSession.new("owner", dry_run=False, expert_id="expert-a")
        )
    assert isinstance(result, AgentsFoundResponse)
    assert [a.id for a in result.agents] == ["lib-0"]
    assert '"Agent 1" (lib-1)' in result.message
    assert "install_expert_workflow" in result.message
    # Capped, so a large library cannot crowd out the turn.
    assert '"Agent 11" (lib-11)' not in result.message
    assert "and 1 more" in result.message


@pytest.mark.asyncio
async def test_expert_search_finds_an_installed_workflow_beyond_the_first_page(
    tool,
):
    """#14572: the scope used to be applied after the search was cut to one
    page (50 to list all), so an installed workflow ranked behind a full page
    of uninstalled agents read as "Found 0 installed workflows"."""
    library = [
        _mock_library_agent(f"lib-{i}", f"Agent {i}") for i in range(60)
    ]  # graph ids are graph-lib-<i>; only the last one is installed
    scope = ExpertWorkflowScope(expert_id="expert-a", graph_ids=["graph-lib-59"])

    async def list_library_agents(**kwargs):
        """Paginate like the real query: allow-list first, then page_size."""
        allowed = library
        if kwargs.get("graph_ids") is not None:
            allowed = [a for a in library if a.graph_id in kwargs["graph_ids"]]
        return MagicMock(agents=allowed[: kwargs["page_size"]])

    lib_db = MagicMock()
    lib_db.list_library_agents = AsyncMock(side_effect=list_library_agents)
    with (
        patch(
            "backend.copilot.tools.find_library_agent.session_workflow_scope",
            AsyncMock(return_value=scope),
        ),
        patch("backend.copilot.tools.agent_search.library_db", return_value=lib_db),
    ):
        result = await tool._execute(
            "owner", ChatSession.new("owner", dry_run=False, expert_id="expert-a")
        )

    assert isinstance(result, AgentsFoundResponse)
    assert [a.id for a in result.agents] == ["lib-59"]
    assert result.title == "Found 1 installed workflows"
    # The unscoped page still names what the expert could install.
    assert '"Agent 0" (lib-0)' in result.message


@pytest.mark.asyncio
async def test_expert_with_nothing_installed_skips_the_scoped_search(tool):
    scope = ExpertWorkflowScope(expert_id="expert-a")
    found = AgentsFoundResponse(
        title="Found 1 agent",
        message="Found 1 agent",
        agents=[
            AgentInfo(
                id="lib-0",
                graph_id="graph-0",
                name="Agent 0",
                description="",
                source="library",
            )
        ],
        count=1,
    )
    search = AsyncMock(return_value=found)
    with (
        patch(
            "backend.copilot.tools.find_library_agent.session_workflow_scope",
            AsyncMock(return_value=scope),
        ),
        patch.object(FindLibraryAgentTool, "_search", search),
    ):
        result = await tool._execute(
            "owner", ChatSession.new("owner", dry_run=False, expert_id="expert-a")
        )

    assert isinstance(result, AgentsFoundResponse)
    assert result.agents == []
    assert '"Agent 0" (lib-0)' in result.message
    search.assert_awaited_once()


@pytest.mark.asyncio
async def test_expert_scoped_search_error_is_returned(tool):
    scope = ExpertWorkflowScope(expert_id="expert-a", graph_ids=["graph-0"])
    found = AgentsFoundResponse(
        title="Found 1 agent",
        message="Found 1 agent",
        agents=[
            AgentInfo(
                id="lib-1",
                graph_id="graph-1",
                name="Agent 1",
                description="",
                source="library",
            )
        ],
        count=1,
    )
    error = ErrorResponse(message="Failed to search library. Please try again.")
    with (
        patch(
            "backend.copilot.tools.find_library_agent.session_workflow_scope",
            AsyncMock(return_value=scope),
        ),
        patch.object(
            FindLibraryAgentTool, "_search", AsyncMock(side_effect=[found, error])
        ),
    ):
        result = await tool._execute(
            "owner", ChatSession.new("owner", dry_run=False, expert_id="expert-a")
        )

    assert result is error


@pytest.mark.asyncio
async def test_expert_search_loads_graphs_only_for_installed_workflows(tool):
    scope = ExpertWorkflowScope(expert_id="expert-a", graph_ids=["graph-0"])
    found = AgentsFoundResponse(
        title="Found 1 agent",
        message="Found 1 agent",
        agents=[
            AgentInfo(
                id="lib-0",
                graph_id="graph-0",
                name="Agent 0",
                description="",
                source="library",
            )
        ],
        count=1,
    )
    search = AsyncMock(return_value=found)
    with (
        patch(
            "backend.copilot.tools.find_library_agent.session_workflow_scope",
            AsyncMock(return_value=scope),
        ),
        patch.object(FindLibraryAgentTool, "_search", search),
    ):
        await tool._execute(
            "owner",
            ChatSession.new("owner", dry_run=False, expert_id="expert-a"),
            include_graph=True,
        )

    assert [
        (call.kwargs.get("scope"), call.kwargs["include_graph"])
        for call in search.await_args_list
    ] == [(None, False), (scope, True)]
