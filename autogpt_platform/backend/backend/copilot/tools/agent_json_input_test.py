"""Tests for resolve_agent_json_input — the OPEN-3188 file-reference fallback.

The full agent graph is the largest argument the assistant emits inline, so it
is frequently truncated/dropped on the SDK path. These tests pin the two ways a
graph can now reach a tool: inline ``agent_json`` and a ``agent_json_ref``
pointing at a workspace file.
"""

import pytest

from backend.copilot.tools.agent_json_input import (
    AGENT_JSON_SCHEMA,
    resolve_agent_json_input,
    resolve_agent_json_or_error,
    write_agent_json_to_workspace,
)
from backend.copilot.tools.models import ErrorResponse
from backend.util.workspace import WorkspaceFileExistsError
from backend.util.workspace_test import _make_workspace_file

from ._test_data import make_session

_USER_ID = "test-user-agent-json-input"
_MODULE = "backend.copilot.tools.agent_json_input"

_GRAPH = {"nodes": [{"id": "n1"}], "links": []}


def test_schema_is_structured_not_bare_object():
    """The schema must describe nodes/links so decoders don't collapse it to {}."""
    props = AGENT_JSON_SCHEMA.get("properties", {})
    assert "nodes" in props
    assert "links" in props
    assert AGENT_JSON_SCHEMA.get("additionalProperties") is True


@pytest.mark.asyncio
async def test_inline_object_wins():
    session = make_session(_USER_ID)
    graph, err = await resolve_agent_json_input(_GRAPH, None, _USER_ID, session)
    assert err is None
    assert graph == _GRAPH


@pytest.mark.asyncio
async def test_inline_stringified_json_is_parsed():
    """Some models emit the object as a JSON string — accept that too."""
    session = make_session(_USER_ID)
    graph, err = await resolve_agent_json_input(
        '{"nodes": [{"id": "n1"}], "links": []}', None, _USER_ID, session
    )
    assert err is None
    assert graph == _GRAPH


@pytest.mark.asyncio
async def test_ref_already_expanded_to_text():
    """SDK path: the file-ref wrapper already turned the token into file text."""
    session = make_session(_USER_ID)
    graph, err = await resolve_agent_json_input(
        None, '{"nodes": [{"id": "n1"}], "links": []}', _USER_ID, session
    )
    assert err is None
    assert graph == _GRAPH


@pytest.mark.asyncio
async def test_ref_workspace_uri_is_read(mocker):
    """Baseline path: a plain workspace URI is read server-side and parsed."""
    session = make_session(_USER_ID)
    read = mocker.patch(
        f"{_MODULE}.read_file_bytes",
        return_value=b'{"nodes": [{"id": "n1"}], "links": []}',
    )
    graph, err = await resolve_agent_json_input(
        None, "workspace:///agent.json", _USER_ID, session
    )
    assert err is None
    assert graph == _GRAPH
    read.assert_awaited_once()
    assert read.call_args.args[0] == "workspace:///agent.json"


@pytest.mark.asyncio
async def test_ref_agptfile_token_is_read(mocker):
    """An unexpanded @@agptfile: token resolves to its URI before reading."""
    session = make_session(_USER_ID)
    read = mocker.patch(
        f"{_MODULE}.read_file_bytes",
        return_value=b'{"nodes": [{"id": "n1"}], "links": []}',
    )
    graph, err = await resolve_agent_json_input(
        None, "@@agptfile:workspace:///agent.json", _USER_ID, session
    )
    assert err is None
    assert graph == _GRAPH
    assert read.call_args.args[0] == "workspace:///agent.json"


@pytest.mark.asyncio
async def test_agent_json_string_agptfile_token_is_read(mocker):
    """An @@agptfile: token passed via agent_json itself (the flow the
    agent-generation guide documents) resolves like agent_json_ref."""
    session = make_session(_USER_ID)
    read = mocker.patch(
        f"{_MODULE}.read_file_bytes",
        return_value=b'{"nodes": [{"id": "n1"}], "links": []}',
    )
    graph, err = await resolve_agent_json_input(
        "@@agptfile:workspace:///agent.json", None, _USER_ID, session
    )
    assert err is None
    assert graph == _GRAPH
    assert read.call_args.args[0] == "workspace:///agent.json"


@pytest.mark.asyncio
async def test_bare_filename_becomes_workspace_path(mocker):
    session = make_session(_USER_ID)
    read = mocker.patch(
        f"{_MODULE}.read_file_bytes",
        return_value=b'{"nodes": [{"id": "n1"}], "links": []}',
    )
    await resolve_agent_json_input(None, "agent.json", _USER_ID, session)
    assert read.call_args.args[0] == "workspace:///agent.json"


@pytest.mark.asyncio
async def test_nothing_provided_returns_none_none():
    session = make_session(_USER_ID)
    graph, err = await resolve_agent_json_input(None, None, _USER_ID, session)
    assert graph is None
    assert err is None


@pytest.mark.asyncio
async def test_ref_file_read_error_is_sanitized(mocker):
    """Read failures must not leak the raw exception text or full path —
    only the basename is echoed back to the model."""
    session = make_session(_USER_ID)
    mocker.patch(
        f"{_MODULE}.read_file_bytes",
        side_effect=ValueError("File not found: workspace:///secret/dir/missing.json"),
    )
    graph, err = await resolve_agent_json_input(
        None, "workspace:///secret/dir/missing.json", _USER_ID, session
    )
    assert graph is None
    assert err is not None
    assert "missing.json" in err
    assert "secret/dir" not in err
    assert "File not found" not in err


@pytest.mark.asyncio
async def test_ref_absolute_local_path_is_rejected(mocker):
    """agent_json_ref must not be usable to read arbitrary local files."""
    session = make_session(_USER_ID)
    read = mocker.patch(f"{_MODULE}.read_file_bytes")
    graph, err = await resolve_agent_json_input(None, "/etc/passwd", _USER_ID, session)
    assert graph is None
    assert err is not None
    read.assert_not_called()


@pytest.mark.asyncio
async def test_or_error_returns_graph_on_success():
    session = make_session(_USER_ID)
    graph, err = await resolve_agent_json_or_error(
        agent_json=_GRAPH,
        agent_json_ref=None,
        user_id=_USER_ID,
        session=session,
        session_id="s1",
        missing_message="missing",
    )
    assert graph == _GRAPH
    assert err is None


@pytest.mark.parametrize(
    "agent_json, key",
    [
        ({"nodes": [1], "links": []}, "nodes"),
        # As a string, the form an MCP client can send past the schema.
        ('{"nodes": [1], "links": []}', "nodes"),
        ({"nodes": [{"id": "n1"}], "links": "n1->n2"}, "links"),
        ({"nodes": {"id": "n1"}}, "nodes"),
    ],
)
@pytest.mark.asyncio
async def test_or_error_refuses_nodes_or_links_that_are_not_objects(agent_json, key):
    """The fixer and validator assume objects; on anything else they failed with
    an internal error, whose text went back to the caller."""
    session = make_session(_USER_ID)
    graph, err = await resolve_agent_json_or_error(
        agent_json=agent_json,
        agent_json_ref=None,
        user_id=_USER_ID,
        session=session,
        session_id="s1",
        missing_message="missing",
    )
    assert graph is None
    assert isinstance(err, ErrorResponse)
    assert err.error == "invalid_agent_json"
    assert err.message == f"The agent JSON's '{key}' must be a list of objects."


@pytest.mark.parametrize(
    "agent_json",
    [
        pytest.param({"nodes": [{} for _ in range(400_000)], "links": []}, id="object"),
        # Also the form a file the tool was pointed at arrives in.
        pytest.param('{"nodes": [' + "{}," * 400_000 + "{}]}", id="string"),
    ],
)
@pytest.mark.asyncio
async def test_or_error_refuses_a_graph_over_the_size_limit(agent_json):
    """Every graph tool takes no more than the save pipeline does."""
    session = make_session(_USER_ID)
    graph, err = await resolve_agent_json_or_error(
        agent_json=agent_json,
        agent_json_ref=None,
        user_id=_USER_ID,
        session=session,
        session_id="s1",
        missing_message="missing",
    )
    assert graph is None
    assert isinstance(err, ErrorResponse)
    assert err.error == "agent_json_too_large"
    assert "max 1,000,000" in err.message
    assert err.session_id == "s1"


@pytest.mark.parametrize(
    "agent_json, key",
    [
        ({"nodes": [{"id": "n" * 257}], "links": []}, "nodes"),
        ({"nodes": [], "links": [{"id": ["l1"]}]}, "links"),
    ],
)
@pytest.mark.asyncio
async def test_or_error_refuses_ids_that_are_not_short_strings(agent_json, key):
    session = make_session(_USER_ID)
    graph, err = await resolve_agent_json_or_error(
        agent_json=agent_json,
        agent_json_ref=None,
        user_id=_USER_ID,
        session=session,
        session_id="s1",
        missing_message="missing",
    )
    assert graph is None
    assert isinstance(err, ErrorResponse)
    assert err.error == "invalid_agent_json"
    assert f"'{key}' must be a string of at most 256 characters" in err.message


@pytest.mark.parametrize(
    "link",
    [
        {"id": "l1", "sink_id": [], "sink_name": "in"},
        {"id": "l1", "source_id": {"a": 1}, "sink_id": "n1"},
        {"id": "l1", "source_id": "n1", "sink_id": "s" * 257},
        {"id": "l1", "source_id": 3, "sink_id": "n1"},
    ],
    ids=["unhashable-sink", "unhashable-source", "over-long-sink", "non-string-source"],
)
@pytest.mark.asyncio
async def test_or_error_refuses_endpoints_that_are_not_short_strings(link):
    """The fixer and validator index a link by its endpoints, which raises on an
    unhashable one before the checks that report a malformed link."""
    session = make_session(_USER_ID)
    graph, err = await resolve_agent_json_or_error(
        agent_json={"nodes": [{"id": "n1"}], "links": [link]},
        agent_json_ref=None,
        user_id=_USER_ID,
        session=session,
        session_id="s1",
        missing_message="missing",
    )
    assert graph is None
    assert isinstance(err, ErrorResponse)
    assert err.error == "invalid_agent_json"
    assert "'source_id' and 'sink_id'" in err.message


@pytest.mark.asyncio
async def test_or_error_passes_a_link_whose_endpoints_are_absent():
    """An absent endpoint is hashable, so the validator reports it as missing
    rather than the graph being refused here."""
    session = make_session(_USER_ID)
    graph, err = await resolve_agent_json_or_error(
        agent_json={
            "nodes": [{"id": "n1"}],
            "links": [{"id": "l1", "sink_name": "in"}],
        },
        agent_json_ref=None,
        user_id=_USER_ID,
        session=session,
        session_id="s1",
        missing_message="missing",
    )
    assert err is None
    assert graph is not None


@pytest.mark.asyncio
async def test_or_error_builds_missing_error_response():
    session = make_session(_USER_ID)
    graph, err = await resolve_agent_json_or_error(
        agent_json=None,
        agent_json_ref=None,
        user_id=_USER_ID,
        session=session,
        session_id="s1",
        missing_message="please provide it",
        missing_error="missing_agent_json",
    )
    assert graph is None
    assert isinstance(err, ErrorResponse)
    assert err.error == "missing_agent_json"
    assert err.message == "please provide it"


@pytest.mark.asyncio
async def test_or_error_builds_invalid_error_response(mocker):
    session = make_session(_USER_ID)
    mocker.patch(
        f"{_MODULE}.read_file_bytes",
        side_effect=ValueError("boom: /secret/path.json"),
    )
    graph, err = await resolve_agent_json_or_error(
        agent_json=None,
        agent_json_ref="workspace:///agent.json",
        user_id=_USER_ID,
        session=session,
        session_id="s1",
        missing_message="missing",
        invalid_error="invalid_agent_json",
    )
    assert graph is None
    assert isinstance(err, ErrorResponse)
    assert err.error == "invalid_agent_json"
    assert "/secret/path" not in err.message


@pytest.mark.asyncio
async def test_ref_file_non_object_errors(mocker):
    session = make_session(_USER_ID)
    mocker.patch(f"{_MODULE}.read_file_bytes", return_value=b"[1, 2, 3]")
    graph, err = await resolve_agent_json_input(
        None, "workspace:///agent.json", _USER_ID, session
    )
    assert graph is None
    assert err is not None
    assert "JSON object" in err


async def _write_graph(mocker, *, folder_session: str | None, write_file):
    manager = mocker.MagicMock(session_id=folder_session)
    manager.write_file = write_file
    mocker.patch(
        f"{_MODULE}.get_workspace_manager", mocker.AsyncMock(return_value=manager)
    )
    return await write_agent_json_to_workspace(
        _GRAPH,
        "agent.json",
        _USER_ID,
        "session-1",
        label="Workflow",
        pass_to="tool:edit_agent",
        fallback_note="returning it inline instead.",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "folder_session, internal_only",
    [(None, True), ("session-1", False)],
    ids=["MCP call, at the workspace root", "chat, in its own folder"],
)
async def test_at_the_root_a_graph_file_replaces_only_an_earlier_graph_file(
    mocker, folder_session, internal_only
):
    """An MCP call writes beside the user's own files, so write_to may replace
    only Otto's working files there; a chat's folder holds nothing else."""
    write_file = mocker.AsyncMock(return_value=_make_workspace_file(path="/a.json"))

    ref, _ = await _write_graph(
        mocker, folder_session=folder_session, write_file=write_file
    )

    assert ref is not None
    assert write_file.await_args.kwargs["overwrite"] is True
    assert write_file.await_args.kwargs["replace_internal_only"] is internal_only


@pytest.mark.asyncio
async def test_a_graph_file_the_users_own_file_blocks_comes_back_inline(mocker):
    write_file = mocker.AsyncMock(
        side_effect=WorkspaceFileExistsError("File already exists at path: /a")
    )

    ref, note = await _write_graph(mocker, folder_session=None, write_file=write_file)

    assert ref is None
    assert "already has a file named agent.json" in note
    assert note.endswith("returning it inline instead.")
