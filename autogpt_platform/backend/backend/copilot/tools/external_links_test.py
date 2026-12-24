"""An External API client, such as an MCP client, has no app around it to open
a path in the app, so it gets a full link where the chat gets the path, and the
Files page for a workspace file, never a signed download link."""

import json
import time

import pytest
import pytest_mock

from backend.copilot.tools import TOOL_REGISTRY, external_links, models
from backend.copilot.tools.external_links import FILES_PAGE, caller_strings
from backend.copilot.tools.models import (
    AgentSavedResponse,
    ErrorResponse,
    ExecutionStartedResponse,
    NoResultsResponse,
    PlatformInfoResponse,
    ToolResponseBase,
    answering_external_caller,
)
from backend.copilot.tools.workspace_files import (
    WorkspaceFileMetadataResponse,
    WorkspaceWriteResponse,
)

APP = "https://app.example"


@pytest.fixture(autouse=True)
def app_url(mocker: pytest_mock.MockerFixture) -> None:
    mocker.patch.object(models._config, "frontend_base_url", APP)
    mocker.patch.object(models._config, "platform_base_url", "https://api.example")


def _as_sent(response: ToolResponseBase, external: bool) -> dict:
    """The response as `BaseTool.execute` sends it to the caller."""
    with answering_external_caller(external):
        return json.loads(response.model_dump_json(exclude_none=True))


def _written_file() -> WorkspaceWriteResponse:
    return WorkspaceWriteResponse(
        message="Wrote q3.csv to workspace (12 bytes)",
        file_id="f-1",
        name="q3.csv",
        path="/reports/q3.csv",
        mime_type="text/csv",
        size_bytes=12,
        download_url="workspace://f-1#text/csv",
    )


def _file_metadata() -> WorkspaceFileMetadataResponse:
    """What read_workspace_file answers for a file too large to inline."""
    return WorkspaceFileMetadataResponse(
        message="File: q3.csv at workspace:/reports/q3.csv",
        file_id="f-1",
        name="q3.csv",
        path="/reports/q3.csv",
        mime_type="text/csv",
        size_bytes=12,
        download_url="workspace://f-1#text/csv",
    )


@pytest.mark.parametrize("external", [True, False], ids=["external", "chat"])
@pytest.mark.parametrize(
    "response, paths",
    [
        pytest.param(
            ExecutionStartedResponse(
                message="Started the run.",
                execution_id="ex-1",
                graph_id="g-1",
                graph_name="Digest",
                library_agent_link="/library/agents/la-1",
            ),
            {"library_agent_link": "/library/agents/la-1"},
            id="a run",
        ),
        pytest.param(
            AgentSavedResponse(
                message="Saved.",
                agent_id="g-1",
                agent_name="Digest",
                library_agent_id="la-1",
                library_agent_link="/library/agents/la-1",
                agent_page_link="/build?flowID=g-1",
            ),
            {
                "library_agent_link": "/library/agents/la-1",
                "agent_page_link": "/build?flowID=g-1",
            },
            id="a saved workflow",
        ),
        pytest.param(
            PlatformInfoResponse(message="Plans.", topic="pricing"),
            {"billing_url": "/settings/billing"},
            id="the billing page",
        ),
    ],
)
def test_a_link_to_the_app_is_full_only_for_an_external_caller(
    response: ToolResponseBase, paths: dict[str, str], external: bool
):
    sent = _as_sent(response, external)

    assert {field: sent[field] for field in paths} == {
        field: APP + path if external else path for field, path in paths.items()
    }


@pytest.mark.parametrize(
    "text, sent_text",
    [
        (
            "Started the run. View at /library/agents/la-1.",
            f"Started the run. View at {APP}/library/agents/la-1.",
        ),
        (
            "Link a workflow at: /library/agents/{agent_id}. Use run_agent.",
            f"Link a workflow at: {APP}/library/agents/{{agent_id}}. Use run_agent.",
        ),
        (
            "Link one at: /marketplace/agent/agent_id",
            f"Link one at: {APP}/marketplace/agent/agent_id",
        ),
        ("Edit it at /build?flowID=g-1 now", f"Edit it at {APP}/build?flowID=g-1 now"),
        (
            "Add credits at /settings/billing.",
            f"Add credits at {APP}/settings/billing.",
        ),
        ("[Open it](/library/agents/la-1)", f"[Open it]({APP}/library/agents/la-1)"),
        (
            "Fetched https://example.com/?next=/library; see /library",
            f"Fetched https://example.com/?next=/library; see {APP}/library",
        ),
    ],
)
def test_an_external_caller_reads_a_page_in_the_text_as_a_full_link(
    text: str, sent_text: str
):
    assert _as_sent(ErrorResponse(message=text), external=True)["message"] == sent_text
    assert _as_sent(ErrorResponse(message=text), external=False)["message"] == text


@pytest.mark.parametrize(
    "text",
    [
        "File not found at path: /library/notes.md",
        "Viewed chart.png. Also saved to /build/out.png.",
        "Saved to /home/user/library/agents/notes.md",
        "Read /settings.json first.",
        f"Already a full link: {APP}/library/agents/la-1",
        "A full link elsewhere: https://example.com/library/agents/la-1",
        "A page inside a full link: https://example.com/?next=/library",
        "The /settings command, which no tool names as a page",
        "A scheme after a run: 1-https://example.com/?next=/library",
    ],
)
def test_text_that_names_no_page_in_the_app_reaches_an_external_caller_as_is(
    text: str,
):
    """A file path or a full link is not a page in the app."""
    assert _as_sent(ErrorResponse(message=text), external=True)["message"] == text


@pytest.mark.parametrize(
    "sent, text, as_sent",
    [
        (
            "search /library",
            "No workflows matching 'search /library' found. Check /library.",
            f"No workflows matching 'search /library' found. Check {APP}/library.",
        ),
        (
            "  /library/agents/la-1 ",
            "Library workflow '/library/agents/la-1' not found",
            "Library workflow '/library/agents/la-1' not found",
        ),
        (
            "/library",
            "Found one for '/library': open it at /library/agents/la-1.",
            f"Found one for '/library': open it at {APP}/library/agents/la-1.",
        ),
    ],
    ids=[
        "a page inside a query of several words",
        "a value the tool stripped",
        "the tool's longer page that starts with the query",
    ],
)
def test_a_page_inside_what_the_caller_sent_stays_as_written(
    sent: str, text: str, as_sent: str
):
    """A search for "search /library" is the caller's own text, as is a value
    the tool trimmed before echoing it; a page the tool names beside it still
    becomes a full link, and so does one in a suggestion."""
    response = NoResultsResponse(
        message=text, suggestions=["Check your library at /library"]
    )

    with answering_external_caller(True, caller_strings=(sent,)):
        dumped = json.loads(response.model_dump_json(exclude_none=True))

    assert dumped["message"] == as_sent
    assert dumped["suggestions"] == [f"Check your library at {APP}/library"]


def test_the_strings_a_call_sent_are_read_alone_and_in_lists():
    """Only a string that names a page can hold one the reply should keep."""
    args = {
        "query": "search /library",
        "agent_ids": ["/library/agents/la-1", "la-2", 2],
        "page": 3,
    }

    assert caller_strings(args) == ("search /library", "/library/agents/la-1")


@pytest.mark.parametrize(
    "agent_ids",
    [
        [f"/library/agents/la-{n}" for n in range(450_000)],
        ["a/" * 10_000] * 4_096,
    ],
    ids=["many short strings that name a page", "many long ones that name none"],
)
def test_a_call_with_many_strings_is_searched_in_a_bounded_pass(
    agent_ids: list[str],
):
    """A call can send hundreds of thousands of strings, and its reply is
    rewritten on the event loop, so only a bounded few are read and looked for
    in it: unbounded, this took seconds of CPU. Timed in the thread's CPU
    time, which a stalled runner doesn't add to."""
    query = "x" * 90_000 + " /library"
    text = f"No workflows matching '{query}'. Open /library."

    started = time.thread_time()
    strings = caller_strings({"query": query, "agent_ids": agent_ids})
    with answering_external_caller(True, caller_strings=strings):
        sent = json.loads(ErrorResponse(message=text).model_dump_json())
    spent = time.thread_time() - started

    assert len(strings) <= external_links._MAX_CALLER_STRINGS
    assert sent["message"] == f"No workflows matching '{query}'. Open {APP}/library."
    assert spent < 1.0


def test_an_external_caller_reads_a_suggestion_with_a_full_link():
    response = NoResultsResponse(
        message="No workflows found.",
        suggestions=["Try different keywords", "Check your library at /library"],
    )

    assert _as_sent(response, external=True)["suggestions"] == [
        "Try different keywords",
        f"Check your library at {APP}/library",
    ]


@pytest.mark.parametrize("response", [_written_file(), _file_metadata()])
def test_an_external_caller_finds_a_workspace_file_on_the_files_page(
    response: ToolResponseBase,
):
    """A `workspace://` reference opens only in the chat, and a signed download
    link would leave a working secret in the client's chat log."""
    assert _as_sent(response, external=True)["download_url"] == f"{APP}{FILES_PAGE}"
    assert _as_sent(response, external=False)["download_url"] == (
        "workspace://f-1#text/csv"
    )


def test_a_tool_that_echoes_the_callers_paths_keeps_its_text_as_written():
    """A workspace file at /library is a path, not the Library page; the file
    still links to the Files page."""
    response = _written_file()
    response.message = "Wrote library to workspace at /library"

    with answering_external_caller(True, text_names_pages=False):
        sent = json.loads(response.model_dump_json(exclude_none=True))

    assert sent["message"] == "Wrote library to workspace at /library"
    assert sent["download_url"] == f"{APP}{FILES_PAGE}"


@pytest.mark.parametrize(
    "tool, echoes",
    [
        ("list_workspace_files", True),
        ("read_workspace_file", True),
        ("write_workspace_file", True),
        ("delete_workspace_file", True),
        ("create_folder", True),
        ("update_folder", True),
        ("move_folder", True),
        ("delete_folder", True),
        ("move_agents_to_folder", True),
        ("get_doc_page", True),
        ("find_library_agent", False),
        ("view_agent_output", False),
    ],
)
def test_the_tools_that_echo_what_the_caller_chose_say_so(tool: str, echoes: bool):
    """Their text holds the caller's own paths and names, which can read as a
    page in the app; the search tools write pages of their own beside the
    query, which they quote."""
    assert TOOL_REGISTRY[tool].echoes_caller_paths is echoes


def test_an_inner_opt_out_leaves_the_reply_around_it_rewritten():
    """The opt-out lasts only while the tool that echoes paths answers."""
    with answering_external_caller(True):
        with answering_external_caller(True, text_names_pages=False):
            pass
        sent = json.loads(ErrorResponse(message="Open /library.").model_dump_json())

    assert sent["message"] == f"Open {APP}/library."


def test_a_long_run_without_spaces_is_rewritten_in_one_pass():
    """An MCP caller's own text is echoed into replies and rewritten on the
    event loop, so a long run of scheme characters costs one pass rather than
    one per position in it: unbounded, this took seconds of CPU. Timed in the
    thread's CPU time, which a stalled runner doesn't add to."""
    text = "a-" * 45_000 + " Open /library."

    started = time.thread_time()
    sent = _as_sent(ErrorResponse(message=text), external=True)["message"]
    spent = time.thread_time() - started

    assert sent.endswith(f" Open {APP}/library.")
    assert spent < 1.0


def test_text_past_the_cap_reaches_an_external_caller_as_written():
    text = "Open /library. " + "x" * external_links._MAX_REWRITTEN_CHARS

    assert _as_sent(ErrorResponse(message=text), external=True)["message"] == text


def test_a_python_dump_for_an_external_caller_has_the_full_links():
    """`model_dump()` and `model_dump_json()` give the caller the same thing."""
    response = ExecutionStartedResponse(
        message="View at /library/agents/la-1.",
        execution_id="ex-1",
        graph_id="g-1",
        graph_name="Digest",
        library_agent_link="/library/agents/la-1",
    )

    with answering_external_caller(True):
        dumped = response.model_dump()

    assert dumped["library_agent_link"] == f"{APP}/library/agents/la-1"
    assert dumped["message"] == f"View at {APP}/library/agents/la-1."


def test_the_platform_url_stands_in_for_an_unset_frontend_url(
    mocker: pytest_mock.MockerFixture,
):
    mocker.patch.object(models._config, "frontend_base_url", "")

    sent = _as_sent(PlatformInfoResponse(message="Plans.", topic="pricing"), True)

    assert sent["billing_url"] == "https://api.example/settings/billing"


def test_with_no_url_for_the_app_an_external_caller_gets_the_paths(
    mocker: pytest_mock.MockerFixture,
):
    """A server that doesn't know where it's hosted has no full link to give."""
    mocker.patch.object(models._config, "frontend_base_url", "")
    mocker.patch.object(models._config, "platform_base_url", "")
    response = ExecutionStartedResponse(
        message="View at /library/agents/la-1.",
        execution_id="ex-1",
        graph_id="g-1",
        graph_name="Digest",
        library_agent_link="/library/agents/la-1",
        session_id="s-1",
    )

    sent = _as_sent(response, external=True)

    assert (sent["library_agent_link"], sent["message"]) == (
        "/library/agents/la-1",
        "View at /library/agents/la-1.",
    )
    assert "session_id" not in sent
    assert _as_sent(_written_file(), external=True)["download_url"] == (
        "workspace://f-1#text/csv"
    )
