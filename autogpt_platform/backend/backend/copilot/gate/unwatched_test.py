"""Which workflows a run that nobody watches may start, by what their steps open."""

from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import SecretStr

from backend.blocks._base import Block
from backend.blocks.agent import AgentExecutorBlock
from backend.blocks.basic import FileStoreBlock
from backend.blocks.github.issues import GithubListIssuesBlock, GithubReadIssueBlock
from backend.blocks.http import SendAuthenticatedWebRequestBlock, SendWebRequestBlock
from backend.blocks.human_in_the_loop import HumanInTheLoopBlock
from backend.blocks.io import AgentFileInputBlock, AgentInputBlock
from backend.blocks.jina.search import ExtractWebsiteContentBlock
from backend.blocks.text import FillTextTemplateBlock
from backend.copilot import unwatched_run as unwatched_run_module
from backend.copilot.gate import unwatched
from backend.copilot.gate.policy import Effect
from backend.copilot.gate.subject import Subject, mcp_subject
from backend.copilot.gate.unwatched import (
    why_not_unwatched,
    why_workflow_not_unwatched,
)
from backend.copilot.model import ChatSession
from backend.copilot.unwatched_run import (
    UnwatchedRun,
    running_unwatched,
    unwatched_run,
)
from backend.data.graph import GraphModel, Link, NodeModel
from backend.data.model import OAuth2Credentials

GIVEN = "https://news.example.com/today"


@pytest.fixture(autouse=True)
def in_a_run() -> Iterator[None]:
    with running_unwatched(UnwatchedRun("chat", f"Read {GIVEN}.")):
        yield


def _node(block: Block, **given: Any) -> NodeModel:
    return NodeModel(
        block_id=block.id, input_default=given, graph_id="graph", graph_version=1
    )


def _link(source: NodeModel, out: str, sink: NodeModel, into: str) -> Link:
    return Link(source_id=source.id, source_name=out, sink_id=sink.id, sink_name=into)


def _graph(
    nodes: list[NodeModel], links: list[Link], *sub_graphs: GraphModel
) -> GraphModel:
    return GraphModel(
        user_id="user",
        name="Brief",
        description="",
        nodes=nodes,
        links=links,
        sub_graphs=list(sub_graphs),
        created_at=datetime(2026, 12, 27, tzinfo=UTC),
    )


def _why(graph: GraphModel, asks: bool = True, **inputs: Any) -> str | None:
    return why_workflow_not_unwatched(graph, inputs, asks=asks)


def test_a_page_named_in_the_workflow_itself_is_its_makers_to_open() -> None:
    assert (
        _why(_graph([_node(ExtractWebsiteContentBlock(), url="other.example")], []))
        is None
    )


def test_a_page_another_step_names_isnt_opened() -> None:
    text = _node(FillTextTemplateBlock())
    page = _node(ExtractWebsiteContentBlock())
    why = _why(_graph([text, page], [_link(text, "output", page, "url")]))
    assert why is not None and "in its step Extract Website Content" in why


def test_text_another_step_hands_on_opens_nothing() -> None:
    page = _node(ExtractWebsiteContentBlock(), url="other.example")
    text = _node(FillTextTemplateBlock())
    link = _link(page, "content", text, "values_#_link")
    assert _why(_graph([page, text], [link])) is None


@pytest.mark.parametrize(
    ("inputs", "may"),
    [({"page": GIVEN}, True), ({"page": "evil.example"}, False), ({}, True)],
)
def test_a_page_the_call_names_is_one_the_run_was_given(
    inputs: dict[str, Any], may: bool
) -> None:
    """Left out, it is what the workflow says."""
    asked = _node(AgentInputBlock(), name="page", value="other.example")
    page = _node(ExtractWebsiteContentBlock())
    graph = _graph([asked, page], [_link(asked, "result", page, "url")])
    assert (_why(graph, **inputs) is None) is may


def test_an_input_of_a_workflow_inside_isnt_the_calls() -> None:
    asked = _node(AgentInputBlock(), name="page", value="")
    page = _node(ExtractWebsiteContentBlock())
    inside = _graph([asked, page], [_link(asked, "result", page, "url")])
    outer = _graph([_node(AgentExecutorBlock(), graph_id=inside.id)], [], inside)
    assert _why(outer, page=GIVEN) is not None


@pytest.mark.parametrize(
    ("source", "out", "may"),
    [
        (AgentFileInputBlock(), "result", True),
        (FillTextTemplateBlock(), "output", False),
    ],
)
def test_a_file_is_kept_and_an_address_in_its_place_isnt_opened(
    source: Block, out: str, may: bool
) -> None:
    start, keep = _node(source, name="file"), _node(FileStoreBlock())
    graph = _graph([start, keep], [_link(start, out, keep, "file_in")])
    assert (_why(graph) is None) is may


def test_a_service_follows_its_own_addresses() -> None:
    issues, issue = _node(GithubListIssuesBlock()), _node(GithubReadIssueBlock())
    own = _link(issues, "issue_#_url", issue, "issue_url")
    assert _why(_graph([issues, issue], [own])) is None

    page = _node(ExtractWebsiteContentBlock())
    theirs = _link(issues, "issue_#_url", page, "url")
    assert _why(_graph([issues, page], [theirs])) is not None


@pytest.mark.parametrize(("asks", "may"), [(True, False), (False, True)])
def test_a_step_that_waits_for_an_answer(asks: bool, may: bool) -> None:
    """Also in a workflow inside, which runs by the setting of the one around it."""
    inside = _graph([_node(HumanInTheLoopBlock())], [])
    outer = _graph([_node(AgentExecutorBlock(), graph_id=inside.id)], [], inside)
    for graph in (inside, outer):
        assert (_why(graph, asks) is None) is may


@pytest.mark.parametrize("effect", list(Effect))
async def test_only_what_reads_or_works_in_the_chat_may_run(effect: Effect) -> None:
    subject = Subject(key="workflow:x", name="Brief", effect=effect)
    why = await why_not_unwatched(
        "run_agent",
        {},
        "user",
        ChatSession.new("user", dry_run=False),
        AsyncMock(return_value=subject),
    )
    may = effect in (Effect.READ, Effect.WORKSPACE, Effect.UNGATED)
    assert (why is None) is may


@pytest.mark.parametrize(
    ("spent", "mode", "may"),
    [(None, None, True), ((5, 5), None, False), ((5, 5), "unsupervised", True)],
)
async def test_a_paid_step_stops_where_a_chat_would_ask(
    monkeypatch: pytest.MonkeyPatch,
    spent: tuple[int, int] | None,
    mode: Any,
    may: bool,
) -> None:
    monkeypatch.setattr(unwatched, "spent_past_ceiling", AsyncMock(return_value=spent))
    chat = ChatSession.new("user", dry_run=False)
    chat.metadata.autopilot_mode = mode
    paid = Subject(key="block:x", name="Search", effect=Effect.READ, estimate=1)
    why = await why_not_unwatched(
        "run_capability", {}, "user", chat, AsyncMock(return_value=paid)
    )
    assert (why is None) is may


@pytest.mark.parametrize(
    ("file", "may"),
    [
        ({"filename": "digest.md", "content": "# New\n[3](https://a.example/3)"}, True),
        ({"filename": "a.csv", "path": "/out/a.csv", "content": "a,b"}, True),
        ({"filename": "a.JSON", "content": "{}", "mime_type": "text/plain"}, True),
        (
            {"filename": "a.md", "content": "1 < 2, x < y, <3 and Jo <jo@a.example>"},
            True,
        ),
        ({"filename": "a.csv", "content": "a,'=b,-5,+49 (30) 1,a=b\n- c,@d"}, True),
        ({"filename": "a.md", "content": "=1+1"}, True),
        ({"filename": "a.html", "content": "hi"}, False),
        ({"filename": "a.md", "path": "/a.svg", "content": "hi"}, False),
        ({"filename": "a.md", "content": "hi", "mime_type": "text/html"}, False),
        ({"filename": "a", "content": "hi"}, False),
        ({"filename": "a.md", "content_base64": "aGk="}, False),
        ({"filename": "a.md", "source_path": "a.html"}, False),
        ({"filename": "a.md", "content": "![x](https://a.example/?d=1)"}, False),
        ({"filename": "a.md", "content": "![x][y]\n[y]: https://a.example/"}, False),
        ({"filename": "a.md", "content": "<IMG src='//a.example/1'>"}, False),
        ({"filename": "a.md", "content": "<div style='x:url(//a.example)'>"}, False),
        ({"filename": "a.md", "content": "</p>"}, False),
        ({"filename": "a.md", "content": "<!--x-->"}, False),
        ({"filename": "a.md", "content": "<svg/onload=x@a.example>"}, False),
        ({"filename": "a.md", "content": "<img src=//a.example/1@b>"}, False),
        ({"filename": "a.csv", "content": '=WEBSERVICE("https://a.example")'}, False),
        ({"filename": "a.csv", "content": 'a,"=1"'}, False),
        ({"filename": "a.csv", "content": "a\r\nb; =1"}, False),
        ({"filename": "a.csv", "content": "a,+HYPERLINK(1)"}, False),
        ({"filename": "a.tsv", "content": "a\t@SUM(1)"}, False),
        ({"filename": "a.csv", "content": "-1+cmd|' /C calc'!A0"}, False),
        ({"filename": "a.md", "path": "/a.csv", "content": "=1"}, False),
    ],
)
async def test_it_writes_text_that_loads_nothing(
    file: dict[str, Any], may: bool
) -> None:
    chat = ChatSession.new("user", dry_run=False)
    why = await why_not_unwatched("write_workspace_file", file, "user", chat, None)
    assert (why is None) is may


async def test_a_tool_that_says_nothing_of_what_it_does_doesnt_run() -> None:
    chat = ChatSession.new("user", dry_run=False)
    for name in ("run_block", "run_mcp_tool", "a_tool_added_tomorrow"):
        assert await why_not_unwatched(name, {}, "user", chat, None) is not None
    nothing = AsyncMock(return_value=None)
    assert await why_not_unwatched("run_agent", {}, "user", chat, nothing) is not None


@pytest.mark.parametrize(
    "block", [SendWebRequestBlock, SendAuthenticatedWebRequestBlock]
)
async def test_a_request_that_can_say_more_isnt_made(block: type[Block]) -> None:
    subject = Subject(key=f"block:{block().id}", name="Request", effect=Effect.READ)
    why = await why_not_unwatched(
        "run_capability",
        {"input": {"url": GIVEN, "method": "GET", "headers": {"x": "secret"}}},
        "user",
        ChatSession.new("user", dry_run=False),
        AsyncMock(return_value=subject),
    )
    assert why is not None and "use web_fetch" in why


@pytest.mark.parametrize(
    ("server", "closes", "may_after"),
    [
        ("https://mcp.linear.app/mcp", True, True),
        ("https://mcp.linear.app/other", True, False),
        ("https://mcp.notion.com/mcp", False, False),
    ],
)
async def test_a_read_from_a_server_the_run_has_an_account_at_closes_the_web(
    monkeypatch: pytest.MonkeyPatch, server: str, closes: bool, may_after: bool
) -> None:
    account = OAuth2Credentials(
        provider="mcp",
        access_token=SecretStr("x"),
        scopes=[],
        metadata={"mcp_server_url": "https://mcp.linear.app/mcp"},
    )
    monkeypatch.setattr(unwatched, "own_connections", AsyncMock(return_value=[account]))
    kept = AsyncMock()
    keeper = MagicMock(mark_team_routine_read=kept)
    monkeypatch.setattr(unwatched_run_module, "chat_db", lambda: keeper)
    subject = mcp_subject(server, "list_issues").model_copy(
        update={"effect": Effect.READ}
    )
    run = unwatched_run()
    assert run is not None

    async def why() -> str | None:
        return await why_not_unwatched(
            "run_capability",
            {"id": server, "input": {"tool": "list_issues"}},
            "user",
            ChatSession.new("user", dry_run=False),
            AsyncMock(return_value=subject),
        )

    monkeypatch.setattr(
        run, "_from_the_web", MagicMock(not_given=lambda *_, **__: None)
    )
    monkeypatch.setattr(
        run, "_from_instructions", MagicMock(not_given=lambda *_, **__: None)
    )
    assert await why() is None
    assert run.has_read is closes
    assert kept.await_count == int(closes)
    await run.close_the_web()
    assert (await why() is None) is may_after


async def test_after_a_read_only_the_instructions_addresses_are_left(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Which of a page's links is chosen would say something of what was read."""
    keeper = MagicMock(mark_team_routine_read=AsyncMock())
    monkeypatch.setattr(unwatched_run_module, "chat_db", lambda: keeper)
    run = unwatched_run()
    assert run is not None
    run.found("https://found.example/it")
    run.opened(GIVEN, "[Next](/next)")
    named = ("https://found.example/it", "https://news.example.com/next")
    assert all(run.addresses.has(address) for address in (GIVEN, *named))
    await run.close_the_web()
    assert run.addresses.has(GIVEN)
    assert not any(run.addresses.has(address) for address in named)
