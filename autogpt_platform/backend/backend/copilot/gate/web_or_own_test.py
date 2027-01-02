"""Whom a block, a step or a server's tool asks, by the keys it will really use."""

from datetime import UTC, datetime
from typing import Any, cast

import pytest
from pydantic import SecretStr

from backend.blocks import get_blocks
from backend.blocks._base import Block, BlockEffect
from backend.blocks.basic import FileStoreBlock
from backend.blocks.exa.websets_import_export import ExaListImportsBlock
from backend.blocks.github.issues import GithubListIssuesBlock
from backend.blocks.google.sheets import GoogleSheetsReadBlock
from backend.blocks.io import AgentInputBlock
from backend.blocks.llm import AITextGeneratorBlock
from backend.blocks.mcp.block import MCPToolBlock
from backend.blocks.mem0 import SearchMemoryBlock
from backend.blocks.persistence import PersistInformationBlock, RetrieveInformationBlock
from backend.blocks.rss import ReadRSSFeedBlock
from backend.blocks.sql_query_block import SQLQueryBlock
from backend.blocks.stagehand.blocks import StagehandObserveBlock
from backend.blocks.tavily.search import TavilySearchBlock
from backend.blocks.text import FillTextTemplateBlock
from backend.copilot.gate.web_or_own import (
    _LEAVE_THE_WEB_OPEN,
    _READ_WHAT_IS_KEPT,
    Asks,
    asks_in,
    asks_server,
    asks_with,
)
from backend.data.graph import GraphModel, NodeModel
from backend.data.model import (
    APIKeyCredentials,
    Credentials,
    CredentialsMetaInput,
    OAuth2Credentials,
)

NOBODY, THE_WEB = Asks(), Asks(tells=True)
OWN, ANYBODY = Asks(reads=True), Asks(reads=True, tells=True)
LINEAR = "https://mcp.linear.app/mcp"
GITHUB = "https://api.githubcopilot.com/mcp"


def _account(provider: str) -> Credentials:
    return APIKeyCredentials(id=provider, provider=provider, api_key=SecretStr("x"))


def _server(url: str) -> Credentials:
    return OAuth2Credentials(
        provider="mcp",
        access_token=SecretStr("x"),
        scopes=[],
        metadata={"mcp_server_url": url},
    )


ACCOUNTS = [
    _account(name)
    for name in ("github", "openai", "exa", "tavily", "database", "google")
]


def _key(id: str, provider: str | None = None) -> CredentialsMetaInput:
    return cast(
        CredentialsMetaInput,
        CredentialsMetaInput.model_validate(
            {"id": id, "provider": provider or id, "type": "api_key"}
        ),
    )


@pytest.mark.parametrize(
    ("block", "keys", "asks"),
    [
        (GithubListIssuesBlock(), [_key("github")], OWN),
        (SQLQueryBlock(), [_key("database")], OWN),
        (TavilySearchBlock(), [_key("tavily")], THE_WEB),
        # It also hands back what was left there.
        (ExaListImportsBlock(), [_key("exa")], ANYBODY),
        (AITextGeneratorBlock(), [_key("openai")], THE_WEB),
        # Not one of its own, so the platform's.
        (AITextGeneratorBlock(), [_key("platform", "open_router")], THE_WEB),
        (SearchMemoryBlock(), [_key("platform", "mem0")], ANYBODY),
        (GithubListIssuesBlock(), [_key("github"), _key("openai")], ANYBODY),
        (AITextGeneratorBlock(), [], ANYBODY),
        # Those without a key.
        (FillTextTemplateBlock(), [], NOBODY),
        (AgentInputBlock(), [], NOBODY),
        (ReadRSSFeedBlock(), [], THE_WEB),
        (FileStoreBlock(), [], THE_WEB),
        (RetrieveInformationBlock(), [], OWN),
        (PersistInformationBlock(), [], ANYBODY),
    ],
)
def test_whom_a_block_asks(
    block: Block, keys: list[CredentialsMetaInput], asks: Asks
) -> None:
    assert asks_with(block, {}, keys, ACCOUNTS) == asks


def test_what_leaves_the_web_open_without_a_key() -> None:
    """Only what computes, and a short list. Any other block closes it, one that is
    added tomorrow too."""
    named = _LEAVE_THE_WEB_OPEN | _READ_WHAT_IS_KEPT
    keyless = {
        type(block).__name__: block
        for block in (make() for make in get_blocks().values())
        if not block.input_schema.get_credentials_fields_info()
    }
    assert named <= keyless.keys()
    for name, block in keyless.items():
        asks = asks_with(block, {}, [], ACCOUNTS)
        if block.effect in (BlockEffect.READ, BlockEffect.WORKSPACE):
            assert asks.reads is (name not in _LEAVE_THE_WEB_OPEN), name
            assert asks.tells is (name not in _READ_WHAT_IS_KEPT), name


@pytest.mark.parametrize(
    ("url", "own", "asks"),
    [
        (LINEAR, [LINEAR], OWN),
        ("https://mcp.linear.app/mcp/", [LINEAR], OWN),
        # The same service, and no key of the run's is for it.
        ("https://mcp.linear.app/other", [LINEAR], ANYBODY),
        (f"{GITHUB}/readonly", [GITHUB], ANYBODY),
        (f"{GITHUB}/readonly", [GITHUB, f"{GITHUB}/readonly"], OWN),
        ("https://mcp.notion.com/mcp", [LINEAR], THE_WEB),
        (LINEAR, [], THE_WEB),
        ("https://mcp.tavily.com/mcp", ["https://mcp.tavily.com/mcp"], THE_WEB),
        ("https://mcp.example.com/a", ["https://mcp.example.com/a"], ANYBODY),
    ],
)
def test_whom_a_servers_tool_asks(url: str, own: list[str], asks: Asks) -> None:
    connections = [_server(each) for each in own]
    assert asks_server(url, connections) == asks
    assert asks_with(MCPToolBlock(), {"server_url": url}, [], connections) == asks


def test_a_server_that_shows_only_while_it_runs_can_be_anybody() -> None:
    assert asks_with(MCPToolBlock(), {}, [], ACCOUNTS) == ANYBODY


def _workflow(*steps: tuple[Block, dict[str, Any]]) -> GraphModel:
    nodes = [
        NodeModel(
            block_id=block.id, input_default=given, graph_id="graph", graph_version=1
        )
        for block, given in steps
    ]
    return GraphModel(
        user_id="user",
        name="Brief",
        description="",
        nodes=nodes,
        links=[],
        created_at=datetime(2026, 12, 27, tzinfo=UTC),
    )


def test_a_workflow_asks_whom_its_steps_ask() -> None:
    repo = {"repo_url": "https://github.com/acme/site"}
    reads = _workflow((GithubListIssuesBlock(), repo), (FillTextTemplateBlock(), {}))
    [name] = reads.regular_credentials_inputs
    github = {name: _key("github")}
    assert asks_in(reads, github, ACCOUNTS) == OWN
    assert asks_in(reads, {}, ACCOUNTS) == ANYBODY

    feed = _workflow((ReadRSSFeedBlock(), {"rss_url": "https://a.example/"}))
    assert asks_in(feed, {}, ACCOUNTS) == THE_WEB

    # By the model the step names, whatever other key its field would take.
    browses = _workflow((AITextGeneratorBlock(), {"model": "perplexity/sonar"}))
    [(name, (info, _, _))] = browses.regular_credentials_inputs.items()
    assert info.provider == {"open_router"}
    platforms = {name: _key("platform", "open_router")}
    assert asks_in(browses, platforms, ACCOUNTS) == THE_WEB

    inside = reads.model_copy(update={"sub_graphs": [browses]})
    keys = {**github, **platforms}
    assert asks_in(inside, keys, ACCOUNTS) == ANYBODY


def test_a_step_with_one_key_that_nobody_can_name_asks_anybody() -> None:
    browser = _workflow((StagehandObserveBlock(), {"model": "gpt-5-2025-08-07"}))
    fields = browser.regular_credentials_inputs.items()
    [name] = [name for name, (info, _, _) in fields if "stagehand" in info.provider]
    assert asks_in(browser, {name: _key("stagehand")}, ACCOUNTS) == ANYBODY


def test_a_step_with_a_picked_file_reads_the_runs_own() -> None:
    file = {"spreadsheet": {"id": "1", "_credentials_id": "google"}, "range": "A1:B2"}
    assert asks_in(_workflow((GoogleSheetsReadBlock(), file)), {}, ACCOUNTS) == OWN
