"""Whom a block, a workflow's step or a server's tool asks in a run that nobody watches,
by the keys it will really use.

A block's field names every service it could use, and which one a call uses depends on
what the call says: a model's name decides whose key it takes. So this asks for the keys
as the call will find them. One that isn't the run's own is the platform's.
"""

from collections.abc import Iterable
from functools import reduce
from typing import TYPE_CHECKING, Any, NamedTuple

from backend.blocks._base import BlockEffect, BlockType
from backend.data.model import Credentials, CredentialsMetaInput
from backend.integrations.web_accounts import (
    keeps_what_is_the_teams,
    passes_questions_on,
    service_at,
)

from .effects import STRUCTURAL_TYPES
from .subject import mcp_key

if TYPE_CHECKING:
    from backend.blocks._base import AnyBlockSchema
    from backend.data.graph import GraphModel, Node


class Asks(NamedTuple):
    # Its answer can be the team's own: the web closes before it.
    reads: bool = False
    # What it is asked can reach somebody else: it closes with the web.
    tells: bool = False


_NOBODY = Asks()
_THE_WEB = Asks(tells=True)
# What isn't known to be either counts as both.
_ANYBODY = Asks(reads=True, tells=True)

# Blocks without a key of their own that read what is public, or the run's own files.
_LEAVE_THE_WEB_OPEN = frozenset(
    {
        "FileReadBlock",
        "FileStoreBlock",
        "GetGoogleMapsPlatformCodingInstructionsBlock",
        "GetStoreAgentDetailsBlock",
        "GetWikipediaSummaryBlock",
        "HackerNewsGetItemBlock",
        "HackerNewsGetStoriesBlock",
        "HackerNewsGetUserBlock",
        "HackerNewsSearchBlock",
        "MediaDurationBlock",
        "ReadRSSFeedBlock",
        "ReadSpreadsheetBlock",
        "SearchGoogleMapsPlatformDocsBlock",
        "SearchStoreAgentsBlock",
    }
)
# And those that read what the platform keeps for the expert, and ask nobody else.
_READ_WHAT_IS_KEPT = frozenset({"ListLibraryAgentsBlock", "RetrieveInformationBlock"})


def asks_with(
    block: "AnyBlockSchema",
    inputs: dict[str, Any],
    keys: Iterable[CredentialsMetaInput],
    own: list[Credentials],
) -> Asks:
    """Whom *block* asks with *inputs* and *keys*, in a run whose own connections are
    *own*."""
    if block.block_type in STRUCTURAL_TYPES:
        return _NOBODY
    if block.block_type is BlockType.MCP_TOOL:
        url = inputs.get("server_url")
        return asks_server(url, own) if isinstance(url, str) else _ANYBODY
    if found := [_with_key(str(key.id), _name(key.provider), own) for key in keys]:
        return _together(found)
    if block.input_schema.get_credentials_fields_info():
        return _ANYBODY
    if block.effect is BlockEffect.NONE:
        return _NOBODY
    if type(block).__name__ in _LEAVE_THE_WEB_OPEN:
        return _THE_WEB
    return Asks(reads=True, tells=type(block).__name__ not in _READ_WHAT_IS_KEPT)


def asks_server(server_url: str, own: list[Credentials]) -> Asks:
    """The same for a tool of the MCP server there, which uses a key only if it is for
    that very address. Another address of the same host can be the same service."""
    service, key = service_at(server_url), mcp_key(server_url)
    keys = {mcp_key(url) for url in map(_server_of, own) if url}
    hosts = {each.split("/")[0] for each in keys}
    return Asks(
        reads=key.split("/")[0] in hosts and keeps_what_is_the_teams(service),
        tells=key not in keys or passes_questions_on(service),
    )


def asks_in(
    graph: "GraphModel",
    matched: dict[str, CredentialsMetaInput],
    own: list[Credentials],
) -> Asks:
    """The same for all steps of the workflow, started with the keys *matched*."""
    chosen = {
        place: matched[name]
        for name, (_, places, _) in graph.regular_credentials_inputs.items()
        if name in matched
        for place in places
    }
    nodes = [node for each in (graph, *graph.sub_graphs) for node in each.nodes]
    return _together(_of_step(node, chosen, own) for node in nodes)


def _of_step(
    node: "Node",
    chosen: dict[tuple[str, str], CredentialsMetaInput],
    own: list[Credentials],
) -> Asks:
    block = node.block
    if block.block_type in STRUCTURAL_TYPES or block.block_type is BlockType.MCP_TOOL:
        return asks_with(block, node.input_default, [], own)
    found = []
    for field, info in block.input_schema.get_credentials_fields_info().items():
        if info.is_auto_credential:
            # Of the file that was picked, so always the run's own: the platform has
            # no key of a service with files.
            found += [_of_service(_name(provider)) for provider in info.provider]
        elif (key := chosen.get((node.id, field))) is not None:
            found.append(_with_key(key.id, _name(key.provider), own))
        else:
            # Its own saved key, or one that shows only while it runs.
            found.append(_ANYBODY)
    return _together(found) if found else asks_with(block, node.input_default, [], own)


def _with_key(id: str, service: str, own: list[Credentials]) -> Asks:
    asks = _of_service(service)
    return asks if any(each.id == id for each in own) else asks._replace(tells=True)


def _of_service(service: str) -> Asks:
    return Asks(
        reads=keeps_what_is_the_teams(service), tells=passes_questions_on(service)
    )


def _together(found: Iterable[Asks]) -> Asks:
    return reduce(
        lambda a, b: Asks(a.reads or b.reads, a.tells or b.tells), found, _NOBODY
    )


def _name(provider: Any) -> str:
    return str(getattr(provider, "value", provider))


def _server_of(connection: Credentials) -> str | None:
    url = (getattr(connection, "metadata", None) or {}).get("mcp_server_url")
    return url if isinstance(url, str) else None
