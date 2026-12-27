"""What a run of a team expert's routine may do, with nobody there to ask.

Less than the gate lets through in a chat in any mode: it reads, works in its chat's
files, and starts workflows that do no more than that. Whatever somebody could be asked
about is refused, in words that let the result say what it would have needed.

The web comes first. A call that reads with one of the run's connections closes it for
the rest of the run (`copilot/unwatched_run.py`), and so does reading the last result.
From then on nothing leaves the run but what one of its own connections is asked.
"""

import json
import re
from collections.abc import Awaitable, Callable
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from backend.blocks._base import BlockEffect, BlockType
from backend.blocks.http import SendWebRequestBlock
from backend.copilot.capabilities.block_meta import get_block_provider
from backend.copilot.given_addresses import GivenAddresses, names_an_address
from backend.copilot.model import ChatSession
from backend.copilot.sdk.file_ref import FILE_REF_PREFIX
from backend.copilot.tree import spent_past_ceiling
from backend.copilot.unwatched_run import UnwatchedRun, unwatched_run
from backend.data.dynamic_fields import extract_base_field_name
from backend.integrations.expert_connections import own_connections

from .effects import STRUCTURAL_TYPES, block_effect
from .policy import DEFAULT_MODE, Effect, effect_for
from .subject import MCP_PREFIX as _MCP
from .subject import Subject, display_name, mcp_key

if TYPE_CHECKING:
    from backend.blocks._base import AnyBlockSchema
    from backend.data.graph import GraphModel, Link, Node
    from backend.data.model import Credentials

_MAY = frozenset({Effect.READ, Effect.WORKSPACE, Effect.UNGATED})
_NOBODY = (
    "Nobody watches this run, so nothing ran. Leave it, and say in your result what "
    "it would have needed."
)
_NOT_GIVEN = (
    "This run opens only addresses given to it word for word: by its instructions, by "
    "a result of web_search, or by a page reached from those. '{address}' is none of "
    "them. Search for the page instead, or say in your result what you couldn't open."
)
_CLOSED = (
    "This run has read with a connection, or read the last result, so the web is closed "
    "for the rest of it: what it read could go out with an address or a search. Nothing "
    "ran. Go on with what you have, and say in your result what you couldn't look up."
)
_NO_FILE_REFS = "In a routine's run give the value itself, not a reference to a file."
_PLAIN_REQUEST = (
    "In a routine's run use web_fetch to read a page. This one can send more than an "
    "address."
)
# Tools whose arguments open nothing, whatever they say.
_OPEN_NOTHING = frozenset(
    {
        "TodoWrite",
        "get_doc_page",
        "get_platform_info",
        "list_workspace_files",
        "read_last_result",
        "read_workspace_file",
        "search_docs",
        "view_agent_output",
    }
)
_THE_WEB = frozenset({"web_fetch", "web_search"})
# What a run may write: files that show as text, and load nothing where one is opened.
_TEXT_FILES = {
    ".csv": "text/csv",
    ".json": "application/json",
    ".md": "text/markdown",
    ".tsv": "text/tab-separated-values",
    ".txt": "text/plain",
}
_LOADS = re.compile(
    r"!\[|<\s*/?\s*(?:audio|embed|iframe|image|img|input|link|meta|object|picture|script"
    r"|source|style|svg|track|video)\b",
    re.IGNORECASE,
)
_ONLY_TEXT = (
    f"A routine's run writes text files only ({', '.join(sorted(_TEXT_FILES))}), given as "
    "'content', without pictures or HTML in them. Nothing was written."
)
# Services whose blocks take the address of one of their own things, such as an issue,
# and ask only the service's own API for it: with these hosts it tells nobody else
# anything.
_OWN_HOSTS = {"github": frozenset({"github.com", "www.github.com", "api.github.com"})}


async def why_not_unwatched(
    tool_name: str,
    args: dict[str, Any],
    user_id: str | None,
    session: ChatSession,
    subject_of: Callable[[], Awaitable[Subject | None]] | None,
) -> str | None:
    """Why the run may not make this call, or None if it may."""
    subject = await subject_of() if subject_of is not None else None
    effect = subject.effect if subject is not None else effect_for(tool_name)
    if effect not in _MAY:
        what = subject.reason if subject and subject.reason else None
        return f"{what or f'{tool_name} needs an approval.'} {_NOBODY}"
    if tool_name == "write_workspace_file":
        return _why_not_write(args)
    if tool_name == "read_last_result":
        if (run := _run_going_on()).last_result is not None:
            await run.close_the_web()
        return None
    if tool_name in _OPEN_NOTHING:
        return None
    block = _block_of(subject)
    if isinstance(block, SendWebRequestBlock):
        return _PLAIN_REQUEST
    if FILE_REF_PREFIX in json.dumps(args, default=str):
        # Filled in only where the call runs, so what it opens can't be read here.
        return _NO_FILE_REFS
    if address := _not_given(tool_name, args, _own_hosts(block)):
        return _NOT_GIVEN.format(address=address[:200])
    if subject is not None and await _past_its_ceiling(user_id, session, subject):
        return f"{subject.name} costs more than one run may spend. {_NOBODY}"
    if tool_name in _THE_WEB:
        return _CLOSED if _run_going_on().has_read else None
    if subject is None or not (block or subject.key.startswith(_MCP)):
        return None
    if await _asks_an_own_connection(subject, block):
        await _run_going_on().close_the_web()
        return None
    if _run_going_on().has_read and (block is None or reaches_out(block)):
        return _CLOSED
    return None


def _run_going_on() -> UnwatchedRun:
    run = unwatched_run()
    if run is None:
        raise RuntimeError("A routine's run is only known where its turn runs")
    return run


def reaches_out(block: "AnyBlockSchema") -> bool:
    """Whether the step asks anybody outside, a model of the platform's included."""
    if block.block_type in STRUCTURAL_TYPES:
        return False
    return block.effect is not BlockEffect.NONE or bool(
        block.input_schema.get_credentials_fields_info()
    )


async def _asks_an_own_connection(
    subject: Subject, block: "AnyBlockSchema | None"
) -> bool:
    """Whether the call uses, or could use, a connection the run was given."""
    own = await own_connections()
    if block is None:
        # By host: another path of the same service isn't taken for a stranger's.
        host = subject.key.removeprefix(_MCP).split("::")[0].split("/")[0]
        return any(host == _host_of(each) for each in own)
    return _may_use_one_of(block, {each.provider for each in own})


def _may_use_one_of(block: "AnyBlockSchema", providers: set[str]) -> bool:
    fields = block.input_schema.get_credentials_fields_info().values()
    return any(provider in providers for info in fields for provider in info.provider)


def _host_of(connection: "Credentials") -> str | None:
    """Of the MCP server the connection is for, as a gate subject names it."""
    url = (getattr(connection, "metadata", None) or {}).get("mcp_server_url")
    return mcp_key(url).split("/")[0] if isinstance(url, str) else None


async def close_the_web_for_a_workflow(
    graph: "GraphModel", inputs: dict[str, Any]
) -> str | None:
    """Before the run starts this workflow with *inputs*: why it may not, or None, and
    then the web is closed if a step can read with a connection. What a workflow does
    with its own reads is its maker's to say, and was looked at; what this call hands it
    is not."""
    run = _run_going_on()
    providers = {each.provider for each in await own_connections()}
    steps = [node.block for each in (graph, *graph.sub_graphs) for node in each.nodes]
    if run.has_read and any(value not in (None, "") for value in inputs.values()):
        if any(reaches_out(b) and not _may_use_one_of(b, providers) for b in steps):
            return _CLOSED
    if any(_may_use_one_of(block, providers) for block in steps):
        await run.close_the_web()
    return None


def _why_not_write(args: dict[str, Any]) -> str | None:
    names = [str(args[key]) for key in ("filename", "path") if args.get(key)]
    kinds = [PurePosixPath(name).suffix.lower() for name in names]
    mime = str(args.get("mime_type") or "").split(";")[0].strip().lower()
    if (
        args.get("content_base64")
        or args.get("source_path")
        or not kinds
        or not all(kind in _TEXT_FILES for kind in kinds)
        or (mime and mime not in {"text/plain", *(_TEXT_FILES[k] for k in kinds)})
        or _LOADS.search(str(args.get("content") or ""))
    ):
        return _ONLY_TEXT
    return None


def why_workflow_not_unwatched(
    graph: "GraphModel", inputs: dict[str, Any], *, asks: bool
) -> str | None:
    """Why the run may not start this workflow with *inputs*, which by its effect it
    could, or None. *asks* is what the workflow's own setting says about its steps that
    wait for an answer."""
    name = graph.name or "This workflow"
    for each in (graph, *graph.sub_graphs):
        nodes = {node.id: node for node in each.nodes}
        if asks and any(
            node.block.block_type is BlockType.HUMAN_IN_THE_LOOP for node in each.nodes
        ):
            return f"{name} waits for somebody's answer. {_NOBODY}"
        for link in each.links:
            source, sink = nodes[link.source_id], nodes[link.sink_id]
            if not _opens_what_it_gets(source, sink, link):
                continue
            if each is graph and source.block.block_type is BlockType.INPUT:
                # What this call says, which can be read before anything runs.
                handed = inputs.get(str(source.input_default.get("name")))
                address = _given().not_given(
                    {"url": handed}, own_hosts=_own_hosts(sink.block)
                )
                if address is None:
                    continue
                return _NOT_GIVEN.format(address=address[:200])
            return (
                f"{name} opens an address that only shows while it runs, in its step "
                f"{display_name(sink.block)}. {_NOBODY}"
            )
    return None


def _opens_what_it_gets(source: "Node", sink: "Node", link: "Link") -> bool:
    """Whether the step *sink* opens what *source* hands it over *link*. One that only
    works on what it gets, or asks its own service, doesn't."""
    block = sink.block
    if block.block_type in STRUCTURAL_TYPES:
        return False
    if block_effect(block, sink.input_default, {link.sink_name}) is BlockEffect.NONE:
        return False
    if _own_hosts(block) and _own_hosts(block) == _own_hosts(source.block):
        return False
    field = extract_base_field_name(link.sink_name)
    if names_an_address(field):
        return True
    return _is_file(block.input_schema, field) and not _is_file(
        source.block.output_schema, extract_base_field_name(link.source_name)
    )


def _is_file(schema: Any, field: str) -> bool:
    """Whether the field holds a file, which a block opens when it gets an address."""
    prop = schema.jsonschema().get("properties", {}).get(field, {})
    return '"format": "file"' in json.dumps(prop)


def _given() -> GivenAddresses:
    run = unwatched_run()
    return run.addresses if run is not None else GivenAddresses()


def _own_hosts(block: "AnyBlockSchema | None") -> frozenset[str]:
    provider = get_block_provider(block) if block is not None else None
    return _OWN_HOSTS.get(provider or "", frozenset())


def _not_given(
    tool_name: str, args: dict[str, Any], own_hosts: frozenset[str]
) -> str | None:
    given = _given()
    if tool_name == "web_fetch":
        # Whatever it looks like, this is what is opened.
        address = str(args.get("url") or "")
        return None if not address.strip() or given.has(address) else address
    if tool_name == "web_search":
        return given.not_given_in_query(str(args.get("query") or ""))
    return given.not_given(args, own_hosts=own_hosts)


def _block_of(subject: Subject | None) -> "AnyBlockSchema | None":
    from backend.blocks import get_block

    if subject is None or not subject.key.startswith("block:"):
        return None
    return get_block(subject.key.removeprefix("block:"))


async def _past_its_ceiling(
    user_id: str | None, session: ChatSession, subject: Subject
) -> bool:
    if user_id is None or subject.estimate <= 0:
        return False
    if (session.metadata.autopilot_mode or DEFAULT_MODE) == "unsupervised":
        return False
    return await spent_past_ceiling(user_id, session.organization_id) is not None
