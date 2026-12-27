"""What a run of a team expert's routine may do, with nobody there to ask.

Less than the gate lets through in a chat in any mode: it reads, works in its chat's
files, and starts workflows that do no more than that. Whatever somebody could be asked
about is refused, in words that let the result say what it would have needed.
"""

import json
import re
from collections.abc import Awaitable, Callable
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from backend.blocks._base import BlockEffect, BlockType
from backend.copilot.capabilities.block_meta import get_block_provider
from backend.copilot.given_addresses import GivenAddresses, names_an_address
from backend.copilot.model import ChatSession
from backend.copilot.sdk.file_ref import FILE_REF_PREFIX
from backend.copilot.tree import spent_past_ceiling
from backend.copilot.unwatched_run import unwatched_run
from backend.data.dynamic_fields import extract_base_field_name

from .effects import STRUCTURAL_TYPES, block_effect
from .policy import DEFAULT_MODE, Effect, effect_for
from .subject import Subject, display_name

if TYPE_CHECKING:
    from backend.blocks._base import AnyBlockSchema
    from backend.data.graph import GraphModel, Link, Node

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
        "read_workspace_file",
        "search_docs",
        "view_agent_output",
    }
)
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
    if tool_name in _OPEN_NOTHING:
        return None
    block = _block_of(subject)
    if block is not None and type(block).__name__ == "SendWebRequestBlock":
        return _PLAIN_REQUEST
    if FILE_REF_PREFIX in json.dumps(args, default=str):
        # Filled in only where the call runs, so what it opens can't be read here.
        return _NO_FILE_REFS
    if address := _not_given(tool_name, args, _own_hosts(block)):
        return _NOT_GIVEN.format(address=address[:200])
    if subject is not None and await _past_its_ceiling(user_id, session, subject):
        return f"{subject.name} costs more than one run may spend. {_NOBODY}"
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
