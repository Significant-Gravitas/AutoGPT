"""Shared schema and input resolution for tools that take a full agent graph.

The full agent graph is the largest argument the assistant ever emits inline,
so on the SDK/OpenRouter path it is frequently truncated or dropped before the
tool ever runs (OPEN-3188). Two mitigations live here:

1. ``AGENT_JSON_SCHEMA`` — a *structured* object schema (``nodes``/``links``/…)
   instead of a bare ``{"type": "object"}``. Constrained tool-argument decoders
   need something to follow; an unconstrained object commonly collapses to
   ``{}`` or is omitted entirely.
2. ``agent_json_ref`` — a string parameter letting the model point at the
   workspace ``agent.json`` file it already wrote (see the agent-generation
   guide) instead of re-emitting the whole graph inline.

``resolve_agent_json_input`` accepts either form and returns the parsed graph,
working on both the SDK path (where the file-ref wrapper has already expanded a
``@@agptfile:`` token to file text) and the baseline path (where it has not).
``write_agent_json_to_workspace`` is the outbound counterpart: it writes a
graph to a workspace file and returns the ``@@agptfile:`` ref to hand back to
the model instead of the inline JSON.
"""

import json
import logging
import os
import re
from typing import Any

from backend.copilot.context import get_workspace_manager
from backend.copilot.model import ChatSession
from backend.copilot.sdk.file_ref import (
    FILE_REF_PREFIX,
    parse_file_ref,
    read_file_bytes,
)
from backend.data.workspace_internal import WORKING_FILE_METADATA
from backend.util.workspace import WorkspaceFileExistsError

from .agent_generator.limits import log_limit_hit
from .agent_generator.pipeline import agent_json_too_large
from .models import ErrorResponse

logger = logging.getLogger(__name__)

# The fixer and validator repeat a node's id in a message per input or link.
MAX_GRAPH_ID_LENGTH = 256

# Structured (not bare ``{"type": "object"}``) so constrained tool-arg decoders
# have keys to follow instead of collapsing the value to ``{}``. Nested props are
# kept type-only to stay within the schema char budget. The ``string`` type is
# part of the contract: constrained decoders must be allowed to emit an
# ``@@agptfile:<path>`` reference here instead of the inline graph.
AGENT_JSON_SCHEMA: dict[str, Any] = {
    "type": ["object", "string"],
    "description": (
        "Full agent graph, or the string '@@agptfile:<path>' referencing a "
        "JSON file. For large/existing agents pass a file reference "
        "(or use agent_json_ref) instead of inlining the graph."
    ),
    "properties": {
        "id": {"type": "string"},
        "version": {"type": "integer"},
        "is_active": {"type": "boolean"},
        "name": {"type": "string"},
        "description": {"type": "string"},
        "nodes": {"type": "array", "items": {"type": "object"}},
        "links": {"type": "array", "items": {"type": "object"}},
    },
    "additionalProperties": True,
}

AGENT_JSON_REF_SCHEMA: dict[str, Any] = {
    "type": "string",
    "description": (
        "Workspace file holding the full agent graph (e.g. "
        "'workspace:///agent.json'). Use instead of agent_json for large/existing "
        "agents so the graph is loaded server-side, not re-emitted inline."
    ),
}


async def resolve_agent_json_input(
    agent_json: Any,
    agent_json_ref: Any,
    user_id: str | None,
    session: ChatSession,
) -> tuple[dict[str, Any] | None, str | None]:
    """Resolve the agent graph from ``agent_json`` or ``agent_json_ref``.

    Returns ``(graph, None)`` on success or ``(None, error_message)`` when the
    input is missing or cannot be parsed. ``agent_json`` (inline) wins when both
    are supplied. A string ``agent_json`` that isn't inline JSON (e.g. a bare
    ``@@agptfile:`` token on the baseline path) is resolved as a file reference,
    same as ``agent_json_ref``. A returned ``(None, None)`` means neither
    argument carried a usable value — the caller decides which "missing" message
    to surface.
    """
    inline = _coerce_to_graph(agent_json)
    if inline is not None:
        return inline, None

    if isinstance(agent_json, str) and agent_json.strip():
        return await _resolve_ref(agent_json.strip(), user_id, session)

    if isinstance(agent_json_ref, str) and agent_json_ref.strip():
        return await _resolve_ref(agent_json_ref.strip(), user_id, session)

    return None, None


def reads_workspace_file(args: dict[str, Any]) -> bool:
    """Whether these arguments make the tool read the graph from a workspace file.

    True for an ``agent_json_ref``, and for a string ``agent_json`` that isn't
    inline JSON, which :func:`resolve_agent_json_input` also resolves as a
    file reference. External callers need READ_FILES for that.
    """
    ref = args.get("agent_json_ref")
    if isinstance(ref, str) and ref.strip():
        return True
    agent_json = args.get("agent_json")
    return (
        isinstance(agent_json, str)
        and bool(agent_json.strip())
        and _coerce_to_graph(agent_json) is None
    )


async def resolve_agent_json_or_error(
    *,
    agent_json: Any,
    agent_json_ref: Any,
    user_id: str | None,
    session: ChatSession,
    session_id: str | None,
    missing_message: str,
    missing_error: str = "missing_agent_json",
    invalid_error: str = "invalid_agent_json",
) -> tuple[dict[str, Any] | None, ErrorResponse | None]:
    """Resolve the graph or build the tool-facing ``ErrorResponse``.

    Wraps :func:`resolve_agent_json_input` with the resolve-error / missing-input
    branching every agent-graph tool repeats. Returns ``(graph, None)`` on
    success or ``(None, error)`` ready to return from ``_execute``.
    """
    graph, resolve_error = await resolve_agent_json_input(
        agent_json, agent_json_ref, user_id, session
    )
    if resolve_error is not None:
        return None, ErrorResponse(
            message=resolve_error, error=invalid_error, session_id=session_id
        )
    if not graph:
        return None, ErrorResponse(
            message=missing_message, error=missing_error, session_id=session_id
        )
    # Every graph tool takes no more than the save pipeline accepts, refused
    # in the one place the save path and fix_agent_graph read it from.
    if (
        too_large := agent_json_too_large(graph, session_id, user_id=user_id)
    ) is not None:
        return None, too_large
    if shape_error := _shape_error(graph, user_id=user_id):
        return None, ErrorResponse(
            message=shape_error, error=invalid_error, session_id=session_id
        )
    return graph, None


def _shape_error(graph: dict[str, Any], *, user_id: str | None = None) -> str | None:
    """Why *graph* can't be read as nodes and links, or None.

    Checked before the fixer and validator walk it, which assume objects and
    would otherwise fail with an internal error.
    """
    for key in ("nodes", "links"):
        items = graph.get(key, [])
        if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
            return f"The agent JSON's '{key}' must be a list of objects."
        if refused := [i.get("id") for i in items if not _is_short_id(i.get("id"))]:
            _log_id_limit_hit(refused[0], user_id)
            return (
                f"Each id in the agent JSON's '{key}' must be a string of at most "
                f"{MAX_GRAPH_ID_LENGTH} characters."
            )
    # The fixer and validator index a link by its endpoints, so an unhashable
    # one raises there before any check can report it.
    if refused := [
        link.get(end)
        for link in graph.get("links", [])
        for end in ("source_id", "sink_id")
        if not _is_short_id(link.get(end))
    ]:
        _log_id_limit_hit(refused[0], user_id)
        return (
            f"Each 'source_id' and 'sink_id' in the agent JSON's 'links' must be a "
            f"string of at most {MAX_GRAPH_ID_LENGTH} characters."
        )
    return None


def _log_id_limit_hit(refused: Any, user_id: str | None) -> None:
    """Report the refusal, sized by the id when it has a size."""
    log_limit_hit(
        "agent_graph_id_length",
        user_id=user_id,
        measured=len(refused) if isinstance(refused, str) else None,
        cap=MAX_GRAPH_ID_LENGTH,
    )


def _is_short_id(value: Any) -> bool:
    return value is None or (
        isinstance(value, str) and len(value) <= MAX_GRAPH_ID_LENGTH
    )


def _coerce_to_graph(value: Any) -> dict[str, Any] | None:
    """Return a graph dict from an inline object or stringified-JSON object."""
    if isinstance(value, dict) and value:
        return value
    if isinstance(value, str) and value.strip():
        parsed = _try_parse_json(value)
        if isinstance(parsed, dict) and parsed:
            return parsed
    return None


async def _resolve_ref(
    ref: str, user_id: str | None, session: ChatSession
) -> tuple[dict[str, Any] | None, str | None]:
    """Load and parse an agent graph reference into a graph dict.

    Reached from ``agent_json_ref`` or from a string ``agent_json``. Handles
    three forms: already-expanded JSON text (SDK path), a bare ``@@agptfile:``
    token (baseline path), and a plain ``workspace://`` URI or filename.
    """
    # SDK path: the file-ref wrapper already expanded the token to file text.
    inline = _coerce_to_graph(ref)
    if inline is not None:
        return inline, None

    uri = _ref_to_uri(ref)
    if uri is None:
        return None, (
            f"Could not interpret workflow reference "
            f"'{os.path.basename(ref)[:80]}' as a workspace file reference. "
            "Pass the workflow inline as agent_json, or a "
            "'workspace:///agent.json' reference as agent_json_ref."
        )

    # Sanitize the reference in error messages so we never echo the raw
    # exception text or the full workspace/directory path back to the model.
    ref_name = os.path.basename(uri) or uri
    try:
        data = await read_file_bytes(uri, user_id, session)
    except ValueError:
        return None, f"Could not read referenced workflow file '{ref_name}'."

    parsed = _try_parse_json(data.decode("utf-8", errors="replace"))
    if not isinstance(parsed, dict) or not parsed:
        return None, (
            f"Referenced workflow file '{ref_name}' did not contain a JSON "
            "object. Ensure the file holds the full workflow before "
            "referencing it."
        )
    return parsed, None


def _ref_to_uri(ref: str) -> str | None:
    """Normalise an ``agent_json_ref`` value to a workspace URI.

    Only workspace references are accepted — ``agent_json_ref`` is meant to
    point at the workspace ``agent.json`` the assistant wrote. Absolute local /
    sandbox paths are rejected so this input can't be used to read arbitrary
    files. (A ``@@agptfile:`` token still routes through the audited file-ref
    resolver, which enforces its own path allow-list.)
    """
    if ref.startswith(FILE_REF_PREFIX):
        file_ref = parse_file_ref(ref)
        return file_ref.uri if file_ref is not None else None
    if ref.startswith("workspace://"):
        return ref
    if ref.startswith("/"):
        return None
    # Treat a bare value (e.g. "agent.json") as a workspace virtual path.
    return f"workspace:///{ref}"


def _try_parse_json(text: str) -> Any:
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None


async def write_agent_json_to_workspace(
    agent_json: dict[str, Any],
    write_to: str,
    user_id: str | None,
    session_id: str | None,
    *,
    label: str,
    pass_to: str,
    fallback_note: str,
) -> tuple[str | None, str]:
    """Write an agent graph to a workspace file, pretty-printed.

    Returns ``(file reference to pass onward, message note)``. On any failure
    the reference is None and the note explains the fallback (``fallback_note``
    is the caller-specific "what to do instead" clause).
    """
    if not re.fullmatch(r"[\w][\w.-]*", write_to):
        # Don't echo the rejected value — it may carry directory structure.
        return None, (
            f" NOTE: write_to must be a plain filename without directories; "
            f"{fallback_note}"
        )
    if not user_id or not session_id:
        return None, (
            f" NOTE: write_to requires an authenticated session; {fallback_note}"
        )
    try:
        manager = await get_workspace_manager(user_id, session_id)
        rec = await manager.write_file(
            content=json.dumps(agent_json, indent=2).encode("utf-8"),
            filename=write_to,
            overwrite=True,
            # An MCP call writes at the workspace root, beside the user's own
            # files, so there it may replace only an earlier graph file. A
            # chat writes in its own folder.
            replace_internal_only=manager.session_id is None,
            # A handoff to the next tool, not something the user asked for.
            metadata={"origin": "agent-created", **WORKING_FILE_METADATA},
        )
    except WorkspaceFileExistsError:
        return None, (
            f" NOTE: the user already has a file named {write_to}, so it "
            f"was not replaced; {fallback_note}"
        )
    except Exception as e:
        logger.warning(f"Failed to write agent JSON to {write_to!r}: {e}")
        return None, (
            f" NOTE: could not write {os.path.basename(write_to)}; {fallback_note}"
        )
    ref = f"{FILE_REF_PREFIX}workspace://{rec.path}"
    return ref, (
        f" {label} written to workspace file {rec.path} — pass "
        f'agent_json="{ref}" to {pass_to} (do not re-emit the JSON).'
    )
