"""Resolve a ``run_capability`` dispatch into the tool call it is.

Deferred tools are absent from the model's tool list and reached by id
(#14569), so every engine sees the dispatcher's name where the tool's should
be. Each engine resolves the call here and then runs the inner tool through
its normal path, so the announce, the history row, the permission gate, the
circuit breaker and the frontend events all name the tool that ran.
"""

import json
import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

from backend.copilot.capabilities.registry import configured_tool, get_registry
from backend.copilot.capabilities.resolve import resolve_entry
from backend.copilot.capabilities.sources import (
    SKILL_TOOL,
    TOOL_SETS,
    expert_dispatch,
    set_action_member,
    skill_name,
)

if TYPE_CHECKING:
    from backend.copilot.tools.base import BaseTool

logger = logging.getLogger(__name__)

DISPATCHER_TOOL_NAME = "run_capability"


class DispatchedToolCall(NamedTuple):
    tool: "BaseTool"
    name: str
    args: dict[str, Any]


def resolve_tool_dispatch(
    tool_name: str, args: Mapping[str, Any] | None
) -> DispatchedToolCall | None:
    """The platform tool a ``run_capability`` or tool-set call runs, or None
    when the call is not one — another tool, a block or MCP id,
    ``validate_only``, a ``connect`` call, or a set asked for its catalogue.

    A ``skill:<name>`` id is the ``read_skill`` call that loads the skill,
    with the name taken from the id, so a skill found by search is loaded
    through the one tool path like any other skill.  An ``expert:`` id is the
    ``hire_expert`` call for that template and a ``teammate:`` id the
    ``delegate_to_expert`` call for that expert, the id bound over the input.

    Never raises: it runs on the streaming path, where a bad id must degrade to
    the dispatcher's own "unknown capability" answer rather than break the turn.
    """
    if not isinstance(args, Mapping):
        return None
    if tool_name in TOOL_SETS:
        return _resolve_set_action(tool_name, args)
    if tool_name != DISPATCHER_TOOL_NAME:
        return None
    if args.get("validate_only"):
        return None
    try:
        capability_id = str(args.get("id") or "")
        skill = skill_name(capability_id)
        expert = expert_dispatch(capability_id)
        # The id ``describe_capability`` takes for a group's action runs it too.
        group_action = set_action_member(capability_id)
        if group_action is not None:
            name, bound = group_action[2], {}
        elif skill is not None:
            name, bound = SKILL_TOOL, {"name": skill}
        elif expert is not None:
            name, bound = expert
        else:
            entry = resolve_entry(get_registry(), capability_id)
            if entry is None or entry.kind != "tool" or not entry.implementations:
                return None
            name, bound = entry.implementations[0].ref, {}
        tool = configured_tool(name)
    except Exception:
        logger.warning("Could not resolve capability dispatch", exc_info=True)
        return None
    if tool is None:
        return None
    payload = args.get("input")
    if payload is not None and not isinstance(payload, Mapping):
        # Coercing it to {} would run the tool on its defaults; the dispatcher
        # owns the "input must be an object" answer, so leave the call to it.
        return None
    if payload and payload.get("connect"):
        # A tool has nothing to connect; the dispatcher describes it instead.
        return None
    return DispatchedToolCall(tool, name, {**dict(payload or {}), **bound})


def _resolve_set_action(
    set_name: str, args: Mapping[str, Any]
) -> DispatchedToolCall | None:
    """A set's action is its member tool's call. Inputs the model put beside
    ``input`` rather than in it are taken too; ``input`` wins a clash."""
    name = TOOL_SETS[set_name].get(str(args.get("action") or ""))
    tool = configured_tool(name) if name else None
    payload = args.get("input")
    if isinstance(payload, str):
        payload = _json_object(payload)
    if tool is None or name is None:
        return None
    if payload is not None and not isinstance(payload, Mapping):
        return None
    loose = {k: v for k, v in args.items() if k not in ("action", "input")}
    return DispatchedToolCall(tool, name, {**loose, **dict(payload or {})})


def _json_object(text: str) -> Mapping[str, Any] | str:
    """*text* decoded when it is a JSON object, else *text* as it came."""
    # Text nested past the parser's depth raises RecursionError, not ValueError.
    try:
        decoded = json.loads(text)
    except (ValueError, RecursionError):
        return text
    return decoded if isinstance(decoded, Mapping) else text
