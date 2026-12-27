"""Full input/output schema for one capability, fetched on demand so the
search index never carries schemas."""

import logging
from typing import Any

from backend.copilot.capabilities.mcp_connections import custom_mcp_entry
from backend.copilot.capabilities.models import SKILL_TOOL, CapabilityEntry
from backend.copilot.capabilities.registry import configured_tool
from backend.copilot.capabilities.schema_trim import (
    collapse_large_enums,
    collapse_nested_objects,
)
from backend.copilot.capabilities.sources import expert_dispatch
from backend.copilot.capabilities.sources.mcp_catalog import setup_hint
from backend.copilot.model import ChatSession
from backend.copilot.permissions import BLOCK_GATE, MCP_GATE

from .base import BaseTool
from .capability_gates import call_denied, gate_denied, gate_denied_error
from .mcp_discovery import MCPToolLookup
from .models import (
    BlockDetailsResponse,
    CapabilityDetailsResponse,
    ErrorResponse,
    ToolResponseBase,
)
from .run_block import RunBlockTool
from .run_mcp_tool import RunMCPToolTool
from .session_registry import resolve_session_entry

logger = logging.getLogger(__name__)

UNKNOWN_ID_HINT = (
    "Unknown capability id. Use the exact 'id' from a find_capability result "
    "(tool:<name>, block:<uuid>, mcp:<host>, skill:<name>, expert:<id>)."
)

# A skill takes no input: running it is loading it.
NO_INPUT: dict[str, Any] = {"type": "object", "properties": {}}

# Each capability kind as a message names it, with its article.
_KIND_LABELS = {
    "block": "a block",
    "tool": "a platform tool",
    "skill": "a skill",
    "expert": "an expert",
}
# The gate each withholdable kind answers to, and its name in the refusal.
_DESCRIBE_GATES = {
    "block": (BLOCK_GATE, "blocks"),
    "skill": (SKILL_TOOL, SKILL_TOOL),
    "mcp_server": (MCP_GATE, "MCP servers"),
}

# Input shape for run_capability on an MCP server entry.
MCP_RUN_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "tool": {"type": "string", "description": "Tool name from the server's list."},
        "arguments": {"type": "object", "description": "Arguments for that tool."},
        "connect": {
            "type": "boolean",
            "description": (
                "Only surface the sign-in card for this server (no call). Use "
                "for 'connect to X' with no action."
            ),
        },
    },
}


class DescribeCapabilityTool(BaseTool):
    @property
    def name(self) -> str:
        return "describe_capability"

    @property
    def description(self) -> str:
        return (
            "Inputs and outputs of one capability, before its first use. "
            "Skip ids in the latest <seen_capabilities> block unless you need "
            "expand=true, or query or tool on an MCP server. Blocks return "
            "their schema, MCP servers their tools "
            "(query searches them, tool returns one tool's schema), platform "
            "tools their parameters. Large enums are sampled and "
            "nested block outputs list field names only, unless expand=true."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "id": {
                    "type": "string",
                    "description": "Capability id from find_capability.",
                },
                "expand": {
                    "type": "boolean",
                    "description": (
                        "Every enum value and nested output field; with tool, "
                        "that tool's full description and schema."
                    ),
                    "default": False,
                },
                "query": {
                    "type": "string",
                    "description": (
                        "MCP servers only: words to search the server's tools "
                        "by, e.g. 'list projects'."
                    ),
                },
                "tool": {
                    "type": "string",
                    "description": (
                        "MCP servers only: one tool's exact name, for its "
                        "description and input schema."
                    ),
                },
            },
            "required": ["id"],
        }

    @property
    def requires_auth(self) -> bool:
        return True

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        id: str = "",
        expand: bool = False,
        query: str = "",
        tool: str = "",
        **kwargs,
    ) -> ToolResponseBase:
        """Describe a capability through its existing permission and discovery gates."""
        session_id = session.session_id
        if not user_id:
            return ErrorResponse(
                message="Authentication required", session_id=session_id
            )
        entry = await resolve_session_entry(user_id, session, id)
        if entry is None and id.strip().lower().startswith("https://"):
            entry = custom_mcp_entry(id.strip())
        if entry is None:
            return ErrorResponse(message=UNKNOWN_ID_HINT, session_id=session_id)
        # Describing answers to the gate that running does. An MCP
        # description is not a local lookup -- it connects to the server to
        # list its tools -- and a block's schema is what a withheld block
        # was withheld from revealing.
        if denied := _describing_denied(entry, session_id):
            return denied
        if (query.strip() or tool.strip()) and entry.kind != "mcp_server":
            kind = _KIND_LABELS.get(entry.kind, f"a {entry.kind}")
            return ErrorResponse(
                message=(
                    f"query and tool only work on MCP servers, and '{entry.id}' is "
                    f"{kind}, so nothing was searched. Describe it without them: "
                    f"describe_capability(id='{entry.id}')."
                ),
                session_id=session_id,
            ).from_outside()
        if entry.kind == "block":
            return await _describe_block(entry, user_id, session, expand)
        if entry.kind == "skill":
            return describe_skill(entry, session_id)
        if entry.kind == "expert":
            return describe_expert(entry, session_id)
        if entry.kind == "tool":
            return _describe_tool(entry, session_id, expand)
        if entry.kind == "mcp_server":
            return await _describe_mcp(entry, user_id, session, query, tool, expand)
        return ErrorResponse(
            message=f"Capabilities of kind '{entry.kind}' cannot be described yet.",
            session_id=session_id,
        )


def _describing_denied(entry: CapabilityEntry, session_id: str) -> ErrorResponse | None:
    """The refusal for describing *entry* when its kind is withheld."""
    gate = _DESCRIBE_GATES.get(entry.kind)
    if gate is None or not gate_denied(gate[0]):
        return None
    return gate_denied_error(gate[1], session_id, describing=True)


async def _describe_block(
    entry: CapabilityEntry, user_id: str, session: ChatSession, expand: bool
) -> ToolResponseBase:
    block_id = _block_ref(entry) or ""
    result = await RunBlockTool()._execute(
        user_id, session, block_id=block_id, input_data={}, validate_only=True
    )
    if isinstance(result, BlockDetailsResponse):
        result.message = (
            f"{result.message} Run it with run_capability(id='{entry.id}', "
            "input={...}); credentials are resolved by the platform."
        )
        if not expand:
            result.block.inputs = collapse_large_enums(result.block.inputs)
            # Inputs stay whole: the model has to build them. Outputs it only
            # reads or links, and a nested output model is most of a large
            # block's schema (SECRT-2682).
            outputs = collapse_large_enums(result.block.outputs)
            result.block.outputs = collapse_nested_objects(outputs)
            if result.block.outputs != outputs:
                result.message += (
                    " Nested output objects list their field names only; "
                    "describe again with expand=true for their types."
                )
    return result


def describe_skill(entry: CapabilityEntry, session_id: str) -> ToolResponseBase:
    """What a skill is for.  Its body is not repeated here: running the
    capability loads it, package files included."""
    return CapabilityDetailsResponse(
        message=(
            f"Skill '{entry.name}': {entry.description} Load it with "
            f"run_capability(id='{entry.id}', input={{}}) and read the body "
            "before acting on the task it covers."
        ),
        capability=entry.listing(),
        parameters=NO_INPUT,
        session_id=session_id,
    ).from_outside()


def describe_expert(entry: CapabilityEntry, session_id: str) -> ToolResponseBase:
    """What running an expert id does: propose hiring a roster template, or
    hand a teammate a task.  The id carries the expert, so the input is the
    rest of that tool's parameters."""
    dispatch = expert_dispatch(entry.id)
    tool = configured_tool(dispatch[0]) if dispatch else None
    if dispatch is None or tool is None:
        return ErrorResponse(
            message=UNKNOWN_ID_HINT, session_id=session_id
        ).from_outside()
    name, bound = dispatch
    if gate_denied(name):
        return gate_denied_error(name, session_id, describing=True)
    action = "On the user's team" if entry.hired else "On the roster, not yet hired"
    return CapabilityDetailsResponse(
        message=(
            f"{entry.name} — {entry.purpose} {action}: run_capability("
            f"id='{entry.id}', input={{...}}) calls {name}. {tool.description}"
        ),
        capability=entry.listing(),
        parameters=_without_properties(tool.model_parameters, set(bound)),
        session_id=session_id,
    ).from_outside()


def _without_properties(schema: dict[str, Any], names: set[str]) -> dict[str, Any]:
    return {
        **schema,
        "properties": {
            key: value
            for key, value in (schema.get("properties") or {}).items()
            if key not in names
        },
        "required": [key for key in schema.get("required") or [] if key not in names],
    }


def _describe_tool(
    entry: CapabilityEntry, session_id: str, expand: bool
) -> ToolResponseBase:
    name = entry.implementations[0].ref
    tool = configured_tool(name)
    if tool is None:
        return ErrorResponse(message=UNKNOWN_ID_HINT, session_id=session_id)
    if call_denied(tool.answers_to(None)):
        return gate_denied_error(name, session_id, describing=True)
    parameters = tool.model_parameters
    parameters = parameters if expand else collapse_large_enums(parameters)
    return CapabilityDetailsResponse(
        message=(
            f"{tool.description} Run it with run_capability(id='{entry.id}', "
            "input={...}) where input matches these parameters."
        ),
        capability=entry.listing(),
        parameters=parameters,
        session_id=session_id,
    )


async def _describe_mcp(
    entry: CapabilityEntry,
    user_id: str,
    session: ChatSession,
    query: str,
    tool: str,
    expand: bool,
) -> ToolResponseBase:
    server_url = entry.implementations[0].ref
    if not server_url:
        return ErrorResponse(
            message=setup_hint(entry.schema_ref or entry.id),
            session_id=session.session_id,
        )
    lookup = MCPToolLookup(
        query=query,
        tool=tool.strip(),
        expand=expand,
        capability_id=entry.id,
        server_name=entry.name,
    )
    return await RunMCPToolTool()._execute(
        user_id, session, server_url=server_url, lookup=lookup
    )


def _block_ref(entry: CapabilityEntry) -> str | None:
    return next(
        (impl.ref for impl in entry.implementations if impl.kind == "block"), None
    )
