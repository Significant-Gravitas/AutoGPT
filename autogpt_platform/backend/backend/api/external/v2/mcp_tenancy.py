"""Keep the ids an MCP call names inside the organization it acts in.

The Copilot tools look rows up by user. A v2 credential is bound to one
organization, and the REST API answers 404 for a row tagged with another
(`tenancy.in_tenant`); this gives an MCP call the same answer, before the tool
runs. Tools that list or search on their own filter what they return through
`copilot.tools.external_scope`.

Every argument of an exposed tool that looks like an id is classified below;
mcp_tenancy_test.py fails on one that isn't.
"""

import logging
from enum import Enum
from typing import Any

from mcp.server.fastmcp.exceptions import ToolError

from backend.copilot.tools.external_scope import in_tenant
from backend.copilot.tools.models import ErrorResponse
from backend.data.db_accessors import execution_db, graph_db, library_db
from backend.util.exceptions import NotFoundError

logger = logging.getLogger(__name__)


class IdKind(Enum):
    LIBRARY_AGENT = "Library workflow"
    FOLDER = "Folder"
    RUN = "Run"
    PRESET = "Preset"


# Each kind's not-found message and code, as the tools word a miss: the
# library's folder lookup ("Folder #x"), view_agent_output's run and workflow
# lookups, and the preset tools.
_NOT_FOUND = {
    IdKind.LIBRARY_AGENT: ("Library workflow '{}' not found", "agent_not_found"),
    IdKind.FOLDER: ("Folder #{} not found", "folder_not_found"),
    IdKind.RUN: ("Execution '{}' not found", "execution_not_found"),
    IdKind.PRESET: ("Preset '{}' not found.", "preset_not_found"),
}


class NotInTenant(Exception):
    """An id the call named belongs to another organization.

    Answered as an id that names nothing is, a not-found error worded as the
    tools word a miss, so the reply doesn't tell the caller the id exists
    elsewhere.
    """

    def __init__(self, kind: IdKind, value: str) -> None:
        message, code = _NOT_FOUND[kind]
        super().__init__(message.format(value))
        self.reply = ErrorResponse(message=str(self), error=code, session_id=None)


AGENT = IdKind.LIBRARY_AGENT
FOLDER = IdKind.FOLDER
RUN = IdKind.RUN
PRESET = IdKind.PRESET

# Per tool, the arguments that name an organization's row. An agent id may be
# a library agent id or a graph id, as the tools accept either.
TENANTED_ARGS: dict[str, dict[str, IdKind]] = {
    "create_agent": {"library_agent_ids": AGENT, "folder_id": FOLDER},
    "customize_agent": {"library_agent_ids": AGENT, "folder_id": FOLDER},
    "edit_agent": {"agent_id": AGENT, "library_agent_ids": AGENT},
    "find_library_agent": {"agent_id": AGENT},
    "run_agent": {"library_agent_id": AGENT},
    "view_agent_output": {"library_agent_id": AGENT, "execution_id": RUN},
    "list_schedules": {"library_agent_id": AGENT},
    "create_folder": {"parent_id": FOLDER},
    "list_folders": {"parent_id": FOLDER},
    "update_folder": {"folder_id": FOLDER},
    "delete_folder": {"folder_id": FOLDER},
    "move_folder": {"folder_id": FOLDER, "target_parent_id": FOLDER},
    "move_agents_to_folder": {"agent_ids": AGENT, "folder_id": FOLDER},
    "list_presets": {"library_agent_id": AGENT, "graph_id": AGENT},
    "update_preset": {"preset_id": PRESET},
    "delete_preset": {"preset_id": PRESET},
    "list_agent_triggers": {"library_agent_id": AGENT},
    "setup_agent_webhook_trigger": {"library_agent_id": AGENT, "graph_id": AGENT},
}

# Arguments that look like ids but name no organization's row, with the reason.
UNTENANTED_ARGS: dict[str, dict[str, str]] = {
    "delete_schedule": {
        "schedule_id": "the schedule tools only find the organization's schedules",
    },
    "list_schedules": {
        "graph_id": "the schedule tools only list the organization's schedules",
    },
    "read_workspace_file": {"file_id": "workspace files belong to the user"},
    "delete_workspace_file": {"file_id": "workspace files belong to the user"},
    "list_workspace_files": {"folder_id": "a workspace folder, the user's own"},
    "run_agent": {"username_agent_slug": "names a public marketplace listing"},
    "view_agent_output": {"store_slug": "names a public marketplace listing"},
}


def strip_tenanted_ids(tool_name: str, args: dict[str, Any]) -> None:
    """Strip, in place, each id `check_ids_in_tenant` reads, so the tool gets
    the id that was checked: a padded one would pass and then miss.

    A blank id names nothing and stays as sent, for the tool to answer as not
    found: stripped to "", a tool reads it as no folder at all."""
    for arg in TENANTED_ARGS.get(tool_name, {}):
        value = args.get(arg)
        if isinstance(value, str):
            args[arg] = value.strip() or value
        elif isinstance(value, list):
            args[arg] = [(v.strip() or v) if isinstance(v, str) else v for v in value]


async def check_ids_in_tenant(
    tool_name: str, args: dict[str, Any], user_id: str, organization_id: str
) -> None:
    """Refuse a call naming a row tagged with another organization, with
    `NotInTenant`.

    An id that names nothing passes; the tool says it wasn't found.
    """
    for arg, kind in TENANTED_ARGS.get(tool_name, {}).items():
        for value in _ids(args.get(arg)):
            try:
                allowed = await _in_tenant(kind, value, user_id, organization_id)
            except Exception as exc:
                logger.exception(f"MCP tenancy check failed on {tool_name}.{arg}")
                raise ToolError("Couldn't check access; retry shortly") from exc
            if not allowed:
                raise NotInTenant(kind, value)


def _ids(value: Any) -> list[str]:
    """The ids an argument holds, normalised the way the tools read them."""
    values = value if isinstance(value, list) else [value]
    return [v.strip() for v in values if isinstance(v, str) and v.strip()]


async def _in_tenant(
    kind: IdKind, value: str, user_id: str, organization_id: str
) -> bool:
    match kind:
        case IdKind.LIBRARY_AGENT:
            organizations = await _agent_organizations(value, user_id)
        case IdKind.FOLDER:
            organizations = await _folder_organizations(value, user_id)
        case IdKind.RUN:
            run = await execution_db().get_graph_execution_meta(
                user_id=user_id, execution_id=value
            )
            organizations = [run.organization_id] if run else []
        case IdKind.PRESET:
            preset = await library_db().get_preset(user_id=user_id, preset_id=value)
            organizations = [preset.organization_id] if preset else []
    return all(in_tenant(org, organization_id) for org in organizations)


async def _agent_organizations(value: str, user_id: str) -> list[str | None]:
    """The organization of every row the id could name, as the tools resolve it.

    A library agent by its own id or by its graph's; failing both, a graph of
    the user's own with no library entry, which ``edit_agent`` opens directly.
    """
    lib = library_db()
    try:
        by_id = await lib.get_library_agent(value, user_id)
    except NotFoundError:
        by_id = None
    by_graph = await lib.get_library_agent_by_graph_id(
        user_id, value, include_archived=True
    )
    organizations = [a.organization_id for a in (by_id, by_graph) if a is not None]
    if organizations:
        return organizations
    graph = await graph_db().get_graph(value, None, user_id=user_id)
    if graph is not None and graph.user_id == user_id:
        return [graph.organization_id]
    return []


async def _folder_organizations(value: str, user_id: str) -> list[str | None]:
    try:
        folder = await library_db().get_folder(value, user_id)
    except NotFoundError:
        return []
    return [folder.organization_id]
