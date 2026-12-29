"""Keep the ids an MCP call names inside what its credential reaches.

The Copilot tools look rows up by user. A v2 credential is bound to one
organization, and to one team of it when it is restricted to one, and the
REST API answers 404 for a row outside them (`tenancy.reaches`); this gives an
MCP call the same answer, before the tool runs. Tools that list or search on
their own filter what they return through `copilot.tools.external_scope`.

Every argument of an exposed tool that looks like an id is classified below;
mcp_tenancy_test.py fails on one that isn't.
"""

import logging
from enum import Enum
from typing import Any

from mcp.server.mcpserver.exceptions import ToolError

from backend.copilot.tools.agent_generator.core import MAX_LIBRARY_AGENT_IDS
from backend.copilot.tools.external_scope import in_tenant
from backend.copilot.tools.models import ErrorResponse
from backend.data.db_accessors import execution_db, graph_db, library_db
from backend.util.text_limits import MAX_LIST_ENTRIES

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
    """An id the call named belongs to another organization, or another team
    than the one the credential is restricted to.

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
    "share_run": {"run_id": RUN},
    "unshare_run": {"run_id": RUN},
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

# Lists not named here stop at MAX_LIST_ENTRIES.
_LIST_LIMITS = {"library_agent_ids": MAX_LIBRARY_AGENT_IDS}

# Arguments that look like ids but name no organization's row, with the reason.
UNTENANTED_ARGS: dict[str, dict[str, str]] = {
    "delete_schedule": {
        "schedule_id": "the schedule tools only find the organization's schedules",
    },
    "pause_schedule": {
        "schedule_id": "the schedule tools only find the organization's schedules",
    },
    "resume_schedule": {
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

    An argument of another shape than the tool takes is refused first, as the
    check refuses it, so each one is stripped by its name alone: a list for an
    `_ids` argument, one id otherwise. A blank id names nothing and stays as
    sent, for the tool to answer as not found: stripped to "", a tool reads it
    as no folder at all."""
    tenanted = TENANTED_ARGS.get(tool_name, {})
    for arg in tenanted:
        _check_shape(arg, args.get(arg))
    for arg in tenanted:
        value = args.get(arg)
        if value is None:
            continue
        if arg.endswith("_ids"):
            args[arg] = [_stripped(v) for v in value]
        else:
            args[arg] = _stripped(value)


def _stripped(value: str) -> str:
    return value.strip() or value


async def check_ids_in_tenant(
    tool_name: str,
    args: dict[str, Any],
    user_id: str,
    organization_id: str,
    team_id_restriction: str | None = None,
) -> None:
    """Refuse a call naming a row the credential doesn't reach, with
    `NotInTenant`: one tagged with another organization, or, for a credential
    restricted to a team, one outside that team. Every row an id names must
    be reached: a graph id can name entries in several places.

    An id that names nothing passes; the tool says it wasn't found. An argument
    of another type or length than the tool takes is refused before any lookup.
    """
    tenanted = TENANTED_ARGS.get(tool_name, {})
    for arg in tenanted:
        _check_shape(arg, args.get(arg))

    for arg, kind in tenanted.items():
        values = _ids(args.get(arg))
        if not values:
            continue
        try:
            scopes = await _scopes(kind, values, user_id)
        except Exception as exc:
            logger.exception(f"MCP tenancy check failed on {tool_name}.{arg}")
            raise ToolError("Couldn't check access; retry shortly") from exc
        for value in values:
            if not all(
                _reached(scope, organization_id, team_id_restriction)
                for scope in scopes.get(value, [])
            ):
                raise NotInTenant(kind, value)


def _reached(
    scope: tuple[str | None, str | None],
    organization_id: str,
    team_id_restriction: str | None,
) -> bool:
    """As `tenancy.reaches`: never another organization; for a credential
    restricted to a team, that team of its organization only."""
    row_organization, row_team = scope
    if team_id_restriction is not None:
        return (row_organization, row_team) == (organization_id, team_id_restriction)
    return in_tenant(row_organization, organization_id)


def _check_shape(arg: str, value: Any) -> None:
    if value is None:
        return
    if not arg.endswith("_ids"):
        if not isinstance(value, str):
            raise ToolError(f"{arg} must be a single id")
        return
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ToolError(f"{arg} must be a list of ids")
    limit = _LIST_LIMITS.get(arg, MAX_LIST_ENTRIES)
    if len(value) > limit:
        raise ToolError(f"{arg} takes at most {limit} ids")


def _ids(value: Any) -> list[str]:
    """The ids an argument holds, each once, normalised the way the tools read them."""
    values = value if isinstance(value, list) else [value]
    return list(
        dict.fromkeys(v.strip() for v in values if isinstance(v, str) and v.strip())
    )


_Scope = tuple[str | None, str | None]


async def _scopes(
    kind: IdKind, values: list[str], user_id: str
) -> dict[str, list[_Scope]]:
    """For each id, the organization and team of every row it could name."""
    match kind:
        case IdKind.LIBRARY_AGENT:
            return await _agent_scopes(values, user_id)
        case IdKind.FOLDER:
            return {v: await _folder_scopes(v, user_id) for v in values}
        case IdKind.RUN:
            return {v: await _run_scopes(v, user_id) for v in values}
        case IdKind.PRESET:
            return {v: await _preset_scopes(v, user_id) for v in values}


async def _agent_scopes(values: list[str], user_id: str) -> dict[str, list[_Scope]]:
    """The scope of every row each id could name, as the tools resolve it.

    A library agent by its own id or by its graph's; failing both, a graph
    with no library entry, which ``edit_agent`` opens directly. Each the
    user's own, or one a team or organization owns where they are a member:
    in a company organization, new work is its team's or its own. Two reads
    of the tags alone, however many ids are listed.
    """
    scopes = await library_db().get_library_agent_scopes_by_any_id(user_id, values)
    if unlisted := [value for value in values if value not in scopes]:
        owned = await graph_db().get_owned_graph_scopes(user_id, unlisted)
        scopes.update({graph_id: [scope] for graph_id, scope in owned.items()})
    return scopes


async def _folder_scopes(value: str, user_id: str) -> list[_Scope]:
    scope = await library_db().get_folder_scope(value, user_id)
    return [scope] if scope else []


async def _run_scopes(value: str, user_id: str) -> list[_Scope]:
    run = await execution_db().get_graph_execution_meta(
        user_id=user_id, execution_id=value
    )
    return [(run.organization_id, run.team_id)] if run else []


async def _preset_scopes(value: str, user_id: str) -> list[_Scope]:
    preset = await library_db().get_preset(user_id=user_id, preset_id=value)
    return [(preset.organization_id, preset.team_id)] if preset else []
