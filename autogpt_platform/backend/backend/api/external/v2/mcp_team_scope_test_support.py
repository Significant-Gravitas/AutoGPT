"""How each tool the MCP server exposes reaches a team's rows, for
`mcp_team_scope_db_test.py`: the ways a key pinned to team A is tried with
another place's rows, the listings that show team A's own, and the tools
nothing of a team's is reached through, each with its reason."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .key_scope_test_support import Rows, secret

# Team A, which the key is pinned to, team B, and the organization's home.
A, B, HOME = "alpha", "bravo", "home"


class Place(BaseModel):
    """One place's rows, and its workspace file, as a tool names them."""

    place: str
    rows: Rows
    file: str
    path: str

    @property
    def name(self) -> str:
        return f"Workflow {self.place}"

    @property
    def ref(self) -> str:
        return f"workspace://{self.path}"

    def markers(self) -> set[str]:
        """What of this place's an answer to another place's key may not hold."""
        r = self.rows
        ids = {r.graph, r.entry, r.run, r.preset, r.folder, r.schedule, self.file}
        names = {self.name, f"Folder {self.place}", f"Preset {self.place}"}
        return ids | names | {self.path, secret(self.place)}


class Way(BaseModel):
    """One way a tool reaches a row: its arguments naming the other place's
    row (*o*), with team A's (*a*) where the call needs a second id, and the
    words its refusal answers with; "" where the answer may be any that
    holds nothing of the other place's, as a search by name may find A's."""

    args: Callable[[Place, Place], dict[str, Any]]
    says: str = "not found"


class Listing(BaseModel):
    """A tool's listing of a team's rows, asked for with team A's ids where it
    takes one, and team A's row it shows."""

    args: Callable[[Place], dict[str, Any]]
    shows: Callable[[Place], str]


_NO_GRAPH = "No workflow with graph_id"
_UNREAD = "Could not read referenced workflow file"

# Keyed "tool.argument", with what tells two ways through one argument apart.
WAYS: dict[str, Way] = {
    # Checked by the server before the tool runs (mcp_tenancy.TENANTED_ARGS).
    "create_agent.library_agent_ids": Way(
        args=lambda a, o: {"library_agent_ids": [o.rows.entry]}
    ),
    "create_agent.folder_id": Way(args=lambda a, o: {"folder_id": o.rows.folder}),
    "customize_agent.library_agent_ids": Way(
        args=lambda a, o: {"library_agent_ids": [o.rows.entry]}
    ),
    "customize_agent.folder_id": Way(args=lambda a, o: {"folder_id": o.rows.folder}),
    "edit_agent.agent_id": Way(args=lambda a, o: {"agent_id": o.rows.graph}),
    "edit_agent.agent_id by entry": Way(args=lambda a, o: {"agent_id": o.rows.entry}),
    "edit_agent.library_agent_ids": Way(
        args=lambda a, o: {
            "agent_id": a.rows.graph,
            "library_agent_ids": [o.rows.entry],
        }
    ),
    "find_library_agent.agent_id": Way(args=lambda a, o: {"agent_id": o.rows.entry}),
    "run_agent.library_agent_id": Way(
        args=lambda a, o: {"library_agent_id": o.rows.entry}
    ),
    "view_agent_output.library_agent_id": Way(
        args=lambda a, o: {"library_agent_id": o.rows.entry}
    ),
    "view_agent_output.execution_id": Way(
        args=lambda a, o: {"execution_id": o.rows.run}
    ),
    "share_run.run_id": Way(args=lambda a, o: {"run_id": o.rows.run}),
    "unshare_run.run_id": Way(args=lambda a, o: {"run_id": o.rows.run}),
    "list_schedules.library_agent_id": Way(
        args=lambda a, o: {"library_agent_id": o.rows.entry}
    ),
    "create_folder.parent_id": Way(
        args=lambda a, o: {"name": "New", "parent_id": o.rows.folder}
    ),
    "list_folders.parent_id": Way(args=lambda a, o: {"parent_id": o.rows.folder}),
    "update_folder.folder_id": Way(
        args=lambda a, o: {"folder_id": o.rows.folder, "name": "Renamed"}
    ),
    "delete_folder.folder_id": Way(args=lambda a, o: {"folder_id": o.rows.folder}),
    "move_folder.folder_id": Way(args=lambda a, o: {"folder_id": o.rows.folder}),
    "move_folder.target_parent_id": Way(
        args=lambda a, o: {
            "folder_id": a.rows.folder,
            "target_parent_id": o.rows.folder,
        }
    ),
    "move_agents_to_folder.agent_ids": Way(
        args=lambda a, o: {"agent_ids": [o.rows.entry], "folder_id": a.rows.folder}
    ),
    "move_agents_to_folder.folder_id": Way(
        args=lambda a, o: {"agent_ids": [a.rows.entry], "folder_id": o.rows.folder}
    ),
    "list_presets.library_agent_id": Way(
        args=lambda a, o: {"library_agent_id": o.rows.entry}
    ),
    "list_presets.graph_id": Way(args=lambda a, o: {"graph_id": o.rows.graph}),
    "update_preset.preset_id": Way(
        args=lambda a, o: {"preset_id": o.rows.preset, "name": "Renamed"}
    ),
    "delete_preset.preset_id": Way(args=lambda a, o: {"preset_id": o.rows.preset}),
    "list_agent_triggers.library_agent_id": Way(
        args=lambda a, o: {"library_agent_id": o.rows.entry}
    ),
    "setup_agent_webhook_trigger.library_agent_id": Way(
        args=lambda a, o: {"name": "Hook", "library_agent_id": o.rows.entry}
    ),
    "setup_agent_webhook_trigger.graph_id": Way(
        args=lambda a, o: {"name": "Hook", "graph_id": o.rows.graph}
    ),
    # Looked up by the tool, in the organization and team the call acts in.
    "list_schedules.graph_id": Way(
        args=lambda a, o: {"graph_id": o.rows.graph}, says=_NO_GRAPH
    ),
    "delete_schedule.schedule_id": Way(
        args=lambda a, o: {"schedule_id": o.rows.schedule}
    ),
    "pause_schedule.schedule_id": Way(
        args=lambda a, o: {"schedule_id": o.rows.schedule}
    ),
    "resume_schedule.schedule_id": Way(
        args=lambda a, o: {"schedule_id": o.rows.schedule}
    ),
    "read_workspace_file.file_id": Way(args=lambda a, o: {"file_id": o.file}),
    "read_workspace_file.path": Way(args=lambda a, o: {"path": o.path}),
    "delete_workspace_file.file_id": Way(args=lambda a, o: {"file_id": o.file}),
    "delete_workspace_file.path": Way(args=lambda a, o: {"path": o.path}),
    "write_workspace_file.path": Way(
        args=lambda a, o: {
            "filename": Path(o.path).name,
            "path": o.path,
            "content": "replaced",
            "overwrite": True,
        },
        says="",
    ),
    "validate_agent_graph.agent_json_ref": Way(
        args=lambda a, o: {"agent_json_ref": o.ref}, says=_UNREAD
    ),
    "create_agent.agent_json_ref": Way(
        args=lambda a, o: {"agent_json_ref": o.ref, "library_check_ack": True},
        says=_UNREAD,
    ),
    "customize_agent.agent_json_ref": Way(
        args=lambda a, o: {"agent_json_ref": o.ref}, says=_UNREAD
    ),
    "edit_agent.agent_json_ref": Way(
        args=lambda a, o: {"agent_id": a.rows.graph, "agent_json_ref": o.ref},
        says=_UNREAD,
    ),
    "find_library_agent.query by name": Way(
        args=lambda a, o: {"query": o.name}, says=""
    ),
    "find_library_agent.query by id": Way(
        args=lambda a, o: {"query": o.rows.entry}, says=""
    ),
    "view_agent_output.agent_name": Way(
        args=lambda a, o: {"agent_name": o.name}, says=""
    ),
}

# Keyed by tool, with what tells two listings of one tool apart.
LISTINGS: dict[str, Listing] = {
    "find_library_agent": Listing(args=lambda a: {"query": ""}, shows=lambda a: a.name),
    "list_folders": Listing(args=lambda a: {}, shows=lambda a: a.rows.folder),
    "list_presets": Listing(args=lambda a: {}, shows=lambda a: a.rows.preset),
    "list_presets by workflow": Listing(
        args=lambda a: {"graph_id": a.rows.graph}, shows=lambda a: a.rows.preset
    ),
    "list_presets by entry": Listing(
        args=lambda a: {"library_agent_id": a.rows.entry},
        shows=lambda a: a.rows.preset,
    ),
    "list_schedules": Listing(args=lambda a: {}, shows=lambda a: a.rows.schedule),
    "list_schedules by workflow": Listing(
        args=lambda a: {"graph_id": a.rows.graph}, shows=lambda a: a.rows.schedule
    ),
    "list_schedules by entry": Listing(
        args=lambda a: {"library_agent_id": a.rows.entry},
        shows=lambda a: a.rows.schedule,
    ),
    "list_workspace_files": Listing(args=lambda a: {}, shows=lambda a: a.file),
}

NOT_TEAM_OWNED: dict[str, str] = {
    "find_agent": "searches the public marketplace",
    "get_agent_building_guide": "answers with the same guide in every team",
    "get_doc_page": "reads the public documentation",
    "search_docs": "searches the public documentation",
    "get_platform_info": "answers about the organization's plan, which its teams share",
}


def tool_of(key: str) -> str:
    """The tool a key of `WAYS` or `LISTINGS` calls."""
    return key.split(" ")[0].split(".")[0]
