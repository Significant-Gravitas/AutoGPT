"""The title and behaviour hints each MCP tool is listed with.

MCP clients show a tool's title to the person using it and read the hints to
decide when to ask before a call. Claude's connectors directory requires a
title and a read-only or destructive hint on every tool, OpenAI's apps
directory requires the read-only, destructive and open-world hints, and both
reviews check the hints against what the tool does. So every exposed tool is
listed here by hand, and ``mcp_tool_hints_test.py`` fails on one that isn't.

A tool is classified by the most it can do with any argument it accepts:

* read-only: it never creates, changes, deletes or sends anything.
* destructive: it can change or delete something that already exists. A
  workflow run counts, because it does whatever its blocks do.
* idempotent: repeating the same call changes nothing further.
* open world: it reaches the public internet, or a service outside the
  caller's AutoGPT account, such as a webhook on another service or whatever a
  workflow run calls.
"""

from mcp.types import ToolAnnotations


def tool_hints(name: str) -> ToolAnnotations:
    """The title and hints a tool is listed with.

    A tool missing from the table gets the most cautious hints, and a title
    that isn't its name, which can say agent or graph, rather than taking the
    MCP server down; `mcp_tool_hints_test.py` keeps one from shipping.
    """
    if hints := MCP_TOOL_HINTS.get(name):
        return hints
    return _hints(
        "AutoGPT tool",
        read_only=False,
        destructive=True,
        idempotent=False,
        open_world=True,
    )


def _hints(
    title: str,
    *,
    read_only: bool,
    destructive: bool,
    idempotent: bool,
    open_world: bool,
) -> ToolAnnotations:
    return ToolAnnotations(
        title=title,
        read_only_hint=read_only,
        destructive_hint=destructive,
        idempotent_hint=idempotent,
        open_world_hint=open_world,
    )


def _read(title: str, *, open_world: bool = False) -> ToolAnnotations:
    """A tool that only looks something up."""
    return _hints(
        title, read_only=True, destructive=False, idempotent=True, open_world=open_world
    )


MCP_TOOL_HINTS: dict[str, ToolAnnotations] = {
    # Lookups inside the caller's account and AutoGPT's own catalog and docs
    "find_agent": _read("Find marketplace workflows"),
    "list_folders": _read("List library folders"),
    "list_agent_triggers": _read("List a workflow's triggers"),
    "list_presets": _read("List templates and triggers"),
    "list_schedules": _read("List schedules"),
    "view_agent_output": _read("View a workflow's run results"),
    "list_workspace_files": _read("List your files"),
    "read_workspace_file": _read("Read a file"),
    "get_platform_info": _read("Get your subscription details"),
    "search_docs": _read("Search the AutoGPT docs"),
    "get_doc_page": _read("Read an AutoGPT docs page"),
    "get_agent_building_guide": _read("Get the workflow building guide"),
    # Checks JSON it's given, or reads it from the caller's files
    "validate_agent_graph": _read("Check a workflow's JSON"),
    # `write_graph_to` saves the result over a workspace file, under a new file
    # ID each time
    "find_library_agent": _hints(
        "Find workflows in your library",
        read_only=False,
        destructive=True,
        idempotent=False,
        open_world=False,
    ),
    # Each call saves a new workflow, whatever ID the JSON carries
    "create_agent": _hints(
        "Create a workflow",
        read_only=False,
        destructive=False,
        idempotent=False,
        open_world=False,
    ),
    "customize_agent": _hints(
        "Customize a marketplace workflow",
        read_only=False,
        destructive=False,
        idempotent=False,
        open_world=False,
    ),
    # A second folder with the same name in the same place is refused
    "create_folder": _hints(
        "Create a library folder",
        read_only=False,
        destructive=False,
        idempotent=True,
        open_world=False,
    ),
    # Registers a webhook with the service the trigger listens to, and then
    # starts a run on every event; a run does whatever its blocks do.
    "setup_agent_webhook_trigger": _hints(
        "Set up a webhook trigger",
        read_only=False,
        destructive=True,
        idempotent=False,
        open_world=True,
    ),
    # Change or delete what exists. Replacing an active workflow's version can
    # deregister a webhook its old version's trigger held with its service.
    "edit_agent": _hints(
        "Edit a workflow",
        read_only=False,
        destructive=True,
        idempotent=False,
        open_world=True,
    ),
    "update_folder": _hints(
        "Update a library folder",
        read_only=False,
        destructive=True,
        idempotent=True,
        open_world=False,
    ),
    "move_folder": _hints(
        "Move a library folder",
        read_only=False,
        destructive=True,
        idempotent=True,
        open_world=False,
    ),
    "move_agents_to_folder": _hints(
        "Move workflows to a folder",
        read_only=False,
        destructive=True,
        idempotent=True,
        open_world=False,
    ),
    "delete_folder": _hints(
        "Delete a library folder",
        read_only=False,
        destructive=True,
        idempotent=True,
        open_world=False,
    ),
    "delete_schedule": _hints(
        "Delete a schedule",
        read_only=False,
        destructive=True,
        idempotent=True,
        open_world=False,
    ),
    # Puts the run's outputs on a public page anyone with the link can open,
    # and each call issues a new link, so the last one stops working
    "share_run": _hints(
        "Share a run publicly",
        read_only=False,
        destructive=True,
        idempotent=False,
        open_world=True,
    ),
    # Takes the public page down; a run that isn't shared stays as it is
    "unshare_run": _hints(
        "Stop sharing a run",
        read_only=False,
        destructive=True,
        idempotent=True,
        open_world=False,
    ),
    # A paused schedule starts no runs until it's resumed
    "pause_schedule": _hints(
        "Pause a schedule",
        read_only=False,
        destructive=True,
        idempotent=True,
        open_world=False,
    ),
    # A resumed schedule starts runs again, which do whatever the workflow's
    # blocks do
    "resume_schedule": _hints(
        "Resume a schedule",
        read_only=False,
        destructive=True,
        idempotent=True,
        open_world=True,
    ),
    # `overwrite` replaces a file, under a new file ID each time
    "write_workspace_file": _hints(
        "Write a file",
        read_only=False,
        destructive=True,
        idempotent=False,
        open_world=False,
    ),
    "delete_workspace_file": _hints(
        "Delete a file",
        read_only=False,
        destructive=True,
        idempotent=True,
        open_world=False,
    ),
    # New trigger config re-registers the webhook with its service
    "update_preset": _hints(
        "Update a template or trigger",
        read_only=False,
        destructive=True,
        idempotent=False,
        open_world=True,
    ),
    # A trigger's webhook is deregistered from its service
    "delete_preset": _hints(
        "Delete a template or trigger",
        read_only=False,
        destructive=True,
        idempotent=True,
        open_world=True,
    ),
    # A run does whatever the workflow's blocks do
    "run_agent": _hints(
        "Run or schedule a workflow",
        read_only=False,
        destructive=True,
        idempotent=False,
        open_world=True,
    ),
}
