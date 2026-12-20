"""What Otto reads when it lists, searches or looks up an MCP server's tools,
each message built from the counts it states."""


def listing_message(count: int, host: str) -> str:
    return (
        f"Discovered {count} tool(s) on {host}. Full input "
        "schemas are omitted to save context — `params` lists each "
        "tool's argument names with required ones marked `*`. Call "
        "run_capability again with input {tool, arguments} to "
        "execute one; if the arguments are wrong, the error response "
        "includes a schema hint for that tool. Do NOT re-run "
        "discovery after an argument error."
    )


def names_message(
    name: str, capability_id: str, total: int, searchable: int, shown: int
) -> str:
    names = (
        "`tool_names` has their names only."
        if shown == total
        else f"`tool_names` has names only, for {shown} of them."
    )
    message = (
        f"{name} lists {total} tools, too many to show with details, so {names} "
        f"Search them with describe_capability(id='{capability_id}', "
        "query='<what you need>'), or read one tool's description and input "
        f"schema with describe_capability(id='{capability_id}', tool='<name>'). "
        f"{run_hint(capability_id)}"
    )
    if shown < searchable:
        message += (
            f" Search also covers the {searchable - shown} tool(s) whose names "
            "are not shown."
        )
    return message


def search_message(
    name: str,
    capability_id: str,
    query: str,
    matched: int,
    shown: int,
    total: int,
    searchable: int,
) -> str:
    found = (
        f"{matched} of {name}'s {total} tools match '{query}'."
        if searchable == total
        else f"{matched} of the {searchable} tools searched on {name} match "
        f"'{query}'."
    )
    return (
        f"{found} The best {shown} are listed, best first; `params` names each "
        f"tool's arguments, required ones marked *. {run_hint(capability_id)} "
        "For a tool's full description and input schema first, "
        f"describe_capability(id='{capability_id}', tool='<name>'). If none "
        "fits, search again with other words."
    )


def no_matches_message(
    name: str, query: str, total: int, searchable: int, shown: int
) -> str:
    listed = f"its {total} tools" if shown == total else f"{shown} of its {total} tools"
    message = (
        f"No tool on {name} matches '{query}'. `tool_names` lists {listed}; "
        "search again with other words, such as part of a tool's name."
    )
    if shown < searchable:
        message += f" Search covers the {searchable - shown} not shown too."
    return message


def outside_note(
    total: int, searchable: int, search_max_tools: int, name_max_chars: int
) -> str:
    """Said whenever the names and search leave tools out."""
    if searchable == total:
        return ""
    return (
        f" {total - searchable} of its {total} tools are outside the names and "
        f"search (past the first {search_max_tools}, or a name over "
        f"{name_max_chars} characters); describe_capability with "
        "tool='<exact name>' and run_capability still reach them."
    )


def one_tool_message(tool: str, name: str, capability_id: str) -> str:
    return (
        f"'{tool}' on {name}: its description and input schema. Run it with "
        f"run_capability(id='{capability_id}', input={{'tool': '{tool}', "
        "'arguments': {...}})."
    )


def shortened_note(expanded: bool, fits_expanded: bool) -> str:
    if expanded:
        return (
            " Part of it is still shortened: expand=true is the largest size "
            "describe_capability returns, so don't describe it again. Build "
            "the call from what is shown."
        )
    if fits_expanded:
        return (
            " Part of it was shortened; describe again with expand=true for "
            "all of it."
        )
    return (
        " Part of it was shortened; describe again with expand=true for more " "of it."
    )


def no_such_tool_message(tool: str, name: str, capability_id: str, closest: str) -> str:
    return (
        f"No tool named '{tool}' on {name}."
        + (f" Closest names: {closest}." if closest else "")
        + f" Search with describe_capability(id='{capability_id}', "
        "query='<what you need>')."
    )


def unknown_tool_message(
    tool_name: str,
    closest: list[str],
    first_names: list[str],
    searchable: int,
    total: int,
) -> str:
    """The hint for a call to a name the server doesn't list: the closest
    names, else its first names, with a pointer to search."""
    missing = f" No tool named '{tool_name}' exists on this server"
    search = "describe_capability and query='<what you need>'"
    if closest:
        return (
            f"{missing}. Closest names: {', '.join(closest)}. Search its tools "
            f"with {search}."
        )
    if not searchable:
        return f"{missing}; it lists no tools."
    names = ", ".join(first_names)
    if searchable <= len(first_names):
        return f"{missing}. Available tools: {names}. Search them with {search}."
    return (
        f"{missing}. Search its tools with {search}. The first "
        f"{len(first_names)} of its {total} tools: {names}"
    )


def run_hint(capability_id: str) -> str:
    return (
        f"Run one with run_capability(id='{capability_id}', input={{'tool': "
        "<name>, 'arguments': {...}}); an argument error returns that tool's "
        "schema."
    )
