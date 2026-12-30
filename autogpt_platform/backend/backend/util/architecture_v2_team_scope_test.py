"""Every External API v2 route says how a key pinned to a team is held to it.

A key restricted to a team reaches only that team's rows: not the
organization's home, its other teams or untagged rows
(`backend/api/external/v2/tenancy.py`, `reaches`). The by-id lookups under v2
match on the user, so a route that never applies the rule would serve the same
user's rows from every team of the organization.

Each route is listed below in one of three groups, and a route in none of them
fails, so a new route can't be added without saying which it is:

- ``HELD_BY_THE_SHARED_RULE``: it reads or changes rows a team owns. Its code,
  or a function of its own module it calls, uses the rule: ``in_tenant`` on a
  row read by id, ``within_tenant`` on a listing, ``reaches``, ``pinned_scope``
  for a lookup, or passes the credential's ``team_id_restriction`` to its
  query.
- ``HELD_BY_THE_REQUEST_TEAM``: it reads or writes rows in exactly the team the
  request acts in, ``auth.team_id``, which for a pinned key is its team.
- ``NOT_TEAM_OWNED``: it reaches nothing a team owns, with the reason.

The routes are found in the source, as the other checks here read it, so this
starts nothing.
"""

import ast
import functools
import pathlib

from backend.util.architecture_test import BACKEND_ROOT, _parsed

V2_ROOT = BACKEND_ROOT / "api" / "external" / "v2"

# The shared rule's names in `tenancy.py`.
_RULE_CALLS = frozenset({"in_tenant", "within_tenant", "reaches", "pinned_scope"})
_RULE_ATTRIBUTE = "team_id_restriction"
_HTTP_METHODS = frozenset({"get", "post", "put", "patch", "delete"})

HELD_BY_THE_SHARED_RULE = frozenset(
    {
        "credits.get_cost_summary",
        "graphs.list_graphs",
        "graphs.get_graph",
        "graphs.update_graph",
        "graphs.list_graph_versions",
        "graphs.set_active_version",
        "graphs.update_graph_settings",
        "graphs.get_library_agent_by_graph",
        "graphs.list_graph_blocks",
        "graphs.list_graph_credential_requirements",
        "library/agents.list_library_agents",
        "library/agents.get_library_agent",
        "library/agents.update_library_agent",
        "library/agents.delete_library_agent",
        "library/agents.fork_library_agent",
        "library/agents.execute_agent",
        "library/agents.list_agent_credential_requirements",
        "library/folders.list_folders",
        "library/folders.get_folder_tree",
        "library/folders.get_folder",
        "library/folders.create_folder",
        "library/folders.update_folder",
        "library/folders.move_folder",
        "library/folders.delete_folder",
        "library/presets.list_presets",
        "library/presets.get_preset",
        "library/presets.create_preset",
        "library/presets.setup_trigger",
        "library/presets.update_preset",
        "library/presets.delete_preset",
        "library/presets.execute_preset",
        "marketplace.list_submissions",
        "marketplace.edit_submission",
        "marketplace.delete_submission",
        "runs.list_reviews",
        "runs.submit_reviews",
        "runs.list_runs",
        "runs.get_run",
        "runs.stop_run",
        "runs.delete_run",
        "runs.enable_sharing",
        "runs.disable_sharing",
        "schedules.list_all_schedules",
        "schedules.delete_schedule",
        "schedules.create_schedule",
        "search.search",
    }
)

# Workspace files are matched on the request's exact organization and team,
# and new rows are written there. A new submission is for the workflow in that
# team, as the app makes one with the team selected (`store/routes.py`).
HELD_BY_THE_REQUEST_TEAM = frozenset(
    {
        "files.list_files",
        "files.get_file",
        "files.delete_file",
        "files.upload_file",
        "files.download_file",
        "graphs.create_graph",
        "marketplace.add_agent_to_library",
        "marketplace.create_submission",
    }
)

NOT_TEAM_OWNED: dict[str, str] = {
    "blocks.list_available_blocks": "the block catalogue, the same for everyone",
    "credits.get_balance": "the organization's pooled wallet, read by its owner "
    "and billing managers, as the app reads it whatever team is selected",
    "credits.get_transactions": "the organization's pooled wallet, as get_balance",
    "credits.list_invoices": "the organization's pooled wallet, as get_balance",
    "credits.get_subscription_status": "the user's own subscription",
    "graphs.get_marketplace_listing_for_graph": "a published listing, public",
    "identity.get_identity": "who the credential belongs to",
    "integrations/credentials.list_credentials": "the user's own credential store",
    "integrations/credentials.create_credential": "the user's own credential store",
    "integrations/credentials.delete_credential": "the user's own credential store",
    "marketplace.list_agents": "published listings, public",
    "marketplace.get_agent_by_version": "a published listing, public",
    "marketplace.get_agent_details": "a published listing, public",
    "marketplace.list_creators": "creator profiles, public",
    "marketplace.get_creator_details": "a creator profile, public",
    "marketplace.get_profile": "the user's own creator profile",
    "marketplace.update_profile": "the user's own creator profile",
    "marketplace.upload_submission_media": "the user's own media upload",
}


def test_every_v2_route_says_how_a_pinned_key_is_held() -> None:
    groups = [HELD_BY_THE_SHARED_RULE, HELD_BY_THE_REQUEST_TEAM, set(NOT_TEAM_OWNED)]
    listed = set().union(*groups)
    routes = set(_routes())

    unlisted = sorted(routes - listed)
    assert not unlisted, (
        "These v2 routes are in none of the groups of "
        "architecture_v2_team_scope_test.py. Say how a key pinned to a team is "
        f"held to it: {unlisted}"
    )
    stale = sorted(listed - routes)
    assert not stale, f"Remove these entries, which name no v2 route: {stale}"
    twice = sorted(
        route for route in listed if sum(route in group for group in groups) > 1
    )
    assert not twice, f"Routes listed in more than one group: {twice}"


def test_team_scoped_routes_use_the_shared_rule() -> None:
    skipping = sorted(
        route
        for route in HELD_BY_THE_SHARED_RULE
        if not _uses_the_rule(_reachable(route))
    )
    assert not skipping, (
        "These routes never apply the team rule: call `in_tenant`, "
        "`within_tenant`, `reaches` or `pinned_scope` from "
        "`backend/api/external/v2/tenancy.py`, or pass `team_id_restriction` "
        f"to their query: {skipping}"
    )


def test_request_team_routes_use_the_request_team() -> None:
    skipping = sorted(
        route
        for route in HELD_BY_THE_REQUEST_TEAM
        if not _reads_the_request_team(_reachable(route))
    )
    assert not skipping, f"These routes never read `auth.team_id`: {skipping}"


def test_the_routes_are_found() -> None:
    """Guards the tests above against passing on a search that finds nothing."""
    assert len(_routes()) > 60


@functools.cache
def _routes() -> dict[str, ast.AsyncFunctionDef | ast.FunctionDef]:
    """Every v2 route handler, by "<module path>.<function>"."""
    return {
        f"{_module(path)}.{node.name}": node
        for path in sorted(V2_ROOT.rglob("*.py"))
        if not path.name.endswith("_test.py")
        for node in _parsed(path).body
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef))
        and any(_is_route(decorator) for decorator in node.decorator_list)
    }


def _module(path: pathlib.Path) -> str:
    return path.relative_to(V2_ROOT).with_suffix("").as_posix()


def _is_route(decorator: ast.expr) -> bool:
    """`@<router>.get(...)` and the other methods."""
    return (
        isinstance(decorator, ast.Call)
        and isinstance(decorator.func, ast.Attribute)
        and decorator.func.attr in _HTTP_METHODS
        and isinstance(decorator.func.value, ast.Name)
        and decorator.func.value.id.endswith("router")
    )


def _reachable(route: str) -> list[ast.AST]:
    """The route's handler and the functions it calls, directly or through
    each other: of its own module, or one of v2's it imports them from."""
    module, handler = route.rsplit(".", 1)
    seen: dict[tuple[str, str], ast.AST] = {}
    pending = [(module, handler)]
    while pending:
        key = pending.pop()
        function = _functions(key[0]).get(key[1])
        if key in seen or function is None:
            continue
        seen[key] = function
        imported = _imported(key[0])
        pending.extend(
            imported.get(name, (key[0], name)) for name in _called_names(function)
        )
    return list(seen.values())


def _functions(module: str) -> dict[str, ast.AST]:
    """The top-level functions of v2 module *module* (`library/folders`)."""
    path = V2_ROOT / f"{module}.py"
    if not path.is_file():
        return {}
    return {
        node.name: node
        for node in _parsed(path).body
        if isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef))
    }


def _imported(module: str) -> dict[str, tuple[str, str]]:
    """The names *module* imports from another v2 module by a relative
    import, each with the module that defines it."""
    package = module.split("/")[:-1]
    names: dict[str, tuple[str, str]] = {}
    for node in _parsed(V2_ROOT / f"{module}.py").body:
        if not (isinstance(node, ast.ImportFrom) and node.level and node.module):
            continue
        base = package[: len(package) - (node.level - 1)] if node.level > 1 else package
        source = "/".join([*base, *node.module.split(".")])
        names.update(
            {alias.asname or alias.name: (source, alias.name) for alias in node.names}
        )
    return names


def _called_names(function: ast.AST) -> list[str]:
    return [
        node.func.id
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]


def _uses_the_rule(functions: list[ast.AST]) -> bool:
    """A call to the rule, or a read of the credential's restriction: a
    `team_id_restriction=None` keyword alone doesn't count."""
    return any(
        (isinstance(node, ast.Call) and _call_name(node) in _RULE_CALLS)
        or (isinstance(node, ast.Attribute) and node.attr == _RULE_ATTRIBUTE)
        for function in functions
        for node in ast.walk(function)
    )


def _reads_the_request_team(functions: list[ast.AST]) -> bool:
    return any(
        isinstance(node, ast.Attribute)
        and node.attr == "team_id"
        and isinstance(node.value, ast.Name)
        and node.value.id == "auth"
        for function in functions
        for node in ast.walk(function)
    )


def _call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None
