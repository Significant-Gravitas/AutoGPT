"""A view barrier guards no write (`docs/engineering/live-access-checks.md`,
Requests).

A route whose two actions only view lets go of its scope's locks once its
live check has checked (`backend.api.live_auth.requires_live_resource_permission`),
and in its handler a barrier that only views answers from that check, holding
nothing. So a write sits under a barrier that creates, runs or deletes on the
scope it writes into, which takes the locks again and holds them while it
writes, and a route whose actions only view but that writes says
``hold_until_return=True``. No other request answers from a check, so a view
barrier there holds its locks.

Whether a handler writes can't be read from the code, so it is decided here,
by a person, once for each: a route that lets go after its check, a route
that only views and holds anyway, or a call of a barrier that may only view
fails until it is listed with what it does.
"""

import ast
import inspect
import pathlib
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from autogpt_libs.auth import OrgAction, TeamAction
from fastapi import FastAPI
from fastapi.dependencies.models import Dependant
from fastapi.routing import APIRoute
from starlette.routing import Mount

from backend.api.live_auth import requires_live_resource_permission
from backend.api.rest_api import app
from backend.data.tenancy import only_views
from backend.util.architecture_test import (
    BACKEND_ROOT,
    _iter_backend_py_files,
    _parsed,
)

Route = tuple[str, str]

# Routes that only view and let go once checked. Each reads only, but for
# rows of the caller's own that no membership scopes, so nothing lands in a
# scope after a change: the runs' views mark the caller's onboarding step,
# and the cadence view can record their original personal organization
# (`PersonalMemoryOrganization`, keyed by user, written once).
LETS_GO: frozenset[Route] = frozenset(
    {
        ("GET", "/api/builder/counts"),
        ("GET", "/api/builder/suggestions"),
        ("GET", "/api/executions"),
        ("GET", "/api/executions/cost-summary"),
        ("GET", "/api/graphs"),
        ("GET", "/api/graphs/{graph_id}"),
        ("GET", "/api/graphs/{graph_id}/executions"),
        ("GET", "/api/graphs/{graph_id}/executions/{graph_exec_id}"),
        ("GET", "/api/graphs/{graph_id}/schedules"),
        ("GET", "/api/graphs/{graph_id}/versions"),
        ("GET", "/api/graphs/{graph_id}/versions/{version}"),
        ("GET", "/api/library/agents"),
        ("GET", "/api/library/agents/batch"),
        ("GET", "/api/library/agents/by-graph/{graph_id}"),
        ("GET", "/api/library/agents/favorites"),
        ("GET", "/api/library/agents/marketplace/{store_listing_version_id}"),
        ("GET", "/api/library/agents/{library_agent_id}"),
        ("GET", "/api/library/agents/{library_agent_id}/triggers"),
        ("GET", "/api/library/folders"),
        ("GET", "/api/library/folders/tree"),
        ("GET", "/api/library/folders/{folder_id}"),
        ("GET", "/api/library/presets"),
        ("GET", "/api/library/presets/{preset_id}"),
        ("GET", "/api/orgs/{org_id}/grants/received"),
        ("GET", "/api/schedules"),
        ("GET", "/api/schedules/followups"),
        ("GET", "/api/schedules/followups/paused"),
        ("GET", "/api/schedules/followups/{schedule_key}/cadence"),
        ("GET", "/api/search/global"),
        ("GET", "/api/store/my-unpublished-agents"),
        ("GET", "/api/store/submissions"),
        ("GET", "/api/store/submissions/live/{graph_id}"),
    }
)

# Routes that create or run and let go once checked (``hold_until_return``
# False), and how they hold their write: their handlers' barriers never
# answer from the check.
LETS_GO_AND_CHECKS_AGAIN: dict[Route, str] = {
    ("POST", "/api/blocks/{block_id}/execute"): (
        "charges and answers under barriers that run"
    ),
    ("POST", "/api/files/upload"): "stores the file under a barrier that creates",
}

# Routes whose actions only view that hold their locks until they return,
# and what they write.
HOLDS_THOUGH_IT_VIEWS: dict[Route, str] = {
    ("GET", "/api/builder/search"): "records the search in the workspace",
    ("GET", "/api/home"): (
        "seeds each expert's credential allow-list the first time its roster "
        "reads it (`expert_credential_providers`)"
    ),
    ("GET", "/api/tasks/home"): (
        "reads the same roster for its Needs you rows (`build_attention_items`), "
        "which seeds those allow-lists"
    ),
}

# Every call of a barrier that may only view, by file and the function it
# is in, and what it guards. A write under one is safe only in a request
# that never answers from a check: say which.
VIEW_BARRIERS: dict[str, str] = {
    "api/external/v1/integrations.py::_live_credential_view": (
        "reads credentials' metadata"
    ),
    "api/external/v2/integrations/credentials.py::_credential_view": (
        "reads credentials' metadata"
    ),
    "api/external/v1/routes.py::get_graph_execution_results": "reads a run",
    "api/features/blocks/routes.py::_live_resource_action": (
        "passes its callers' actions, which run or create"
    ),
    "api/features/chat/participants.py::_live_chat_people_action": (
        "passes its callers' access: view to list a chat's people, to preview "
        "a copy, and to take someone out, which deletes, on routes with no "
        "live check of their own, so it holds its locks while it deletes"
    ),
    "api/features/chat/share.py::_live_chat_share_action": (
        "passes its callers' actions: view to read a chat's share state, "
        "create for the writes"
    ),
    "api/features/graph_executions/review/routes.py::_list_pending_chat_reviews": (
        "reads reviews"
    ),
    "api/features/graph_executions/review/routes.py::list_answered_reviews_for_chat_session": (
        "reads reviews"
    ),
    "api/features/graph_executions/review/routes.py::list_pending_reviews": (
        "reads reviews"
    ),
    "api/features/graph_executions/review/routes.py::list_pending_reviews_for_execution": (
        "reads reviews"
    ),
    "api/features/graphs/routes.py::_graph_versions_view": (
        "reads a workflow's versions"
    ),
    "api/features/graphs/routes.py::_live_graph_mutation": (
        "passes its callers' access, create or delete, as its type allows"
    ),
    "api/features/graphs/routes.py::_stable_graph_view": "reads a workflow",
    "api/features/library/db.py::fork_library_agent": (
        "reads the workflow it copies; the copy is written under the barrier "
        "around it, which creates"
    ),
    "api/features/library/db.py::get_library_agent": (
        "reads a library entry and its workflow"
    ),
    "api/features/library/shared_entries.py::_roles_in": (
        "tells a reader which workflows their role lets them delete; deleting "
        "one checks under a barrier of its own"
    ),
    "api/features/store/db.py::get_available_graph": "reads a workflow version",
    "api/live_auth.py::requires_live_resource_permission.dependency": (
        "a route's own check: the lists above name the routes it lets go"
    ),
    "data/scoped_writes.py::_barrier": (
        "passes the access a write that checks itself names for the database "
        "writes it makes once its slow work is done (create, run or delete), "
        "so it holds its locks while it writes"
    ),
    "data/scoped_writes.py::_the_check": (
        "passes the access a database manager call names for the write it "
        "makes, outside any request, so it holds its locks while it writes"
    ),
}

# Where the barriers live: their own uses there are the rule itself.
_BARRIERS_MODULE = "data/tenancy.py"
# The argument that says what a barrier is for: its position and name.
_ACCESS = {
    "live_resource_access_barrier": (3, "access"),
    "live_agent_graph_access_barrier": (3, "access"),
}
_ACTIONS = {"live_resource_permission_barrier": ((3, "org_action"), (4, "team_action"))}
# Not a barrier: hands the check's answer to a view, to tell its reader what
# their role lets them do.
_READS_THE_CHECK = {"roles_already_read"}
_ALWAYS_VIEWS = {
    "agent_graph_view_barrier",
    "view_takes_workflow_locks",
    *_READS_THE_CHECK,
}
_NOT_VIEWS = {"create", "execute", "delete"}
# The check itself: the barrier every other one opens, and its answer.
_THE_CHECK_ITSELF = {"_live_context_barrier", "_checked_read"}


def test_only_the_listed_routes_let_go_after_their_check():
    lets_go, checks_again, holds_though_it_views, _ = _route_checks()

    assert lets_go == LETS_GO, (
        "A route that only views lets go of its locks once checked, and the "
        "view barriers in its handler hold nothing: list it in LETS_GO if it "
        "writes nothing, else pass hold_until_return=True and list it in "
        "HOLDS_THOUGH_IT_VIEWS with what it writes."
    )
    assert checks_again == set(LETS_GO_AND_CHECKS_AGAIN)
    assert holds_though_it_views == set(HOLDS_THOUGH_IT_VIEWS)


def test_a_route_that_lets_go_has_no_other_live_check():
    """Its handler's view barriers answer from what its check read, which
    holds nothing: another live check on the route, holding locks of its
    own, would hold them beside a request that answers views without them."""
    *_, mixed = _route_checks()

    assert not mixed, mixed


def test_every_view_barrier_is_listed():
    found = _view_barrier_sites()
    new = sorted(set(found) - set(VIEW_BARRIERS))

    assert not new, (
        "A barrier that only views answers from the request's check in a "
        "route that only views, and then holds nothing. Put a write under one "
        "that creates, runs or deletes on the scope it writes into, then list "
        "each of these in VIEW_BARRIERS with what it guards:\n"
        + "\n".join(f"{site} (line {found[site]})" for site in new)
    )


def test_every_listed_view_barrier_is_still_there():
    """An entry that no longer calls such a barrier is dropped, not kept."""
    stale = sorted(set(VIEW_BARRIERS) - set(_view_barrier_sites()))

    assert not stale, "\n".join(stale)


def test_only_the_scanned_barriers_can_answer_from_a_check():
    """The scan above watches every barrier that may answer from the request's
    check: each one that says whether it only views (``for_view``) or asks
    for the check itself (`_checked_read`). Any other, such as the one the
    spend views read roles under (`live_org_context_barrier`), takes and
    holds the locks wherever it runs, so it needs no listing; one that starts
    answering from the check fails here until the scan watches it too."""
    tree = _parsed(pathlib.Path(BACKEND_ROOT, _BARRIERS_MODULE))
    answering = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name not in _THE_CHECK_ITSELF
        and any(_may_answer_from_a_check(call) for call in ast.walk(node))
    }

    assert answering == {*_ACCESS, *_ACTIONS, *_READS_THE_CHECK}, (
        "Add each barrier that may answer from the request's check to the "
        "scan (_ACCESS or _ACTIONS), then list its calls in VIEW_BARRIERS."
    )


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "async def f():\n"
            "    async with live_resource_access_barrier(u, o, t, 'view'):\n"
            "        pass\n"
            "    async with live_resource_access_barrier(u, o, t, 'create'):\n"
            "        pass\n",
            {"f": 2},
        ),
        (
            "async def f(access):\n"
            "    async with tenancy.live_agent_graph_access_barrier(\n"
            "        u, o, t, access=access, graph_id=g, graph_version=1\n"
            "    ):\n"
            "        pass\n",
            {"f": 2},
        ),
        (
            "async def f():\n"
            "    async with live_resource_permission_barrier(\n"
            "        u, o, t, OrgAction.VIEW_RESOURCES, TeamAction.VIEW_AGENTS\n"
            "    ):\n"
            "        pass\n"
            "    async with live_resource_permission_barrier(\n"
            "        u, o, t, OrgAction.VIEW_RESOURCES, TeamAction.CREATE_AGENTS\n"
            "    ):\n"
            "        pass\n",
            {"f": 2},
        ),
        (
            "def outer():\n"
            "    async def inner(org_action, team_action):\n"
            "        async with live_resource_permission_barrier(\n"
            "            u, o, t, org_action, team_action\n"
            "        ):\n"
            "            pass\n",
            {"outer.inner": 3},
        ),
        (
            "async def f():\n"
            "    if view_takes_workflow_locks(u, o, t):\n"
            "        async with agent_graph_view_barrier(g, u, o, t):\n"
            "            pass\n",
            {"f": 2},
        ),
        (
            "async def f():\n"
            "    async with live_resource_access_barrier(u, o, t, 'delete'):\n"
            "        await has_live_resource_access(u, o, t, 'view')\n",
            {},
        ),
    ],
    ids=[
        "a view, not a create",
        "an access passed through",
        "only view actions",
        "actions passed through",
        "a workflow's view",
        "a check that holds nothing",
    ],
)
def test_the_scan_reads_each_form(source: str, expected: dict[str, int]):
    assert view_barrier_calls(ast.parse(source)) == expected


def test_the_barriers_are_defined_where_this_rule_says():
    """A rename leaves this rule reading nothing: fail it instead."""
    tree = _parsed(pathlib.Path(BACKEND_ROOT, _BARRIERS_MODULE))
    defined = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }

    assert {*_ACCESS, *_ACTIONS, *_ALWAYS_VIEWS} <= defined


def view_barrier_calls(tree: ast.Module) -> dict[str, int]:
    """Each function in *tree* that calls a barrier that may only view, by
    its qualified name, with the line of its first such call: one whose
    access or actions view, or come from its caller."""
    found: dict[str, int] = {}

    def visit(node: ast.AST, scope: tuple[str, ...]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = (*scope, node.name)
        if isinstance(node, ast.Call) and _may_only_view(node):
            found.setdefault(".".join(scope) or "<module>", node.lineno)
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(tree, ())
    return found


def _view_barrier_sites() -> dict[str, int]:
    return {
        f"{rel}::{function}": line
        for path in _iter_backend_py_files()
        if not path.name.endswith("_test.py") and path.name != "conftest.py"
        for rel in [path.relative_to(BACKEND_ROOT).as_posix()]
        if rel != _BARRIERS_MODULE
        for function, line in view_barrier_calls(_parsed(path)).items()
    }


def _may_only_view(call: ast.Call) -> bool:
    name = _called_name(call.func)
    if name in _ALWAYS_VIEWS:
        return True
    if name in _ACCESS:
        access = _argument(call, *_ACCESS[name])
        return not (isinstance(access, ast.Constant) and access.value in _NOT_VIEWS)
    if name in _ACTIONS:
        (org_at, org_name), (team_at, team_name) = _ACTIONS[name]
        org = _argument(call, org_at, org_name)
        team = _argument(call, team_at, team_name)
        if (
            isinstance(org, ast.Attribute)
            and isinstance(team, ast.Attribute)
            and org.attr in OrgAction.__members__
            and team.attr in TeamAction.__members__
        ):
            return only_views(OrgAction[org.attr], TeamAction[team.attr])
        return True
    return False


def _may_answer_from_a_check(node: ast.AST) -> bool:
    """Whether *node* asks for the request's check (`_checked_read`), or
    opens the context barrier saying whether it only views."""
    if not isinstance(node, ast.Call):
        return False
    name = _called_name(node.func)
    if name == "_checked_read":
        return True
    return name == "_live_context_barrier" and any(
        keyword.arg == "for_view" for keyword in node.keywords
    )


def _called_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _argument(call: ast.Call, position: int, name: str) -> ast.expr | None:
    for keyword in call.keywords:
        if keyword.arg == name:
            return keyword.value
    return call.args[position] if len(call.args) > position else None


def _route_checks() -> tuple[set[Route], set[Route], set[Route], list[str]]:
    """The app's routes whose check `requires_live_resource_permission` made:
    those that only view and let go, those that let go and don't only view,
    and those that only view and hold; and every route that lets go beside
    another live check."""
    lets_go: set[Route] = set()
    checks_again: set[Route] = set()
    holds_though_it_views: set[Route] = set()
    mixed: list[str] = []
    for path, route in _routes(app):
        live = _live_checks(route.dependant)
        for org_action, team_action, hold in filter(None, map(_resource_check, live)):
            views = only_views(org_action, team_action)
            for method in route.methods:
                if not hold:
                    (lets_go if views else checks_again).add((method, path))
                elif views:
                    holds_though_it_views.add((method, path))
            if not hold and len(live) > 1:
                mixed.append(f"{sorted(route.methods)} {path}")
    return lets_go, checks_again, holds_though_it_views, mixed


def _routes(application: FastAPI, prefix: str = "") -> Iterator[tuple[str, APIRoute]]:
    for route in application.routes:
        if isinstance(route, APIRoute):
            yield prefix + route.path, route
        elif isinstance(route, Mount) and isinstance(route.app, FastAPI):
            yield from _routes(route.app, prefix + route.path)


def _live_checks(dependant: Dependant) -> list[Callable[..., Any]]:
    """Each live dependency under *dependant*, once: the ones
    `backend.api.live_auth.live_dependency` makes, the only ones whose scope
    is ``"function"``."""
    found: list[Callable[..., Any]] = []
    for sub in dependant.dependencies:
        if sub.scope == "function" and sub.call is not None and sub.call not in found:
            found.append(sub.call)
        found.extend(call for call in _live_checks(sub) if call not in found)
    return found


def _resource_check(
    call: Callable[..., Any]
) -> tuple[OrgAction, TeamAction, bool] | None:
    """The actions and hold of a route check `requires_live_resource_permission`
    made, or None for another live dependency."""
    made_here = f"{requires_live_resource_permission.__name__}.<locals>.dependency"
    if not inspect.isfunction(call) or call.__qualname__ != made_here:
        return None
    found = inspect.getclosurevars(call).nonlocals
    return found["org_action"], found["team_action"], found["hold"]
