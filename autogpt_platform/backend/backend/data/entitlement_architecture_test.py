"""Every paywall, tier and limit reads the one entitlement check.

``backend.data.entitlement`` decides whether someone may use paid features and
at which tier: the user's own plan in a personal organization, the team
organization's plan in a team one. The per-user functions in
``backend.copilot.rate_limit`` apply only the user's own plan, so a direct
call from anywhere else would judge work in a team organization by the wrong
plan: paywalling a member the organization pays for, or using a personal
trial's limits for a team plan's work. This test refuses such calls outside
the entitlement modules, where they belong to the check itself.

It also holds the routes to the organization whose plan decides: a route that
acts on a chat, expert, schedule or webhook it finds by id checks the plan of
the organization that is in, once found, never the one the request names.
"""

import ast
import pathlib

from fastapi.dependencies.models import Dependant
from fastapi.routing import APIRoute

from backend.api.rest_api import app
from backend.data.entitlement import enforce_payment_paywall

BACKEND_ROOT = pathlib.Path(__file__).resolve().parents[1]
RATE_LIMIT_MODULE = "backend.copilot.rate_limit"

# Per-user checks, the helpers whose personal-tier logic the entitlement
# modules switch off for an organization's plan, and the resets, which must
# name the same counters as the checks: a member's own in a team organization.
PER_USER_FUNCTIONS = frozenset(
    {
        "check_rate_limit",
        "enforce_payment_paywall",
        "get_global_rate_limits",
        "get_remaining_usd_budget",
        "get_usage_status",
        "get_user_tier",
        "get_workspace_storage_limit_bytes",
        "is_user_paywalled",
        "rate_limits_for_tier",
        "reset_daily_usage",
        "reset_user_usage",
        "storage_limit_bytes_for_tier",
    }
)

# Where the check lives, and the module that defines the per-user functions.
_ENTITLEMENT_MODULES = frozenset(
    {
        "copilot/rate_limit.py",
        "data/entitlement.py",
        "data/entitlement_limits.py",
    }
)

# Call sites still to move onto the entitlement check, each with why it is
# waiting. Remove an entry once its file calls ``backend.data.entitlement``.
_PENDING: dict[str, str] = {}


def test_per_user_checks_are_called_only_by_the_entitlement_check():
    found = {site for site in _call_sites() if site not in _PENDING}
    assert not found, (
        "These call the per-user plan checks in backend.copilot.rate_limit "
        "directly. Call backend.data.entitlement (or entitlement_limits) "
        "with the organization the work runs in instead:\n" + "\n".join(sorted(found))
    )


def test_pending_call_sites_are_not_stale():
    stale = set(_PENDING) - set(_call_sites())
    assert not stale, f"Drop these from _PENDING, they're fixed: {sorted(stale)}"


def test_the_scan_reads_each_import_form():
    source = """
from backend.copilot.rate_limit import get_user_tier as tier_of
from backend.copilot import rate_limit
import backend.copilot.rate_limit as rl
from .rate_limit import is_user_paywalled

async def f(user_id):
    await tier_of(user_id)
    await rate_limit.get_global_rate_limits(user_id, 1, 1)
    await rl.check_rate_limit(user_id, 1, 1)
    await is_user_paywalled(user_id)
    tier_of.cache_delete(user_id)
"""
    calls = _module_calls(ast.parse(source), ("backend", "copilot", "probe"))
    assert calls == [
        "get_user_tier",
        "get_global_rate_limits",
        "check_rate_limit",
        "is_user_paywalled",
    ]


def _call_sites() -> list[str]:
    sites = []
    for path in BACKEND_ROOT.rglob("*.py"):
        rel = path.relative_to(BACKEND_ROOT)
        if _skipped(rel):
            continue
        module_parts = ("backend", *rel.with_suffix("").parts)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        sites.extend(
            f"{rel.as_posix()} {name}" for name in _module_calls(tree, module_parts)
        )
    return sites


def _skipped(rel: pathlib.PurePath) -> bool:
    name = rel.name
    return (
        "__pycache__" in rel.parts
        or "test" in rel.parts
        or name.endswith("_test.py")
        or name.startswith("test_")
        or name == "conftest.py"
        or rel.as_posix() in _ENTITLEMENT_MODULES
    )


def _module_calls(tree: ast.Module, module_parts: tuple[str, ...]) -> list[str]:
    """The per-user functions this module calls, in source order."""
    functions, modules = _bindings(tree, module_parts)
    calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id in functions:
            calls.append((node.lineno, node.col_offset, functions[func.id]))
        elif (
            isinstance(func, ast.Attribute)
            and func.attr in PER_USER_FUNCTIONS
            and ast.unparse(func.value) in modules
        ):
            calls.append((node.lineno, node.col_offset, func.attr))
    return [name for _, _, name in sorted(calls)]


def _bindings(
    tree: ast.Module, module_parts: tuple[str, ...]
) -> tuple[dict[str, str], set[str]]:
    """Local names bound to per-user functions, and expressions naming the
    rate-limit module itself."""
    functions: dict[str, str] = {}
    modules = {RATE_LIMIT_MODULE}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == RATE_LIMIT_MODULE:
                    modules.add(alias.asname or alias.name)
        if not isinstance(node, ast.ImportFrom):
            continue
        source = _resolved(node, module_parts)
        for alias in node.names:
            local = alias.asname or alias.name
            if source == RATE_LIMIT_MODULE and alias.name in PER_USER_FUNCTIONS:
                functions[local] = alias.name
            elif f"{source}.{alias.name}" == RATE_LIMIT_MODULE:
                modules.add(local)
    return functions, modules


def _resolved(node: ast.ImportFrom, module_parts: tuple[str, ...]) -> str:
    if not node.level:
        return node.module or ""
    package = module_parts[: len(module_parts) - node.level]
    return ".".join([*package, *([node.module] if node.module else [])])


# Path parameters naming something a route finds by id, by what it is. Only
# path parameters: a route that finds work by an id in its body or query, as
# starting a chat with an expert does, checks it in its handler.
FOUND_BY_ID = {
    "session_id": "a chat",
    "expert_id": "an expert",
    "schedule_id": "a schedule",
    "schedule_key": "a scheduled chat",
    "webhook_id": "a webhook",
}

# Routes that take the request's plan check and act on one of those by id,
# each with why the organization the request names is the one the work runs
# in: everything else such a route finds may be in another organization.
# ``POST /api/chat/sessions/{session_id}/shared-copies`` belongs here once
# its router is served: it finds the chat only in the organization the
# request names, and makes its copy there.
CHECKED_IN_THE_REQUESTS_ORGANIZATION: dict[str, str] = {
    "PATCH /api/schedules/{schedule_id}": (
        "finds the schedule only in the organization the request names, and "
        "keeps it there"
    ),
    "POST /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/budget/reset": (
        "refuses an organization other than the one the request names, and "
        "finds the expert only there"
    ),
    "POST /api/chat/sessions/{session_id}/folders": (
        "finds the chat only in the organization the request names, and adds "
        "the folder there"
    ),
    "POST /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/connections": (
        "refuses an organization other than the one the request names, and "
        "finds the expert only there"
    ),
    "POST /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/resume": (
        "refuses an organization other than the one the request names, and "
        "finds the expert only there"
    ),
    "POST /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/routines": (
        "refuses an organization other than the one the request names, and "
        "finds the expert only there"
    ),
    "POST /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/routines/notice": (
        "refuses an organization other than the one the request names, and "
        "finds the expert only there"
    ),
    (
        "POST /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/routines/"
        "{routine_id}/enable"
    ): (
        "refuses an organization other than the one the request names, and "
        "finds the expert only there"
    ),
    "POST /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/spending/approve": (
        "refuses an organization other than the one the request names, and "
        "finds the expert only there"
    ),
    "POST /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/workflows": (
        "refuses an organization other than the one the request names, and "
        "finds the expert only there"
    ),
}


def test_a_route_acting_on_what_it_finds_by_id_checks_the_plan_where_that_is():
    """Without this, the next such route copies the request's check, and a
    covered member is refused their company's work from their personal
    organization, or someone works unpaid in theirs from their company's."""
    unlisted = {
        key: found
        for key, found in _paywalled_routes_finding_by_id().items()
        if key not in CHECKED_IN_THE_REQUESTS_ORGANIZATION
    }
    assert not unlisted, (
        "These routes take Depends(enforce_payment_paywall), which checks the "
        "plan of the organization the request names, but act on something "
        "they find by id, which may be in another one. Drop the dependency "
        "and, once it is found, call enforce_entitlement(user_id, <the "
        "organization the work is handed>, name_the_owner=True, "
        "on_screen=ctx.org_id); or list the route in "
        "CHECKED_IN_THE_REQUESTS_ORGANIZATION with why the request's "
        f"organization is the one the work runs in: {unlisted}"
    )


def test_the_routes_checked_in_the_requests_organization_are_not_stale():
    stale = set(CHECKED_IN_THE_REQUESTS_ORGANIZATION) - set(
        _paywalled_routes_finding_by_id()
    )
    assert not stale, f"Drop these from CHECKED_IN_THE_REQUESTS_ORGANIZATION: {stale}"


def _paywalled_routes_finding_by_id() -> dict[str, list[str]]:
    """Each route taking the request's plan check whose path names something
    it finds by id, and what that is."""
    found: dict[str, list[str]] = {}
    for route in app.routes:
        if not isinstance(route, APIRoute):
            continue
        if not _depends_on(route.dependant, enforce_payment_paywall):
            continue
        named = [FOUND_BY_ID[p] for p in route.param_convertors if p in FOUND_BY_ID]
        if named:
            found.update({f"{method} {route.path}": named for method in route.methods})
    return found


def _depends_on(dependant: Dependant, call) -> bool:
    return any(
        dep.call is call or _depends_on(dep, call) for dep in dependant.dependencies
    )
