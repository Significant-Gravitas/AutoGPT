import ast
import re

import pytest

from backend.util.architecture_test import (
    BACKEND_ROOT,
    _is_test_file,
    _iter_backend_py_files,
    _parsed,
)

# ---------------------------------------------------------------------------
# Rule: who may reach a hired expert is decided in data/expert_access.py
# ---------------------------------------------------------------------------
#
# Motivation: about 50 queries in 16 modules each spelled out "the caller's own
# expert" for themselves, and some left part of it out. Giving a team its own
# experts changes that answer, and a query that still spells it out would go on
# giving the old one with nothing to show for it.

_RULE = "data/expert_access.py"

# Each names an expert's owner for a reason other than whether somebody may
# reach the expert.
_NOT_ACCESS = {
    # Write the owner of a new expert.
    "api/features/experts/experts_db.py: _hire_expert_impl",
    "api/features/experts/experts_db.py: _create_raised_expert_row",
    # Roster templates, which nobody owns.
    "api/features/experts/seed.py: _archive_retired_templates",
    "api/features/experts/seed.py: _find_template",
    # Every account's experts, for the memory schedule and data step 1.
    "data/memory_schedule.py: list_live_expert_scopes",
    "data/org_migration.py: assign_resources_to_teams",
    # What goes with an account, or with a member leaving, is all they hold,
    # whoever else could reach it.
    "data/account_erasure/org_segment.py: <module>",
    "data/account_erasure/preflight.py: load_subject",
    "data/account_erasure/shared_agents.py: <module>",
}
# Who finds a person's expert by its owner alone, without the rest of the rule
# (`owned_rows_where`, `OWNED_ROWS_SQL`). None of these finds a team's expert,
# which names nobody. A new one says here why it isn't `owner_access_where`.
_OWNER_ALONE = {
    # Whether it still exists, or how many they hold.
    "api/features/experts/experts_db.py: expert_row_exists",
    "api/features/experts/experts_db.py: expert_setup_status",
    "api/features/experts/experts_db.py: _ensure_active_expert_capacity",
    "api/features/experts/experts_db.py: count_active_experts",
    "api/features/experts/experts_db.py: count_raised_experts",
    "api/features/experts/experts_db.py: _create_raised_expert_row",
    "api/features/experts/experts_db.py: _reserve_hired_expert",
    "api/features/orgs/db.py: assert_no_owned_resources",
    # Its name, archived or not.
    "api/features/experts/experts_db.py: list_expert_identities",
    "api/features/experts/experts_db.py: get_workflow_label",
    "api/features/chat/removed_chat.py: chat_removed_error",
    # The second half of a write `owner_access_where` has let in.
    "api/features/experts/experts_db.py: update_soul",
    "api/features/experts/experts_db.py: update_soul_fields",
    "api/features/experts/experts_db.py: update_soul_fields_if_current",
    "api/features/experts/experts_db.py: _holds_soul",
    "api/features/experts/experts_db.py: assign_pod",
    "api/features/experts/experts_db.py: _run_hire_setup",
    "api/features/experts/experts_db.py: _rollback_revive",
    # Have never asked its visibility, which is always PRIVATE.
    "api/features/experts/experts_db.py: set_expert_learning_paused",
    "api/features/experts/experts_db.py: add_expert_skill_names",
    "api/features/experts/experts_db.py: remove_expert_skill_name",
    "api/features/experts/experts_db.py: resolve_expert_for_graph",
    "api/features/experts/credentials.py: _owned_expert",
    "api/features/experts/raise_attachments.py: _install_marketplace_workflow_once",
    "api/features/experts/routines.py: _owner_where",
    "api/features/experts/routines.py: _owned_owner",
    "api/features/experts/routines.py: create_routine",
    "api/features/experts/scheduling.py: create_pending_workflow_schedules",
    "api/features/experts/setup.py: list_setup_items",
    "copilot/scheduled_chats/forget.py: owned_routines",
    "data/expert_attribution.py: resolve_attributable_expert",
}
_ALONE = {"owned_rows_where", "OWNED_ROWS_SQL"}
# The only modules that find an expert by the team that owns it, each write
# under the tenancy locks its role is read with (`changing_team_experts`).
_BY_TEAM = {
    "api/features/experts/team_expert_attention.py",
    "api/features/experts/team_expert_grants.py",
    "api/features/experts/team_expert_hiring.py",
    # Only counts them.
    "api/features/experts/team_expert_limits.py",
    "api/features/experts/team_expert_routines.py",
    "api/features/experts/team_expert_writes.py",
    "api/features/experts/team_experts.py",
    "api/features/experts/team_routine_hand_over.py",
    "api/features/experts/team_routine_reading.py",
    # Archives them as it deletes the team.
    "api/features/orgs/team_db.py",
    # What their workflows sign in to: a count of steps, and no expert.
    "api/features/integrations/sign_in_scopes.py",
}
# The column, and the relation from each side.
_OWNER = re.compile(r"\b(ownerUserId|OwnerUser|OwnedExperts)\b")


def test_only_the_rule_filters_experts_by_owner():
    found: set[str] = set()
    for py in _iter_backend_py_files():
        rel = py.relative_to(BACKEND_ROOT)
        if _is_test_file(rel) or rel.as_posix() == _RULE:
            continue
        found |= {f"{rel.as_posix()}: {name}" for name in _owner_checks(_parsed(py))}
    assert found == _NOT_ACCESS, (
        "Code that names an expert's owner changed. To find or change a "
        "person's expert, use owner_access_where or expert_access from "
        "backend/data/expert_access.py. List it in _NOT_ACCESS only if it "
        "decides nothing about who may reach the expert.\n"
        f"  new: {sorted(found - _NOT_ACCESS)}\n"
        f"  gone: {sorted(_NOT_ACCESS - found)}"
    )


def test_finding_an_expert_by_its_owner_alone_is_justified():
    found: set[str] = set()
    for py in _iter_backend_py_files():
        rel = py.relative_to(BACKEND_ROOT)
        if _is_test_file(rel) or rel.as_posix() == _RULE:
            continue
        found |= {
            f"{rel.as_posix()}: {function.name}"
            for function in _parsed(py).body
            if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef))
            and _names(function) & _ALONE
        }
    assert found == _OWNER_ALONE, (
        "Use owner_access_where or expert_access, or list the function in "
        "_OWNER_ALONE with the reason.\n"
        f"  new: {sorted(found - _OWNER_ALONE)}\n"
        f"  gone: {sorted(_OWNER_ALONE - found)}"
    )


def test_only_the_team_expert_modules_find_an_expert_by_its_team():
    found = {
        rel.as_posix()
        for py in _iter_backend_py_files()
        if not _is_test_file(rel := py.relative_to(BACKEND_ROOT))
        and rel.as_posix() != _RULE
        and _names(_parsed(py))
        & {
            "team_experts_where",
            "all_team_experts_where",
            "live_teams_experts_where",
        }
    }
    assert found == _BY_TEAM


@pytest.mark.parametrize(
    "body, flagged",
    [
        ('find_first(where={"id": x, "ownerUserId": user_id})', True),
        ('find_many(where={"Expert": {"is": {"ownerUserId": user_id}}})', True),
        ('find_many(where={"OwnerUser": {"is": {"id": user_id}}})', True),
        ('user.find_first(include={"OwnedExperts": True})', True),
        ('where["ownerUserId"] = user_id', True),
        ("ExpertWhereInput(ownerUserId=user_id)", True),
        ("""query_raw('SELECT 1 FROM "Expert" WHERE "ownerUserId" = $1')""", True),
        ("""query_raw(f'SELECT 1 FROM {t} WHERE "ownerUserId" = $1')""", True),
        ("return row.ownerUserId == user_id", True),
        ("return user_id != row.ownerUserId", True),
        ("return row.ownerUserId in people", True),
        ("find_first(where=owner_access_where(user_id))", False),
        ("return row.ownerUserId", False),
        ("return row.ownerUserId is None", False),
        ('"""Reads ownerUserId."""', False),
    ],
)
def test_owner_check_scan_reads_each_form(body: str, flagged: bool):
    tree = ast.parse(f"async def reads():\n    {body}")
    assert _owner_checks(tree) == ({"reads"} if flagged else set())


def _owner_checks(tree: ast.Module) -> set[str]:
    """The functions of *tree* that name an expert's owner in a query or
    compare it, or ``<module>`` for code outside any."""
    found: set[str] = set()

    def visit(node: ast.AST, function: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node.name if function == "<module>" else function
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            return  # A docstring.
        if _names_owner(node):
            found.add(function)
        for child in ast.iter_child_nodes(node):
            visit(child, function)

    visit(tree, "<module>")
    return found


def _names(tree: ast.AST) -> set[str]:
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}


def _names_owner(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str) and bool(_OWNER.search(node.value))
    if isinstance(node, ast.keyword):
        return node.arg is not None and bool(_OWNER.fullmatch(node.arg))
    if isinstance(node, ast.Compare):
        return any(
            isinstance(side, ast.Attribute) and side.attr == "ownerUserId"
            for side in (node.left, *node.comparators)
        ) and not all(isinstance(op, (ast.Is, ast.IsNot)) for op in node.ops)
    return False
