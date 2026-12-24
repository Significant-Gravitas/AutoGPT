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
