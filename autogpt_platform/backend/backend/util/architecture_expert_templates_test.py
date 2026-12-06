import ast
import re
from collections.abc import Callable

import pytest

from backend.util.architecture_test import (
    BACKEND_ROOT,
    _is_test_file,
    _iter_backend_py_files,
    _parsed,
)

# ---------------------------------------------------------------------------
# Rule: roster templates are read through experts/visibility.py
# ---------------------------------------------------------------------------
#
# Motivation: the catalog ships drafts that only staff may see and experts
# behind a PostHog flag (SECRT-3872). A module that queries template rows
# itself skips that filter and shows them to everyone, the signed-out
# templates endpoint agpt.co reads included.

_TEMPLATE_QUERY_MODULES = frozenset(
    {
        "api/features/experts/seed.py",
        "api/features/experts/visibility.py",
    }
)
# Each reads every template, hidden ones included, and filters what it
# returns with `visible_templates` or `template_visible`.
_UNFILTERED_TEMPLATE_READERS = frozenset(
    {
        "api/features/experts/experts_db.py",
        "api/features/onboarding_dump/plan_service.py",
    }
)
_UNFILTERED_READS = frozenset({"TEMPLATE_ROWS", "list_all_templates"})
_SQL_TEMPLATE_READ = re.compile(r'"isTemplate"(?!\s*=\s*false\b)', re.IGNORECASE)


def test_only_the_seed_and_the_visibility_filter_query_template_rows():
    found = _modules(_queries_template_rows)
    assert found == _TEMPLATE_QUERY_MODULES, (
        "Modules that query template rows (`isTemplate` true) changed. Read "
        "templates through experts_db's list_templates or get_template, which "
        "hide drafts and flagged experts from users who may not see them.\n"
        f"  new: {sorted(found - _TEMPLATE_QUERY_MODULES)}\n"
        f"  gone: {sorted(_TEMPLATE_QUERY_MODULES - found)}"
    )


def test_unfiltered_template_reads_are_listed():
    found = _modules(_reads_unfiltered)
    assert found == _UNFILTERED_TEMPLATE_READERS, (
        "Modules reading TEMPLATE_ROWS or list_all_templates changed. Those "
        "include drafts and flagged experts: filter them with "
        "visible_templates before anyone sees them, then list the module in "
        "_UNFILTERED_TEMPLATE_READERS.\n"
        f"  new: {sorted(found - _UNFILTERED_TEMPLATE_READERS)}\n"
        f"  gone: {sorted(_UNFILTERED_TEMPLATE_READERS - found)}"
    )


@pytest.mark.parametrize(
    "source, flagged",
    [
        ('find_many(where={"isTemplate": True})', True),
        ("ExpertWhereInput(isTemplate=True)", True),
        ('where["isTemplate"] = True', True),
        ("""query_raw('SELECT 1 FROM "Expert" WHERE "isTemplate" = TRUE')""", True),
        ("""query_raw('SELECT 1 FROM "Expert" WHERE "isTemplate"')""", True),
        ('find_many(where={"isTemplate": False})', False),
        ("""query_raw('SELECT 1 FROM "Expert" WHERE "isTemplate" = false')""", False),
    ],
)
def test_template_query_scan_reads_each_form(source: str, flagged: bool):
    assert _queries_template_rows(ast.parse(source)) is flagged


def _modules(matches: Callable[[ast.Module], bool]) -> set[str]:
    found: set[str] = set()
    for py in _iter_backend_py_files():
        rel = py.relative_to(BACKEND_ROOT)
        if _is_test_file(rel):
            continue
        try:
            tree = _parsed(py)
        except SyntaxError:
            continue
        if matches(tree):
            found.add(rel.as_posix())
    return found


def _queries_template_rows(tree: ast.Module) -> bool:
    return any(_is_template_query(node) for node in ast.walk(tree))


def _is_template_query(node: ast.AST) -> bool:
    if isinstance(node, ast.Dict):
        return any(
            _is_key(key) and _is_true(value)
            for key, value in zip(node.keys, node.values)
        )
    if isinstance(node, ast.Call):
        return any(
            kw.arg == "isTemplate" and _is_true(kw.value) for kw in node.keywords
        )
    if isinstance(node, ast.Assign):
        return _is_true(node.value) and any(
            isinstance(target, ast.Subscript) and _is_key(target.slice)
            for target in node.targets
        )
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and bool(_SQL_TEMPLATE_READ.search(node.value))
    )


def _is_key(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and node.value == "isTemplate"


def _is_true(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _reads_unfiltered(tree: ast.Module) -> bool:
    return any(_name_read(node) in _UNFILTERED_READS for node in ast.walk(tree))


def _name_read(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.alias):
        return node.name
    return None
