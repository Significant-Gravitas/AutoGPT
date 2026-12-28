"""Only the database manager's check makes a call a checked write
(`backend.data.checked_calls`).

Inside a checked write, a barrier outside a request takes no lock in the
caller's own personal scope, its transaction lasts at most 30 s and waits at
most 10 s for a lock, and a workflow lock taken with nothing open takes a
slot. Every other barrier call keeps the locks and the bounds it has always
had, which holds only while ``backend/data/scoped_writes.py`` is the one place
that enters a checked write. A new caller anywhere else fails here: list its
writes in ``SCOPED_WRITES`` and send their scope instead, so the check makes
them checked writes.
"""

import ast
import pathlib

import pytest

from backend.util.architecture_test import (
    BACKEND_ROOT,
    _iter_backend_py_files,
    _parsed,
)

NAME = "checking_in_call"
DEFINED_IN = "data/checked_calls.py"
ALLOWED = frozenset({"data/scoped_writes.py"})


def test_only_the_database_managers_check_makes_a_checked_write():
    offences = [
        f"{rel}:{line} uses {NAME}"
        for path in _iter_backend_py_files()
        if not path.name.endswith("_test.py") and path.name != "conftest.py"
        for rel in [path.relative_to(BACKEND_ROOT).as_posix()]
        if rel != DEFINED_IN and rel not in ALLOWED
        for line in uses(_parsed(path))
    ]
    assert not offences, (
        "Only the database manager's check (backend/data/scoped_writes.py) "
        "makes a call a checked write; every other barrier call keeps the "
        "locks and bounds it has always had. List the write in SCOPED_WRITES "
        "and send its scope instead.\n" + "\n".join(offences)
    )


def test_the_check_still_makes_one():
    """An allowed file that no longer uses the name is dropped, not kept."""
    stale = [
        rel
        for rel in sorted(ALLOWED)
        if not uses(_parsed(pathlib.Path(BACKEND_ROOT, rel)))
    ]
    assert not stale, f"{stale} no longer use {NAME}"


def test_the_name_is_defined_where_this_rule_says():
    """A rename leaves this rule reading nothing: fail it instead."""
    tree = _parsed(pathlib.Path(BACKEND_ROOT, DEFINED_IN))
    assert any(
        isinstance(node, ast.FunctionDef) and node.name == NAME for node in tree.body
    ), f"{NAME} is no longer defined in {DEFINED_IN}"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "from backend.data.checked_calls import checking_in_call\n"
            "def f():\n"
            "    with checking_in_call():\n"
            "        pass\n",
            [1, 3],
        ),
        (
            "from backend.data import checked_calls\n"
            "def f():\n"
            "    with checked_calls.checking_in_call():\n"
            "        pass\n",
            [3],
        ),
        (
            "from backend.data.checked_calls import checking_in_call as mark\n",
            [1],
        ),
        (
            "def checking_in_call_count():\n    return 0\n",
            [],
        ),
    ],
    ids=["imported", "through the module", "aliased", "unrelated"],
)
def test_the_scan_reads_each_form(source: str, expected: list[int]):
    assert uses(ast.parse(source)) == expected


def uses(tree: ast.Module) -> list[int]:
    """The lines in *tree* that import or reference `checking_in_call`, called
    or not. Its definition doesn't count."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            found.extend(node.lineno for alias in node.names if alias.name == NAME)
        elif isinstance(node, ast.Attribute) and node.attr == NAME:
            found.append(node.lineno)
        elif isinstance(node, ast.Name) and node.id == NAME:
            found.append(node.lineno)
    return sorted(found)
