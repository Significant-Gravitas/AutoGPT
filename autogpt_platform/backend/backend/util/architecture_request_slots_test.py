"""One request holds one request slot at most (`backend.data.request_slots`).

The tasks a request starts share its transaction instead of asking for slots
of their own (`backend.data.tenancy.live_request_transaction`); a child task
that asked for one could wait for its request's slot while its request waits
for it. That holds only while every slot is taken in the code that shares it,
so only ``backend/data/tenancy.py`` opens a request's transaction and takes a
slot, and the External API's credential check in
``backend/api/external/middleware.py`` opens one through it. A new slot-taker
anywhere else fails here.
"""

import ast
import pathlib

import pytest

from backend.util.architecture_test import (
    BACKEND_ROOT,
    _iter_backend_py_files,
    _parsed,
)

# Who may use each name, by path under backend/backend.
ALLOWED = {
    "live_request_transaction": frozenset(
        {"data/tenancy.py", "api/external/middleware.py"}
    ),
    "request_slot": frozenset({"data/tenancy.py"}),
}
_DEFINED_IN = {
    "live_request_transaction": "data/tenancy.py",
    "request_slot": "data/request_slots.py",
}


def test_only_tenancy_and_the_external_middleware_take_request_slots():
    offences = [
        f"{rel}:{line} uses {name}"
        for path in _iter_backend_py_files()
        if not path.name.endswith("_test.py") and path.name != "conftest.py"
        for rel in [path.relative_to(BACKEND_ROOT).as_posix()]
        for name, line in slot_takers(_parsed(path))
        if rel not in ALLOWED[name]
    ]
    assert not offences, (
        "A request takes one request slot at most: open its transaction "
        "through the barriers in backend/data/tenancy.py, which share it "
        "with the tasks the request starts.\n" + "\n".join(offences)
    )


def test_every_allowed_file_still_takes_a_slot():
    """An entry that no longer uses its name is dropped, not kept open."""
    used = {
        (path.relative_to(BACKEND_ROOT).as_posix(), name)
        for path in _iter_backend_py_files()
        for name, _ in slot_takers(_parsed(path))
    }
    stale = [
        f"{rel} no longer uses {name}"
        for name, files in ALLOWED.items()
        for rel in sorted(files)
        if (rel, name) not in used
    ]
    assert not stale, "\n".join(stale)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "from backend.data.tenancy import live_request_transaction\n"
            "async def f():\n"
            "    async with live_request_transaction() as tx:\n"
            "        pass\n",
            [("live_request_transaction", 1), ("live_request_transaction", 3)],
        ),
        (
            "from backend.data import tenancy\n"
            "async def f():\n"
            "    async with tenancy.live_request_transaction(bounded_wait=True):\n"
            "        pass\n",
            [("live_request_transaction", 3)],
        ),
        (
            "from backend.data.request_slots import request_slot as slot\n"
            "async def f():\n"
            "    async with slot():\n"
            "        pass\n",
            [("request_slot", 1)],
        ),
        (
            "from backend.data import request_slots\n"
            "opener = request_slots.request_slot\n",
            [("request_slot", 2)],
        ),
        (
            "async def live_request_transaction():\n"
            "    pass\n"
            "def request_slot_count():\n"
            "    return 0\n",
            [],
        ),
    ],
    ids=["imported", "through the module", "aliased", "referenced", "unrelated"],
)
def test_the_scan_reads_each_form(source: str, expected: list[tuple[str, int]]):
    assert slot_takers(ast.parse(source)) == expected


def slot_takers(tree: ast.Module) -> list[tuple[str, int]]:
    """Each use of a slot-taking name in *tree*, as (name, line): an import
    of it, or a reference to it, called or not. Its definition doesn't
    count."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            found.extend(
                (alias.name, node.lineno)
                for alias in node.names
                if alias.name in ALLOWED
            )
        elif isinstance(node, ast.Attribute) and node.attr in ALLOWED:
            found.append((node.attr, node.lineno))
        elif isinstance(node, ast.Name) and node.id in ALLOWED:
            found.append((node.id, node.lineno))
    return sorted(found, key=lambda use: (use[1], use[0]))


def test_the_names_are_defined_where_this_rule_says():
    """A rename leaves this rule reading nothing: fail it instead."""
    for name, rel in _DEFINED_IN.items():
        tree = _parsed(pathlib.Path(BACKEND_ROOT, rel))
        assert any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
            for node in tree.body
        ), f"{name} is no longer defined in {rel}"
