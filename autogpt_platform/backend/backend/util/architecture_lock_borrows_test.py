"""A borrow of a request's transaction for "locks" is a promise
(`backend.data.tenancy.Borrow`): the code handed the transaction runs only its
own locks and the reads it makes under them on it, and hands it to nothing
that writes.

The promise is what lets a checked write answer: a transaction never borrowed
for data can't fail the call once the work it guarded has returned
(`backend.data.tenancy.live_request_transaction`). A write made through a
borrow for "locks" would end with that transaction, and the call would still
answer for it. So each such borrow is reviewed and listed here, with how many
the function makes and what they run on the transaction; a new one fails
until it is, a second one in a reviewed function included.

A borrow the code doesn't spell out, one passed on from a caller, could be
"locks" without saying so. So each function that passes a borrow on is
listed too, and one that isn't fails.

A borrow is a ``borrow=`` argument to any call, or the one ``hand_out``
takes (`backend.data.tenancy._RequestTransaction.hand_out`).
"""

import ast
import pathlib
from collections import Counter

import pytest

from backend.util.architecture_test import (
    BACKEND_ROOT,
    _iter_backend_py_files,
    _parsed,
)

# Each reviewed function: how many borrows for "locks" it makes, and what
# they run on the transaction.
REVIEWED: dict[tuple[str, str], tuple[int, str]] = {
    ("data/tenancy.py", "_live_context_transaction"): (
        1,
        "a scope's locks, and the caller's membership read under them",
    ),
    ("data/tenancy.py", "_live_actor_context"): (
        1,
        "the actor's lock, and its callers' membership reads under it",
    ),
    ("data/tenancy.py", "agent_graph_attachment_mutation_barrier"): (
        1,
        "a workflow's exclusive attachment lock",
    ),
    ("data/tenancy.py", "agent_graph_attachment_barriers"): (
        1,
        "the workflows' shared attachment locks",
    ),
    ("data/tenancy.py", "live_agent_graph_access_barrier"): (
        1,
        "a scope's locks, the membership read, the attachment lock and a "
        "workflow version's read",
    ),
    ("api/external/middleware.py", "_live_authorization_principal"): (
        1,
        "a credential's rows, locked and read",
    ),
}

# Each function that passes its caller's borrow on, and to what.
FORWARDERS: dict[tuple[str, str], str] = {
    ("data/tenancy.py", "live_request_transaction"): (
        "the transaction it opens, or the one it joins, for its caller"
    ),
    ("data/tenancy.py", "_request_or_direct_transaction"): (
        "the request's transaction it joins, or the one it opens, for its caller"
    ),
}


def _scanned() -> list[tuple[str, pathlib.Path]]:
    return [
        (path.relative_to(BACKEND_ROOT).as_posix(), path)
        for path in _iter_backend_py_files()
        if not path.name.endswith("_test.py") and path.name != "conftest.py"
    ]


def test_every_borrow_for_locks_is_a_reviewed_one():
    offences = []
    for rel, path in _scanned():
        found = borrows(_parsed(path))
        made = Counter(function for function, _ in found["locks"])
        for function, count in sorted(made.items()):
            reviewed = REVIEWED.get((rel, function), (0, ""))[0]
            if count != reviewed:
                lines = [line for name, line in found["locks"] if name == function]
                offences.append(
                    f"{rel}: {function} makes {count}, reviewed {reviewed} "
                    f"(lines {lines})"
                )
    assert not offences, (
        'A borrow for "locks" promises that the code handed the transaction '
        "writes nothing through it, so a checked write answers even when the "
        "transaction is rolled back. Check that each runs only its locks and "
        "the reads under them, and hands the transaction to nothing that "
        "writes, then list it in REVIEWED with how many the function makes "
        'and what they run. Otherwise borrow for "data".\n' + "\n".join(offences)
    )


def test_every_borrow_passed_on_is_a_listed_one():
    offences = [
        f"{rel}:{line} in {function}"
        for rel, path in _scanned()
        for function, line in borrows(_parsed(path))["passed on"]
        if (rel, function) not in FORWARDERS
    ]
    assert not offences, (
        'A borrow passed on from a caller can be "locks" without the code '
        "saying so, out of this rule's sight. Spell the borrow out, or list "
        "the function in FORWARDERS with what it passes the borrow on to.\n"
        + "\n".join(offences)
    )


def test_each_listed_function_still_borrows_as_listed():
    """A reviewed function that no longer borrows for locks, or a forwarder
    that no longer passes a borrow on, is dropped, not kept."""
    stale = []
    for (rel, function), _ in sorted(REVIEWED.items()):
        found = borrows(_parsed(pathlib.Path(BACKEND_ROOT, rel)))["locks"]
        if function not in {name for name, _ in found}:
            stale.append(f"{rel}: {function} no longer borrows for locks")
    for rel, function in sorted(FORWARDERS):
        found = borrows(_parsed(pathlib.Path(BACKEND_ROOT, rel)))["passed on"]
        if function not in {name for name, _ in found}:
            stale.append(f"{rel}: {function} no longer passes a borrow on")
    assert not stale, "\n".join(stale)


@pytest.mark.parametrize(
    ("source", "found"),
    [
        (
            "async def barrier():\n"
            "    async with live_request_transaction(borrow='locks') as tx:\n"
            "        pass\n",
            {"locks": ["barrier"], "passed on": []},
        ),
        (
            "async def barrier(client):\n"
            "    async with _request_or_direct_transaction(client, borrow='locks'):\n"
            "        async def inner():\n"
            "            await live_request_transaction(borrow='locks')\n",
            {"locks": ["barrier", "barrier.inner"], "passed on": []},
        ),
        (
            "async def twice():\n"
            "    async with live_request_transaction(borrow='locks'):\n"
            "        pass\n"
            "    async with live_request_transaction(borrow='locks'):\n"
            "        pass\n",
            {"locks": ["twice", "twice"], "passed on": []},
        ),
        (
            "def join(active):\n"
            "    with active.hand_out('locks') as tx:\n"
            "        pass\n",
            {"locks": ["join"], "passed on": []},
        ),
        (
            "async def wrapper(borrow):\n"
            "    async with live_request_transaction(borrow=borrow):\n"
            "        pass\n"
            "def join(active, borrow):\n"
            "    with active.hand_out(borrow) as tx:\n"
            "        pass\n",
            {"locks": [], "passed on": ["wrapper", "join"]},
        ),
        (
            "async def write():\n"
            "    async with live_request_transaction(borrow='data') as tx:\n"
            "        pass\n"
            "    async with live_request_transaction() as tx:\n"
            "        pass\n",
            {"locks": [], "passed on": []},
        ),
        (
            "async def wrapper(**options):\n"
            "    async with live_request_transaction(**options):\n"
            "        pass\n",
            {"locks": [], "passed on": ["wrapper"]},
        ),
        (
            "class First:\n"
            "    async def lock(self):\n"
            "        await live_request_transaction(borrow='locks')\n"
            "class Second:\n"
            "    async def lock(self):\n"
            "        await live_request_transaction(borrow='locks')\n",
            {"locks": ["First.lock", "Second.lock"], "passed on": []},
        ),
    ],
    ids=[
        "a borrow",
        "a nested function's own",
        "two in one function",
        "a hand-out's",
        "borrows passed on",
        "borrows for data",
        "keyword arguments unpacked",
        "methods of one name, apart",
    ],
)
def test_the_rule_sees_each_borrow(source: str, found: dict[str, list[str]]):
    seen = borrows(ast.parse(source))
    assert {kind: [function for function, _ in seen[kind]] for kind in seen} == found


def borrows(tree: ast.AST) -> dict[str, list[tuple[str, int]]]:
    """Each borrow in *tree* for "locks", and each passed on (not spelled
    out), with the innermost function it is made in, by qualified name
    (``Class.method``, ``outer.inner``; "<module>" outside any), and its line.
    A borrow spelled out as anything else is for data, which fails safe, and
    isn't listed."""
    found: dict[str, list[tuple[str, int]]] = {"locks": [], "passed on": []}

    def visit(node: ast.AST, function: str, scope: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = f"{scope}.{child.name}" if scope else child.name
                visit(child, name, name)
                continue
            if isinstance(child, ast.ClassDef):
                name = f"{scope}.{child.name}" if scope else child.name
                visit(child, function, name)
                continue
            if isinstance(child, ast.Call):
                borrow = _borrow_of(child)
                if borrow is not None and not isinstance(borrow, ast.Constant):
                    found["passed on"].append((function, child.lineno))
                elif borrow is not None and borrow.value == "locks":
                    found["locks"].append((function, child.lineno))
            visit(child, function, scope)

    visit(tree, "<module>", "")
    return found


# The calls that take a borrow, so that keyword arguments unpacked into one
# (``**kwargs``) may carry it.
_BORROW_TAKERS = {"live_request_transaction", "_request_or_direct_transaction"}


def _borrow_of(call: ast.Call) -> ast.expr | None:
    """What *call* borrows a transaction for: its ``borrow=`` argument, the
    first one ``hand_out`` takes, or keyword arguments unpacked into a call
    that takes a borrow (passed on, as no constant says what). None for a
    call that borrows nothing."""
    for keyword in call.keywords:
        if keyword.arg == "borrow":
            return keyword.value
    callee = call.func
    name = callee.attr if isinstance(callee, ast.Attribute) else None
    if isinstance(callee, ast.Name):
        name = callee.id
    if name == "hand_out" and call.args:
        return call.args[0]
    if name in _BORROW_TAKERS:
        for keyword in call.keywords:
            if keyword.arg is None:
                return keyword.value
    return None
