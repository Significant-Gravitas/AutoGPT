"""A borrow of a request's transaction for "locks" is a promise
(`backend.data.tenancy.Borrow`): the code handed the transaction runs only its
own locks and the reads it makes under them on it, and hands it to nothing
that writes.

The promise is what lets a checked write answer: a transaction never handed
out for data can't fail the call once the work it guarded has returned
(`backend.data.tenancy.live_request_transaction`). A write made through a
borrow for "locks" would end with that transaction, and the call would still
answer for it. So each such borrow is reviewed and listed here, with what it
runs on the transaction; a new one fails until it is.
"""

import ast
import pathlib

import pytest

from backend.util.architecture_test import (
    BACKEND_ROOT,
    _iter_backend_py_files,
    _parsed,
)

REVIEWED = {
    (
        "data/tenancy.py",
        "_live_context_transaction",
    ): "a scope's locks, and the caller's membership read under them",
    (
        "data/tenancy.py",
        "_live_actor_context",
    ): "the actor's lock, and its callers' membership reads under it",
    (
        "data/tenancy.py",
        "agent_graph_attachment_mutation_barrier",
    ): "a workflow's exclusive attachment lock",
    (
        "data/tenancy.py",
        "agent_graph_attachment_barriers",
    ): "the workflows' shared attachment locks",
    (
        "data/tenancy.py",
        "live_agent_graph_access_barrier",
    ): "a scope's locks, the membership read, the attachment lock and a "
    "workflow version's read",
    (
        "api/external/middleware.py",
        "_live_authorization_principal",
    ): "a credential's rows, locked and read",
}


def test_every_borrow_for_locks_is_a_reviewed_one():
    offences = [
        f"{rel}:{line} in {function}"
        for path in _iter_backend_py_files()
        if not path.name.endswith("_test.py") and path.name != "conftest.py"
        for rel in [path.relative_to(BACKEND_ROOT).as_posix()]
        for function, line in borrows_for_locks(_parsed(path))
        if (rel, function) not in REVIEWED
    ]
    assert not offences, (
        'A borrow for "locks" promises that the code handed the transaction '
        "writes nothing through it, so a checked write answers even when the "
        "transaction is rolled back. Check that it runs only its locks and the "
        "reads under them, and hands the transaction to nothing that writes, "
        "then list it in REVIEWED with what it runs. Otherwise borrow for "
        '"data".\n' + "\n".join(offences)
    )


def test_each_reviewed_borrow_is_still_there():
    """A reviewed function that no longer borrows for locks is dropped, not
    kept."""
    stale = [
        f"{rel}: {function}"
        for rel, function in sorted(REVIEWED)
        if function
        not in {
            found
            for found, _ in borrows_for_locks(_parsed(pathlib.Path(BACKEND_ROOT, rel)))
        }
    ]
    assert not stale, f"No longer borrow for locks: {stale}"


@pytest.mark.parametrize(
    ("source", "found"),
    [
        (
            "async def barrier():\n"
            "    async with live_request_transaction(borrow='locks') as tx:\n"
            "        pass\n",
            ["barrier"],
        ),
        (
            "async def barrier(client):\n"
            "    async with _request_or_direct_transaction(client, borrow='locks'):\n"
            "        async def inner():\n"
            "            await live_request_transaction(borrow='locks')\n",
            ["barrier", "inner"],
        ),
        (
            "async def write():\n"
            "    async with live_request_transaction(borrow='data') as tx:\n"
            "        pass\n"
            "    async with live_request_transaction() as tx:\n"
            "        pass\n",
            [],
        ),
    ],
    ids=["a borrow", "a nested function's own", "borrows for data"],
)
def test_the_rule_sees_each_borrow_for_locks(source: str, found: list[str]):
    assert [function for function, _ in borrows_for_locks(ast.parse(source))] == found


def borrows_for_locks(tree: ast.AST) -> list[tuple[str, int]]:
    """Each call in *tree* that passes ``borrow="locks"``, with the innermost
    function it is made in ("<module>" outside any) and its line."""
    found: list[tuple[str, int]] = []

    def visit(node: ast.AST, function: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit(child, child.name)
                continue
            if isinstance(child, ast.Call) and any(
                keyword.arg == "borrow"
                and isinstance(keyword.value, ast.Constant)
                and keyword.value.value == "locks"
                for keyword in child.keywords
            ):
                found.append((function, child.lineno))
            visit(child, function)

    visit(tree, "<module>")
    return found
