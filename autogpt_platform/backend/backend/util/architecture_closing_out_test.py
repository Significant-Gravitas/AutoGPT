"""A write sent inside `closing_out()` lands whatever its caller's access is
by then (`backend.data.acting_for.closing_out`). That is right for a
close-out, a write for work already done, such as a debit for what a model
has already used. Around any other write it would let that write through
after the access it needs has ended. So each function that uses it is
reviewed and listed here, with what it closes out; a new one fails until it
is.
"""

import ast
import pathlib

import pytest

from backend.util.architecture_test import (
    BACKEND_ROOT,
    _iter_backend_py_files,
    _parsed,
)

# Each reviewed function, by qualified name, and what it closes out.
REVIEWED: dict[tuple[str, str], str] = {
    ("copilot/credit_billing.py", "CreditBilledTurn._debit"): (
        "a turn's debit for what its model has used"
    ),
    ("copilot/service.py", "_record_title_cost"): (
        "the cost of a title's model call, already made"
    ),
    ("copilot/tools/helpers.py", "_settle_block_run"): (
        "a block run's settlement for what it used"
    ),
    ("copilot/tools/helpers.py", "_refund_block_run"): (
        "a block run's refund of its charge"
    ),
}


def close_outs(tree: ast.Module) -> list[tuple[str, int]]:
    """Each call of `closing_out` in *tree*, imported under any name: the
    qualified name of the function it is in (``Class.method``,
    ``outer.inner``), and its line."""
    names = {"closing_out"} | {
        alias.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.name == "closing_out" and alias.asname
    }
    found: list[tuple[str, int]] = []

    def visit(node: ast.AST, scope: tuple[str, ...]) -> None:
        for child in ast.iter_child_nodes(node):
            inner = scope
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                inner = (*scope, child.name)
            elif isinstance(child, ast.Call):
                func = child.func
                called = func.id if isinstance(func, ast.Name) else None
                if isinstance(func, ast.Attribute):
                    called = func.attr
                if called in names:
                    found.append((".".join(scope) or "<module>", child.lineno))
            visit(child, inner)

    visit(tree, ())
    return found


def _scanned() -> list[tuple[str, pathlib.Path]]:
    return [
        (path.relative_to(BACKEND_ROOT).as_posix(), path)
        for path in _iter_backend_py_files()
        if not path.name.endswith("_test.py") and path.name != "conftest.py"
    ]


def test_every_close_out_is_a_reviewed_one():
    offences = [
        f"{rel}:{line} in {function}"
        for rel, path in _scanned()
        for function, line in close_outs(_parsed(path))
        if (rel, function) not in REVIEWED
    ]
    assert not offences, (
        "A write inside closing_out() lands whatever the caller's access is "
        "by then. Use it only for a write for work already done (a debit, a "
        "settlement, a refund), then list the function in REVIEWED with what "
        "it closes out. Otherwise leave the write under its caller's scope, "
        "so it is refused once that access is gone.\n" + "\n".join(offences)
    )


def test_each_listed_function_still_closes_out():
    """A reviewed function that no longer uses `closing_out` is dropped, not
    kept."""
    stale = [
        f"{rel}: {function} no longer closes out"
        for (rel, function) in sorted(REVIEWED)
        if function
        not in {
            name for name, _ in close_outs(_parsed(pathlib.Path(BACKEND_ROOT, rel)))
        }
    ]
    assert not stale, "\n".join(stale)


@pytest.mark.parametrize(
    ("source", "found"),
    [
        (
            "class Turn:\n"
            "    async def debit(self):\n"
            "        with closing_out():\n"
            "            pass\n",
            ["Turn.debit"],
        ),
        (
            "from backend.data.acting_for import closing_out as unscoped\n"
            "async def settle():\n"
            "    async def inner():\n"
            "        with unscoped():\n"
            "            pass\n",
            ["settle.inner"],
        ),
        (
            "from backend.data import acting_for\n"
            "def refund():\n"
            "    with acting_for.closing_out():\n"
            "        pass\n",
            ["refund"],
        ),
    ],
    ids=["a method", "under another name, nested", "through its module"],
)
def test_the_rule_sees_each_close_out(source: str, found: list[str]):
    assert [name for name, _ in close_outs(ast.parse(source))] == found
