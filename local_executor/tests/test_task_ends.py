"""A task that is told to stop stops (task_ends.cancel_and_wait).

`task.cancel()`, then `await task` under a handler for CancelledError, also
catches a cancel of the caller that lands during the wait, and the caller
goes on. The package waits for its own tasks through cancel_and_wait, and
nothing in it catches a cancel without raising it again but the few places
listed here, each with why."""

from __future__ import annotations

import ast
import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest

from autogpt_local_executor.task_ends import cancel_and_wait

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "autogpt_local_executor"
# What a cancel arrives as, and what catches it besides.
CANCELS = {"asyncio.CancelledError", "CancelledError", "BaseException"}
# Where a cancel is caught and not raised again in the handler, by file and
# function, and why it isn't lost there.
ALLOWED = {
    ("auth.py", "_to_its_end"): (
        "a keychain change in a thread is waited for to its end, and the cancel is "
        "raised once it has ended"
    ),
    ("computer_use/driver.py", "CuaDriverBridge._stop_client"): (
        "the driver's stop is waited for to its end, and the cancel is raised after it"
    ),
    ("cli.py", "_cmd_start"): "the command's own end: nothing is left to tell to stop",
    ("computer_use/driver.py", "_in_a_thread_of_its_own.work"): (
        "a thread's function, which hands whatever was raised to the one that waits"
    ),
    ("folder_checks.py", "FolderChecks.run.work"): (
        "a thread's function, which hands whatever was raised to the one that waits"
    ),
    ("local_state.py", "_in_a_thread_of_its_own.run"): (
        "a thread's function, which hands whatever was raised to the one that waits"
    ),
    ("platform_info.py", "SessionDisplay._read_into"): (
        "a thread's function, which hands whatever was raised to the one that waits"
    ),
}


def _caught_and_kept(tree: ast.Module) -> Iterator[tuple[str, int]]:
    """Each handler in `tree` that catches a cancel and raises nothing, as
    the function it is in and its line."""

    def visit(node: ast.AST, scope: tuple[str, ...]) -> Iterator[tuple[str, int]]:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                yield from visit(child, (*scope, child.name))
                continue
            if isinstance(child, ast.ExceptHandler):
                kinds = child.type.elts if isinstance(child.type, ast.Tuple) else [child.type]
                catches = child.type is None or any(
                    kind is not None and ast.unparse(kind) in CANCELS for kind in kinds
                )
                raises = any(isinstance(inside, ast.Raise) for inside in ast.walk(child))
                if catches and not raises:
                    yield ".".join(scope), child.lineno
            yield from visit(child, scope)

    yield from visit(tree, ())


def _found() -> dict[tuple[str, str], int]:
    found: dict[tuple[str, str], int] = {}
    for file in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(file.read_text(encoding="utf-8"))
        for function, line in _caught_and_kept(tree):
            found[(file.relative_to(PACKAGE).as_posix(), function)] = line
    return found


def test_no_cancel_is_caught_and_kept_but_where_it_is_said_why() -> None:
    kept = {where: line for where, line in _found().items() if where not in ALLOWED}

    assert not kept, (
        "these catch a cancel and raise nothing: wait for a task with "
        f"task_ends.cancel_and_wait, or say in ALLOWED why the cancel isn't lost: {kept}"
    )


def test_every_place_allowed_is_still_there() -> None:
    assert set(ALLOWED) <= set(_found())


def test_the_check_finds_a_cancel_caught_under_any_of_its_names() -> None:
    source = """
async def one():
    try:
        await task
    except (asyncio.CancelledError, Exception):
        pass

async def two():
    try:
        await task
    except BaseException:
        log()

async def three():
    try:
        await task
    except:
        pass

async def passed_on():
    try:
        await task
    except asyncio.CancelledError:
        tidy()
        raise

async def another_error():
    try:
        await task
    except Exception:
        pass
"""
    assert [name for name, _line in _caught_and_kept(ast.parse(source))] == ["one", "two", "three"]


@pytest.mark.asyncio
async def test_a_cancel_of_the_caller_during_the_wait_is_the_callers() -> None:
    """Awaited under a handler for CancelledError, the caller's own cancel
    was taken for the task's, and the caller went on."""
    ending, let_end = asyncio.Event(), asyncio.Event()

    async def slow_to_end() -> None:
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            ending.set()
            while not let_end.is_set():
                try:
                    await let_end.wait()
                except asyncio.CancelledError:
                    continue
            raise

    went_on: list[str] = []

    async def caller(task: asyncio.Task[None]) -> None:
        await cancel_and_wait(task)
        went_on.append("as if nobody had told it to stop")

    task = asyncio.ensure_future(slow_to_end())
    await asyncio.sleep(0)
    calling = asyncio.ensure_future(caller(task))
    await asyncio.wait_for(ending.wait(), timeout=30)

    calling.cancel()
    let_end.set()
    await asyncio.gather(calling, task, return_exceptions=True)

    assert calling.cancelled() and went_on == []


@pytest.mark.asyncio
async def test_the_tasks_own_end_is_waited_for_and_not_raised() -> None:
    async def parked() -> None:
        await asyncio.Future()

    async def fails_as_it_ends() -> None:
        try:
            await asyncio.Future()
        finally:
            raise RuntimeError("its own failure")

    async def done_already() -> str:
        return "done"

    for work in (parked, fails_as_it_ends, done_already):
        task = asyncio.ensure_future(work())
        await asyncio.sleep(0)

        await cancel_and_wait(task)

        assert task.done(), work.__name__
