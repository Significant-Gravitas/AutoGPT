"""The error codes copilot tools declare, read from their own source."""

import ast
import functools
from collections.abc import Iterator
from pathlib import Path

_COPILOT_ROOT = Path(__file__).resolve().parents[1]


@functools.cache
def declared_error_codes() -> frozenset[str]:
    """Every string literal the copilot passes as ``ErrorResponse(error=...)``,
    so a code is registered by writing it in its tool. Text built at run time,
    such as ``str(e)``, is never one."""
    return frozenset(
        code
        for path in _COPILOT_ROOT.rglob("*.py")
        if not path.name.endswith("_test.py")
        for code in _codes_in(path.read_text())
    )


def _codes_in(source: str) -> Iterator[str]:
    if "ErrorResponse(" not in source:
        return
    for node in ast.walk(ast.parse(source)):
        match node:
            case ast.Call(
                func=ast.Name(id="ErrorResponse") | ast.Attribute(attr="ErrorResponse"),
                keywords=keywords,
            ):
                for keyword in keywords:
                    if keyword.arg == "error":
                        yield from _literals(keyword.value)


def _literals(expression: ast.expr) -> Iterator[str]:
    """The literal arms of ``"a"``, ``"a" if x else "b"`` and ``x or "a"``."""
    match expression:
        case ast.Constant(value=str() as code):
            yield code
        case ast.IfExp(body=body, orelse=orelse):
            yield from _literals(body)
            yield from _literals(orelse)
        case ast.BoolOp(values=values):
            for value in values:
                yield from _literals(value)
