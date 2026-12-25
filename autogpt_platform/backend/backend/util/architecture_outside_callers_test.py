import ast

import pytest

from backend.util.architecture_test import (
    BACKEND_ROOT,
    _iter_backend_py_files,
    _parsed,
)

# ---------------------------------------------------------------------------
# Rule: the APIs for outside apps build no caller of AutoGPT's own apps
# ---------------------------------------------------------------------------
#
# Motivation: a chat operation acts for a ``ChatCaller``, built as one of two
# kinds. AutoGPT's own apps build theirs with ``ChatCaller.web``; an outside
# app's caller, built with ``ChatCaller.app``, names the app, and the chat
# service holds it to what an app may do. Code serving outside apps lives
# under ``api/external/`` and builds the second kind only.

_OUTSIDE_APPS_API = BACKEND_ROOT / "api" / "external"
# The model's own constructors: ``web``, and ``_built``, which both call.
_WEB_CALLER_BUILDERS = frozenset({"web", "_built"})


def test_the_apis_for_outside_apps_build_no_web_caller():
    builds = [
        f"{py.relative_to(BACKEND_ROOT).as_posix()}:{line}"
        for py in _iter_backend_py_files()
        if py.is_relative_to(_OUTSIDE_APPS_API) and not py.name.endswith("_test.py")
        for line in _web_caller_builds(_parsed(py))
    ]
    assert not builds, (
        "Code under api/external/ serves outside apps, so it builds a chat "
        "caller with ChatCaller.app, never ChatCaller.web.\n  " + "\n  ".join(builds)
    )


@pytest.mark.parametrize(
    "source, lines",
    [
        ("ChatCaller.web(user_id, org_id)", [1]),
        ("x = 1\nmodels.ChatCaller.web(user_id, org_id)", [2]),
        (
            "from backend.copilot.chats.models import ChatCaller as Caller\n"
            "Caller.web(user_id, org_id)",
            [2],
        ),
        ("ChatCaller._built(user_id=user_id, organization_id=org_id)", [1]),
        ("ChatCaller.app(user_id, org_id, None, client)", []),
        ("socket.web(user_id)", []),
    ],
)
def test_the_web_caller_scan_reads_each_form(source: str, lines: list[int]):
    assert _web_caller_builds(ast.parse(source)) == lines


def _web_caller_builds(tree: ast.Module) -> list[int]:
    """The lines of *tree* that build a ``ChatCaller`` of AutoGPT's own
    apps, by its name, an alias of it, or as a module's attribute."""
    aliases = [
        alias.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.name == "ChatCaller"
    ]
    names = {"ChatCaller", *(name for name in aliases if name is not None)}
    return sorted(
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in _WEB_CALLER_BUILDERS
        and _is_chat_caller(node.func.value, names)
    )


def _is_chat_caller(node: ast.expr, names: set[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in names
    return isinstance(node, ast.Attribute) and node.attr == "ChatCaller"
