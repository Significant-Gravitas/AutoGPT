"""The platform-linking service and the bot run with no database of their own:
`AppService.lifespan` connects Redis only, and nothing in either connects
Prisma. So `backend.data.tenancy`'s barriers and access reads, and Prisma
itself, can't run there: they reach a client that isn't connected. A check
there goes to the database manager (`credit_db().has_live_resource_access`),
and a write acting for someone is checked there, in its own call
(`backend.data.acting_for`). Connecting Prisma in either process would make
those checks check nothing, so they stay RPC-only.

The one exception is `platform_linking/db.py`: the database manager serves it
(`backend.data.db_accessors.platform_linking_db`).

It checks direct imports only: an import of Prisma or `backend.data.db`, or of
anything but a type from `backend.data.tenancy`. A module that reads the
database through another module would pass, so a new import there is read
with that in mind. `copilot/bot/` code also runs in the API process, which
has a database; the rule holds for it all the same.
"""

import ast
import pathlib

import pytest

from backend.util.architecture_test import (
    BACKEND_ROOT,
    _iter_backend_py_files,
    _parsed,
)

RPC_ONLY = ("platform_linking/", "copilot/bot/")
SERVED_BY_THE_DATABASE_MANAGER = {"platform_linking/db.py"}
# Types only: nothing that reads the database.
TENANCY_NAMES_ALLOWED = {"ResourceAccess"}


def local_database_uses(tree: ast.Module) -> list[tuple[str, int]]:
    """What in *tree* would use a database this process doesn't have: an
    import of Prisma or `backend.data.db`, or of anything but a type from
    `backend.data.tenancy`, with its line."""
    found: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "prisma" or alias.name.startswith("prisma."):
                    found.append((f"import {alias.name}", node.lineno))
                elif alias.name in ("backend.data.db", "backend.data.tenancy"):
                    found.append((f"import {alias.name}", node.lineno))
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            module, names = node.module, [alias.name for alias in node.names]
            if module == "prisma.enums":
                continue  # Python enums: no database
            if module == "prisma" or module.startswith("prisma."):
                found.append((f"from {module}", node.lineno))
            elif module == "backend.data.db":
                found.append(("from backend.data.db", node.lineno))
            elif module == "backend.data" and {"db", "tenancy"} & set(names):
                found.append(("from backend.data import db/tenancy", node.lineno))
            elif module == "backend.data.tenancy":
                for name in names:
                    if name not in TENANCY_NAMES_ALLOWED:
                        found.append(
                            (f"from backend.data.tenancy import {name}", node.lineno)
                        )
    return found


def _scanned() -> list[tuple[str, pathlib.Path]]:
    files = []
    for path in _iter_backend_py_files():
        rel = path.relative_to(BACKEND_ROOT).as_posix()
        if not rel.startswith(RPC_ONLY) or rel in SERVED_BY_THE_DATABASE_MANAGER:
            continue
        if path.name.endswith("_test.py") or path.name == "conftest.py":
            continue
        files.append((rel, path))
    return files


def test_the_rpc_only_processes_use_no_local_database():
    offences = [
        f"{rel}:{line}: {what}"
        for rel, path in _scanned()
        for what, line in local_database_uses(_parsed(path))
    ]
    assert not offences, (
        "The platform-linking service and the bot have no database of their "
        "own, so this would reach a Prisma client that isn't connected. Ask "
        "the database manager instead (`credit_db().has_live_resource_access`), "
        "and send writes through it acting for the user (`acting_for`).\n"
        + "\n".join(offences)
    )


def test_both_processes_are_scanned():
    """The rule finds files in both, so a move can't make it pass empty."""
    scanned = {rel for rel, _ in _scanned()}
    assert {"platform_linking/chat.py", "copilot/bot/turn_stream.py"} <= scanned


@pytest.mark.parametrize(
    ("source", "found"),
    [
        ("from backend.data.tenancy import live_resource_access_barrier\n", 1),
        ("from backend.data.tenancy import has_live_resource_access\n", 1),
        ("from backend.data.tenancy import ResourceAccess\n", 0),
        ("from backend.data import tenancy\n", 1),
        ("from backend.data.db import prisma\n", 1),
        ("import prisma\n", 1),
        ("from prisma.models import ChatSession\n", 1),
        ("from prisma.enums import ChatRole\n", 0),
        ("from backend.data.db_accessors import credit_db\n", 0),
    ],
    ids=[
        "the barrier",
        "the local access read",
        "a type",
        "the module",
        "the client",
        "prisma",
        "a model",
        "an enum",
        "the accessor",
    ],
)
def test_the_rule_sees_each_local_use(source: str, found: int):
    assert len(local_database_uses(ast.parse(source))) == found
