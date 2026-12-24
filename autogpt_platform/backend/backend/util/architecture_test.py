"""
Architectural tests for the backend package.

Each rule here exists to prevent a *class* of bug, not to police style.
When adding a rule, document the incident or failure mode that motivated
it so future maintainers know whether the rule still earns its keep.
"""

import ast
import collections
import functools
import pathlib
import sys
from collections.abc import Iterable, Iterator

import pytest

BACKEND_ROOT = pathlib.Path(__file__).resolve().parents[1]


# Async clients shared by the whole process (AsyncOpenAI, httpx.AsyncClient,
# ...) are rejected by architecture_loop_bound_clients_test.py.


def _decorator_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Call):
        return _decorator_name(node.func)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _annotation_names(annotation: ast.expr | None) -> set[str]:
    if annotation is None:
        return set()
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        try:
            parsed = ast.parse(annotation.value, mode="eval").body
        except SyntaxError:
            return set()
        return _annotation_names(parsed)
    names: set[str] = set()
    for child in ast.walk(annotation):
        if isinstance(child, ast.Name):
            names.add(child.id)
        elif isinstance(child, ast.Attribute):
            names.add(child.attr)
    return names


# The rules here and in the sibling architecture_*_test.py files read the
# whole backend, which takes about 10 s to parse, so a session lists, reads
# and parses each file once and every rule shares the result. The file list
# is fixed for the session: a file added mid-session is not listed, while a
# listed file that changes is read again.


@functools.cache
def _backend_py_files() -> tuple[pathlib.Path, ...]:
    return tuple(
        sorted(
            path
            for path in BACKEND_ROOT.rglob("*.py")
            if "__pycache__" not in path.parts
        )
    )


def _iter_backend_py_files() -> Iterator[pathlib.Path]:
    return iter(_backend_py_files())


def _source(path: pathlib.Path) -> str:
    """*path*'s text, read once per session (again if the file changes)."""
    stat = path.stat()
    return _read(path, stat.st_mtime_ns, stat.st_size)


def _parsed(path: pathlib.Path) -> ast.Module:
    """*path* parsed, once per session (again if the file changes). Every rule
    gets the same tree, so a rule must never change it. Raises SyntaxError
    like `ast.parse`."""
    stat = path.stat()
    return _parse(path, stat.st_mtime_ns, stat.st_size)


@functools.cache
def _read(path: pathlib.Path, mtime_ns: int, size: int) -> str:
    return path.read_text(encoding="utf-8")


@functools.cache
def _parse(path: pathlib.Path, mtime_ns: int, size: int) -> ast.Module:
    return ast.parse(_read(path, mtime_ns, size), filename=str(path))


# ---------------------------------------------------------------------------
# Rule: backend code uses pydantic, not stdlib dataclasses
# ---------------------------------------------------------------------------
#
# Motivation: pydantic ``BaseModel`` gives us validation, (de)serialization,
# and JSON-schema generation for free, and the whole backend relies on that
# consistency across the API, the executor, and blocks. A plain ``@dataclass``
# silently bypasses all of it. Shared, framework-agnostic helpers living under
# a ``lib``/``libs`` directory are exempt. Pydantic dataclasses
# (``pydantic.dataclasses``) are a different module and are intentionally
# allowed.

# Path segments whose subtrees are exempt: shared helpers under a `lib`/`libs`
# folder may use stdlib dataclasses; everything else must not.
_DATACLASS_EXEMPT_DIR_NAMES = frozenset({"lib", "libs"})

# Pre-existing offenders (present in `dev` as of merge-base 9822fe4b) tracked
# for future migration to pydantic. Excluded so the rule catches NEW violations
# without blocking unrelated PRs. Paths are posix-relative to the backend
# package root. Burn this list down; do not add to it.
_DATACLASS_KNOWN_OFFENDERS = frozenset(
    {
        "api/features/builder/db.py",
        # ``search/`` siblings to the original ``store/`` offenders — landed
        # in dev's global-search rollout (#13217) after this allowlist was
        # last snapshotted. Tracked here so the rule still catches genuinely
        # new violations; migrate alongside the ``store/`` originals.
        "api/features/search/content_handlers.py",
        "api/features/search/hybrid_search.py",
        "api/features/store/content_handlers.py",
        "api/features/store/hybrid_search.py",
        "blocks/codex.py",
        "copilot/baseline/service.py",
        "copilot/bot/adapters/base.py",
        "copilot/bot/bot_backend.py",
        "copilot/sdk/compaction.py",
        "copilot/sdk/file_ref.py",
        "copilot/sdk/service.py",
        "copilot/sdk/service_test.py",
        "copilot/sdk/session_waiter.py",
        "copilot/stream_registry.py",
        # Self-distilled skills registry added by dev's copilot-skills PR
        # series; predates this allowlist refresh, same migration plan.
        "copilot/tools/skills.py",
        "copilot/tools/helpers.py",
        "copilot/transcript.py",
        "util/cache.py",
        "util/prompt.py",
        "util/sandbox_files.py",
        "util/tool_call_loop.py",
    }
)


def _dataclass_imports(path: pathlib.Path) -> list[tuple[int, str]]:
    """Return (lineno, description) for every stdlib ``dataclasses`` import."""
    try:
        tree = _parsed(path)
    except SyntaxError:
        return []
    offenses: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "dataclasses" or alias.name.startswith("dataclasses."):
                    offenses.append((node.lineno, "imports the `dataclasses` module"))
        elif isinstance(node, ast.ImportFrom):
            # `from dataclasses import ...`; `from pydantic.dataclasses import ...`
            # has a different module and is intentionally allowed.
            if node.module == "dataclasses":
                names = ", ".join(alias.name for alias in node.names)
                offenses.append((node.lineno, f"imports `{names}` from `dataclasses`"))
    return offenses


def test_backend_uses_pydantic_not_dataclasses():
    offenders: list[str] = []
    for py in _iter_backend_py_files():
        rel = py.relative_to(BACKEND_ROOT)
        if set(rel.parts) & _DATACLASS_EXEMPT_DIR_NAMES:
            continue
        if rel.as_posix() in _DATACLASS_KNOWN_OFFENDERS:
            continue
        for lineno, reason in _dataclass_imports(py):
            offenders.append(f"  backend/{rel}:{lineno} {reason}")

    assert not offenders, (
        "Backend code must use a pydantic `BaseModel` instead of stdlib "
        "`dataclasses` (only shared `lib`/`libs` helpers are exempt). "
        "Replace these with `pydantic.BaseModel`:\n" + "\n".join(sorted(offenders))
    )


# ---------------------------------------------------------------------------
# Rule: tests never patch the shared clock or sleep
# ---------------------------------------------------------------------------
#
# Motivation: ``patch("asyncio.sleep")``, ``patch.object(time, "time")`` and
# ``patch("backend.x.y.asyncio.sleep")`` (where ``y`` does ``import asyncio``)
# all replace the attribute on the one shared module, so every coroutine and
# library in the test's event loop sleeps or reads the clock through the stub.
# That made the copilot dispatch-retry test flaky (OPEN-3475), stalled the
# desktop opener test (#14633), and expired an ``ExpiringDict`` lock table
# under ``creds_manager_lock_test.py``. Patch a name the module under test bound
# itself (``from asyncio import sleep``, then ``patch("backend.x.y.sleep")``),
# or inject the clock or sleep.

_GLOBAL_CLOCK_PATCH_TARGETS = frozenset(
    {"time.sleep", "asyncio.sleep", "time.time", "time.monotonic"}
)

# Pre-existing offenders: "<path> <target>" -> how many such patches the file
# makes. Burn this down; do not add to it. A count above it fails the rule, a
# count below it fails the staleness check, so a fixed site lowers the number.
_GLOBAL_CLOCK_PATCH_OFFENDERS = {
    "blocks/rss_test.py asyncio.sleep": 2,
}


def test_no_global_clock_or_sleep_patches():
    found = _global_clock_patches()
    counts = collections.Counter((rel, target) for rel, target, _ in found)
    over = {
        key
        for key, n in counts.items()
        if n > _GLOBAL_CLOCK_PATCH_OFFENDERS.get(f"{key[0]} {key[1]}", 0)
    }
    new = sorted(
        f"  backend/{rel}:{lineno} patches {target}"
        for rel, target, lineno in found
        if (rel, target) in over
    )
    assert not new, (
        "Tests must not patch time.sleep, asyncio.sleep, time.time or "
        "time.monotonic on the shared module, by any path that reaches it: "
        "the stub reaches every coroutine and library in the process. Patch "
        "a name the module under test bound itself (`from asyncio import "
        'sleep`, then patch("backend.x.y.sleep")) or inject the clock or '
        "sleep. An allowlisted file over its count lists all its sites:\n"
        + "\n".join(new)
    )


def test_global_clock_patch_offenders_are_not_stale():
    counts = collections.Counter(
        f"{rel} {target}" for rel, target, _ in _global_clock_patches()
    )
    stale = sorted(
        f"{key}: {allowed} allowed, {counts[key]} found"
        for key, allowed in _GLOBAL_CLOCK_PATCH_OFFENDERS.items()
        if counts[key] < allowed
    )
    assert not stale, (
        "These _GLOBAL_CLOCK_PATCH_OFFENDERS counts are above what the files "
        "still patch; lower them (or drop the entry at 0):\n  " + "\n  ".join(stale)
    )


@pytest.mark.parametrize(
    "source, expected",
    [
        ('patch("asyncio.sleep")', ["asyncio.sleep"]),
        ('patch("backend.fake.shares.asyncio.sleep")', ["asyncio.sleep"]),
        ('patch("backend.fake.binds.sleep")', []),
        ('import time\npatch.object(time, "sleep")', ["time.sleep"]),
        (
            "import time\npatch.multiple(time, sleep=1, monotonic=2)",
            ["time.sleep", "time.monotonic"],
        ),
        ('from unittest.mock import patch as p\np("time.time")', ["time.time"]),
        ('patch(target="time.sleep")', ["time.sleep"]),
        (
            'def t():\n    import time as clock\n    patch.object(clock, "sleep")',
            ["time.sleep"],
        ),
        (
            '_M = "backend.fake.shares"\npatch(f"{_M}.asyncio.sleep")',
            ["asyncio.sleep"],
        ),
        ('_T = "time.sleep"\npatch(_T)', ["time.sleep"]),
        ('patch(f"{unknown()}.asyncio.sleep")', []),
    ],
)
def test_clock_patch_resolver_reads_each_form(
    source: str, expected: list[str], monkeypatch: pytest.MonkeyPatch
):
    # Synthetic modules, so an import change in real code cannot move this test.
    fake = {
        "backend.fake.shares": "import asyncio\n",
        "backend.fake.binds": "from time import sleep\n",
    }
    monkeypatch.setattr(
        sys.modules[__name__],
        "_module_tree",
        lambda module: (
            (ast.parse(fake[module]), "backend.fake") if module in fake else None
        ),
    )
    tree = ast.parse(source)
    names = _import_bindings(tree.body, "backend.util")
    consts = _string_constants(tree)
    found = [
        target
        for call, scope in _calls_in_scope(tree, names, "backend.util")
        for target in _patched_clock_targets(call, scope, consts)
    ]
    assert found == expected


@functools.cache
def _global_clock_patches() -> tuple[tuple[str, str, int], ...]:
    found: list[tuple[str, str, int]] = []
    for py in _iter_backend_py_files():
        try:
            tree = _parsed(py)
        except SyntaxError:
            continue
        rel = py.relative_to(BACKEND_ROOT).as_posix()
        package = _package_of(rel)
        names = _import_bindings(tree.body, package)
        consts = _string_constants(tree)
        for call, scope in _calls_in_scope(tree, names, package):
            for target in _patched_clock_targets(call, scope, consts):
                found.append((rel, target, call.lineno))
    return tuple(found)


def _calls_in_scope(node: ast.AST, names: dict[str, str], package: str):
    """Each call with the import bindings visible to it, so a test-local
    `import time as clock` resolves inside that test."""
    for child in ast.iter_child_nodes(node):
        scope = names
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = names | _import_bindings(ast.walk(child), package)
        elif isinstance(child, ast.Call):
            yield child, names
        yield from _calls_in_scope(child, scope, package)


def _patched_clock_targets(
    call: ast.Call, names: dict[str, str], consts: dict[str, str]
) -> list[str]:
    """Shared-module clock targets of `patch(...)`, `patch.object(...)`,
    `patch.multiple(...)` and `setattr(...)`, aliases included. A target built
    from anything but literals and module-level string constants is skipped."""
    func = _qualified(call.func, names) or ""
    kind = func.rsplit(".", 2)[-2:]
    first = _argument(call, 0, "target")
    second = _argument(call, 1, "attribute", "name")
    dotted = _str_value(first, consts) if first else None
    if kind[-1] in ("patch", "setattr") and dotted:
        owner, _, attr = dotted.rpartition(".")
        pairs = [(owner, attr)]
    elif (kind == ["patch", "object"] or kind[-1] == "setattr") and first and second:
        owner, attr = _owner_path(first, names, consts), _str_value(second, consts)
        pairs = [(owner, attr)] if owner and attr else []
    elif kind == ["patch", "multiple"] and first:
        owner = _owner_path(first, names, consts)
        keywords = [kw.arg for kw in call.keywords if kw.arg != "target"]
        pairs = [(owner, attr) for attr in keywords if owner and attr]
    else:
        return []
    targets = [f"{_resolve(owner)}.{attr}" for owner, attr in pairs]
    return [t for t in targets if t in _GLOBAL_CLOCK_PATCH_TARGETS]


def _argument(call: ast.Call, index: int, *keywords: str) -> ast.expr | None:
    if len(call.args) > index:
        return call.args[index]
    return next((kw.value for kw in call.keywords if kw.arg in keywords), None)


def _owner_path(
    node: ast.expr, names: dict[str, str], consts: dict[str, str]
) -> str | None:
    return _str_value(node, consts) or _qualified(node, names)


def _qualified(node: ast.expr, names: dict[str, str]) -> str | None:
    if isinstance(node, ast.Name):
        return names.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        base = _qualified(node.value, names)
        return f"{base}.{node.attr}" if base else None
    return None


def _resolve(path: str, depth: int = 0) -> str:
    """Follow module-level import bindings, so
    "backend.blocks.exa.research.asyncio" -> "asyncio" when research.py
    does `import asyncio`."""
    parts = path.split(".")
    for i in range(len(parts), 0, -1):
        found = _module_tree(".".join(parts[:i]))
        if found is None:
            continue
        if i == len(parts) or depth > 5:
            return path
        tree, package = found
        binding = _import_bindings(tree.body, package).get(parts[i])
        if binding is None:
            return path
        return _resolve(".".join([binding, *parts[i + 1 :]]), depth + 1)
    return path


@functools.cache
def _module_tree(module: str) -> tuple[ast.Module, str] | None:
    """The parsed backend module and the package its relative imports use."""
    if module != "backend" and not module.startswith("backend."):
        return None
    base = BACKEND_ROOT.joinpath(*module.split(".")[1:])
    for path, package in (
        (base / "__init__.py", module),
        (base.with_suffix(".py"), module.rpartition(".")[0]),
    ):
        if path.is_file():
            try:
                return _parsed(path), package
            except SyntaxError:
                return None
    return None


def _import_bindings(nodes: Iterable[ast.AST], package: str) -> dict[str, str]:
    """Names the given import statements bind, mapped to their dotted origin."""
    names: dict[str, str] = {}
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    names[alias.asname] = alias.name
                else:
                    top = alias.name.split(".")[0]
                    names[top] = top
        elif isinstance(node, ast.ImportFrom):
            origin = _absolute_module(node, package)
            for alias in node.names:
                names[alias.asname or alias.name] = f"{origin}.{alias.name}"
    return names


def _absolute_module(node: ast.ImportFrom, package: str) -> str:
    if not node.level:
        return node.module or ""
    base = package.split(".")[: len(package.split(".")) - node.level + 1]
    return ".".join([*base, *([node.module] if node.module else [])])


def _package_of(rel: str) -> str:
    return ".".join(["backend", *rel.split("/")[:-1]])


def _string_constants(tree: ast.Module) -> dict[str, str]:
    """Module-level `NAME = "..."` (or an f-string of such) assignments."""
    consts: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target, value = node.target, node.value
        else:
            continue
        resolved = _str_value(value, consts)
        if isinstance(target, ast.Name) and resolved is not None:
            consts[target.id] = resolved
    return consts


def _str_value(node: ast.expr, consts: dict[str, str]) -> str | None:
    """A literal, a module-level string constant, or an f-string of those."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return consts.get(node.id)
    if isinstance(node, ast.JoinedStr):
        parts = []
        for part in node.values:
            expr = part
            if isinstance(part, ast.FormattedValue):
                if part.conversion != -1 or part.format_spec is not None:
                    return None
                expr = part.value
            value = _str_value(expr, consts)
            if value is None:
                return None
            parts.append(value)
        return "".join(parts)
    return None


# ---------------------------------------------------------------------------
# Rule: copilot code touches the chat's working directory only through host_fs
# ---------------------------------------------------------------------------
#
# Motivation: copilot code reaches the chat's working directory only through
# ``backend/copilot/host_fs.py``, which opens a checked path without following a
# link. A listed call acts on a path outside that directory, or on all of it.

_WORKDIR_NAMES = frozenset(
    {
        "get_sdk_cwd",
        "get_workspace_dir",
        "is_allowed_local_path",
        "make_session_path",
        "resolve_allowed_local_path",
        "sdk_cwd",
        "validate_ephemeral_path",
        "workdir_root",
        "working_dir",
    }
)
_BY_NAME_FILE_CALLS = {
    "os": frozenset(
        {
            "access", "chmod", "chown", "lchown", "link", "listdir", "lstat",
            "makedirs", "mkdir", "mkfifo", "open", "readlink", "remove",
            "removedirs", "rename", "renames", "replace", "rmdir", "scandir",
            "stat", "symlink", "truncate", "unlink", "utime", "walk",
        }
    ),
    "os.path": frozenset(
        {
            "exists", "getatime", "getctime", "getmtime", "getsize", "isdir",
            "isfile", "islink", "lexists", "samefile",
        }
    ),
    "shutil": frozenset(
        {"chown", "copy", "copy2", "copyfile", "copymode", "copystat", "copytree",
         "move", "rmtree"}
    ),
    "io": frozenset({"open"}),
    "glob": frozenset({"glob", "iglob"}),
}  # fmt: skip
_PATH_METHODS = frozenset(
    {
        "chmod", "exists", "glob", "hardlink_to", "is_dir", "is_file",
        "is_symlink", "iterdir", "lstat", "mkdir", "open", "read_bytes",
        "read_text", "readlink", "rglob", "rmdir", "samefile", "stat",
        "symlink_to", "touch", "unlink", "write_bytes", "write_text",
    }
)  # fmt: skip
# Path's forms take one argument; str.replace takes two.
_ONE_ARG_PATH_METHODS = frozenset({"rename", "replace"})

# "<path> <function> <call>" -> how many such calls it makes, and what they act on.
_CLI_PROJECTS = "the CLI's projects directory"
_WHOLE_DIR = "a whole directory; shutil.rmtree follows no link inside it"
_CLI_TMPDIR = "the CLI's temp directory, beside the working directory"
_CREATES_IT = "creates the working directory itself"
_WORKDIR_FILE_CALL_OFFENDERS: dict[str, tuple[int, str]] = {
    "copilot/baseline/service.py stream_chat_completion_baseline shutil.rmtree": (
        1,
        _WHOLE_DIR,
    ),
    "copilot/sdk/cost_tracking.py read_cli_session_usage .read_text": (
        1,
        _CLI_PROJECTS,
    ),
    "copilot/sdk/service.py _cleanup_sdk_tool_results shutil.rmtree": (2, _WHOLE_DIR),
    "copilot/sdk/service.py _make_cli_tmpdir os.lstat": (1, _CLI_TMPDIR),
    "copilot/sdk/service.py _make_cli_tmpdir os.mkdir": (1, _CLI_TMPDIR),
    "copilot/sdk/service.py _scrub_resumed_memory_for_retry .read_bytes": (
        1,
        _CLI_PROJECTS,
    ),
    "copilot/sdk/service.py _write_cli_session_to_disk .write_bytes": (
        1,
        _CLI_PROJECTS,
    ),
    "copilot/sdk/service.py _write_cli_session_to_disk os.makedirs": (1, _CLI_PROJECTS),
    "copilot/sdk/service.py _restore_cli_session_for_turn shutil.rmtree": (
        1,
        _CLI_PROJECTS,
    ),
    "copilot/sdk/service.py delete_stale_cli_session_file .unlink": (1, _CLI_PROJECTS),
    "copilot/sdk/service.py read_cli_session_from_disk .read_bytes": (1, _CLI_PROJECTS),
    "copilot/sdk/service.py read_cli_session_from_disk .write_bytes": (
        1,
        _CLI_PROJECTS,
    ),
    "copilot/sdk/service.py stream_chat_completion_sdk os.makedirs": (1, _CREATES_IT),
    "copilot/tools/sandbox.py _build_bwrap_command os.path.exists": (
        1,
        "host system paths bound into the sandbox",
    ),
    "copilot/tools/sandbox.py _build_bwrap_command os.path.islink": (
        1,
        "host system paths bound into the sandbox",
    ),
    "copilot/tools/sandbox.py get_workspace_dir os.makedirs": (1, _CREATES_IT),
    "copilot/tools/skills.py _load_default_body .read_text": (
        1,
        "default skill bodies shipped with the backend",
    ),
    "copilot/transcript.py cleanup_stale_project_dirs .is_dir": (2, _CLI_PROJECTS),
    "copilot/transcript.py cleanup_stale_project_dirs .iterdir": (1, _CLI_PROJECTS),
    "copilot/transcript.py cleanup_stale_project_dirs os.path.isdir": (
        1,
        _CLI_PROJECTS,
    ),
    "copilot/transcript.py cleanup_stale_project_dirs shutil.rmtree": (
        2,
        _CLI_PROJECTS,
    ),
    "copilot/transcript.py cleanup_stale_project_dirs .stat": (2, _CLI_PROJECTS),
    "copilot/transcript.py clear_project_dir os.rename": (1, _CLI_PROJECTS),
    "copilot/transcript.py read_compacted_entries .read_text": (1, _CLI_PROJECTS),
    "copilot/transcript.py remove_cleared_project_dirs .glob": (1, _CLI_PROJECTS),
    "copilot/transcript.py remove_cleared_project_dirs shutil.rmtree": (
        1,
        _CLI_PROJECTS,
    ),
}


def test_workdir_modules_use_host_fs():
    found = _workdir_file_calls()
    counts = collections.Counter(key for key, _ in found)
    new = sorted(
        f"  backend/{key.split()[0]}:{lineno} {key.split()[1]}() calls {key.split()[2]}"
        for key, lineno in found
        if counts[key] > _WORKDIR_FILE_CALL_OFFENDERS.get(key, (0, ""))[0]
    )
    assert not new, (
        "A copilot module that names the chat's working directory opens, checks "
        "and changes files there through backend/copilot/host_fs.py (pass "
        "`opener=open_no_follow` to open()). A call on a path outside that "
        "directory goes in _WORKDIR_FILE_CALL_OFFENDERS with what it acts on:\n"
        + "\n".join(new)
    )


def test_workdir_file_call_offenders_are_not_stale():
    counts = collections.Counter(key for key, _ in _workdir_file_calls())
    stale = sorted(
        f"{key}: {allowed} allowed, {counts[key]} found"
        for key, (allowed, _) in _WORKDIR_FILE_CALL_OFFENDERS.items()
        if counts[key] < allowed
    )
    assert not stale, (
        "These _WORKDIR_FILE_CALL_OFFENDERS counts are above what the modules "
        "still call; lower them (or drop the entry at 0):\n  " + "\n  ".join(stale)
    )


@pytest.mark.parametrize(
    "source, expected",
    [
        ("def f(sdk_cwd):\n    open(sdk_cwd)", ["f open"]),
        ("def f(sdk_cwd):\n    open(sdk_cwd, opener=open_no_follow)", []),
        ("def f(sdk_cwd):\n    open(sdk_cwd, opener=partial(open_no_follow))", []),
        ("def f(sdk_cwd):\n    open(sdk_cwd, opener=other)", ["f open"]),
        ("def f(sdk_cwd):\n    to_thread(shutil.rmtree, sdk_cwd)", ["f shutil.rmtree"]),
        ("def f(sdk_cwd):\n    os.path.exists(sdk_cwd)", ["f os.path.exists"]),
        ("def f(sdk_cwd):\n    Path(sdk_cwd).write_text('x')", ["f .write_text"]),
        ("def f(sdk_cwd):\n    os.path.join(sdk_cwd, 'x')", []),
        ("def f(path):\n    os.remove(path)", []),
        ("def f(sdk_cwd):\n    Path(sdk_cwd).open()", ["f .open"]),
        ("def f(sdk_cwd):\n    Path(sdk_cwd).exists()", ["f .exists"]),
        ("def f(sdk_cwd):\n    Path(sdk_cwd).stat()", ["f .stat"]),
        ("def f(sdk_cwd):\n    Path(sdk_cwd).rename('x')", ["f .rename"]),
        ("def f(sdk_cwd):\n    Path(sdk_cwd).replace('x')", ["f .replace"]),
        ("def f(sdk_cwd):\n    Path(sdk_cwd).readlink()", ["f .readlink"]),
        ("def f(sdk_cwd):\n    Path(sdk_cwd).samefile('x')", ["f .samefile"]),
        ("def f(sdk_cwd):\n    Path(sdk_cwd).glob('*')", ["f .glob"]),
        ("def f(sdk_cwd):\n    glob.glob(sdk_cwd)", ["f glob.glob"]),
        ("def f(sdk_cwd):\n    glob.iglob(sdk_cwd)", ["f glob.iglob"]),
        ("def f(sdk_cwd):\n    codecs.open(sdk_cwd)", ["f .open"]),
        ("def f(sdk_cwd):\n    Image.open(sdk_cwd)", ["f .open"]),
        ("from os import remove\ndef f(sdk_cwd):\n    remove(sdk_cwd)", ["f os.remove"]),
        ("from os import remove as rm\ndef f(sdk_cwd):\n    rm(sdk_cwd)", ["f os.remove"]),
        ("from shutil import rmtree\ndef f(sdk_cwd):\n    to_thread(rmtree, sdk_cwd)", ["f shutil.rmtree"]),
        ("from os.path import exists\ndef f(sdk_cwd):\n    exists(sdk_cwd)", ["f os.path.exists"]),
        ("from glob import glob\ndef f(sdk_cwd):\n    glob(sdk_cwd)", ["f glob.glob"]),
        ("from os import path\ndef f(sdk_cwd):\n    path.isfile(sdk_cwd)", ["f os.path.isfile"]),
        ("import shutil as sh\ndef f(sdk_cwd):\n    sh.copy(sdk_cwd, 'x')", ["f shutil.copy"]),
        ("import os.path as osp\ndef f(sdk_cwd):\n    osp.exists(sdk_cwd)", ["f os.path.exists"]),
        ("from os import path\ndef f(sdk_cwd):\n    path.join(sdk_cwd, 'x')", []),
        ("def f(sdk_cwd):\n    sdk_cwd.replace('/', '_')", []),
        ("def f(sdk_cwd):\n    os.replace(sdk_cwd, 'x')", ["f os.replace"]),
    ],
)  # fmt: skip
def test_workdir_file_call_scan_reads_each_form(source: str, expected: list[str]):
    assert [f"{fn} {call}" for fn, call, _ in _file_calls_in(ast.parse(source))] == (
        expected
    )


def _workdir_file_calls() -> list[tuple[str, int]]:
    found: list[tuple[str, int]] = []
    for py in sorted((BACKEND_ROOT / "copilot").rglob("*.py")):
        rel = py.relative_to(BACKEND_ROOT).as_posix()
        if py.name.endswith("_test.py") or rel == "copilot/host_fs.py":
            continue
        tree = _parsed(py)
        found += [
            (f"{rel} {fn} {call}", lineno) for fn, call, lineno in _file_calls_in(tree)
        ]
    return found


def _file_calls_in(tree: ast.Module) -> list[tuple[str, str, int]]:
    """By-name file calls in *tree*, if it names the working directory at all."""
    names = {
        getattr(n, "id", None) or getattr(n, "arg", None) or getattr(n, "attr", None)
        for n in ast.walk(tree)
        if isinstance(n, (ast.Name, ast.arg, ast.Attribute))
    }
    if not names & _WORKDIR_NAMES:
        return []
    owner = _enclosing_functions(tree)
    imported = _imported_names(tree)
    calls = []
    for node in ast.walk(tree):
        call = _by_name_file_call(node, imported)
        if call:
            calls.append((owner.get(node, "<module>"), call, node.lineno))
    return sorted(calls, key=lambda c: c[2])


def _by_name_file_call(node: ast.AST, imported: dict[str, str]) -> str | None:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id != "open":
            return None
        opener = next((k.value for k in node.keywords if k.arg == "opener"), None)
        safe = opener is not None and any(
            isinstance(n, ast.Name) and n.id == "open_no_follow"
            for n in ast.walk(opener)
        )
        return None if safe else "open"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        attr = node.func.attr
        if attr in _ONE_ARG_PATH_METHODS and _owner(node.func, imported) is None:
            return f".{attr}" if len(node.args) == 1 else None
        return None
    if isinstance(node, ast.Name):
        full = imported.get(node.id)
        return full if full and full not in _BY_NAME_FILE_CALLS else None
    if not isinstance(node, ast.Attribute):
        return None
    owner = _owner(node, imported)
    if owner in _BY_NAME_FILE_CALLS:
        return (
            f"{owner}.{node.attr}" if node.attr in _BY_NAME_FILE_CALLS[owner] else None
        )
    return f".{node.attr}" if node.attr in _PATH_METHODS else None


def _owner(node: ast.Attribute, imported: dict[str, str]) -> str | None:
    owner = _dotted(node.value)
    owner = imported.get(owner, owner) if owner else None
    return owner if owner in _BY_NAME_FILE_CALLS else None


def _imported_names(tree: ast.Module) -> dict[str, str]:
    """Local name -> the listed module or function it was imported as."""
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname and alias.name in _BY_NAME_FILE_CALLS:
                    names[alias.asname] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                full = f"{node.module}.{alias.name}"
                listed = _BY_NAME_FILE_CALLS.get(node.module, frozenset())
                if full in _BY_NAME_FILE_CALLS or alias.name in listed:
                    names[alias.asname or alias.name] = full
    return names


def _dotted(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return f"{node.value.id}.{node.attr}"
    return None


def _enclosing_functions(tree: ast.Module) -> dict[ast.AST, str]:
    owner: dict[ast.AST, str] = {}
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in ast.walk(fn):
                owner[child] = fn.name  # inner functions overwrite outer ones
    return owner


def test_known_offenders_use_posix_separators():
    """Known-offender entries must use forward slashes since the comparison
    key is built from pathlib.Path.relative_to() which uses OS-native
    separators. On Windows this would be backslashes, causing false positives.

    Ensure the key construction normalises to forward slashes.
    """
    for entry in _DATACLASS_KNOWN_OFFENDERS | set(_GLOBAL_CLOCK_PATCH_OFFENDERS):
        path_part = entry.split()[0]
        assert "\\" not in path_part, (
            f"known-offenders entry uses backslash: {entry!r}. "
            "Use forward slashes — the test should normalise Path separators."
        )


# ---------------------------------------------------------------------------
# Rule: a pattern that isn't a literal is compiled through compile_user_regex
# ---------------------------------------------------------------------------
#
# Motivation: compile_user_regex bounds what a pattern compiles to and skips the
# module cache, and a block never hands `re` its input as a pattern (re.escape of
# an input is fine). Input copied to a local first is followed within one module.

_REGEX_FUNCTIONS = frozenset(
    {
        "compile",
        "search",
        "match",
        "fullmatch",
        "finditer",
        "findall",
        "sub",
        "subn",
        "split",
        "splititer",
    }
)
_USER_REGEX_MODULE = "util/user_regex.py"


def test_patterns_from_input_go_through_compile_user_regex():
    offenders: list[str] = []
    for py in _iter_backend_py_files():
        rel = py.relative_to(BACKEND_ROOT)
        if _is_test_file(rel) or rel.as_posix() == _USER_REGEX_MODULE:
            continue
        tree = _parsed(py)
        for lineno, reason in _unchecked_pattern_calls(tree, rel.parts[0] == "blocks"):
            offenders.append(f"  backend/{rel}:{lineno} {reason}")

    assert not offenders, (
        "Compile a pattern that isn't a string literal with "
        "`backend.util.user_regex.compile_user_regex`:\n" + "\n".join(sorted(offenders))
    )


@pytest.mark.parametrize(
    "source, in_block, flagged",
    [
        ("import regex\nregex.search(pattern, text)", False, True),
        ("import regex as rx\nrx.compile(pattern)", False, True),
        ("from regex import finditer\nfinditer(pattern, text)", False, True),
        ("import regex\nregex.search(r'\\d+', text)", False, False),
        ("import re\nre.search(input_data.pattern, text)", True, True),
        ("import re\nre.compile(rf'{input_data.prefix}\\d')", True, True),
        ("import re\nre.search(re.escape(input_data.word), text)", True, False),
        ("import re\nre.search(input_data.pattern, text)", False, False),
        ("import re\np = input_data.pattern\nre.search(p, text)", True, True),
        ("import re\np: str = input_data.pattern\nre.search(p, text)", True, True),
        ("import re\nif x:\n    q = input_data.p\np = q\nre.search(p, t)", True, True),
        ("import re, html\nre.search(html.escape(input_data.p), t)", True, True),
        ("import re\nre.search(pattern=input_data.pattern, string=t)", True, True),
        ("import regex\nregex.compile(pattern=pattern)", False, True),
        ("from regex import compile as c\nc(pattern)", False, True),
    ],
)
def test_unchecked_pattern_calls_reads_each_form(
    source: str, in_block: bool, flagged: bool
):
    assert bool(_unchecked_pattern_calls(ast.parse(source), in_block)) is flagged


def _is_test_file(rel: pathlib.PurePath) -> bool:
    return (
        "test" in rel.parts[:-1]
        or rel.name.endswith("_test.py")
        or rel.name.startswith("test_")
        or rel.name == "conftest.py"
    )


def _unchecked_pattern_calls(tree: ast.Module, in_block: bool) -> list[tuple[int, str]]:
    modules: dict[str, str] = {}
    functions: dict[str, tuple[str, str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ("re", "regex"):
                    modules[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module in ("re", "regex"):
            for alias in node.names:
                if alias.name in _REGEX_FUNCTIONS:
                    functions[alias.asname or alias.name] = (node.module, alias.name)
    inputs = _names_holding_input(tree)

    offenses: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            module, name = modules.get(func.value.id), func.attr
        elif isinstance(func, ast.Name) and func.id in functions:
            module, name = functions[func.id]
        else:
            continue
        pattern = _argument(node, 0, "pattern")
        if module is None or name not in _REGEX_FUNCTIONS or pattern is None:
            continue
        if module == "regex" and not (
            isinstance(pattern, ast.Constant) and isinstance(pattern.value, str)
        ):
            offenses.append((node.lineno, f"passes `regex.{name}` a non-literal"))
        elif module == "re" and in_block and _reads_input_unescaped(pattern, inputs):
            offenses.append((node.lineno, f"passes `re.{name}` the block's input"))
    return offenses


def _names_holding_input(tree: ast.Module) -> set[str]:
    names = {"input_data"}
    assigns = [
        (node.targets if isinstance(node, ast.Assign) else [node.target], node.value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None
    ]
    # ast.walk reaches a nested assignment after the shallower ones that read it.
    while True:
        added = {
            target.id
            for targets, value in assigns
            if _reads_input_unescaped(value, names)
            for target in targets
            if isinstance(target, ast.Name)
        } - names
        if not added:
            return names
        names |= added


def _reads_input_unescaped(node: ast.AST, inputs: set[str]) -> bool:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "escape"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "re"
    ):
        return False
    if isinstance(node, ast.Name) and node.id in inputs:
        return True
    return any(
        _reads_input_unescaped(child, inputs) for child in ast.iter_child_nodes(node)
    )


# ---------------------------------------------------------------------------
# Rule: only cli_io.py puts a line on the Claude Code CLI's stdin
# ---------------------------------------------------------------------------
#
# Motivation: that stream carries the SDK's control protocol as well as the
# conversation, so every send goes through cli_io.py, which writes user turns only.

_CLI_IO_MODULE = "copilot/sdk/cli_io.py"


def _imports_claude_agent_sdk(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name.split(".")[0] == "claude_agent_sdk" for a in node.names):
                return True
        elif (
            isinstance(node, ast.ImportFrom)
            and (node.module or "").split(".")[0] == "claude_agent_sdk"
        ):
            return True
    return False


def test_only_cli_io_writes_to_the_cli_stdin():
    offenders: list[str] = []
    for py in _iter_backend_py_files():
        rel = py.relative_to(BACKEND_ROOT).as_posix()
        if rel == _CLI_IO_MODULE or py.name.endswith("_test.py"):
            continue
        try:
            tree = _parsed(py)
        except SyntaxError:
            continue
        if not _imports_claude_agent_sdk(tree):
            continue
        for node in ast.walk(tree):
            # `self._transport` is a module's own attribute; `<client>._transport`
            # reaches into the SDK's.
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "_transport"
                and not (isinstance(node.value, ast.Name) and node.value.id == "self")
            ):
                offenders.append(f"{rel}:{node.lineno} ._transport")
            if (
                isinstance(node, ast.ImportFrom)
                and (node.module or "").split(".")[0] == "claude_agent_sdk"
                and any(a.name == "query" for a in node.names)
            ):
                offenders.append(
                    f"{rel}:{node.lineno} import of claude_agent_sdk.query"
                )
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Attribute):
                name = func.attr
            elif isinstance(func, ast.Name):
                name = func.id
            else:
                continue
            # Every SDK entry point that writes a prompt: the client's query()
            # and connect(prompt), the module-level query(), and a transport's write().
            if name in ("query", "stream_input"):
                offenders.append(f"{rel}:{node.lineno} {name}(...)")
            elif name == "connect" and (node.args or node.keywords):
                offenders.append(f"{rel}:{node.lineno} connect(<prompt>)")
            elif (
                name == "write"
                and isinstance(func, ast.Attribute)
                and "transport" in ast.unparse(func.value).lower()
            ):
                offenders.append(f"{rel}:{node.lineno} <transport>.write(...)")

    assert not offenders, (
        "Only backend/copilot/sdk/cli_io.py may send a message to the Claude "
        "Code CLI; it writes user turns only.\n\n"
        "Offenders:\n  " + "\n  ".join(offenders) + "\n\n"
        "Fix: call cli_io.send_user_text() or cli_io.send_user_blocks()."
    )


# ---------------------------------------------------------------------------
# Rule: what an E2B sandbox sends back is read through a limit
# ---------------------------------------------------------------------------
#
# Motivation: a sandbox's output and files are read into this process, and a
# limit applied after reading bounds nothing. `files.read` is called with
# format="stream" and stopped at the caller's limit (`read_sandbox_file`);
# `commands.run` goes through `run_sandbox_command`, or, like bash_exec,
# follows a background handle with callbacks that stop at a limit; a code
# interpreter sandbox is created or connected as `OutputLimitedCodeSandbox`.
# A Local PC's files are read with `files.read_capped`, which asks its
# companion for no more than the limit. Its commands run in one request whose
# reply the companion cuts to a bounded prefix and the relay refuses past its
# envelope limit; local_pc_file_tools.py holds only such commands.

_SANDBOX_COMMAND_RUNNERS = frozenset(
    {
        "util/sandbox_output.py",
        "copilot/tools/bash_exec.py",
        "copilot/sdk/local_pc_file_tools.py",
    }
)


def test_sandbox_output_is_read_through_a_limit():
    offenders = [
        f"backend/{rel}:{lineno} {what}"
        for rel, lineno, what in _unbounded_sandbox_reads()
    ]
    assert not offenders, (
        "Read sandbox files with backend.util.sandbox_output.read_sandbox_file, "
        "run sandbox commands with run_sandbox_command, and create code "
        "interpreter sandboxes as OutputLimitedCodeSandbox:\n  "
        + "\n  ".join(offenders)
    )


# ---------------------------------------------------------------------------
# Rule: zip members, workbooks and Parquet files are read through the capped readers
# ---------------------------------------------------------------------------
#
# Motivation: backend/util/zip_member.py reads a zip member under a byte cap, the
# check_xlsx_* checks apply the .xlsx caps before pandas reads a workbook and
# before openpyxl opens one, and util/parquet_rows.py reads a Parquet file in a
# child process under its limits. A read that goes around them has no cap.

_ZIP_MEMBER_MODULE = "util/zip_member.py"
_READ_EXCEL_MODULES = frozenset(
    {"util/file_content_parser.py", "blocks/spreadsheet.py"}
)
_ZIP_READ_METHODS = frozenset({"read", "open", "extract", "extractall"})
_PARQUET_CHILD_MODULE = "util/parquet_rows.py"
_PARQUET_READS = frozenset({"read_parquet", "ParquetFile"})
# load_workbook reads a sheet that carries no <dimension> element through to its
# end, so its caps are owed before it opens one, not after.
_WORKBOOK_READS: dict[str, tuple[str, ...]] = {
    "read_excel": ("check_xlsx_unpacked_size", "check_xlsx_sheet_size"),
    "load_workbook": ("check_xlsx_sheet_xml",),
}
_FILE_READS = frozenset({*_WORKBOOK_READS, *_PARQUET_READS})


def test_zip_members_workbooks_and_parquet_files_are_read_through_the_capped_readers():
    offenders: list[str] = []
    for py in sorted(_iter_backend_py_files()):
        rel = py.relative_to(BACKEND_ROOT).as_posix()
        if py.name.endswith("_test.py"):
            continue
        try:
            tree = _parsed(py)
        except SyntaxError:
            continue
        for call, line in _uncapped_archive_reads(tree):
            if call in _WORKBOOK_READS and rel in _READ_EXCEL_MODULES:
                continue
            if call in _PARQUET_READS and rel == _PARQUET_CHILD_MODULE:
                continue
            if call.startswith("ZipFile.") and rel == _ZIP_MEMBER_MODULE:
                continue
            offenders.append(f"{rel}:{line} {call}")
        if rel in _READ_EXCEL_MODULES:
            offenders.extend(
                f"{rel}:{line} {what}" for line, what in _unchecked_workbook_reads(tree)
            )

    assert not offenders, (
        "Zip members are read through backend/util/zip_member.py, a workbook "
        "is checked with check_xlsx_unpacked_size and check_xlsx_sheet_size "
        "before pandas reads it and with check_xlsx_sheet_xml before openpyxl "
        "opens it, and a Parquet file is read in "
        "backend/util/parquet_rows.py's child process.\n\n"
        "Offenders:\n  " + "\n  ".join(offenders) + "\n\n"
        "Fix: read the member with zip_member.read_member / iter_member, or call "
        "the checks _WORKBOOK_READS names in the function that reads the workbook "
        "and add the module to _READ_EXCEL_MODULES, or read a Parquet file with "
        "parquet_rows.read_parquet_rows."
    )


@pytest.mark.parametrize(
    "source, expected",
    [
        ("await sandbox.files.read(p)", ["files.read without format='stream'"]),
        (
            "await s.files.read(p, format='bytes')",
            ["files.read without format='stream'"],
        ),
        ("await s.files.read(p, format='stream')", []),
        ("await sandbox.commands.run('ls')", ["commands.run"]),
        ("await run_sandbox_command(sandbox, 'ls')", []),
        (
            (
                "from e2b_code_interpreter import AsyncSandbox\n"
                "await create_sandbox(AsyncSandbox, owner)"
            ),
            ["create_sandbox with the code interpreter's AsyncSandbox"],
        ),
        (
            (
                "from e2b_code_interpreter import AsyncSandbox as S\n"
                "await connect_sandbox(S, sid, owner)"
            ),
            ["connect_sandbox with the code interpreter's AsyncSandbox"],
        ),
        (
            (
                "from e2b_code_interpreter import AsyncSandbox\n"
                "await create_sandbox(OutputLimitedCodeSandbox, owner)"
            ),
            [],
        ),
    ],
)
def test_sandbox_read_scan_reads_each_form(source: str, expected: list[str]):
    assert [what for _, what in _sandbox_reads_in(ast.parse(source))] == expected


def _unbounded_sandbox_reads() -> list[tuple[str, int, str]]:
    found = []
    for py in _iter_backend_py_files():
        rel = py.relative_to(BACKEND_ROOT).as_posix()
        if py.name.endswith("_test.py"):
            continue
        tree = _parsed(py)
        for lineno, what in _sandbox_reads_in(tree):
            if what == "commands.run" and rel in _SANDBOX_COMMAND_RUNNERS:
                continue
            found.append((rel, lineno, what))
    return found


def _sandbox_reads_in(tree: ast.Module) -> list[tuple[int, str]]:
    found = []
    # `run_code` is bounded only on OutputLimitedCodeSandbox.
    code_sandboxes = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and (node.module or "").split(".")[0] == "e2b_code_interpreter"
        for alias in node.names
        if alias.name == "AsyncSandbox"
    }
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("create_sandbox", "connect_sandbox")
            and node.args
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id in code_sandboxes
        ):
            found.append(
                (
                    node.lineno,
                    f"{node.func.id} with the code interpreter's AsyncSandbox",
                )
            )
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        owner = node.func.value
        if not (
            isinstance(owner, ast.Attribute) and owner.attr in ("files", "commands")
        ):
            continue
        if owner.attr == "files" and node.func.attr == "read":
            fmt = next((k.value for k in node.keywords if k.arg == "format"), None)
            if not (isinstance(fmt, ast.Constant) and fmt.value == "stream"):
                found.append((node.lineno, "files.read without format='stream'"))
        elif owner.attr == "commands" and node.func.attr == "run":
            found.append((node.lineno, "commands.run"))
    return found


@pytest.mark.parametrize(
    "source, expected",
    [
        ("with zipfile.ZipFile(f) as z:\n    z.read('a')", ["ZipFile.read"]),
        ("with ZipFile(f) as z:\n    z.open('a').read()", ["ZipFile.open"]),
        ("z = zipfile.ZipFile(f)\nz.extractall(d)", ["ZipFile.extractall"]),
        ("z: zipfile.ZipFile = zipfile.ZipFile(f)\nz.read('a')", ["ZipFile.read"]),
        ("z: ZipFile = ZipFile(f)\nz.extractall(d)", ["ZipFile.extractall"]),
        ("with zipfile.ZipFile(f) as archive:\n    archive.read('a')", ["ZipFile.read"]),
        ("with open_zip(f) as z:\n    z.read('a')", ["ZipFile.read"]),
        ("zipfile.ZipFile(f).read('a')", ["ZipFile.read"]),
        ("def f(z: zipfile.ZipFile):\n    z.read('a')", ["ZipFile.read"]),
        ("def f(z: 'zipfile.ZipFile'):\n    z.extract('a')", ["ZipFile.extract"]),
        ("with zipfile.ZipFile(b, 'w') as z:\n    z.open('a', 'w')", []),
        ("with zipfile.ZipFile(b, 'a') as z:\n    z.open('a', mode='w')", []),
        ("with zipfile.ZipFile(f) as z:\n    z.namelist()", []),
        ("with open(f) as z:\n    z.read()", []),
        ("pd.read_excel(f)", ["read_excel"]),
        ("from pandas import read_excel\nread_excel(f)", ["read_excel"]),
        ("from openpyxl import load_workbook\nload_workbook(f)", ["load_workbook"]),
        ("openpyxl.load_workbook(f, read_only=True)", ["load_workbook"]),
        ("pd.read_parquet(f)", ["read_parquet"]),
        ("pq.ParquetFile(f).metadata", ["ParquetFile"]),
        ("from pyarrow.parquet import ParquetFile\nParquetFile(f)", ["ParquetFile"]),
    ],
)  # fmt: skip
def test_archive_read_scan_reads_each_form(source: str, expected: list[str]):
    assert [call for call, _ in _uncapped_archive_reads(ast.parse(source))] == expected


@pytest.mark.parametrize(
    "source, expected",
    [
        ("def f(b):\n    check_xlsx_unpacked_size(b)\n    check_xlsx_sheet_size(b)\n    pd.read_excel(b)", []),
        ("def f(b):\n    check_xlsx_unpacked_size(b)\n    pd.read_excel(b)", ["read_excel without check_xlsx_sheet_size"]),
        ("def f(b):\n    pd.read_excel(b)", ["read_excel without check_xlsx_unpacked_size, check_xlsx_sheet_size"]),
        ("def f(b):\n    check_xlsx_unpacked_size(b)\n    check_xlsx_sheet_size(b)\n    def g():\n        pd.read_excel(b)", ["read_excel without check_xlsx_unpacked_size, check_xlsx_sheet_size"]),
        ("def f(b):\n    check_xlsx_sheet_xml(b)\n    load_workbook(b)", []),
        ("def f(b):\n    load_workbook(b)", ["load_workbook without check_xlsx_sheet_xml"]),
        ("def f(b):\n    check_xlsx_unpacked_size(b)\n    load_workbook(b)", ["load_workbook without check_xlsx_sheet_xml"]),
    ],
)  # fmt: skip
def test_the_workbook_scan_wants_each_read_s_checks_in_its_function(
    source: str, expected: list[str]
):
    assert [m for _, m in _unchecked_workbook_reads(ast.parse(source))] == expected


def _unchecked_workbook_reads(tree: ast.Module) -> list[tuple[int, str]]:
    """Workbook reads whose own function does not call the checks they owe."""
    found: list[tuple[int, str]] = []
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        calls = _own_call_names(func)
        for name, line in calls.items():
            missing = [c for c in _WORKBOOK_READS.get(name, ()) if c not in calls]
            if missing:
                found.append((line, f"{name} without {', '.join(missing)}"))
    return sorted(found)


def _own_call_names(func: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, int]:
    """Names this function calls, by line, leaving out nested functions."""
    names: dict[str, int] = {}
    stack: list[ast.AST] = list(func.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                names[node.func.attr] = node.lineno
            elif isinstance(node.func, ast.Name):
                names[node.func.id] = node.lineno
        stack.extend(ast.iter_child_nodes(node))
    return names


def _uncapped_archive_reads(tree: ast.Module) -> list[tuple[str, int]]:
    archives = _zip_file_names(tree)
    found: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        called = (
            func.attr
            if isinstance(func, ast.Attribute)
            else func.id if isinstance(func, ast.Name) else None
        )
        if called in _FILE_READS:
            found.append((called, node.lineno))
            continue
        if not isinstance(func, ast.Attribute) or func.attr not in _ZIP_READ_METHODS:
            continue
        receiver = func.value
        is_archive = (
            isinstance(receiver, ast.Name) and receiver.id in archives
        ) or _is_zip_file_call(receiver)
        if not is_archive:
            continue
        if func.attr == "open" and _opens_for_writing(node):
            continue
        found.append((f"ZipFile.{func.attr}", node.lineno))
    return sorted(found, key=lambda item: item[1])


def _zip_file_names(tree: ast.Module) -> set[str]:
    """Names bound to a ``ZipFile``: by ``with``, by assignment, or by an
    annotated parameter or assignment."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if _is_zip_file_call(item.context_expr) and isinstance(
                    item.optional_vars, ast.Name
                ):
                    names.add(item.optional_vars.id)
        elif isinstance(node, ast.Assign) and _is_zip_file_call(node.value):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif (
            isinstance(node, ast.AnnAssign)
            and node.value is not None
            and _is_zip_file_call(node.value)
            and isinstance(node.target, ast.Name)
        ):
            names.add(node.target.id)
        elif isinstance(node, ast.arg) and "ZipFile" in _annotation_names(
            node.annotation
        ):
            names.add(node.arg)
    return names


def _is_zip_file_call(node: ast.expr) -> bool:
    return isinstance(node, ast.Call) and _decorator_name(node.func) in {
        "ZipFile",
        "open_zip",
    }


def _opens_for_writing(call: ast.Call) -> bool:
    mode = _argument(call, 1, "mode")
    return isinstance(mode, ast.Constant) and mode.value in ("w", "a", "x")


# ---------------------------------------------------------------------------
# Rule: REST routes run blocks through direct block execution
# ---------------------------------------------------------------------------
#
# Motivation: routes hand the block to
# ``backend.executor.direct_block_execution``, which runs it in a process of its
# own, ended at its deadline, under a per-user and a per-server cap.

_API_PACKAGE = BACKEND_ROOT / "api"


def _iterates_block_execute(node: ast.AST) -> bool:
    if isinstance(node, ast.AsyncFor):
        target = node.iter
    elif isinstance(node, ast.comprehension) and node.is_async:
        target = node.iter
    else:
        return False
    return (
        isinstance(target, ast.Call)
        and isinstance(target.func, ast.Attribute)
        and target.func.attr == "execute"
    )


def test_api_routes_do_not_iterate_block_execute():
    offenders: list[str] = []
    for py in _API_PACKAGE.rglob("*.py"):
        if "__pycache__" in py.parts or py.name.endswith("_test.py"):
            continue
        tree = _parsed(py)
        offenders.extend(
            f"{py.relative_to(BACKEND_ROOT).as_posix()}:{node.lineno}"
            for node in ast.walk(tree)
            if _iterates_block_execute(node)
        )

    assert not offenders, (
        "API code must not iterate a block's execute() stream itself; pass the "
        "block to backend.executor.direct_block_execution.run_block_in_child.\n\n"
        "Offenders:\n  " + "\n  ".join(offenders)
    )


# ---------------------------------------------------------------------------
# Rule: only the executor runs a node's block or merges stats into it
# ---------------------------------------------------------------------------
#
# Motivation: ``Node.block`` is one instance shared by every node of a block, for
# reading what it declares; a run takes an instance of its own from ``new_block()``.

_BLOCK_RUN_METHODS = frozenset({"execute", "merge_stats"})

# Calls outside the executor that predate the rule: file -> how many it makes.
# Burn this down; do not add to it.
_BLOCK_RUN_CALL_SITES = {
    # A test double's own `self.block`, the instance it was handed, not a node's.
    "copilot/tools/block_run_billing_test.py": 2,
}


def test_only_the_executor_runs_a_nodes_block():
    calls = _block_run_calls()
    counts = collections.Counter(rel for rel, _ in calls)
    unlisted = sorted(
        f"backend/{rel}:{line}"
        for rel, line in calls
        if counts[rel] != _BLOCK_RUN_CALL_SITES.get(rel, 0)
    )
    stale = sorted(rel for rel in _BLOCK_RUN_CALL_SITES if rel not in counts)
    assert not unlisted and not stale, (
        "Only backend/executor/ calls execute() or merge_stats() on a `.block`: "
        "Node.block is shared by every node of the block, so a run uses "
        "Node.new_block(). Lower _BLOCK_RUN_CALL_SITES when a listed call goes."
        f"\nCalls outside the listed counts: {unlisted}\nListed but gone: {stale}"
    )


@pytest.mark.parametrize(
    "source, lines",
    [
        ("node.block.merge_stats(stats)", [1]),
        (
            "def run(node):\n"
            "    return (\n"
            "        node.block  # shared instance\n"
            "        .execute({})\n"
            "    )\n",
            [3],
        ),
        ("async for _ in block.execute({}):\n    pass", []),
    ],
)
def test_block_run_scan_reads_each_form(source: str, lines: list[int]):
    assert _may_call_a_block_attribute(source)
    assert _block_attribute_calls(ast.parse(source)) == lines


def _block_run_calls() -> list[tuple[str, int]]:
    return [
        (rel, line)
        for py in _iter_backend_py_files()
        if not (rel := py.relative_to(BACKEND_ROOT).as_posix()).startswith("executor/")
        and _may_call_a_block_attribute(_source(py))
        for line in _block_attribute_calls(_parsed(py))
    ]


def _may_call_a_block_attribute(source: str) -> bool:
    """A call the AST check matches spells both names, whatever lies between them."""
    return "block" in source and any(name in source for name in _BLOCK_RUN_METHODS)


def _block_attribute_calls(tree: ast.Module) -> list[int]:
    return [node.lineno for node in ast.walk(tree) if _calls_a_block_attribute(node)]


def _calls_a_block_attribute(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in _BLOCK_RUN_METHODS
        and isinstance(node.func.value, ast.Attribute)
        and node.func.value.attr == "block"
    )


# ---------------------------------------------------------------------------
# Rule: work billed after it starts reads the ledger decided when it started
# ---------------------------------------------------------------------------
#
# Outside ``backend/data/``, only the functions listed here read the org ledger:
# admission points that decide or gate it, charges that read that decision, and
# billing routes and reads outside any run.

_ORG_LEDGER_CALLS = frozenset(
    {
        "get_credit_model",
        "get_org_credits",
        "get_personal_org_owner",
        "spend_org_credits",
    }
)
_ADMITS = "decides the ledger when the work is admitted"
_PINNED = "org from the ledger decided at admission"
_GATES = "balance gate before the work is admitted"
_OUTSIDE_RUN = "billing route or balance read outside any run"
# A block run directly is charged in the request that admits it, before the
# block starts, from the one context the route builds there and runs it under.
_CHARGED_AT_ADMISSION = "charged at admission, from the context the run runs under"
_ORG_LEDGER_CALL_SITES: dict[str, tuple[int, str]] = {
    **{
        f"{module} {function} get_credit_model": (1, _OUTSIDE_RUN)
        for module, functions in {
            "api/external/v2/credits.py": (
                "get_balance",
                "get_transactions",
                "list_invoices",
            ),
            "api/features/billing/credits/routes.py": (
                "configure_user_auto_top_up",
                "fulfill_checkout",
                "get_credit_history",
                "get_refund_requests",
                "get_user_credits",
                "list_invoices",
                "refund_top_up",
                "request_top_up",
            ),
            "api/features/billing/subscriptions/routes.py": ("manage_payment_method",),
            "api/features/home/service.py": ("_get_credits",),
        }.items()
        for function in functions
    },
    "api/external/v2/library/helpers.py assert_can_pay get_credit_model": (1, _GATES),
    "api/external/v2/mcp_calls.py check_tool_limits get_credit_model": (1, _GATES),
    "api/features/graphs/routes.py execute_graph get_credit_model": (1, _GATES),
    "copilot/credit_billing.py _balance get_org_credits": (1, _PINNED),
    "copilot/credit_billing.py _debit spend_org_credits": (1, _PINNED),
    "copilot/credit_billing.py bill_to_credits get_personal_org_owner": (1, _ADMITS),
    # Otto's block run: its debit, settlement and refund, all on the wallet
    # execute_block decides once (`_bills_own_wallet`, `billed_org_id`).
    "copilot/tools/helpers.py _spend_on_run_wallet spend_org_credits": (1, _PINNED),
    "executor/billing.py charge_reconciled_usage get_personal_org_owner": (
        1,
        "picks the low-balance alert only, after the charge has landed",
    ),
    "executor/billing.py charge_reconciled_usage spend_org_credits": (1, _PINNED),
    "executor/billing.py charge_usage spend_org_credits": (2, _PINNED),
    "executor/billing.py redispatch_reconcile_baseline spend_org_credits": (
        1,
        _PINNED,
    ),
    "executor/manager.py _get_execution_credit_balance get_org_credits": (
        1,
        _PINNED,
    ),
    "executor/utils.py _bills_own_wallet get_personal_org_owner": (1, _ADMITS),
    "executor/utils.py charge_for_direct_block_execution spend_org_credits": (
        1,
        _CHARGED_AT_ADMISSION,
    ),
}


def test_org_ledger_is_read_only_where_it_is_decided():
    found = _org_ledger_call_sites()
    expected = {site: count for site, (count, _) in _ORG_LEDGER_CALL_SITES.items()}

    unlisted = sorted(f"{s} ({n})" for s, n in found.items() if s not in expected)
    changed = sorted(
        f"{s}: {expected[s]} listed, {found.get(s, 0)} found"
        for s in expected
        if found.get(s, 0) != expected[s]
    )
    assert not unlisted and not changed, (
        "The org ledger is read outside the functions that decide it once per "
        "run or turn. A charge must use the ledger its work was admitted on "
        "(executor: billing.billed_org_id; AutoPilot: CreditBilledTurn).\n\n"
        f"Unlisted: {unlisted}\nCounts changed: {changed}"
    )


def _org_ledger_call_sites() -> collections.Counter[str]:
    sites: collections.Counter[str] = collections.Counter()
    for py in _iter_backend_py_files():
        rel = py.relative_to(BACKEND_ROOT).as_posix()
        name = py.name
        if (
            rel.startswith("data/")
            or "test" in py.relative_to(BACKEND_ROOT).parts
            or name.endswith("_test.py")
            or name.startswith("test_")
            or name == "conftest.py"
        ):
            continue
        tree = _parsed(py)
        for function, call in _calls_by_function(tree):
            called = _decorator_name(call.func)
            if called in _ORG_LEDGER_CALLS:
                sites[f"{rel} {function} {called}"] += 1
    return sites


def _calls_by_function(tree: ast.Module):
    def walk(node: ast.AST, function: str):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield from walk(child, child.name)
                continue
            if isinstance(child, ast.Call):
                yield function, child
            yield from walk(child, function)

    yield from walk(tree, "<module>")


# ---------------------------------------------------------------------------
# Rule: no csv.Sniffer
# ---------------------------------------------------------------------------
#
# Motivation: csv.Sniffer guesses a dialect with regular expressions that,
# before CPython 3.13.15 (gh-109638, gh-98820), backtrack catastrophically on
# quote-heavy text, and the Python the backend image installs has neither fix.
# `re` holds the GIL while it matches, so a few KB of crafted CSV parsed for
# AutoPilot stopped the whole process, worker thread or not. Guess a delimiter
# by parsing the first rows with csv.reader instead
# (backend.util.csv_delimiter.guess_delimiter).


def test_no_csv_sniffer():
    offenders: list[str] = []
    for py in _iter_backend_py_files():
        rel = py.relative_to(BACKEND_ROOT)
        if _is_test_file(rel):
            continue
        tree = _parsed(py)
        offenders += [
            f"  backend/{rel.as_posix()}:{line}" for line in _csv_sniffer_uses(tree)
        ]
    assert not offenders, (
        "Don't use csv.Sniffer: its regular expressions can take hours on a few "
        "KB of crafted text while holding the GIL. Guess a delimiter by parsing "
        "the first rows with csv.reader (see backend.util.csv_delimiter):\n"
        + "\n".join(sorted(offenders))
    )


@pytest.mark.parametrize(
    "source, flagged",
    [
        ("import csv\ncsv.Sniffer().sniff(sample)", True),
        ("import csv as c\nc.Sniffer()", True),
        ("from csv import Sniffer\nSniffer().sniff(sample)", True),
        ("from csv import Sniffer as S\nS()", True),
        ("import csv\ncsv.reader(io.StringIO(text))", False),
        ("class Sniffer:\n    pass\n\n\nSniffer()", False),
    ],
)
def test_csv_sniffer_scan_reads_each_form(source: str, flagged: bool):
    assert bool(_csv_sniffer_uses(ast.parse(source))) is flagged


def _csv_sniffer_uses(tree: ast.Module) -> list[int]:
    """Lines that reach csv.Sniffer: an attribute of a name bound to the csv
    module, or an import of Sniffer from csv."""
    csv_names: set[str] = set()
    lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            csv_names.update(a.asname or a.name for a in node.names if a.name == "csv")
        elif isinstance(node, ast.ImportFrom) and node.module == "csv":
            lines += [node.lineno for a in node.names if a.name == "Sniffer"]
    lines += [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and node.attr == "Sniffer"
        and isinstance(node.value, ast.Name)
        and node.value.id in csv_names
    ]
    return sorted(lines)
