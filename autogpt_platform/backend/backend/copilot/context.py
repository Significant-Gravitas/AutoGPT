"""Shared execution context for copilot SDK tool handlers.

All context variables and their accessors live here so that
``tool_adapter``, ``file_ref``, and ``e2b_file_tools`` can import them
without creating circular dependencies.
"""

from __future__ import annotations

import asyncio
import ntpath
import os
import posixpath
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, TypeAlias

from typing_extensions import TypeIs

from backend.copilot.local_executor import LocalPCExecutorMarker
from backend.copilot.model import ChatSession, ChatSessionInfo
from backend.data.db_accessors import chat_db, workspace_db
from backend.data.tenancy import ResourceAccess
from backend.data.workspace_scope import WorkspaceAccessDeniedError, WorkspaceScope
from backend.util.workspace import WorkspaceManager

if TYPE_CHECKING:
    from e2b import AsyncSandbox

    from backend.copilot.permissions import CopilotPermissions
    from backend.copilot.tools.local_pc_shim import LocalPCShim
    from backend.copilot.tree import TurnEnvelope

    ExecutorSandbox: TypeAlias = AsyncSandbox | LocalPCShim
else:
    ExecutorSandbox = object


# Allowed base directory for the Read tool.  Public so service.py can use it
# for sweep operations without depending on a private implementation detail.
# Respects CLAUDE_CONFIG_DIR env var, consistent with transcript.py's
# projects_base() function.
_config_dir = os.environ.get("CLAUDE_CONFIG_DIR") or os.path.expanduser("~/.claude")
SDK_PROJECTS_DIR = os.path.realpath(os.path.join(_config_dir, "projects"))

# Linux's PATH_MAX: no host file has a longer path, so none needs resolving.
MAX_LOCAL_PATH_LENGTH = 4096

# Compiled UUID pattern for validating conversation directory names.
# Kept as a module-level constant so the security-relevant pattern is easy
# to audit in one place and avoids recompilation on every call.
_UUID_RE = re.compile(r"^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$", re.IGNORECASE)

# Encoded project-directory name for the current session (e.g.
# "-private-tmp-copilot-<uuid>").  Set by set_execution_context() so path
# validation can scope tool-results reads to the current session.
_current_project_dir: ContextVar[str] = ContextVar("_current_project_dir", default="")

_current_user_id: ContextVar[str | None] = ContextVar("current_user_id", default=None)
_current_turn_id: ContextVar[str | None] = ContextVar("current_turn_id", default=None)
_current_session: ContextVar[ChatSession | None] = ContextVar(
    "current_session", default=None
)
_current_sandbox: ContextVar[ExecutorSandbox | None] = ContextVar(
    "_current_sandbox", default=None
)
_current_sdk_cwd: ContextVar[str] = ContextVar("_current_sdk_cwd", default="")

# How many teammate consults one turn may spend. A consult is a single
# tool-less LLM call, so it cannot recurse — but nothing else stops a model
# re-asking the same question until the turn's round budget runs out, and a
# check re-run on unchanged work is a loop, not diligence.
MAX_CONSULTS_PER_TURN = 3

# How many teammates one turn may message. Sending does not block the turn,
# so without a cap a single turn can wake every session the user owns.
MAX_SESSION_MESSAGES_PER_TURN = 3

# Both counters live in one dict, mutated in place, like the tool-adapter's
# _consecutive_tool_failures: the SDK CLI runs each tool call in its own task,
# which copies the context, so an int re-``set()`` per call never reaches the
# next one and the budget counts nothing.
_turn_budget: ContextVar[dict[str, int] | None] = ContextVar(
    "_turn_budget", default=None
)


def reset_consult_budget() -> None:
    """Give the turn a fresh consult and message allowance. Called by both
    engines' setters."""
    _turn_budget.set({})


def take_session_message_slot() -> str | None:
    """Claim one outbound session message, or return the refusal to hand the
    model. Per turn, for the same reason the consult budget is."""
    used = _claim_slot("session_messages", MAX_SESSION_MESSAGES_PER_TURN)
    if used is None:
        return None
    return (
        f"You have already messaged {used} sessions this turn. Wait for a "
        "reply before sending more — a message costs the receiver a turn."
    )


def take_consult_slot() -> str | None:
    """Claim one consult, or return the refusal to hand the model.

    Counting here rather than in the tool keeps the budget per *turn*: the
    budget is created once per turn by ``set_execution_context`` and shared by
    every tool call inside it.
    """
    used = _claim_slot("consults", MAX_CONSULTS_PER_TURN)
    if used is None:
        return None
    return (
        f"You have already asked teammates to check work "
        f"{used} times this turn. Act on the verdicts you have — "
        "re-asking about work that has not changed is a loop, not a "
        "second opinion."
    )


def _claim_slot(key: str, limit: int) -> int | None:
    """Take one slot: None when it was granted, the spent count when it was
    not. Nothing awaits between the read and the write, so the claim is atomic
    against the parallel tool dispatch the SDK CLI does."""
    budget = _turn_budget.get()
    if budget is None:
        budget = {}
        _turn_budget.set(budget)
    used = budget.get(key, 0)
    if used >= limit:
        return used
    budget[key] = used + 1
    return None


# Current execution's capability filter.  None means "no restrictions".
# Set by set_execution_context(); read by run_block and service.py.
_current_permissions: "ContextVar[CopilotPermissions | None]" = ContextVar(
    "_current_permissions", default=None
)

# The running turn's tree envelope. Spawn tools derive a child's envelope
# from this — never from a session row — so a child can only ever narrow it.
_current_envelope: "ContextVar[TurnEnvelope | None]" = ContextVar(
    "_current_envelope", default=None
)
# Short tool names this turn hid from the model (permission-denied, group-
# disabled, kickoff-narrowed).  ``run_capability`` refuses to reach them, so
# hiding stays an enforcement boundary once tools are reachable by id.
_current_hidden_tools: ContextVar[frozenset[str]] = ContextVar(
    "_current_hidden_tools", default=frozenset()
)
# Set while an approved held call replays with the arguments it was stored with;
# see ``replaying_bound_args``. Never from the model's arguments.
_replaying_bound_args: ContextVar[bool] = ContextVar(
    "_replaying_bound_args", default=False
)


@contextmanager
def replaying_bound_args(bound: bool) -> Iterator[None]:
    """Replay a held call whose arguments were already resolved when it was
    held, so the tool runs them as approved instead of resolving them again."""
    token = _replaying_bound_args.set(bound)
    try:
        yield
    finally:
        _replaying_bound_args.reset(token)


def args_already_bound() -> bool:
    return _replaying_bound_args.get()


# Whether anyone is watching the running turn; see ``set_turn_unattended``.
_current_turn_unattended: ContextVar[bool] = ContextVar(
    "_current_turn_unattended", default=False
)


def encode_cwd_for_cli(cwd: str) -> str:
    """Encode a working directory path the same way the Claude CLI does.

    The Claude CLI encodes the absolute cwd as a directory name by replacing
    every non-alphanumeric character with ``-``.  For example
    ``/tmp/copilot-abc`` becomes ``-tmp-copilot-abc``.
    """
    return re.sub(r"[^a-zA-Z0-9]", "-", os.path.realpath(cwd))


# Keep the private alias for internal callers (backwards compat).
_encode_cwd_for_cli = encode_cwd_for_cli


def set_execution_context(
    user_id: str | None,
    session: ChatSession | None,
    sandbox: ExecutorSandbox | None = None,
    sdk_cwd: str | None = None,
    permissions: "CopilotPermissions | None" = None,
    envelope: "TurnEnvelope | None" = None,
    hidden_tools: frozenset[str] = frozenset(),
) -> None:
    """Set per-turn context variables used by file-resolution tool handlers."""
    _current_user_id.set(user_id)
    _current_session.set(session)
    _current_sandbox.set(sandbox)
    _current_sdk_cwd.set(sdk_cwd or "")
    _current_project_dir.set(_encode_cwd_for_cli(sdk_cwd) if sdk_cwd else "")
    _current_permissions.set(permissions)
    _current_envelope.set(envelope)
    _current_hidden_tools.set(hidden_tools)
    reset_consult_budget()


def get_execution_context() -> tuple[str | None, ChatSession | None]:
    """Return the current (user_id, session) pair for the active request."""
    return _current_user_id.get(), _current_session.get()


def set_current_turn_id(turn_id: str | None) -> None:
    """Record the executor turn ID, independently of any shared analytics trace."""
    _current_turn_id.set(turn_id)


def get_current_turn_id() -> str | None:
    return _current_turn_id.get()


def get_current_permissions() -> "CopilotPermissions | None":
    """Return the capability filter for the current execution, or None if unrestricted."""
    return _current_permissions.get()


def get_current_envelope() -> "TurnEnvelope | None":
    """The running turn's tree envelope; None outside an executor turn."""
    return _current_envelope.get()


def set_current_envelope(envelope: "TurnEnvelope") -> None:
    """Replace it with a narrower one, for the call that asks and what it starts."""
    _current_envelope.set(envelope)


def get_current_hidden_tools() -> frozenset[str]:
    """Short tool names hidden from the model this turn."""
    return _current_hidden_tools.get()


def set_turn_unattended(session: ChatSession, *, scheduled: bool) -> None:
    """Record whether anyone is watching the running turn. The executor sets
    it for every turn, so a value never carries over to the next one.

    Nobody is when the scheduler fired the turn, even into the user's own
    chat, or when an automation opened the chat: a scheduled run's own chat, a
    sub-session, a graph's AutoPilot block. A legacy chat without an origin
    counts as watched.
    """
    _current_turn_unattended.set(scheduled or session.metadata.origin == "automation")


def is_unattended_turn() -> bool:
    """Whether nobody can answer a question this turn puts to the user."""
    return _current_turn_unattended.get()


def get_current_sandbox() -> ExecutorSandbox | None:
    """Return the E2B sandbox for the current session, or None if not active."""
    return _current_sandbox.get()


@contextmanager
def turn_sandbox(sandbox: "AsyncSandbox | None") -> Iterator[None]:
    """Use *sandbox* as the turn's sandbox inside the block, for work that
    writes to the model's working directory before the turn sets its
    execution context."""
    token = _current_sandbox.set(sandbox)
    try:
        yield
    finally:
        _current_sandbox.reset(token)


def get_sdk_cwd() -> str:
    """Return the SDK working directory for the current session (empty string if unset)."""
    return _current_sdk_cwd.get()


E2B_WORKDIR = "/home/user"
# The PATH a bash_exec command starts with. The box's login files can add to it.
E2B_PATH = "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
E2B_ALLOWED_DIRS: tuple[str, ...] = (E2B_WORKDIR, "/tmp")
E2B_ALLOWED_DIRS_STR: str = " or ".join(E2B_ALLOWED_DIRS)


def is_local_pc_executor(sandbox: object | None) -> TypeIs[LocalPCShim]:
    """Narrow an executor union to the Local PC adapter."""
    return isinstance(sandbox, LocalPCExecutorMarker)


def get_workdir(sandbox: ExecutorSandbox | None) -> str:
    """Return the active executor's working directory.

    LocalPCShim advertises its `allowed_root` in HELLO; E2B uses the fixed
    `/home/user`. Falls back to `E2B_WORKDIR` when no sandbox is set so
    legacy callsites keep their prior behavior.
    """
    if is_local_pc_executor(sandbox) and sandbox.allowed_root:
        return sandbox.allowed_root
    return E2B_WORKDIR


def get_allowed_dirs(sandbox: ExecutorSandbox | None) -> tuple[str, ...]:
    """Return the active executor's allowed directories.

    E2B exposes both `/home/user` and `/tmp`. LocalPCShim exposes only
    the advertised `allowed_root` — no implicit `/tmp` access for the local
    machine.
    """
    if is_local_pc_executor(sandbox) and sandbox.allowed_root:
        # The chat's other folders are allowed too; each one's own session on
        # the computer still jails its paths to that folder alone.
        return (
            sandbox.allowed_root,
            *(
                folder.allowed_root
                for folder in sandbox.folder_shims.values()
                if folder.allowed_root
            ),
        )
    return E2B_ALLOWED_DIRS


def is_within_allowed_dirs(path: str) -> bool:
    """Return True if *path* is within one of the allowed sandbox directories."""
    for allowed in E2B_ALLOWED_DIRS:
        if path == allowed or path.startswith(allowed + "/"):
            return True
    return False


def is_sdk_tool_path(path: str) -> bool:
    """Return True if *path* is an SDK-internal tool-results or tool-outputs path.

    These paths exist on the host filesystem (not in the E2B sandbox) and are
    created by the Claude Agent SDK itself.  In E2B mode, only these paths should
    be read from the host; all other paths should be read from the sandbox.

    This is a strict subset of ``is_allowed_local_path`` — it intentionally
    excludes ``sdk_cwd`` paths because those are the agent's working directory,
    which in E2B mode is the sandbox, not the host.
    """
    if not path or len(path) > MAX_LOCAL_PATH_LENGTH:
        return False

    if path.startswith("~"):
        resolved = os.path.realpath(os.path.expanduser(path))
    elif not os.path.isabs(path):
        # Relative paths cannot resolve to an absolute SDK-internal path
        return False
    else:
        resolved = os.path.realpath(path)

    encoded = _current_project_dir.get("")
    if not encoded:
        return False

    project_dir = os.path.realpath(os.path.join(SDK_PROJECTS_DIR, encoded))
    if not project_dir.startswith(SDK_PROJECTS_DIR + os.sep):
        return False
    if not resolved.startswith(project_dir + os.sep):
        return False

    relative = resolved[len(project_dir) + 1 :]
    parts = relative.split(os.sep)
    return (
        len(parts) >= 3
        and _UUID_RE.match(parts[0]) is not None
        and parts[1] in ("tool-results", "tool-outputs")
    )


def resolve_executor_path(path: str, sandbox: ExecutorSandbox | None) -> str:
    """Normalise *path* against the active executor's workdir + allowed dirs.

    For LocalPCShim: resolves relative paths against `shim.allowed_root`, the
    chat's first folder, and validates against the root of every folder the
    chat has (`get_allowed_dirs`). Note this is the platform-side
    lexical check only — the shim itself enforces the real path jail per
    autogpt-local-executor/docs/CROSS_PLATFORM.md (realpath + case-fold per FS
    + reserved-name + ADS
    rejection). Platform-side validation here is best-effort and catches
    obvious-bad inputs before a wire roundtrip.

    For E2B: equivalent to :func:`resolve_sandbox_path`.

    Raises :class:`ValueError` on a lexical jail-escape.
    """
    workdir = get_workdir(sandbox)
    allowed = get_allowed_dirs(sandbox)
    windows = is_local_pc_executor(sandbox) and sandbox.platform.lower() == "windows"
    macos = is_local_pc_executor(sandbox) and sandbox.platform.lower() in (
        "darwin",
        "macos",
    )
    path_module = ntpath if windows else posixpath
    candidate = path if path_module.isabs(path) else path_module.join(workdir, path)
    normalized = path_module.normpath(candidate)
    for root in allowed:
        normalized_root = path_module.normpath(root)
        try:
            common = path_module.commonpath((normalized_root, normalized))
        except ValueError:
            continue
        if windows:
            if ntpath.normcase(common) == ntpath.normcase(normalized_root):
                return normalized
        elif common == normalized_root:
            return normalized
    # A case-insensitive macOS volume can name the same folder with a
    # different case. Accept that alias for the unique deepest matching
    # root. Two roots of that depth that differ only by case stay distinct.
    # Linux stays case-sensitive.
    if macos:
        folded = normalized.casefold()
        matches: list[tuple[int, str]] = []
        for root in allowed:
            folded_root = path_module.normpath(root).casefold()
            if folded == folded_root or folded.startswith(
                folded_root.rstrip("/") + "/"
            ):
                matches.append((len(folded_root), root))
        if matches:
            deepest = max(length for length, _root in matches)
            winners = [root for length, root in matches if length == deepest]
            # One deepest root is the folder that holds the path. Two roots
            # of that depth that differ only by case stay distinct.
            if len(winners) == 1:
                return normalized
    raise ValueError(
        f"Path must be within {' or '.join(allowed)}: {path_module.basename(path)}"
    )


# Anchored matches for host-side SDK tool-result paths. Used by
# wrong-tool detectors (bash_exec, read_workspace_file) to redirect the
# model to ``read_tool_result`` / ``@@agptfile:`` rather than letting it
# bounce off ``Permission denied`` repeatedly.
#
# Two shapes are matched:
#   (1) anything under the SDK projects dir — files, folders and globs
#       alike (``cd …/tool-results/``,
#       ``ls /root/.claude/projects/*/*/tool-results/``). The sandbox has
#       no such folder, so any reference to it ends in ``Permission denied``.
#       The path must start a shell token and be the configured
#       ``SDK_PROJECTS_DIR`` or a home-level ``.claude/projects`` (``~``,
#       ``$HOME``, ``/root``, ``/home/<name>``, or relative), so a repo
#       folder like ``/home/user/my-repo/.claude/projects`` still runs.
#   (2) model shorthand:    tool-(results|outputs)/<toolu|mcp>_<id>.json
#
# The shorthand branch requires the SDK's actual ID prefix so a user
# repo that happens to use a ``tool-outputs/`` directory name does NOT
# trigger a false redirect on legitimate paths like
# ``my-pipeline/tool-outputs/data.json``.
_SDK_TOOL_RESULT_RE = re.compile(
    r"(?:^|(?<=[\s'\"=(`;&|<>]))"
    rf"(?:{re.escape(SDK_PROJECTS_DIR)}"
    r"|(?:(?:~|\$HOME|\$\{HOME\}|/root|/home/[^/\s'\"]+)/|/)?\.claude/projects)"
    r"(?![\w.-])"
    r"|(?:^|[/\s'\"])tool-(?:results|outputs)/(?:toolu|mcp)_[\w-]+\.json",
    re.IGNORECASE,
)


# The bash_exec command as the model wrote it with its ``@@agptfile:`` refs
# cut out, set by the SDK tool adapter before it expands them. The redirect
# check reads this, so neither a ref to an SDK tool result (the route the
# redirect itself suggests) nor a ``.claude/projects`` path that is only text
# inside an inlined file blocks the command. Left unset when the command is
# nothing but refs: then the expanded file is the script that runs, so the
# check reads that.
_bash_command_as_written: ContextVar[str | None] = ContextVar(
    "_bash_command_as_written", default=None
)


@contextmanager
def bash_command_as_written(command: str | None) -> Iterator[None]:
    token = _bash_command_as_written.set(command)
    try:
        yield
    finally:
        _bash_command_as_written.reset(token)


def get_bash_command_as_written() -> str | None:
    return _bash_command_as_written.get()


def looks_like_sdk_tool_result_path(text: str) -> bool:
    """Return True if *text* references a host-side SDK tool-result path.

    Anchored regex match — avoids false positives on user paths that
    happen to contain a ``tool-outputs/`` directory by requiring either
    a ``.claude/projects`` path (file, folder or glob) or the SDK's
    ``(toolu|mcp)_<id>.json`` filename pattern.
    """
    if not text:
        return False
    return _SDK_TOOL_RESULT_RE.search(text) is not None


# Shell separators used by ``_extract_offending_segment`` to bound the
# path-like token that triggered the redirect. Quotes are included so a
# quoted SDK path inside a command (e.g. ``cat "/root/.claude/..."``)
# extracts the path without the surrounding quotes.
_SHELL_TOKEN_DELIMS = frozenset(" |;&<>'\"\n\t`()")


def _extract_offending_segment(text: str) -> str:
    """Return the path-shaped token in *text* that tripped a redirect hint.

    Uses the regex match position as the anchor (so false positives like
    ``my-pipeline/tool-outputs/data.json`` never reach this path) and
    walks outward to shell-token delimiters to capture the full
    surrounding path (handles ``--file=/path/...`` and quoted paths).
    Falls back to the first whitespace-separated token so callers that
    pass an isolated path (e.g. ``read_workspace_file``) still echo
    cleanly.
    """
    match = _SDK_TOOL_RESULT_RE.search(text)
    if match:
        # Walk outward from the matched span to shell-token boundaries
        # so we capture the full path token, not just the regex hit
        # (which excludes the leading slash on the absolute branch).
        end = match.end()
        while end < len(text) and text[end] not in _SHELL_TOKEN_DELIMS:
            end += 1
        start = match.start()
        # Skip any leading delimiter the regex consumed (e.g. the space
        # before "/root/.claude/...").
        while start < end and text[start] in _SHELL_TOKEN_DELIMS:
            start += 1
        while start > 0 and text[start - 1] not in _SHELL_TOKEN_DELIMS:
            start -= 1
        return text[start:end]
    stripped = text.strip()
    return stripped.split()[0] if stripped else ""


def sdk_tool_result_redirect_hint(path_or_command: str) -> str:
    """User-facing redirect message for wrong-tool access to SDK tool-results.

    Names the two right ways to get at the bytes so the model doesn't
    burn another turn retrying with yet another wrong tool, and quotes
    the *actual* matched SDK path (not just ``bash``/``cat``) so the
    model knows which fragment of its command tripped the redirect.
    """
    fragment = _extract_offending_segment(path_or_command) if path_or_command else ""
    return (
        "This path lives in the Claude Agent SDK's host-side "
        "tool-results directory, which is not mounted into the bash "
        "sandbox / workspace storage. Use one of:\n"
        "  - `read_tool_result(file_path=...)` for direct reads "
        "(supports offset/limit; auto-unwraps the MCP envelope).\n"
        "  - `@@agptfile:<absolute-path>[<start>-<end>]` inside another "
        "tool's argument to inline a slice of the file's content "
        '(e.g. `bash_exec(command="echo @@agptfile:/root/.claude/'
        'projects/.../result.json[1-200] | jq .field")`).\n'
        f"Offending fragment: {fragment!r}"
    )


def resolve_sandbox_path(path: str) -> str:
    """Normalise *path* to an absolute sandbox path under an allowed directory.

    Allowed directories: ``/home/user`` and ``/tmp``.
    Relative paths are resolved against ``/home/user``.

    Raises :class:`ValueError` if the resolved path escapes the sandbox.
    """
    candidate = path if os.path.isabs(path) else os.path.join(E2B_WORKDIR, path)
    normalized = os.path.normpath(candidate)
    if not is_within_allowed_dirs(normalized):
        raise ValueError(
            f"Path must be within {E2B_ALLOWED_DIRS_STR}: {os.path.basename(path)}"
        )
    return normalized


async def current_workspace_scope(
    user_id: str, session_id: str
) -> WorkspaceScope | None:
    """Resolve the file grants for the turn currently executing.

    The scope derives from the server-resolved session the executor placed
    in the execution context — never from a session or expert ID a tool
    argument names. Personal Otto turns are unrestricted: the account
    owner is acting. Without an executing session nobody can be attributed,
    so access fails closed to ``session_id`` alone.
    """
    _, session = get_execution_context()
    if session is None:
        return WorkspaceScope(session_ids=[session_id])
    if session.user_id != user_id:
        raise WorkspaceAccessDeniedError(
            "Workspace access denied: the executing session belongs to another user."
        )
    if session.expert_id is None:
        return None
    scope = await workspace_db().resolve_expert_workspace_scope(
        user_id, session.expert_id
    )
    return scope.with_session(session.session_id)


async def get_workspace_manager(
    user_id: str,
    session_id: str,
    *,
    access: ResourceAccess = "execute",
) -> WorkspaceManager:
    """Create a session-scoped :class:`WorkspaceManager`.

    Placed here (rather than in ``tools/workspace_files``) so that modules
    like ``sdk/file_ref`` can import it without triggering the heavy
    ``tools/__init__`` import chain. Expert turns get a manager confined to
    the expert's resolved scope (see :func:`current_workspace_scope`). An MCP
    call gets one at the workspace root instead (see :func:`_folder_session`).
    """
    workspace, scope, session = await asyncio.gather(
        workspace_db().get_or_create_workspace(user_id),
        current_workspace_scope(user_id, session_id),
        _chat_session(session_id),
    )
    if session is None or session.user_id != user_id:
        raise ValueError("Chat session not found")
    return WorkspaceManager(
        user_id,
        workspace.id,
        _folder_session(session_id),
        organization_id=session.organization_id,
        team_id=session.team_id,
        access=access,
        scope=scope,
    )


async def _chat_session(session_id: str) -> ChatSessionInfo | None:
    """The chat *session_id* names: an MCP call's own executing session, else
    its stored row. An MCP call runs in a session made for that call alone,
    which is never stored, so only the executing session can answer for it."""
    _, executing = get_execution_context()
    if (
        executing is not None
        and executing.external_caller
        and executing.session_id == session_id
    ):
        return executing
    return await chat_db().get_chat_session_metadata(session_id)


def _folder_session(session_id: str) -> str | None:
    """The session whose folder paths resolve under, or ``None`` for the
    workspace root.

    An MCP call runs in a session made for that call alone, so in its folder
    a file saved by one call is gone by the next. It works from the root
    instead, as the v2 files API does, where its files keep their names. A
    caller that names another session on purpose keeps that session's folder.
    """
    _, session = get_execution_context()
    if (
        session is not None
        and session.external_caller
        and session_id == session.session_id
    ):
        return None
    return session_id


def is_allowed_local_path(path: str, sdk_cwd: str | None = None) -> bool:
    """Return True if *path* is within an allowed host-filesystem location."""
    return resolve_allowed_local_path(path, sdk_cwd) is not None


def resolve_allowed_local_path(path: str, sdk_cwd: str | None = None) -> str | None:
    """The real path of *path* if it is within an allowed host-filesystem
    location, else ``None``.  Open it with ``host_fs.open_no_follow``.

    Allowed:
    - Files under *sdk_cwd* (``/tmp/copilot-<session>/``)
    - Files under ``~/.claude/projects/<encoded-cwd>/<uuid>/tool-results/...``
      or ``tool-outputs/...``.
      The SDK nests tool-results under a conversation UUID directory;
      the UUID segment is validated with ``_UUID_RE``.
    """
    if not path or len(path) > MAX_LOCAL_PATH_LENGTH:
        return None

    if path.startswith("~"):
        resolved = os.path.realpath(os.path.expanduser(path))
    elif not os.path.isabs(path) and sdk_cwd:
        resolved = os.path.realpath(os.path.join(sdk_cwd, path))
    else:
        resolved = os.path.realpath(path)

    if sdk_cwd:
        norm_cwd = os.path.realpath(sdk_cwd)
        if resolved == norm_cwd or resolved.startswith(norm_cwd + os.sep):
            return resolved

    encoded = _current_project_dir.get("")
    if encoded:
        project_dir = os.path.realpath(os.path.join(SDK_PROJECTS_DIR, encoded))
        # Defence-in-depth: ensure project_dir didn't escape the base.
        if not project_dir.startswith(SDK_PROJECTS_DIR + os.sep):
            return None
        # Only allow: <encoded-cwd>/<uuid>/<tool-dir>/<file>
        # The SDK always creates a conversation UUID directory between
        # the project dir and the tool directory.
        # Accept both "tool-results" (SDK's persisted outputs) and
        # "tool-outputs" (the model sometimes confuses workspace paths
        # with filesystem paths and generates this variant).
        if resolved.startswith(project_dir + os.sep):
            relative = resolved[len(project_dir) + 1 :]
            parts = relative.split(os.sep)
            # Require exactly: [<uuid>, "tool-results"|"tool-outputs", <file>, ...]
            if (
                len(parts) >= 3
                and _UUID_RE.match(parts[0])
                and parts[1] in ("tool-results", "tool-outputs")
            ):
                return resolved

    return None
