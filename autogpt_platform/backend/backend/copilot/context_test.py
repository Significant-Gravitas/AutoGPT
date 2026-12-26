"""Tests for context.py — execution context variables and path helpers."""

from __future__ import annotations

import contextvars
import os
import tempfile
from unittest.mock import MagicMock

import pytest

from backend.copilot.context import (
    SDK_PROJECTS_DIR,
    _current_project_dir,
    get_current_permissions,
    get_current_sandbox,
    get_execution_context,
    get_sdk_cwd,
    get_tool_args_as_written,
    is_allowed_local_path,
    is_sdk_tool_path,
    is_unattended_turn,
    looks_like_sdk_tool_result_path,
    resolve_sandbox_path,
    sdk_tool_result_redirect_hint,
    set_execution_context,
    set_turn_unattended,
    tool_args_as_written,
)
from backend.copilot.model import ChatSessionMetadata
from backend.copilot.permissions import CopilotPermissions


@pytest.fixture(autouse=True)
def no_execution_context_left_behind():
    # A sync test sets it in pytest's own context, which every later test copies.
    yield
    set_execution_context(None, None)


def _make_session() -> MagicMock:
    s = MagicMock()
    s.session_id = "test-session"
    return s


# ---------------------------------------------------------------------------
# Context variable getters
# ---------------------------------------------------------------------------


def test_get_execution_context_defaults():
    """get_execution_context returns (None, session) when user_id is not set."""
    set_execution_context(None, _make_session())
    user_id, session = get_execution_context()
    assert user_id is None
    assert session is not None


def test_set_and_get_execution_context():
    """set_execution_context stores user_id and session."""
    mock_session = _make_session()
    set_execution_context("user-abc", mock_session)
    user_id, session = get_execution_context()
    assert user_id == "user-abc"
    assert session is mock_session


def test_get_current_sandbox_none_by_default():
    """get_current_sandbox returns None when no sandbox is set."""
    set_execution_context("u1", _make_session(), sandbox=None)
    assert get_current_sandbox() is None


def test_get_current_sandbox_returns_set_value():
    """get_current_sandbox returns the sandbox set via set_execution_context."""
    mock_sandbox = MagicMock()
    set_execution_context("u1", _make_session(), sandbox=mock_sandbox)
    assert get_current_sandbox() is mock_sandbox


def test_set_and_get_current_permissions():
    """set_execution_context stores permissions; get_current_permissions returns it."""
    perms = CopilotPermissions(tools=["run_block"], tools_exclude=False)
    set_execution_context("u1", _make_session(), permissions=perms)
    assert get_current_permissions() is perms


def test_get_current_permissions_defaults_to_none():
    """get_current_permissions returns None when no permissions have been set."""
    set_execution_context("u1", _make_session())
    assert get_current_permissions() is None


def test_get_sdk_cwd_empty_when_not_set():
    """get_sdk_cwd returns empty string when sdk_cwd is not set."""
    set_execution_context("u1", _make_session(), sdk_cwd=None)
    assert get_sdk_cwd() == ""


def test_get_sdk_cwd_returns_set_value():
    """get_sdk_cwd returns the value set via set_execution_context."""
    set_execution_context("u1", _make_session(), sdk_cwd="/tmp/copilot-test")
    assert get_sdk_cwd() == "/tmp/copilot-test"


# ---------------------------------------------------------------------------
# is_allowed_local_path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "relative,expected",
    [
        ("test-encoded-dir/a1b2c3d4-e5f6-7890-abcd-ef1234567890/tool-results/o", True),
        ("test-encoded-dir/a1b2c3d4-e5f6-7890-abcd-ef1234567890/tool-outputs/o", True),
        ("other-session/a1b2c3d4-e5f6-7890-abcd-ef1234567890/tool-results/o", False),
        ("test-encoded-dir/settings.json", False),
    ],
)
def test_is_sdk_tool_path_only_allows_current_session_results(relative, expected):
    token = _current_project_dir.set("test-encoded-dir")
    try:
        assert is_sdk_tool_path(os.path.join(SDK_PROJECTS_DIR, relative)) is expected
    finally:
        _current_project_dir.reset(token)


def test_is_allowed_local_path_empty():
    assert not is_allowed_local_path("")


@pytest.mark.parametrize(
    "path", ["a/" * 2_100, "/" + "a/" * 2_100], ids=["relative", "absolute"]
)
def test_path_longer_than_any_host_path_is_refused_unresolved(path, mocker):
    realpath = mocker.patch("backend.copilot.context.os.path.realpath")
    token = _current_project_dir.set("test-encoded-dir")
    try:
        assert not is_allowed_local_path(path, "/tmp/copilot-session")
        assert not is_sdk_tool_path(path)
    finally:
        _current_project_dir.reset(token)

    realpath.assert_not_called()


def test_is_allowed_local_path_inside_sdk_cwd():
    with tempfile.TemporaryDirectory() as cwd:
        path = os.path.join(cwd, "file.txt")
        assert is_allowed_local_path(path, cwd)


def test_is_allowed_local_path_sdk_cwd_itself():
    with tempfile.TemporaryDirectory() as cwd:
        assert is_allowed_local_path(cwd, cwd)


def test_is_allowed_local_path_outside_sdk_cwd():
    with tempfile.TemporaryDirectory() as cwd:
        assert not is_allowed_local_path("/etc/passwd", cwd)


def test_is_allowed_local_path_no_sdk_cwd_no_project_dir():
    """Without sdk_cwd or project_dir, all paths are rejected."""
    _current_project_dir.set("")
    assert not is_allowed_local_path("/tmp/some-file.txt", sdk_cwd=None)


def test_is_allowed_local_path_tool_results_with_uuid():
    """Files under <encoded-cwd>/<uuid>/tool-results/ are allowed."""
    encoded = "test-encoded-dir"
    conv_uuid = "a1b2c3d4-e5f6-7890-abcd-ef1234567890"
    path = os.path.join(
        SDK_PROJECTS_DIR, encoded, conv_uuid, "tool-results", "output.txt"
    )

    _current_project_dir.set(encoded)
    try:
        assert is_allowed_local_path(path, sdk_cwd=None)
    finally:
        _current_project_dir.set("")


def test_is_allowed_local_path_tool_outputs_with_uuid():
    """Files under <encoded-cwd>/<uuid>/tool-outputs/ are also allowed."""
    encoded = "test-encoded-dir"
    conv_uuid = "a1b2c3d4-e5f6-7890-abcd-ef1234567890"
    path = os.path.join(
        SDK_PROJECTS_DIR, encoded, conv_uuid, "tool-outputs", "output.json"
    )

    _current_project_dir.set(encoded)
    try:
        assert is_allowed_local_path(path, sdk_cwd=None)
    finally:
        _current_project_dir.set("")


def test_is_allowed_local_path_tool_results_without_uuid_rejected():
    """Direct <encoded-cwd>/tool-results/ (no UUID) is rejected."""
    encoded = "test-encoded-dir"
    path = os.path.join(SDK_PROJECTS_DIR, encoded, "tool-results", "output.txt")

    _current_project_dir.set(encoded)
    try:
        assert not is_allowed_local_path(path, sdk_cwd=None)
    finally:
        _current_project_dir.set("")


def test_is_allowed_local_path_sibling_of_tool_results_is_rejected():
    """A path adjacent to tool-results/ but not inside it is rejected."""
    encoded = "test-encoded-dir"
    sibling_path = os.path.join(SDK_PROJECTS_DIR, encoded, "other-dir", "file.txt")

    _current_project_dir.set(encoded)
    try:
        assert not is_allowed_local_path(sibling_path, sdk_cwd=None)
    finally:
        _current_project_dir.set("")


def test_is_allowed_local_path_valid_uuid_wrong_segment_name_rejected():
    """A valid UUID dir but non-'tool-results'/'tool-outputs' second segment is rejected."""
    encoded = "test-encoded-dir"
    uuid_str = "12345678-1234-5678-9abc-def012345678"
    path = os.path.join(
        SDK_PROJECTS_DIR, encoded, uuid_str, "not-tool-results", "output.txt"
    )

    _current_project_dir.set(encoded)
    try:
        assert not is_allowed_local_path(path, sdk_cwd=None)
    finally:
        _current_project_dir.set("")


# ---------------------------------------------------------------------------
# resolve_sandbox_path
# ---------------------------------------------------------------------------


def test_resolve_sandbox_path_absolute_valid():
    assert (
        resolve_sandbox_path("/home/user/project/main.py")
        == "/home/user/project/main.py"
    )


def test_resolve_sandbox_path_relative():
    assert resolve_sandbox_path("project/main.py") == "/home/user/project/main.py"


def test_resolve_sandbox_path_workdir_itself():
    assert resolve_sandbox_path("/home/user") == "/home/user"


def test_resolve_sandbox_path_normalizes_dots():
    assert resolve_sandbox_path("/home/user/a/../b") == "/home/user/b"


def test_resolve_sandbox_path_escape_raises():
    with pytest.raises(ValueError, match="must be within"):
        resolve_sandbox_path("/home/user/../../etc/passwd")


def test_resolve_sandbox_path_absolute_outside_raises():
    with pytest.raises(ValueError):
        resolve_sandbox_path("/etc/passwd")


def test_resolve_sandbox_path_tmp_allowed():
    assert resolve_sandbox_path("/tmp/data.txt") == "/tmp/data.txt"


def test_resolve_sandbox_path_tmp_nested():
    assert resolve_sandbox_path("/tmp/a/b/c.txt") == "/tmp/a/b/c.txt"


def test_resolve_sandbox_path_tmp_itself():
    assert resolve_sandbox_path("/tmp") == "/tmp"


def test_resolve_sandbox_path_tmp_escape_raises():
    with pytest.raises(ValueError):
        resolve_sandbox_path("/tmp/../etc/passwd")


def test_resolve_sandbox_path_tmp_prefix_collision_raises():
    with pytest.raises(ValueError):
        resolve_sandbox_path("/tmp_evil/malicious.txt")


@pytest.mark.parametrize(
    "text, expected",
    [
        ("cat /root/.claude/projects/-tmp-abc/def/tool-results/toolu_01.json", True),
        (
            (
                "cd /root/.claude/projects/-tmp-abc/def/tool-results/ && "
                "python3 -c \"open('toolu_01.json')\""
            ),
            True,
        ),
        ("ls -t /root/.claude/projects/*/*/tool-results/", True),
        ("ls ~/.claude/projects", True),
        ("find .claude/projects -name '*.json'", True),
        ("cat tool-outputs/toolu_x.json", True),
        ("ls my-pipeline/tool-outputs/data.json", False),
        ("ls $HOME/.claude/projects", True),
        (f"ls {SDK_PROJECTS_DIR}/x", True),
        ("ls /home/user/my-repo/.claude/projects", False),
        ("cat my-repo/.claude/projects/notes.md", False),
        ("ls /home/user/.claude/projects-backup/x", False),
        ("cat /home/user/.claude/settings.json", False),
        ("", False),
    ],
)
def test_looks_like_sdk_tool_result_path(text, expected):
    assert looks_like_sdk_tool_result_path(text) is expected


class TestSdkToolResultRedirectHint:
    """``sdk_tool_result_redirect_hint`` builds the "Offending fragment"
    line from the path-shaped token in *path_or_command*, not from the
    command's executable. Regression coverage for the case where
    ``cat /…/tool-results/foo.json | jq`` previously echoed
    ``Offending fragment: 'cat'`` — useless to the model."""

    def test_absolute_sdk_path_in_bash_command(self):
        cmd = (
            "cat /root/.claude/projects/-tmp-abc/def/tool-results/"
            "toolu_x.json | jq ."
        )
        msg = sdk_tool_result_redirect_hint(cmd)
        assert (
            "Offending fragment: '/root/.claude/projects/-tmp-abc/def/"
            "tool-results/toolu_x.json'"
        ) in msg
        assert "'cat'" not in msg

    def test_quoted_path_unwraps_quotes(self):
        cmd = 'cat "/root/.claude/projects/-a/b/tool-results/x.json"'
        msg = sdk_tool_result_redirect_hint(cmd)
        assert (
            "Offending fragment: '/root/.claude/projects/-a/b/tool-results/x.json'"
            in msg
        )

    def test_cd_into_tool_results_dir(self):
        cmd = (
            "cd /root/.claude/projects/-tmp-abc/def/tool-results/ && "
            "python3 -c \"open('toolu_01.json')\""
        )
        msg = sdk_tool_result_redirect_hint(cmd)
        assert (
            "Offending fragment: '/root/.claude/projects/-tmp-abc/def/tool-results/'"
            in msg
        )

    def test_relative_shorthand(self):
        msg = sdk_tool_result_redirect_hint("cat tool-outputs/toolu_x.json | head")
        assert "Offending fragment: 'tool-outputs/toolu_x.json'" in msg

    def test_bare_path_input(self):
        # ``read_workspace_file`` passes a bare path, not a command.
        msg = sdk_tool_result_redirect_hint("tool-outputs/toolu_y.json")
        assert "Offending fragment: 'tool-outputs/toolu_y.json'" in msg

    def test_empty_input_fragment(self):
        # Defensive: never crash on an empty input; the message just
        # echoes an empty fragment.
        msg = sdk_tool_result_redirect_hint("")
        assert "Offending fragment: ''" in msg


class TestEnvelopeDoesNotEscapeItsTurn:
    """The turn envelope must not outlive the turn that set it.

    ``mark_session_completed`` → ``dispatch_next_for_user`` → ``dispatch_turn``
    runs inside the driver stream's own ``finally``. If the finished turn's
    envelope were still visible there, the user's *queued* message would be
    promoted as a depth-1 child and silently lose the descent-denied tools.

    What prevents it is that the driver is consumed inside
    ``asyncio.create_task`` (``stream_heartbeat``), which copies the context so
    a ``ContextVar.set`` inside the generator cannot propagate to the caller.
    That is load-bearing and non-obvious — inline the wrapper and every queued
    turn quietly becomes a narrowed child — so it is pinned here.
    """

    @staticmethod
    async def _drive(gen) -> None:
        async for _ in gen:
            pass

    @pytest.mark.asyncio
    async def test_envelope_set_inside_a_task_driven_stream_does_not_leak(self):
        import asyncio

        from backend.copilot.context import get_current_envelope, set_execution_context
        from backend.copilot.tree import root_envelope

        async def driver():
            set_execution_context(None, None, envelope=root_envelope("inner-turn"))
            yield 1

        assert get_current_envelope() is None
        # The task boundary is what isolates it — same shape as stream_heartbeat.
        await asyncio.create_task(self._drive(driver()))
        assert get_current_envelope() is None, (
            "the envelope escaped its turn; a queued user message would now be "
            "promoted as a narrowed child"
        )

    @pytest.mark.asyncio
    async def test_control_generator_driven_without_a_task_does_leak(self):
        """The control that makes the test above meaningful: drive the same
        generator with no task boundary and the envelope *does* escape."""
        from backend.copilot.context import get_current_envelope, set_execution_context
        from backend.copilot.tree import root_envelope

        async def driver():
            set_execution_context(None, None, envelope=root_envelope("leaked"))
            yield 1

        assert get_current_envelope() is None
        try:
            await self._drive(driver())
            leaked = get_current_envelope()
            assert leaked is not None and leaked.tree_id == "leaked"
        finally:
            # An assertion failure here must not cascade into the sibling
            # test: this generator leaks the contextvar deliberately.
            set_execution_context(None, None, envelope=None)


# ---------------------------------------------------------------------------
# Whether anyone is watching the turn (SECRT-2804)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "origin, scheduled, unattended",
    [
        ("automation", False, True),
        ("interactive", True, True),
        ("interactive", False, False),
        (None, False, False),
    ],
    ids=["automation chat", "scheduled into a user chat", "user chat", "legacy chat"],
)
def test_set_turn_unattended(origin, scheduled, unattended):
    session = MagicMock(metadata=ChatSessionMetadata(origin=origin))

    def turn() -> bool:
        set_turn_unattended(session, scheduled=scheduled)
        return is_unattended_turn()

    assert contextvars.copy_context().run(turn) is unattended


def test_a_turn_is_watched_until_the_executor_says_otherwise():
    assert contextvars.copy_context().run(is_unattended_turn) is False


def test_the_arguments_as_written_belong_to_the_tool_they_were_set_for():
    """A tool a call dispatches in turn ran on arguments that call resolved,
    so it vouches for none of its own: an empty dict, never the outer call's
    and never None, which would mean nothing had resolved anything."""
    with tool_args_as_written("run_capability", {"input": "@@agptfile:/p"}):
        assert get_tool_args_as_written("run_capability") == {"input": "@@agptfile:/p"}
        assert get_tool_args_as_written("run_block") == {}
    assert get_tool_args_as_written("run_capability") is None
