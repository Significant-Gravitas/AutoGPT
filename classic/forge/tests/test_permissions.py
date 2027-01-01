"""Tests for the permission management system."""

import importlib
import ntpath
import pkgutil
import re
import subprocess
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath
from typing import Any, Iterator, cast
from unittest.mock import Mock

import pytest

from forge import components
from forge.command import Command
from forge.config.workspace_settings import (
    AgentPermissions,
    PermissionsConfig,
    WorkspaceSettings,
)
from forge.permissions import (
    PATH_ARGUMENTS,
    ApprovalScope,
    CommandPermissionManager,
    OwnData,
    _matches_glob,
)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """Create a temporary workspace directory."""
    return tmp_path / "workspace"


@pytest.fixture
def agent_dir(tmp_path: Path) -> Path:
    """Create a temporary agent directory."""
    agent_dir = tmp_path / "agents" / "test-agent"
    agent_dir.mkdir(parents=True)
    return agent_dir


@pytest.fixture
def workspace_settings() -> WorkspaceSettings:
    """Create default workspace settings."""
    return WorkspaceSettings()


@pytest.fixture
def agent_permissions() -> AgentPermissions:
    """Create empty agent permissions."""
    return AgentPermissions()


@pytest.fixture
def permission_manager(
    workspace: Path,
    agent_dir: Path,
    workspace_settings: WorkspaceSettings,
    agent_permissions: AgentPermissions,
) -> CommandPermissionManager:
    """Create a permission manager for testing."""
    workspace.mkdir(parents=True, exist_ok=True)
    return CommandPermissionManager(
        workspace=workspace,
        agent_dir=agent_dir,
        workspace_settings=workspace_settings,
        agent_permissions=agent_permissions,
        prompt_fn=None,  # No prompting in tests
    )


class TestFormatArgs:
    """Tests for _format_args() method."""

    def test_format_args_read_file(
        self, permission_manager: CommandPermissionManager, tmp_path: Path
    ):
        """File operations should return resolved absolute path."""
        args = {"filename": str(tmp_path / "test.txt")}
        result = permission_manager._format_args("read_file", args)
        assert result == (tmp_path / "test.txt").resolve().as_posix()

    def test_format_args_read_file_with_path_key(
        self, permission_manager: CommandPermissionManager, tmp_path: Path
    ):
        """File operations should also check 'path' key."""
        args = {"path": str(tmp_path / "test.txt")}
        result = permission_manager._format_args("read_file", args)
        assert result == (tmp_path / "test.txt").resolve().as_posix()

    def test_format_args_write_file(
        self, permission_manager: CommandPermissionManager, tmp_path: Path
    ):
        """write_to_file should format like read_file."""
        args = {"filename": str(tmp_path / "output.txt")}
        result = permission_manager._format_args("write_to_file", args)
        assert result == (tmp_path / "output.txt").resolve().as_posix()

    def test_format_args_list_folder(
        self, permission_manager: CommandPermissionManager, tmp_path: Path
    ):
        """list_folder should format like read_file."""
        args = {"folder": str(tmp_path)}
        result = permission_manager._format_args("list_folder", args)
        assert result == tmp_path.resolve().as_posix()

    def test_format_args_shell_command_with_args(
        self, permission_manager: CommandPermissionManager
    ):
        """Shell commands should use executable:args format."""
        args = {"command_line": "rm -rf /tmp/foo"}
        result = permission_manager._format_args("execute_shell", args)
        assert result == "rm:-rf /tmp/foo"

    def test_format_args_shell_command_no_args(
        self, permission_manager: CommandPermissionManager
    ):
        """Shell commands without args should end with colon."""
        args = {"command_line": "ls"}
        result = permission_manager._format_args("execute_shell", args)
        assert result == "ls:"

    def test_format_args_shell_command_single_arg(
        self, permission_manager: CommandPermissionManager
    ):
        """Shell commands with single arg should format correctly."""
        args = {"command_line": "cat file.txt"}
        result = permission_manager._format_args("execute_shell", args)
        assert result == "cat:file.txt"

    def test_format_args_execute_python(
        self, permission_manager: CommandPermissionManager
    ):
        """execute_python should use same format as execute_shell."""
        args = {"code": "python script.py"}
        result = permission_manager._format_args("execute_python", args)
        assert result == "python:script.py"

    def test_format_args_shell_empty(
        self, permission_manager: CommandPermissionManager
    ):
        """Empty shell command should return empty string."""
        args = {"command_line": ""}
        result = permission_manager._format_args("execute_shell", args)
        assert result == ""

    def test_format_args_web_search(self, permission_manager: CommandPermissionManager):
        """Web search should return the query."""
        args = {"query": "python tutorial"}
        result = permission_manager._format_args("web_search", args)
        assert result == "python tutorial"

    def test_format_args_read_webpage(
        self, permission_manager: CommandPermissionManager
    ):
        """Read webpage should return the URL."""
        args = {"url": "https://example.com"}
        result = permission_manager._format_args("read_webpage", args)
        assert result == "https://example.com"

    def test_format_args_generic_command(
        self, permission_manager: CommandPermissionManager
    ):
        """Unknown commands should join values with colon."""
        args = {"arg1": "value1", "arg2": "value2"}
        result = permission_manager._format_args("unknown_cmd", args)
        assert result == "value1:value2"

    def test_format_args_generic_empty(
        self, permission_manager: CommandPermissionManager
    ):
        """Empty args for unknown commands should return wildcard."""
        result = permission_manager._format_args("unknown_cmd", {})
        assert result == "*"


class TestPatternMatches:
    """Tests for _pattern_matches() method."""

    def test_pattern_matches_exact(self, permission_manager: CommandPermissionManager):
        """Exact pattern should match."""
        assert permission_manager._pattern_matches(
            "read_file(/tmp/test.txt)", "read_file", "/tmp/test.txt"
        )

    def test_pattern_matches_single_wildcard(
        self, permission_manager: CommandPermissionManager
    ):
        """Single wildcard should match non-slash characters."""
        assert permission_manager._pattern_matches(
            "read_file(/tmp/*.txt)", "read_file", "/tmp/test.txt"
        )
        assert not permission_manager._pattern_matches(
            "read_file(/tmp/*.txt)", "read_file", "/tmp/subdir/test.txt"
        )

    def test_pattern_matches_double_wildcard(
        self, permission_manager: CommandPermissionManager
    ):
        """Double wildcard should match any path including slashes."""
        assert permission_manager._pattern_matches(
            "read_file(/tmp/**)", "read_file", "/tmp/test.txt"
        )
        assert permission_manager._pattern_matches(
            "read_file(/tmp/**)", "read_file", "/tmp/subdir/test.txt"
        )
        assert permission_manager._pattern_matches(
            "read_file(/tmp/**)", "read_file", "/tmp/a/b/c/test.txt"
        )

    def test_pattern_matches_workspace_placeholder(
        self, permission_manager: CommandPermissionManager
    ):
        """Workspace placeholder should expand to workspace path."""
        file_path = permission_manager.workspace / "test.txt"
        assert permission_manager._pattern_matches(
            "read_file({workspace}/**)", "read_file", file_path.as_posix()
        )

    def test_pattern_matches_wrong_command(
        self, permission_manager: CommandPermissionManager
    ):
        """Pattern should not match different command."""
        assert not permission_manager._pattern_matches(
            "read_file(/tmp/test.txt)", "write_to_file", "/tmp/test.txt"
        )

    def test_pattern_matches_shell_command(
        self, permission_manager: CommandPermissionManager
    ):
        """Shell command patterns should match executable:args format."""
        assert permission_manager._pattern_matches(
            "execute_shell(rm:**)", "execute_shell", "rm:-rf /tmp/foo"
        )
        assert permission_manager._pattern_matches(
            "execute_shell(rm:-rf **)", "execute_shell", "rm:-rf /tmp/foo"
        )
        # A line break at the end doesn't change what it does
        for args, fits in (("git:push\n", True), ("git:push\nls", False)):
            assert fits == permission_manager._pattern_matches(
                "execute_shell(git:push)", "execute_shell", args
            )

    def test_pattern_matches_shell_sudo(
        self, permission_manager: CommandPermissionManager
    ):
        """Sudo pattern should match any sudo command."""
        assert permission_manager._pattern_matches(
            "execute_shell(sudo:**)", "execute_shell", "sudo:rm -rf /"
        )
        assert permission_manager._pattern_matches(
            "execute_shell(sudo:**)", "execute_shell", "sudo:apt install foo"
        )
        assert permission_manager._pattern_matches(
            "execute_shell(sudo:**)", "execute_shell", "sudo:apt update\nls"
        )

    def test_pattern_matches_env_file(
        self, permission_manager: CommandPermissionManager
    ):
        """Pattern should match .env files."""
        assert permission_manager._pattern_matches(
            "read_file(**.env)", "read_file", "/path/to/.env"
        )
        assert permission_manager._pattern_matches(
            "read_file(**.env)", "read_file", "/project/config/.env"
        )

    def test_pattern_matches_invalid_pattern(
        self, permission_manager: CommandPermissionManager
    ):
        """Invalid pattern format should not match."""
        assert not permission_manager._pattern_matches(
            "invalid_pattern", "read_file", "/tmp/test.txt"
        )
        assert not permission_manager._pattern_matches(
            "read_file", "read_file", "/tmp/test.txt"
        )

    def test_pattern_matches_wildcard_only(
        self, permission_manager: CommandPermissionManager
    ):
        """Wildcard-only pattern should match anything."""
        assert permission_manager._pattern_matches("finish(*)", "finish", "any_value")


class TestGeneralizePattern:
    """Tests for generalize_pattern() method."""

    def test_generalize_file_in_workspace(
        self, permission_manager: CommandPermissionManager
    ):
        """File in workspace should use {workspace} placeholder."""
        workspace_path = permission_manager.workspace
        file_path = str(workspace_path / "subdir" / "test.txt")
        result = permission_manager.generalize_pattern("read_file", file_path)
        assert result == "read_file({workspace}/subdir/*)"

    def test_generalize_file_in_workspace_root(
        self, permission_manager: CommandPermissionManager
    ):
        """File directly in the workspace should allow the files next to it."""
        file_path = str(permission_manager.workspace / "test.txt")
        result = permission_manager.generalize_pattern("read_file", file_path)
        assert result == "read_file({workspace}/*)"

    def test_generalize_file_outside_workspace(
        self, permission_manager: CommandPermissionManager
    ):
        """File outside workspace should use exact path."""
        result = permission_manager.generalize_pattern(
            "read_file", "/outside/path/test.txt"
        )
        assert result == "read_file(/outside/path/test.txt)"

    def test_generalize_shell_command(
        self, permission_manager: CommandPermissionManager
    ):
        """Shell command should extract executable."""
        result = permission_manager.generalize_pattern(
            "execute_shell", "rm:-rf /tmp/foo"
        )
        assert result == "execute_shell(rm:**)"

    def test_generalize_shell_no_colon(
        self, permission_manager: CommandPermissionManager
    ):
        """Shell command without colon should return wildcard."""
        result = permission_manager.generalize_pattern("execute_shell", "invalid")
        assert result == "execute_shell(*)"

    def test_generalize_web_search(self, permission_manager: CommandPermissionManager):
        """Web search should generalize to double wildcard (matches anything incl /)."""
        result = permission_manager.generalize_pattern("web_search", "python tutorial")
        assert result == "web_search(**)"

    def test_generalize_read_webpage(
        self, permission_manager: CommandPermissionManager
    ):
        """Read webpage should generalize to the same site."""
        result = permission_manager.generalize_pattern(
            "read_webpage", "https://example.com/page"
        )
        assert result == "read_webpage(https://example.com/**)"

    def test_generalize_incomplete_url(
        self, permission_manager: CommandPermissionManager
    ):
        """An address that has no site to generalize to should not allow all sites."""
        result = permission_manager.generalize_pattern(
            "read_webpage", "example.com/page"
        )
        assert result == "read_webpage(example.com/page)"

    def test_generalize_unknown_command(
        self, permission_manager: CommandPermissionManager
    ):
        """Unknown command should use double wildcard (matches anything incl /)."""
        result = permission_manager.generalize_pattern("unknown_cmd", "some:args")
        assert result == "unknown_cmd(**)"


class TestDefaultSettings:
    """What agents may do when nobody is there to approve their commands."""

    @pytest.mark.parametrize(
        "command, arguments",
        [
            ("read_file", {"filename": "notes.txt"}),
            ("write_file", {"filename": "src/main.py", "contents": ""}),
            ("list_folder", {"folder": "."}),
            ("list_folder", {"folder": ""}),
            ("list_folder", {}),
            ("list_folder", {"folder": "src"}),
            ("finish", {"reason": "Done"}),
            ("finish", {"reason": "Wrote src/main.py.\nSee https://example.com"}),
        ],
    )
    def test_allowed(
        self,
        permission_manager: CommandPermissionManager,
        command: str,
        arguments: dict[str, str],
    ):
        assert permission_manager.check_command(command, arguments).allowed

    @pytest.mark.parametrize(
        "command, arguments",
        [
            ("read_file", {"filename": "../notes.txt"}),
            ("read_file", {"filename": "config/.env"}),
            ("list_folder", {"folder": ".."}),
            ("list_folder", {"folder": "../workspace-of-someone-else"}),
            ("list_folder", {"folder": "src/../.."}),
            ("list_folder", {"folder": "link-to-outside"}),
            ("list_folder", {"folder": "/"}),
        ],
    )
    def test_not_allowed(
        self,
        permission_manager: CommandPermissionManager,
        tmp_path: Path,
        command: str,
        arguments: dict[str, str],
    ):
        link = permission_manager.workspace / "link-to-outside"
        link.symlink_to(tmp_path, target_is_directory=True)
        assert not permission_manager.check_command(command, arguments).allowed


@pytest.mark.parametrize("pattern", ["./**", "./*", "."])
def test_a_relative_pattern_does_not_allow_other_folders(
    permission_manager: CommandPermissionManager, pattern: str
):
    rules = PermissionsConfig(
        allow=[f"read_file({pattern})", f"list_folder({pattern})"]
    )
    permission_manager.workspace_settings.permissions = rules

    for command, name in (("read_file", "filename"), ("list_folder", "folder")):
        for path in ("..", "../notes.txt", "/"):
            assert not permission_manager.check_command(command, {name: path}).allowed


class WindowsPath(PureWindowsPath):
    """As much of a Windows path as permission checks need, on any system."""

    def resolve(self) -> "WindowsPath":
        return WindowsPath(ntpath.normpath(self))


@pytest.mark.parametrize(
    "command, arguments, allowed",
    [
        ("read_file", {"filename": "notes.txt"}, True),
        ("read_file", {"filename": r"src\main.py"}, True),
        ("write_file", {"filename": "src/main.py", "contents": ""}, True),
        ("list_folder", {"folder": "."}, True),
        ("list_folder", {"folder": "src"}, True),
        ("read_file", {"filename": r"..\notes.txt"}, False),
        ("read_file", {"filename": r"config\.env"}, False),
        ("read_file", {"filename": r"D:\notes.txt"}, False),
        ("list_folder", {"folder": ".."}, False),
    ],
)
def test_default_settings_with_windows_paths(
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    arguments: dict[str, str],
    allowed: bool,
):
    monkeypatch.setattr("forge.permissions.Path", WindowsPath)
    workspace = cast(Path, WindowsPath(r"C:\Users\me\project"))
    manager = CommandPermissionManager(
        workspace, workspace, WorkspaceSettings(), AgentPermissions()
    )

    assert manager.check_command(command, arguments).allowed == allowed


@pytest.mark.parametrize("pattern", [r"D:\data\notes.txt", r"D:\data\*", r"**\data\*"])
def test_a_pattern_with_backslashes_matches_a_windows_path(
    monkeypatch: pytest.MonkeyPatch, pattern: str
):
    """Earlier versions saved such patterns."""
    monkeypatch.setattr("forge.permissions.Path", WindowsPath)
    workspace = cast(Path, WindowsPath(r"C:\Users\me\project"))
    allowed = PermissionsConfig(allow=[f"read_file({pattern})"])
    manager = CommandPermissionManager(
        workspace, workspace, WorkspaceSettings(permissions=allowed), AgentPermissions()
    )

    assert manager.check_command("read_file", {"filename": "D:/data/notes.txt"}).allowed


class TestListFolderPatterns:
    @pytest.mark.parametrize("pattern", ["private", "private/**"])
    def test_a_deny_pattern_covers_the_folder_itself(
        self, permission_manager: CommandPermissionManager, pattern: str
    ):
        permission_manager.workspace_settings.permissions.deny = [
            f"list_folder({{workspace}}/{pattern})"
        ]

        denied = permission_manager.check_command("list_folder", {"folder": "private"})
        other = permission_manager.check_command("list_folder", {"folder": "public"})

        assert not denied.allowed
        assert other.allowed


class TestAlwaysAllow:
    """Approving a command with "always" must save a pattern that matches it."""

    @pytest.fixture
    def prompts(self, permission_manager: CommandPermissionManager) -> list[str]:
        """Allow nothing yet, and answer every question with "always"."""
        prompts: list[str] = []

        def approve(command: str, args_str: str, arguments: dict):
            prompts.append(args_str)
            return ApprovalScope.WORKSPACE, None

        permission_manager.workspace_settings.permissions = PermissionsConfig()
        permission_manager.prompt_fn = approve
        return prompts

    @pytest.mark.parametrize(
        "command, arguments",
        [
            ("read_file", {"filename": "notes.txt"}),
            ("read_file", {"filename": "src/main.py"}),
            ("read_file", {"filename": "/etc/hosts"}),
            ("write_file", {"filename": "notes.txt", "contents": ""}),
            ("list_folder", {"folder": "."}),
            ("list_folder", {"folder": "src"}),
            ("list_folder", {"folder": "/etc"}),
            ("execute_shell", {"command_line": "ls -la src/"}),
            ("execute_python_code", {"code": "import os\nprint(os.sep, 1 / 2)"}),
            ("web_search", {"query": "TCP/IP"}),
            ("read_webpage", {"url": "https://example.com"}),
            ("read_webpage", {"url": "https://example.com/docs/page?q=a/b"}),
            ("finish", {"reason": "Wrote src/main.py.\nAll tests pass."}),
        ],
    )
    def test_the_same_command_is_not_asked_about_again(
        self,
        permission_manager: CommandPermissionManager,
        prompts: list[str],
        command: str,
        arguments: dict[str, str],
    ):
        assert permission_manager.check_command(command, arguments).allowed
        assert permission_manager.check_command(command, arguments).allowed
        assert len(prompts) == 1

    @pytest.mark.parametrize("command", ["read_file", "write_file"])
    def test_a_file_includes_the_files_next_to_it_only(
        self,
        permission_manager: CommandPermissionManager,
        prompts: list[str],
        tmp_path: Path,
        command: str,
    ):
        workspace, outside = permission_manager.workspace, tmp_path.resolve()
        for file in ("src/a.txt", "src/b.txt", "docs/a.txt", "../a.txt", "../b.txt"):
            permission_manager.check_command(command, {"filename": file})

        asked = (
            workspace / "src/a.txt",
            workspace / "docs/a.txt",
            outside / "a.txt",
            outside / "b.txt",
        )
        assert prompts == [file.as_posix() for file in asked]

    def test_a_folder_includes_its_subfolders_only(
        self, permission_manager: CommandPermissionManager, prompts: list[str]
    ):
        workspace = permission_manager.workspace
        for folder in ("src", "src/app", "docs", "a*c", "a*c/d", "abc", "."):
            permission_manager.check_command("list_folder", {"folder": folder})

        asked = ("src", "docs", "a*c", "abc", ".")
        assert prompts == [(workspace / folder).as_posix() for folder in asked]

    def test_a_web_page_includes_the_pages_of_its_site_only(
        self, permission_manager: CommandPermissionManager, prompts: list[str]
    ):
        site = "https://example.com"
        others = [
            "http://example.com/a",
            "https://example.com.org/a",
            "https://example.com@example.org/a",
            "https://example.org/?from=https://example.com/a",
        ]
        for url in (f"{site}/a", f"{site}/b/c", site, *others):
            permission_manager.check_command("read_webpage", {"url": url})

        assert prompts == [f"{site}/a", *others]


def test_allowed_commands_come_from_both_allow_lists(
    permission_manager: CommandPermissionManager,
) -> None:
    permission_manager.agent_permissions.permissions.allow = [
        "web_search(**)",
        "read_file(/tmp/a.txt)",
    ]

    assert permission_manager.get_allowed_commands() == [
        "finish",
        "list_folder",
        "read_file",
        "web_search",
        "write_file",
    ]


class TestCheckCommand:
    """Tests for check_command() method."""

    def test_check_command_allowed_by_workspace(
        self, permission_manager: CommandPermissionManager
    ):
        """Commands matching workspace allow list should be allowed."""
        workspace_path = str(permission_manager.workspace)
        # Create the file path that would be resolved
        file_path = f"{workspace_path}/test.txt"
        result = permission_manager.check_command("read_file", {"filename": file_path})
        assert result.allowed

    def test_check_command_denied_by_workspace(
        self, permission_manager: CommandPermissionManager
    ):
        """Commands matching workspace deny list should be denied."""
        # .env files are denied by default
        result = permission_manager.check_command(
            "read_file", {"filename": "/project/.env"}
        )
        assert not result.allowed

    def test_check_command_denied_shell_rm_rf(
        self, permission_manager: CommandPermissionManager
    ):
        """rm -rf should be denied by default."""
        result = permission_manager.check_command(
            "execute_shell", {"command_line": "rm -rf /tmp/foo"}
        )
        assert not result.allowed

    def test_check_command_denied_shell_rm_r(
        self, permission_manager: CommandPermissionManager
    ):
        """rm -r should be denied by default."""
        result = permission_manager.check_command(
            "execute_shell", {"command_line": "rm -r /tmp/foo"}
        )
        assert not result.allowed

    def test_check_command_denied_sudo(
        self, permission_manager: CommandPermissionManager
    ):
        """sudo commands should be denied by default."""
        result = permission_manager.check_command(
            "execute_shell", {"command_line": "sudo apt install foo"}
        )
        assert not result.allowed

    def test_check_command_allowed_safe_shell(self, workspace: Path, agent_dir: Path):
        """Safe shell commands should not match deny patterns."""
        workspace.mkdir(parents=True, exist_ok=True)
        # Create manager with custom settings that allow shell commands
        settings = WorkspaceSettings(
            permissions=PermissionsConfig(
                allow=["execute_shell(ls:**)", "execute_shell(cat:**)"],
                deny=[
                    "execute_shell(rm:-rf **)",
                    "execute_shell(sudo:**)",
                ],
            )
        )
        manager = CommandPermissionManager(
            workspace=workspace,
            agent_dir=agent_dir,
            workspace_settings=settings,
            agent_permissions=AgentPermissions(),
            prompt_fn=None,
        )
        assert manager.check_command(
            "execute_shell", {"command_line": "ls -la"}
        ).allowed
        assert manager.check_command(
            "execute_shell", {"command_line": "cat /tmp/file.txt"}
        ).allowed

    def test_check_command_agent_deny_overrides_workspace_allow(
        self, workspace: Path, agent_dir: Path
    ):
        """Agent deny list should override workspace allow list."""
        workspace.mkdir(parents=True, exist_ok=True)
        workspace_settings = WorkspaceSettings(
            permissions=PermissionsConfig(
                allow=["execute_shell(ls:**)"],
                deny=[],
            )
        )
        agent_permissions = AgentPermissions(
            permissions=PermissionsConfig(
                allow=[],
                deny=["execute_shell(ls:**)"],  # Agent denies ls
            )
        )
        manager = CommandPermissionManager(
            workspace=workspace,
            agent_dir=agent_dir,
            workspace_settings=workspace_settings,
            agent_permissions=agent_permissions,
            prompt_fn=None,
        )
        # Agent deny should block even though workspace allows
        result = manager.check_command("execute_shell", {"command_line": "ls -la"})
        assert not result.allowed

    def test_check_command_agent_allow_overrides_no_workspace(
        self, workspace: Path, agent_dir: Path
    ):
        """Agent allow list should work when workspace has no match."""
        workspace.mkdir(parents=True, exist_ok=True)
        workspace_settings = WorkspaceSettings(
            permissions=PermissionsConfig(allow=[], deny=[])
        )
        agent_permissions = AgentPermissions(
            permissions=PermissionsConfig(
                allow=["execute_shell(echo:**)"],
                deny=[],
            )
        )
        manager = CommandPermissionManager(
            workspace=workspace,
            agent_dir=agent_dir,
            workspace_settings=workspace_settings,
            agent_permissions=agent_permissions,
            prompt_fn=None,
        )
        result = manager.check_command("execute_shell", {"command_line": "echo hello"})
        assert result.allowed

    def test_check_command_no_prompt_fn_denies(self, workspace: Path, agent_dir: Path):
        """Without prompt_fn, unmatched commands should be denied."""
        workspace.mkdir(parents=True, exist_ok=True)
        settings = WorkspaceSettings(permissions=PermissionsConfig(allow=[], deny=[]))
        manager = CommandPermissionManager(
            workspace=workspace,
            agent_dir=agent_dir,
            workspace_settings=settings,
            agent_permissions=AgentPermissions(),
            prompt_fn=None,
        )
        # No allow patterns, no prompt, should deny
        result = manager.check_command(
            "execute_shell", {"command_line": "some_command"}
        )
        assert not result.allowed

    def test_check_command_session_denial(self, workspace: Path, agent_dir: Path):
        """Session denials should persist for the session."""
        workspace.mkdir(parents=True, exist_ok=True)
        denied_commands = []

        def mock_prompt(
            cmd: str, args_str: str, _args: dict
        ) -> tuple[ApprovalScope, str | None]:
            denied_commands.append((cmd, args_str))
            return (ApprovalScope.DENY, None)

        settings = WorkspaceSettings(permissions=PermissionsConfig(allow=[], deny=[]))
        manager = CommandPermissionManager(
            workspace=workspace,
            agent_dir=agent_dir,
            workspace_settings=settings,
            agent_permissions=AgentPermissions(),
            prompt_fn=mock_prompt,
        )

        # First call should prompt and deny
        result = manager.check_command("execute_shell", {"command_line": "bad_cmd"})
        assert not result.allowed
        assert len(denied_commands) == 1

        # Second call with same command should not prompt (session denial)
        result = manager.check_command("execute_shell", {"command_line": "bad_cmd"})
        assert not result.allowed
        assert len(denied_commands) == 1  # Still 1, no new prompt

        manager.forget_denials()
        manager.check_command("execute_shell", {"command_line": "bad_cmd"})
        assert len(denied_commands) == 2


class TestApprovalScopes:
    """Tests for different approval scopes."""

    def test_approval_once(self, workspace: Path, agent_dir: Path):
        """ONCE approval should allow but not persist."""
        workspace.mkdir(parents=True, exist_ok=True)
        prompt_count = [0]

        def mock_prompt(
            _cmd: str, _args_str: str, _args: dict
        ) -> tuple[ApprovalScope, str | None]:
            prompt_count[0] += 1
            return (ApprovalScope.ONCE, None)

        settings = WorkspaceSettings(permissions=PermissionsConfig(allow=[], deny=[]))
        manager = CommandPermissionManager(
            workspace=workspace,
            agent_dir=agent_dir,
            workspace_settings=settings,
            agent_permissions=AgentPermissions(),
            prompt_fn=mock_prompt,
        )

        # First call should prompt and allow
        result = manager.check_command("execute_shell", {"command_line": "cmd1"})
        assert result.allowed
        assert prompt_count[0] == 1

        # Second call should prompt again (ONCE doesn't persist)
        result = manager.check_command("execute_shell", {"command_line": "cmd1"})
        assert result.allowed
        assert prompt_count[0] == 2

    def test_approval_agent_persists_to_file(self, workspace: Path, agent_dir: Path):
        """AGENT approval should save to agent permissions file."""
        workspace.mkdir(parents=True, exist_ok=True)

        def mock_prompt(
            _cmd: str, _args_str: str, _args: dict
        ) -> tuple[ApprovalScope, str | None]:
            return (ApprovalScope.AGENT, None)

        agent_permissions = AgentPermissions()
        settings = WorkspaceSettings(permissions=PermissionsConfig(allow=[], deny=[]))
        manager = CommandPermissionManager(
            workspace=workspace,
            agent_dir=agent_dir,
            workspace_settings=settings,
            agent_permissions=agent_permissions,
            prompt_fn=mock_prompt,
        )

        result = manager.check_command("execute_shell", {"command_line": "mycmd args"})
        assert result.allowed

        # Check that permission was added to agent permissions
        assert "execute_shell(mycmd:**)" in agent_permissions.permissions.allow

        # Check that file was created
        perm_file = agent_dir / "permissions.yaml"
        assert perm_file.exists()

    def test_approval_workspace_persists_to_file(
        self, workspace: Path, agent_dir: Path
    ):
        """WORKSPACE approval should save to workspace settings file."""
        workspace.mkdir(parents=True, exist_ok=True)

        def mock_prompt(
            _cmd: str, _args_str: str, _args: dict
        ) -> tuple[ApprovalScope, str | None]:
            return (ApprovalScope.WORKSPACE, None)

        workspace_settings = WorkspaceSettings(
            permissions=PermissionsConfig(allow=[], deny=[])
        )
        manager = CommandPermissionManager(
            workspace=workspace,
            agent_dir=agent_dir,
            workspace_settings=workspace_settings,
            agent_permissions=AgentPermissions(),
            prompt_fn=mock_prompt,
        )

        result = manager.check_command("execute_shell", {"command_line": "mycmd args"})
        assert result.allowed

        # Check that permission was added to workspace settings
        assert "execute_shell(mycmd:**)" in workspace_settings.permissions.allow

        # Check that file was created
        settings_file = workspace / ".autogpt" / "autogpt.yaml"
        assert settings_file.exists()

    def test_approval_with_feedback(self, workspace: Path, agent_dir: Path):
        """Approval with feedback should return the feedback."""
        workspace.mkdir(parents=True, exist_ok=True)

        def mock_prompt(
            _cmd: str, _args_str: str, _args: dict
        ) -> tuple[ApprovalScope, str | None]:
            return (ApprovalScope.ONCE, "Be careful with this command")

        settings = WorkspaceSettings(permissions=PermissionsConfig(allow=[], deny=[]))
        manager = CommandPermissionManager(
            workspace=workspace,
            agent_dir=agent_dir,
            workspace_settings=settings,
            agent_permissions=AgentPermissions(),
            prompt_fn=mock_prompt,
        )

        result = manager.check_command("execute_shell", {"command_line": "cmd1"})
        assert result.allowed
        assert result.scope == ApprovalScope.ONCE
        assert result.feedback == "Be careful with this command"

    def test_denial_with_feedback(self, workspace: Path, agent_dir: Path):
        """Denial with feedback should return the feedback."""
        workspace.mkdir(parents=True, exist_ok=True)

        def mock_prompt(
            _cmd: str, _args_str: str, _args: dict
        ) -> tuple[ApprovalScope, str | None]:
            return (ApprovalScope.DENY, "Don't run this, try X instead")

        settings = WorkspaceSettings(permissions=PermissionsConfig(allow=[], deny=[]))
        manager = CommandPermissionManager(
            workspace=workspace,
            agent_dir=agent_dir,
            workspace_settings=settings,
            agent_permissions=AgentPermissions(),
            prompt_fn=mock_prompt,
        )

        result = manager.check_command("execute_shell", {"command_line": "bad_cmd"})
        assert not result.allowed
        assert result.scope == ApprovalScope.DENY
        assert result.feedback == "Don't run this, try X instead"

    def test_agent_approval_auto_approves_subsequent_calls(
        self, workspace: Path, agent_dir: Path
    ):
        """After AGENT approval, subsequent calls should auto-approve.

        This tests the scenario where multiple tools are executed in sequence -
        after approving the first one with 'Always (this agent)', subsequent
        calls should be auto-approved without prompting.
        """
        workspace.mkdir(parents=True, exist_ok=True)
        prompt_count = [0]

        def mock_prompt(
            _cmd: str, _args_str: str, _args: dict
        ) -> tuple[ApprovalScope, str | None]:
            prompt_count[0] += 1
            return (ApprovalScope.AGENT, None)

        agent_permissions = AgentPermissions()
        settings = WorkspaceSettings(permissions=PermissionsConfig(allow=[], deny=[]))
        auto_approved = []

        def on_auto_approve(
            cmd: str, args_str: str, args: dict, scope: ApprovalScope
        ) -> None:
            auto_approved.append((cmd, args_str, scope))

        manager = CommandPermissionManager(
            workspace=workspace,
            agent_dir=agent_dir,
            workspace_settings=settings,
            agent_permissions=agent_permissions,
            prompt_fn=mock_prompt,
            on_auto_approve=on_auto_approve,
        )

        # First call - should prompt and approve
        result1 = manager.check_command("ask_user", {"question": "What is your name?"})
        assert result1.allowed
        assert prompt_count[0] == 1
        assert "ask_user(**)" in agent_permissions.permissions.allow

        # Second call with different args - should auto-approve without prompting
        result2 = manager.check_command("ask_user", {"question": "What is your age?"})
        assert result2.allowed
        assert prompt_count[0] == 1  # Still 1 - no new prompt!
        assert len(auto_approved) == 1
        assert auto_approved[0][0] == "ask_user"
        assert auto_approved[0][2] == ApprovalScope.AGENT

        # Third call - also auto-approved
        result3 = manager.check_command(
            "ask_user", {"question": "Do you want /path/to/file?"}
        )
        assert result3.allowed
        assert prompt_count[0] == 1  # Still 1
        assert len(auto_approved) == 2


class TestDefaultDenyPatterns:
    """Tests to verify default deny patterns work correctly."""

    def test_deny_rm_rf_variations(self, permission_manager: CommandPermissionManager):
        """Various rm -rf commands should all be denied."""
        dangerous_commands = [
            "rm -rf /",
            "rm -rf /tmp",
            "rm -rf ~/",
            "rm -rf /home/user",
            "rm -rf .",
            "rm -rf ./*",
        ]
        for cmd in dangerous_commands:
            result = permission_manager.check_command(
                "execute_shell", {"command_line": cmd}
            )
            assert not result.allowed, f"Command '{cmd}' should be denied"

    def test_deny_rm_r_variations(self, permission_manager: CommandPermissionManager):
        """Various rm -r commands should all be denied."""
        dangerous_commands = [
            "rm -r /tmp",
            "rm -r /home/user",
        ]
        for cmd in dangerous_commands:
            result = permission_manager.check_command(
                "execute_shell", {"command_line": cmd}
            )
            assert not result.allowed, f"Command '{cmd}' should be denied"

    def test_deny_sudo_variations(self, permission_manager: CommandPermissionManager):
        """Various sudo commands should all be denied."""
        dangerous_commands = [
            "sudo rm -rf /",
            "sudo apt install something",
            "sudo chmod 777 /",
            "sudo su",
        ]
        for cmd in dangerous_commands:
            result = permission_manager.check_command(
                "execute_shell", {"command_line": cmd}
            )
            assert not result.allowed, f"Command '{cmd}' should be denied"

    def test_deny_env_files(self, permission_manager: CommandPermissionManager):
        """Reading .env files should be denied."""
        env_files = [
            "/project/.env",
            "/home/user/app/.env",
            "/var/www/.env.local",
            "/app/.env.production",
        ]
        for f in env_files:
            result = permission_manager.check_command("read_file", {"filename": f})
            assert not result.allowed, f"Reading '{f}' should be denied"

    def test_deny_key_files(self, permission_manager: CommandPermissionManager):
        """Reading .key files should be denied."""
        result = permission_manager.check_command(
            "read_file", {"filename": "/home/user/.ssh/id_rsa.key"}
        )
        assert not result.allowed

    def test_deny_pem_files(self, permission_manager: CommandPermissionManager):
        """Reading .pem files should be denied."""
        result = permission_manager.check_command(
            "read_file", {"filename": "/certs/server.pem"}
        )
        assert not result.allowed

    def test_is_allowed_never_asks(self, workspace: Path, agent_dir: Path):
        asked, approved = [], []
        permissions = PermissionsConfig(allow=["a(**)", "b(**)"], deny=["b(**)"])
        manager = CommandPermissionManager(
            workspace=workspace,
            agent_dir=agent_dir,
            workspace_settings=WorkspaceSettings(permissions=permissions),
            agent_permissions=AgentPermissions(),
            prompt_fn=lambda *args: asked.append(args) or (ApprovalScope.ONCE, None),
            on_auto_approve=lambda *args: approved.append(args),
        )
        assert [manager.is_allowed(name, {"x": "1"}) for name in "abc"] == [
            True,
            False,
            False,
        ]
        assert not asked and not approved


class TestWorkspaceSettings:
    """Tests for WorkspaceSettings class."""

    def test_load_or_create_creates_default(self, tmp_path: Path):
        """load_or_create should create default settings file."""
        workspace = tmp_path / "workspace"
        workspace.mkdir()

        settings = WorkspaceSettings.load_or_create(workspace)

        # Check defaults are set
        assert "read_file({workspace}/**)" in settings.permissions.allow
        assert "execute_shell(rm:-rf **)" in settings.permissions.deny

        # Check file was created
        settings_file = workspace / ".autogpt" / "autogpt.yaml"
        assert settings_file.exists()

    def test_load_or_create_loads_existing(self, tmp_path: Path):
        """load_or_create should load existing settings file."""
        workspace = tmp_path / "workspace"
        autogpt_dir = workspace / ".autogpt"
        autogpt_dir.mkdir(parents=True)

        # Create custom settings file
        settings_file = autogpt_dir / "autogpt.yaml"
        settings_file.write_text("""
permissions:
  allow:
    - custom_command(*)
  deny: []
""")

        settings = WorkspaceSettings.load_or_create(workspace)

        assert settings.permissions.allow == ["custom_command(*)"]
        assert settings.permissions.deny == []

    def test_add_permission(self, tmp_path: Path):
        """add_permission should add and save permission."""
        workspace = tmp_path / "workspace"
        workspace.mkdir()

        settings = WorkspaceSettings(permissions=PermissionsConfig(allow=[], deny=[]))
        settings.add_permission("new_pattern(*)", workspace)

        assert "new_pattern(*)" in settings.permissions.allow

        # Reload and verify persisted
        loaded = WorkspaceSettings.load_or_create(workspace)
        assert "new_pattern(*)" in loaded.permissions.allow


class TestAgentPermissions:
    """Tests for AgentPermissions class."""

    def test_load_or_create_returns_empty(self, tmp_path: Path):
        """load_or_create should return empty permissions if no file."""
        agent_dir = tmp_path / "agent"
        agent_dir.mkdir()

        permissions = AgentPermissions.load_or_create(agent_dir)

        assert permissions.permissions.allow == []
        assert permissions.permissions.deny == []
        # Should NOT create file if empty
        assert not (agent_dir / "permissions.yaml").exists()

    def test_load_or_create_loads_existing(self, tmp_path: Path):
        """load_or_create should load existing permissions file."""
        agent_dir = tmp_path / "agent"
        agent_dir.mkdir()

        # Create custom permissions file
        perm_file = agent_dir / "permissions.yaml"
        perm_file.write_text("""
permissions:
  allow:
    - agent_specific(*)
  deny:
    - agent_denied(*)
""")

        permissions = AgentPermissions.load_or_create(agent_dir)

        assert permissions.permissions.allow == ["agent_specific(*)"]
        assert permissions.permissions.deny == ["agent_denied(*)"]

    def test_add_permission(self, tmp_path: Path):
        """add_permission should add and save permission."""
        agent_dir = tmp_path / "agent"
        agent_dir.mkdir()

        permissions = AgentPermissions()
        permissions.add_permission("new_agent_pattern(*)", agent_dir)

        assert "new_agent_pattern(*)" in permissions.permissions.allow

        # Verify file was created
        assert (agent_dir / "permissions.yaml").exists()

        # Reload and verify persisted
        loaded = AgentPermissions.load_or_create(agent_dir)
        assert "new_agent_pattern(*)" in loaded.permissions.allow


def get_commands() -> Iterator[Command]:
    """Get the commands of all components."""
    for module in pkgutil.walk_packages(components.__path__, "forge.components."):
        if not module.name.split(".")[-1].startswith("test_"):
            for item in vars(importlib.import_module(module.name)).values():
                # Not those that it has imported
                if getattr(item, "__module__", "") == module.name:
                    for value in getattr(item, "__dict__", {}).values():
                        if isinstance(value, Command):
                            yield value


COMMANDS = {command.names[0]: command for command in get_commands()}
PATH_PARAMETERS = [
    (name, parameter.name)
    for name, command in COMMANDS.items()
    for parameter in command.parameters
    if re.search(
        r"\b(path|files?|folder|director(y|ies)|filename)\b",
        parameter.spec.description or "",
        re.IGNORECASE,
    )
    # These are about something in a file, or in the folder that another one names
    and parameter.name not in ("contents", "file_pattern", "members")
]


def test_all_paths_are_checked():
    """If this fails after a change to a command, PATH_ARGUMENTS needs it as well."""
    assert {parameter for _, parameter in PATH_PARAMETERS} == PATH_ARGUMENTS


@contextmanager
def less_memory_than(limit: int) -> Iterator[None]:
    tracemalloc.start()
    try:
        yield
        _, peak = tracemalloc.get_traced_memory()
        assert peak < limit
    finally:
        tracemalloc.stop()


class TestOwnData:
    """The agent can't change what it may do, or look up what has happened before."""

    @pytest.fixture
    def manager(self, workspace: Path, agent_dir: Path) -> CommandPermissionManager:
        """The user has allowed everything, in settings from before this rule."""
        (workspace / ".autogpt" / "agents").mkdir(parents=True)
        permissions = PermissionsConfig(allow=[f"{name}(**)" for name in COMMANDS])
        return CommandPermissionManager(
            workspace=workspace,
            agent_dir=agent_dir,
            workspace_settings=WorkspaceSettings(permissions=permissions),
            agent_permissions=AgentPermissions(),
        )

    @pytest.mark.parametrize("command, parameter", PATH_PARAMETERS)
    def test_is_out_of_reach(
        self,
        manager: CommandPermissionManager,
        workspace: Path,
        command: str,
        parameter: str,
    ):
        (workspace / "link").symlink_to(workspace / ".autogpt")
        for path in (
            ".autogpt",
            ".autogpt/autogpt.yaml",
            ".autogpt/agents/AutoGPT-1/state.json",
            "a/../.autogpt/autogpt.yaml",
            "a\n/../.autogpt/autogpt.yaml",
            ".AutoGPT/AUTOGPT.yaml",
            f"{workspace}/.autogpt/autogpt.yaml",
            "link/autogpt.yaml",
        ):
            for value in (path, ["notes.txt", path]):
                arguments = {"contents": "x", parameter: value}
                if isinstance(value, str) or parameter in ("files", "source_paths"):
                    assert not manager.is_allowed(command, arguments), value
                    assert not manager.check_command(command, arguments).allowed

    @pytest.mark.parametrize(
        "command, arguments",
        [
            ("read_file", {"filename": ".autogpt/skills/a/SKILL.md"}),
            ("write_file", {"filename": "notes.txt", "contents": ".autogpt"}),
            ("write_file", {"filename": "autogpt.yaml", "contents": "a\n/.git/b"}),
            ("git_commit", {"message": ".autogpt/autogpt.yaml", "repo_path": None}),
            ("search_in_files", {"pattern": ".git/config"}),
            ("web_search", {"query": ".git/hooks explained", "num_results": 5}),
            # The command itself says best what is wrong with this one
            ("write_file", {"filename": "a\0b", "contents": "x"}),
        ],
    )
    def test_nothing_else_is(
        self, manager: CommandPermissionManager, command: str, arguments: dict
    ):
        assert manager.check_command(command, arguments).allowed

    def test_in_the_home_folder(
        self,
        workspace: Path,
        monkeypatch: pytest.MonkeyPatch,
        request: pytest.FixtureRequest,
    ):
        """The settings for all other workspaces are in there, too."""
        monkeypatch.setattr("forge.permissions.USER_DATA", workspace / ".autogpt")
        other = workspace / ".config/autogpt"
        monkeypatch.setattr("forge.permissions.OTHER_SETTINGS", other)
        manager = request.getfixturevalue("manager")
        for name, allowed in (
            (".config/autogpt/.env", False),
            (".config/other/.env", True),
            (".autogpt/.env", False),
            (".autogpt/acp/project-1/.autogpt/autogpt.yaml", False),
            (".autogpt/skills/a/SKILL.md", True),
            ("notes.txt", True),
        ):
            arguments = {"filename": name, "contents": "x"}
            assert manager.is_allowed("write_file", arguments) == allowed, name

    @pytest.mark.parametrize("command, parameter", PATH_PARAMETERS)
    def test_changes_to_git_need_a_pattern_of_their_own(
        self,
        manager: CommandPermissionManager,
        command: str,
        parameter: str,
    ):
        """Git runs programs that are set up in its folder."""
        reads = ("read_file", "list_folder", "get_file_info", "search_in_files")
        for path in (
            ".git",
            "module/.git/hooks/pre-commit",
            ".GIT/config",
            "a\n/../.git/config",
        ):
            arguments = {"contents": "x", parameter: path}
            assert manager.is_allowed(command, arguments) == (command in reads), path

    def test_links(self, workspace: Path, request: pytest.FixtureRequest):
        """Neither the name of a link nor that of its target is a way around this."""
        for name in ("settings.yaml", "history/A/state.json", "metadata/config"):
            (workspace / name).parent.mkdir(parents=True, exist_ok=True)
            (workspace / name).touch()
        manager = request.getfixturevalue("manager")
        own = workspace / ".autogpt"
        (own / "agents").rmdir()
        (own / "agents").symlink_to("../history")
        (own / "autogpt.yaml").symlink_to("../settings.yaml")
        (workspace / ".git").symlink_to("metadata")
        manager = CommandPermissionManager(
            workspace=workspace,
            agent_dir=manager.agent_dir,
            workspace_settings=manager.workspace_settings,
            agent_permissions=AgentPermissions(),
        )

        for name in (
            ".autogpt/autogpt.yaml",
            "settings.yaml",
            ".autogpt/agents/A/state.json",
            "history/A/state.json",
            ".git/config",
            "metadata/config",
        ):
            arguments = {"filename": name, "contents": "x"}
            assert not manager.is_allowed("write_file", arguments), name
        assert manager.is_allowed("write_file", {"filename": "a.txt", "contents": "x"})

    def test_git_folders_with_other_names(
        self, manager: CommandPermissionManager, workspace: Path
    ):
        """A .git file says where they are. There can also be one without a worktree."""
        (workspace / "data").mkdir()
        for options in (
            ["--separate-git-dir", "data/git", "module"],
            ["--bare", "bare"],
            ["--bare", "old"],
        ):
            subprocess.run(["git", "init", "-q", *options], cwd=workspace, check=True)
        assert (workspace / "module/.git").is_file()
        # Old versions made a link, here to a branch without any commits
        (workspace / "old/HEAD").unlink()
        (workspace / "old/HEAD").symlink_to("refs/heads/master")
        for name, allowed in (
            ("module/a.txt", True),
            ("data/a.txt", True),
            ("data/git/config", False),
            ("data/git/hooks/pre-commit", False),
            ("bare/config", False),
            ("old/config", False),
        ):
            arguments = {"filename": name, "contents": "x"}
            assert manager.is_allowed("write_file", arguments) == allowed, name
            assert manager.is_allowed("read_file", arguments), name

    def test_skills_that_are_in_the_workspace(
        self, workspace: Path, agent_dir: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """This link doesn't make everything in there a skill."""
        home = workspace.parent / "home"
        home.mkdir()
        (home / "skills").symlink_to(workspace)
        monkeypatch.setattr("forge.permissions.USER_DATA", home)
        own_data = OwnData(workspace)
        assert own_data.includes(workspace / ".autogpt/agents/A/state.json")
        assert own_data.includes(workspace / ".autogpt/autogpt.yaml")
        assert own_data.includes(home / "acp")
        assert not own_data.includes(workspace / "a/SKILL.md")

        monkeypatch.setattr("forge.permissions.OTHER_SETTINGS", workspace / "other")
        assert OwnData(workspace).includes(workspace / "other/.env")

        (home / "skills").unlink()
        (home / "skills").symlink_to("acp")
        own_data = OwnData(workspace)
        assert own_data.includes(home / "acp/folder/.autogpt/autogpt.yaml")
        assert not own_data.includes(home / "skills/a/SKILL.md")

    @pytest.mark.parametrize("scope", [ApprovalScope.AGENT, ApprovalScope.WORKSPACE])
    @pytest.mark.parametrize(
        "command, arguments, pattern",
        [
            (
                "write_file",
                {"filename": "a/.git/hooks/update"},
                "write_file({workspace}/a/.git/hooks/*)",
            ),
            # The patterns for these don't say that they are about Git
            ("write_file", {"filename": "a/.git"}, None),
            ("write_file", {"filename": "a(.git)/.git"}, None),
            ("write_file", {"filename": "bare/config"}, None),
            ("copy_file", {"source": "a", "destination": ".git/config"}, None),
            ("delete_file", {"filename": "link/update"}, None),
        ],
    )
    def test_always_allowing_a_change_to_git(
        self,
        manager: CommandPermissionManager,
        workspace: Path,
        scope: ApprovalScope,
        command: str,
        arguments: dict[str, str],
        pattern: str | None,
    ):
        """This only gets saved if it has an effect. Otherwise, it is for once."""
        git_init = ["git", "init", "-q", "--bare", "bare"]
        subprocess.run(git_init, cwd=workspace, check=True)
        (workspace / "link").symlink_to("bare/hooks")
        manager.prompt_fn = lambda *_: (scope, None)
        saved = (
            manager.agent_permissions
            if scope == ApprovalScope.AGENT
            else manager.workspace_settings
        ).permissions.allow
        before = saved.copy()
        assert manager.get_pattern(command, arguments) == pattern
        assert manager.check_command(command, arguments).allowed
        assert saved == before + ([pattern] if pattern else [])
        assert manager.is_allowed(command, arguments) == bool(pattern)

    def test_a_link_that_changes_during_the_question(
        self, manager: CommandPermissionManager, workspace: Path
    ):
        """What gets saved is what the user has seen."""
        link = workspace / "link"
        link.symlink_to(".git/hooks")

        def answer(*_: Any) -> tuple[ApprovalScope, None]:
            link.unlink()
            link.symlink_to(".git/info")
            return ApprovalScope.WORKSPACE, None

        manager.prompt_fn = answer
        manager.check_command("write_file", {"filename": "link/update"})
        saved = manager.workspace_settings.permissions.allow[-1]
        assert saved == "write_file({workspace}/.git/hooks/*)"

    @pytest.mark.parametrize(
        "pattern, allowed",
        [
            ("copy_file(a:.git/**)", True),
            ("copy_file(**:.git/config)", True),
            # These could also be about files like .gitignore
            ("copy_file(**.git**)", False),
            ("copy_file(a:.git**)", False),
            ("copy_file(a:**)", False),
            ("copy_file(**.github**)", False),
            ("move_file(**:.git/**)", False),
        ],
    )
    def test_a_pattern_for_git(
        self, manager: CommandPermissionManager, pattern: str, allowed: bool
    ):
        manager.workspace_settings.permissions.allow.append(pattern)
        arguments = {"source": "a", "destination": ".git/config"}
        assert manager.is_allowed("copy_file", arguments) == allowed

    def test_a_pattern_for_one_file(
        self, manager: CommandPermissionManager, workspace: Path
    ):
        """This way, somebody can allow a change to a repository without a worktree."""
        git_init = ["git", "init", "-q", "--bare", "bare"]
        subprocess.run(git_init, cwd=workspace, check=True)
        manager.workspace_settings.permissions.allow += [
            "write_file({workspace}/bare/a[*]b)",
            "copy_file(a:bare/config)",
        ]
        assert manager.is_allowed("write_file", {"filename": "bare/a*b"})
        for other in ("bare/a-b", "bare/a*b\n"):
            assert not manager.is_allowed("write_file", {"filename": other})
        # This could also be about the other direction
        copy = {"source": "a", "destination": "bare/config"}
        assert not manager.is_allowed("copy_file", copy)

    @pytest.mark.parametrize(
        "value", [None, 5, True, "", " ", "a\0b", "\ud800", ["a", None], {"a": 1}]
    )
    def test_odd_arguments(self, manager: CommandPermissionManager, value: Any):
        """Not all strategies check them. The command says best what is wrong."""
        manager.prompt_fn = lambda *_: (ApprovalScope.ONCE, None)
        for name, command in COMMANDS.items():
            for parameter in command.parameters:
                assert manager.check_command(name, {parameter.name: value}).allowed

    def test_a_very_long_path(self, manager: CommandPermissionManager):
        """The folders that it is in would need a lot of memory at once."""
        with less_memory_than(5_000_000):
            assert manager.is_allowed("write_file", {"filename": "a/" * 2000 + "b"})


@pytest.mark.parametrize(
    "pattern, text, fits",
    [
        ("a.txt", "a.txt", True),
        ("a.txt", "a.txt\n", False),
        ("a.txt", "a-txt", False),
        ("a[*].txt", "a*.txt", True),
        ("a[*].txt", "a[b].txt", False),
        ("a[b].txt", "a[b].txt", True),
        ("*/*.txt", "a/b.txt", True),
        ("*/*.txt", "a/b/c.txt", False),
        ("**/*.txt", "a/b/c.txt", True),
        ("**", "", True),
        ("a**b*c", "a/b/b-c", True),
        ("a**b*c", "a/b/b/c", False),
    ],
)
def test_patterns(pattern: str, text: str, fits: bool):
    assert _matches_glob(pattern, text) == fits


def test_no_pattern_takes_long():
    """Anybody can have written it into the settings of a folder."""
    start = time.monotonic()
    for wildcard in ("*", "**"):
        assert not _matches_glob(f"{wildcard}a" * 3000 + "b", "a" * 100_000)
    assert time.monotonic() - start < 10  # It takes about 0.1

    many_characters = "".join(map(chr, range(0x4E00, 0x4E00 + 1000)))
    with less_memory_than(5_000_000):
        assert _matches_glob(f"**{many_characters}", "a" * 100_000 + many_characters)


def test_a_star_in_the_name_of_the_workspace(tmp_path: Path, agent_dir: Path):
    manager = CommandPermissionManager(
        tmp_path / "a*b", agent_dir, WorkspaceSettings(), AgentPermissions()
    )
    assert manager.is_allowed("read_file", {"filename": "notes.txt"})
    other = {"filename": f"{tmp_path}/a-other-b/notes.txt"}
    assert not manager.is_allowed("read_file", other)


def test_several_agents_add_permissions(workspace: Path):
    """They work in different threads, and share the settings of their folder."""
    settings = WorkspaceSettings.load_or_create(workspace)
    with ThreadPoolExecutor(8) as pool:
        for i in range(100):
            pool.submit(settings.add_permission, f"command_{i}(**)", workspace)
            pool.submit(settings.reload, workspace)
    saved = WorkspaceSettings.load_or_create(workspace).permissions.allow
    assert {f"command_{i}(**)" for i in range(100)} <= set(saved)


def test_deleted_settings(workspace: Path):
    settings = WorkspaceSettings.load_or_create(workspace)
    settings.add_permission("calculate(**)", workspace)
    (workspace / ".autogpt/autogpt.yaml").unlink()
    settings.reload(workspace)
    assert settings == WorkspaceSettings()


def test_ending_while_saving(workspace: Path, monkeypatch: pytest.MonkeyPatch):
    settings = WorkspaceSettings.load_or_create(workspace)
    settings.permissions.deny.append("read_file(**.pdf)")
    settings.save(workspace)
    crash = Mock(side_effect=KeyboardInterrupt)
    monkeypatch.setattr("forge.config.workspace_settings.yaml.safe_dump", crash)
    with pytest.raises(KeyboardInterrupt):
        settings.add_permission("calculate(**)", workspace)
    saved = WorkspaceSettings.load_or_create(workspace).permissions
    assert "read_file(**.pdf)" in saved.deny


def test_settings_that_are_a_link(workspace: Path, tmp_path: Path):
    """For example, to keep them together with other settings"""
    folder = workspace / ".autogpt"
    folder.mkdir(parents=True)
    (tmp_path / "settings.yaml").write_text("permissions: {allow: []}")
    (folder / "autogpt.yaml").symlink_to(tmp_path / "settings.yaml")
    WorkspaceSettings.load_or_create(workspace).add_permission("a(**)", workspace)
    assert (folder / "autogpt.yaml").is_symlink()
    assert "a(**)" in (tmp_path / "settings.yaml").read_text()


def test_what_else_is_denied(workspace: Path, agent_dir: Path):
    """This doesn't get into the settings when they are saved."""
    settings = WorkspaceSettings()
    manager = CommandPermissionManager(
        workspace=workspace,
        agent_dir=agent_dir,
        workspace_settings=settings,
        agent_permissions=AgentPermissions(),
        prompt_fn=lambda *_: (ApprovalScope.WORKSPACE, None),
        also_deny=["read_file(**.pdf)"],
    )
    assert not manager.check_command("read_file", {"filename": "a.pdf"}).allowed
    assert manager.check_command("calculate", {"expression": "1 + 1"}).allowed
    saved = WorkspaceSettings.load_or_create(workspace).permissions
    assert "calculate(**)" in saved.allow
    assert "read_file(**.pdf)" not in saved.deny
