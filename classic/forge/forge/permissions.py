"""Permission management for agent command execution."""

from __future__ import annotations

import os
import re
from enum import Enum
from functools import lru_cache
from itertools import chain
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Iterable

from forge.config.workspace_settings import AgentPermissions, WorkspaceSettings
from forge.utils.const import FINISH_COMMAND

FILE_COMMANDS = (
    "read_file",
    "write_file",
    "write_to_file",
    "create_file",
    "list_folder",
)
"""Commands whose patterns are about the path of a file or folder."""

READING_COMMANDS = ("read_file", "list_folder", "get_file_info", "search_in_files")

PATH_ARGUMENTS = {
    "archive_path",
    "clone_path",
    "destination",
    "directory",
    "file",
    "file_path",
    "filename",
    "files",
    "folder",
    "output_path",
    "path",
    "repo_path",
    "source",
    "source_paths",
    "working_dir",
}
"""The arguments of all commands that say which files or folders to use."""

USER_DATA = Path.home() / ".autogpt"
"""Has settings for all workspaces, which matters if the home folder is one, too."""
OTHER_SETTINGS = Path.home() / ".config" / "autogpt"
"""The other place where users can have such settings"""


class ApprovalScope(str, Enum):
    """Scope of permission approval."""

    ONCE = "once"  # Allow this one time only (not saved)
    AGENT = "agent"  # Always allow for this agent
    WORKSPACE = "workspace"  # Always allow for all agents
    DENY = "deny"  # Deny this command


class UserFeedbackProvided(Exception):
    """Raised when user provides feedback instead of approving/denying a command.

    This exception should be caught by the main loop to pass feedback to the agent
    via do_not_execute() instead of executing the command.
    """

    def __init__(self, feedback: str):
        self.feedback = feedback
        super().__init__(f"User provided feedback: {feedback}")


class PermissionCheckResult:
    """Result of a permission check.

    Attributes:
        allowed: Whether the command is allowed to execute.
        scope: The scope of the permission decision.
        feedback: Optional user feedback provided along with the decision.
    """

    __slots__ = ("allowed", "scope", "feedback")

    def __init__(
        self,
        allowed: bool,
        scope: ApprovalScope,
        feedback: str | None = None,
    ):
        self.allowed = allowed
        self.scope = scope
        self.feedback = feedback


class OwnData:
    """The files that say what the agent may do, and what has happened.

    Commands that work with files can't use them, whatever the lists of permissions say.
    Otherwise, the agent could change those lists. This can't limit shell commands and
    code, which the user has to allow with that in mind.
    """

    def __init__(self, workspace: Path):
        def find(path: Path) -> set[Path]:
            return set(map(_fold, locate(path)))

        folder = workspace / ".autogpt"
        self._paths = find(folder) | find(folder / "autogpt.yaml")
        self._folders = find(folder / "agents") | find(OTHER_SETTINGS)
        self._user_data = find(USER_DATA)
        # If this is a link, it must not open something else in the same folder
        self._skills = {path / "skills" for path in self._user_data} | {
            path
            for path in find(USER_DATA / "skills")
            if not any(map(path.is_relative_to, self._user_data))
        }

    def includes(self, path: Path) -> bool:
        """Whether a path belongs to it. This doesn't follow links, see `locate`."""
        path = _fold(path)
        return (
            path in self._paths
            or any(map(path.is_relative_to, self._folders))
            or any(map(path.is_relative_to, self._user_data))
            and not any(map(path.is_relative_to, self._skills))
        )


class GitData:
    """The .git folders, with everything in them.

    Git runs programs that are set up there. So allowing the agent to change other files
    doesn't include that, unless the user or a pattern says so.
    """

    def __init__(self, workspace: Path):
        # This can be a link
        self._folder = _fold(_resolve(workspace / ".git"))

    def includes(self, path: Path) -> bool:
        """Whether a full path belongs to it. This doesn't follow links, see `locate`.

        A link or a .git file can say that such a folder is somewhere else, and there it
        can have any name.
        """
        return (
            self.is_named_in(path)
            or _fold(path).is_relative_to(self._folder)
            or any(map(self._is_git_folder, chain([path], path.parents)))
        )

    @staticmethod
    def is_named_in(path: Path) -> bool:
        return any(part.rstrip(". ") == ".git" for part in _fold(path).parts)

    @staticmethod
    def _is_git_folder(path: Path) -> bool:
        """Check this like Git itself, for which HEAD can be a link to nothing yet."""
        return (
            os.path.lexists(os.path.join(path, "HEAD"))
            and os.path.isdir(os.path.join(path, "objects"))
            and os.path.isdir(os.path.join(path, "refs"))
        )


class CommandPermissionManager:
    """Manages layered permissions for agent command execution.

    Check order (first match wins):
    1. The agent's own data → block
    2. Agent deny list → block
    3. Workspace deny list → block
    4. Agent allow list → allow
    5. Workspace allow list → allow
    6. No match → prompt user
    """

    def __init__(
        self,
        workspace: Path,
        agent_dir: Path,
        workspace_settings: WorkspaceSettings,
        agent_permissions: AgentPermissions,
        prompt_fn: (
            Callable[[str, str, dict], tuple[ApprovalScope, str | None]] | None
        ) = None,
        on_auto_approve: Callable[[str, str, dict, ApprovalScope], None] | None = None,
        settings_dir: Path | None = None,
        also_deny: Iterable[str] = (),
    ):
        """Initialize the permission manager.

        Args:
            workspace: Path to the workspace directory.
            agent_dir: Path to the agent's data directory.
            workspace_settings: Workspace-level permission settings.
            agent_permissions: Agent-specific permission settings.
            prompt_fn: Callback to prompt user for permission.
                Takes (command_name, args_str, arguments) and returns
                (ApprovalScope, feedback) tuple.
            on_auto_approve: Callback fired when a command is auto-approved
                from the allow lists (not prompted). Takes (command_name,
                args_str, arguments, scope).
            settings_dir: Where to save the workspace settings, if not in the
                workspace.
            also_deny: Patterns to deny that are not in the settings.
        """
        self.workspace = workspace.resolve()
        self.settings_dir = settings_dir or self.workspace
        self.agent_dir = agent_dir
        self.workspace_settings = workspace_settings
        self.agent_permissions = agent_permissions
        self.prompt_fn = prompt_fn
        self.on_auto_approve = on_auto_approve
        self.also_deny = list(also_deny)
        self._own_data = OwnData(self.workspace)
        self._git_data = GitData(self.workspace)
        self._session_denied: set[str] = set()

    def check_command(
        self, command_name: str, arguments: dict[str, Any]
    ) -> PermissionCheckResult:
        """Check if command execution is allowed. Prompts if needed.

        Args:
            command_name: Name of the command to check.
            arguments: Command arguments.

        Returns:
            PermissionCheckResult with allowed status, scope, and optional feedback.
        """
        args_str = self._format_args(command_name, arguments)
        perm_string = f"{command_name}({args_str})"

        listed = self._check_lists(command_name, args_str, arguments)
        if listed:
            if listed.allowed and self.on_auto_approve:
                self.on_auto_approve(command_name, args_str, arguments, listed.scope)
            return listed

        # Check session denials
        if perm_string in self._session_denied:
            return PermissionCheckResult(False, ApprovalScope.DENY)

        # Prompt user
        if self.prompt_fn is None:
            return PermissionCheckResult(False, ApprovalScope.DENY)

        pattern = self.get_pattern(command_name, arguments)
        scope, feedback = self.prompt_fn(command_name, args_str, arguments)

        if not pattern and scope in (ApprovalScope.WORKSPACE, ApprovalScope.AGENT):
            scope = ApprovalScope.ONCE

        if scope == ApprovalScope.ONCE:
            # Allow this one time only, don't save anywhere
            return PermissionCheckResult(True, ApprovalScope.ONCE, feedback)
        elif scope == ApprovalScope.WORKSPACE and pattern:
            self.workspace_settings.add_permission(pattern, self.settings_dir)
            return PermissionCheckResult(True, ApprovalScope.WORKSPACE, feedback)
        elif scope == ApprovalScope.AGENT and pattern:
            self.agent_permissions.add_permission(pattern, self.agent_dir)
            return PermissionCheckResult(True, ApprovalScope.AGENT, feedback)
        else:
            # Denied - feedback goes to agent instead of execution
            self._session_denied.add(perm_string)
            return PermissionCheckResult(False, ApprovalScope.DENY, feedback)

    def forget_denials(self) -> None:
        """Ask again about commands that the user has denied before."""
        self._session_denied.clear()

    def is_allowed(self, command_name: str, arguments: dict[str, Any]) -> bool:
        """Whether a command can be used without asking the user."""
        args_str = self._format_args(command_name, arguments)
        listed = self._check_lists(command_name, args_str, arguments)
        return listed is not None and listed.allowed

    def _check_lists(
        self, command_name: str, args_str: str, arguments: dict[str, Any]
    ) -> PermissionCheckResult | None:
        """Look a command up in the saved permissions. A deny list always wins."""
        paths = self._get_paths(arguments)
        if any(map(self._own_data.includes, paths)):
            return PermissionCheckResult(False, ApprovalScope.DENY)
        changes_git = self._changes_git(command_name, paths)

        agent = self.agent_permissions.permissions
        workspace = self.workspace_settings.permissions
        for patterns, scope in (
            (agent.deny, ApprovalScope.DENY),
            (workspace.deny, ApprovalScope.DENY),
            (self.also_deny, ApprovalScope.DENY),
            (agent.allow, ApprovalScope.AGENT),
            (workspace.allow, ApprovalScope.WORKSPACE),
        ):
            allowed = scope != ApprovalScope.DENY
            if allowed and changes_git:
                patterns = list(filter(_may_change_git, patterns))
            if self._matches_patterns(command_name, args_str, patterns):
                return PermissionCheckResult(allowed, scope)
        return None

    def _get_paths(self, arguments: dict[str, Any]) -> set[Path]:
        """Get the files and folders that a command is about."""
        paths: list[Any] = []
        for name in PATH_ARGUMENTS & arguments.keys():
            value = arguments[name]
            paths += value if isinstance(value, list) else [value]
        return set().union(*(locate(self.workspace / str(p)) for p in paths if p))

    def _changes_git(self, command_name: str, paths: set[Path]) -> bool:
        return command_name not in READING_COMMANDS and any(
            map(self._git_data.includes, paths)
        )

    def get_allowed_commands(self) -> list[str]:
        """Names of the commands on the allow lists, whatever arguments they allow"""
        patterns = (
            self.agent_permissions.permissions.allow
            + self.workspace_settings.permissions.allow
        )
        return sorted({pattern.split("(")[0] for pattern in patterns})

    def _format_args(self, command_name: str, arguments: dict[str, Any]) -> str:
        """Format command arguments for pattern matching.

        Args:
            command_name: Name of the command.
            arguments: Command arguments dict.

        Returns:
            Formatted arguments string.
        """
        # For file operations, use the resolved file path for symlink handling
        if command_name in FILE_COMMANDS:
            path = (
                arguments.get("filename")
                or arguments.get("folder")
                or arguments.get("path")
                # No folder means the workspace itself
                or ("." if command_name == "list_folder" else "")
            )
            if path:
                return _resolve(self.workspace / path).as_posix()
            return ""

        # For shell commands, format as "executable:args" (first word is executable)
        if command_name in ("execute_shell", "execute_python"):
            cmd = arguments.get("command_line") or arguments.get("code") or ""
            if not cmd:
                return ""
            parts = str(cmd).split(maxsplit=1)
            if len(parts) == 2:
                return f"{parts[0]}:{parts[1]}"
            return f"{parts[0]}:"

        # For web operations
        if command_name == "web_search":
            query = arguments.get("query", "")
            return str(query)
        if command_name == "read_webpage":
            url = arguments.get("url", "")
            return str(url)

        # Generic: join all argument values
        if arguments:
            return ":".join(str(v) for v in arguments.values())
        return "*"

    def _matches_patterns(self, cmd: str, args: str, patterns: list[str]) -> bool:
        """Check if command matches any pattern in the list.

        Args:
            cmd: Command name.
            args: Formatted arguments string.
            patterns: List of permission patterns.

        Returns:
            True if any pattern matches.
        """
        for pattern in patterns:
            if self._pattern_matches(pattern, cmd, args):
                return True
        return False

    def _pattern_matches(self, pattern: str, cmd: str, args: str) -> bool:
        """Check if a single pattern matches the command.

        Args:
            pattern: Permission pattern like "command_name(glob_pattern)".
            cmd: Command name.
            args: Formatted arguments string.

        Returns:
            True if pattern matches.
        """
        # Parse pattern: command_name(args_pattern)
        match = re.match(r"^(\w+)\((.+)\)$", pattern)
        if not match:
            return False

        pattern_cmd, args_pattern = match.groups()

        # Command name must match
        if pattern_cmd != cmd:
            return False

        # The reason to finish is prose, in which a slash doesn't mean anything
        if cmd == FINISH_COMMAND and args_pattern == "*":
            return True

        # Expand {workspace} placeholder. A star in its name is not a wildcard.
        workspace = str(self.workspace).replace("*", "[*]")
        args_pattern = args_pattern.replace("{workspace}", workspace)
        if cmd in FILE_COMMANDS and isinstance(self.workspace, PureWindowsPath):
            # Compare with forward slashes, like the wildcards
            args_pattern = args_pattern.replace("\\", "/")

        candidates = {args}
        if cmd not in FILE_COMMANDS:
            # A line break at the end makes it another file, but not another command
            candidates.add(args.removesuffix("\n"))
        # `folder/**` covers the folder itself, and `https://site/**` its home page
        if cmd in ("list_folder", "read_webpage"):
            candidates.add(f"{args}/")

        return any(_matches_glob(args_pattern, c) for c in candidates)

    def get_pattern(self, command_name: str, arguments: dict[str, Any]) -> str | None:
        """Get the pattern to allow if the user always approves a command like this.

        There is none for most changes to a .git folder, because it wouldn't include
        them. See GitData.
        """
        args_str = self._format_args(command_name, arguments)
        pattern = self.generalize_pattern(command_name, args_str)
        changes_git = self._changes_git(command_name, self._get_paths(arguments))
        return None if changes_git and not _names_git(pattern) else pattern

    def generalize_pattern(self, command_name: str, args_str: str) -> str:
        """Get the pattern for a command and others like it.

        Args:
            command_name: Name of the command.
            args_str: Formatted arguments string.

        Returns:
            Generalized permission pattern.
        """
        # A star in a name is not a wildcard
        args_str = args_str.replace("*", "[*]")

        if command_name in FILE_COMMANDS:
            path = Path(args_str)
            # If within workspace, use {workspace} placeholder
            in_workspace = path.is_relative_to(self.workspace)
            if in_workspace:
                path = "{workspace}" / path.relative_to(self.workspace)
            if command_name == "list_folder":
                # Listing is recursive, so this shows nothing that wasn't approved
                path = path / "**"
            elif in_workspace:
                # Generalize to the files next to it
                path = path.parent / "*"
            return f"{command_name}({path.as_posix()})"

        # For shell commands, use executable:** pattern
        if command_name in ("execute_shell", "execute_python"):
            # args_str is in format "executable:args", extract executable
            if ":" in args_str:
                executable = args_str.split(":", 1)[0]
                return f"{command_name}({executable}:**)"
            return f"{command_name}(*)"

        # For web operations
        if command_name == "web_search":
            return "web_search(**)"
        if command_name == "read_webpage":
            # Generalize to the pages of the same site
            match = re.match(r"https?://[^/]+", args_str)
            if match:
                return f"read_webpage({match.group()}/**)"
            # Without http(s) there is no site to generalize to
            return f"read_webpage({args_str})"

        # Generic: use ** wildcard to match any arguments including those with /
        return f"{command_name}(**)"


def _may_change_git(pattern: str) -> bool:
    """Whether a pattern names a .git folder, or only one file."""
    command, _, args = pattern.partition("(")
    only_one = command in FILE_COMMANDS and "*" not in args.replace("[*]", "")
    return only_one or _names_git(pattern)


def _names_git(pattern: str) -> bool:
    """Whether a path in a pattern has a folder or a file with the name .git."""
    command, _, args = pattern.casefold().removesuffix(")").partition("(")
    paths = [args] if command in FILE_COMMANDS else args.split(":")
    return any(".git" in Path(path).parts for path in paths)


def _matches_glob(pattern: str, text: str) -> bool:
    """Check if all of a text fits a pattern.

    ** is for anything, also slashes and line breaks. * is for anything but slashes, and
    [*] is for a star.

    This goes through the pattern once, and notes up to which places the text fits so
    far, as the bits of one number. So every pattern is quick to check. That matters
    because anybody can have written it into the settings of a folder.
    """
    size = len(text)

    @lru_cache(maxsize=100)
    def find(char: str) -> int:
        """Mark where a character is in the text. The lowest bit is for its start."""
        marks = "1".join("0" * len(others) for others in text.split(char))
        return int(marks[::-1] or "0", 2)

    ends = 1
    for part in re.findall(r"\[\*\]|\*\*|.", pattern, re.DOTALL):
        if part == "**":
            # All places from the first one on
            ends = (1 << (size + 1)) - (ends & -ends)
        elif part == "*":
            # In the sum, each place has a carry that gets as far as the next slash
            others = ((1 << size) - 1) & ~find("/")
            ends |= ((ends & others) + others) ^ others
        else:
            ends = (ends & find("*" if part == "[*]" else part)) << 1
        if not ends:
            return False
    return ends >> size == 1


def _resolve(path: Path) -> Path:
    try:
        return path.resolve()
    except (OSError, RuntimeError, ValueError):
        return path.absolute()  # There can't be such a file, so no command can use it


def _fold(path: Path) -> Path:
    """Make paths comparable, also in file systems that ignore case."""
    return Path(path.as_posix().casefold())


def locate(path: Path) -> set[Path]:
    """Get where a path leads: by its name, and if one follows the links in it."""
    return {Path(os.path.normpath(path)), _resolve(path)}
