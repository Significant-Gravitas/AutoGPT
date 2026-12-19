"""Shared Local PC executor helpers."""

import unicodedata
from collections.abc import Sequence
from html import escape

from .local_project_types import LocalProjectSnapshot, ProjectEnvironment


class LocalPCExecutorMarker:
    pass


def build_local_pc_env_context(
    *,
    platform: str | None,
    arch: str | None,
    allowed_root: str | None,
    extra_roots: Sequence[str] = (),
    project: LocalProjectSnapshot | None = None,
) -> str:
    """Build the trusted prompt block without trusting shim-provided text."""
    safe_platform = _escape_context_value(platform or "unknown")
    safe_arch = _escape_context_value(arch or "unknown")
    safe_root = _escape_context_value(allowed_root or "unknown")
    return "\n".join(
        (
            "execution_environment: local_pc",
            f"platform: {safe_platform}",
            f"architecture: {safe_arch}",
            f"working_dir: {safe_root}",
            *(
                f"additional_folder: {_escape_context_value(root)}"
                for root in extra_roots
            ),
            *_project_lines(project),
            "shell_scope: real user-level machine; not limited to working_dir",
        )
    )


def _project_lines(project: LocalProjectSnapshot | None) -> list[str]:
    """Prompt lines for the project the conversation started from."""
    if project is None:
        return []
    lines = [f"project: {_escape_context_value(project.name)}"]
    lines.extend(
        f"environment: {_environment_text(environment)}"
        for environment in project.environments
    )
    lines.extend(
        f"project_folder_unavailable: {_escape_context_value(folder)}"
        for folder in project.missing_folders
    )
    return lines


def _environment_text(environment: ProjectEnvironment) -> str:
    parts = [
        f"label={environment.label}",
        f"kind={environment.kind}",
        *(
            f"{name}={value}"
            for name, value in (
                ("folder", environment.folder),
                ("path", environment.path),
                ("command", environment.command),
                ("flags", environment.flags),
                ("note", environment.note),
            )
            if value
        ),
        *(f"var {name}={value}" for name, value in environment.variables.items()),
    ]
    return _escape_context_value("; ".join(parts))


def _escape_context_value(value: str) -> str:
    single_line = "".join(
        (
            " "
            if unicodedata.category(character).startswith("C")
            or character in {"\u2028", "\u2029"}
            else character
        )
        for character in value
    )
    return escape(single_line, quote=True)
