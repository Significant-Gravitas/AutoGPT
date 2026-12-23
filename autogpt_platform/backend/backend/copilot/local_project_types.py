"""What a project says about a person's folders and the tools in them.

A project is a saved setup for chats on the person's own computer. It names
folders by path and says where each folder's tools live (a Python virtual
environment, a package manager, a note). Nothing here grants anything: a
folder is granted on the computer, each time a chat starts from the project,
by the same browse a person would do by hand.

Environment entries are guidance the expert reads. They never hold a secret,
so a variable that looks like one is refused.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

# Most folders a project holds: a chat holds this many at most.
MAX_PROJECT_FOLDERS = 4
MAX_PROJECT_ENVIRONMENTS = 20
MAX_PROJECT_VARIABLES = 10
# Longest folder path a project keeps, in characters. Real folders are far
# shorter; the limit keeps a path comparison and the prompt block cheap.
MAX_PROJECT_PATH_CHARS = 512
# Most characters the project adds to the chat's ``<env_context>``, counted as
# rendered with every folder listed as unavailable (the longest it can be).
# The block is not shortenable, so it has to fit the after-compaction budget
# (9,500) together with the rest of the context.
MAX_PROJECT_CONTEXT_CHARS = 5_000

_SECRET_NAME = re.compile(
    r"(token|secret|passw(or)?d|passwd|api[_-]?key|private[_-]?key|credential|"
    r"auth|bearer|cookie|session[_-]?id)",
    re.IGNORECASE,
)
_VARIABLE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")

EnvironmentKind = Literal["python_venv", "package_manager", "note"]


class ProjectFolder(BaseModel):
    """A folder of a project, by the path the computer reported for it."""

    path: str = Field(min_length=1, max_length=MAX_PROJECT_PATH_CHARS)


class ProjectEnvironment(BaseModel):
    """Where a tool of the project lives and how to use it."""

    label: str = Field(min_length=1, max_length=80)
    kind: EnvironmentKind = "note"
    # The project folder this applies to; empty means the whole project.
    folder: str | None = Field(default=None, max_length=MAX_PROJECT_PATH_CHARS)
    # Where it lives: a virtual environment's folder, say.
    path: str | None = Field(default=None, max_length=MAX_PROJECT_PATH_CHARS)
    # The program to use, such as ``pnpm``, and any flags it needs.
    command: str | None = Field(default=None, max_length=300)
    flags: str | None = Field(default=None, max_length=300)
    variables: dict[str, str] = Field(default_factory=dict)
    note: str | None = Field(default=None, max_length=500)

    @field_validator("label")
    @classmethod
    def _label_is_not_blank(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("An environment needs a label")
        return text

    @field_validator("command", "flags", "note", "folder", "path")
    @classmethod
    def _one_line_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        text = value.strip()
        return text or None

    @field_validator("variables")
    @classmethod
    def _no_secrets(cls, value: dict[str, str]) -> dict[str, str]:
        if len(value) > MAX_PROJECT_VARIABLES:
            raise ValueError(f"At most {MAX_PROJECT_VARIABLES} variables")
        for name, text in value.items():
            if not _VARIABLE_NAME.match(name):
                raise ValueError(f"{name!r} is not a variable name")
            if _SECRET_NAME.search(name):
                raise ValueError(
                    f"{name} looks like a secret. Projects never hold tokens or "
                    "passwords; set it on your computer instead."
                )
            if len(text) > 300:
                raise ValueError(f"The value of {name} is too long")
        return value

    @model_validator(mode="after")
    def _says_something(self) -> "ProjectEnvironment":
        if not any((self.path, self.command, self.flags, self.variables, self.note)):
            raise ValueError("An environment needs a path, a command or a note")
        return self


class LocalProjectSnapshot(BaseModel):
    """What a chat keeps of the project it started from.

    Copied when the chat starts, so editing the project later changes the next
    chat and leaves this one alone.
    """

    project_id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=120)
    environments: list[ProjectEnvironment] = Field(default_factory=list)
    # Folders the computer could not open when the chat started; the chat
    # started with the rest.
    missing_folders: list[str] = Field(default_factory=list)


__all__ = [
    "EnvironmentKind",
    "LocalProjectSnapshot",
    "MAX_PROJECT_CONTEXT_CHARS",
    "MAX_PROJECT_ENVIRONMENTS",
    "MAX_PROJECT_FOLDERS",
    "MAX_PROJECT_PATH_CHARS",
    "ProjectEnvironment",
    "ProjectFolder",
]
