"""Projects: saved folders and environments for chats on a person's computer.

Every read and write is scoped to the owner, and the owner is always the
caller's own id: a project id alone never reaches a row. A project holds
paths only. Starting a chat from one finds each folder through the computer's
own folder browser (the listing a person would click through) and grants it
the way a picked folder is granted, so a project can never reach a folder the
computer does not offer to this user's account.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

from prisma.models import LocalProject as PrismaLocalProject
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.api.features.local_executor.organization import require_computers
from backend.data import db
from backend.util.json import SafeJson

from .local_executor import project_context_lines
from .local_project_types import (
    MAX_PROJECT_CONTEXT_CHARS,
    MAX_PROJECT_ENVIRONMENTS,
    MAX_PROJECT_FOLDERS,
    LocalProjectSnapshot,
    ProjectEnvironment,
    ProjectFolder,
)
from .tools.local_pc_machine import MachineControlError, machine_rpc
from .tools.local_pc_relay_protocol import RelayPresence

logger = logging.getLogger(__name__)

MAX_PROJECTS_PER_USER = 50
# A browse lists at most 1,000 entries and 200 to a page.
_MAX_PAGES = 5
# Folders deeper than this are not walked to.
_MAX_DEPTH = 40
# Codes the computer gives for a folder that moved, went away or can't be read.
MISSING_FOLDER_CODES = {"DIRECTORY_REFERENCE_INVALID", "DIRECTORY_UNAVAILABLE"}


class LocalProjectInput(BaseModel):
    """The body of a create or an update."""

    name: str = Field(min_length=1, max_length=120)
    machine_id: str = Field(
        min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$"
    )
    folders: list[ProjectFolder] = Field(min_length=1, max_length=MAX_PROJECT_FOLDERS)
    environments: list[ProjectEnvironment] = Field(
        default_factory=list, max_length=MAX_PROJECT_ENVIRONMENTS
    )

    @field_validator("name")
    @classmethod
    def _trim_name(cls, value: str) -> str:
        text = " ".join(value.split())
        if not text:
            raise ValueError("A project needs a name")
        return text

    @model_validator(mode="after")
    def _folders_and_environments_agree(self) -> "LocalProjectInput":
        paths = [folder.path for folder in self.folders]
        if len(set(paths)) != len(paths):
            raise ValueError("A folder is listed twice")
        for environment in self.environments:
            if environment.folder is not None and environment.folder not in paths:
                raise ValueError(
                    f"{environment.label}: its folder is not one of the project's"
                )
        # What the chat's prompt would carry, with every folder unavailable.
        size = sum(
            len(line) + 1
            for line in project_context_lines(
                LocalProjectSnapshot(
                    project_id="-",
                    name=self.name,
                    environments=self.environments,
                    missing_folders=paths,
                )
            )
        )
        if size > MAX_PROJECT_CONTEXT_CHARS:
            raise ValueError(
                "This project has too much text in its environments. Shorten "
                "the notes, commands or paths."
            )
        return self


class LocalProject(BaseModel):
    id: str
    name: str
    machine_id: str
    folders: list[ProjectFolder]
    environments: list[ProjectEnvironment]
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_row(cls, row: PrismaLocalProject) -> "LocalProject":
        return cls(
            id=row.id,
            name=row.name,
            machine_id=row.machineId,
            folders=[ProjectFolder.model_validate(f) for f in _rows(row.folders)],
            environments=[
                ProjectEnvironment.model_validate(e) for e in _rows(row.environments)
            ],
            created_at=row.createdAt,
            updated_at=row.updatedAt,
        )

    def snapshot(self, missing_folders: list[str]) -> LocalProjectSnapshot:
        return LocalProjectSnapshot(
            project_id=self.id,
            name=self.name,
            environments=list(self.environments),
            missing_folders=missing_folders,
        )


def _rows(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _payload(data: LocalProjectInput) -> dict[str, Any]:
    return {
        "name": data.name,
        "machineId": data.machine_id,
        "folders": SafeJson([f.model_dump() for f in data.folders]),
        "environments": SafeJson([e.model_dump() for e in data.environments]),
    }


class TooManyProjectsError(ValueError):
    pass


async def list_projects(user_id: str) -> list[LocalProject]:
    rows = await PrismaLocalProject.prisma().find_many(
        where={"userId": user_id}, order={"name": "asc"}
    )
    return [LocalProject.from_row(row) for row in rows]


async def get_project(user_id: str, project_id: str) -> LocalProject | None:
    """The project, or None when it is not this user's."""
    row = await PrismaLocalProject.prisma().find_first(
        where={"id": project_id, "userId": user_id}
    )
    return LocalProject.from_row(row) if row else None


async def create_project(user_id: str, data: LocalProjectInput) -> LocalProject:
    # The count and the insert run under one per-user lock, so two creates that
    # both read one below the cap cannot both insert.
    async with db.transaction() as tx:
        # execute_raw, not query_raw: pg_advisory_xact_lock returns void.
        await tx.execute_raw(
            "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
            f"local-projects:{user_id}",
        )
        existing = await PrismaLocalProject.prisma(tx).count(where={"userId": user_id})
        if existing >= MAX_PROJECTS_PER_USER:
            raise TooManyProjectsError(
                f"You can keep up to {MAX_PROJECTS_PER_USER} projects. Delete one first."
            )
        row = await PrismaLocalProject.prisma(tx).create(
            data={"userId": user_id, **_payload(data)}  # type: ignore[typeddict-item]
        )
    return LocalProject.from_row(row)


async def update_project(
    user_id: str, project_id: str, data: LocalProjectInput
) -> LocalProject | None:
    """Replace the project's contents, or None when it is not this user's."""
    changed = await PrismaLocalProject.prisma().update_many(
        where={"id": project_id, "userId": user_id},
        data=_payload(data),  # type: ignore[arg-type]
    )
    if not changed:
        return None
    return await get_project(user_id, project_id)


async def delete_project(user_id: str, project_id: str) -> bool:
    removed = await PrismaLocalProject.prisma().delete_many(
        where={"id": project_id, "userId": user_id}
    )
    return bool(removed)


# ---- Finding a project's folders on the computer ---- #


class FoundFolder(BaseModel):
    """A saved folder, found in a browse of the computer."""

    model_config = ConfigDict(frozen=True)

    path: str
    browse_id: str
    directory_ref: str


def _as_path(value: str) -> PurePosixPath | PureWindowsPath:
    """The path in the syntax of the computer that reported it.

    A path from a POSIX computer starts with a slash, and a backslash in it is
    an ordinary character. Anything else (a drive letter, a UNC share) is a
    Windows path.
    """
    return PurePosixPath(value) if value.startswith("/") else PureWindowsPath(value)


def same_path(a: str, b: str) -> bool:
    left, right = _as_path(a), _as_path(b)
    return type(left) is type(right) and left == right


def is_inside(parent: str, child: str) -> bool:
    """Whether *child* is somewhere below *parent* (not the same folder)."""
    outer, inner = _as_path(parent), _as_path(child)
    if type(outer) is not type(inner):
        return False
    # Compare the leading parts. ``outer in inner.parents`` builds every
    # ancestor of the child, which is quadratic in the path's depth.
    depth = len(outer.parts)
    # The prefix is rebuilt as a path, so a Windows path still compares
    # without regard to case.
    return len(inner.parts) > depth and type(inner)(*inner.parts[:depth]) == outer


def _exactly_same(a: str, b: str) -> bool:
    return same_path(a, b) and _as_path(a).parts == _as_path(b).parts


def _exactly_inside(parent: str, child: str) -> bool:
    outer, inner = _as_path(parent), _as_path(child)
    return is_inside(parent, child) and inner.parts[: len(outer.parts)] == outer.parts


def _pick(
    entries: list[dict[str, Any]],
    path: str,
    related: Any,
    exactly_related: Any,
) -> list[dict[str, Any]]:
    """The entries related to *path*, taking the exact spelling when there is
    one. A Windows path compares without regard to case, but the browser keeps
    names that differ only by case apart, so the first loose match is never
    taken for the one the project saved: loose matches count only when they
    are one folder."""
    loose = [e for e in entries if related(e["path"], path)]
    exact = [e for e in loose if exactly_related(e["path"], path)]
    if exact:
        return exact
    if not loose:
        return []
    deepest = max(len(_as_path(e["path"]).parts) for e in loose)
    nearest = [e for e in loose if len(_as_path(e["path"]).parts) == deepest]
    return nearest if len({_as_path(e["path"]).parts for e in nearest}) == 1 else []


async def _entries(
    presence: RelayPresence,
    browse_id: str | None,
    directory_ref: str | None,
) -> tuple[str, list[dict[str, Any]]]:
    """Every entry of one folder in the computer's browser, and the browse id."""
    payload: dict[str, Any] = {}
    if browse_id is not None:
        payload = {"browse_id": browse_id, "directory_ref": directory_ref}
    entries: list[dict[str, Any]] = []
    current_browse = browse_id or ""
    for _ in range(_MAX_PAGES):
        message = await machine_rpc(presence, "DIRECTORY_LIST_REQUEST", payload)
        page = message["payload"]
        current_browse = page["browse_id"]
        entries.extend(page.get("entries") or [])
        cursor = page.get("next_cursor")
        # The root listing has no reference to carry a cursor with, so only a
        # folder below the roots is paged.
        if not cursor or directory_ref is None:
            break
        payload = {
            "browse_id": current_browse,
            "directory_ref": directory_ref,
            "cursor": cursor,
        }
    return current_browse, entries


async def find_folder(presence: RelayPresence, path: str) -> FoundFolder | None:
    """Walk the computer's folder browser down to *path*.

    Returns None when the folder is not there: moved, deleted, not readable by
    this account, or past what one browse lists. Only the computer's own
    listing is trusted, so a path the account can't browse to is never found.
    """
    browse_id, entries = await _entries(presence, None, None)
    for _ in range(_MAX_DEPTH):
        same = _pick(entries, path, same_path, _exactly_same)
        if same:
            return FoundFolder(
                path=same[0]["path"],
                browse_id=browse_id,
                directory_ref=same[0]["directory_ref"],
            )
        ancestors = _pick(entries, path, is_inside, _exactly_inside)
        if not ancestors:
            return None
        deepest = max(ancestors, key=lambda e: len(_as_path(e["path"]).parts))
        try:
            browse_id, entries = await _entries(
                presence, browse_id, deepest["directory_ref"]
            )
        except MachineControlError as exc:
            if exc.code in MISSING_FOLDER_CODES:
                return None
            raise
    return None


async def find_project_folders(
    presence: RelayPresence,
    folders: list[ProjectFolder],
    *,
    organization_id: str | None,
) -> tuple[list[FoundFolder], list[str]]:
    """The folders the computer can open, and the paths it cannot.

    *organization_id* is the chat's: it is asked before the computer is.
    """
    await require_computers(organization_id)
    found: list[FoundFolder] = []
    missing: list[str] = []
    for folder in folders:
        try:
            result = await find_folder(presence, folder.path)
        except MachineControlError as exc:
            if exc.code not in MISSING_FOLDER_CODES:
                raise
            result = None
        if result is None:
            missing.append(folder.path)
        # Two saved spellings can be one folder, which a chat holds once. Both
        # then carry the computer's own path for it.
        elif all(result.path != other.path for other in found):
            found.append(result)
    return found, missing
