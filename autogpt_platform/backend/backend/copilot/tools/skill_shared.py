"""The shared-file library: one copy in an owner's ``_shared/`` folder that
several of that owner's skills point at. What the Skills panel manages, and the
carrying of those files along when a skill is copied to an expert.

This module and :mod:`backend.copilot.tools.skills` import each other. Each
reaches into the other only at call time, through the module name: keep it that
way (no ``from ...skills import name``, nothing from it at class or def time).
"""

from __future__ import annotations

import asyncio
import logging
import posixpath
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from typing import Any, NamedTuple

from pydantic import BaseModel

from backend.copilot.learning.content_checks import check_skill_bundle
from backend.copilot.tools import skills
from backend.data.workspace_scope import WorkspaceScope
from backend.executor.cluster_lock import AsyncClusterLock
from backend.util.dropped_cancel import raise_a_dropped_cancel
from backend.util.workspace import WorkspaceManager
from backend.util.workspace_storage import compute_file_checksum

logger = logging.getLogger(__name__)


class SharedFileInUseError(Exception):
    """A shared file cannot be deleted while skills still point at it."""

    def __init__(self, path: str, used_by: list[str]) -> None:
        super().__init__(
            f"'{path}' is used by {', '.join(used_by)}; remove the references to "
            "it from those skills first"
        )
        self.path = path
        self.skills = used_by


class SharedUsageUnavailableError(Exception):
    """Which skills use the shared files could not be worked out, so a delete
    cannot tell an unused file from one a skill still needs."""


class StoredSharedFile(BaseModel):
    """A shared file as written: its path under the shared folder (the path a
    skill lists it by) and its size."""

    path: str
    size_bytes: int
    is_executable: bool = False


class SharedFile(StoredSharedFile):
    """A shared file as the library lists it, with the skills that use it."""

    used_by: list[str] = []


class _CarriedFile(NamedTuple):
    path: str
    content: bytes
    is_executable: bool


async def list_shared_files(
    user_id: str,
    *,
    expert_id: str | None = None,
    scope: WorkspaceScope | None = None,
    organization_id: str | None = None,
) -> list[SharedFile]:
    """Every shared file of one owner, with the skills that use each."""
    manager, _ = await _shared_registry(user_id, expert_id, scope, organization_id)
    prefix = f"{skills.shared_folder(expert_id)}/"
    listed = await skills._list_shared_folder(manager, expert_id)
    # Usage can mean reading skills, so it is skipped with nothing to report on.
    usage = await _shared_usage(manager, expert_id, strict=False) if listed else {}
    files = [
        SharedFile(
            path=f.path[len(prefix) :],
            size_bytes=f.size_bytes,
            is_executable=f.is_executable,
            used_by=_skills_using(usage, f.path[len(prefix) :]),
        )
        for f in listed
        if f.path.startswith(prefix)
    ]
    return sorted(files, key=lambda f: f.path)


async def store_shared_file(
    user_id: str,
    path: str,
    content: bytes,
    *,
    is_executable: bool = False,
    expert_id: str | None = None,
    scope: WorkspaceScope | None = None,
    organization_id: str | None = None,
) -> StoredSharedFile:
    """Create or replace one shared file; every skill that lists it sees the new
    content on its next load.

    Who uses it is not worked out here: that can read every skill, and
    :func:`list_shared_files` reports it.

    Raises :class:`SkillPackageError` for a bad path or a size or count over the
    limits (``over_limit`` for the latter), ``ValueError`` when the content
    carries a secret the skill content checks refuse, and
    :class:`SkillWriteLockError` when the write could not be ordered with other
    changes to the owner's skills. Virus-scan errors propagate.
    """
    await _check_shared_content(path, content)
    manager, organization_id = await _shared_registry(
        user_id, expert_id, scope, organization_id
    )
    async with _owner_write_lock(
        user_id,
        expert_id,
        organization_id,
        "could not order the write with other changes to these skills; try again",
    ) as lock:
        return await _replace_shared_file(
            manager, expert_id, lock, path, content, is_executable=is_executable
        )


async def delete_shared_file(
    user_id: str,
    path: str,
    *,
    expert_id: str | None = None,
    scope: WorkspaceScope | None = None,
    organization_id: str | None = None,
) -> str:
    """Delete one shared file, unless a skill still lists it.

    Blocked rather than left dangling: a skill pointing at a deleted file
    would refuse to load. Raises :class:`SharedFileInUseError` naming the
    skills, :class:`SkillNotFoundError` for a file that is not there, and
    :class:`SkillWriteLockError` when the delete could not be ordered with
    skill writes (which is what keeps a skill from being saved against the
    file while it goes), and :class:`SharedUsageUnavailableError` when a
    skill's references could not be read, so use cannot be ruled out.
    """
    error = skills._package_path_error(path)
    if error:
        raise skills.SkillPackageError(error)
    manager, organization_id = await _shared_registry(
        user_id, expert_id, scope, organization_id
    )
    async with _owner_write_lock(
        user_id,
        expert_id,
        organization_id,
        "could not order the delete with other changes to these skills; try again",
    ):
        info = await manager.get_file_info_by_path(
            f"{skills.shared_folder(expert_id)}/{path}"
        )
        if info is None:
            raise skills.SkillNotFoundError(f"Shared file '{path}' not found")
        users = _skills_using(await _shared_usage(manager, expert_id), path)
        if users:
            raise SharedFileInUseError(path, users)
        await manager.delete_file(info.id)
    return path


async def refs_to_carry(
    manager: WorkspaceManager, extra: Mapping[str, Any], body: str
) -> tuple[str, ...]:
    """The user's shared files a skill needs beside it under another owner.

    A ``../_shared/`` body takes the whole personal folder. That is safe only
    because a copy target is the user's own private expert, which
    ``resolve_skill_registry_scope`` enforces; widening that must narrow this.
    """
    refs = skills.shared_refs(extra)
    if not skills.uses_shared_folder(body):
        return refs
    prefix = f"{skills.shared_folder(None)}/"
    stored = await skills._list_shared_folder(manager, None)
    return tuple(dict.fromkeys((*refs, *(f.path[len(prefix) :] for f in stored))))


async def copy_shared_files(
    user_id: str,
    expert_id: str,
    manager: WorkspaceManager,
    refs: Sequence[str],
    *,
    added: dict[str, str],
    organization_id: str | None,
) -> None:
    """Give *expert_id* the shared files a skill being copied to it points at.

    A file the expert already has with the same content is kept. One with
    different content is never overwritten, since other skills of that expert
    may use it: the copy is refused instead of binding the skill to it.

    Each file written is recorded in *added* as path to checksum, so a copy
    refused later can take it away again.
    """
    if not refs:
        return
    try:
        sources = await skills._resolve_shared_refs(manager, None, refs)
    except skills.SharedFilesMissingError as exc:
        raise skills.SkillPackageError(
            "the skill uses shared file(s) that do not exist: "
            f"{', '.join(exc.paths)}; add them to the shared files first"
        ) from exc
    target, organization_id = await _shared_registry(
        user_id, expert_id, None, organization_id
    )
    theirs = {f.path: f for f in await _list_all_shared(target, expert_id)}
    prefix = f"{skills.shared_folder(None)}/"
    missing: list[tuple[str, skills.SkillFileInfo]] = []
    for source in sources:
        relative = source.path[len(prefix) :]
        current = theirs.get(f"{skills.shared_folder(expert_id)}/{relative}")
        if current is None:
            missing.append((relative, source))
        elif not await _same_content(manager, source, current):
            raise _different_shared_file(relative)
    if not missing:
        return
    files = await _read_carried_files(manager, missing)
    async with _owner_write_lock(
        user_id,
        expert_id,
        organization_id,
        "could not order the write with other changes to these skills; try again",
    ):
        await _add_shared_files(target, expert_id, files, added=added)


async def remove_carried_files(
    user_id: str,
    expert_id: str,
    added: Mapping[str, str],
    *,
    organization_id: str | None,
) -> None:
    """Best-effort removal of the files a refused skill copy wrote. One that
    another skill now uses, or that has been replaced since, stays.

    One lock and one look at usage for the whole batch, since that look can
    read every skill the expert has.
    """
    if not added:
        return
    try:
        manager, organization_id = await _shared_registry(
            user_id, expert_id, None, organization_id
        )
        async with _owner_write_lock(
            user_id,
            expert_id,
            organization_id,
            "could not order the delete with skill writes",
        ):
            usage = await _shared_usage(manager, expert_id)
            for relative, checksum in added.items():
                info = await manager.get_file_info_by_path(
                    f"{skills.shared_folder(expert_id)}/{relative}"
                )
                if (
                    info is not None
                    and info.checksum == checksum
                    and not _skills_using(usage, relative)
                ):
                    await manager.delete_file(info.id)
    except Exception:
        logger.warning(
            "[skills] left shared files %s after a refused copy",
            ", ".join(added),
            exc_info=True,
        )


async def _shared_registry(
    user_id: str,
    expert_id: str | None,
    scope: WorkspaceScope | None,
    organization_id: str | None,
) -> tuple[WorkspaceManager, str | None]:
    """The manager and lock organization for an owner's shared files: the ones
    skill saves use, so both see the same files and order against each other."""
    organization_id = (
        await skills.skill_learning_db().resolve_skill_registry_scope(
            user_id, expert_id, organization_id
        )
    ).organization_id
    manager = await skills._get_user_skill_manager(
        user_id, scope, organization_id=organization_id
    )
    return manager, organization_id


@asynccontextmanager
async def _owner_write_lock(
    user_id: str,
    expert_id: str | None,
    organization_id: str | None,
    refusal: str,
) -> AsyncIterator[AsyncClusterLock]:
    """The owner's skill write lock, renewed for as long as the block runs."""
    lock = await skills._acquire_skill_write_lock(
        user_id, expert_id, organization_id=organization_id
    )
    if lock is None:
        raise skills.SkillWriteLockError(refusal)
    try:
        async with _keeping_lease(lock):
            yield lock
    finally:
        await skills._release_skill_write_lock(lock, user_id)


@asynccontextmanager
async def _keeping_lease(lock: AsyncClusterLock) -> AsyncIterator[None]:
    """Renew *lock* for as long as the block runs: a virus scan can outlast
    one lease, and another writer must not get in part way through."""

    async def renew() -> None:
        while True:
            held = await lock.refresh()
            # On Python 3.11 a Redis command can drop the cancel that ends this.
            raise_a_dropped_cancel()
            if not held:
                return
            await asyncio.sleep(skills._SKILL_WRITE_LOCK_TTL_SECONDS / 3)

    task = asyncio.create_task(renew())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


async def _shared_usage(
    manager: WorkspaceManager, expert_id: str | None, *, strict: bool = True
) -> dict[str, list[str]]:
    """Shared path to the slugs of the owner's skills that list it.

    *strict* raises :class:`SharedUsageUnavailableError` when a skill's
    references cannot be read; without it that skill counts as using nothing,
    which is fine for showing usage but not for deciding a delete.
    """
    limit = asyncio.Semaphore(skills._COPY_CONCURRENCY)

    async def refs_of(row: Any, slug: str) -> tuple[str, Sequence[str]]:
        meta = row.metadata if isinstance(row.metadata, dict) else {}
        async with limit:
            refs = await _refs_for_skill_root(manager, row, meta, slug, strict=strict)
        return slug, refs

    roots = await skills._list_skill_roots(manager, skills.skill_folder(expert_id))
    # Every read settles before a failure is raised, so none outlives the
    # caller's write lock.
    found = await asyncio.gather(
        *(refs_of(row, slug) for row, slug in roots), return_exceptions=True
    )
    usage: dict[str, list[str]] = {}
    for result in found:
        if isinstance(result, BaseException):
            raise result
        slug, refs = result
        for ref in refs:
            usage.setdefault(ref, []).append(slug)
    return {ref: sorted(set(slugs)) for ref, slugs in usage.items()}


async def _refs_for_skill_root(
    manager: WorkspaceManager,
    row: Any,
    meta: Mapping[str, Any],
    slug: str,
    *,
    strict: bool = True,
) -> Sequence[str]:
    """Cached ``shared`` metadata, or the SKILL.md frontmatter when it is missing.

    A root stored before shared files existed, or a package sibling renamed
    into SKILL.md, has no ``_META_SHARED``. Loading reads the file, so delete
    must too (one blob each, until the skill is next saved).

    When the read fails, a strict caller gets
    :class:`SharedUsageUnavailableError`: treating the root as unused would let
    a delete remove a file it needs. A root whose text is not a skill lists
    nothing, as loading would fail on it anyway.
    """
    refs = meta.get(skills._META_SHARED)
    if isinstance(refs, list):
        return [ref for ref in refs if isinstance(ref, str)]
    try:
        raw = await manager.read_file(row.path)
        parsed = skills.parse_skill_markdown(raw.decode("utf-8"), fallback_name=slug)
    except UnicodeDecodeError:
        return ()  # not a skill, and retrying would never change that
    except Exception as exc:
        logger.warning(
            "[skills] failed to read shared refs from %s", row.path, exc_info=True
        )
        if strict:
            raise SharedUsageUnavailableError(
                f"Could not check whether skill '{slug}' uses shared files; try again"
            ) from exc
        return ()
    if parsed is None:
        return ()
    return skills.used_shared(parsed)


def _skills_using(usage: Mapping[str, list[str]], path: str) -> list[str]:
    """The skills using the file at *path*, by naming it or a folder above it."""
    return sorted(
        {
            slug
            for ref, slugs in usage.items()
            if path == ref or path.startswith(f"{ref}/")
            for slug in slugs
        }
    )


async def _check_shared_content(path: str, content: bytes) -> None:
    error = skills._package_file_path_error(path)
    if error:
        raise skills.SkillPackageError(error)
    if len(content) > skills.MAX_PACKAGE_FILE_BYTES:
        raise skills.SkillPackageError(
            f"file '{path}' is {len(content)} bytes; the limit is "
            f"{skills.MAX_PACKAGE_FILE_BYTES}",
            over_limit=True,
        )
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        return  # a binary asset has no text to check
    failure = await asyncio.to_thread(check_skill_bundle, {path: text})
    if failure is not None:
        raise ValueError(failure.describe())


def _check_shared_limits(count: int, total: int) -> None:
    if count > skills.MAX_SHARED_FILES:
        raise skills.SkillPackageError(
            f"the shared files are full ({skills.MAX_SHARED_FILES} files); delete "
            "one first",
            over_limit=True,
        )
    if total > skills.MAX_PACKAGE_BYTES:
        raise skills.SkillPackageError(
            f"the shared files would be {total} bytes; the limit is "
            f"{skills.MAX_PACKAGE_BYTES}",
            over_limit=True,
        )


async def _list_all_shared(
    manager: WorkspaceManager, expert_id: str | None
) -> list[skills.SkillFileInfo]:
    return await skills._list_package_files(
        manager, skills.skill_folder(expert_id), skills.SHARED_DIR, cap=None
    )


def _executable_metadata(is_executable: bool) -> dict[str, Any] | None:
    return {skills._META_EXECUTABLE: True} if is_executable else None


async def _replace_shared_file(
    manager: WorkspaceManager,
    expert_id: str | None,
    lock: AsyncClusterLock,
    path: str,
    content: bytes,
    *,
    is_executable: bool,
) -> StoredSharedFile:
    """:func:`store_shared_file` once the owner's write lock is held."""
    existing = await _list_all_shared(manager, expert_id)
    full = f"{skills.shared_folder(expert_id)}/{path}"
    replacing = next((f for f in existing if f.path == full), None)
    others = [f for f in existing if f.path != full]
    _check_shared_limits(
        len(others) + 1, sum(f.size_bytes for f in others) + len(content)
    )
    previous = await _backup(manager, full) if replacing else None
    row = await manager.write_file(
        content=content,
        filename=posixpath.basename(path),
        path=full,
        mime_type=None,
        overwrite=True,
        metadata=_executable_metadata(is_executable),
    )
    await _rollback_shared_overflow(
        manager,
        expert_id,
        lock,
        full=full,
        created=replacing is None,
        previous=previous,
        previous_meta=_executable_metadata(
            replacing is not None and replacing.is_executable
        ),
        written_checksum=row.checksum,
    )
    return StoredSharedFile(
        path=path, size_bytes=row.size_bytes, is_executable=is_executable
    )


async def _backup(manager: WorkspaceManager, full: str) -> bytes | None:
    """The bytes to restore if a replacement overflows. A blob that cannot be
    read must not stop the owner replacing it, which is how a broken shared
    file gets fixed."""
    try:
        return await manager.read_file(full)
    except Exception:
        logger.warning(
            "[skills] could not back up %s before replacing it", full, exc_info=True
        )
        return None


async def _rollback_shared_overflow(
    manager: WorkspaceManager,
    expert_id: str | None,
    lock: AsyncClusterLock,
    *,
    full: str,
    created: bool,
    previous: bytes | None,
    previous_meta: dict[str, Any] | None,
    written_checksum: str | None = None,
) -> None:
    """Undo a write that left the shared folder over its count or size cap.

    The lease can still be lost (Redis unreachable) during the virus scan
    inside ``write_file``, so a second upload can pass the same pre-write
    count. Recounting after the write and rolling this file back keeps the
    folder within the limits.

    A replaced file is only ever restored, never deleted: skills point at it.
    When it cannot be restored safely (its old bytes were unreadable, or the
    lease is gone and a later upload could be overwritten) the new write stays.

    When *written_checksum* is given and the file no longer has it, a later
    upload has replaced this write: that upload checks the limits itself, so
    nothing is deleted or restored here.
    """
    listed = await _list_all_shared(manager, expert_id)
    total = sum(f.size_bytes for f in listed)
    if len(listed) <= skills.MAX_SHARED_FILES and total <= skills.MAX_PACKAGE_BYTES:
        return
    info = await manager.get_file_info_by_path(full)
    replaced = (
        written_checksum is not None
        and info is not None
        and info.checksum != written_checksum
    )
    if not replaced:
        if created:
            # By id, so a later upload's new row is never the one removed.
            if info is not None:
                await manager.delete_file(info.id)
        elif previous is None or not await lock.refresh():
            logger.warning("[skills] kept %s over the shared-file limit", full)
            return
        else:
            await manager.write_file(
                content=previous,
                filename=posixpath.basename(full),
                path=full,
                mime_type=None,
                overwrite=True,
                metadata=previous_meta,
            )
    raise skills.SkillPackageError(
        "the shared files are over their count or size limit; try again",
        over_limit=True,
    )


async def _same_content(
    manager: WorkspaceManager,
    first: skills.SkillFileInfo,
    second: skills.SkillFileInfo,
) -> bool:
    """By checksum; a row stored without one has to be read."""
    if first.checksum and second.checksum:
        return first.checksum == second.checksum
    return await manager.read_file(first.path) == await manager.read_file(second.path)


async def _read_carried_files(
    manager: WorkspaceManager,
    sources: Sequence[tuple[str, skills.SkillFileInfo]],
) -> list[_CarriedFile]:
    """Read and check every file before any is written."""
    limit = asyncio.Semaphore(skills._COPY_CONCURRENCY)

    async def load(path: str, source: skills.SkillFileInfo) -> _CarriedFile:
        async with limit:
            content = await manager.read_file(source.path)
            await _check_shared_content(path, content)
        return _CarriedFile(path, content, source.is_executable)

    loaded = await asyncio.gather(
        *(load(path, source) for path, source in sources), return_exceptions=True
    )
    failure = next((r for r in loaded if isinstance(r, BaseException)), None)
    if failure is not None:
        raise failure
    return [f for f in loaded if isinstance(f, _CarriedFile)]


async def _add_shared_files(
    manager: WorkspaceManager,
    expert_id: str,
    files: Sequence[_CarriedFile],
    *,
    added: dict[str, str],
) -> None:
    """Write the files an expert lacks, under its write lock. Nothing is
    replaced: an upload that landed since the caller looked is kept when it is
    the same content and refuses the copy when it is not."""
    existing = await _list_all_shared(manager, expert_id)
    by_path = {f.path: f for f in existing}
    folder = skills.shared_folder(expert_id)
    new: list[_CarriedFile] = []
    for file in files:
        current = by_path.get(f"{folder}/{file.path}")
        if current is None:
            new.append(file)
        elif current.checksum != compute_file_checksum(file.content):
            raise _different_shared_file(file.path)
    _check_shared_limits(
        len(existing) + len(new),
        sum(f.size_bytes for f in existing) + sum(len(f.content) for f in new),
    )
    for file in new:
        await manager.write_file(
            content=file.content,
            filename=posixpath.basename(file.path),
            path=f"{folder}/{file.path}",
            mime_type=None,
            overwrite=False,
            metadata=_executable_metadata(file.is_executable),
        )
        added[file.path] = compute_file_checksum(file.content)
    # The lease can be lost during a virus scan; the caller removes what was
    # added when this refuses.
    listed = await _list_all_shared(manager, expert_id)
    _check_shared_limits(len(listed), sum(f.size_bytes for f in listed))


def _different_shared_file(path: str) -> Exception:
    return skills.SkillPackageError(
        f"the expert already has a different shared file '{path}'"
    )
