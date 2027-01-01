"""Daily: delete the Otto session files whose chat no longer exists.

Deleting a chat deletes its session file at once (`session_files.py`), but not
always: storage can fail right then, a stopped turn that finishes after the
delete uploads its file again, and chats deleted before that existed left
theirs. This job lists `workspaces/cli-sessions/` in the private bucket, asks
the database which of those chats still exist, and deletes the files of the
others.

It deletes nothing:

- unless the database answered for every chat it listed;
- of a chat with a file from the last day, which a turn may still be writing;
- that was written again since it was listed, by a new chat with the same ID;
- when nearly every chat it listed looks gone, which means the bucket is not
  this database's;
- in a preview, whatever the setting says: its database is its own, so the
  files of every chat it has never seen would look gone.

Each run lists every session file and deletes those of at most
`MAX_DELETED_CHATS` chats; the next run carries on. It runs in the scheduler,
which has the bucket but no database connection, so it asks the database
manager. Logs carry counts only, never an ID or a file name.
"""

import asyncio
import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol

import aiohttp
from gcloud.aio import storage as async_gcs_storage
from pydantic import BaseModel

from backend.copilot.transcript import CLI_SESSION_STORAGE_PREFIX
from backend.util.clients import get_database_manager_async_client
from backend.util.settings import Config

logger = logging.getLogger(__name__)

SESSION_FILES_PREFIX = f"workspaces/{CLI_SESSION_STORAGE_PREFIX}/"
# `transcript.py` keeps only hex and hyphens in both IDs, so a name that isn't a
# whole UUID may not be its chat's ID, and is left alone.
_SESSION_FILE = re.compile(
    re.escape(SESSION_FILES_PREFIX) + r"[0-9a-fA-F-]{1,36}/"
    r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"
    r"\.(?:jsonl|meta\.json)"
)
_PREVIEW_ENVIRONMENT = re.compile(r"pr-\d+")
_PREVIEW_HOST = re.compile(r"^(?:https?://)?(?:[\w-]+-)?pr-\d+[-.]")
MIN_AGE = timedelta(days=1)
MAX_DELETED_CHATS = 5_000
IDS_PER_QUESTION = 500
# With at least this many chats listed, a run where more than this share
# looks gone is refused.
MAX_GONE_SHARE = 0.9
MIN_CHATS_FOR_SHARE = 20
_CONCURRENT_DELETES = 16
_SWITCHED_OFF = "switched off"
_IN_A_PREVIEW = "this is a preview, whose database is not the bucket's"

ExistingChats = Callable[[list[str]], Awaitable[list[str]]]


class StorageClient(Protocol):
    """The two `gcloud.aio.storage.Storage` calls the sweep makes."""

    async def list_objects(
        self, bucket: str, *, params: dict[str, str] | None = None
    ) -> dict[str, Any]: ...

    async def delete(
        self, bucket: str, object_name: str, *, params: dict[str, str] | None = None
    ) -> Any: ...


class StoredFile(BaseModel):
    name: str
    # The version that was listed: a file written again has another.
    generation: str
    updated: datetime


class SweepReport(BaseModel):
    dry_run: bool = False
    files: int = 0
    chats: int = 0
    gone: int = 0
    kept_recent: int = 0
    # Files that are gone now, and chats that have none left. In a dry run,
    # what would go.
    deleted_files: int = 0
    deleted_chats: int = 0
    # Files written again since they were listed, and so kept.
    kept_rewritten: int = 0
    # Files that failed to delete, by error type and status.
    failed: dict[str, int] = {}
    # Why the run stopped before deleting anything, if it did.
    stopped: str = ""

    def line(self) -> str:
        if self.stopped:
            return f"Session file sweep deleted nothing: {self.stopped}"
        verb = "would delete" if self.dry_run else "deleted"
        line = (
            f"Session file sweep: {self.files} files of {self.chats} chats, "
            f"{self.gone} chats gone; {verb} {self.deleted_files} files, "
            f"clearing {self.deleted_chats} chats; kept {self.kept_recent} chats "
            f"with a file from the last {MIN_AGE.days} day"
        )
        if self.kept_rewritten:
            line += f"; kept {self.kept_rewritten} files written again meanwhile"
        if self.failed:
            line += f"; {sum(self.failed.values())} files failed ({self.failed})"
        return line


def refusal(config: Config) -> str | None:
    """Why the sweep must not run here, or None when it may."""
    if config.copilot_session_file_sweep == "off":
        return _SWITCHED_OFF
    if _is_preview(config):
        return _IN_A_PREVIEW
    if not config.resolved_private_user_data_bucket:
        return "no private bucket is configured"
    return None


def _is_preview(config: Config) -> bool:
    """A preview names itself `pr-<n>` in its Sentry environment and in its own
    addresses. Any one of them is enough."""
    return bool(
        _PREVIEW_ENVIRONMENT.fullmatch(config.sentry_environment.strip().lower())
    ) or any(
        _PREVIEW_HOST.match(url.strip().lower())
        for url in (config.platform_base_url, config.frontend_base_url)
    )


async def sweep_session_files(
    config: Config | None = None,
    *,
    client: StorageClient | None = None,
    existing_chats: ExistingChats | None = None,
    now: datetime | None = None,
) -> SweepReport:
    config = config or Config()
    if reason := refusal(config):
        report = SweepReport(stopped=reason)
        _log(report)
        return report
    existing_chats = (
        existing_chats
        or get_database_manager_async_client(should_retry=False).existing_chat_ids
    )
    bucket = config.resolved_private_user_data_bucket
    dry_run = config.copilot_session_file_sweep == "dry_run"
    now = now or datetime.now(timezone.utc)
    if client is not None:
        report = await _sweep(client, bucket, existing_chats, dry_run, now)
    else:
        async with async_gcs_storage.Storage() as gcs:
            report = await _sweep(gcs, bucket, existing_chats, dry_run, now)
    _log(report)
    return report


def _log(report: SweepReport) -> None:
    """A warning when the sweep should have deleted files and didn't."""
    expected = report.stopped in ("", _SWITCHED_OFF, _IN_A_PREVIEW)
    level = logging.WARNING if report.failed or not expected else logging.INFO
    logger.log(level, report.line())


async def _sweep(
    client: StorageClient,
    bucket: str,
    existing_chats: ExistingChats,
    dry_run: bool,
    now: datetime,
) -> SweepReport:
    report = SweepReport(dry_run=dry_run)
    asked: set[str] = set()
    # Of the gone chats only, so a long listing isn't held in memory.
    files_by_chat: dict[str, list[StoredFile]] = {}
    try:
        async for page in _pages(client, bucket):
            report.files += len(page)
            new = {chat_id for chat_id, _ in page} - asked
            asked |= new
            for chat_id in await _gone_chats(sorted(new), existing_chats):
                files_by_chat[chat_id] = []
            for chat_id, file in page:
                if chat_id in files_by_chat:
                    files_by_chat[chat_id].append(file)
    except _Stopped as e:
        report.stopped = str(e)
        return report
    report.chats, report.gone = len(asked), len(files_by_chat)
    if report.chats >= MIN_CHATS_FOR_SHARE and report.gone > (
        MAX_GONE_SHARE * report.chats
    ):
        report.stopped = (
            f"{report.gone} of {report.chats} chats look gone, so this is not "
            "this database's bucket"
        )
        return report
    doomed: list[str] = []
    for chat_id in sorted(files_by_chat):
        if any(file.updated > now - MIN_AGE for file in files_by_chat[chat_id]):
            report.kept_recent += 1
        elif len(doomed) < MAX_DELETED_CHATS:
            doomed.append(chat_id)
    files = [file for chat_id in doomed for file in files_by_chat[chat_id]]
    left: set[str] = set()
    if not dry_run:
        left, report.failed = await _delete(client, bucket, files)
        report.kept_rewritten = len(left) - sum(report.failed.values())
    report.deleted_files = len(files) - len(left)
    report.deleted_chats = sum(
        left.isdisjoint(file.name for file in files_by_chat[chat_id])
        for chat_id in doomed
    )
    return report


class _Stopped(Exception):
    """Why the run stops before deleting anything."""


async def _pages(
    client: StorageClient, bucket: str
) -> AsyncIterator[list[tuple[str, StoredFile]]]:
    """Every session file with its chat's ID, a page at a time."""
    token: str | None = None
    while True:
        params = {
            "prefix": SESSION_FILES_PREFIX,
            "fields": "items(name,generation,updated),nextPageToken",
        }
        if token:
            params["pageToken"] = token
        try:
            page = await client.list_objects(bucket, params=params)
        except aiohttp.ClientResponseError as e:
            kind = _error_kind(e, e.status)
            raise _Stopped(f"listing the bucket failed ({kind})") from None
        except Exception as e:
            raise _Stopped(f"listing the bucket failed ({_error_kind(e)})") from None
        yield [
            (match[1], _stored_file(item))
            for item in page.get("items", [])
            if (match := _SESSION_FILE.fullmatch(item.get("name") or ""))
        ]
        token = page.get("nextPageToken")
        if not token:
            return


async def _gone_chats(chat_ids: list[str], existing_chats: ExistingChats) -> set[str]:
    """The chats with no row. Stops the run if the database doesn't answer for
    every one of them."""
    found: set[str] = set()
    for start in range(0, len(chat_ids), IDS_PER_QUESTION):
        asked = chat_ids[start : start + IDS_PER_QUESTION]
        try:
            answer = await existing_chats(asked)
        except Exception as e:
            kind = _error_kind(e)
            raise _Stopped(f"the database didn't answer ({kind})") from None
        if not set(answer) <= set(asked):
            raise _Stopped("the database's answer was not for the chats asked")
        found.update(answer)
    return set(chat_ids) - found


async def _delete(
    client: StorageClient, bucket: str, files: list[StoredFile]
) -> tuple[set[str], dict[str, int]]:
    """Delete these versions of the files. Returns the names of those still
    there, written again since or failed, and the failures by kind. One gone
    already is fine."""
    left: set[str] = set()
    failed: dict[str, int] = {}
    semaphore = asyncio.Semaphore(_CONCURRENT_DELETES)

    def fail(file: StoredFile, kind: str) -> None:
        left.add(file.name)
        failed[kind] = failed.get(kind, 0) + 1

    async def delete(file: StoredFile) -> None:
        async with semaphore:
            try:
                await client.delete(
                    bucket, file.name, params={"ifGenerationMatch": file.generation}
                )
            except aiohttp.ClientResponseError as e:
                if e.status == 412:
                    left.add(file.name)
                elif e.status != 404:
                    fail(file, _error_kind(e, e.status))
            except Exception as e:
                fail(file, _error_kind(e))

    await asyncio.gather(*(delete(file) for file in files))
    return left, failed


def _stored_file(item: dict[str, Any]) -> StoredFile:
    """One without a readable date or a version counts as new, so it is kept."""
    generation = str(item.get("generation") or "")
    try:
        updated = datetime.fromisoformat(item.get("updated") or "")
    except ValueError:
        updated = None
    if updated is None or updated.tzinfo is None or not generation:
        updated = datetime.max.replace(tzinfo=timezone.utc)
    return StoredFile(name=item["name"], generation=generation, updated=updated)


def _error_kind(error: Exception, status: int | None = None) -> str:
    """An error's type and HTTP status, never its message: a storage error's
    message carries the request URL, which names the file."""
    return f"{type(error).__name__} {status}" if status else type(error).__name__
