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
- when nearly every chat it listed looks gone, which means the bucket is not
  this database's;
- in a preview (Sentry environment `pr-<n>`): a preview has a database of its
  own, and once shared dev's bucket, where dev's files would all look gone.

Each run lists at most `MAX_LISTED_FILES` files and deletes the files of at
most `MAX_DELETED_CHATS` chats; the next run carries on. It runs in the
scheduler, which has the bucket but no database connection, so it asks the
database manager. Logs carry counts only, never an ID or a file name.
"""

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol

import aiohttp
from gcloud.aio import storage as async_gcs_storage
from pydantic import BaseModel

from backend.util.clients import get_database_manager_async_client
from backend.util.settings import Config

logger = logging.getLogger(__name__)

SESSION_FILES_PREFIX = "workspaces/cli-sessions/"
# `transcript.py` keeps only hex and hyphens in both IDs.
_SESSION_FILE = re.compile(
    r"workspaces/cli-sessions/[0-9a-fA-F-]{1,36}/([0-9a-fA-F-]{1,36})"
    r"\.(?:jsonl|meta\.json)"
)
_PREVIEW_ENVIRONMENT = re.compile(r"pr-\d+")
MIN_AGE = timedelta(days=1)
MAX_LISTED_FILES = 200_000
MAX_DELETED_CHATS = 5_000
IDS_PER_QUESTION = 500
# With at least this many chats listed, a run where more than this share
# looks gone is refused.
MAX_GONE_SHARE = 0.9
MIN_CHATS_FOR_SHARE = 20
_CONCURRENT_DELETES = 16

ExistingChats = Callable[[list[str]], Awaitable[list[str]]]


class StorageClient(Protocol):
    """The two `gcloud.aio.storage.Storage` calls the sweep makes."""

    async def list_objects(
        self, bucket: str, *, params: dict[str, str] | None = None
    ) -> dict[str, Any]: ...

    async def delete(self, bucket: str, object_name: str) -> Any: ...


class SweepReport(BaseModel):
    dry_run: bool = False
    files: int = 0
    chats: int = 0
    gone: int = 0
    kept_recent: int = 0
    deleted_chats: int = 0
    deleted_files: int = 0
    # Files that failed to delete, by error type and status.
    failed: dict[str, int] = {}
    listing_capped: bool = False
    # Why the run stopped before deleting anything, if it did.
    stopped: str = ""

    def line(self) -> str:
        if self.stopped:
            return f"Session file sweep deleted nothing: {self.stopped}"
        verb = "would delete" if self.dry_run else "deleted"
        line = (
            f"Session file sweep: {self.files} files of {self.chats} chats, "
            f"{self.gone} chats gone; {verb} {self.deleted_files} files of "
            f"{self.deleted_chats} chats; kept {self.kept_recent} with a file "
            f"from the last {MIN_AGE.days} day"
        )
        if self.listing_capped:
            line += f"; listed only the first {MAX_LISTED_FILES} files"
        if self.failed:
            line += f"; {sum(self.failed.values())} files failed ({self.failed})"
        return line


def refusal(config: Config) -> str | None:
    """Why the sweep must not run here, or None when it may."""
    if config.copilot_session_file_sweep == "off":
        return "switched off"
    if _PREVIEW_ENVIRONMENT.fullmatch(config.sentry_environment):
        return "this is a preview, whose database is not the bucket's"
    if not config.resolved_private_user_data_bucket:
        return "no private bucket is configured"
    return None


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
        logger.info(report.line())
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
    logger.info(report.line())
    return report


async def _sweep(
    client: StorageClient,
    bucket: str,
    existing_chats: ExistingChats,
    dry_run: bool,
    now: datetime,
) -> SweepReport:
    report = SweepReport(dry_run=dry_run)
    try:
        objects, report.listing_capped = await _list(client, bucket)
    except aiohttp.ClientResponseError as e:
        report.stopped = f"listing the bucket failed ({_error_kind(e, e.status)})"
        return report
    except Exception as e:
        report.stopped = f"listing the bucket failed ({_error_kind(e)})"
        return report
    files_by_chat: dict[str, list[dict]] = {}
    for item in objects:
        if match := _SESSION_FILE.fullmatch(item["name"]):
            files_by_chat.setdefault(match[1], []).append(item)
    report.files = sum(len(files) for files in files_by_chat.values())
    report.chats = len(files_by_chat)
    gone, stopped = await _gone_chats(list(files_by_chat), existing_chats)
    if stopped:
        report.stopped = stopped
        return report
    report.gone = len(gone)
    if report.chats >= MIN_CHATS_FOR_SHARE and report.gone > (
        MAX_GONE_SHARE * report.chats
    ):
        report.stopped = (
            f"{report.gone} of {report.chats} chats look gone, so this is not "
            "this database's bucket"
        )
        return report
    doomed: list[str] = []
    for chat_id in sorted(gone):
        if any(_updated(item) > now - MIN_AGE for item in files_by_chat[chat_id]):
            report.kept_recent += 1
        elif len(doomed) < MAX_DELETED_CHATS:
            doomed.append(chat_id)
    names = [item["name"] for chat_id in doomed for item in files_by_chat[chat_id]]
    if not dry_run:
        report.failed = await _delete(client, bucket, names)
    report.deleted_chats = len(doomed)
    report.deleted_files = len(names) - sum(report.failed.values())
    return report


async def _list(client: StorageClient, bucket: str) -> tuple[list[dict], bool]:
    objects: list[dict] = []
    token: str | None = None
    while True:
        params = {
            "prefix": SESSION_FILES_PREFIX,
            "fields": "items(name,updated),nextPageToken",
        }
        if token:
            params["pageToken"] = token
        page = await client.list_objects(bucket, params=params)
        objects += [item for item in page.get("items", []) if item.get("name")]
        token = page.get("nextPageToken")
        if not token:
            return objects, False
        if len(objects) >= MAX_LISTED_FILES:
            return objects[:MAX_LISTED_FILES], True


async def _gone_chats(
    chat_ids: list[str], existing_chats: ExistingChats
) -> tuple[set[str], str]:
    """The chats with no row, and why it stopped if the database didn't
    answer for every one of them."""
    found: set[str] = set()
    for start in range(0, len(chat_ids), IDS_PER_QUESTION):
        asked = chat_ids[start : start + IDS_PER_QUESTION]
        try:
            answer = await existing_chats(asked)
        except Exception as e:
            return set(), f"the database didn't answer ({_error_kind(e)})"
        if not set(answer) <= set(asked):
            return set(), "the database's answer was not for the chats asked"
        found.update(answer)
    return set(chat_ids) - found, ""


async def _delete(
    client: StorageClient, bucket: str, names: list[str]
) -> dict[str, int]:
    """Delete the files; count the failures by kind. One gone already is fine."""
    failed: dict[str, int] = {}
    semaphore = asyncio.Semaphore(_CONCURRENT_DELETES)

    async def delete(name: str) -> None:
        async with semaphore:
            try:
                await client.delete(bucket, name)
            except aiohttp.ClientResponseError as e:
                if e.status != 404:
                    kind = _error_kind(e, e.status)
                    failed[kind] = failed.get(kind, 0) + 1
            except Exception as e:
                kind = _error_kind(e)
                failed[kind] = failed.get(kind, 0) + 1

    await asyncio.gather(*(delete(name) for name in names))
    return failed


def _updated(item: dict) -> datetime:
    """When a file was last written. One without a date counts as new, so it
    is kept."""
    stamp = item.get("updated") or ""
    try:
        return datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return datetime.max.replace(tzinfo=timezone.utc)


def _error_kind(error: Exception, status: int | None = None) -> str:
    """An error's type and HTTP status, never its message: a storage error's
    message carries the request URL, which names the file."""
    return f"{type(error).__name__} {status}" if status else type(error).__name__
