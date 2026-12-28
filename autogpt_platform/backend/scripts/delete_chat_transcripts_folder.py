"""One-off: delete the old Otto transcript folder, `workspaces/chat-transcripts/`.

Otto kept its transcripts there until April 2026 (#12804 moved them to
`workspaces/cli-sessions/`). Nothing reads the old folder any more, but the
files stayed, for chats that still exist and chats that don't. This deletes
every file under the prefix, in every configured bucket.

The default is a read-only dry run that prints what would go. ``--apply``
deletes. Output is counts only, never an ID or a file name.

Runs from a checkout on any backend image, inside the database manager pod
using the least memory (it has the bucket settings); see
`docs/engineering/account-deletion.md`::

    kubectl top pod | grep database-manager
    kubectl exec -i <that pod> -- \\
        poetry run python -u - < scripts/delete_chat_transcripts_folder.py
    kubectl exec -i <that pod> -- \\
        poetry run python -u - --apply < scripts/delete_chat_transcripts_folder.py
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Any, Protocol

import aiohttp
from gcloud.aio import storage as gcs

from backend.util.settings import Settings

PREFIX = "workspaces/chat-transcripts/"
CONCURRENT_DELETES = 16


class Client(Protocol):
    """The two `gcloud.aio.storage.Storage` calls this uses."""

    async def list_objects(
        self, bucket: str, *, params: dict[str, str] | None = None
    ) -> dict[str, Any]: ...

    async def delete(self, bucket: str, object_name: str) -> Any: ...


# `buckets`, `error_kind` and `delete_objects` are copies of those in
# `delete_orphan_bucket_folders.py`: this script is piped into a pod whose
# image may not have that file, so it can't import them.


def buckets() -> dict[str, str]:
    config = Settings().config
    out: dict[str, str] = {}
    for label, name in [
        ("private", config.resolved_private_user_data_bucket),
        ("public", config.resolved_public_site_media_bucket),
        ("legacy", config.media_gcs_bucket_name),
    ]:
        if name and name not in out.values():
            out[label] = name
    return out


def error_kind(error: Exception, status: int | None = None) -> str:
    """An error's type and HTTP status, never its message: a storage error's
    message carries the request URL, which names the file."""
    return f"{type(error).__name__} {status}" if status else type(error).__name__


async def list_objects(client: Client, bucket: str) -> list[dict]:
    objects: list[dict] = []
    token = None
    while True:
        params = {"prefix": PREFIX, "fields": "items(name,size),nextPageToken"}
        if token:
            params["pageToken"] = token
        page = await client.list_objects(bucket, params=params)
        objects += [
            o for o in page.get("items", []) if o.get("name", "").startswith(PREFIX)
        ]
        token = page.get("nextPageToken")
        if not token:
            return objects


async def delete_objects(
    client: Client, bucket: str, names: list[str]
) -> dict[str, int]:
    """Delete the objects; count the failures by kind. One gone already is fine."""
    failed: dict[str, int] = {}

    def count(kind: str) -> None:
        failed[kind] = failed.get(kind, 0) + 1

    async def delete(name: str) -> None:
        try:
            await client.delete(bucket, name)
        except aiohttp.ClientResponseError as e:
            if e.status != 404:
                count(error_kind(e, e.status))
        except Exception as e:
            count(error_kind(e))

    for i in range(0, len(names), CONCURRENT_DELETES):
        await asyncio.gather(*(delete(n) for n in names[i : i + CONCURRENT_DELETES]))
    return failed


async def sweep_bucket(client: Client, bucket: str, *, apply: bool) -> int:
    """Print what goes from this bucket; returns how many files failed."""
    objects = await list_objects(client, bucket)
    size = sum(int(o.get("size", 0)) for o in objects)
    failed = (
        await delete_objects(client, bucket, [o["name"] for o in objects])
        if apply
        else {}
    )
    failures = sum(failed.values())
    verb = "deleted" if apply else "would delete"
    line = f"{PREFIX}: {verb} {len(objects) - failures} of {len(objects)} files"
    line += f" ({size / 1e6:.1f} MB listed)"
    if failed:
        line += f"; {failures} failed ({failed}), so run it again"
    print(line, flush=True)
    return failures


async def run(apply: bool, client: Client | None = None) -> int:
    configured = buckets()
    if not configured:
        print("No bucket is configured on this pod; nothing to do.")
        return 1
    print(
        (
            f"APPLY: deleting everything under {PREFIX}."
            if apply
            else "DRY RUN: nothing is deleted. Run again with --apply to delete."
        ),
        flush=True,
    )
    if client is not None:
        return await _run_buckets(client, configured, apply)
    async with gcs.Storage() as storage:
        return await _run_buckets(storage, configured, apply)


async def _run_buckets(client: Client, configured: dict[str, str], apply: bool) -> int:
    failed = errors = 0
    for label, bucket in configured.items():
        print(f"\n== {label} bucket {bucket}", flush=True)
        try:
            failed += await sweep_bucket(client, bucket, apply=apply)
        except aiohttp.ClientResponseError as e:
            # Never the traceback: its request URL names a file.
            print(f"stopped by {error_kind(e, e.status)}", flush=True)
            errors += 1
        except Exception as e:
            print(f"stopped by {error_kind(e)}", flush=True)
            errors += 1
    if failed or errors:
        print(f"\n{failed} files failed and {errors} buckets stopped; see above.")
    return 1 if failed or errors else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=f"Delete everything under {PREFIX} in every configured bucket."
    )
    parser.add_argument(
        "--apply", action="store_true", help="delete (default: dry run)"
    )
    args = parser.parse_args(argv)
    return asyncio.run(run(args.apply))


if __name__ == "__main__":
    sys.exit(main())
