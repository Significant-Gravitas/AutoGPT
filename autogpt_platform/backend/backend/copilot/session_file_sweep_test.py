from datetime import datetime, timedelta, timezone
from typing import Literal

import aiohttp
import pytest
from multidict import CIMultiDict, CIMultiDictProxy
from yarl import URL

from backend.copilot import session_file_sweep as sweep
from backend.util.settings import Config

NOW = datetime(2026, 12, 24, 12, tzinfo=timezone.utc)
OLD = (NOW - timedelta(days=3)).isoformat().replace("+00:00", "Z")
FRESH = (NOW - timedelta(hours=2)).isoformat().replace("+00:00", "Z")
BUCKET = "private-bucket"
USER = "aaaaaaaa-1111-4111-8111-aaaaaaaaaaaa"
LIVE = "11111111-1111-4111-8111-111111111111"
GONE = "22222222-2222-4222-8222-222222222222"
GONE_FRESH = "33333333-3333-4333-8333-333333333333"


def _files(chat_id: str, updated: str = OLD) -> dict[str, str]:
    base = f"workspaces/cli-sessions/{USER}/{chat_id}"
    return {f"{base}.jsonl": updated, f"{base}.meta.json": updated}


def _gcs_error(status: int) -> aiohttp.ClientResponseError:
    url = URL(f"https://storage.test/b/{BUCKET}/o/secret-name")
    info = aiohttp.RequestInfo(url, "GET", CIMultiDictProxy(CIMultiDict()), url)
    return aiohttp.ClientResponseError(info, (), status=status, message=str(url))


class FakeBucket:
    def __init__(self, objects: dict[str, str], page_size: int = 1000):
        self.objects = dict(objects)
        self.page_size = page_size
        self.deleted: list[str] = []
        self.list_error: Exception | None = None

    async def list_objects(self, bucket: str, *, params: dict[str, str] | None = None):
        assert bucket == BUCKET and params
        if self.list_error:
            raise self.list_error
        names = sorted(n for n in self.objects if n.startswith(params["prefix"]))
        start = int(params.get("pageToken", 0))
        page = names[start : start + self.page_size]
        result: dict = {
            "items": [{"name": n, "updated": self.objects[n]} for n in page]
        }
        if start + self.page_size < len(names):
            result["nextPageToken"] = str(start + self.page_size)
        return result

    async def delete(self, bucket: str, object_name: str) -> None:
        if object_name not in self.objects:
            raise _gcs_error(404)
        del self.objects[object_name]
        self.deleted.append(object_name)


Mode = Literal["off", "dry_run", "on"]


def _existing(*live: str):
    async def existing_chats(chat_ids: list[str]) -> list[str]:
        return [chat_id for chat_id in chat_ids if chat_id in live]

    return existing_chats


def _config(mode: Mode = "on", sentry_environment: str = "dev") -> Config:
    config = Config()
    config.copilot_session_file_sweep = mode
    config.sentry_environment = sentry_environment
    config.private_user_data_bucket = BUCKET
    return config


async def _run(bucket: FakeBucket, existing, config: Config | None = None):
    return await sweep.sweep_session_files(
        config or _config(), client=bucket, existing_chats=existing, now=NOW
    )


@pytest.mark.asyncio
async def test_deletes_only_the_files_of_gone_chats_older_than_a_day():
    bucket = FakeBucket(
        {
            **_files(LIVE),
            **_files(GONE),
            **_files(GONE_FRESH, FRESH),
            f"workspaces/cli-sessions/{USER}/not-a-session.txt": OLD,
        }
    )

    report = await _run(bucket, _existing(LIVE))

    assert sorted(bucket.deleted) == sorted(_files(GONE))
    assert (report.chats, report.gone, report.kept_recent) == (3, 2, 1)
    assert (report.deleted_chats, report.deleted_files) == (1, 2)
    assert not report.stopped


@pytest.mark.asyncio
async def test_a_chat_with_one_fresh_file_keeps_both():
    files = _files(GONE)
    files[f"workspaces/cli-sessions/{USER}/{GONE}.meta.json"] = FRESH
    bucket = FakeBucket({**files, **_files(LIVE)})

    report = await _run(bucket, _existing(LIVE))

    assert bucket.deleted == []
    assert report.kept_recent == 1


@pytest.mark.asyncio
async def test_dry_run_deletes_nothing_and_counts_what_would_go():
    bucket = FakeBucket({**_files(LIVE), **_files(GONE)})

    report = await _run(bucket, _existing(LIVE), _config("dry_run"))

    assert bucket.deleted == []
    assert (report.dry_run, report.deleted_chats, report.deleted_files) == (
        True,
        1,
        2,
    )
    assert "would delete 2 files of 1 chats" in report.line()


@pytest.mark.asyncio
async def test_a_failed_database_batch_deletes_nothing(monkeypatch):
    monkeypatch.setattr(sweep, "IDS_PER_QUESTION", 1)
    bucket = FakeBucket({**_files(GONE), **_files(LIVE), **_files(GONE_FRESH)})
    calls = 0

    async def existing_chats(chat_ids: list[str]) -> list[str]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ConnectionError("db down")
        return []

    report = await _run(bucket, existing_chats)

    assert bucket.deleted == []
    assert report.stopped == "the database didn't answer (ConnectionError)"
    assert "db down" not in report.line()


@pytest.mark.asyncio
async def test_an_answer_naming_chats_not_asked_deletes_nothing():
    bucket = FakeBucket({**_files(GONE), **_files(LIVE)})

    async def existing_chats(chat_ids: list[str]) -> list[str]:
        return ["someone-else"]

    report = await _run(bucket, existing_chats)

    assert bucket.deleted == []
    assert report.stopped == "the database's answer was not for the chats asked"


@pytest.mark.asyncio
async def test_a_bucket_where_nearly_every_chat_looks_gone_is_left_alone():
    chats = [f"{i:08x}-0000-4000-8000-000000000000" for i in range(25)]
    objects = {name: OLD for chat in chats for name in _files(chat)}
    bucket = FakeBucket(objects)

    report = await _run(bucket, _existing(chats[0]))

    assert bucket.deleted == []
    assert report.stopped.startswith("24 of 25 chats look gone")


@pytest.mark.asyncio
async def test_a_listing_error_deletes_nothing_and_names_no_file():
    bucket = FakeBucket(_files(GONE))
    bucket.list_error = _gcs_error(503)

    report = await _run(bucket, _existing())

    assert bucket.deleted == []
    assert report.stopped == "listing the bucket failed (ClientResponseError 503)"
    assert "secret-name" not in report.line()


@pytest.mark.asyncio
async def test_each_run_deletes_at_most_its_bound(monkeypatch):
    monkeypatch.setattr(sweep, "MAX_DELETED_CHATS", 1)
    bucket = FakeBucket({**_files(GONE), **_files(GONE_FRESH), **_files(LIVE)})

    report = await _run(bucket, _existing(LIVE), _config())

    assert report.deleted_chats == 1
    assert len(bucket.deleted) == 2


@pytest.mark.asyncio
async def test_the_listing_is_bounded_and_paged(monkeypatch):
    monkeypatch.setattr(sweep, "MAX_LISTED_FILES", 2)
    bucket = FakeBucket({**_files(GONE), **_files(LIVE)}, page_size=1)

    report = await _run(bucket, _existing(LIVE))

    assert report.listing_capped
    assert report.files == 2


@pytest.mark.parametrize(
    "mode, sentry_environment, bucket, reason",
    [
        ("off", "dev", BUCKET, "switched off"),
        ("on", "pr-1234", BUCKET, "this is a preview"),
        ("dry_run", "pr-7", BUCKET, "this is a preview"),
        ("on", "dev", "", "no private bucket"),
    ],
)
@pytest.mark.asyncio
async def test_refuses_off_in_a_preview_or_without_a_bucket(
    mode: Mode, sentry_environment: str, bucket: str, reason: str
):
    config = _config(mode, sentry_environment)
    config.private_user_data_bucket = bucket
    config.media_gcs_bucket_name = ""
    storage = FakeBucket(_files(GONE))

    async def existing_chats(chat_ids: list[str]) -> list[str]:
        raise AssertionError("a refused sweep never asks the database")

    report = await _run(storage, existing_chats, config)

    assert reason in (sweep.refusal(config) or "")
    assert report.stopped.startswith(reason)
    assert storage.deleted == []


@pytest.mark.parametrize("environment", ["dev", "prod", "", "pr-", "preview"])
def test_may_run_outside_a_pr_preview(environment: str):
    assert sweep.refusal(_config("on", environment)) is None
