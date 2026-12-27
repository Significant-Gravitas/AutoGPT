import logging
from datetime import datetime, timedelta, timezone
from typing import Literal

import aiohttp
import pytest
from multidict import CIMultiDict, CIMultiDictProxy
from yarl import URL

from backend.copilot import session_file_sweep as sweep
from backend.copilot import transcript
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
        self.generations: dict[str, int | str] = {name: 1 for name in objects}
        self.page_size = page_size
        self.deleted: list[str] = []
        self.list_error: Exception | None = None
        self.delete_errors: dict[str, Exception] = {}

    def write_again(self, name: str) -> None:
        self.generations[name] = 2

    async def list_objects(self, bucket: str, *, params: dict[str, str] | None = None):
        assert bucket == BUCKET and params
        if self.list_error:
            raise self.list_error
        names = sorted(n for n in self.objects if n.startswith(params["prefix"]))
        start = int(params.get("pageToken", 0))
        page = names[start : start + self.page_size]
        result: dict = {
            "items": [
                {
                    "name": name,
                    "updated": self.objects[name],
                    "generation": str(self.generations[name]),
                }
                for name in page
            ]
        }
        if start + self.page_size < len(names):
            result["nextPageToken"] = str(start + self.page_size)
        return result

    async def delete(
        self, bucket: str, object_name: str, *, params: dict[str, str] | None = None
    ) -> None:
        if object_name in self.delete_errors:
            raise self.delete_errors[object_name]
        if object_name not in self.objects:
            raise _gcs_error(404)
        if params != {"ifGenerationMatch": str(self.generations[object_name])}:
            raise _gcs_error(412)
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
    config.platform_base_url = config.frontend_base_url = ""
    return config


def _logged(caplog: pytest.LogCaptureFixture) -> list[int]:
    """The levels of the lines the sweep logged."""
    return [r.levelno for r in caplog.records if r.name == sweep.logger.name]


async def _run(bucket: FakeBucket, existing, config: Config | None = None):
    return await sweep.sweep_session_files(
        config or _config(), client=bucket, existing_chats=existing, now=NOW
    )


def test_the_sweep_finds_the_files_where_a_turn_stores_them():
    for parts in (
        transcript._cli_session_storage_path_parts(USER, GONE),
        transcript._cli_session_meta_path_parts(USER, GONE),
    ):
        name = f"workspaces/{'/'.join(parts)}"
        assert name.startswith(sweep.SESSION_FILES_PREFIX)
        match = sweep._SESSION_FILE.fullmatch(name)
        assert match and match[1] == GONE


@pytest.mark.asyncio
async def test_deletes_only_the_files_of_gone_chats_older_than_a_day(caplog):
    caplog.set_level(logging.INFO, logger=sweep.logger.name)
    bucket = FakeBucket(
        {
            **_files(LIVE),
            **_files(GONE),
            **_files(GONE_FRESH, FRESH),
            f"workspaces/cli-sessions/{USER}/not-a-session.txt": OLD,
            # Not a whole ID, so perhaps not its chat's.
            f"workspaces/cli-sessions/{USER}/{GONE[:-1]}.jsonl": OLD,
        }
    )

    report = await _run(bucket, _existing(LIVE))

    assert sorted(bucket.deleted) == sorted(_files(GONE))
    assert (report.chats, report.gone, report.kept_recent) == (3, 2, 1)
    assert (report.deleted_chats, report.deleted_files) == (1, 2)
    assert not report.stopped
    assert _logged(caplog) == [logging.INFO]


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
    assert "would delete 2 files, clearing 1 chats" in report.line()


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


@pytest.mark.parametrize("gone, refused", [(18, False), (19, True)])
@pytest.mark.asyncio
async def test_a_bucket_of_twenty_chats_may_have_ninety_percent_gone(
    gone: int, refused: bool
):
    chats = [f"{i:08x}-0000-4000-8000-000000000000" for i in range(20)]
    bucket = FakeBucket({name: OLD for chat in chats for name in _files(chat)})

    report = await _run(bucket, _existing(*chats[gone:]))

    assert (report.chats, report.gone) == (20, gone)
    assert bool(report.stopped) == refused
    assert report.deleted_chats == (0 if refused else gone)
    assert len(bucket.deleted) == (0 if refused else 2 * gone)


@pytest.mark.asyncio
async def test_a_listing_error_deletes_nothing_and_names_no_file(caplog):
    bucket = FakeBucket(_files(GONE))
    bucket.list_error = _gcs_error(503)

    report = await _run(bucket, _existing())

    assert bucket.deleted == []
    assert report.stopped == "listing the bucket failed (ClientResponseError 503)"
    assert "secret-name" not in report.line()
    assert _logged(caplog) == [logging.WARNING]


@pytest.mark.asyncio
async def test_each_run_deletes_at_most_its_bound(monkeypatch):
    monkeypatch.setattr(sweep, "MAX_DELETED_CHATS", 1)
    bucket = FakeBucket({**_files(GONE), **_files(GONE_FRESH), **_files(LIVE)})

    report = await _run(bucket, _existing(LIVE), _config())

    assert report.deleted_chats == 1
    assert len(bucket.deleted) == 2


@pytest.mark.asyncio
async def test_every_page_is_read_before_anything_is_decided():
    """The chat's files are on two pages, and the fresh one is on the second."""
    files = _files(GONE)
    files[f"workspaces/cli-sessions/{USER}/{GONE}.meta.json"] = FRESH
    last = "99999999-9999-4999-8999-999999999999"
    bucket = FakeBucket({**files, **_files(LIVE), **_files(last)}, page_size=1)

    report = await _run(bucket, _existing(LIVE))

    assert sorted(bucket.deleted) == sorted(_files(last))
    assert (report.files, report.chats, report.kept_recent) == (6, 3, 1)


@pytest.mark.asyncio
async def test_a_gone_chats_files_go_from_everyone_who_wrote_in_it():
    other = "bbbbbbbb-1111-4111-8111-bbbbbbbbbbbb"
    others_files = {n.replace(USER, other): t for n, t in _files(GONE).items()}
    bucket = FakeBucket({**_files(GONE), **others_files, **_files(LIVE)})

    report = await _run(bucket, _existing(LIVE))

    assert sorted(bucket.deleted) == sorted({**_files(GONE), **others_files})
    assert (report.gone, report.deleted_chats, report.deleted_files) == (1, 1, 4)


@pytest.mark.asyncio
async def test_a_file_written_again_since_it_was_listed_stays():
    """A new chat can take a deleted one's ID."""
    bucket = FakeBucket({**_files(GONE), **_files(LIVE)})

    async def answers_then_the_id_is_taken(chat_ids: list[str]) -> list[str]:
        for name in _files(GONE):
            bucket.write_again(name)
        return [LIVE]

    report = await _run(bucket, answers_then_the_id_is_taken)

    assert bucket.deleted == []
    assert (report.kept_rewritten, report.deleted_files, report.failed) == (2, 0, {})
    assert (report.gone, report.deleted_chats) == (1, 0)


@pytest.mark.parametrize("missing", ["", "yesterday", "2026-01-01T00:00:00"])
@pytest.mark.asyncio
async def test_a_file_without_a_readable_date_is_kept(missing: str):
    bucket = FakeBucket({**_files(GONE, missing), **_files(LIVE)})

    report = await _run(bucket, _existing(LIVE))

    assert bucket.deleted == []
    assert report.kept_recent == 1


@pytest.mark.asyncio
async def test_a_file_without_a_version_is_kept():
    """Its delete couldn't be limited to the version that was listed."""
    bucket = FakeBucket({**_files(GONE), **_files(LIVE)})
    bucket.generations[next(iter(_files(GONE)))] = ""

    report = await _run(bucket, _existing(LIVE))

    assert bucket.deleted == []
    assert (report.kept_recent, report.failed) == (1, {})


@pytest.mark.asyncio
async def test_a_file_already_gone_counts_as_deleted(caplog):
    caplog.set_level(logging.INFO, logger=sweep.logger.name)
    bucket = FakeBucket({**_files(GONE), **_files(LIVE)})
    bucket.delete_errors = {next(iter(_files(GONE))): _gcs_error(404)}

    report = await _run(bucket, _existing(LIVE))

    assert (report.deleted_chats, report.deleted_files, report.failed) == (1, 2, {})
    assert _logged(caplog) == [logging.INFO]


@pytest.mark.asyncio
async def test_a_failed_delete_is_counted_by_kind_and_names_no_file(caplog):
    bucket = FakeBucket({**_files(GONE), **_files(LIVE)})
    jsonl, meta = _files(GONE)
    bucket.delete_errors = {jsonl: _gcs_error(503)}

    report = await _run(bucket, _existing(LIVE))

    assert bucket.deleted == [meta]
    assert report.failed == {"ClientResponseError 503": 1}
    assert report.deleted_files == 1
    assert "secret-name" not in report.line()
    assert _logged(caplog) == [logging.WARNING]


@pytest.mark.asyncio
async def test_only_chats_with_no_file_left_count_as_deleted():
    """One chat loses both files, one keeps one, and one keeps both."""
    half, kept = GONE_FRESH, "99999999-9999-4999-8999-999999999999"
    bucket = FakeBucket(
        {**_files(GONE), **_files(half), **_files(kept), **_files(LIVE)}
    )
    bucket.delete_errors = {
        name: _gcs_error(503) for name in [list(_files(half))[0], *_files(kept)]
    }

    report = await _run(bucket, _existing(LIVE))

    assert (report.gone, report.deleted_chats, report.deleted_files) == (3, 1, 3)
    assert "deleted 3 files, clearing 1 chats" in report.line()
    assert "3 files failed" in report.line()


@pytest.mark.asyncio
async def test_a_small_bucket_may_have_only_gone_chats():
    bucket = FakeBucket(_files(GONE))

    await _run(bucket, _existing())

    assert sorted(bucket.deleted) == sorted(_files(GONE))


@pytest.mark.parametrize(
    "mode, sentry_environment, bucket, reason",
    [
        ("off", "dev", BUCKET, "switched off"),
        ("on", "pr-1234", BUCKET, "this is a preview"),
        ("dry_run", "pr-7", BUCKET, "this is a preview"),
        ("on", " PR-7\n", BUCKET, "this is a preview"),
        ("on", "dev", "", "no private bucket"),
    ],
)
@pytest.mark.asyncio
async def test_refuses_off_in_a_preview_or_without_a_bucket(
    caplog, mode: Mode, sentry_environment: str, bucket: str, reason: str
):
    caplog.set_level(logging.INFO, logger=sweep.logger.name)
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
    expected = logging.WARNING if reason == "no private bucket" else logging.INFO
    assert _logged(caplog) == [expected]


@pytest.mark.parametrize(
    "platform_url, frontend_url",
    [
        ("https://pr-1234-server.agpt.co", ""),
        ("", "https://autogpt-pr-1234.vercel.app"),
        (" https://PR-1234-server.agpt.co\n", ""),
        ("", "\thttps://autogpt-pr-1234.vercel.app "),
    ],
)
@pytest.mark.asyncio
async def test_a_previews_own_address_is_enough_to_refuse(
    platform_url: str, frontend_url: str
):
    """Also when its Sentry environment is missing."""
    config = _config("on", "")
    config.platform_base_url = platform_url
    config.frontend_base_url = frontend_url
    storage = FakeBucket(_files(GONE))

    report = await _run(storage, _existing(), config)

    assert report.stopped.startswith("this is a preview")
    assert storage.deleted == []


@pytest.mark.parametrize("environment", ["dev", "prod", "", "pr-", "preview"])
@pytest.mark.parametrize(
    "platform_url", ["", "https://backend.agpt.co", "https://dev-server.agpt.co"]
)
def test_may_run_outside_a_pr_preview(environment: str, platform_url: str):
    config = _config("on", environment)
    config.platform_base_url = platform_url
    config.frontend_base_url = "https://platform.agpt.co"
    assert sweep.refusal(config) is None
