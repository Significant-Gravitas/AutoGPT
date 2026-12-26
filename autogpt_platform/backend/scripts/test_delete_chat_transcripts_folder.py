import aiohttp
import pytest
from multidict import CIMultiDict, CIMultiDictProxy
from yarl import URL

import scripts.delete_chat_transcripts_folder as tool

BUCKET = "private-bucket"
USER = "11111111-aaaa-4aaa-8aaa-111111111111"
TRANSCRIPTS = {
    f"workspaces/chat-transcripts/{USER}/s1.jsonl": 1_000_000,
    f"workspaces/chat-transcripts/{USER}/s1.meta.json": 100,
    f"workspaces/chat-transcripts/{USER}/s2.jsonl": 500_000,
}
KEPT = {
    f"workspaces/cli-sessions/{USER}/s3.jsonl": 10,
    f"workspaces/{USER}/f/a.txt": 10,
}
PAGE = 10
SEVERAL_PAGES = {
    f"workspaces/chat-transcripts/{USER}/s{n}.jsonl": 1_000_000
    for n in range(4 * PAGE + 5)
}


def _gcs_error(status: int, name: str) -> aiohttp.ClientResponseError:
    """As storage answers: the error's text carries the file's name."""
    url = URL(f"https://storage.test/storage/v1/b/{BUCKET}/o/{name}")
    info = aiohttp.RequestInfo(url, "DELETE", CIMultiDictProxy(CIMultiDict()), url)
    return aiohttp.ClientResponseError(info, (), status=status, message=str(url))


class FakeBucket:
    """Lists in pages, as Cloud Storage does: a page names the next one only
    when there is one and the request's `fields` ask for it."""

    def __init__(self, objects: dict[str, int], page_size: int = 1000):
        self.objects = dict(objects)
        self.page_size = page_size
        self.pages_listed = 0
        self.deleted: list[str] = []
        # The status a file's delete answers with instead of deleting it.
        self.delete_errors: dict[str, int] = {}
        # The status the listing answers with from this page on.
        self.list_error: tuple[int, int] | None = None

    async def list_objects(self, bucket: str, *, params: dict[str, str] | None = None):
        assert bucket == BUCKET and params
        if self.list_error and self.pages_listed >= self.list_error[0]:
            raise _gcs_error(self.list_error[1], next(iter(self.objects)))
        self.pages_listed += 1
        names = sorted(n for n in self.objects if n.startswith(params["prefix"]))
        start = int(params.get("pageToken", 0))
        end = start + self.page_size
        page: dict = {
            "items": [
                {"name": n, "size": str(self.objects[n])} for n in names[start:end]
            ]
        }
        if end < len(names) and "nextPageToken" in params["fields"]:
            page["nextPageToken"] = str(end)
        return page

    async def delete(self, bucket: str, object_name: str) -> None:
        if status := self.delete_errors.get(object_name):
            raise _gcs_error(status, object_name)
        del self.objects[object_name]
        self.deleted.append(object_name)


def _one_bucket(monkeypatch) -> None:
    monkeypatch.setattr(tool, "buckets", lambda: {"private": BUCKET})


async def test_dry_run_deletes_nothing_and_prints_only_counts(monkeypatch, capsys):
    _one_bucket(monkeypatch)
    bucket = FakeBucket({**TRANSCRIPTS, **KEPT})

    assert await tool.run(apply=False, client=bucket) == 0

    out = capsys.readouterr().out
    assert bucket.deleted == []
    assert "DRY RUN" in out
    assert "would delete 3 of 3 files (1.5 MB listed)" in out
    assert USER not in out and "s1" not in out


async def test_apply_deletes_everything_under_the_prefix_and_nothing_else(
    monkeypatch, capsys
):
    _one_bucket(monkeypatch)
    bucket = FakeBucket({**TRANSCRIPTS, **KEPT})

    assert await tool.run(apply=True, client=bucket) == 0

    assert sorted(bucket.deleted) == sorted(TRANSCRIPTS)
    assert set(bucket.objects) == set(KEPT)
    assert "deleted 3 of 3 files" in capsys.readouterr().out


async def test_dry_run_counts_a_folder_of_several_pages(monkeypatch, capsys):
    _one_bucket(monkeypatch)
    bucket = FakeBucket({**SEVERAL_PAGES, **KEPT}, page_size=PAGE)

    assert await tool.run(apply=False, client=bucket) == 0

    assert bucket.pages_listed == 5
    assert bucket.deleted == []
    assert "would delete 45 of 45 files (45.0 MB listed)" in capsys.readouterr().out


async def test_apply_deletes_a_folder_of_several_pages(monkeypatch, capsys):
    _one_bucket(monkeypatch)
    bucket = FakeBucket({**SEVERAL_PAGES, **KEPT}, page_size=PAGE)

    assert await tool.run(apply=True, client=bucket) == 0

    assert bucket.pages_listed == 5
    assert sorted(bucket.deleted) == sorted(SEVERAL_PAGES)
    assert set(bucket.objects) == set(KEPT)
    assert "deleted 45 of 45 files (45.0 MB listed)" in capsys.readouterr().out


async def test_a_failed_delete_exits_non_zero_and_names_no_file(monkeypatch, capsys):
    _one_bucket(monkeypatch)
    bucket = FakeBucket(TRANSCRIPTS)
    failing = f"workspaces/chat-transcripts/{USER}/s2.jsonl"
    bucket.delete_errors = {failing: 503}

    assert await tool.run(apply=True, client=bucket) == 1

    out = capsys.readouterr().out
    assert "deleted 2 of 3 files" in out
    assert "ClientResponseError 503" in out
    assert USER not in out


async def test_a_file_already_gone_counts_as_deleted(monkeypatch, capsys):
    _one_bucket(monkeypatch)
    bucket = FakeBucket(TRANSCRIPTS)
    bucket.delete_errors = {f"workspaces/chat-transcripts/{USER}/s2.jsonl": 404}

    assert await tool.run(apply=True, client=bucket) == 0

    out = capsys.readouterr().out
    assert "deleted 3 of 3 files" in out
    assert "failed" not in out


@pytest.mark.parametrize("failing_page", [0, 1])
@pytest.mark.parametrize("apply", [False, True])
async def test_a_failed_listing_deletes_nothing_and_exits_non_zero(
    monkeypatch, capsys, apply: bool, failing_page: int
):
    _one_bucket(monkeypatch)
    bucket = FakeBucket(SEVERAL_PAGES, page_size=PAGE)
    bucket.list_error = (failing_page, 403)

    assert await tool.run(apply=apply, client=bucket) == 1

    out = capsys.readouterr().out
    assert bucket.deleted == []
    assert "stopped by ClientResponseError 403" in out
    assert "0 files failed and 1 buckets stopped" in out
    assert USER not in out


async def test_no_bucket_does_nothing(monkeypatch, capsys):
    monkeypatch.setattr(tool, "buckets", lambda: {})

    assert await tool.run(apply=True, client=FakeBucket(TRANSCRIPTS)) == 1
    assert "No bucket" in capsys.readouterr().out
