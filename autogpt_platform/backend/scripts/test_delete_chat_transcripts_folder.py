import aiohttp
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


def _gcs_error(status: int, name: str) -> aiohttp.ClientResponseError:
    url = URL(f"https://storage.test/storage/v1/b/{BUCKET}/o/{name}")
    info = aiohttp.RequestInfo(url, "DELETE", CIMultiDictProxy(CIMultiDict()), url)
    return aiohttp.ClientResponseError(info, (), status=status, message=str(url))


class FakeBucket:
    def __init__(self, objects: dict[str, int]):
        self.objects = dict(objects)
        self.deleted: list[str] = []
        self.fail: set[str] = set()

    async def list_objects(self, bucket: str, *, params: dict[str, str] | None = None):
        assert bucket == BUCKET and params
        names = sorted(n for n in self.objects if n.startswith(params["prefix"]))
        return {"items": [{"name": n, "size": str(self.objects[n])} for n in names]}

    async def delete(self, bucket: str, object_name: str) -> None:
        if object_name in self.fail:
            raise _gcs_error(503, object_name)
        if object_name not in self.objects:
            raise _gcs_error(404, object_name)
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


async def test_a_failed_delete_exits_non_zero_and_names_no_file(monkeypatch, capsys):
    _one_bucket(monkeypatch)
    bucket = FakeBucket(TRANSCRIPTS)
    failing = f"workspaces/chat-transcripts/{USER}/s2.jsonl"
    bucket.fail = {failing}

    assert await tool.run(apply=True, client=bucket) == 1

    out = capsys.readouterr().out
    assert "deleted 2 of 3 files" in out
    assert "ClientResponseError 503" in out
    assert USER not in out


async def test_no_bucket_does_nothing(monkeypatch, capsys):
    monkeypatch.setattr(tool, "buckets", lambda: {})

    assert await tool.run(apply=True, client=FakeBucket(TRANSCRIPTS)) == 1
    assert "No bucket" in capsys.readouterr().out
