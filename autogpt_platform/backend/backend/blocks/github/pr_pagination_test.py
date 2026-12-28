"""The Read PR and Get PR Review Comments blocks follow every page GitHub
returns, instead of stopping at the API's default page of 30 items. Read PR
also refuses a diff whose pages don't all match the PR's head commit, and
one over the size limit."""

from collections import defaultdict
from unittest import mock

import pytest

from backend.blocks.github import pull_requests, reviews
from backend.blocks.github._api import (
    MAX_BLOCK_OUTPUT_BYTES,
    encoded_size,
    get_paginated,
)
from backend.blocks.github._auth import TEST_CREDENTIALS
from backend.blocks.github.pull_requests import GithubReadPullRequestBlock
from backend.blocks.github.reviews import GithubGetPRReviewCommentsBlock
from backend.executor import direct_block_run_parent

PR_URL = "https://github.com/owner/repo/pull/1"
FILES_URL = "https://github.com/owner/repo/pulls/1/files"
COMMENTS_URL = "https://api.github.com/repos/owner/repo/pulls/1/comments"
REVIEW_COMMENTS_URL = (
    "https://api.github.com/repos/owner/repo/pulls/1/reviews/42/comments"
)


class _PagedApi:
    """Splits `items` into pages by the request's `page` and `per_page`
    params, as GitHub does, and records each request."""

    def __init__(self, items: list[dict]):
        self.items = items
        self.requests: list[dict] = []

    async def get(self, url, **kwargs):
        params = kwargs.get("params") or {}
        self.requests.append({"url": url, **params})
        per_page = int(params.get("per_page", 30))
        start = (int(params.get("page", 1)) - 1) * per_page
        page = self.items[start : start + per_page]
        return mock.Mock(json=lambda: page)


def _file(n: int) -> dict:
    return {
        "filename": f"file_{n}.py",
        "status": "modified",
        "patch": f"@@ {n} @@",
        "contents_url": f"https://api.github.com/repos/owner/repo/contents/file_{n}.py?ref=old",
    }


def _comment(n: int) -> dict:
    return {
        "id": n,
        "user": {"login": "reviewer"},
        "body": f"comment {n}",
        "path": "src/main.py",
        "line": n,
        "side": "RIGHT",
        "created_at": "2024-01-01T00:00:00Z",
        "updated_at": "2024-01-01T00:00:00Z",
        "html_url": f"https://github.com/owner/repo/pull/1#discussion_r{n}",
    }


async def _read_pr_changes(
    api: _PagedApi,
    max_encoded_bytes: int = MAX_BLOCK_OUTPUT_BYTES,
    changed_files: int | None = -1,
) -> str:
    with mock.patch.object(pull_requests, "get_api", lambda *a, **kw: api):
        return await GithubReadPullRequestBlock.read_pr_changes(
            TEST_CREDENTIALS,
            PR_URL,
            head_sha="old",
            changed_files=len(api.items) if changed_files == -1 else changed_files,
            max_encoded_bytes=max_encoded_bytes,
        )


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """The review comments block's warnings, as logged."""
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == reviews.logger.name and r.levelname == "WARNING"
    ]


def _diff_size(changes: str) -> int:
    """Bytes the diff takes JSON-encoded, without its two quotes."""
    return encoded_size(changes) - 2


async def _get_comments(
    api: _PagedApi, review_id: int | None = None
) -> tuple[list, bool]:
    with mock.patch.object(reviews, "get_api", lambda *a, **kw: api):
        return await GithubGetPRReviewCommentsBlock.get_comments(
            TEST_CREDENTIALS, "owner/repo", 1, review_id
        )


class TestReadPrChangesPagination:
    async def test_files_past_the_first_page_are_included(self):
        api = _PagedApi([_file(n) for n in range(1, 106)])

        changes = await _read_pr_changes(api)

        assert "+++ file_1.py" in changes
        assert "+++ file_105.py" in changes
        assert changes.count("+++ ") == 105
        assert [r["page"] for r in api.requests] == ["1", "2"]
        assert all(r["url"] == FILES_URL for r in api.requests)

    @pytest.mark.parametrize("side", ["head", "base"])
    async def test_changes_are_not_emitted_for_a_moving_pull_request(self, side):
        initial = {"head": {"sha": "old"}, "base": {"sha": "base"}}
        moved = {**initial, side: {"sha": "new"}}
        block = GithubReadPullRequestBlock()
        api = _PagedApi([_file(n) for n in range(105)])
        outputs: list[str] = []
        with (
            mock.patch.object(pull_requests, "get_api", return_value=api),
            mock.patch.object(block, "read_pr", side_effect=[initial, moved]),
            pytest.raises(ValueError, match="changed while"),
        ):
            async for name, _ in block.run(
                mock.Mock(pr_url=PR_URL, include_pr_changes=True),
                credentials=TEST_CREDENTIALS,
            ):
                outputs.append(name)
        assert "changes" not in outputs
        assert "pull_request" in outputs

    async def test_metadata_is_sent_when_the_diff_read_fails(self):
        initial = {"head": {"sha": "old"}, "base": {"sha": "base"}, "title": "T"}
        block = GithubReadPullRequestBlock()
        outputs: dict = {}
        with (
            mock.patch.object(block, "read_pr", return_value=initial),
            mock.patch.object(
                block, "read_pr_changes", side_effect=RuntimeError("page 2 failed")
            ),
            pytest.raises(RuntimeError, match="page 2 failed"),
        ):
            async for name, value in block.run(
                mock.Mock(pr_url=PR_URL, include_pr_changes=True),
                credentials=TEST_CREDENTIALS,
            ):
                outputs[name] = value
        assert outputs["title"] == "T"
        assert outputs["pull_request"] == initial
        assert "changes" not in outputs

    async def test_a_force_push_reverted_before_the_final_read(self):
        # Page two comes from B, even though both metadata reads see A.
        initial = {
            "head": {"sha": "old"},
            "base": {"sha": "base"},
            "changed_files": 105,
        }
        files = [_file(n) for n in range(105)]
        for file in files[100:]:
            file["contents_url"] = file["contents_url"].replace("ref=old", "ref=new")
        api = _PagedApi(files)
        block = GithubReadPullRequestBlock()
        outputs: list[str] = []
        with (
            mock.patch.object(pull_requests, "get_api", return_value=api),
            mock.patch.object(block, "read_pr", return_value=initial),
            pytest.raises(ValueError, match="changed while"),
        ):
            async for name, _ in block.run(
                mock.Mock(pr_url=PR_URL, include_pr_changes=True),
                credentials=TEST_CREDENTIALS,
            ):
                outputs.append(name)
        assert "changes" not in outputs
        assert "pull_request" in outputs
        assert len(api.requests) == 2

    async def test_a_file_count_that_does_not_match_the_pr_is_refused(self):
        # Every page matches head, but a file shifted out between pages.
        initial = {
            "head": {"sha": "old"},
            "base": {"sha": "base"},
            "changed_files": 105,
        }
        api = _PagedApi([_file(n) for n in range(104)])
        block = GithubReadPullRequestBlock()
        outputs: list[str] = []
        with (
            mock.patch.object(pull_requests, "get_api", return_value=api),
            mock.patch.object(block, "read_pr", return_value=initial),
            pytest.raises(ValueError, match="changed while"),
        ):
            async for name, _ in block.run(
                mock.Mock(pr_url=PR_URL, include_pr_changes=True),
                credentials=TEST_CREDENTIALS,
            ):
                outputs.append(name)
        assert "changes" not in outputs
        assert "pull_request" in outputs

    async def test_a_pr_without_a_head_commit_gets_its_own_error(self):
        block = GithubReadPullRequestBlock()
        with (
            mock.patch.object(block, "read_pr", return_value={"head": {}}),
            pytest.raises(ValueError, match="did not say which commit"),
        ):
            async for _ in block.run(
                mock.Mock(pr_url=PR_URL, include_pr_changes=True),
                credentials=TEST_CREDENTIALS,
            ):
                pass

    async def test_a_file_without_a_contents_link_gets_its_own_error(self):
        files = [_file(1), {**_file(2), "contents_url": None}]
        with pytest.raises(ValueError, match="did not say which commit"):
            await _read_pr_changes(_PagedApi(files))

    async def test_a_page_of_deletions_is_checked_again(self):
        files = [_file(n) for n in range(101)]
        files[-1] = {"filename": "removed.py", "status": "removed", "patch": "-old"}
        api = _PagedApi(files)
        changes = await _read_pr_changes(api)
        assert "--- removed.py" in changes
        assert [r["page"] for r in api.requests] == ["1", "2", "2"]

    async def test_a_page_of_deletions_that_changes_on_recheck_is_refused(self):
        files = [_file(n) for n in range(101)]
        files[-1] = {"filename": "removed.py", "status": "removed", "patch": "-old"}
        api = _PagedApi(files)
        original_get = api.get

        async def get(url, **kwargs):
            # The recheck of page two sees a different deletion.
            if len(api.requests) == 2:
                api.items = files[:-1] + [{**files[-1], "patch": "-other"}]
            return await original_get(url, **kwargs)

        api.get = get
        with pytest.raises(ValueError, match="changed while"):
            await _read_pr_changes(api)
        assert [r["page"] for r in api.requests] == ["1", "2", "2"]

    async def test_a_first_page_of_deletions_is_checked_again(self):
        files = [
            {"filename": f"removed_{n}.py", "status": "removed", "patch": "-old"}
            for n in range(100)
        ] + [_file(n) for n in range(5)]
        api = _PagedApi(files)
        changes = await _read_pr_changes(api)
        assert changes.count("--- removed_") == 100
        assert [r["page"] for r in api.requests] == ["1", "2", "1"]

    async def test_a_middle_page_of_deletions_is_checked_again(self):
        files = (
            [_file(n) for n in range(100)]
            + [
                {"filename": f"removed_{n}.py", "status": "removed", "patch": "-old"}
                for n in range(100)
            ]
            + [_file(n) for n in range(100, 105)]
        )
        api = _PagedApi(files)
        await _read_pr_changes(api)
        assert [r["page"] for r in api.requests] == ["1", "2", "3", "2"]

    async def test_a_single_page_of_deletions_is_read_once(self):
        files = [
            {"filename": f"removed_{n}.py", "status": "removed", "patch": "-old"}
            for n in range(3)
        ]
        api = _PagedApi(files)
        changes = await _read_pr_changes(api)
        assert changes.count("--- removed_") == 3
        assert len(api.requests) == 1

    # Two files of 35 bytes each, with two newlines each (escaped to 2 bytes),
    # joined by a separator of two newlines: 37 + 4 + 37 = 78 encoded bytes.
    async def test_changes_exactly_at_the_size_limit_are_returned(self):
        api = _PagedApi([_file(1), _file(2)])
        changes = await _read_pr_changes(api, max_encoded_bytes=78)
        assert len(changes.encode()) == 72
        assert _diff_size(changes) == 78

    async def test_oversized_changes_are_refused(self):
        api = _PagedApi([_file(1), _file(2)])
        with pytest.raises(ValueError, match="too large"):
            await _read_pr_changes(api, max_encoded_bytes=77)

    async def test_size_limit_stops_reading_at_the_page_that_crosses_it(self):
        files = [_file(n) for n in range(1, 301)]
        # The first two pages of files fit exactly; one more byte is too many.
        two_pages = _diff_size(await _read_pr_changes(_PagedApi(files[:200])))
        api = _PagedApi(files)
        with pytest.raises(ValueError, match="too large"):
            await _read_pr_changes(api, max_encoded_bytes=two_pages - 1)
        assert [r["page"] for r in api.requests] == ["1", "2"]

    async def test_size_limit_crossed_on_the_first_page_fetches_no_more(self):
        api = _PagedApi([_file(n) for n in range(1, 301)])
        with pytest.raises(ValueError, match="too large"):
            await _read_pr_changes(api, max_encoded_bytes=100)
        assert [r["page"] for r in api.requests] == ["1"]

    async def test_multi_page_changes_exactly_at_the_size_limit_are_returned(self):
        files = [_file(n) for n in range(1, 251)]
        full = _diff_size(await _read_pr_changes(_PagedApi(files)))
        api = _PagedApi(files)
        changes = await _read_pr_changes(api, max_encoded_bytes=full)
        assert _diff_size(changes) == full
        assert [r["page"] for r in api.requests] == ["1", "2", "3"]

    @pytest.mark.parametrize(
        "content, per_char",
        [('"', 2), ("\\", 2), ("\t", 2), ("\x01", 6), ("é", 2), ("😀", 4)],
    )
    async def test_the_size_limit_counts_json_escaping(self, content, per_char):
        # Quotes, backslashes and control characters grow when JSON-encoded;
        # other characters take their UTF-8 bytes.
        file = {**_file(1), "status": "added", "patch": content * 1000}
        header = len("+++ file_1.py\n") + 1
        expected = header + per_char * 1000
        changes = await _read_pr_changes(_PagedApi([file]), max_encoded_bytes=expected)
        assert _diff_size(changes) == expected
        with pytest.raises(ValueError, match="too large"):
            await _read_pr_changes(_PagedApi([file]), max_encoded_bytes=expected - 1)

    async def test_quote_heavy_changes_under_the_raw_limit_are_refused(self):
        # 300 files of 40,000 quotes: 12 MB raw, but 24 MB once each quote is
        # escaped, so the third page passes a 20 MB budget a raw count fits.
        files = [
            {**_file(n), "status": "added", "patch": '"' * 40_000}
            for n in range(1, 301)
        ]
        api = _PagedApi(files)
        with pytest.raises(ValueError, match="too large"):
            await _read_pr_changes(api, max_encoded_bytes=20_000_000)
        assert [r["page"] for r in api.requests] == ["1", "2", "3"]

    async def test_a_page_one_file_from_another_revision_is_refused(self):
        # A single page whose content link names a commit other than head.
        files = [_file(1), _file(2)]
        files[1]["contents_url"] = files[1]["contents_url"].replace(
            "ref=old", "ref=new"
        )
        api = _PagedApi(files)
        with pytest.raises(ValueError, match="changed while"):
            await _read_pr_changes(api)
        assert len(api.requests) == 1

    async def test_page_one_is_refused_when_a_later_page_matches_head(self):
        # Pages two and three are from head; page one is from another commit.
        files = [_file(n) for n in range(1, 251)]
        for file in files[:100]:
            file["contents_url"] = file["contents_url"].replace("ref=old", "ref=new")
        with pytest.raises(ValueError, match="changed while"):
            await _read_pr_changes(_PagedApi(files))

    async def test_a_content_link_with_extra_query_params_still_matches(self):
        file = _file(1)
        file["contents_url"] = file["contents_url"].replace(
            "?ref=old", "?foo=bar&ref=old"
        )
        changes = await _read_pr_changes(_PagedApi([file]))
        assert "+++ file_1.py" in changes

    async def test_a_renamed_file_names_its_old_and_new_paths(self):
        file = {
            **_file(1),
            "filename": "new/name.py",
            "previous_filename": "old/name.py",
            "status": "renamed",
            "patch": "@@ -1 +1 @@",
        }
        changes = await _read_pr_changes(_PagedApi([file]))
        assert changes == "--- old/name.py\n+++ new/name.py\n@@ -1 +1 @@"

    async def test_a_renamed_file_without_a_patch_still_has_headers(self):
        # A pure rename has no patch, only the two paths.
        file = {
            **_file(1),
            "filename": "new.py",
            "previous_filename": "old.py",
            "status": "renamed",
        }
        del file["patch"]
        changes = await _read_pr_changes(_PagedApi([file]))
        assert changes == "--- old.py\n+++ new.py\n"

    async def test_an_added_file_has_only_a_new_path_header(self):
        file = {**_file(1), "status": "added", "patch": "@@ -0,0 +1 @@\n+x"}
        changes = await _read_pr_changes(_PagedApi([file]))
        assert changes == "+++ file_1.py\n@@ -0,0 +1 @@\n+x"
        assert "--- " not in changes

    async def test_a_modified_file_names_the_same_path_twice(self):
        changes = await _read_pr_changes(_PagedApi([_file(1)]))
        assert changes == "--- file_1.py\n+++ file_1.py\n@@ 1 @@"

    async def test_a_removed_file_has_only_an_old_path_header(self):
        file = {"filename": "gone.py", "status": "removed", "patch": "-x"}
        changes = await _read_pr_changes(_PagedApi([file]))
        assert changes == "--- gone.py\n-x"

    async def test_a_pr_with_no_files_returns_no_changes(self):
        api = _PagedApi([])

        assert await _read_pr_changes(api) == ""
        assert len(api.requests) == 1

    async def test_files_beyond_the_cap_are_not_fetched(self):
        # Without a file count, a list that reaches the cap may be partial.
        api = _PagedApi([_file(n) for n in range(1, 11)])

        with (
            mock.patch.object(pull_requests, "MAX_PR_FILES", 4),
            pytest.raises(ValueError, match="more than 3,000 files"),
        ):
            await _read_pr_changes(api, changed_files=None)

        assert len(api.requests) == 1

    async def test_a_pr_over_the_file_cap_is_refused_before_any_page(self):
        api = _PagedApi([_file(n) for n in range(1, 11)])

        with (
            mock.patch.object(pull_requests, "MAX_PR_FILES", 4),
            pytest.raises(ValueError, match="more than 3,000 files"),
        ):
            await _read_pr_changes(api, changed_files=5)

        assert api.requests == []

    async def test_a_pr_of_exactly_the_file_cap_is_read_in_full(self):
        api = _PagedApi([_file(n) for n in range(1, 251)])

        with mock.patch.object(pull_requests, "MAX_PR_FILES", 250):
            changes = await _read_pr_changes(api)

        assert changes.count("+++ ") == 250
        assert [r["page"] for r in api.requests] == ["1", "2", "3"]

    async def test_the_default_file_cap_reads_30_pages_of_100(self):
        files = [_file(n) for n in range(1, 3001)]
        api = _PagedApi(files)

        changes = await _read_pr_changes(api)

        assert changes.count("+++ ") == 3000
        assert [r["page"] for r in api.requests] == [str(p) for p in range(1, 31)]
        assert {r["per_page"] for r in api.requests} == {"100"}

    async def test_one_past_the_default_file_cap_is_refused(self):
        api = _PagedApi([_file(n) for n in range(1, 3001)])

        with pytest.raises(ValueError, match="more than 3,000 files"):
            await _read_pr_changes(api, changed_files=3001)

        assert api.requests == []


class TestGetReviewCommentsPagination:
    async def test_comments_past_the_first_page_are_included(self):
        api = _PagedApi([_comment(n) for n in range(1, 151)])

        comments, truncated = await _get_comments(api)

        assert [c["id"] for c in comments] == list(range(1, 151))
        assert truncated is False
        assert [r["page"] for r in api.requests] == ["1", "2"]
        assert all(r["url"] == COMMENTS_URL for r in api.requests)

    async def test_comment_cap_partway_through_second_page(self, caplog):
        api = _PagedApi([_comment(n) for n in range(1, 151)])

        with mock.patch.object(reviews, "MAX_REVIEW_COMMENTS", 120):
            comments, truncated = await _get_comments(api)

        assert [c["id"] for c in comments] == list(range(1, 121))
        assert truncated is True
        assert [r["page"] for r in api.requests] == ["1", "2"]
        assert _warnings(caplog) == [
            "More than 120 pull request review comments; the rest were not read."
        ]

    async def test_comments_of_one_review_are_paginated_too(self):
        api = _PagedApi([_comment(n) for n in range(1, 101)])

        comments, truncated = await _get_comments(api, review_id=42)

        assert len(comments) == 100
        assert truncated is False
        # A full last page means GitHub may have more, so one more is asked for.
        assert [r["page"] for r in api.requests] == ["1", "2"]
        assert all(r["url"] == REVIEW_COMMENTS_URL for r in api.requests)

    async def test_comments_beyond_the_cap_are_not_fetched(self):
        api = _PagedApi([_comment(n) for n in range(1, 11)])

        with mock.patch.object(reviews, "MAX_REVIEW_COMMENTS", 3):
            comments, truncated = await _get_comments(api)

        assert [c["id"] for c in comments] == [1, 2, 3]
        assert truncated is True
        assert len(api.requests) == 1

    async def test_exactly_the_cap_is_not_reported_as_truncated(self, caplog):
        api = _PagedApi([_comment(n) for n in range(1, 4)])

        with mock.patch.object(reviews, "MAX_REVIEW_COMMENTS", 3):
            comments, truncated = await _get_comments(api)

        assert [c["id"] for c in comments] == [1, 2, 3]
        assert truncated is False
        assert _warnings(caplog) == []

    async def test_exactly_the_default_cap_is_not_reported_as_truncated(self):
        api = _PagedApi([_comment(n) for n in range(1, 1001)])

        comments, truncated = await _get_comments(api)

        assert len(comments) == 1000
        assert truncated is False
        # Ten full pages, then an empty eleventh shows nothing is left.
        assert len(api.requests) == 11

    async def test_one_past_the_default_cap_is_reported_as_truncated(self):
        api = _PagedApi([_comment(n) for n in range(1, 1002)])

        comments, truncated = await _get_comments(api)

        assert [c["id"] for c in comments] == list(range(1, 1001))
        assert truncated is True

    @pytest.mark.parametrize("truncated", [False, True])
    async def test_the_block_reports_whether_comments_were_truncated(self, truncated):
        block = GithubGetPRReviewCommentsBlock()
        comment = {"id": 1}
        outputs: list[tuple[str, object]] = []
        with mock.patch.object(
            block, "get_comments", return_value=([comment], truncated)
        ):
            async for name, value in block.run(
                mock.Mock(repo="owner/repo", pr_number=1, review_id=None),
                credentials=TEST_CREDENTIALS,
            ):
                outputs.append((name, value))
        assert outputs == [
            ("comments", [comment]),
            ("comment", comment),
            ("comments_truncated", truncated),
        ]


class TestGetPaginatedOnPage:
    async def test_each_page_is_passed_before_the_next_is_fetched(self):
        api = _PagedApi([{"id": n} for n in range(1, 8)])
        seen: list[tuple[list[int], int]] = []

        def on_page(page: list[dict]) -> None:
            seen.append(([item["id"] for item in page], len(api.requests)))

        items = await get_paginated(
            api, COMMENTS_URL, limit=6, max_page_size=3, on_page=on_page
        )

        assert [item["id"] for item in items] == [1, 2, 3, 4, 5, 6]
        # Pages are trimmed to what still fits under the limit.
        assert seen == [([1, 2, 3], 1), ([4, 5, 6], 2)]

    async def test_a_page_is_trimmed_to_the_limit(self):
        api = _PagedApi([{"id": n} for n in range(1, 8)])
        seen: list[list[int]] = []

        await get_paginated(
            api,
            COMMENTS_URL,
            limit=5,
            max_page_size=3,
            keep=lambda item: True,
            on_page=lambda page: seen.append([item["id"] for item in page]),
        )

        assert seen == [[1, 2, 3], [4, 5]]

    async def test_raising_in_on_page_stops_fetching(self):
        api = _PagedApi([{"id": n} for n in range(1, 10)])

        def on_page(page: list[dict]) -> None:
            raise RuntimeError("stop")

        with pytest.raises(RuntimeError, match="stop"):
            await get_paginated(
                api, COMMENTS_URL, limit=9, max_page_size=3, on_page=on_page
            )
        assert len(api.requests) == 1


def _direct_run_size(outputs: list[tuple[str, object]]) -> int:
    """Bytes a block run on its own returns for `outputs`, measured with the
    executor's own encoder and limit."""
    collected: dict[str, list] = defaultdict(list)
    for name, value in outputs:
        collected[name].append(value)
    return len(direct_block_run_parent.encode_outputs(collected))


_ESCAPE_HEAVY = 'a "quoted" \\ path\twith\x01control 😀 é\n'


def _pr(**fields) -> dict:
    return {
        "title": 'Title "with" quotes',
        "body": _ESCAPE_HEAVY * 50,
        "user": {"login": "author"},
        "head": {"ref": "feature", "sha": "old"},
        "base": {"ref": "main", "sha": "base"},
        **fields,
    }


async def _run_read_pr(
    block: GithubReadPullRequestBlock, api: _PagedApi, reads: list[dict]
) -> list[tuple[str, object]]:
    outputs: list[tuple[str, object]] = []
    with (
        mock.patch.object(pull_requests, "get_api", return_value=api),
        mock.patch.object(block, "read_pr", side_effect=reads),
    ):
        async for name, value in block.run(
            mock.Mock(pr_url=PR_URL, include_pr_changes=True),
            credentials=TEST_CREDENTIALS,
        ):
            outputs.append((name, value))
    return outputs


class TestDirectRunOutputLimit:
    def test_the_limit_is_the_direct_run_limit(self):
        assert (
            MAX_BLOCK_OUTPUT_BYTES
            == direct_block_run_parent.DIRECT_BLOCK_EXECUTION_MAX_OUTPUT_SIZE
        )
        # 32 MiB, not 32,000,000 bytes.
        assert MAX_BLOCK_OUTPUT_BYTES == 32 * 1024 * 1024

    def test_encoded_size_matches_the_direct_run_encoder(self):
        value = {"changes": [_ESCAPE_HEAVY * 10], "pull_request": [_pr()]}
        assert encoded_size(value) == len(direct_block_run_parent.encode_outputs(value))

    def _files(self) -> list[dict]:
        return [
            {**_file(n), "status": "added", "patch": _ESCAPE_HEAVY * 20}
            for n in range(1, 151)
        ]

    async def _full_size(self) -> int:
        block = GithubReadPullRequestBlock()
        pr = _pr(changed_files=150)
        outputs = await _run_read_pr(block, _PagedApi(self._files()), [pr, pr])
        return _direct_run_size(outputs)

    async def test_output_exactly_at_the_limit_is_returned_and_fits(self):
        full = await self._full_size()
        block = GithubReadPullRequestBlock()
        pr = _pr(changed_files=150)
        with mock.patch.object(pull_requests, "MAX_BLOCK_OUTPUT_BYTES", full):
            outputs = await _run_read_pr(block, _PagedApi(self._files()), [pr, pr])
        assert "changes" in dict(outputs)
        assert _direct_run_size(outputs) == full

    async def test_output_one_byte_over_the_limit_is_refused(self):
        full = await self._full_size()
        block = GithubReadPullRequestBlock()
        pr = _pr(changed_files=150)
        api = _PagedApi(self._files())
        with (
            mock.patch.object(pull_requests, "MAX_BLOCK_OUTPUT_BYTES", full - 1),
            pytest.raises(ValueError, match="too large"),
        ):
            await _run_read_pr(block, api, [pr, pr])

    async def test_a_large_body_leaves_less_room_for_the_changes(self):
        # The same diff that fits with a short body is refused with a long
        # one, since the body is sent twice (as body and in pull_request).
        full = await self._full_size()
        block = GithubReadPullRequestBlock()
        pr = _pr(changed_files=150, body=_ESCAPE_HEAVY * 51)
        with (
            mock.patch.object(pull_requests, "MAX_BLOCK_OUTPUT_BYTES", full),
            pytest.raises(ValueError, match="too large"),
        ):
            await _run_read_pr(block, _PagedApi(self._files()), [pr, pr])

    async def test_quote_heavy_changes_fit_the_real_limit(self):
        # 300 files of 64 KiB of quotes: about 19 MiB raw, which a raw count
        # under 30 MiB let through, but about 37.5 MiB JSON-encoded.
        files = [
            {**_file(n), "status": "added", "patch": '"' * 65_536}
            for n in range(1, 301)
        ]
        api = _PagedApi(files)
        block = GithubReadPullRequestBlock()
        pr = _pr(changed_files=300)
        with pytest.raises(ValueError, match="too large"):
            await _run_read_pr(block, api, [pr, pr])
        assert [r["page"] for r in api.requests] == ["1", "2", "3"]


class TestHeadPinning:
    async def test_the_verified_head_is_in_the_pull_request_output(self):
        block = GithubReadPullRequestBlock()
        pr = _pr(changed_files=105)
        files = [_file(n) for n in range(105)]
        outputs = dict(await _run_read_pr(block, _PagedApi(files), [pr, pr]))
        assert outputs["pull_request"]["head"]["sha"] == "old"
        assert outputs["changes"].count("+++ ") == 105

    async def test_a_head_that_moves_between_pages_is_refused(self):
        # Page one is from the head first read; GitHub serves the rest from a
        # new push, and the final read sees the new head too.
        files = [_file(n) for n in range(250)]
        api = _PagedApi(files)
        original_get = api.get

        async def get(url, **kwargs):
            if len(api.requests) == 1:
                for file in files[100:]:
                    file["contents_url"] = file["contents_url"].replace(
                        "ref=old", "ref=new"
                    )
            return await original_get(url, **kwargs)

        api.get = get
        block = GithubReadPullRequestBlock()
        moved = _pr(changed_files=250, head={"ref": "feature", "sha": "new"})
        with pytest.raises(ValueError, match="changed while"):
            await _run_read_pr(block, api, [_pr(changed_files=250), moved])
        # Refused at page two's content links, before the final read.
        assert [r["page"] for r in api.requests] == ["1", "2", "3"]

    async def test_a_head_that_moves_after_the_last_page_is_refused(self):
        files = [_file(n) for n in range(150)]
        block = GithubReadPullRequestBlock()
        moved = _pr(changed_files=150, head={"ref": "feature", "sha": "new"})
        with pytest.raises(ValueError, match="changed while"):
            await _run_read_pr(block, _PagedApi(files), [_pr(changed_files=150), moved])

    async def test_a_deletions_page_served_from_a_new_head_is_refused(self):
        # Page two holds only deletions, so it has no content link to check;
        # the head moves before its recheck, which then sees another page.
        files = [_file(n) for n in range(101)]
        files[-1] = {"filename": "removed.py", "status": "removed", "patch": "-a"}
        api = _PagedApi(files)
        original_get = api.get

        async def get(url, **kwargs):
            if len(api.requests) == 2:
                api.items = files[:-1] + [
                    {"filename": "other.py", "status": "removed", "patch": "-b"}
                ]
            return await original_get(url, **kwargs)

        api.get = get
        block = GithubReadPullRequestBlock()
        pr = _pr(changed_files=101)
        with pytest.raises(ValueError, match="changed while"):
            await _run_read_pr(block, api, [pr, pr])


class TestReviewCommentsOutputLimit:
    def _comments(self) -> list[dict]:
        return [{**_comment(n), "body": _ESCAPE_HEAVY * 5} for n in range(1, 151)]

    async def _run(self) -> list[tuple[str, object]]:
        block = GithubGetPRReviewCommentsBlock()
        outputs: list[tuple[str, object]] = []
        api = _PagedApi(self._comments())
        with mock.patch.object(reviews, "get_api", lambda *a, **kw: api):
            async for name, value in block.run(
                mock.Mock(repo="owner/repo", pr_number=1, review_id=None),
                credentials=TEST_CREDENTIALS,
            ):
                outputs.append((name, value))
        return outputs

    async def test_comments_exactly_at_the_limit_are_all_returned(self):
        full = _direct_run_size(await self._run())
        with mock.patch.object(reviews, "MAX_BLOCK_OUTPUT_BYTES", full):
            outputs = await self._run()
        assert len(dict(outputs)["comments"]) == 150
        assert dict(outputs)["comments_truncated"] is False
        assert _direct_run_size(outputs) == full

    async def test_one_byte_over_drops_the_last_comment_and_says_so(self, caplog):
        full = _direct_run_size(await self._run())
        with mock.patch.object(reviews, "MAX_BLOCK_OUTPUT_BYTES", full - 1):
            outputs = await self._run()
        assert len(dict(outputs)["comments"]) == 149
        assert [n for n, _ in outputs].count("comment") == 149
        assert dict(outputs)["comments_truncated"] is True
        assert _direct_run_size(outputs) <= full - 1
        assert _warnings(caplog) == [
            "Only 149 of the pull request review comments fit in the block's "
            "output; the rest were left out."
        ]
