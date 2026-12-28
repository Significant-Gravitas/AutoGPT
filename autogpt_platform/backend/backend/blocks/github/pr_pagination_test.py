"""The Read PR and Get PR Review Comments blocks follow every page GitHub
returns, instead of stopping at the API's default page of 30 items. Read PR
also refuses a diff whose pages don't all match the PR's head commit, and
one over the size limit."""

from unittest import mock

import pytest

from backend.blocks.github import pull_requests, reviews
from backend.blocks.github._api import get_paginated
from backend.blocks.github._auth import TEST_CREDENTIALS
from backend.blocks.github.pull_requests import GithubReadPullRequestBlock
from backend.blocks.github.reviews import GithubGetPRReviewCommentsBlock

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


async def _read_pr_changes(api: _PagedApi) -> str:
    with mock.patch.object(pull_requests, "get_api", lambda *a, **kw: api):
        return await GithubReadPullRequestBlock.read_pr_changes(
            TEST_CREDENTIALS, PR_URL, head_sha="old", changed_files=len(api.items)
        )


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

    async def test_a_single_page_of_deletions_is_read_once(self):
        files = [
            {"filename": f"removed_{n}.py", "status": "removed", "patch": "-old"}
            for n in range(3)
        ]
        api = _PagedApi(files)
        changes = await _read_pr_changes(api)
        assert changes.count("--- removed_") == 3
        assert len(api.requests) == 1

    # Two files of 35 bytes each, joined by a 2-byte separator: 72 bytes.
    async def test_changes_exactly_at_the_size_limit_are_returned(self):
        api = _PagedApi([_file(1), _file(2)])
        with mock.patch.object(pull_requests, "MAX_PR_DIFF_BYTES", 72):
            changes = await _read_pr_changes(api)
        assert len(changes.encode()) == 72

    async def test_oversized_changes_are_refused(self):
        api = _PagedApi([_file(1), _file(2)])
        with (
            mock.patch.object(pull_requests, "MAX_PR_DIFF_BYTES", 71),
            pytest.raises(ValueError, match="too large"),
        ):
            await _read_pr_changes(api)

    async def test_size_limit_stops_reading_at_the_page_that_crosses_it(self):
        files = [_file(n) for n in range(1, 301)]
        # The first two pages of files fit exactly; one more byte is too many.
        two_pages = len((await _read_pr_changes(_PagedApi(files[:200]))).encode())
        api = _PagedApi(files)
        with (
            mock.patch.object(pull_requests, "MAX_PR_DIFF_BYTES", two_pages - 1),
            pytest.raises(ValueError, match="too large"),
        ):
            await _read_pr_changes(api)
        assert [r["page"] for r in api.requests] == ["1", "2"]

    async def test_size_limit_crossed_on_the_first_page_fetches_no_more(self):
        api = _PagedApi([_file(n) for n in range(1, 301)])
        with (
            mock.patch.object(pull_requests, "MAX_PR_DIFF_BYTES", 100),
            pytest.raises(ValueError, match="too large"),
        ):
            await _read_pr_changes(api)
        assert [r["page"] for r in api.requests] == ["1"]

    async def test_multi_page_changes_exactly_at_the_size_limit_are_returned(self):
        files = [_file(n) for n in range(1, 251)]
        full = len((await _read_pr_changes(_PagedApi(files))).encode())
        api = _PagedApi(files)
        with mock.patch.object(pull_requests, "MAX_PR_DIFF_BYTES", full):
            changes = await _read_pr_changes(api)
        assert len(changes.encode()) == full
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
        api = _PagedApi([_file(n) for n in range(1, 11)])

        with mock.patch.object(pull_requests, "MAX_PR_FILES", 4):
            changes = await _read_pr_changes(api)

        assert changes.count("+++ ") == 4
        assert "+++ file_5.py" not in changes
        assert len(api.requests) == 1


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
        assert "120" in caplog.text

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
        assert "review comments" not in caplog.text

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
