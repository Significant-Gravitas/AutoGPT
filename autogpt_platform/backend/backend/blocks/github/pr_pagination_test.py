"""The Read PR and Get PR Review Comments blocks follow every page GitHub
returns, instead of stopping at the API's default page of 30 items."""

from unittest import mock

from backend.blocks.github import pull_requests, reviews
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
    return {"filename": f"file_{n}.py", "status": "modified", "patch": f"@@ {n} @@"}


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
            TEST_CREDENTIALS, PR_URL
        )


async def _get_comments(api: _PagedApi, review_id: int | None = None) -> list:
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

        comments = await _get_comments(api)

        assert [c["id"] for c in comments] == list(range(1, 151))
        assert [r["page"] for r in api.requests] == ["1", "2"]
        assert all(r["url"] == COMMENTS_URL for r in api.requests)

    async def test_comments_of_one_review_are_paginated_too(self):
        api = _PagedApi([_comment(n) for n in range(1, 101)])

        comments = await _get_comments(api, review_id=42)

        assert len(comments) == 100
        # A full last page means GitHub may have more, so one more is asked for.
        assert [r["page"] for r in api.requests] == ["1", "2"]
        assert all(r["url"] == REVIEW_COMMENTS_URL for r in api.requests)

    async def test_comments_beyond_the_cap_are_not_fetched(self):
        api = _PagedApi([_comment(n) for n in range(1, 11)])

        with mock.patch.object(reviews, "MAX_REVIEW_COMMENTS", 3):
            comments = await _get_comments(api)

        assert [c["id"] for c in comments] == [1, 2, 3]
        assert len(api.requests) == 1
