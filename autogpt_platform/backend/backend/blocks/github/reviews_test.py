from unittest import mock

import pytest

from backend.blocks.github._auth import TEST_CREDENTIALS
from backend.blocks.github.reviews import GithubResolveReviewDiscussionBlock


class _Response:
    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload


def _threads_page(threads, *, has_next=False, end_cursor=None):
    return {
        "data": {
            "repository": {
                "pullRequest": {
                    "reviewThreads": {
                        "nodes": threads,
                        "pageInfo": {
                            "hasNextPage": has_next,
                            "endCursor": end_cursor,
                        },
                    }
                }
            }
        }
    }


def _thread(thread_id, comment_ids, *, has_next=False, end_cursor=None):
    return {
        "id": thread_id,
        "isResolved": False,
        "comments": {
            "nodes": [{"databaseId": comment_id} for comment_id in comment_ids],
            "pageInfo": {"hasNextPage": has_next, "endCursor": end_cursor},
        },
    }


def _comments_page(comment_ids, *, has_next=False, end_cursor=None):
    return {
        "data": {
            "node": {
                "comments": {
                    "nodes": [{"databaseId": comment_id} for comment_id in comment_ids],
                    "pageInfo": {
                        "hasNextPage": has_next,
                        "endCursor": end_cursor,
                    },
                }
            }
        }
    }


def _run(mocker, payloads, comment_id=101):
    api = mock.Mock()
    api.post = mock.AsyncMock(side_effect=[_Response(payload) for payload in payloads])
    mocker.patch("backend.blocks.github.reviews.get_api", return_value=api)
    return api, GithubResolveReviewDiscussionBlock.resolve_discussion(
        TEST_CREDENTIALS, "owner/repo", 1, comment_id, True
    )


@pytest.mark.asyncio
async def test_resolve_discussion_finds_comment_in_second_threads_page(mocker):
    api, coroutine = _run(
        mocker,
        [
            _threads_page(
                [_thread("thread-1", [1])], has_next=True, end_cursor="cursor-1"
            ),
            _threads_page([_thread("thread-101", [101])]),
            {"data": {"resolveReviewThread": {"thread": {"isResolved": True}}}},
        ],
    )

    assert await coroutine is True
    # The second lookup must follow the first page's cursor, and the
    # mutation must target the thread found on that page.
    second_request = api.post.call_args_list[1].kwargs["json"]
    assert second_request["variables"]["cursor"] == "cursor-1"
    assert "reviewThreads(first: 100, after: $cursor)" in " ".join(
        second_request["query"].split()
    )
    mutation_variables = api.post.call_args_list[2].kwargs["json"]["variables"]
    assert mutation_variables == {"threadId": "thread-101"}


@pytest.mark.asyncio
async def test_resolve_discussion_finds_comment_in_second_comments_page(mocker):
    api, coroutine = _run(
        mocker,
        [
            _threads_page(
                [_thread("thread-1", [1], has_next=True, end_cursor="comments-1")]
            ),
            _comments_page([101]),
            {"data": {"resolveReviewThread": {"thread": {"isResolved": True}}}},
        ],
    )

    assert await coroutine is True
    second_request = api.post.call_args_list[1].kwargs["json"]
    assert second_request["variables"] == {
        "threadId": "thread-1",
        "cursor": "comments-1",
    }
    assert "comments(first: 100, after: $cursor)" in " ".join(
        second_request["query"].split()
    )
    mutation_variables = api.post.call_args_list[2].kwargs["json"]["variables"]
    assert mutation_variables == {"threadId": "thread-1"}


@pytest.mark.asyncio
async def test_resolve_discussion_not_found_after_all_pages(mocker):
    api, coroutine = _run(
        mocker,
        [
            _threads_page(
                [_thread("thread-1", [1], has_next=True, end_cursor="c1")],
                has_next=True,
                end_cursor="t1",
            ),
            _comments_page([2]),
            _threads_page([_thread("thread-2", [3])]),
        ],
    )

    with pytest.raises(ValueError, match="Comment 101 not found in pull request"):
        await coroutine
    # Two thread pages plus one comments page; no mutation was sent.
    assert api.post.call_count == 3


@pytest.mark.asyncio
async def test_resolve_discussion_surfaces_graphql_lookup_errors(mocker):
    api, coroutine = _run(
        mocker,
        [{"errors": [{"message": "boom"}]}],
    )

    with pytest.raises(Exception, match="GraphQL error"):
        await coroutine
    assert api.post.call_count == 1


@pytest.mark.asyncio
async def test_resolve_discussion_stops_on_alternating_thread_cursors(mocker):
    api, coroutine = _run(
        mocker,
        [
            _threads_page([_thread("thread-1", [1])], has_next=True, end_cursor="A"),
            _threads_page([_thread("thread-2", [2])], has_next=True, end_cursor="B"),
            _threads_page([_thread("thread-3", [3])], has_next=True, end_cursor="A"),
        ],
    )
    with pytest.raises(ValueError, match="Comment 101 not found in pull request"):
        await coroutine
    assert api.post.call_count == 3


@pytest.mark.asyncio
async def test_resolve_discussion_stops_on_alternating_comment_cursors(mocker):
    api, coroutine = _run(
        mocker,
        [
            _threads_page([_thread("thread-1", [1], has_next=True, end_cursor="A")]),
            _comments_page([2], has_next=True, end_cursor="B"),
            _comments_page([3], has_next=True, end_cursor="A"),
        ],
    )
    with pytest.raises(ValueError, match="Comment 101 not found in pull request"):
        await coroutine
    assert api.post.call_count == 3
