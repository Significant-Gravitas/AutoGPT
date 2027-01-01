"""Read, answer and hide the comments on a Page's posts."""

from typing import Any

import pytest

from backend.blocks.facebook._api import MAX_LIST_PAGES
from backend.blocks.facebook._fake_facebook_test import (
    NOON,
    PAGE,
    FakeFacebook,
    fake_facebook,
    listing,
    moment,
    refusal,
    run,
)
from backend.blocks.facebook.comment_actions import (
    FacebookHideCommentBlock,
    FacebookReplyToCommentBlock,
)
from backend.blocks.facebook.comments import FacebookGetNewCommentsBlock
from backend.util.exceptions import BlockExecutionError

POSTS = "GET /101/published_posts"
SAM = {"id": "7", "name": "Sam Patel"}


def comment(comment_id: str, at: int, author: Any = SAM, **more: Any) -> dict[str, Any]:
    row = {"id": comment_id, "created_time": moment(at), "message": "How much?"}
    return {**row, **({"from": author} if author else {}), **more}


def post(post_id: str, comments: list[Any], shown: int = 25) -> dict[str, Any]:
    """`comments` are newest first, and the post comes with the first few."""
    return {
        "id": post_id,
        "message": "Spring bouquets are here",
        "permalink_url": f"https://www.facebook.com/{post_id}",
        "created_time": moment(NOON - 86400),
        **({"comments": listing(comments, None, shown)} if comments else {}),
    }


async def check(checkpoint: str = "", **inputs: Any) -> tuple[list[str], str, bool]:
    found = await run(FacebookGetNewCommentsBlock(), checkpoint=checkpoint, **inputs)
    ids = [record["id"] for record in found["comments"][0]]
    assert found.get("comment_id", []) == ids
    [after], [more] = found["checkpoint"], found["has_more"]
    return ids, after, more


def serve(facebook: FakeFacebook, posts: list[Any], size: int = 25) -> None:
    facebook.serve_list(POSTS, posts, size)


async def test_new_comments_on_any_post_come_once_oldest_first():
    posts = [
        post("101_2", [comment("2_4", NOON - 30), comment("2_1", NOON - 90)]),
        post("101_1", [comment("1_3", NOON - 60), comment("1_2", NOON - 60)]),
        post("101_0", []),
    ]
    with fake_facebook() as facebook:
        serve(facebook, posts)
        first, checkpoint, more = await check(limit=2)
        assert (first, more) == (["2_1", "1_2"], True)
        second, checkpoint, more = await check(checkpoint)
        assert (second, more) == (["1_3", "2_4"], False)

        posts[2] = post("101_0", [comment("0_9", NOON - 5)])
        assert (await check(checkpoint))[0] == ["0_9"]


async def test_comments_a_stopped_run_did_handle_are_left_out():
    rows = [comment(f"1_{n}", NOON - 60 + n) for n in (3, 2, 1)]
    with fake_facebook() as facebook:
        serve(facebook, [post("101_1", rows)])
        ids, checkpoint, _ = await check(handled_ids=["1_1", " 1_3 "])
        assert ids == ["1_2"]
        assert (await check(checkpoint))[0] == []


async def test_a_comment_says_who_wrote_what_where():
    row = comment("1_2", NOON - 60, can_reply_privately=True, parent={"id": "1_1"})
    with fake_facebook() as facebook:
        serve(facebook, [post("101_1", [row])])
        found = await run(FacebookGetNewCommentsBlock())
    assert found["comment"] == [
        {
            "id": "1_2",
            "text": "How much?",
            "created_at": "2026-12-20T11:59:00Z",
            "person_id": "7",
            "person_name": "Sam Patel",
            "parent_id": "1_1",
            "can_reply_privately": True,
            "post_id": "101_1",
            "post_text": "Spring bouquets are here",
            "post_url": "https://www.facebook.com/101_1",
        }
    ]


async def test_the_pages_own_comments_are_left_out():
    ours = {"id": PAGE["id"], "name": PAGE["name"]}
    rows = [comment("1_2", NOON - 30, ours), comment("1_1", NOON - 60, None)]
    with fake_facebook() as facebook:
        serve(facebook, [post("101_1", rows)])
        assert (await check())[0] == ["1_1"]


async def test_a_busy_post_is_read_past_the_comments_it_came_with():
    rows = [comment(f"1_{n}", NOON - n) for n in range(1, 131)]
    with fake_facebook() as facebook:
        serve(facebook, [post("101_1", rows)])
        facebook.serve_list("GET /101_1/comments", rows)
        ids, _, more = await check(limit=500)
    assert ids == [f"1_{n}" for n in range(130, 0, -1)]
    assert not more
    params = [request["params"] for request in facebook.sent("GET /101_1/comments")]
    assert [page["after"] for page in params] == ["25", "125"]
    assert params[0]["filter"] == "stream"
    assert params[0]["order"] == "reverse_chronological"


async def test_a_post_with_only_old_comments_left_is_not_read_on():
    rows = [comment(f"1_{n}", NOON - 80000 - n * 600) for n in range(1, 200)]
    with fake_facebook() as facebook:
        serve(facebook, [post("101_1", rows)])
        assert len((await check())[0]) == 10
    assert not facebook.sent("GET /101_1/comments")


async def test_comments_listed_oldest_first_are_read_to_the_end():
    rows = [comment(f"1_{n}", NOON - 100000 + n) for n in range(1, 60)]
    rows.append(comment("1_99", NOON - 60))
    with fake_facebook() as facebook:
        serve(facebook, [post("101_1", rows)])
        facebook.serve_list("GET /101_1/comments", rows)
        assert (await check())[0] == ["1_99"]


async def test_only_the_newest_posts_are_looked_at():
    posts = [post(f"101_{n}", [comment(f"{n}_1", NOON - n)]) for n in range(1, 41)]
    with fake_facebook() as facebook:
        serve(facebook, posts)
        ids, _, _ = await check(posts_to_check=30)
    assert ids == [f"{n}_1" for n in range(30, 0, -1)]
    limits = [request["params"]["limit"] for request in facebook.sent(POSTS)]
    assert limits == ["25", "5"]


async def test_short_and_empty_pages_of_posts_do_not_end_the_check_early():
    posts = [post(f"101_{n}", [comment(f"{n}_1", NOON - n)]) for n in range(1, 41)]
    pages = [posts[:10], [], posts[10:12], posts[12:37], posts[37:38]]
    more = {"cursors": {"after": "x"}, "next": "https://x"}
    with fake_facebook() as facebook:
        facebook.on(POSTS, *[{"data": rows, "paging": more} for rows in pages])
        ids, _, _ = await check(posts_to_check=38)
    assert ids == [f"{n}_1" for n in range(38, 0, -1)]
    limits = [request["params"]["limit"] for request in facebook.sent(POSTS)]
    assert limits == ["25", "25", "25", "25", "1"]


async def test_posts_that_never_end_are_an_error_and_not_a_gap():
    endless = {"data": [], "paging": {"cursors": {"after": "x"}, "next": "https://x"}}
    with fake_facebook() as facebook:
        facebook.serve(POSTS, lambda request: endless)
        with pytest.raises(BlockExecutionError, match="lower `posts_to_check`"):
            await check()
    assert len(facebook.sent(POSTS)) == MAX_LIST_PAGES


async def test_one_post_can_be_checked_alone():
    rows = [comment(f"9_{n}", NOON - n) for n in range(1, 4)]
    with fake_facebook() as facebook:
        facebook.serve("GET /101_9", lambda request: post("101_9", rows, shown=2))
        facebook.serve_list("GET /101_9/comments", rows)
        assert (await check(post_id=" 101_9 "))[0] == ["9_3", "9_2", "9_1"]


async def test_too_many_comments_to_read_is_an_error_and_not_a_gap():
    rows = [comment(f"1_{n}", NOON - 60) for n in range(MAX_LIST_PAGES + 26)]
    with fake_facebook() as facebook:
        serve(facebook, [post("101_1", rows)])
        facebook.serve_list("GET /101_1/comments", rows, size=1)
        with pytest.raises(BlockExecutionError, match="more than one check can read"):
            await check()


async def test_a_public_reply_is_posted_once_as_the_page():
    with fake_facebook() as facebook:
        facebook.on("POST /1_2/comments", {"id": "1_3"})
        found = await run(
            FacebookReplyToCommentBlock(), comment_id="1_2", text="From $40!"
        )
    assert found == {"reply_id": ["1_3"], "comment_id": ["1_2"]}
    [request] = facebook.sent("POST /1_2/comments")
    assert request["json"] == {"message": "From $40!"}
    assert request["headers"]["Authorization"] == "Bearer mock-page-token"


async def test_a_blank_reply_is_not_posted():
    with fake_facebook() as facebook:
        with pytest.raises(BlockExecutionError, match="blank"):
            await run(FacebookReplyToCommentBlock(), comment_id="1_2", text=" ")
    assert not facebook.calls


@pytest.mark.parametrize("hide", [True, False])
async def test_a_comment_can_be_hidden_and_shown_again(hide: bool):
    with fake_facebook() as facebook:
        facebook.on("POST /1_2", {"success": True})
        found = await run(FacebookHideCommentBlock(), comment_id="1_2", hide=hide)
    assert found == {"comment_id": ["1_2"], "hidden": [hide]}
    assert facebook.sent("POST /1_2")[0]["json"] == {"is_hidden": hide}


async def test_a_comment_facebook_did_not_hide_is_not_called_hidden():
    with fake_facebook() as facebook:
        facebook.on("POST /1_2", {"success": False})
        with pytest.raises(BlockExecutionError, match="did not hide"):
            await run(FacebookHideCommentBlock(), comment_id="1_2")


@pytest.mark.parametrize(
    "can_hide, says",
    [
        ({"id": "1_2", "can_hide": False}, "does not let your Page hide this comment"),
        ({"id": "1_2", "can_hide": True}, "Connect Facebook again"),
        (refusal(200, status=403), "Connect Facebook again"),
    ],
)
async def test_a_refusal_to_hide_says_whether_connecting_again_helps(
    can_hide: Any, says: str
):
    with fake_facebook() as facebook:
        facebook.on("POST /1_2", refusal(200, status=403))
        facebook.on("GET /1_2", can_hide)
        with pytest.raises(BlockExecutionError, match=says):
            await run(FacebookHideCommentBlock(), comment_id="1_2")


async def test_a_deleted_comment_says_so():
    with fake_facebook() as facebook:
        facebook.on("POST /1_2/comments", refusal(100, 33))
        with pytest.raises(BlockExecutionError, match="may have been deleted"):
            await run(FacebookReplyToCommentBlock(), comment_id="1_2", text="Hi")


@pytest.mark.parametrize(
    "block", [FacebookReplyToCommentBlock, FacebookHideCommentBlock]
)
@pytest.mark.parametrize(
    "bad", ["me/feed", "https://facebook.com/1_2", "1_2?x=1", "_1"]
)
async def test_an_id_that_is_no_id_is_never_sent(block: Any, bad: str):
    text = {"text": "Hi"} if block is FacebookReplyToCommentBlock else {}
    with fake_facebook() as facebook:
        with pytest.raises(BlockExecutionError, match="comment_id"):
            await run(block(), comment_id=bad, **text)
    assert not facebook.calls
